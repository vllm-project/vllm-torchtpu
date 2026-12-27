# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Worker of `test_msa_dcp_heads_fold.py` on a 4-rank DCP mesh (of 8 host
devices): dcp_heads_fold_max_tokens. `_dcp_attend(fold=True)`
returns every group head's weighted, unrotated partial on each rank; summed
over the ranks it must match the reduce-scatter merge (allclose: the bf16 sum
order differs), and `attend_and_merge` must route by the flag (off: the same
bits as today). 2 KV heads per group, 8 query heads per rank, 4-bit caches.

    dcp4_heads_fold_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``route`` (the flag's routing in `attend_and_merge`), ``mutate``
(dropping one rank's partial must break the match), ``prerot`` alone
(decode_q_prerotate: `attend_and_merge(q_gathered=True)` of pre-rotated
group heads with ``queries_prerotated`` = the unrotated heads without, bit
for bit).
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp,
    msa_dcp_heads,
    msa_fp4,
)

PAGE, D, HL, G, TOPK, DCP, ROWS = 128, 128, 8, 2, 16, 4, 8
SCALE = D**-0.5
FOLD_ENV = "dcp_heads_fold_max_tokens"


def step(ctx, pad, rng):
    reqs = len(ctx)
    max_seqs = max(reqs, 4)
    seq = np.add(ctx, ROWS)
    logical = -(-seq // (PAGE * DCP))
    pages = int(logical.sum()) + 2
    num_real = reqs * ROWS
    sl = np.zeros(max_seqs, np.int32)
    sl[:reqs] = seq
    cu = np.full(max_seqs + 1, num_real, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * ROWS
    tables = np.zeros((max_seqs, int(logical.max())), np.int32)
    perm = rng.permutation(np.arange(1, pages))
    at = 0
    for j in range(reqs):
        tables[j, : logical[j]] = perm[at : at + logical[j]]
        at += logical[j]
    meta = (jnp.asarray(sl), jnp.asarray(tables.reshape(-1)), jnp.asarray(cu))
    return num_real + pad, num_real, meta, pages


def caches(pages, rng):
    def nib(width):
        return jnp.asarray(rng.integers(0, 16, (pages, PAGE, width)))

    def uniform(*shape):
        return jnp.asarray(rng.uniform(0.05, 0.2, shape), jnp.float32)

    return [
        (
            msa_fp4.pack_rows(nib(2 * G * D)),
            msa_fp4.pack_rows(nib(D), scales=uniform(pages, PAGE)),
            uniform(pages, msa_fp4.scale_rows(G), PAGE),
        )
        for _ in range(DCP)
    ]


def _set_fold(value):
    model_plan.pin_value(FOLD_ENV, value)


def main():
    ctx = [int(x) for x in sys.argv[1].split(",")]
    pad = int(sys.argv[2])
    modes = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    rng = np.random.default_rng(len(ctx) * 7 + pad)
    num_tokens, num_real, meta, pages = step(ctx, pad, rng)

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    q = bf16(num_tokens, DCP * HL, D)
    k, v, iq = (bf16(num_tokens, G, D) for _ in range(3))
    ik = bf16(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, cands = [], [], []
    for r, (kv_r, index_r, scale_r) in enumerate(caches(pages, rng)):
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, kv_r, index_r, *meta, dist,
            topk=TOPK, init_blocks=1, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=scale_r, interpret=True,
        )  # fmt: skip
        kv.append(out[0])
        scale.append(out[2])
        cands.append(np.asarray(out[-1]))
    cand = jnp.asarray(np.stack(cands).reshape(DCP * num_tokens, -1))
    q_in = msa_fp4.rotate_queries(q)
    scales = jnp.concatenate(scale)
    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    sh, rep = P("dcp"), P()
    ranks = jnp.arange(DCP, dtype=jnp.int32)
    kvs = jnp.concatenate(kv)

    def run(kind, folded):
        def body(rank, q_, kv_, sc, c, sl, bt, cu):
            if kind == "route":
                return msa_dcp_heads.attend_and_merge(
                    rank, q_, kv_, sc, c, sl, bt, cu, dist,
                    axis="dcp", dcp=DCP, kv_head_replicas=1, sm_scale=SCALE,
                    topk=TOPK, decode_rows=ROWS, rs_out_precision=True,
                    interpret=True,
                )  # fmt: skip
            return msa_dcp_heads._dcp_attend(
                q_, kv_, sc, c, sl, bt, cu, axis="dcp", rank=rank, dcp=DCP,
                sm_scale=SCALE, topk=TOPK, rs_out_precision=True,
                interpret=True, fold=kind == "fold",
            )  # fmt: skip

        out = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(sh, P(None, "dcp"), sh, sh, sh, rep, rep, rep),
                out_specs=sh if folded else P(None, "dcp"),
                check_vma=False,
            )
        )(ranks, q_in, kvs, scales, cand, *meta)
        out = np.asarray(out.astype(jnp.float32))
        if folded:  # [dcp * T, dcp * Hl, D]: each rank's partials of every head
            out = out.reshape(DCP, num_tokens, DCP * HL, D)
        return out

    if modes == {"prerot"}:

        def gathered(q_, prerot):
            def body(rank, qg, kv_, sc, c, sl, bt, cu):
                return msa_dcp_heads.attend_and_merge(
                    rank, qg, kv_, sc, c, sl, bt, cu, dist,
                    axis="dcp", dcp=DCP, kv_head_replicas=1, sm_scale=SCALE,
                    topk=TOPK, decode_rows=ROWS, rs_out_precision=True,
                    interpret=True, q_gathered=True, queries_prerotated=prerot,
                )  # fmt: skip

            out = jax.jit(
                jax.shard_map(
                    body,
                    mesh=mesh,
                    in_specs=(sh, rep, sh, sh, sh, rep, rep, rep),
                    out_specs=P(None, "dcp"),
                    check_vma=False,
                )
            )(ranks, q_, kvs, scales, cand, *meta)
            return np.asarray(out.astype(jnp.float32))

        want = gathered(q, False)
        assert np.abs(want).max() > 0, "all-zero output"
        assert np.array_equal(gathered(q_in, True), want), "pre-rotated q differs"
        # Wrongly flagged: the op must not rotate again (a different result).
        assert not np.array_equal(gathered(q, True), want), "prerot flag ignored"
        print("OK")
        return
    want = run("ref", False)  # [T, dcp * Hl, D]: the ranks' merged heads
    parts = run("fold", True)  # [dcp, T, dcp * Hl, D]
    got = parts.sum(axis=0)
    real = np.arange(num_tokens) < num_real
    assert np.isfinite(want).all() and np.isfinite(got).all(), "non-finite"
    top = np.abs(want[real]).max()
    assert top > 0, "all-zero output"
    err = np.abs(got[real] - want[real]).max()
    assert err <= 2e-2 * top, f"fold vs merge: max err {err} of {top}"
    assert not got[~real].any(), "padding rows"
    if "mutate" in modes:
        bad = parts[1:].sum(axis=0)
        assert np.abs(bad[real] - want[real]).max() > 5e-2 * top, "mutation missed"
    if "route" in modes:
        _set_fold(0)
        assert np.array_equal(run("route", False), want), "flag off changed the merge"
        _set_fold(num_tokens - 8)
        assert np.array_equal(run("route", False), want), "fold above its row limit"
        _set_fold(num_tokens)
        assert np.array_equal(run("route", True), parts), "routed fold differs"
        assert msa_dcp_heads.heads_fold_applies(num_tokens, meta[0].shape[0], ROWS)
        _set_fold(0)
    print("OK")


if __name__ == "__main__":
    main()
