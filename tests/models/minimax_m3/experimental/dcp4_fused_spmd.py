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
"""Worker of `test_msa_dcp_fused4.py` on a 4-rank DCP mesh (of 8 host
devices): the fused DCP-4 decode attention call against
`msa_dcp_heads._dcp_attend(merge_a2a=True)`, bit for bit, at 2 KV heads per
group, 8 query heads per rank, 4-bit caches.

    dcp4_fused_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``empty`` (one request's rows select nothing on any rank, another's
nothing on ranks 1-3), ``control`` (rank 1 drops its candidates: the output
changes and still matches), ``gathered`` (`q_gathered`), ``shared`` (the
layer's scales at row 4 of a shared scale page), ``route`` (the flag routes
`attend_and_merge`), ``mutate`` (a fused call that skips the partials' bf16
rounding must differ: the comparison sees the last bit).

8 verify rows per request over the given contexts, then the padding rows.
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.minimax_m3.experimental import envs
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_dcp,
    msa_dcp_fused4,
    msa_dcp_heads,
    msa_fp4,
)

PAGE, D, HL, G, TOPK, DCP, ROWS = 128, 128, 8, 2, 16, 4, 8
SCALE = D**-0.5


def step(ctx, pad, rng):
    reqs = len(ctx)
    max_seqs = max(reqs, 4)
    seq = np.add(ctx, ROWS)
    logical = -(-seq // (PAGE * DCP))
    # At least the kernels' pages per step: their DMA waits describe that
    # many pages of the cache.
    pages = max(int(logical.sum()) + 2, 128)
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


def mutated_module():
    """`msa_dcp_fused4` whose LSE merge skips the partials' bf16 rounding
    (the unfused program stores them in bf16)."""
    import types

    with open(msa_dcp_fused4.__file__) as f:
        src = f.read()
    old = "recv_o[r, h].astype(o_ref.dtype).astype(jnp.float32)"
    assert src.count(old) == 1
    src = src.replace(old, "recv_o[r, h].astype(jnp.float32)")
    mod = types.ModuleType("msa_dcp_fused4_mutated")
    exec(compile(src, "msa_dcp_fused4_mutated", "exec"), mod.__dict__)
    return mod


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
    cand = np.stack(cands)  # [dcp, T, G * 2 * topk]
    if "empty" in modes:
        # request 0: no rank selects anything (no rank attends: zero output);
        # request 1 (if any): only rank 0 selects (three dead partials).
        for g in range(G):
            s = slice(g * 2 * TOPK, g * 2 * TOPK + TOPK)
            b = slice(g * 2 * TOPK + TOPK, (g + 1) * 2 * TOPK)
            cand[:, :ROWS, s], cand[:, :ROWS, b] = -np.inf, -1
            if len(ctx) > 1:
                cand[1:, ROWS : 2 * ROWS, s] = -np.inf
                cand[1:, ROWS : 2 * ROWS, b] = -1
    cand = jnp.asarray(cand.reshape(DCP * num_tokens, -1))
    gathered = "gathered" in modes
    q_in = q if gathered else msa_fp4.rotate_queries(q)
    q_spec = P() if gathered else P(None, "dcp")
    scales = jnp.concatenate(scale)
    row0 = 0
    if "shared" in modes:
        # The layer's K/V rows at 4.. of a page whose other rows hold other
        # values (TPU_MINIMAX_M3_KV4_SHARED_SCALES).
        row0 = 4
        page = jnp.asarray(
            rng.uniform(0.5, 3.0, (scales.shape[0], 8 + row0, PAGE)), jnp.float32
        )
        scales = page.at[:, row0 : row0 + 2 * G].set(scales[:, : 2 * G])
    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    sh, rep = P("dcp"), P()
    ranks = jnp.arange(DCP, dtype=jnp.int32)
    kvs = jnp.concatenate(kv)

    def run(fn, cand, *, routed=False):
        def body(rank, q_, kv_, sc, c, sl, bt, cu):
            sc = msa_fp4.with_row0(sc, row0)
            if routed:
                return msa_dcp_heads.attend_and_merge(
                    rank, q_, kv_, sc, c, sl, bt, cu, dist,
                    axis="dcp", dcp=DCP, kv_head_replicas=1, sm_scale=SCALE,
                    topk=TOPK, decode_rows=ROWS, rs_out_precision=True,
                    interpret=True, q_gathered=gathered,
                )  # fmt: skip
            if fn == "ref":
                return msa_dcp_heads._dcp_attend(
                    q_, kv_, sc, c, sl, bt, cu, axis="dcp", rank=rank, dcp=DCP,
                    sm_scale=SCALE, topk=TOPK, rs_out_precision=True,
                    interpret=True, q_gathered=gathered, merge_a2a=True,
                )  # fmt: skip
            return fn(
                rank, q_, kv_, sc, c, sl, bt, cu, axis="dcp", dcp=DCP,
                sm_scale=SCALE, topk=TOPK, q_gathered=gathered, interpret=True,
            )  # fmt: skip

        out = jax.jit(
            jax.shard_map(
                body,
                mesh=mesh,
                in_specs=(sh, q_spec, sh, sh, sh, rep, rep, rep),
                out_specs=P(None, "dcp"),
                check_vma=False,
            )
        )(ranks, q_in, kvs, scales, cand, *meta)
        return np.asarray(out.astype(jnp.float32))

    fused = msa_dcp_fused4.fused_attend_and_merge
    want = run("ref", cand)
    got = run(fused, cand)
    real = np.arange(num_tokens) < num_real
    assert np.isfinite(want).all(), "non-finite"
    assert np.abs(want[real]).max() > 0, "all-zero output"
    differ = int((want != got).sum())
    assert differ == 0, f"differ {differ} of {want.size}"
    assert not got[~real].any(), "padding rows"
    if "empty" in modes:
        assert not got[:ROWS].any(), "a row nobody attended"
        if len(ctx) > 1:
            assert got[ROWS : 2 * ROWS].any()
    if "control" in modes:
        c = np.asarray(cand).copy().reshape(DCP, num_tokens, -1)
        for g in range(G):
            c[1, :, g * 2 * TOPK : g * 2 * TOPK + TOPK] = -np.inf
            c[1, :, g * 2 * TOPK + TOPK : (g + 1) * 2 * TOPK] = -1
        c = jnp.asarray(c.reshape(DCP * num_tokens, -1))
        alt = run(fused, c)
        assert not np.array_equal(alt, got), "control"
        assert np.array_equal(alt, run("ref", c)), "control differs"
    if "mutate" in modes:
        bad = run(mutated_module().fused_attend_and_merge, cand)
        assert np.abs(bad - want).max() < 0.05, "mutation too large"
        assert int((bad != want).sum()) > 0, "mutation not detected"
    if "route" in modes:
        calls = []

        def counted(*a, **kw):
            calls.append(1)
            return fused(*a, **kw)

        msa_dcp_fused4.fused_attend_and_merge = counted
        envs.environment_variables[msa_dcp_fused4.FUSED_ENV] = lambda: 0
        off = run(None, cand, routed=True)
        assert not calls, "flag off took the fused call"
        envs.environment_variables[msa_dcp_fused4.FUSED_ENV] = lambda: num_tokens - 8
        assert np.array_equal(run(None, cand, routed=True), off) and not calls
        envs.environment_variables[msa_dcp_fused4.FUSED_ENV] = lambda: num_tokens
        on = run(None, cand, routed=True)
        assert calls, "flag on missed the fused call"
        assert np.array_equal(on, got), "routed fused call"
        # off: the default bf16 reduce-scatter merge, close but not the same
        # rounding.
        assert np.abs(off - on).max() < 0.05
    print("OK")


if __name__ == "__main__":
    main()
