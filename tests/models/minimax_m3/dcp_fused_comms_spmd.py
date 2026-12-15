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
"""Worker of `test_dcp_fused_comms.py` on an 8-rank DCP mesh of CPU devices
(Pallas interpret mode): TPU_MINIMAX_M3_DCP_FUSED_COMMS against the DCP
heads path with the all-to-all merge, bit for bit, at the served geometry
(8 ranks = 4 KV heads x 2 replicas, 3 query heads a rank, 4-bit caches,
top-16, the served decode envs: one-call paired decode with packed ids,
qk8 from 16 tokens, e4m3 query gathers, candidate exchange from 128):

- ``got``: the query heads ride the K/V rows' one-shot Pallas gather
  (`msa_dcp_gather.all_gather_many`, head-major) and `attend_and_merge`
  takes them gathered; the head merge's exchange runs inside the attention
  call. It is also handed a recursive-halving merge table, and that merge
  must not be consulted (the fused merge dispatches ahead of it);
- ``ref``: this rank's rotated query heads, `attend_and_merge` with
  TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS=512 and no RH table.

    dcp_fused_comms_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``local`` (also the merge alone: this rank's heads, gathered by the
attention op's own route), ``empty`` (one request's rows select nothing on
any rank), ``e4m3`` (pre-rotated queries; the riding heads cross as e4m3
where `q_gather_fp8`, as `ops.msa` sends them), ``count`` (prints the DCP
collectives of each path's jaxpr: ``COUNT ... got=<n>``).
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jax_core
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention_lse,
    msa_dcp,
    msa_dcp_gather,
    msa_dcp_heads,
    msa_fp4,
)

# The served decode leg's MSA / DCP envs that shape this path.
SERVED = {
    "TPU_MINIMAX_M3_MSA_DECODE_ONE_CALL": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_WORK_LIST_KERNEL": "1",
    "TPU_MINIMAX_M3_MSA_DECODE_OPT": "pair+rows",
    "TPU_MINIMAX_M3_MSA_DECODE_QK8_MIN_TOKENS": "16",
    "TPU_MINIMAX_M3_MSA_DECODE_PACKED_IDS": "1",
    "TPU_MINIMAX_M3_DCP_PALLAS_GATHER": (
        "rows=1-512,shared=1-512,cand=1-512,q=1-48,kvq=1-48,skvq=1-96"
    ),
    "TPU_MINIMAX_M3_DCP_Q_GATHER_FP8": "1-48,128-512",
    "TPU_MINIMAX_M3_DCP_CAND_EXCHANGE": "128-512",
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_RH_I8_MIN_TOKENS": "0",
    "TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS": "96",
    "TPU_MINIMAX_M3_DCP_FUSED_COMMS": "",
}
PAGE, D, HL, DCP, REPS, TOPK, ROWS = 128, 128, 3, 8, 2, 16, 8
G = DCP // REPS
SCALE = D**-0.5
# The DCP collectives of a jaxpr: XLA collectives and one-shot Pallas calls.
XLA_COLLECTIVES = ("all_gather", "all_to_all", "psum", "psum_scatter", "reduce_scatter",
                   "ppermute", "all_gather_invariant")  # fmt: skip
PALLAS_COLLECTIVES = ("minimax_m3_msa_dcp_gather", "minimax_m3_msa_dcp_exchange_selection",
                      "minimax_m3_msa_dcp_merge_rh", "minimax_m3_msa_dcp_merge_direct",
                      "all_gather_small", "reduce_scatter_small")  # fmt: skip


def pin(**extra):
    os.environ.update(SERVED)
    os.environ.update(extra)
    msa_attention_lse.configure_max_free(60.0, enabled=True, mxu_mask=True)


def count_collectives(jaxpr) -> tuple[int, list]:
    """(count, names) of the DCP collectives of a closed jaxpr, recursing into
    every sub-jaxpr but the Pallas kernels'."""
    names = []

    def walk(j):
        for eqn in j.eqns:
            prim = eqn.primitive.name
            if prim == "pallas_call":
                name = str(eqn.params.get("name", ""))
                if any(name.startswith(p) for p in PALLAS_COLLECTIVES):
                    names.append(name)
                continue
            if prim in XLA_COLLECTIVES:
                names.append(prim)
            for sub in jax_core.jaxprs_in_params(eqn.params):
                walk(sub)

    walk(jaxpr.jaxpr)
    return len(names), names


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


def main():
    ctx = [int(x) for x in sys.argv[1].split(",")]
    pad = int(sys.argv[2])
    modes = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else set()
    pin()
    rng = np.random.default_rng(len(ctx) * 7 + pad)
    num_tokens, num_real, meta, pages = step(ctx, pad, rng)
    prerot = "e4m3" in modes

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    q = bf16(num_tokens, DCP * HL, D)
    k, v, iq = (bf16(num_tokens, G, D) for _ in range(3))
    ik = bf16(num_tokens, D)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    kv, scale, cands = [], [], []
    for r in range(DCP):
        nib = lambda w: jnp.asarray(rng.integers(0, 16, (pages, PAGE, w)))  # noqa: E731
        uni = lambda *s: jnp.asarray(rng.uniform(0.05, 0.2, s), jnp.float32)  # noqa: E731
        out = msa_dcp.msa_write_and_candidates_dcp(
            k, v, iq, ik, msa_fp4.pack_rows(nib(2 * G * D)),
            msa_fp4.pack_rows(nib(D), scales=uni(pages, D)), *meta, dist,
            topk=TOPK, init_blocks=1, local_blocks=1, rank=r, dcp=DCP,
            scale_cache=uni(pages, msa_fp4.scale_rows(G), PAGE), interpret=True,
        )  # fmt: skip
        kv.append(out[0])
        scale.append(out[2])
        cands.append(np.asarray(out[-1]))
    cand = np.stack(cands)  # [dcp, T, G * 2 * topk]
    if "empty" in modes:  # request 0: no rank selects anything
        for g in range(G):
            cand[:, :ROWS, g * 2 * TOPK : g * 2 * TOPK + TOPK] = -np.inf
            cand[:, :ROWS, g * 2 * TOPK + TOPK : (g + 1) * 2 * TOPK] = -1
    cand = jnp.asarray(cand.reshape(DCP * num_tokens, -1))
    # This rank's K/V rows (any bf16 [T / reps, 3D]) for the riding gather.
    rows = bf16(DCP * num_tokens // REPS, 3 * D)
    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    sh, rep, hs = P("dcp"), P(), P(None, "dcp")
    ranks = jnp.arange(DCP, dtype=jnp.int32)
    q_rot = msa_fp4.rotate_queries(q)
    args = (ranks, q_rot if prerot else q, q_rot, rows, jnp.concatenate(kv),
            jnp.concatenate(scale), cand, *meta)  # fmt: skip
    common = dict(axis="dcp", dcp=DCP, kv_head_replicas=REPS, sm_scale=SCALE, topk=TOPK,
                  decode_rows=ROWS, rs_out_precision=True, interpret=True,
                  queries_prerotated=prerot)  # fmt: skip
    # Any table: the fused merge must dispatch ahead of `merge_rh_wire`.
    rh_table = np.zeros((DCP, DCP), np.int32)

    def body(path, rank, q_, q_rot_, rows_, kv_, sc, c, sl, bt, cu):
        attend = lambda qq, **kw: msa_dcp_heads.attend_and_merge(  # noqa: E731
            rank, qq, kv_, sc, c, sl, bt, cu, dist, **common, **kw)
        if path in ("ref", "local"):
            kw = {"rh_table": rh_table} if path == "local" else {}
            return attend(q_rot_, **kw), jax.lax.all_gather(rows_, "dcp")[None]
        # "got": the heads ride the rows' gather, head-major (as e4m3 where
        # the step gathers them so: `ops.msa` `q_wire`).
        wire = q_
        if prerot and msa_dcp_heads.q_gather_fp8(num_tokens):
            wire = q_.astype(jnp.float8_e4m3fn)
        parts, q_parts = msa_dcp_gather.all_gather_many(
            (rows_, wire.transpose(1, 0, 2)), rank[0], axis="dcp", dcp=DCP, interpret=True
        )
        q_all = q_parts.reshape(-1, num_tokens, D).transpose(1, 0, 2)
        return attend(q_all, q_gathered=True, rh_table=rh_table), parts[None]

    def program(path):
        return jax.jit(
            jax.shard_map(
                lambda *a: body(path, *a),
                mesh=mesh,
                in_specs=(sh, hs, hs, sh, sh, sh, sh, rep, rep, rep),
                out_specs=(hs, sh),
                check_vma=False,
            )
        )

    def no_rh(out):
        raise AssertionError(f"merge_rh_wire consulted on a fused step {out.shape}")

    real_wire = msa_dcp_heads.merge_rh_wire

    def run(path, **envs):
        pin(**envs)
        msa_dcp_heads.merge_rh_wire = (
            no_rh if path in ("got", "local") and envs.get(
                "TPU_MINIMAX_M3_DCP_FUSED_COMMS") else real_wire
        )
        f = program(path)
        n, names = count_collectives(jax.make_jaxpr(f)(*args))
        out, gathered = f(*args)
        msa_dcp_heads.merge_rh_wire = real_wire
        return np.asarray(out.astype(jnp.float32)), np.asarray(gathered), n, names

    want, rows_want, n_ref, names_ref = run(
        "ref", TPU_MINIMAX_M3_DCP_HEADS_MERGE_A2A_MAX_TOKENS="512"
    )
    got, rows_got, n_got, names_got = run("got", TPU_MINIMAX_M3_DCP_FUSED_COMMS="1-512")
    real = np.arange(num_tokens) < num_real
    assert np.isfinite(want).all(), "non-finite"
    assert np.abs(want[real]).max() > 0, "all-zero output"
    differ = int((want != got).sum())
    assert differ == 0, f"differ {differ} of {want.size}"
    assert np.array_equal(rows_want.view(np.uint16), rows_got.view(np.uint16)), "rows"
    banned = ("all_to_all", "psum_scatter", "minimax_m3_msa_dcp_merge")
    assert not any(n.startswith(banned) for n in names_got), names_got
    if "empty" in modes:
        assert not got[:ROWS].any(), "a row nobody attended"
    if "local" in modes:
        alone, *_ = run("local", TPU_MINIMAX_M3_DCP_FUSED_COMMS="1-512")
        assert np.array_equal(alone, want), "merge alone"
    if "count" in modes:
        # The base path as the 1213 decode leg runs it on CPU (no RH table).
        _, _, n_base, names_base = run("ref")
        print(f"COUNT T={num_tokens} base={n_base} {names_base} | a2a={n_ref} {names_ref} "
              f"| got={n_got} {names_got}")  # fmt: skip
    print("OK")


if __name__ == "__main__":
    main()
