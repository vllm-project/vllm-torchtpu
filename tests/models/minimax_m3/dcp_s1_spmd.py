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
"""Worker of `test_msa_dcp_s1.py` on a 2-device CPU platform: the one-program
write + score + fused attention (`msa_dcp_s1.write_attend_merge`,
TPU_MINIMAX_M3_S1_ATTN_FUSE) against the served two-op path (the score op's
`msa_write_and_candidates_dcp` + `rotate_queries` per rank, then
`msa_dcp_fused.fused_attend_and_merge` in a ``shard_map``), bit for bit:
output, KV cache, index cache and scale pages.

    dcp_s1_spmd.py <ctx,ctx,...> <padding rows> [mode,mode,...]

modes: ``served`` (the c4 / c16 options: max-free softmax with the MXU mask,
TPU_MINIMAX_M3_DCP_FUSED_DECODE_OPT=rows+mt, the layer at row 6 of a shared
scale page), ``fault`` (the S1 program drops half of its candidates; the
check must fail), ``oproj=split|bf16`` (rung 1: the program ends in the o_proj
partial, against the two-op output through `msa_dcp_s1.o_proj_partial` per
rank on that rank's e4m3 block), ``faultscale`` (rung 1 skips the o_proj
channel scale; the check must fail), ``indexer`` (S1-K rung 2a,
TPU_MINIMAX_M3_S1_ATTN_INDEXER: the slot top-k runs inside the fused call;
both paths use the served slot depth 6, and the run asserts the in-kernel
path was traced).

8 verify rows per request over the given contexts, then the padding rows;
4-bit caches, different K / V / index rows and queries on each rank.
"""

import functools
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tests.models.minimax_m3.dcp_fused_spmd import step
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention_lse,
    msa_dcp,
    msa_dcp_fused,
    msa_dcp_s1,
    msa_fp4,
)

PAGE, D, HL, TOPK, DCP = 128, 128, 8, 16, 2
SCALE = D**-0.5


def main():
    modes = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    row0 = 0
    if "served" in modes:
        msa_attention_lse.configure_max_free(0.0, enabled=True, mxu_mask=True)
        os.environ[msa_dcp_fused.FUSED_OPT_ENV] = "rows+mt"
        row0 = 6
    indexer = "indexer" in modes
    traced = []
    if indexer:
        os.environ["TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS"] = "6"
        inner = msa_dcp_fused._kernel_with_candidates

        def counted(*a, **k):
            traced.append(1)
            return inner(*a, **k)

        msa_dcp_fused._kernel_with_candidates = counted
    ctx = [int(x) for x in sys.argv[1].split(",")]
    pad = int(sys.argv[2])
    rng = np.random.default_rng(len(ctx) * 11 + pad)
    num_tokens, num_real, meta, pages = step(ctx, pad, rng)
    t = num_tokens

    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape)).astype(jnp.bfloat16)

    def nib(width):
        return jnp.asarray(rng.integers(0, 16, (DCP * pages, PAGE, width)))

    def uniform(*shape):
        return jnp.asarray(rng.uniform(0.05, 0.2, shape), jnp.float32)

    # Global (rank-stacked) operands: rank r holds rows [r * n, (r + 1) * n).
    k, v, iq = (bf16(DCP * t, 1, D) for _ in range(3))
    ik = bf16(DCP * t, D)
    q = bf16(DCP * HL, t, D)  # head-major, not yet rotated
    kv = msa_fp4.pack_rows(nib(2 * D))
    index = msa_fp4.pack_rows(nib(D), scales=uniform(DCP * pages, PAGE))
    scale = jnp.asarray(rng.uniform(0.5, 3.0, (DCP * pages, 8, PAGE)), jnp.float32)
    dist = jnp.asarray([0, 0, len(ctx)], jnp.int32)
    hadamard = jnp.asarray(msa_fp4.hadamard(D), jnp.bfloat16)
    rank = jnp.arange(DCP, dtype=jnp.int32)
    oproj = next((m[6:] for m in modes if m.startswith("oproj=")), "")
    n_out = 768
    # Rank r's e4m3 o_proj block [HL * D, N] and power-of-two channel scale.
    w = jnp.asarray(rng.standard_normal((DCP * HL * D, n_out)) * 8).astype(
        jnp.float8_e4m3fn
    )
    w_scale = jnp.exp2(jnp.asarray(rng.integers(-12, -6, DCP * n_out), jnp.float32))

    mesh = Mesh(np.array(jax.devices()[:DCP]), ("dcp",))
    sh, rep = P("dcp"), P()
    kw = dict(dcp=DCP, sm_scale=SCALE, topk=TOPK, interpret=True)

    # The served path: the score op (one per rank, no mesh), then the fused
    # attention op over the pair.
    def per_rank(x, r, n):
        return x[r * n : (r + 1) * n]

    kv_o, ix_o, sc_o, cands, qr = [], [], [], [], []
    for r in range(DCP):
        out = msa_dcp.msa_write_and_candidates_dcp(
            per_rank(k, r, t), per_rank(v, r, t), per_rank(iq, r, t),
            per_rank(ik, r, t), per_rank(kv, r, pages), per_rank(index, r, pages),
            *meta, dist, topk=TOPK, init_blocks=1, local_blocks=1,
            rank=rank[r : r + 1], dcp=DCP,
            scale_cache=msa_fp4.with_row0(per_rank(scale, r, pages), row0),
            interpret=True,
        )  # fmt: skip
        kv_o.append(out[0])
        ix_o.append(out[1])
        sc_o.append(msa_fp4.pages_of(out[2]))
        cands.append(out[3])
        qr.append(msa_fp4.rotate_queries(per_rank(q, r, HL)))

    def fused_body(rk, qh, kv_c, cand, sl, bt, cu, sc, had):
        return msa_dcp_fused.fused_attend_and_merge(
            rk, qh, kv_c, cand, sl, bt, cu, msa_fp4.with_row0(sc, row0), had,
            axis="dcp", **kw,
        )  # fmt: skip

    want = jax.shard_map(
        fused_body,
        mesh=mesh,
        in_specs=(sh,) * 4 + (rep,) * 3 + (sh, rep),
        out_specs=sh,
        check_vma=False,
    )(
        rank, jnp.concatenate(qr), jnp.concatenate(kv_o), jnp.concatenate(cands),
        *meta, jnp.concatenate(sc_o), hadamard,
    )  # fmt: skip

    fault = "cand" if "fault" in modes else "scale" if "faultscale" in modes else ""
    body = functools.partial(
        msa_dcp_s1.write_attend_merge,
        axis="dcp",
        init_blocks=1,
        local_blocks=1,
        scale_row0=row0,
        oproj=oproj,
        indexer=indexer,
        _fault=fault,
        **kw,
    )
    tail, tail_specs = ((w, w_scale), (sh, sh)) if oproj else ((), ())
    got = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(sh,) * 7 + (rep,) * 4 + (sh,) * 2 + (rep,) + tail_specs,
        out_specs=(sh,) * 4,
        check_vma=False,
    )(k, v, iq, ik, kv, index, scale, *meta, dist, rank, q, hadamard, *tail)
    if oproj:
        # The served o_proj after the two-op path, rank by rank.
        want = jnp.concatenate(
            [
                msa_dcp_s1.o_proj_partial(
                    per_rank(want, r, t),
                    per_rank(w, r, HL * D),
                    per_rank(w_scale, r, n_out),
                    oproj,
                )
                for r in range(DCP)
            ]
        )

    if indexer:
        assert traced, "the in-kernel candidates path was not taken"
    want_all = (jnp.concatenate(kv_o), jnp.concatenate(ix_o), jnp.concatenate(sc_o), want)
    names = ("kv_cache", "index_cache", "scale_pages", "out")
    w_out = np.asarray(want.astype(jnp.float32))
    rows = np.arange(DCP * t) % t
    assert np.isfinite(w_out).all(), "non-finite"
    assert np.abs(w_out[rows < num_real]).max() > 0, "all-zero output"
    # The writes landed (the caches changed) and the other layers' scale rows
    # of the shared page are untouched.
    assert not np.array_equal(np.asarray(want_all[0]), np.asarray(kv)), "no KV write"
    differ = {}
    for name, a, b in zip(names, want_all, got):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and a.dtype == b.dtype, (name, a.shape, b.shape)
        if a.dtype == jnp.bfloat16:
            a, b = a.astype(np.float32), b.astype(np.float32)
        n = int((a != b).sum()) if a.dtype != np.uint8 else int((a != b).sum())
        if n:
            differ[name] = n
    if fault:
        assert "out" in differ, "fault not detected"
        print("OK fault detected", differ)
        return
    assert not differ, f"differ {differ}"
    print("OK")


if __name__ == "__main__":
    main()
