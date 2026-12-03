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
"""S1 of the decode megakernel: the attention side of a small 4-bit DCP-2
decode step as one program (TPU_MINIMAX_M3_S1_ATTN_FUSE).

The served decode path of a Full MSA layer (c4 / c16: DCP 2, one KV head,
4-bit caches, TPU_MINIMAX_M3_DCP_FUSED_DECODE_MAX_TOKENS) is two torch ops:

1. the score op: write this rank's K / V / index keys, score its blocks and
   pick its candidates (`msa_dcp.msa_write_and_candidates_dcp`), and rotate
   its queries (`msa_fp4.rotate_queries`);
2. the fused attention op (`msa_dcp_fused.fused_attend_and_merge`: query and
   candidate exchange, candidate merge, work list, sparse attention, partial
   exchange and LSE merge in one Pallas call).

Between them the caches, the packed candidates and the rotated queries cross
a torch op boundary: the three cache outputs are copied back into the torch
buffers and read again as the second op's operands, and the candidates and
queries are materialized in HBM as torch tensors. `write_attend_merge` runs
both halves in one ``shard_map`` body, so the candidates and the rotated
queries stay inside one XLA program (fusible with their consumers) and the
caches cross the boundary once, donated.

Every array op is the unfused path's own, in the same order, so the output,
the caches and the candidates are bitwise those of the two-op path.
"""

import jax

from vllm_torchtpu.models.minimax_m3.fp8_split import split_e4m3_matmul
from vllm_torchtpu import envs
from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_dcp, msa_dcp_fused, msa_fp4

FUSE_ENV = "TPU_MINIMAX_M3_S1_ATTN_FUSE"
OPROJ_ENV = "TPU_MINIMAX_M3_S1_ATTN_OPROJ"
# S1-K rung 2a: the slot top-k moves into the fused attention call.
INDEXER_ENV = "TPU_MINIMAX_M3_S1_ATTN_INDEXER"
# o_proj epilogues (rung 1), each the formula of the served o_proj it stands
# in for:
#   split: `fp8_split.split_e4m3_matmul` (MiniMaxM3Mxfp8LinearMethod.apply
#     at TPU_MINIMAX_M3_FP8_SPLIT_*_ROWS, the c4 decode path; the same JAX
#     function the served `pallas::minimax_m3_split_e4m3_matmul` op runs);
#   bf16: ``bf16(x @ bf16(w)) * s`` (`residual_ar.reference_matmul`, the
#     formula of op_b's `matmul_ar_norm`, TPU_MINIMAX_M3_FUSED_RESIDUAL_AR).
OPROJ_MODES = ("split", "bf16")


def o_proj_partial(x: jax.Array, w: jax.Array, w_scale: jax.Array, mode: str) -> jax.Array:
    """This rank's o_proj partial ``[T, N]`` of heads ``x [T, K]`` on its
    e4m3 weight block ``w [K, N]`` with channel scale ``w_scale [N]``."""
    if mode == "split":
        return split_e4m3_matmul(x, w, w_scale)
    if mode == "bf16":
        from vllm_torchtpu.kernels.collectives import residual_ar

        return residual_ar.reference_matmul(x, w, w_scale)
    raise ValueError(f"o_proj mode must be one of {OPROJ_MODES}, got {mode!r}")


def eligible(num_tokens: int, max_tokens: int, fused_max: int) -> bool:
    """Whether a decode step of `num_tokens` rows takes the one-program
    path: within the S1 cap and the fused attention call's own rule."""
    return (
        0 < num_tokens <= max_tokens
        and msa_dcp_fused.eligible(num_tokens, fused_max, dcp=2, kv_heads=1)
    )


def write_attend_merge(
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    scale_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    rank: jax.Array,
    q: jax.Array,
    hadamard: jax.Array,
    w: jax.Array | None = None,
    w_scale: jax.Array | None = None,
    *,
    axis: str,
    dcp: int,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    scale_row0: int = 0,
    interpret: bool = False,
    oproj: str = "",
    indexer: bool = False,
    _fault: str = "",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The score op then the fused attention op, inside one ``shard_map``
    body over `axis` (the DCP pair): this rank's ``k / v / index_q [T, 1,
    D]``, ``index_k [T, D]``, caches, step metadata, rank, head-major ``q
    [Hl, T, D]`` (not yet rotated) and the hadamard -> ``(kv_cache,
    index_cache, scale pages, out [T, Hl * D])``.

    `_fault` is for tests only: "cand" drops this rank's second candidate
    half before the attention (a negative control the bitwise check must
    catch); "scale" skips the o_proj channel scale.

    `oproj` (rung 1, `OPROJ_MODES`): ``out`` is this rank's o_proj partial
    ``[T, N]`` (before the TP all-reduce) of the merged heads on the e4m3
    o_proj block `w` and scale `w_scale`, in the same program.

    `indexer` (S1-K rung 2a, `INDEXER_ENV`): when the slot top-k applies,
    the fused attention call picks this rank's candidates from its block
    scores itself (no candidates kernel, no packed candidates in HBM); the
    same picks, so the same bits. `_fault` "cand" then corrupts the scores
    of the second half of the blocks instead (still a detectable change)."""
    kv_cache, index_cache, scale_cache, packed = msa_dcp.msa_write_and_candidates_dcp(
        k,
        v,
        index_q,
        index_k,
        kv_cache,
        index_cache,
        seq_lens,
        block_tables,
        cu_q_lens,
        distribution,
        topk=topk,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        rank=rank,
        dcp=dcp,
        scale_cache=msa_fp4.with_row0(scale_cache, scale_row0),
        interpret=interpret,
        scores_only=indexer,
    )
    pages = msa_fp4.pages_of(scale_cache)
    ikc = None
    if indexer:
        if packed[0] == "scores":
            _, scores, pos = packed
            if _fault == "cand":
                scores = scores * -1.0
            ikc = dict(
                scores=scores,
                pos=pos,
                block_size=msa.page_size(kv_cache),
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                depth=envs.TPU_MINIMAX_M3_DCP_CANDIDATES_SLOTS,
            )
            packed = None
        else:
            packed = packed[1]
    if _fault == "cand" and packed is not None:
        packed = packed.at[:, topk // 2 : topk].set(-jax.numpy.inf)
    out = msa_dcp_fused.fused_attend_and_merge(
        rank,
        msa_fp4.rotate_queries(q),
        kv_cache,
        packed,
        seq_lens,
        block_tables,
        cu_q_lens,
        msa_fp4.with_row0(pages, scale_row0),
        hadamard,
        axis=axis,
        dcp=dcp,
        sm_scale=sm_scale,
        topk=topk,
        interpret=interpret,
        in_kernel_candidates=ikc,
    )
    if oproj:
        if _fault == "scale":
            w_scale = jax.numpy.ones_like(w_scale)
        out = o_proj_partial(out, w, w_scale, oproj)
    return kv_cache, index_cache, pages, out
