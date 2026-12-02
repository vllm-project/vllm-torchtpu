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

from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_dcp_fused, msa_fp4

FUSE_ENV = "TPU_MINIMAX_M3_S1_ATTN_FUSE"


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
    *,
    axis: str,
    dcp: int,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    scale_row0: int = 0,
    interpret: bool = False,
    _fault: str = "",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The score op then the fused attention op, inside one ``shard_map``
    body over `axis` (the DCP pair): this rank's ``k / v / index_q [T, 1,
    D]``, ``index_k [T, D]``, caches, step metadata, rank, head-major ``q
    [Hl, T, D]`` (not yet rotated) and the hadamard -> ``(kv_cache,
    index_cache, scale pages, out [T, Hl * D])``.

    `_fault` is for tests only: "cand" drops this rank's second candidate
    half before the attention (a negative control the bitwise check must
    catch)."""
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
    )
    pages = msa_fp4.pages_of(scale_cache)
    if _fault == "cand":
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
    )
    return kv_cache, index_cache, pages, out
