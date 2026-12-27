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
"""MiniMax Sparse Attention with several KV heads on one rank.

`msa.msa_forward` serves one KV head per rank (TP >= the 4 KV heads). A rank
that holds ``G`` KV heads (decode DP attention: every head of the requests
it owns, `ops.msa_dp`; or a smaller TP group, e.g. a TP 1 pipeline stage)
runs this. The
DCP kernels (`msa_dcp`) already store and attend over ``G`` heads per rank
for a DCP group wider than a KV head's replicas; this runs them as a group
of one rank (``dcp = 1``, rank 0): every block is local, the local top-k
candidates are the selection, and the partial output of the one rank is the
output (no exchange, no LSE merge).

The cache rows are ``[K_0 | V_0 | ... | K_G-1 | V_G-1]`` plus the single
shared index-key head: the layout of a DCP rank that spans all ``G`` heads
(TP 8 / DCP 8 decode with 4 KV heads), so a 128-token block of this rank
has the same row layout as the decode rank that owns it.
"""

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp, msa_fp4


def msa_forward_local_heads(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    kv_cache: jax.Array,
    index_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    scale_cache: jax.Array | None = None,
    queries_prerotated: bool = False,
    interpret: bool = False,
    return_candidates: bool = False,
) -> tuple[jax.Array, ...]:
    """Write this step's K/V and index keys, select blocks per KV head,
    attend.

    Shapes: ``q [T, G * Hg, D]`` (KV head ``h`` owns query heads ``[h * Hg,
    (h + 1) * Hg)``), ``k``/``v``/``index_q [T, G, D]``, ``index_k [T, D]``.
    Returns ``(kv_cache, index_cache, out [T, G * Hg, D])``; with 4-bit
    caches pass their `scale_cache`, returned updated after `index_cache`.
    Rows that select no block (padding) come out zero. With
    `return_candidates` the packed candidates ``[T, G * 2 * topk]`` follow
    (MSA index reuse: a Shared layer attends over them).

    msa_local_heads_glue: the page-major kernel reads each KV head's queries
    from the whole q and writes one head-major out (no per-head q slices and
    no concatenate), and with 4-bit caches the lse mask, transpose and
    unrotation run as one Pallas pass to ``[T, G * Hg * D]`` rows.
    msa_local_heads_pairs_merge: one page-major call for all ``G`` KV heads
    (per MAX_CALL_TOKENS rows; one plan sort). Both default off, same bits.

    `queries_prerotated` (4-bit caches, pp_prefill_q_prerotate): ``q`` and
    ``index_q`` come already rotated (`msa_fp4.rotate_queries`, by the qk
    norm + rope kernel's ``rotate``), so neither is rotated here.
    """
    fp4 = scale_cache is not None
    written = msa_dcp.msa_write_and_candidates_dcp(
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
        rank=0,
        dcp=1,
        scale_cache=scale_cache,
        interpret=interpret,
        index_q_rotated=fp4 and queries_prerotated,
    )
    if fp4:
        kv_cache, index_cache, scale_cache, candidates = written
        q = msa_fp4.rotate_queries_unless(q, queries_prerotated)
    else:
        kv_cache, index_cache, candidates = written
    out = attend_local_heads(
        q,
        kv_cache,
        candidates,
        seq_lens,
        block_tables,
        cu_q_lens,
        num_kv_heads=k.shape[1],
        sm_scale=sm_scale,
        topk=topk,
        scale_cache=scale_cache,
        interpret=interpret,
    )
    extra = (candidates,) if return_candidates else ()
    if fp4:
        return kv_cache, index_cache, scale_cache, out, *extra
    return kv_cache, index_cache, out, *extra


def attend_local_heads(
    q: jax.Array,
    kv_cache: jax.Array,
    candidates: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    num_kv_heads: int,
    sm_scale: float,
    topk: int,
    scale_cache: jax.Array | None = None,
    interpret: bool = False,
) -> jax.Array:
    """The attention and output glue of `msa_forward_local_heads` over this
    step's ``candidates [T, G * 2 * topk]``: ``q [T, G * Hg, D]`` (rotated
    with 4-bit caches) -> ``out [T, G * Hg, D]`` (unrotated).

    msa_pairs_fused_epilogue (4-bit caches, msa_local_heads_pairs_merge):
    steps on the page-major kernel (msa_prefill_pairs_always) get out final
    from its finish (lse mask, unrotation, token-major rows), no glue here."""
    fp4 = scale_cache is not None
    glue = bool(model_plan.value("msa_local_heads_glue"))
    merge = bool(model_plan.value("msa_local_heads_pairs_merge"))
    heads_per_call = num_kv_heads if merge else 1 if glue else 0
    fused = fp4 and merge and bool(model_plan.value("msa_pairs_fused_epilogue"))
    out, lse = msa_dcp.msa_attend_dcp(
        q,
        kv_cache,
        candidates[None],
        seq_lens,
        block_tables,
        cu_q_lens,
        sm_scale=sm_scale,
        topk=topk,
        rank=0,
        dcp=1,
        scale_cache=scale_cache,
        interpret=interpret,
        pairs_heads_per_call=heads_per_call,
        pairs_fused_epilogue=fused,
    )
    if out.ndim == 2:  # the fused epilogue's final rows [T, G * Hg * D]
        return out.reshape(q.shape)
    if fp4 and glue:
        rows = msa_fp4.unrotate_head_major_rows_masked(out, lse)
        if rows is not None:
            return rows.reshape(q.shape)
    # Head-major partial of the one rank: the output. A row with no selected
    # block has lse -inf and an undefined partial.
    out = jnp.where((lse > -jnp.inf)[..., None], out, jnp.zeros_like(out))
    out = jnp.swapaxes(out, 0, 1)
    if fp4:
        out = msa_fp4.unrotate_output(out)
    return out
