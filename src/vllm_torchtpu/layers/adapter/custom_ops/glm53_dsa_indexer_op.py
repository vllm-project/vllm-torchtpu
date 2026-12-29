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
"""The GLM-5.3-Flash kpool sparse-attention indexer as one JAX op per layer.

One call does, for every token of the step:

1. Pool completion: for rows with ``pos % 4 == 3`` the four (k, gate) rows of
   the pool come from this batch or from the tail ring of the block holding
   the pool, are softmax-pooled, rotated and quantized, and the packed record
   is written to the layer's Index-K pages.
2. Tail ring: every row's raw (k, gate) is stashed in its block's ring.
3. Scoring: FWHT + ue8m0 FP8 queries against the visible pools,
   ``sum_h relu(q.k) * w`` in fp32.
4. Selection: top-512 pools, expanded to tokens plus the trailing incomplete
   pool, prefix-packed into ``[T, 2176]`` rows of logical token positions.

Index-K records, the ring and (for KDA blocks) the KDA conv state share the
``aux`` owner of the layer's pool region (see ``glm53_dsa_pool_layout``). The
op donates ``aux`` and updates it in place. Pools never straddle a block
(``block_size % 4 == 0``), so a pool's ring entries always live in the block
of the token that completes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.glm53_dsa_pool_layout import Glm53DsaPoolLayout
from vllm_torchtpu.kernels.glm53_dsa import kpool, selection
from vllm_torchtpu.kernels.index_selection.fp8.cache import (
    PackedFP8Layout,
    write_fp8_record_words,
)
from vllm_torchtpu.kernels.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)

# Queries per scorer call during prefill: bounds the [rows, pools] fp32 score
# block (256 x 50K pools at 200K context is 51 MB). Unroll at most 16 chunks in
# Python (widening the chunk above 4096 tokens) so `streaming_topk` never sits
# inside an HLO `while` loop (`sparse_core/lowering_emitter` requires top-level
# `block_order` buffers when `score_width > 16384`).
_PREFILL_QUERY_CHUNK = 256
_PREFILL_MAX_CHUNKS = 16


@dataclass(frozen=True)
class Glm53DsaIndexerSpec:
    """Static shape of one layer's indexer op."""

    layout: Glm53DsaPoolLayout
    num_heads: int
    head_dim: int
    topk_pools: int
    max_model_len: int
    query_size: int

    @property
    def kpool(self) -> int:
        return self.layout.kpool

    @property
    def topk_width(self) -> int:
        return kpool.topk_buffer_width(self.topk_pools * self.kpool, self.kpool)

    @property
    def dense_len(self) -> int:
        """Sequences up to this length select every token."""
        return self.topk_pools * self.kpool + self.kpool - 1

    def score_width(self, pages_per_seq: int) -> int:
        """Pool columns scored per row, covered by the block table."""
        pools = -(-self.max_model_len // self.kpool)
        pools = -(-pools // 16) * 16
        return min(pools, pages_per_seq * self.layout.index_k_records)


def index_k_layout(layout: Glm53DsaPoolLayout, num_blocks: int) -> PackedFP8Layout:
    """Index-K pages inside ``aux``: one page of all the block's pools."""
    return PackedFP8Layout(
        pages=num_blocks,
        page_stride=layout.aux_rows,
        page_offset=0,
        page_size=layout.index_k_records,
    )


def _ring_rows(k: jax.Array, gate: jax.Array) -> jax.Array:
    """``[T, 128]`` bf16 k and gate -> one ``[T, 128]`` uint32 ring row each."""
    both = jnp.concatenate((k, gate), axis=-1).astype(jnp.bfloat16)
    return jax.lax.bitcast_convert_type(both.reshape(*k.shape[:-1], -1, 2), jnp.uint32)


def _split_ring_rows(rows: jax.Array) -> tuple[jax.Array, jax.Array]:
    both = jax.lax.bitcast_convert_type(rows, jnp.bfloat16).reshape(
        *rows.shape[:-1], -1
    )
    half = both.shape[-1] // 2
    return both[..., :half], both[..., half:]


def glm53_dsa_indexer_core(
    aux: jax.Array,
    q: jax.Array,
    k: jax.Array,
    gate: jax.Array,
    weights: jax.Array,
    ape: jax.Array,
    positions: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    spec: Glm53DsaIndexerSpec,
    use_kernels: bool | None = None,
    scorer_interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Write this step's pools and ring entries, then select token rows.

    Args:
        aux: ``[num_blocks, aux_rows, 128]`` uint32 Index-K + ring owner.
        q: ``[T, H, 128]`` bf16 indexer queries.
        k: ``[T, 128]`` bf16 LayerNorm'd keys.
        gate: ``[T, 128]`` bf16 pool gate scores.
        weights: ``[T, H]`` fp32 head gate ``H_fp32 @ wp_fp32``.
        ape: ``[kpool, 128]`` fp32 pool position bias.
        positions: ``[T]`` int32 token positions.
        seq_lens: ``[S]`` int32 per-request lengths including this step.
        block_tables: ``[S * pages_per_seq]`` int32 manager block ids.
        query_start_loc: ``[S + 1]`` int32.
        request_distribution: ``[3]`` int32, ``[2]`` is the request count.
        use_kernels: Use the TPU scorer and SparseCore top-k (default: on TPU).

    Returns:
        ``(aux, rows)``; ``rows`` is ``[T, topk_width]`` int32 logical token
        positions, prefix-packed and -1 padded. Padding rows get ``[0]``.
    """
    layout = spec.layout
    kp = spec.kpool
    if use_kernels is None:
        use_kernels = jax.default_backend() == "tpu"
    tokens = q.shape[0]
    num_blocks = aux.shape[0]
    num_seqs_cap = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // num_seqs_cap
    table = block_tables.reshape(num_seqs_cap, pages_per_seq)

    rows_idx = jnp.arange(tokens, dtype=jnp.int32)
    request = jnp.clip(
        jnp.searchsorted(query_start_loc, rows_idx, side="right").astype(jnp.int32) - 1,
        0,
        num_seqs_cap - 1,
    )
    num_seqs = jnp.clip(request_distribution[2], 0, num_seqs_cap)
    valid = rows_idx < query_start_loc[num_seqs]
    pos = jnp.where(valid, positions, -1)
    page = jnp.clip(jnp.maximum(pos, 0) // layout.block_size, 0, pages_per_seq - 1)
    block = jnp.where(valid, table[request, page], -1)
    block = jnp.where((block >= 0) & (block < num_blocks), block, -1)

    # 1. Pool completion, reading earlier tokens from this block's ring.
    def read_ring(slots: jax.Array, phys: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _split_ring_rows(aux[slots, layout.ring_row0 + phys])

    slot_k, slot_gate = kpool.gather_pool_tokens_from(
        k, gate, pos, block, read_ring, layout.ring_size, kp
    )
    complete = kpool.kpool_complete(pos, block, kp)
    pooled = kpool.pool_compress(slot_k, slot_gate, ape)
    words = kpool.pack_index_records(*kpool.ue8m0_quantize(pooled))
    record = jnp.where(
        complete,
        block * layout.index_k_records + (pos // kp) % layout.index_k_records,
        -1,
    )

    # 2. Ring stash: the latest row per (block, ring entry) wins.
    write = kpool.ring_write_mask(pos, block, num_blocks, layout.ring_size)
    ring_block = jnp.where(write, block, num_blocks)
    ring_row = layout.ring_row0 + jnp.mod(pos, layout.ring_size)
    aux = aux.at[ring_block, ring_row].set(_ring_rows(k, gate), mode="drop")

    # Records go to rows [0, index_k_rows) of each block; disjoint from the ring.
    # The writer and the scorer take the uint32 owner as is: an s32 view of it
    # compiles to a copy of the whole pool on each side of the writer.
    banks = aux.reshape(num_blocks * layout.aux_rows, aux.shape[-1])
    ik_layout = index_k_layout(layout, num_blocks)
    (banks,) = write_fp8_record_words((banks,), record, words, ik_layout)
    aux = banks.reshape(aux.shape)

    # 3-4. Score the visible pools and select.
    lengths = jnp.where(valid, kpool.visible_pools(pos, seq_lens[request], kp), 0)
    width = spec.topk_width
    causal = kpool.causal_token_rows(pos, width)

    def sparse_rows() -> jax.Array:
        q8, q_scale = kpool.quantize_query(q)
        w = kpool.indexer_weights(weights, q_scale)
        ones = jnp.ones_like(w)
        score_width = spec.score_width(pages_per_seq)
        clipped = jnp.minimum(lengths, score_width)
        if not use_kernels:
            scores = selection.paged_index_scores_reference(
                q8,
                banks,
                w,
                clipped,
                table,
                query_start_loc=query_start_loc,
                max_model_len=score_width,
                q_scale=ones,
                cache_layout=ik_layout,
            )
            ids = selection.select_pools(scores, clipped, spec.topk_pools)
            return kpool.expand_pools_and_append_tail(ids, pos, kpool=kp, width=width)
        # `fp8_paged_mqa_logits` walks `query_start_loc` until `start >= end`.
        # vLLM sets `query_start_loc[num_seqs:] = valid_end`, which is `< tokens`
        # whenever a step is padded to a compile bucket; place `[valid_end,
        # tokens)` on a trailing `-1` block-table row (`live_tiles == 0`) so the
        # scorer advances past `valid_end` to `end` instead of spinning.
        valid_end = jnp.clip(query_start_loc[num_seqs], 0, tokens)
        seq_slots = jnp.arange(num_seqs_cap + 1, dtype=jnp.int32)
        capped_offsets = jnp.where(
            seq_slots <= num_seqs,
            jnp.clip(query_start_loc, 0, valid_end),
            valid_end,
        )
        scorer_offsets = jnp.concatenate(
            (capped_offsets, jnp.asarray([tokens], dtype=jnp.int32))
        )
        scorer_table = jnp.pad(table, ((0, 1), (0, 0)), constant_values=-1)
        scorer_query_size = max(spec.query_size, 4) if tokens > 64 else spec.query_size
        use_sc = not scorer_interpret
        chunk = max(_PREFILL_QUERY_CHUNK, -(-tokens // _PREFILL_MAX_CHUNKS))
        chunk = -(-chunk // 16) * 16
        if tokens <= chunk:
            scores = fp8_paged_mqa_logits(
                q8,
                banks,
                w,
                clipped,
                scorer_table,
                query_start_loc=scorer_offsets,
                max_model_len=score_width,
                q_scale=ones,
                query_size=scorer_query_size,
                cache_layout=ik_layout,
                query_start=0,
                query_count=tokens,
                fp32_head_reduce=True,
                interpret=scorer_interpret,
            )
            ids = selection.select_pools(
                scores, clipped, spec.topk_pools, use_sparsecore=use_sc
            )
            return kpool.expand_pools_and_append_tail(ids, pos, kpool=kp, width=width)
        out = jnp.full((tokens, width), -1, jnp.int32)
        for start in range(0, tokens, chunk):
            q_start = jnp.int32(start)
            if start > 0:
                out, q_start = jax.lax.optimization_barrier((out, q_start))
            cur = min(chunk, tokens - start)
            scores = fp8_paged_mqa_logits(
                q8,
                banks,
                w,
                clipped,
                scorer_table,
                query_start_loc=scorer_offsets,
                max_model_len=score_width,
                q_scale=ones,
                query_size=scorer_query_size,
                cache_layout=ik_layout,
                query_start=q_start,
                query_count=cur,
                fp32_head_reduce=True,
                interpret=scorer_interpret,
            )
            lens = clipped[start : start + cur]
            ids = selection.select_pools(
                scores, lens, spec.topk_pools, use_sparsecore=use_sc
            )
            chunk_rows = kpool.expand_pools_and_append_tail(
                ids,
                pos[start : start + cur],
                kpool=kp,
                width=width,
            )
            out = out.at[start : start + cur].set(chunk_rows)
        return out

    max_len = jnp.max(jnp.where(valid, pos + 1, 0))
    rows = jax.lax.cond(max_len <= spec.dense_len, lambda: causal, sparse_rows)
    # Sparse MLA needs at least one key per row; padding rows read token 0.
    first = jnp.arange(width, dtype=jnp.int32)[None, :] == 0
    rows = jnp.where(valid[:, None], rows, jnp.where(first, 0, -1))
    return aux, rows


def build_glm53_dsa_indexer_op(prefix: str, spec: Glm53DsaIndexerSpec):
    """The torch-level indexer op of one layer; donates and updates ``aux``.

    Returns ``impl(aux, q, k, gate, weights, ape, positions, seq_lens,
    block_tables, query_start_loc, request_distribution) -> rows``.
    """

    def core(
        aux: jax.Array,
        q: jax.Array,
        k: jax.Array,
        gate: jax.Array,
        weights: jax.Array,
        ape: jax.Array,
        positions: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return glm53_dsa_indexer_core(
            aux,
            q,
            k,
            gate,
            weights,
            ape,
            positions,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            spec=spec,
        )

    op_name = f"pallas::glm53_dsa_indexer_{prefix.replace('.', '_')}"
    op_name += f"_k{spec.layout.num_speculative_tokens}_b{spec.layout.block_size}"
    jax_op = pallas.jax_op(op_name, core, donate_argnums=(0,))

    def _fake(aux, q, *args, **kwargs):
        return torch.empty_like(aux), torch.empty(
            (q.shape[0], spec.topk_width), dtype=torch.int32, device=q.device
        )

    jax_op.register_fake(_fake)

    def impl(
        aux: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        gate: torch.Tensor,
        weights: torch.Tensor,
        ape: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> torch.Tensor:
        new_aux, rows = jax_op(
            aux,
            q,
            k,
            gate,
            weights,
            ape,
            positions,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        aux.copy_(new_aux)
        return rows

    impl.jax_core = core  # type: ignore[attr-defined]
    impl.donate_argnums = (0,)  # type: ignore[attr-defined]
    impl.op_name = op_name  # type: ignore[attr-defined]
    return impl
