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
"""The GLM-5.3-Flash kpool sparse-attention indexer as JAX ops, two per layer.

For every token of the step, the write op does 1-2 and the select op 3-4:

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
write op donates ``aux`` and updates it in place. Pools never straddle a block
(``block_size % 4 == 0``), so a pool's ring entries always live in the block
of the token that completes it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import torch
from jax.sharding import Mesh, PartitionSpec
from torch_tpu._internal import pallas

from vllm_torchtpu.glm53_dsa_pool_layout import Glm53DsaPoolLayout
from vllm_torchtpu.kernels.collectives import small_all_gather
from vllm_torchtpu.kernels.glm53_dsa import (
    expand_rows,
    key_write,
    kpool,
    pool_sort,
    selection,
)
from vllm_torchtpu.kernels.glm53_dsa.query_quant import quantize_query_weights
from vllm_torchtpu.kernels.index_selection.fp8.cache import (
    PackedFP8Layout,
    write_fp8_record_words,
)
from vllm_torchtpu.kernels.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)

# Queries per scorer call during prefill: bounds the [rows, pools] fp32 score
# blocks, two of them live at once (256 x 50K pools at 200K context is 51 MB
# each, proportionally more for a widened chunk). Unroll at most 16 chunks in
# Python (widening the chunk to local / 16 rows above 4096 tokens) so
# `streaming_topk` never sits inside an HLO `while` loop
# (`sparse_core/lowering_emitter` requires top-level `block_order` buffers
# when `score_width > 16384`).
_PREFILL_QUERY_CHUNK = 256
_PREFILL_MAX_CHUNKS = 16
# Scorer query tiles of a prefill step's first chunk and of the later ones
# (see glm53_dsa_indexer_select).
_PREFILL_QUERY_TILE = 16
_PREFILL_LATER_QUERY_TILE = 32
# Rows per block a prefill step deals round-robin to the TP shards.
_PREFILL_DEAL_ROWS = 8
# Rows up to which a [rows, rows] compare finds query-group starts faster than a sort.
_COMPARE_ALL_ROWS = 1024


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


class _StepRows(NamedTuple):
    table: jax.Array
    request: jax.Array
    num_seqs: jax.Array
    valid: jax.Array
    pos: jax.Array
    block: jax.Array


def _step_rows(
    tokens: int,
    num_blocks: int,
    positions: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    layout: Glm53DsaPoolLayout,
) -> _StepRows:
    """Each row's request, validity, masked position and physical block."""
    num_seqs_cap = seq_lens.shape[0]
    pages_per_seq = block_tables.shape[0] // num_seqs_cap
    table = block_tables.reshape(num_seqs_cap, pages_per_seq)
    rows_idx = jnp.arange(tokens, dtype=jnp.int32)
    # One fused compare-and-count; the default binary search lowers to a chain
    # of tiny gathers that runs once per layer and call.
    starts = jnp.searchsorted(
        query_start_loc, rows_idx, side="right", method="compare_all"
    )
    request = jnp.clip(
        starts.astype(jnp.int32) - 1,
        0,
        num_seqs_cap - 1,
    )
    num_seqs = jnp.clip(request_distribution[2], 0, num_seqs_cap)
    valid = rows_idx < query_start_loc[num_seqs]
    pos = jnp.where(valid, positions, -1)
    page = jnp.clip(jnp.maximum(pos, 0) // layout.block_size, 0, pages_per_seq - 1)
    block = jnp.where(valid, table[request, page], -1)
    block = jnp.where((block >= 0) & (block < num_blocks), block, -1)
    return _StepRows(table, request, num_seqs, valid, pos, block)


def max_ring_writes(tokens: int, num_seqs: int, layout: Glm53DsaPoolLayout) -> int:
    """Most rows :func:`kpool.ring_write_mask` can keep in one step.

    Requires what vLLM's batch layout gives: a request's rows hold consecutive
    positions. ``n`` of them then touch at most ``n // block_size + 2`` blocks,
    and a block keeps at most ``ring_size`` rows.
    """
    return layout.ring_size * (tokens // layout.block_size + 2 * num_seqs)


def glm53_dsa_indexer_write(
    aux: jax.Array,
    k: jax.Array,
    gate: jax.Array,
    ape: jax.Array,
    positions: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    spec: Glm53DsaIndexerSpec,
    use_kernels: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Write this step's completed pools and ring entries into ``aux``.

    Args:
        aux: ``[num_blocks, aux_rows, 128]`` uint32 Index-K + ring owner.
        k: ``[T, 128]`` bf16 LayerNorm'd keys.
        gate: ``[T, 128]`` bf16 pool gate scores.
        ape: ``[kpool, 128]`` fp32 pool position bias.
        positions: ``[T]`` int32 token positions.
        seq_lens: ``[S]`` int32 per-request lengths including this step.
        block_tables: ``[S * pages_per_seq]`` int32 manager block ids.
        query_start_loc: ``[S + 1]`` int32.
        request_distribution: ``[3]`` int32, ``[2]`` is the request count.
        use_kernels: Use the TPU kernel :func:`key_write.write_pool_keys` for
            the steps it supports (default: on TPU); otherwise the XLA ops
            below, which it matches bit for bit on TPU.
        interpret: Run the kernel in interpret mode (CPU tests).

    Returns:
        The updated ``aux``.
    """
    layout = spec.layout
    kp = spec.kpool
    num_blocks = aux.shape[0]
    tokens = k.shape[0]
    if use_kernels is None:
        use_kernels = jax.default_backend() == "tpu"
    step = _step_rows(
        tokens,
        num_blocks,
        positions,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        layout,
    )
    pos, block = step.pos, step.block
    if use_kernels and key_write.supports(layout, tokens, query_start_loc.shape[0] - 1):
        return key_write.write_pool_keys(
            aux,
            k,
            gate,
            ape,
            pos,
            block,
            query_start_loc,
            step.num_seqs.reshape(1),
            layout=layout,
            interpret=interpret,
        )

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
    ring_block = block
    ring_row = layout.ring_row0 + jnp.mod(pos, layout.ring_size)
    ring_words = _ring_rows(k, gate)
    stash_rows = max_ring_writes(tokens, step.table.shape[0], layout)
    if stash_rows < tokens:
        # XLA scatters one update row at a time, dropped rows included: scatter
        # only the (at most `stash_rows`) rows that write, in row order.
        rows_idx = jnp.arange(tokens, dtype=jnp.int32)
        picked = jnp.sort(jnp.where(write, rows_idx, tokens))[:stash_rows]
        write = picked < tokens
        picked = jnp.minimum(picked, tokens - 1)
        ring_block, ring_row = ring_block[picked], ring_row[picked]
        ring_words = ring_words[picked]
    ring_block = jnp.where(write, ring_block, num_blocks)
    aux = aux.at[ring_block, ring_row].set(ring_words, mode="drop")

    # Records go to rows [0, index_k_rows) of each block; disjoint from the ring.
    # The writer and the scorer take the uint32 owner as is: an s32 view of it
    # compiles to a copy of the whole pool on each side of the writer.
    banks = aux.reshape(num_blocks * layout.aux_rows, aux.shape[-1])
    (banks,) = write_fp8_record_words(
        (banks,), record, words, index_k_layout(layout, num_blocks)
    )
    return banks.reshape(aux.shape)


def glm53_dsa_indexer_select(
    aux: jax.Array,
    q: jax.Array,
    weights: jax.Array,
    positions: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    spec: Glm53DsaIndexerSpec,
    row_axis: str | None = None,
    row_shards: int = 1,
    row_index: jax.Array | None = None,
    keep_local_rows: bool = False,
    use_kernels: bool | None = None,
    scorer_interpret: bool = False,
) -> jax.Array:
    """Score the visible pools of ``aux`` and select each row's tokens.

    Args:
        aux: ``[num_blocks, aux_rows, 128]`` uint32 owner holding this step's
            Index-K records (after :func:`glm53_dsa_indexer_write`).
        q: ``[T, H, 128]`` bf16 indexer queries.
        weights: ``[T, H]`` fp32 head gate ``H_fp32 @ wp_fp32``.
        positions, seq_lens, block_tables, query_start_loc,
            request_distribution: As for :func:`glm53_dsa_indexer_write`.
        row_axis: Inside ``shard_map`` over identical inputs, the mesh axis
            whose devices each select ``1 / row_shards`` of the rows and
            all-gather the selected pools; None selects every row here.
        row_shards: Size of ``row_axis``.
        row_index: ``[1]`` int32, this device's position on ``row_axis``. It
            comes in as data: ``lax.axis_index`` lowers to ``partition-id``,
            which torch_tpu's SPMD recompile of the module rejects.
        keep_local_rows: With a row-sharded select, skip the all-gather:
            only this device's rows are selected, the others hold the padding
            row. For a consumer that reads this device's rows alone (the
            row-split sparse MLA, ``sparse_mla_nope_row_split_attention``).
        use_kernels: Use the TPU query quantizer, scorer and SparseCore top-k
            (default: on TPU).
        scorer_interpret: Run the Pallas kernels in interpret mode (CPU tests).

    Returns:
        ``[T, topk_width]`` int32 logical token positions, prefix-packed and -1
        padded. Padding rows get ``[0]``.
    """
    layout = spec.layout
    kp = spec.kpool
    if use_kernels is None:
        use_kernels = jax.default_backend() == "tpu"
    tokens = q.shape[0]
    num_blocks = aux.shape[0]
    step = _step_rows(
        tokens,
        num_blocks,
        positions,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        layout,
    )
    table, request, num_seqs, valid, pos = step[:5]
    num_seqs_cap, pages_per_seq = table.shape
    banks = aux.reshape(num_blocks * layout.aux_rows, aux.shape[-1])
    ik_layout = index_k_layout(layout, num_blocks)
    lengths = jnp.where(valid, kpool.visible_pools(pos, seq_lens[request], kp), 0)
    width = spec.topk_width
    selected = spec.topk_pools

    # This device selects `local` of the rows; a bucket the shards do not
    # divide is selected whole on every device.
    sharded = row_axis is not None and row_shards > 1 and tokens % row_shards == 0
    local = tokens // row_shards if sharded else tokens
    shard = jnp.int32(0)
    if sharded:
        assert row_index is not None, "a row-sharded select needs its row_index"
        shard = row_index[0].astype(jnp.int32)
    # A step that can be all one-row requests (a decode bucket) scores one
    # query per tile: a lone row in a tile of 8 costs ~1.3x a tile of its own,
    # while prefill rows need larger tiles (one-query tiles measured 4x slower
    # on two 128-row requests). Measured up to 256 rows. Larger steps score in
    # tiles of _PREFILL_QUERY_TILE, and their chunks after the first, which
    # the one-row requests a step leads with never reach, in tiles of
    # _PREFILL_LATER_QUERY_TILE: the scorer's cost per tile is mostly fixed,
    # but a one-row request still costs a whole tile.
    decode_bucket = tokens <= max(64, min(num_seqs_cap, 256))
    scorer_query_size = (
        spec.query_size if decode_bucket else max(spec.query_size, _PREFILL_QUERY_TILE)
    )
    # Prefill steps deal the rows to the shards in blocks of _PREFILL_DEAL_ROWS,
    # round-robin (shard s holds blocks s, s + row_shards, ...), so the one-row
    # requests a step leads with (decode rows) spread over the shards (a block
    # of a larger query tile would put twice as many on each of half as many
    # shards: the first chunk's scorer measured 64.8 vs ~52 us). Decode
    # buckets keep one contiguous block per shard, as does a consumer of only
    # this device's rows: a dealt block's bookkeeping depends on the row index,
    # a per-layer input, so XLA repeats it in every layer (measured slower at
    # c4 than the ~1 us of balance it buys there).
    block = local
    dealt = sharded and not keep_local_rows and not decode_bucket
    if dealt and local % _PREFILL_DEAL_ROWS == 0:
        block = _PREFILL_DEAL_ROWS
    row_start = shard * local

    def local_rows(x: jax.Array) -> jax.Array:
        """This device's rows of a ``[tokens, ...]`` array, in step order."""
        if not sharded:
            return x
        blocks = x.reshape(local // block, row_shards, block, *x.shape[1:])
        mine = jax.lax.dynamic_index_in_dim(blocks, shard, axis=1, keepdims=False)
        return mine.reshape(local, *x.shape[1:])

    def step_rows(x: jax.Array) -> jax.Array:
        """Shard-major ``[row_shards * local, ...]`` rows back in step order."""
        blocks = x.reshape(row_shards, local // block, block, *x.shape[1:])
        return jnp.swapaxes(blocks, 0, 1).reshape(tokens, *x.shape[1:])

    def quantized(q_rows: jax.Array, w_rows: jax.Array) -> tuple[jax.Array, jax.Array]:
        if use_kernels:
            # Equal to the XLA path as XLA:TPU compiles it (excess precision on).
            return quantize_query_weights(q_rows, w_rows, interpret=scorer_interpret)
        q8, q_scale = kpool.quantize_query(q_rows)
        return q8, kpool.indexer_weights(w_rows, q_scale)

    def sparse_packed() -> jax.Array:
        score_width = spec.score_width(pages_per_seq)
        clipped = jnp.minimum(lengths, score_width)
        local_pos = local_rows(pos)
        if not use_kernels:
            q8, w = quantized(q, weights)
            scores = selection.paged_index_scores_reference(
                q8,
                banks,
                w,
                clipped,
                table,
                query_start_loc=query_start_loc,
                max_model_len=score_width,
                q_scale=jnp.ones_like(w),
                cache_layout=ik_layout,
            )
            ids = local_rows(selection.select_pools(scores, clipped, selected))
            return kpool.pack_pools(ids, local_pos, kpool=kp)
        q8, w = quantized(local_rows(q), local_rows(weights))
        local_clipped = local_rows(clipped)
        if block < local:
            # Dealt rows: the scorer sees this device's rows as a step of their
            # own, one query group per run of rows of one request (it steps
            # through the groups one at a time), the padding rows in a trailing
            # group with no pages.
            scorer_lengths, first_row = local_clipped, 0
            owner = jnp.where(local_rows(valid), local_rows(request), num_seqs_cap)
            new_group = jnp.concatenate((jnp.ones((1,), bool), owner[1:] != owner[:-1]))
            group = jnp.cumsum(new_group.astype(jnp.int32)) - 1
            # At most one group per request plus the padding group: the scorer
            # steps through every slot past the last group at a call's end.
            groups = min(local, num_seqs_cap + 1)
            slots = jnp.arange(groups + 1, dtype=jnp.int32)
            scorer_offsets = jnp.searchsorted(
                group,
                slots,
                side="left",
                method="compare_all" if local <= _COMPARE_ALL_ROWS else "sort",
            ).astype(jnp.int32)
            group_owner = jnp.where(
                slots[:-1] <= group[-1],
                owner[jnp.minimum(scorer_offsets[:-1], local - 1)],
                num_seqs_cap,
            )
            scorer_table = jnp.pad(table, ((0, 1), (0, 0)), constant_values=-1)[
                group_owner
            ]
        else:
            # One block: the scorer reads it at its step rows, so its offsets
            # and table depend on the step alone, not on the row index (a
            # per-layer input), and XLA builds them once for every layer.
            scorer_lengths, first_row = clipped, row_start
            if sharded:
                q8 = jax.lax.dynamic_update_slice_in_dim(
                    jnp.zeros(q.shape, q8.dtype), q8, row_start, axis=0
                )
                w = jax.lax.dynamic_update_slice_in_dim(
                    jnp.zeros(weights.shape, w.dtype), w, row_start, axis=0
                )
            # Every scheduled request owns a row: request slots past the first
            # `tokens` are empty, and the scorer would step through each.
            groups = min(tokens, num_seqs_cap)
            valid_end = jnp.clip(query_start_loc[num_seqs], 0, tokens)
            slots = jnp.arange(groups + 1, dtype=jnp.int32)
            # `[valid_end, tokens)` goes on a trailing group with no pages, so
            # the scorer advances past it to `tokens` instead of spinning.
            scorer_offsets = jnp.concatenate(
                (
                    jnp.where(
                        slots <= num_seqs,
                        jnp.clip(query_start_loc[: groups + 1], 0, valid_end),
                        valid_end,
                    ),
                    jnp.asarray([tokens], dtype=jnp.int32),
                )
            )
            scorer_table = jnp.pad(table[:groups], ((0, 1), (0, 0)), constant_values=-1)
        ones = jnp.ones_like(w)
        use_sc = not scorer_interpret
        # Scores past a row's visible pools are never read by the top-k then.
        fill_dead_tiles = not selection.reads_only_visible(
            score_width, selected, use_sparsecore=use_sc
        )
        chunk = max(_PREFILL_QUERY_CHUNK, -(-local // _PREFILL_MAX_CHUNKS))
        chunk = -(-chunk // 16) * 16

        def chunk_scores(q8: jax.Array, start: int, count: int) -> jax.Array:
            query_size = scorer_query_size
            if not decode_bucket and start > 0:
                query_size = max(query_size, _PREFILL_LATER_QUERY_TILE)
            return fp8_paged_mqa_logits(
                q8,
                banks,
                w,
                scorer_lengths,
                scorer_table,
                query_start_loc=scorer_offsets,
                max_model_len=score_width,
                q_scale=ones,
                query_size=query_size,
                cache_layout=ik_layout,
                query_start=first_row + start,
                query_count=count,
                fp32_head_reduce=True,
                fill_dead_tiles=fill_dead_tiles,
                interpret=scorer_interpret,
            )

        def chunk_rows(scores: jax.Array, start: int, count: int) -> jax.Array:
            ids = selection.select_pools(
                scores,
                local_clipped[start : start + count],
                selected,
                use_sparsecore=use_sc,
            )
            row_pos = local_pos[start : start + count]
            if pool_sort.supports(count, selected):
                # Decode rows (2 or 4 per device); larger chunks sort faster in XLA.
                return pool_sort.pack_pools(
                    ids, row_pos, kpool_size=kp, interpret=scorer_interpret
                )
            return kpool.pack_pools(ids, row_pos, kpool=kp)

        if local <= chunk:
            return chunk_rows(chunk_scores(q8, 0, local), 0, local)
        # Chunk i's scorer waits on chunk i - 2's selection, not chunk i - 1's:
        # the SparseCore top-k of chunk i - 1 runs beside it, and at most two
        # score blocks are live.
        out = jnp.full((local, selected), kpool.PACKED_POOL_NONE, jnp.int32)

        def write(out, scores, start, count):
            return out.at[start : start + count].set(chunk_rows(scores, start, count))

        pending = None
        for begin in range(0, local, chunk):
            if begin > chunk:
                out, q8 = jax.lax.optimization_barrier((out, q8))
            cur = min(chunk, local - begin)
            scores = chunk_scores(q8, begin, cur)
            if pending is not None:
                out = write(out, *pending)
            pending = (scores, begin, cur)
        assert pending is not None
        return write(out, *pending)

    # No short-context branch: a row with at most `selected` visible pools
    # selects all of them either way, and a conditional would wall the scorer
    # and the SparseCore top-k off from the attention work that can overlap them.
    packed = sparse_packed()
    # Sparse MLA needs at least one key per row; padding rows read token 0.
    first = jnp.arange(width, dtype=jnp.int32)[None, :] == 0
    padding_row = jnp.where(first, 0, -1)
    if sharded and keep_local_rows:
        mine = kpool.expand_packed_pools(packed, local_rows(pos), kpool=kp, width=width)
        mine = jnp.where(local_rows(valid)[:, None], mine, padding_row)
        return jax.lax.dynamic_update_slice_in_dim(
            jnp.broadcast_to(padding_row, (tokens, width)), mine, row_start, axis=0
        )
    small = small_all_gather.supported(row_shards, local, selected, packed.dtype)
    if sharded and use_kernels and not scorer_interpret and small:
        # Decode rows: one direct round instead of XLA's (n - 1)-step ring.
        gather = small_all_gather.all_gather_call(
            row_axis, row_shards, local, selected, packed.dtype
        )
        packed = step_rows(gather(packed).reshape(row_shards * local, selected))
    elif sharded and spec.score_width(pages_per_seq) < kpool.PACKED_POOL_NONE_U16:
        # Pool ids below the score width fit 16 bits: half the gathered bytes.
        ids16 = jax.lax.all_gather(
            kpool.packed_pools_to_u16(packed), row_axis, axis=0, tiled=True
        )
        packed = kpool.packed_pools_from_u16(step_rows(ids16))
    elif sharded:
        packed = step_rows(jax.lax.all_gather(packed, row_axis, axis=0, tiled=True))
    if use_kernels and expand_rows.supports(tokens, selected, width, kp):
        # Prefill buckets: one pass instead of XLA's [T, P, kpool] relayout.
        return expand_rows.expand_rows(
            packed, pos, valid, kpool_size=kp, width=width, interpret=scorer_interpret
        )
    rows = kpool.expand_packed_pools(packed, pos, kpool=kp, width=width)
    return jnp.where(valid[:, None], rows, padding_row)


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
    """:func:`glm53_dsa_indexer_write` then :func:`glm53_dsa_indexer_select`.

    Returns:
        ``(aux, rows)``.
    """
    meta = (positions, seq_lens, block_tables, query_start_loc, request_distribution)
    aux = glm53_dsa_indexer_write(
        aux,
        k,
        gate,
        ape,
        *meta,
        spec=spec,
        use_kernels=use_kernels,
        interpret=scorer_interpret,
    )
    rows = glm53_dsa_indexer_select(
        aux,
        q,
        weights,
        *meta,
        spec=spec,
        use_kernels=use_kernels,
        scorer_interpret=scorer_interpret,
    )
    return aux, rows


def build_glm53_dsa_indexer_op(
    prefix: str,
    spec: Glm53DsaIndexerSpec,
    row_mesh: Mesh | None = None,
    local_rows: Callable[[int], bool] | None = None,
):
    """The torch-level indexer op of one layer; donates and updates ``aux``.

    Args:
        row_mesh: A one-axis mesh over devices that all run this layer on the
            same inputs (the TP group). Each device then scores and selects a
            slice of the rows and the slices are all-gathered (except on
            ``local_rows`` steps). None selects every row on every device.
        local_rows: With ``row_mesh``, the step sizes (token counts) whose
            consumer reads only this device's rows: their slices are not
            all-gathered (``keep_local_rows``).

    Returns ``impl(aux, q, k, gate, weights, ape, positions, seq_lens,
    block_tables, query_start_loc, request_distribution, row_index=None) ->
    rows``; with ``row_mesh``, ``row_index`` is this device's ``[1]`` int32
    position on the mesh axis.
    """
    op_name = f"pallas::glm53_dsa_indexer_{prefix.replace('.', '_')}"
    op_name += f"_k{spec.layout.num_speculative_tokens}_b{spec.layout.block_size}"

    def write(
        aux: jax.Array,
        k: jax.Array,
        gate: jax.Array,
        ape: jax.Array,
        positions: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> jax.Array:
        return glm53_dsa_indexer_write(
            aux,
            k,
            gate,
            ape,
            positions,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            spec=spec,
        )

    write_op = pallas.jax_op(op_name, write, donate_argnums=(0,))
    write_op.register_fake(lambda aux, *args: torch.empty_like(aux))

    def select(
        aux: jax.Array,
        q: jax.Array,
        weights: jax.Array,
        positions: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> jax.Array:
        return glm53_dsa_indexer_select(
            aux,
            q,
            weights,
            positions,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            spec=spec,
        )

    if row_mesh is None:
        select_op = pallas.jax_op(f"{op_name}_select", select)
    else:
        (axis,) = row_mesh.axis_names
        replicated = PartitionSpec()
        specs = (replicated,) * 8 + (PartitionSpec(axis),)

        def shard_rows(*args: jax.Array) -> jax.Array:
            *inputs, row_index = args
            return glm53_dsa_indexer_select(
                *inputs,
                spec=spec,
                row_axis=axis,
                row_shards=row_mesh.size,
                row_index=row_index,
                keep_local_rows=local_rows is not None
                and local_rows(inputs[1].shape[0]),
            )

        select_shards = jax.shard_map(
            shard_rows,
            mesh=row_mesh,
            in_specs=specs,
            # On `local_rows` steps each rank's rows differ (its own block,
            # padding elsewhere): only the row-split MLA, reading its own
            # block on the same mesh, may consume them.
            out_specs=replicated,
            check_vma=False,
        )

        def select_sharded(
            aux: jax.Array,
            q: jax.Array,
            weights: jax.Array,
            positions: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            row_index: jax.Array,
        ) -> jax.Array:
            return select_shards(
                aux,
                q,
                weights,
                positions,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                row_index,
            )

        select_op = pallas.jax_op(
            f"{op_name}_select",
            select_sharded,
            mesh=row_mesh,
            input_partition_specs=specs,
            output_partition_specs=(replicated,),
        )
    select_op.register_fake(
        lambda aux, q, *args: torch.empty(
            (q.shape[0], spec.topk_width), dtype=torch.int32, device=q.device
        )
    )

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
        row_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        meta = (
            positions,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        aux.copy_(write_op(aux, k, gate, ape, *meta))
        if row_mesh is None:
            return select_op(aux, q, weights, *meta)
        assert row_index is not None, "a row-sharded indexer needs its row_index"
        return select_op(aux, q, weights, *meta, row_index)

    impl.donate_argnums = (0,)  # type: ignore[attr-defined]
    impl.op_name = op_name  # type: ignore[attr-defined]
    return impl
