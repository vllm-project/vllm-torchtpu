# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 scoring and top-k over request-major query rows."""

import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.experimental import xla_metadata

from vllm_torchtpu.kernels.deepseek_v41.indexer import pipeline_score_topk

from . import block_topk, streaming_topk
from .fp8.cache import PackedFP8Layout
from .fp8.dense_logits import fp8_paged_mqa_logits as score_resident_keys
from .fp8.dense_logits_v2 import fp8_paged_mqa_logits
from .fp8.tuned import (
    PACKED_FP8_DENSE_NARROW_KEY_TILE,
    PACKED_FP8_DENSE_SHORT_KEY_TILE,
    PACKED_FP8_MQA_CONFIG,
    indexer_query_rows,
    paged_mqa_key_tile,
    topk_reconstruction_threshold,
)

# Keys per block maximum that block top-k reduces on SparseCore for layers
# without candidate publication: one maximum per half 16-lane vector.
_BLOCK_TOPK_BLOCK = 8

# Limit the live FP32 score buffer to 512 MiB.
_INDEX_UNTILED_SCORE_ELEMENTS = 1 << 27

# Row chunk size for narrow resident-key prefill pipelining.
_INDEX_NARROW_PREFILL_CHUNK = 256


@dataclass(frozen=True)
class TileBlocks:
    """Optional block-ID output for each query in a score tile."""

    count: int
    block_size: int
    publish: Callable[..., jax.Array]


def select_topk_indices(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    query_start_loc: jax.Array,
    layout: PackedFP8Layout,
    topk: int,
    unordered: bool,
    score_width: int,
    *,
    from_scores: Callable,
    blocks: TileBlocks | None = None,
    narrow_prefill: bool = True,
):
    """Select token IDs and optional block IDs. Requests ascend; padding trails."""
    tokens = q.shape[0]
    if not tokens:
        ids = jnp.empty((0, min(topk, score_width)), jnp.int32)
        return (ids, jnp.empty((0, blocks.count), jnp.int32)) if blocks else ids
    if q.shape[1:] != (32, 128) or score_width < 1:
        raise ValueError(
            "Packed FP8 model scorer requires H32/D128 and nonempty context"
        )
    if query_start_loc.shape != (page_table.shape[0] + 1,):
        raise ValueError("query_start_loc needs one entry per page-table row, plus one")
    valid = (requests >= 0) & (requests < page_table.shape[0])
    lengths = jnp.where(valid, jnp.clip(lengths, 0, score_width), 0)
    offsets = jnp.minimum(query_start_loc.astype(jnp.int32), tokens)

    def finalize(selected, row_lengths, width):
        ids = jnp.arange(topk, dtype=jnp.int32)
        visible = jnp.where(ids < row_lengths[:tokens, None], ids, -1)
        token_ids = selected[0] if blocks is not None else selected
        token_ids = jnp.where(
            jnp.minimum(batch_max.max(), width) <= topk, visible, token_ids
        )
        if blocks is None:
            return token_ids
        published = selected[1]
        published = jnp.where(valid[:, None], published, -1)
        return token_ids, published

    def select_width(width, prefill_chunk_rows=None):
        inputs = (q, weights, lengths)
        key_tile = paged_mqa_key_tile(
            width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
        )
        query_tile = PACKED_FP8_MQA_CONFIG.query_tile
        capacity = (width + key_tile - 1) // key_tile * key_tile
        pages = page_table[:, : (width + layout.page_size - 1) // layout.page_size]

        rows = prefill_chunk_rows or min(
            max(tokens, query_tile),
            max(query_tile, _INDEX_UNTILED_SCORE_ELEMENTS // capacity),
        )
        stream_select = unordered and streaming_topk.is_supported(
            width,
            topk,
            reconstruct_threshold=topk_reconstruction_threshold(topk),
        )
        chunk_rows = prefill_chunk_rows or indexer_query_rows(tokens, query_tile)
        serial_padding = -tokens % rows
        # The bounded publisher pipeline can use its own row stride even when
        # the serial path would need padding.
        use_pipeline = (
            stream_select
            and chunk_rows <= rows
            and tokens % chunk_rows == 0
            and (
                blocks is not None or not serial_padding or chunk_rows % query_tile == 0
            )
        )
        padded = tokens if use_pipeline else tokens + serial_padding
        query_offsets = offsets.at[-1].set(padded)
        if padded > tokens:
            inputs = tuple(
                jnp.pad(x, ((0, padded - tokens),) + ((0, 0),) * (x.ndim - 1))
                for x in inputs
            )
        tile_lengths = inputs[2]
        maxima_block = blocks.block_size if blocks else _BLOCK_TOPK_BLOCK
        selection_block = None
        publish = blocks.count if blocks else 0
        resident = False
        if use_pipeline and prefill_chunk_rows is None:
            resident = block_topk.is_supported(
                chunk_rows,
                capacity,
                topk,
                maxima_block,
                publish=publish,
                resident_only=True,
            )
            if resident:
                selection_block = maxima_block
            else:
                # Fold pairs when full-width maxima do not fit SparseCore VMEM.
                sizes = (maxima_block, 2 * maxima_block) if blocks else (maxima_block,)
                for size in sizes:
                    if block_topk.is_supported(
                        chunk_rows,
                        capacity,
                        topk,
                        size,
                        given_maxima=True,
                        maxima_block=maxima_block,
                        publish_maxima=publish,
                        publish=publish,
                    ):
                        selection_block = size
                        break

        def score(start, rows, group=None):
            """Score `rows` queries from `start`; decode tiles share the inputs."""
            shared = use_pipeline and prefill_chunk_rows is None
            queries, row_weights, row_lengths = inputs
            if not shared:
                queries, row_weights, row_lengths = (
                    jax.lax.dynamic_slice_in_dim(x, start, rows) for x in inputs
                )
            # Pipelined tiles inline inside the outer model jit so scheduling
            # metadata reaches the Pallas call instead of the inner jit boundary.
            reuse_keys = prefill_chunk_rows is not None and capacity == key_tile
            # A single resident K tile serves successive prefill query chunks.
            scorer = score_resident_keys if reuse_keys else fp8_paged_mqa_logits
            if use_pipeline:
                scorer = inspect.unwrap(scorer)
            if not reuse_keys:
                scorer = functools.partial(scorer, visible_only=True)
            scores = scorer(
                queries,
                banks,
                row_weights.astype(jnp.float32),
                row_lengths,
                pages,
                query_start_loc=(
                    query_offsets
                    if shared
                    else jnp.clip(query_offsets - start, 0, rows)
                ),
                max_model_len=capacity if stream_select else width,
                q_scale=jnp.ones_like(row_weights, dtype=jnp.float32),
                query_size=query_tile,
                cache_layout=layout,
                query_start=start if shared else 0,
                query_count=rows,
                reuse_keys=reuse_keys,
                # The scorer holds every score; reducing them there saves block
                # top-k a SparseCore pass over the whole visible row.
                block_maxima=maxima_block
                if selection_block is not None and not resident
                else 0,
            )
            if group is None:
                return scores
            tag = functools.partial(
                xla_metadata.set_xla_metadata, _scheduling_group_id=group
            )
            return jax.tree.map(tag, scores)

        def select(scores, row_lengths, group=None):
            if selection_block is not None:
                scores, maxima = (scores, None) if resident else scores
                return block_topk.block_topk(
                    scores,
                    row_lengths,
                    k=topk,
                    block_size=selection_block,
                    publish=publish,
                    maxima=maxima,
                    maxima_block=maxima_block,
                    publish_maxima=bool(publish) and not resident,
                    scheduling_group_id=group,
                )
            else:
                selected = streaming_topk.streaming_topk(
                    scores,
                    valid_lengths=row_lengths,
                    k=topk,
                    exclude_neg_inf=True,
                    reconstruct_threshold=topk_reconstruction_threshold(topk),
                    unordered=unordered,
                    scheduling_group_id=group,
                )
            if blocks is not None:
                return selected, blocks.publish(
                    scores,
                    row_lengths,
                    blocks.count,
                    blocks.block_size,
                    unordered,
                    scheduling_group_id=group,
                )
            return selected

        tile_rows = chunk_rows if use_pipeline else rows

        tile_order = None
        num_tiles = padded // tile_rows
        if (
            use_pipeline
            and prefill_chunk_rows is None
            and tokens <= page_table.shape[0] * query_tile
            and 1 < num_tiles <= 3
        ):
            # Start the wave with the longest row first, so its SparseCore
            # selection can overlap subsequent scores. Ties keep the first wave.
            indices = jnp.arange(num_tiles)
            longest = tile_lengths.reshape(num_tiles, tile_rows).max(axis=1).argmax()
            tile_order = jnp.where(
                indices == 0, longest, jnp.where(indices == longest, 0, indices)
            )

        def select_tile(tile, scores, group):
            start = tile * tile_rows
            row_lengths = jax.lax.dynamic_slice_in_dim(tile_lengths, start, tile_rows)
            if stream_select:
                return select(scores, row_lengths, group)
            indices, published = from_scores(scores, row_lengths, start=start)
            return (indices, published) if blocks else indices

        output = jnp.full((padded, min(topk, width)), -1, jnp.int32)
        if blocks is not None:
            output = (output, jnp.full((padded, blocks.count), -1, jnp.int32))
        selected = pipeline_score_topk(
            num_tiles,
            tile_rows,
            lambda start, group: score(start, tile_rows, group),
            select_tile,
            output,
            bounded=use_pipeline
            and (
                prefill_chunk_rows is not None
                or blocks is not None
                or serial_padding != 0
            ),
            serial=not use_pipeline,
            tile_order=tile_order,
        )
        if not use_pipeline:
            return jax.tree.map(lambda x: x[:tokens], selected)
        return finalize(selected, tile_lengths, width)

    def short_result():
        ids = jnp.arange(min(topk, score_width), dtype=jnp.int32)
        visible = jnp.where(ids < lengths[:, None], ids, -1)
        if blocks is None:
            return visible
        block_ids = jnp.arange(blocks.count, dtype=jnp.int32)
        num_blocks = (lengths + blocks.block_size - 1) // blocks.block_size
        published = jnp.where(
            valid[:, None] & (block_ids < num_blocks[:, None]), block_ids, -1
        )
        return visible, published

    def run_selection():
        if (
            blocks
            or not narrow_prefill
            or not unordered
            or jax.default_backend() != "tpu"
        ):
            return select_width(score_width)

        tile_width = paged_mqa_key_tile(
            score_width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
        )
        capacity = (score_width + tile_width - 1) // tile_width * tile_width
        chunk = max(
            PACKED_FP8_MQA_CONFIG.query_tile,
            _INDEX_UNTILED_SCORE_ELEMENTS // max(capacity, 1),
        )
        has_padding = (requests[0] >= 0) & (requests[-1] < 0)
        longest = lengths.max()

        # Prefill-shaped batches (e.g. T=2048): narrow short/medium contexts to
        # an 8K resident K tile (covers compressed L <= 16K) for both 98K and 1M
        # configs, while preserving the 1-tile resident path (e.g. 64K for 1M).
        narrow_width = PACKED_FP8_DENSE_NARROW_KEY_TILE
        narrow_chunk = _INDEX_NARROW_PREFILL_CHUNK
        can_narrow_prefill = (
            narrow_width < score_width
            and topk < narrow_width
            and tokens >= 2 * narrow_chunk
            and tokens % narrow_chunk == 0
        )
        can_tile_prefill = (
            tile_width < score_width
            and chunk < tokens
            and tokens % chunk == 0
            and topk <= tile_width
        )

        if can_narrow_prefill or can_tile_prefill:

            def select_wide_prefill():
                if can_tile_prefill:
                    return jax.lax.cond(
                        ~has_padding & (longest <= tile_width),
                        lambda: select_width(tile_width, chunk),
                        lambda: select_width(score_width, chunk),
                    )
                return select_width(score_width)

            if can_narrow_prefill:
                return jax.lax.cond(
                    ~has_padding & (longest <= narrow_width),
                    lambda: select_width(narrow_width, narrow_chunk),
                    select_wide_prefill,
                )
            return select_wide_prefill()

        # Decode-shaped batches: narrow to a single 16K K tile only when the
        # full-width capacity exceeds SparseCore resident block_topk VMEM
        # (e.g. 1M max_model_len). Already-resident widths (e.g. 98K) skip the
        # extra compile branch and cond dispatch overhead.
        short_width = PACKED_FP8_DENSE_SHORT_KEY_TILE
        decode_chunk = indexer_query_rows(tokens, PACKED_FP8_MQA_CONFIG.query_tile)
        full_resident = block_topk.is_supported(
            decode_chunk,
            capacity,
            topk,
            _BLOCK_TOPK_BLOCK,
            resident_only=True,
        )
        if short_width < score_width and topk < short_width and not full_resident:
            return jax.lax.cond(
                longest <= short_width,
                lambda: select_width(short_width),
                lambda: select_width(score_width),
            )
        return select_width(score_width)

    k_out = min(topk, score_width)
    can_bypass_blocks = blocks is None or blocks.count * blocks.block_size >= k_out
    if unordered and can_bypass_blocks:
        return jax.lax.cond(
            jnp.minimum(batch_max.max(), score_width) <= topk,
            short_result,
            run_selection,
        )
    return run_selection()
