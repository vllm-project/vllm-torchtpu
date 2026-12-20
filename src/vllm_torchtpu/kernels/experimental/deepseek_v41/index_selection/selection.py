# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Paged FP8 scoring and top-k over request-major query rows."""

import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu

from . import block_topk, streaming_topk
from .fp8.cache import PackedFP8Layout
from .fp8.dense_logits_v2 import fp8_paged_mqa_logits
from .fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    indexer_query_rows,
    paged_mqa_key_tile,
    topk_reconstruction_threshold,
)
from .pipeline import pipeline_score_topk

# Keys per block maximum that block top-k reduces on SparseCore for layers
# without candidate publication: one maximum per half 16-lane vector.
_BLOCK_TOPK_BLOCK = 8

# Limit the live score buffer to 512 MiB (128M FP32 elements).
_INDEX_UNTILED_SCORE_ELEMENTS = 1 << 27

# Minimum token bucket size for emitting a short-context entry branch in
# select_topk_indices. Keeps decode buckets (e.g. 96/192/288) free of
# kConditional scheduling barriers and extra compiled branches.
_INDEX_SHORT_PREFILL_MIN_TOKENS = 512


@dataclass(frozen=True)
class TileBlocks:
    """Optional block-ID output for each query in a score tile."""

    count: int
    block_size: int
    publish: Callable[..., jax.Array]


def even_untiled_rows(tokens: int, limit: int, chunk: int) -> int | None:
    """Largest divisor of ``tokens`` <= ``limit`` that is a multiple of ``chunk``."""
    if chunk <= 0 or chunk >= tokens or tokens % chunk:
        return None
    for candidate in range(min(limit, tokens) // chunk * chunk, 0, -chunk):
        if tokens % candidate == 0:
            return candidate
    return None


def _is_prefill_batch(tokens: int, num_reqs: int) -> bool:
    """Return True when total tokens exceed decode-width request capacity."""
    return tokens > num_reqs * PACKED_FP8_MQA_CONFIG.query_tile


def _select_query_tile(
    tokens: int,
    num_reqs: int,
    prefill_chunk_rows: int | None,
) -> int:
    """Use sublane-wide direct query tiles on v7 prefill/extend shapes."""
    default_tile = PACKED_FP8_MQA_CONFIG.query_tile
    if jax.default_backend() != "tpu":
        return default_tile
    info = pltpu.get_tpu_info()
    direct_tile = info.num_sublanes
    rows_target = prefill_chunk_rows or tokens
    if (
        info.generation == 7
        and direct_tile > default_tile
        and _is_prefill_batch(tokens, num_reqs)
        and rows_target % direct_tile == 0
    ):
        return direct_tile
    return default_tile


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
        query_tile = _select_query_tile(tokens, page_table.shape[0], prefill_chunk_rows)
        capacity = (width + key_tile - 1) // key_tile * key_tile
        pages = page_table[:, : (width + layout.page_size - 1) // layout.page_size]

        limit = min(
            max(tokens, query_tile),
            max(query_tile, _INDEX_UNTILED_SCORE_ELEMENTS // capacity),
        )
        stream_select = (
            unordered
            and topk <= width
            and streaming_topk.is_supported(
                capacity,
                topk,
                reconstruct_threshold=topk_reconstruction_threshold(topk),
            )
        )
        chunk_rows = prefill_chunk_rows or indexer_query_rows(tokens, query_tile)
        rows = (
            prefill_chunk_rows or even_untiled_rows(tokens, limit, chunk_rows) or limit
        )
        if prefill_chunk_rows is None:
            # Coarsen small sublane-aligned waves so prefill stays near ~4 tiles
            # instead of unrolling 16+ tiny Pallas calls.
            while (
                2 * chunk_rows <= rows
                and tokens % (2 * chunk_rows) == 0
                and tokens // (2 * chunk_rows) >= 4
            ):
                chunk_rows *= 2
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
        tile_rows = chunk_rows if use_pipeline else rows
        maxima_block = blocks.block_size if blocks else _BLOCK_TOPK_BLOCK
        selection_block = None
        publish = blocks.count if blocks else 0
        resident = False
        # Route dense layers through block_topk (folding maxima pairs at 1M):
        # Stage 1 scans 1/8-width block maxima (1 per 8 tokens) with deterministic
        # non-sampling selection; streaming_topk remains the fallback otherwise.
        if stream_select:
            resident = block_topk.is_supported(
                tile_rows,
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
                for size in (maxima_block, 2 * maxima_block):
                    if block_topk.is_supported(
                        tile_rows,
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

        publish_block = (
            maxima_block if (publish and not resident) else (selection_block or 1)
        )
        skip_short_in_kernel = (
            selection_block is not None
            and block_topk.can_skip_short_rows(topk, publish_block, publish)
        )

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
            if skip_short_in_kernel:
                # Rows with length <= topk are handled directly inside top-k
                # without reading scores/maxima; zeroing their scorer length skips
                # KV loads, MXU dots, and HBM writes with zero XLA kConditional.
                row_lengths = jnp.where(row_lengths <= topk, 0, row_lengths)
            scorer = (
                inspect.unwrap(fp8_paged_mqa_logits)
                if use_pipeline
                else fp8_paged_mqa_logits
            )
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
                query_size=query_tile,
                cache_layout=layout,
                query_start=start if shared else 0,
                query_count=rows,
                # The scorer holds every score; reducing them there saves block
                # top-k a SparseCore pass over the whole visible row.
                block_maxima=maxima_block
                if selection_block is not None and not resident
                else 0,
                visible_only=True,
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
                    skip_short_rows=skip_short_in_kernel,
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

        tile_order = None
        num_tiles = padded // tile_rows
        is_prefill = _is_prefill_batch(tokens, page_table.shape[0])
        if (
            use_pipeline
            and prefill_chunk_rows is None
            and not is_prefill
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
            and (rows < tokens or blocks is not None or is_prefill),
            serial=not use_pipeline,
            tile_order=tile_order,
        )
        if not use_pipeline:
            return jax.tree.map(lambda x: x[:tokens], selected)
        return finalize(selected, tile_lengths, width)

    def short_result():
        ids = jnp.arange(min(topk, score_width), dtype=jnp.int32)
        return jnp.where(ids < lengths[:, None], ids, -1)

    if blocks or not narrow_prefill or not unordered or jax.default_backend() != "tpu":
        return select_width(score_width)

    tile_width = paged_mqa_key_tile(
        score_width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    capacity = (score_width + tile_width - 1) // tile_width * tile_width
    chunk = max(
        PACKED_FP8_MQA_CONFIG.query_tile,
        _INDEX_UNTILED_SCORE_ELEMENTS // max(capacity, 1),
    )
    can_tile_prefill = (
        tile_width < score_width
        and chunk < tokens
        and tokens % chunk == 0
        and topk <= tile_width
    )
    can_short_prefill = tokens >= _INDEX_SHORT_PREFILL_MIN_TOKENS
    is_short = jnp.minimum(batch_max.max(), score_width) <= topk

    if can_tile_prefill:
        # Preserve score-buffer row boundaries for both widths. Only contexts
        # covered by one K tile can narrow the scores and retain their keys.
        # A negative padding ID keeps the original full-width prefill tile.
        has_padding = (requests[0] >= 0) & (requests[-1] < 0)
        fits_tile = ~has_padding & (lengths.max() <= tile_width)
        if can_short_prefill:
            branch = jnp.where(
                is_short,
                jnp.int32(0),
                jnp.where(fits_tile, jnp.int32(1), jnp.int32(2)),
            )
            return jax.lax.switch(
                branch,
                (
                    short_result,
                    lambda: select_width(tile_width, chunk),
                    lambda: select_width(score_width, chunk),
                ),
            )
        return jax.lax.cond(
            fits_tile,
            lambda: select_width(tile_width, chunk),
            lambda: select_width(score_width, chunk),
        )

    if can_short_prefill:
        return jax.lax.cond(
            is_short,
            short_result,
            lambda: select_width(score_width),
        )
    return select_width(score_width)
