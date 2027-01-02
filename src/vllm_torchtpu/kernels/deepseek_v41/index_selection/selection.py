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
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.indexer import (
    pipeline_consume,
    pipeline_score_topk,
)

from . import block_topk, shared, streaming_topk
from .fp8.cache import PackedFP8Layout
from .fp8.dense_logits_v2 import fp8_paged_mqa_logits
from .fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    indexer_query_rows,
    paged_mqa_key_tile,
    topk_reconstruction_threshold,
)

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
    consume: Callable | None = None,
    plan: shared.Plan | None = None,
):
    """Select token IDs and optional block IDs. Requests ascend; padding trails.

    ``consume`` (see `pipeline_consume`) takes the selected token IDs:
    tile by tile in a pipelined prefill chunk, at once otherwise. The result
    is then the token IDs and the consumer's final state.

    ``plan``: ranks may score chunks of one another's rows (`shared`).
    """
    tokens = q.shape[0]
    if consume is not None and (blocks is not None or not tokens):
        raise ValueError("A selection consumer takes a nonempty batch, no blocks")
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

    def select_width(width, prefill_chunk_rows=None, split_last=False, plan=None):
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
        stream_select = unordered and streaming_topk.is_supported(
            width,
            topk,
            reconstruct_threshold=topk_reconstruction_threshold(topk),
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
        own = inputs, banks, pages, query_offsets, layout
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
        skip_short_in_kernel = selection_block is not None and (
            not publish or (topk + publish_block - 1) // publish_block <= publish
        )

        def score(start, rows, source, group=None):
            """Score `rows` queries of `source` from `start`; pipelined tiles share
            the inputs (the scorer reads its rows from `query_start`), so no tile
            copies its queries, weights and lengths out first."""
            inputs, banks, pages, query_offsets, layout = source
            queries, row_weights, row_lengths = inputs
            if not use_pipeline:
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
                    if use_pipeline
                    else jnp.clip(query_offsets - start, 0, rows)
                ),
                max_model_len=capacity if stream_select else width,
                query_size=query_tile,
                cache_layout=layout,
                query_start=start if use_pipeline else 0,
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

        def select_rows(start, rows, source, scores, group=None):
            row_lengths = jax.lax.dynamic_slice_in_dim(source[0][2], start, rows)
            if stream_select:
                return select(scores, row_lengths, group)
            indices, published = from_scores(scores, row_lengths, start=start)
            return (indices, published) if blocks else indices

        def select_tile(tile, scores, group):
            return select_rows(tile * tile_rows, tile_rows, own, scores, group)

        output = jnp.full((padded, min(topk, width)), -1, jnp.int32)
        if blocks is not None:
            output = (output, jnp.full((padded, blocks.count), -1, jnp.int32))
        # A one-chunk prefill batch (rows == tokens) is bounded too.
        bounded = use_pipeline and (
            prefill_chunk_rows is not None
            or rows < tokens
            or blocks is not None
            or is_prefill
        )
        # Prefill chunks feed the consumer tile by tile; decode batches feed it
        # whole (one gather and attention after selection is faster there).
        if (
            consume is not None
            and bounded
            and prefill_chunk_rows is not None
            and tile_order is None
        ):
            short = jnp.minimum(batch_max.max(), width) <= topk
            ids = jnp.arange(topk, dtype=jnp.int32)

            def consume_tile(start, selected, state, following):
                # finalize() per tile: short batches select every visible key.
                row_lengths = jax.lax.dynamic_slice_in_dim(
                    tile_lengths, start, selected.shape[0]
                )
                visible = jnp.where(ids < row_lengths[:, None], ids, -1)
                selected = jnp.where(short, visible, selected)
                rows, inner = state
                rows = jax.lax.dynamic_update_slice_in_dim(rows, selected, start, 0)
                inner, following = consume(start, selected, inner, following)
                return (rows, inner), following

            if plan is not None:
                return shared.select_and_consume(
                    plan, own, score, select_rows, consume_tile, (output, None)
                )
            tiles = [(start, tile_rows, own) for start in range(0, padded, tile_rows)]
            half = tile_rows // 2
            if split_last and half % query_tile == 0:
                start, *_ = tiles.pop()
                tiles += [(start, half, own), (start + half, half, own)]
            return pipeline_consume(
                tiles, score, select_rows, consume_tile, (output, None)
            )
        selected = pipeline_score_topk(
            num_tiles,
            tile_rows,
            lambda start, group: score(start, tile_rows, own, group),
            select_tile,
            output,
            bounded=bounded,
            serial=not use_pipeline,
            tile_order=tile_order,
        )
        if not use_pipeline:
            result = jax.tree.map(lambda x: x[:tokens], selected)
        else:
            result = finalize(selected, tile_lengths, width)
        if consume is None:
            return result
        return result, consume(0, result, None, None)[0]

    def short_result():
        # Every context fits top-k: select each visible key without scoring.
        ids = jnp.arange(min(topk, score_width), dtype=jnp.int32)
        ids = jnp.where(ids < lengths[:, None], ids, -1)
        if consume is None:
            return ids
        return ids, consume(0, ids, None, None)[0]

    if blocks or not narrow_prefill or not unordered or jax.default_backend() != "tpu":
        return select_width(score_width)
    width = paged_mqa_key_tile(
        score_width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    capacity = (score_width + width - 1) // width * width
    chunk = max(
        PACKED_FP8_MQA_CONFIG.query_tile,
        _INDEX_UNTILED_SCORE_ELEMENTS // max(capacity, 1),
    )
    # One flat dispatch: the branches below plus, for prefill buckets, the
    # short-context branch in front of them.
    if width >= score_width or chunk > tokens or tokens % chunk or topk > width:
        branches = [lambda: select_width(score_width)]
        branch = jnp.int32(0)
    else:
        # A batch whose keys fit one K tile scores at that width: the scorer
        # keeps the tile resident across a chunk's query groups and scores
        # each group's live keys only. Longer batches score the full width.
        fits = lengths.max() <= width
        narrow = functools.partial(select_width, width, chunk)
        # A negative padding ID keeps the original full-width prefill tile.
        # Past one K tile a chunk's scoring outlasts its selection and gather:
        # a last tile in halves leaves half as much of them after the last score.
        branches = [narrow, lambda: select_width(score_width, chunk, split_last=True)]
        branch = jnp.where(~has_padding(requests) & fits, 0, 1)
    if tokens >= _INDEX_SHORT_PREFILL_MIN_TOKENS:
        branches = [short_result, *branches]
        branch = jnp.where(
            jnp.minimum(batch_max.max(), score_width) <= topk, 0, branch + 1
        )
    if plan is not None:
        shape = tokens, chunk, layout.page_size, len(banks)
        if shape != (shared.ROWS, shared.CHUNK, shared.LANDING.page_size, 1):
            raise ValueError(f"Rows, chunk, key page, banks {shape}: no shared scoring")
        # Unlike the others, this branch trades with other ranks: all take it or none.
        branch = jnp.where(plan.words[shared.MOVES] > 0, len(branches), branch)
        branches.append(lambda: select_width(score_width, chunk, plan=plan))
    if len(branches) == 1:
        return branches[0]()
    return jax.lax.switch(branch, branches)


def has_padding(requests):
    """Padding IDs trail a nonempty prefix of real requests."""
    return (requests[0] >= 0) & (requests[-1] < 0)
