# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 indexer: candidate preparation, scoring, selection and op registration."""

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import torch
from jax.experimental import xla_metadata

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.deepseek_v41 import (
    indexer,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection import (
    block_topk,
    publication,
    streaming_topk,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
    read_fp8_records,
    write_fp8_records,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    PreparedCandidates,
    prepare_candidates,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
    publication_keys_fit,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.sparse_logits import (
    candidate_windows,
    fp8_gathered_mqa_logits,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    PACKED_FP8_PREFILL_QUERY_TILE,
    indexer_query_rows,
    paged_mqa_key_tile,
    paged_mqa_query_tile,
    topk_reconstruction_threshold,
)

from . import indexer_select
from .indexer_select import (
    _INDEX_UNTILED_SCORE_ELEMENTS,
    _publish_candidate_blocks,
    _register,
)

if TYPE_CHECKING:
    from .indexer_cache import PackedFP8IndexCacheRows

_query_op = None
_query_rows_op = None
_query_rows_hbm_op = None
_write_op = None
_read_op = None
_select_op = None
_prepare_op = None
_prepared_select_op = None
# Keys per block maximum that block top-k reduces on SparseCore for layers
# without candidate publication: one maximum per half 16-lane vector.
_BLOCK_TOPK_BLOCK = 8


def paged_fp8_indexer(
    q: torch.Tensor,
    cache: "PackedFP8IndexCacheRows",
    page_table: torch.Tensor,
    weights: torch.Tensor,
    lengths: torch.Tensor,
    candidates: torch.Tensor,
    requests: torch.Tensor,
    *,
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
    batch_max: torch.Tensor,
    score_width: int,
    stage_cache: dict[Any, Any] | None,
    source_prefix: str,
    candidate_source: int | None,
    query_start_loc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the published K cache using FP8 Q and weights with Q scales folded in.

    ``query_start_loc``: [page_table rows + 1] request row boundaries of ``q``
    (the last may undercount trailing padding rows). None derives them from
    ``requests``, which costs a rows x requests comparison.
    """
    if (
        sparse_logits
        and stage_cache is not None
        and q.shape[0] > 0
        and block_size in (8, 16, 32, 64, 128)
        and 0 < candidates.shape[1] * block_size < score_width
    ):
        assert candidate_source is not None
        key = (
            "packed_fp8_candidate_keys",
            source_prefix,
            stage_cache.get(("candidate_index_version", source_prefix), 0),
            candidate_source,
            stage_cache.get(("candidate_publication", candidate_source), 0),
            # This cache lives within one batch. Hashing its symbolic row count
            # would force Dynamo to specialize the dynamic token dimension.
            candidates.shape[1],
            block_size,
            score_width,
            cache.layout,
        )
        gathered_candidates = stage_cache.get(key)
        if gathered_candidates is None:
            assert _prepare_op is not None
            gathered_candidates = _prepare_op(
                cache.banks,
                page_table.int(),
                candidates.int(),
                requests.int(),
                cache._layout_args(),
                block_size,
                score_width,
            )
            stage_cache[key] = gathered_candidates
        assert _prepared_select_op is not None
        selected = _prepared_select_op(
            q,
            weights,
            lengths.flatten().int(),
            gathered_candidates,
            topk,
            block_size,
            unordered,
            score_width,
        )
        return selected, candidates
    if query_start_loc is None:
        # Padding requests (-1) trail the batch and count as the last request.
        last = page_table.shape[0] - 1
        owners = torch.where(requests >= 0, requests.clamp(max=last), last)
        bounds = torch.arange(last + 2, device=requests.device, dtype=owners.dtype)
        query_start_loc = (owners[:, None] < bounds).sum(0)
    assert _select_op is not None
    return _select_op(
        q,
        cache.banks,
        page_table.int(),
        weights,
        lengths.flatten().int(),
        candidates.int(),
        requests.int(),
        batch_max.reshape(1).int(),
        query_start_loc.int(),
        cache._layout_args(),
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
        score_width,
    )


def initialize_fp8_indexer() -> None:
    global _query_op, _query_rows_op, _query_rows_hbm_op, _write_op, _read_op
    global _select_op, _prepare_op, _prepared_select_op
    if _query_op is not None:
        return

    def fake_query(q, positions, cos_sin, weights):
        return torch.empty_like(q, dtype=torch.float8_e4m3fn), torch.empty_like(
            weights, dtype=torch.float32
        )

    def fake_query_rows(q, rows, weights):
        return fake_query(q, None, rows, weights)

    def fake_write(banks, records, keys, after, layout):
        return tuple(torch.empty_like(bank) for bank in banks)

    def fake_read(banks, records, layout):
        return banks[0].new_empty((records.numel(), 128), dtype=torch.bfloat16)

    def fake_select(
        q,
        banks,
        page_table,
        weights,
        lengths,
        candidates,
        requests,
        batch_max,
        query_start_loc,
        layout,
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
        score_width,
    ):
        return (
            page_table.new_empty((q.shape[0], min(topk, score_width))),
            torch.empty_like(candidates),
        )

    def fake_prepare(banks, page_table, candidates, requests, layout, block, width):
        tokens, count = candidates.shape
        groups = tokens
        count *= 2
        key_pages = (count * block + PAGE_RECORDS - 1) // PAGE_RECORDS
        return (
            banks[0].new_empty((groups * key_pages * PAGE_ROWS, 128)),
            candidates.new_empty(candidates.shape),
            requests.new_empty((groups + 1,)),
            requests.new_empty((tokens,), dtype=torch.bool),
            requests.new_empty((tokens, 2), dtype=torch.int32),
        )

    def fake_prepared(
        q,
        weights,
        lengths,
        gathered_candidates,
        topk,
        candidate_block_size,
        unordered,
        context_width,
    ):
        return q.new_empty((q.shape[0], min(topk, context_width)), dtype=torch.int32)

    _query_op = _register(
        "pallas::dsv41_packed_fp8_quantize_query", _quantize_query, fake_query, 4, 0
    )
    _query_rows_op = _register(
        "pallas::dsv41_packed_fp8_quantize_query_rows",
        _quantize_query_rows,
        fake_query_rows,
        3,
        0,
    )
    _query_rows_hbm_op = _register(
        "pallas::dsv41_packed_fp8_quantize_query_rows_hbm",
        _quantize_query_rows_hbm,
        fake_query_rows,
        3,
        0,
    )
    _write_op = _register(
        "pallas::dsv41_packed_fp8_write", _write, fake_write, 4, 1, (0,)
    )
    _read_op = _register("pallas::dsv41_packed_fp8_read", _read, fake_read, 2, 1)
    _select_op = _register(
        "pallas::dsv41_packed_fp8_select", select_fp8_indexer_jax, fake_select, 9, 7
    )
    _prepare_op = _register(
        "pallas::dsv41_packed_fp8_prepare_candidates", _prepare, fake_prepare, 4, 3
    )
    _prepared_select_op = _register(
        "pallas::dsv41_packed_fp8_select_prepared",
        _select_from_prepared_candidates,
        fake_prepared,
        4,
        4,
    )


def _quantize_query(
    q: jax.Array,
    positions: jax.Array,
    cos_sin: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    from vllm_torchtpu.kernels.deepseek_v4.rope import rope_quant

    return rope_quant(q, positions, cos_sin, power_of_two=True, row_weights=weights)


def _quantize_query_rows(
    q: jax.Array,
    rows: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """``_quantize_query`` from the step's gathered ``[cos | sin]`` rows."""
    from vllm_torchtpu.kernels.deepseek_v4.rope import rope_quant_from_rows

    return rope_quant_from_rows(q, rows, power_of_two=True, row_weights=weights)


def _quantize_query_rows_hbm(
    q: jax.Array,
    rows: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """``_quantize_query_rows`` with its outputs in HBM, where the dense
    scorer reads them (left to XLA, they stay in VMEM and are copied out)."""
    from vllm_torchtpu.kernels.deepseek_v4.rope import rope_quant_from_rows

    return rope_quant_from_rows(
        q, rows, power_of_two=True, row_weights=weights, hbm_outputs=True
    )


# Publishing layers take their candidate block maxima from the scorer, which
# holds every score in VMEM, instead of a TensorCore pass that reads the whole
# score row back from HBM. The scorer also writes the masked S32 keys the
# SparseCore publication top-k reads, in its row-major layout, and the serial
# publishing path selects by folded block top-k over the fused maxima.
_FUSED_BLOCK_MAXIMA = envs.TPU_DEEPSEEK_V41_INDEXER_FUSED_PUBLICATION


def _write(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    keys: jax.Array,
    after: jax.Array,
    layout: tuple[int, ...],
) -> tuple[jax.Array, ...]:
    banks, _ = jax.lax.optimization_barrier((banks, after))
    return write_fp8_records(banks, records, keys, PackedFP8Layout(*layout))


def _read(
    banks: tuple[jax.Array, ...],
    records: jax.Array,
    layout: tuple[int, ...],
) -> jax.Array:
    return read_fp8_records(banks, records, PackedFP8Layout(*layout))


def _select_candidate_tokens(
    scores: jax.Array,
    candidates: jax.Array,
    *,
    k: int,
    block_size: int,
    unordered: bool,
    valid_lengths: jax.Array | None = None,
    scheduling_group_id: int | None = None,
) -> jax.Array:
    """Select compact scores and map winners to logical token IDs."""
    if k == 0:
        return jnp.empty((scores.shape[0], 0), jnp.int32)
    if unordered and streaming_topk.is_supported(
        scores.shape[1],
        k,
        reconstruct_threshold=topk_reconstruction_threshold(k),
        logical_block_count=candidates.shape[1],
    ):
        return streaming_topk.streaming_topk(
            scores,
            valid_lengths=(
                jnp.full((scores.shape[0], 1), scores.shape[1], jnp.int32)
                if valid_lengths is None
                else valid_lengths.reshape(-1, 1)
            ),
            logical_blocks=candidates,
            k=k,
            exclude_neg_inf=True,
            unordered=True,
            reconstruct_threshold=topk_reconstruction_threshold(k),
            scheduling_group_id=scheduling_group_id,
        )
    if unordered:
        values, slots = jax.lax.top_k(scores, k)
        logical = (
            jnp.take_along_axis(candidates, slots // block_size, axis=1) * block_size
            + slots % block_size
        )
        return jnp.where(jnp.isfinite(values), logical, -1)
    slots = jnp.broadcast_to(jnp.arange(scores.shape[1]), scores.shape)
    logical = (
        jnp.take_along_axis(candidates, slots // block_size, axis=1) * block_size
        + slots % block_size
    )
    _, logical, slots = jax.lax.sort(
        (~streaming_topk._ordered_bits(scores), logical, slots), dimension=1, num_keys=2
    )
    logical, slots = logical[:, :k], slots[:, :k]
    values = jnp.take_along_axis(scores, slots, axis=1)
    valid = jnp.isfinite(values) if unordered else values > -jnp.inf
    sentinel = jnp.iinfo(jnp.int32).max
    logical = jnp.sort(jnp.where(valid, logical, sentinel))
    return jnp.where(logical < sentinel, logical, -1)


def _score_and_select_candidates(
    q,
    weights,
    lengths,
    gathered_candidates,
    topk,
    candidate_block_size,
    unordered,
    context_width,
):
    (
        candidate_keys,
        candidate_block_ids,
        query_group_offsets,
        valid_queries,
        block_spans,
    ) = gathered_candidates
    k = min(topk, context_width, candidate_block_ids.shape[1] * candidate_block_size)
    lengths = jnp.where(valid_queries, jnp.clip(lengths, 0, context_width), 0)
    windows = candidate_windows(
        candidate_block_ids, block_spans, lengths, candidate_block_size
    )
    candidate_token_counts = jnp.maximum(windows[:, 2], windows[:, 3]) - windows[:, 0]
    num_queries = q.shape[0]
    candidate_token_capacity = candidate_block_ids.shape[1] * candidate_block_size
    query_chunk_size = indexer_query_rows(num_queries, PACKED_FP8_MQA_CONFIG.query_tile)
    query_chunk_size = (
        query_chunk_size
        if unordered and num_queries % query_chunk_size == 0
        else num_queries
    )

    def score(start, group):
        scorer = (
            fp8_gathered_mqa_logits.__wrapped__
            if query_chunk_size < num_queries
            else fp8_gathered_mqa_logits
        )
        scores = scorer(
            q,
            candidate_keys,
            weights.astype(jnp.float32),
            windows,
            query_start_loc=query_group_offsets,
            output_width=candidate_token_capacity,
            query_start=start,
            query_count=query_chunk_size,
        )
        return (
            scores
            if group is None
            else xla_metadata.set_xla_metadata(scores, _scheduling_group_id=group)
        )

    if unordered:

        def select(tile, scores, group):
            return _select_candidate_tokens(
                scores,
                jax.lax.dynamic_slice_in_dim(
                    candidate_block_ids, tile * query_chunk_size, query_chunk_size
                ),
                k=k,
                block_size=candidate_block_size,
                unordered=True,
                valid_lengths=jax.lax.dynamic_slice_in_dim(
                    candidate_token_counts, tile * query_chunk_size, query_chunk_size
                ),
                scheduling_group_id=group,
            )

        selected = indexer.pipeline_score_topk_unrolled(
            num_queries // query_chunk_size,
            lambda tile: tile * query_chunk_size,
            score,
            select,
            lambda tile, src, dst: jax.lax.dynamic_update_slice_in_dim(
                dst, src, tile * query_chunk_size, axis=0
            ),
            jnp.full((num_queries, k), -1, jnp.int32),
        )
    else:
        scores = score(jnp.int32(0), None)
        selected = _select_candidate_tokens(
            scores,
            candidate_block_ids,
            k=k,
            block_size=candidate_block_size,
            unordered=False,
        )
    return jnp.pad(
        selected,
        ((0, 0), (0, min(topk, context_width) - k)),
        constant_values=-1,
    )


def _select_fp8_indexer_jax(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    query_start_loc: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
    score_width: int,
    *,
    prefill_chunk_rows: int | None = None,
    reuse_keys: bool = False,
    driver: Callable[..., tuple[jax.Array, Any]] | None = None,
) -> tuple[jax.Array, ...]:
    layout = PackedFP8Layout(*layout_args)
    tokens, width = q.shape[0], score_width
    if tokens == 0:
        return jnp.empty((0, min(topk, width)), jnp.int32), candidates
    if q.shape[1:] != (32, 128) or width < 1:
        raise ValueError(
            "Packed FP8 model scorer requires H32/D128 and nonempty context"
        )
    if candidate_write and sparse_logits:
        raise ValueError("Candidate sources must not use sparse logits")
    if (
        sparse_logits
        and block_size in (8, 16, 32, 64, 128)
        and candidates.shape[1] * block_size < width
    ):

        def sparse():
            if not candidates.shape[1]:
                return jnp.full(
                    (q.shape[0], min(topk, width)), -1, jnp.int32
                ), candidates
            gathered_candidates = prepare_candidates(
                banks, page_table, candidates, requests, layout, block_size, width
            )
            return _score_and_select_candidates(
                q,
                weights,
                lengths,
                gathered_candidates,
                topk,
                block_size,
                unordered,
                width,
            ), candidates

        return jax.lax.cond(
            jnp.minimum(batch_max.max(), width) <= topk,
            lambda: select_fp8_indexer_jax(
                q,
                banks,
                page_table,
                weights,
                lengths,
                candidates,
                requests,
                batch_max,
                query_start_loc,
                layout_args,
                topk,
                block_size,
                False,
                False,
                unordered,
                width,
            ),
            sparse,
        )
    key_tile = paged_mqa_key_tile(
        width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    query_tile = (
        PACKED_FP8_MQA_CONFIG.query_tile
        if prefill_chunk_rows is None
        else PACKED_FP8_PREFILL_QUERY_TILE
    )
    capacity = (width + key_tile - 1) // key_tile * key_tile
    pages = page_table[:, : (width + layout.page_size - 1) // layout.page_size]
    pages = jnp.pad(
        pages,
        ((0, 0), (0, capacity // layout.page_size - pages.shape[1])),
        constant_values=-1,
    )

    rows = prefill_chunk_rows or min(
        max(tokens, query_tile),
        max(query_tile, _INDEX_UNTILED_SCORE_ELEMENTS // capacity),
    )
    padded = (tokens + rows - 1) // rows * rows
    # Callers group each request's queries contiguously in ascending request
    # order; padding requests (-1) trail them. Clamping padding to the last
    # request keeps that order, which the pipelined path relies on.
    safe_requests = jnp.where(
        requests >= 0,
        jnp.minimum(requests, page_table.shape[0] - 1),
        page_table.shape[0] - 1,
    )
    valid_requests = (requests >= 0) & (requests < page_table.shape[0])
    lengths = jnp.where(valid_requests, jnp.clip(lengths, 0, width), 0)
    inputs = (q, weights, lengths, candidates, safe_requests)
    inputs = tuple(
        jnp.pad(x, ((0, padded - tokens),) + ((0, 0),) * (x.ndim - 1)) for x in inputs
    )
    if query_start_loc.shape != (page_table.shape[0] + 1,):
        raise ValueError("query_start_loc needs one entry per page-table row, plus one")
    # Trailing padding rows belong to the last request, as in safe_requests.
    # Element-wise selects rather than `.at[]` updates: XLA keeps an indexed
    # update of these few words as its own dynamic-update-slice op.
    entry = jnp.arange(query_start_loc.shape[0])
    query_offsets = jnp.where(
        entry == entry.size - 1,
        tokens,
        jnp.minimum(query_start_loc.astype(jnp.int32), tokens),
    )
    if padded > tokens:
        # Tile padding rows own request 0, after its rows once sorted.
        query_offsets = query_offsets + jnp.where(entry >= 1, padded - tokens, 0)
    stream_select = (
        unordered
        and not sparse_logits
        and streaming_topk.is_supported(
            width,
            topk,
            reconstruct_threshold=topk_reconstruction_threshold(topk),
        )
    )
    publish_rows = candidate_write and candidates.shape[1] * block_size < width
    select_topk = functools.partial(
        streaming_topk.streaming_topk,
        k=topk,
        exclude_neg_inf=True,
        reconstruct_threshold=topk_reconstruction_threshold(topk),
        # Attention re-sorts the records; skip ID tie-breaks and output sorting.
        unordered=unordered,
        order_in_kernel=prefill_chunk_rows is not None,
    )
    chunk_rows = prefill_chunk_rows or indexer_query_rows(tokens, query_tile)
    # Decode top-k scans only the blocks that can hold a winner. Publishing
    # layers rank the same SparseCore block maxima for their candidates.
    select_block = block_size if publish_rows else _BLOCK_TOPK_BLOCK
    decode_tiles = (
        stream_select and prefill_chunk_rows is None and chunk_rows is not None
    )
    block_select = decode_tiles and block_topk.is_supported(
        chunk_rows, capacity, topk, select_block, given_maxima=True
    )
    # Publishing layers whose block maxima overflow SparseCore VMEM (1M-token
    # contexts) select over blocks twice as wide, whose maxima block top-k
    # folds from the scorer's, and publish from the scorer's directly.
    folded_select = (
        decode_tiles
        and publish_rows
        and not block_select
        and block_topk.is_supported(
            chunk_rows,
            capacity,
            topk,
            2 * select_block,
            given_maxima=True,
            maxima_block=select_block,
        )
    )
    # Streaming scorers leave unscored tiles unwritten, which block maxima need.
    fused_publish = (
        _FUSED_BLOCK_MAXIMA
        and stream_select
        and publish_rows
        and not (block_select or folded_select)
    )
    # The serial path never runs block top-k, so block_select and folded_select
    # (decode-tile choices) must not turn its fused block maxima off.
    serial_fused = _FUSED_BLOCK_MAXIMA and stream_select and publish_rows
    serial_folded = serial_fused and block_topk.is_supported(
        rows,
        capacity,
        topk,
        2 * select_block,
        given_maxima=True,
        maxima_block=select_block,
    )
    # Keys replace the maxima for publication; block top-k still reads maxima.
    publication_keys = (
        serial_fused
        and publication_keys_fit(capacity, layout.page_size, block_size)
        and indexer_select.publication_keys_supported(
            capacity // block_size, candidates.shape[1], unordered
        )
    )
    serial_outputs = "both" if serial_folded else "keys"
    serial_outputs = serial_outputs if publication_keys else "maxima"
    tile_outputs = "both" if publication_keys and folded_select else "maxima"
    if publication_keys and fused_publish:
        tile_outputs = "keys"
    pool = banks[0] if len(banks) == 1 else banks

    def score(
        start, rows, inputs, *, pipelined, group=None, maxima=False, outputs="maxima"
    ):
        """Scores of `rows` queries from `start`; pipelined tiles share the
        inputs (the scorer reads its rows from `query_start`), so no tile
        copies its queries, weights and lengths out first.

        `maxima` also returns the scores' block maxima for block top-k, and/or
        publication keys, per `outputs` (fp8_paged_mqa_logits block_outputs).
        """
        shared = pipelined
        queries, row_weights, row_lengths = (
            inputs[:3]
            if shared
            else (jax.lax.dynamic_slice_in_dim(x, start, rows) for x in inputs[:3])
        )
        # Pipelined tiles inline inside the outer model jit so scheduling
        # metadata reaches the Pallas call instead of the inner jit boundary.
        scorer = fp8_paged_mqa_logits.__wrapped__ if pipelined else fp8_paged_mqa_logits
        scores = scorer(
            queries,
            pool,
            row_weights.astype(jnp.float32),
            row_lengths,
            pages,
            query_start_loc=(
                query_offsets if shared else jnp.clip(query_offsets - start, 0, rows)
            ),
            max_model_len=capacity if stream_select else width,
            q_scale=jnp.ones_like(row_weights, dtype=jnp.float32),
            query_size=query_tile,
            cache_layout=layout,
            query_start=start if shared else 0,
            query_count=rows,
            reuse_keys=reuse_keys,
            # Its readers mask each row at its length, reading -inf at most to
            # the end of the row's last 8-key block, which a scored tile holds.
            fill_unscored=not stream_select,
            # The scorer holds every score; reducing them there saves block
            # top-k a SparseCore pass over the whole visible row.
            block_maxima=select_block if maxima else 0,
            block_outputs=outputs,
        )
        if group is None:
            return scores
        tag = functools.partial(
            xla_metadata.set_xla_metadata, _scheduling_group_id=group
        )
        return jax.tree.map(tag, scores)

    def select_serial():
        order = jnp.argsort(inputs[-1], stable=True)
        sorted_inputs = tuple(x[order] for x in inputs)
        output = jnp.full((padded, min(topk, width)), -1, jnp.int32)
        published = jnp.full((padded, candidates.shape[1]), -1, jnp.int32)
        # Unroll SparseCore calls to avoid XLA loop lowering failures;
        # barriers bound score-buffer lifetimes.
        for index in range(padded // rows):
            start, output, published = jax.lax.optimization_barrier(
                (jnp.int32(index * rows), output, published)
            )
            scores = score(
                start,
                rows,
                sorted_inputs,
                pipelined=False,
                maxima=serial_fused,
                outputs=serial_outputs,
            )
            if serial_fused:
                # (maxima), (keys) or (maxima, keys), per serial_outputs.
                scores, maxima, *published_keys = scores
                published_keys = published_keys or [maxima]
            row_lengths, row_candidates = (
                jax.lax.dynamic_slice_in_dim(x, start, rows) for x in sorted_inputs[2:4]
            )
            if not stream_select:
                selected, row_candidates = indexer_select.select_indices_jax(
                    scores,
                    row_lengths,
                    row_candidates,
                    topk,
                    block_size,
                    candidate_write,
                    sparse_logits,
                    unordered,
                    batch_max,
                )
            else:
                if serial_folded:
                    selected = block_topk.block_topk(
                        scores,
                        row_lengths,
                        k=topk,
                        block_size=2 * select_block,
                        # pyrefly: ignore[unbound-name]
                        maxima=maxima,
                        maxima_block=select_block,
                    )
                else:
                    selected = select_topk(scores, valid_lengths=row_lengths)
                if publish_rows:
                    row_candidates = _publish_candidate_blocks(
                        scores,
                        row_lengths,
                        candidates.shape[1],
                        block_size,
                        unordered,
                        block_scores=(
                            # pyrefly: ignore[unbound-name]
                            published_keys[0]
                            if publication_keys
                            else publication.visible_block_scores(
                                # pyrefly: ignore[unbound-name]
                                maxima,
                                row_lengths,
                                block_size=block_size,
                            )
                            if serial_fused
                            else None
                        ),
                    )
            output, published = (
                jax.lax.dynamic_update_slice_in_dim(dst, src, start, axis=0)
                for dst, src in zip((output, published), (selected, row_candidates))
            )
        inverse = jnp.argsort(order)
        return output[inverse][:tokens], published[inverse][:tokens]

    if not stream_select or chunk_rows is None or chunk_rows > rows or padded != tokens:
        if driver is not None:
            raise ValueError("Selection drivers need the pipelined prefill selection")
        return select_serial()

    def after_selection(row_lengths, selected):
        """Hold a one-tile decode publication's lengths until its selection
        exists: issued at the scorer's end, the publication's SparseCore top-k
        ran before the attention's KV gather, which the SparseCore then queued
        behind it. (The lengths, not the keys: a barrier on the [rows, blocks]
        keys relayouts them twice.)"""
        if prefill_chunk_rows is not None or padded != chunk_rows:
            return row_lengths, selected
        return jax.lax.optimization_barrier((row_lengths, selected))

    def select_rows(start, rows, scores, group):
        row_lengths = jax.lax.dynamic_slice_in_dim(inputs[2], start, rows)
        if folded_select:
            scores, maxima, *published_keys = scores
            selected = block_topk.block_topk(
                scores,
                row_lengths,
                k=topk,
                block_size=2 * select_block,
                maxima=maxima,
                maxima_block=select_block,
                scheduling_group_id=group,
            )
            block_scores = (
                published_keys[0]
                if publication_keys
                else publication.visible_block_scores(
                    maxima, row_lengths, block_size=block_size
                )
            )
            publish_lengths, selected = after_selection(row_lengths, selected)
            return selected, _publish_candidate_blocks(
                scores,
                publish_lengths,
                candidates.shape[1],
                block_size,
                unordered,
                block_scores=block_scores,
                scheduling_group_id=group,
            )
        if block_select:
            scores, maxima = scores
            # One SparseCore pass ranks the block maxima for both outputs.
            return block_topk.block_topk(
                scores,
                row_lengths,
                k=topk,
                block_size=select_block,
                publish=candidates.shape[1] if publish_rows else 0,
                maxima=maxima,
                scheduling_group_id=group,
            )
        if fused_publish:
            # With publication_keys, S32 publication keys in place of maxima.
            scores, maxima = scores
        selected = select_topk(
            scores, valid_lengths=row_lengths, scheduling_group_id=group
        )
        if publish_rows:
            block_scores = (
                # pyrefly: ignore[unbound-name]
                maxima
                if publication_keys
                else publication.visible_block_scores(
                    # pyrefly: ignore[unbound-name]
                    maxima,
                    row_lengths,
                    block_size=block_size,
                )
                if fused_publish
                else None
            )
            publish_lengths = row_lengths
            if block_scores is not None:
                publish_lengths, selected = after_selection(row_lengths, selected)
            return selected, _publish_candidate_blocks(
                scores,
                publish_lengths,
                candidates.shape[1],
                block_size,
                unordered,
                block_scores=block_scores,
                scheduling_group_id=group,
            )
        return selected

    def select(tile, scores, group):
        return select_rows(tile * chunk_rows, chunk_rows, scores, group)

    def write_rows(start, selected, output):
        update = functools.partial(
            jax.lax.dynamic_update_slice_in_dim, start_index=start, axis=0
        )
        return jax.tree.map(update, output, selected)

    def write(tile, selected, output):
        return write_rows(tile * chunk_rows, selected, output)

    # Grouped requests need neither sorting nor output reordering, so no
    # runtime branch to the serial path: a branch costs an overlay load at its
    # entry. Score tiles may split a request; the kernel resumes it mid-group.
    output = jnp.full((tokens, topk), -1, jnp.int32)
    if publish_rows:
        output = (output, jnp.full(candidates.shape, -1, jnp.int32))
    # Batch-wide short-context bypass: every visible key, as in the reference.
    # A select rather than a cond keeps the scoring path free of branches.
    short = jnp.minimum(batch_max.max(), width) <= topk
    ids = jnp.arange(topk, dtype=jnp.int32)
    visible = jnp.where(ids < lengths[:tokens, None], ids, -1)
    pipeline = (
        indexer.pipeline_score_topk_bounded
        if prefill_chunk_rows is not None or publish_rows
        else indexer.pipeline_score_topk_unrolled
    )
    tile_args = (
        padded // chunk_rows,
        lambda tile: tile * chunk_rows,
        lambda start, group: score(
            start,
            chunk_rows,
            inputs,
            pipelined=True,
            group=group,
            maxima=block_select or folded_select or fused_publish,
            outputs=tile_outputs,
        ),
        select,
        write,
        output,
    )
    if driver is not None:
        if prefill_chunk_rows is None or publish_rows:
            raise ValueError("Selection drivers take prefill selections only")

        def final(start, rows, selected):
            return jnp.where(short, visible[start : start + rows], selected)

        selected, driven = driver(
            padded,
            chunk_rows,
            lambda start, rows, group: score(
                start,
                rows,
                inputs,
                pipelined=True,
                group=group,
                maxima=block_select or folded_select or fused_publish,
                outputs=tile_outputs,
            ),
            select_rows,
            write_rows,
            output,
            final,
        )
        return jnp.where(short, visible, selected), candidates, driven
    selected = pipeline(*tile_args)
    published = candidates
    if publish_rows:
        selected, published = selected
        published = jnp.where(valid_requests[:, None], published, -1)
    return jnp.where(short, visible, selected), published


def _prefill_plan(
    tokens: int,
    score_width: int,
    layout_args: tuple[int, ...],
    topk: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
) -> tuple[int, int] | None:
    """Rows per score tile and the resident score width of the overlapped
    prefill selection, or None where `select_fp8_indexer_jax` scores in one
    pass."""
    layout = PackedFP8Layout(*layout_args)
    width = paged_mqa_key_tile(
        score_width, layout.page_size, PACKED_FP8_MQA_CONFIG.key_tile
    )
    capacity = (score_width + width - 1) // width * width
    chunk = max(
        PACKED_FP8_PREFILL_QUERY_TILE,
        _INDEX_UNTILED_SCORE_ELEMENTS // max(capacity, 1),
    )
    if (
        width >= score_width
        or chunk >= tokens
        or tokens % chunk
        or candidate_write
        or sparse_logits
        or not unordered
        or topk > width
        or jax.default_backend() != "tpu"
    ):
        return None
    return chunk, min(score_width, width * PACKED_FP8_MQA_CONFIG.key_buffers)


def prefill_selection_tile_rows(
    tokens: int, score_width: int, layout_args: tuple[int, ...], topk: int
) -> int | None:
    """Rows per tile when `select_fp8_indexer_driven` can hand each tile's
    selection of an unordered, candidate-free scorer to a driver."""
    plan = _prefill_plan(tokens, score_width, layout_args, topk, False, False, True)
    if plan is None:
        return None
    chunk, resident = plan
    threshold = topk_reconstruction_threshold(topk)
    if not all(
        streaming_topk.is_supported(width, topk, reconstruct_threshold=threshold)
        for width in (resident, score_width)
    ):
        return None
    return chunk


def select_fp8_indexer_jax(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    query_start_loc: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
    score_width: int,
) -> tuple[jax.Array, jax.Array]:
    """Select exact FP8 scores with a bounded, overlapped prefill working set."""
    return select_fp8_indexer_driven(
        q,
        banks,
        page_table,
        weights,
        lengths,
        candidates,
        requests,
        batch_max,
        query_start_loc,
        layout_args,
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
        score_width,
    )


def select_fp8_indexer_driven(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    query_start_loc: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool,
    score_width: int,
    driver: Callable[[bool], Callable[..., tuple[jax.Array, Any]]] | None = None,
    long_keys: int | None = None,
) -> tuple[jax.Array, ...]:
    """`select_fp8_indexer_jax`, whose overlapped prefill pipeline a driver
    may replace.

    ``driver(long_rows)`` returns a replacement for `pipeline_score_topk_bounded`,
    which tiles the rows itself: it takes the padded row count, the score
    tile rows, ``score(start, rows, group)``, ``select(start, rows, scores,
    group)``, ``write(start, selected, output)``, the initial output and
    ``final(start, rows, selected)``, which applies the batch-wide
    short-context bypass to one tile's selection. Tiles may be any multiple
    of the scorer's query tile. It returns the selection and a result of its
    own, which is returned after the selection and candidates. It needs
    `prefill_selection_tile_rows`. ``long_rows`` says whether a row of the
    last score tile holds more than ``long_keys`` keys (always False
    without ``long_keys``, and for the streaming scorer).
    """
    arguments = (
        q,
        banks,
        page_table,
        weights,
        lengths,
        candidates,
        requests,
        batch_max,
        query_start_loc,
        layout_args,
        topk,
        block_size,
        candidate_write,
        sparse_logits,
        unordered,
    )
    plan = _prefill_plan(
        q.shape[0],
        score_width,
        layout_args,
        topk,
        candidate_write,
        sparse_logits,
        unordered,
    )
    if plan is None:
        if driver is not None:
            raise ValueError("Selection drivers need the overlapped prefill path")
        return _select_fp8_indexer_jax(*arguments, score_width)
    chunk, resident = plan

    def select(width, long_rows=False, **kwargs):
        if driver is not None:
            kwargs["driver"] = driver(long_rows)
        return _select_fp8_indexer_jax(*arguments, width, **kwargs)

    # Preserve score-buffer row boundaries for both widths. Contexts that fit
    # the scorer's K buffers narrow the scores and keep their keys resident,
    # which pays only when requests span several query groups: one-group
    # requests (decode rows) keep the streaming kernel's cross-group prefetch.
    live = (requests >= 0) & (requests < page_table.shape[0])
    live_lengths = jnp.where(live, lengths, 0)
    longest = live_lengths.max()
    grouped = jnp.all(requests[1:] >= requests[:-1])
    rows = query_start_loc[-1] - query_start_loc[0]
    spans = (query_start_loc[1:] > query_start_loc[:-1]).sum()
    group = paged_mqa_query_tile(PACKED_FP8_PREFILL_QUERY_TILE, q.shape[1])
    shared_keys = rows >= 2 * group * spans
    resident_keys = grouped & shared_keys & (longest <= resident)

    def resident_select(long_rows=False):
        return select(resident, long_rows, prefill_chunk_rows=chunk, reuse_keys=True)

    def streamed_select():
        return select(score_width, prefill_chunk_rows=chunk)

    if driver is None or long_keys is None:
        return jax.lax.cond(resident_keys, resident_select, streamed_select)
    # One switch rather than a cond in each branch: a branch entry costs an
    # overlay load.
    long_rows = live_lengths[-chunk:].max() > long_keys
    return jax.lax.switch(
        jnp.where(resident_keys, long_rows.astype(jnp.int32), 2),
        [resident_select, lambda: resident_select(True), streamed_select],
    )


def _prepare(
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
) -> tuple[jax.Array, ...]:
    return tuple(
        prepare_candidates(
            banks,
            page_table,
            candidates,
            requests,
            PackedFP8Layout(*layout),
            block,
            width,
        )
    )


def _select_from_prepared_candidates(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    gathered_candidates: tuple[jax.Array, ...],
    topk: int,
    candidate_block_size: int,
    unordered: bool,
    context_width: int,
) -> jax.Array:
    gathered_candidates = PreparedCandidates(*gathered_candidates)
    lengths = jnp.where(gathered_candidates.valid_queries, lengths, 0)
    ids = jnp.broadcast_to(
        jnp.arange(min(topk, context_width), dtype=jnp.int32),
        (q.shape[0], min(topk, context_width)),
    )
    visible = jnp.where(ids < lengths[:, None], ids, -1)
    selected = _score_and_select_candidates(
        q,
        weights,
        lengths,
        gathered_candidates,
        topk,
        candidate_block_size,
        unordered,
        context_width,
    )
    # A select, not a cond: a branch costs an overlay load at its entry and
    # keeps XLA from overlapping the selection with the layer's other work.
    # Scoring therefore also runs on short contexts and must accept them.
    return jnp.where(jnp.max(lengths) <= topk, visible, selected)
