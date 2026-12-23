# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 indexer: candidate preparation, scoring, selection and op registration."""

import functools
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import torch
from jax.experimental import xla_metadata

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
    PackedFP8Layout,
    read_fp8_records,
    write_fp8_records,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    PreparedCandidates,
    candidate_group_capacity,
    candidate_key_rows,
    candidate_region_rows,
    prepare_candidates,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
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
from vllm_torchtpu.kernels.experimental import decode_preparation

from . import indexer_select
from .indexer_select import (
    _INDEX_UNTILED_SCORE_ELEMENTS,
    _publish_candidate_blocks,
    _register,
)

if TYPE_CHECKING:
    from .indexer_cache import PackedFP8IndexCacheRows

_query_op = None
_write_op = None
_read_op = None
_select_op = None
_prepare_op = None
_prefetch_op = None
_resolve_op = None
_prepared_select_op = None
# Keys per block maximum that block top-k reduces on SparseCore for layers
# without candidate publication: one maximum per half 16-lane vector.
_BLOCK_TOPK_BLOCK = 8


def reads_prepared_candidates(
    rows: int,
    candidates: torch.Tensor,
    *,
    block_size: int,
    sparse_logits: bool,
    score_width: int,
    stage_cache: dict[Any, Any] | None,
) -> bool:
    """Whether the indexer scores stage-shared gathered candidate K."""
    return (
        sparse_logits
        and stage_cache is not None
        and rows > 0
        and block_size in (8, 16, 32, 64, 128)
        and 0 < candidates.shape[1] * block_size < score_width
    )


class _Prefetched(NamedTuple):
    """`_prefetch_op` outputs: candidate K a decode bucket gathered ahead of
    its scorer, unread placeholders at other sizes (`_resolve_op`)."""

    arrays: tuple[torch.Tensor, ...]


def _candidate_keys_key(
    cache: "PackedFP8IndexCacheRows",
    candidates: torch.Tensor,
    stage_cache: dict[Any, Any],
    *,
    block_size: int,
    score_width: int,
    source_prefix: str,
    candidate_source: int | None,
) -> tuple:
    assert candidate_source is not None
    return (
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


def prefetch_candidate_keys(
    cache: "PackedFP8IndexCacheRows",
    page_table: torch.Tensor,
    candidates: torch.Tensor,
    requests: torch.Tensor,
    *,
    block_size: int,
    score_width: int,
    stage_cache: dict[Any, Any],
    source_prefix: str,
    candidate_source: int | None,
) -> None:
    """Issue the stage's candidate K gather ahead of its first scorer.

    Only decode buckets gather here (`_prefetch`); at other sizes the
    scorer's `prepared_candidate_keys` gathers as it would without this call.
    """
    key = _candidate_keys_key(
        cache,
        candidates,
        stage_cache,
        block_size=block_size,
        score_width=score_width,
        source_prefix=source_prefix,
        candidate_source=candidate_source,
    )
    if key in stage_cache:
        return
    assert _prefetch_op is not None
    stage_cache[key] = _Prefetched(
        _prefetch_op(
            cache.banks,
            page_table.int(),
            candidates.int(),
            requests.int(),
            cache._layout_args(),
            block_size,
            score_width,
        )
    )


def prepared_candidate_keys(
    cache: "PackedFP8IndexCacheRows",
    page_table: torch.Tensor,
    candidates: torch.Tensor,
    requests: torch.Tensor,
    *,
    block_size: int,
    score_width: int,
    stage_cache: dict[Any, Any],
    source_prefix: str,
    candidate_source: int | None,
) -> tuple[torch.Tensor, ...]:
    """Candidate K gathered once per stage for one candidate publication.

    The first caller of a stage gathers, or takes what
    `prefetch_candidate_keys` issued; later callers with the same Index-K
    and publication versions reuse it.
    """
    key = _candidate_keys_key(
        cache,
        candidates,
        stage_cache,
        block_size=block_size,
        score_width=score_width,
        source_prefix=source_prefix,
        candidate_source=candidate_source,
    )
    gathered_candidates = stage_cache.get(key)
    arguments = (
        cache.banks,
        page_table.int(),
        candidates.int(),
        requests.int(),
        cache._layout_args(),
        block_size,
        score_width,
    )
    if isinstance(gathered_candidates, _Prefetched):
        assert _resolve_op is not None
        gathered_candidates = _resolve_op(gathered_candidates.arrays, *arguments)
        stage_cache[key] = gathered_candidates
    elif gathered_candidates is None:
        assert _prepare_op is not None
        gathered_candidates = _prepare_op(*arguments)
        stage_cache[key] = gathered_candidates
    return gathered_candidates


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
    if reads_prepared_candidates(
        q.shape[0],
        candidates,
        block_size=block_size,
        sparse_logits=sparse_logits,
        score_width=score_width,
        stage_cache=stage_cache,
    ):
        assert stage_cache is not None
        gathered_candidates = prepared_candidate_keys(
            cache,
            page_table,
            candidates,
            requests,
            block_size=block_size,
            score_width=score_width,
            stage_cache=stage_cache,
            source_prefix=source_prefix,
            candidate_source=candidate_source,
        )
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
    global _query_op, _write_op, _read_op, _select_op, _prepare_op
    global _prefetch_op, _resolve_op, _prepared_select_op
    if _query_op is not None:
        return

    def fake_query(q, positions, cos_sin, weights):
        return torch.empty_like(q, dtype=torch.float8_e4m3fn), torch.empty_like(
            weights, dtype=torch.float32
        )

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
        groups = candidate_group_capacity(
            tokens, page_table.shape[0], minimum=torch.sym_min
        )
        count *= 2
        key_pages = (count * block + PAGE_RECORDS - 1) // PAGE_RECORDS
        fragment = min(block, PackedFP8Layout(*layout).page_size)
        key_rows = candidate_key_rows(
            groups,
            key_pages * (PAGE_RECORDS // fragment),
            fragment,
            PackedFP8Layout(*layout).page_size,
            len(banks),
        )
        return (
            banks[0].new_empty((key_rows, 128)),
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
    _prefetch_op = _register(
        "pallas::dsv41_packed_fp8_prefetch_candidates", _prefetch, fake_prepare, 4, 3
    )
    _resolve_op = _register(
        "pallas::dsv41_packed_fp8_resolve_candidates",
        _resolve,
        lambda prefetched, *arguments: fake_prepare(*arguments),
        5,
        3,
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

    values, scales = rope_quant(q, positions, cos_sin, power_of_two=True)
    return values, weights.astype(jnp.float32) * scales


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
            group_rows=candidate_region_rows(
                candidate_block_ids.shape[1], candidate_block_size
            ),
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


def _drop_unread_pages(
    pages: jax.Array,
    lengths: jax.Array,
    requests: jax.Array,
    query_start_loc: jax.Array,
    page_size: int,
) -> jax.Array:
    """Mark page-table entries past every row of their request as -1.

    Block tables repeat the null page there, and resident key tiles load whole:
    repeated reads of one page serialize. The scorer spreads -1 entries over
    distinct pages and scores them -inf, as it does every key past a row's
    length. A row counts toward its request by `requests` and by
    `query_start_loc`, so the bound holds whichever the scorer follows.
    """
    groups = pages.shape[0]
    rows = jnp.arange(lengths.shape[0], dtype=jnp.int32)
    by_offsets = jnp.minimum(
        (query_start_loc[None, 1:] <= rows[:, None]).sum(1, dtype=jnp.int32),
        groups - 1,
    )
    ids = jnp.arange(groups, dtype=jnp.int32)
    owned = (requests[None, :] == ids[:, None]) | (by_offsets[None, :] == ids[:, None])
    longest = jnp.max(jnp.where(owned, lengths[None, :], 0), axis=1)
    columns = jnp.arange(pages.shape[1], dtype=jnp.int32) * page_size
    return jnp.where(columns[None, :] < longest[:, None], pages, -1)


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
) -> tuple[jax.Array, jax.Array]:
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
    chunk_rows = prefill_chunk_rows or indexer_query_rows(tokens, query_tile)
    publish_rows = candidate_write and candidates.shape[1] * block_size < width
    two_tiles = tokens == 2 * chunk_rows
    if (
        prefill_chunk_rows is None
        and publish_rows
        and two_tiles
        and chunk_rows <= rows < tokens
    ):
        # A decode bucket of two score/top-k tiles past the score bound (192
        # rows of 1M-key scores) pipelines them as smaller buckets do its one,
        # instead of scoring padded chunks serially. Both tiles' scores stay
        # live (2 x 384 MiB at 1M keys), past the untiled bound.
        rows = chunk_rows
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
    if reuse_keys:
        # Only resident tiles load whole: streamed tiles (decode included)
        # already skip pages past each row.
        pages = _drop_unread_pages(
            pages, lengths, safe_requests, query_start_loc, layout.page_size
        )
    # Trailing padding rows belong to the last request, as in safe_requests.
    query_offsets = jnp.minimum(query_start_loc.astype(jnp.int32), tokens)
    query_offsets = query_offsets.at[-1].set(tokens)
    if padded > tokens:
        # Tile padding rows own request 0, after its rows once sorted.
        query_offsets = query_offsets.at[1:].add(padded - tokens)
    stream_select = (
        unordered
        and not sparse_logits
        and streaming_topk.is_supported(
            width,
            topk,
            reconstruct_threshold=topk_reconstruction_threshold(topk),
        )
    )
    select_topk = functools.partial(
        streaming_topk.streaming_topk,
        k=topk,
        exclude_neg_inf=True,
        reconstruct_threshold=topk_reconstruction_threshold(topk),
        # Attention re-sorts the records; skip ID tie-breaks and output sorting.
        unordered=unordered,
    )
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
    pool = banks[0] if len(banks) == 1 else banks

    def score(start, rows, inputs, *, pipelined, group=None, maxima=False):
        """Scores of `rows` queries from `start`; decode tiles share the inputs.

        `maxima` also returns the scores' block maxima for block top-k.
        """
        shared = pipelined and prefill_chunk_rows is None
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
            scores = score(start, rows, sorted_inputs, pipelined=False)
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
                selected = select_topk(scores, valid_lengths=row_lengths)
                if publish_rows:
                    row_candidates = _publish_candidate_blocks(
                        scores, row_lengths, candidates.shape[1], block_size, unordered
                    )
            output, published = (
                jax.lax.dynamic_update_slice_in_dim(dst, src, start, axis=0)
                for dst, src in zip((output, published), (selected, row_candidates))
            )
        inverse = jnp.argsort(order)
        return output[inverse][:tokens], published[inverse][:tokens]

    if not stream_select or chunk_rows is None or chunk_rows > rows or padded != tokens:
        return select_serial()

    def select(tile, scores, group):
        row_lengths = jax.lax.dynamic_slice_in_dim(
            inputs[2], tile * chunk_rows, chunk_rows
        )
        if folded_select:
            scores, maxima = scores
            selected = block_topk.block_topk(
                scores,
                row_lengths,
                k=topk,
                block_size=2 * select_block,
                maxima=maxima,
                maxima_block=select_block,
                scheduling_group_id=group,
            )
            return selected, _publish_candidate_blocks(
                scores,
                row_lengths,
                candidates.shape[1],
                block_size,
                unordered,
                block_scores=publication.visible_block_scores(
                    maxima, row_lengths, block_size=block_size
                ),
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
        selected = select_topk(
            scores, valid_lengths=row_lengths, scheduling_group_id=group
        )
        if publish_rows:
            return selected, _publish_candidate_blocks(
                scores,
                row_lengths,
                candidates.shape[1],
                block_size,
                unordered,
                scheduling_group_id=group,
            )
        return selected

    def write(tile, selected, output):
        update = functools.partial(
            jax.lax.dynamic_update_slice_in_dim, start_index=tile * chunk_rows, axis=0
        )
        return jax.tree.map(update, output, selected)

    # Grouped requests need neither sorting nor output reordering, so no
    # runtime branch to the serial path: a branch costs an overlay load at its
    # entry. Score tiles may split a request; the kernel resumes it mid-group.
    output = jnp.full((tokens, topk), -1, jnp.int32)
    if publish_rows:
        output = (output, jnp.full(candidates.shape, -1, jnp.int32))
    pipeline = (
        indexer.pipeline_score_topk_bounded
        if prefill_chunk_rows is not None or publish_rows
        else indexer.pipeline_score_topk_unrolled
    )
    selected = pipeline(
        padded // chunk_rows,
        lambda tile: tile * chunk_rows,
        lambda start, group: score(
            start,
            chunk_rows,
            inputs,
            pipelined=True,
            group=group,
            maxima=block_select or folded_select,
        ),
        select,
        write,
        output,
    )
    published = candidates
    if publish_rows:
        selected, published = selected
        published = jnp.where(valid_requests[:, None], published, -1)
    # Batch-wide short-context bypass: every visible key, as in the reference.
    # A select rather than a cond keeps the scoring path free of branches.
    short = jnp.minimum(batch_max.max(), width) <= topk
    ids = jnp.arange(topk, dtype=jnp.int32)
    visible = jnp.where(ids < lengths[:tokens, None], ids, -1)
    return jnp.where(short, visible, selected), published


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
        or chunk >= q.shape[0]
        or q.shape[0] % chunk
        or candidate_write
        or sparse_logits
        or not unordered
        or topk > width
        or jax.default_backend() != "tpu"
    ):
        return _select_fp8_indexer_jax(*arguments, score_width)

    # Preserve score-buffer row boundaries for both widths. Contexts that fit
    # the scorer's K buffers narrow the scores and keep their keys resident,
    # which pays only when requests span several query groups: one-group
    # requests (decode rows) keep the streaming kernel's cross-group prefetch.
    resident = min(score_width, width * PACKED_FP8_MQA_CONFIG.key_buffers)
    live = (requests >= 0) & (requests < page_table.shape[0])
    longest = jnp.where(live, lengths, 0).max()
    grouped = jnp.all(requests[1:] >= requests[:-1])
    rows = query_start_loc[-1] - query_start_loc[0]
    spans = (query_start_loc[1:] > query_start_loc[:-1]).sum()
    group = paged_mqa_query_tile(PACKED_FP8_PREFILL_QUERY_TILE, q.shape[1])
    shared_keys = rows >= 2 * group * spans
    return jax.lax.cond(
        grouped & shared_keys & (longest <= resident),
        lambda: _select_fp8_indexer_jax(
            *arguments, resident, prefill_chunk_rows=chunk, reuse_keys=True
        ),
        lambda: _select_fp8_indexer_jax(
            *arguments, score_width, prefill_chunk_rows=chunk
        ),
    )


def _prepare(
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
    overlapped: bool = False,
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
            overlapped=overlapped,
        )
    )


def _prefetch_admitted(tokens: int) -> bool:
    return decode_preparation.admit(
        "candidate_prefetch",
        tokens=tokens,
        buckets=decode_preparation.CANDIDATE_PREFETCH_TOKENS,
        report=False,
    )


def _prefetch(
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
) -> tuple[jax.Array, ...]:
    """`_prepare` ahead of the scorer at decode buckets; elsewhere placeholders
    `_resolve` never reads, so XLA drops this call."""
    arguments = (banks, page_table, candidates, requests, layout, block, width)
    if _prefetch_admitted(candidates.shape[0]):
        return _prepare(*arguments, overlapped=True)
    shapes = jax.eval_shape(functools.partial(_prepare, *arguments))
    return tuple(jnp.zeros(shape.shape, shape.dtype) for shape in shapes)


def _resolve(
    prefetched: tuple[jax.Array, ...],
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    candidates: jax.Array,
    requests: jax.Array,
    layout: tuple[int, ...],
    block: int,
    width: int,
) -> tuple[jax.Array, ...]:
    """The prefetched candidate K at decode buckets, else `_prepare` here."""
    if _prefetch_admitted(candidates.shape[0]):
        return tuple(prefetched)
    return _prepare(banks, page_table, candidates, requests, layout, block, width)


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
