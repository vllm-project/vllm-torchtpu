# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 candidate gathering and top-k over the gathered FP8 keys."""

import functools
import inspect
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.deepseek_v41.index_selection import streaming_topk
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import PackedFP8Layout
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.candidates import (
    PreparedCandidates,
    prepare_candidate_keys,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.sparse_logits import (
    candidate_windows,
    fp8_gathered_mqa_logits,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    indexer_query_rows,
    topk_reconstruction_threshold,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.selection import (
    TileBlocks,
    select_topk_indices,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.shared import Plan

from .indexer_select import (
    _compact_selected,
    publish_candidate_blocks,
    select_indices_from_scores,
)


def can_gather_candidate_keys(block_size: int, count: int, width: int) -> bool:
    return block_size in (8, 16, 32, 64, 128) and count * block_size < width


def _select_candidate_tokens(
    scores: jax.Array,
    candidates: jax.Array,
    *,
    k: int,
    block_size: int,
    unordered: bool,
    valid_lengths: jax.Array,
) -> jax.Array:
    """Select compact scores and map winners to logical token IDs."""
    if k == 0:
        return jnp.empty((scores.shape[0], 0), jnp.int32)
    threshold = topk_reconstruction_threshold(k)
    if unordered and streaming_topk.is_supported(
        scores.shape[1],
        k,
        reconstruct_threshold=threshold,
        logical_block_count=candidates.shape[1],
    ):
        return streaming_topk.streaming_topk(
            scores,
            valid_lengths=valid_lengths.reshape(-1, 1),
            logical_blocks=candidates,
            k=k,
            exclude_neg_inf=True,
            unordered=True,
            reconstruct_threshold=threshold,
        )

    def token_ids(slots):
        blocks = jnp.take_along_axis(candidates, slots // block_size, axis=1)
        return blocks * block_size + slots % block_size

    if unordered:
        values, slots = jax.lax.top_k(scores, k)
        return jnp.where(jnp.isfinite(values), token_ids(slots), -1)
    slots = jnp.broadcast_to(jnp.arange(scores.shape[1]), scores.shape)
    # Prepared blocks can have two ascending runs. Break ties by logical token ID.
    _, ids, values = jax.lax.sort(
        (~streaming_topk._ordered_bits(scores), token_ids(slots), scores),
        dimension=1,
        num_keys=2,
    )
    return _compact_selected(jnp.where(values[:, :k] > -jnp.inf, ids[:, :k], -1))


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
    keys, block_ids, offsets, valid, spans = gathered_candidates
    capacity = block_ids.shape[1] * candidate_block_size
    k = min(topk, context_width, capacity)
    lengths = jnp.where(valid, jnp.clip(lengths, 0, context_width), 0)
    windows = candidate_windows(block_ids, spans, lengths, candidate_block_size)
    visible = jnp.maximum(windows[:, 2], windows[:, 3]) - windows[:, 0]
    rows = q.shape[0]
    chunk = indexer_query_rows(rows, PACKED_FP8_MQA_CONFIG.query_tile)
    if not unordered:
        chunk = rows
    scorer = (
        fp8_gathered_mqa_logits
        if chunk == rows
        else inspect.unwrap(fp8_gathered_mqa_logits)
    )
    selections = []
    for start in range(0, rows, chunk):
        scores = scorer(
            q,
            keys,
            weights.astype(jnp.float32),
            windows,
            query_start_loc=offsets,
            output_width=capacity,
            query_start=jnp.int32(start),
            query_count=chunk,
        )
        tile = slice(start, start + chunk)
        selections.append(
            _select_candidate_tokens(
                scores,
                block_ids[tile],
                k=k,
                block_size=candidate_block_size,
                unordered=unordered,
                valid_lengths=visible[tile],
            )
        )
    selected = jnp.concatenate(selections)
    return jnp.pad(
        selected,
        ((0, 0), (0, min(topk, context_width) - k)),
        constant_values=-1,
    )


def select_from_prepared_candidates(
    q: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    gathered_candidates: tuple[jax.Array, ...],
    topk: int,
    candidate_block_size: int,
    unordered: bool,
    context_width: int,
) -> jax.Array:
    gathered = PreparedCandidates(*gathered_candidates)
    lengths = jnp.where(gathered.valid_queries, lengths, 0)
    # Preparation leaves the blocks of an all-short batch unset, so score it as
    # empty. A `cond` would keep the ops that follow out of the last top-k wait.
    short = jnp.max(lengths) <= topk
    gathered = gathered._replace(
        candidate_block_ids=jnp.where(short, -1, gathered.candidate_block_ids),
        block_spans=jnp.where(short, 0, gathered.block_spans),
    )
    selected = _score_and_select_candidates(
        q,
        weights,
        lengths,
        gathered,
        topk,
        candidate_block_size,
        unordered,
        context_width,
    )
    ids = jnp.arange(min(topk, context_width), dtype=jnp.int32)
    return jnp.where(short, jnp.where(ids < lengths[:, None], ids, -1), selected)


def select_indices_and_blocks(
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
    """Select this layer's tokens and optionally publish blocks for later layers.

    The signature is a registered op's: arrays and plain values only.
    """
    return _select(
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


def select_dense_and_consume(
    q: jax.Array,
    banks: tuple[jax.Array, ...],
    page_table: jax.Array,
    weights: jax.Array,
    lengths: jax.Array,
    requests: jax.Array,
    batch_max: jax.Array,
    query_start_loc: jax.Array,
    layout_args: tuple[int, ...],
    topk: int,
    block_size: int,
    score_width: int,
    consume: Callable,
    plan: Plan | None = None,
) -> tuple[jax.Array, Any]:
    """Unordered dense selection whose IDs ``consume`` takes as they are selected.

    See `select_topk_indices`. Returns the IDs and the consumer's final state.
    """
    return _select(
        q,
        banks,
        page_table,
        weights,
        lengths,
        jnp.empty((q.shape[0], 0), jnp.int32),
        requests,
        batch_max,
        query_start_loc,
        layout_args,
        topk,
        block_size,
        False,
        False,
        True,
        score_width,
        consume=consume,
        plan=plan,
    )


def _select(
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
    consume: Callable | None = None,
    plan: Plan | None = None,
) -> tuple[jax.Array, Any]:
    """`select_indices_and_blocks`; with ``consume`` (dense selection only), the
    second result is the consumer's final state instead of the candidates."""
    if candidate_write and sparse_logits:
        raise ValueError("Candidate sources must not use sparse logits")
    if consume is not None and (candidate_write or sparse_logits):
        raise ValueError("A selection consumer takes the dense selection")
    count = candidates.shape[1]
    gather = (
        sparse_logits
        and q.shape[0] > 0
        and can_gather_candidate_keys(block_size, count, score_width)
    )
    filter_candidates = sparse_logits and not gather
    blocks = None
    if candidate_write and count and count * block_size < score_width:
        blocks = TileBlocks(count, block_size, publish_candidate_blocks)

    from_scores = functools.partial(
        select_indices_from_scores,
        candidates=candidates,
        topk=topk,
        block_size=block_size,
        candidate_write=candidate_write,
        sparse_logits=filter_candidates,
        unordered=unordered,
        batch_max=batch_max,
    )

    def dense():
        result = select_topk_indices(
            q,
            banks,
            page_table,
            weights,
            lengths,
            requests,
            batch_max,
            query_start_loc,
            PackedFP8Layout(*layout_args),
            topk,
            unordered and not filter_candidates,
            score_width,
            from_scores=from_scores,
            blocks=blocks,
            narrow_prefill=not candidate_write and not filter_candidates,
            consume=consume,
            plan=plan,
        )
        return result if blocks or consume else (result, candidates)

    if not gather:
        return dense()

    def from_candidates():
        if not count:
            return jnp.full(
                (q.shape[0], min(topk, score_width)), -1, jnp.int32
            ), candidates
        prepared = prepare_candidate_keys(
            banks,
            page_table,
            candidates,
            requests,
            layout_args,
            block_size,
            score_width,
        )
        return _score_and_select_candidates(
            q, weights, lengths, prepared, topk, block_size, unordered, score_width
        ), candidates

    # TP shards share the batch-wide short-context bypass.
    return jax.lax.cond(
        jnp.minimum(batch_max.max(), score_width) <= topk, dense, from_candidates
    )
