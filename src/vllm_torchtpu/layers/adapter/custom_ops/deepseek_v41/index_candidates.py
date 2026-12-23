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
"""V4.1 candidate gathering and top-k over the gathered FP8 keys."""

import functools
import inspect

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection import (
    streaming_topk,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8 import (
    candidates as _fp8_candidates,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8 import (
    sparse_logits as _fp8_sparse_logits,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    indexer_query_rows,
    topk_reconstruction_threshold,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.selection import (
    TileBlocks,
    select_topk_indices,
)

from .indexer_select import (
    _compact_selected,
    publish_candidate_blocks,
    select_indices_from_scores,
)

PreparedCandidates = _fp8_candidates.PreparedCandidates
prepare_candidate_keys = _fp8_candidates.prepare_candidate_keys
candidate_windows = _fp8_sparse_logits.candidate_windows
fp8_gathered_mqa_logits = _fp8_sparse_logits.fp8_gathered_mqa_logits


def sparsecore_gather_alignment() -> int | None:
    """Return TPU lane alignment for SparseCore gather, or None if unavailable."""
    if jax.default_backend() != "tpu":
        return None
    info = pltpu.get_tpu_info()
    if info.sparse_core is None:
        return None
    return info.num_lanes


def can_gather_candidate_keys(
    block_size: int,
    count: int,
    width: int,
    page_size: int,
    *,
    alignment: int | None = None,
) -> bool:
    """Return True when candidate keys satisfy SparseCore metadata/gather guards."""
    if (
        block_size not in (8, 16, 32, 64, 128)
        or count < 0
        or count * block_size >= width
        or page_size < block_size
        or page_size % block_size != 0
    ):
        return False
    per_page = page_size // block_size
    if per_page & (per_page - 1):
        return False
    if alignment is None:
        alignment = sparsecore_gather_alignment()
    if alignment is None:
        return False
    return count % alignment == 0


def should_skip_candidates(
    batch_max: jax.Array, context_width: int, topk: int
) -> jax.Array:
    """Shared batch-wide short-context bypass predicate for candidate paths."""
    return jnp.minimum(batch_max.max(), context_width) <= topk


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
    batch_max: jax.Array,
    gathered_candidates: tuple[jax.Array, ...],
    topk: int,
    candidate_block_size: int,
    unordered: bool,
    context_width: int,
) -> jax.Array:
    gathered_candidates = PreparedCandidates(*gathered_candidates)
    lengths = jnp.where(
        gathered_candidates.valid_queries, jnp.clip(lengths, 0, context_width), 0
    )

    ids = jnp.arange(min(topk, context_width), dtype=jnp.int32)
    return jax.lax.cond(
        should_skip_candidates(batch_max, context_width, topk),
        lambda: jnp.where(ids < lengths[:, None], ids, -1),
        lambda: _score_and_select_candidates(
            q,
            weights,
            lengths,
            gathered_candidates,
            topk,
            candidate_block_size,
            unordered,
            context_width,
        ),
    )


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
    """Select this layer's tokens and optionally publish blocks for later layers."""
    if candidate_write and sparse_logits:
        raise ValueError("Candidate sources must not use sparse logits")
    layout = PackedFP8Layout(*layout_args)
    count = candidates.shape[1]
    gather = (
        sparse_logits
        and q.shape[0] > 0
        and can_gather_candidate_keys(block_size, count, score_width, layout.page_size)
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
            layout,
            topk,
            unordered and not filter_candidates,
            score_width,
            from_scores=from_scores,
            blocks=blocks,
            narrow_prefill=not candidate_write and not filter_candidates,
        )
        return result if blocks else (result, candidates)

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
        should_skip_candidates(batch_max, score_width, topk), dense, from_candidates
    )
