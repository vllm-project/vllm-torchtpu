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
"""Top-k from materialized V4.1 scores and candidate block publication."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection import (
    publication,
    streaming_topk,
)

_SPARSECORE_LANES = 16
_SPARSECORE_MAX_TOPK = 4096


def _has_sparsecore() -> bool:
    """Return True when running on a TPU backend with SparseCore support."""
    return (
        jax.default_backend() == "tpu" and pltpu.get_tpu_info().sparse_core is not None
    )


def supports_topk_width(k: int) -> bool:
    """Whether the V4 SparseCore top-k kernel supports this output width."""
    return 0 < k <= _SPARSECORE_MAX_TOPK and k % _SPARSECORE_LANES == 0


def _compact_selected(records: jax.Array) -> jax.Array:
    """Sort valid (>= 0) indices ascending and move -1 to the tail."""
    limit = jnp.iinfo(jnp.int32).max
    records = jnp.sort(jnp.where(records >= 0, records, limit), axis=-1)
    return jnp.where(records == limit, -1, records)


def _prefix_count(mask: jax.Array, block: int = 128) -> jax.Array:
    """Inclusive ``cumsum(mask, -1)`` as exact blockwise 0/1 matmuls."""
    rows, width = mask.shape
    blocks = -(-width // block)
    x = jnp.pad(mask, ((0, 0), (0, blocks * block - width))).astype(jnp.bfloat16)
    x = x.reshape(rows, blocks, block)
    upper = jnp.triu(jnp.ones((block, block), jnp.bfloat16))
    inner = jnp.einsum("nbi,ij->nbj", x, upper, preferred_element_type=jnp.float32)
    totals = inner[..., -1].astype(jnp.bfloat16)  # at most `block`: exact
    strict = jnp.triu(jnp.ones((blocks, blocks), jnp.bfloat16), 1)
    before = jnp.einsum("nb,bc->nc", totals, strict, preferred_element_type=jnp.float32)
    return (inner + before[..., None]).reshape(rows, -1)[:, :width].astype(jnp.int32)


def _threshold_top_k(scores: jax.Array, k: int) -> jax.Array:
    """Ascending indices of ``jax.lax.top_k(scores, k)``, no sort.

    Finds the k-th largest value by bisecting an order-preserving integer key,
    breaks ties at it by lowest index (as top_k does), then compacts.
    """
    rows = scores.shape[0]
    # No -0.0 -> +0.0 folding: top_k ranks +0.0 above -0.0 (TPU and CPU), as
    # does the order-preserving key below.
    key = streaming_topk._ordered_bits(scores)

    def bisect(bit, threshold):
        candidate = threshold | (jnp.uint32(1) << (31 - bit).astype(jnp.uint32))
        enough = (key >= candidate[:, None]).sum(-1) >= k
        return jnp.where(enough, candidate, threshold)

    threshold = jax.lax.fori_loop(0, 32, bisect, jnp.zeros((rows,), jnp.uint32))
    above = key > threshold[:, None]
    tied = key == threshold[:, None]
    remaining = k - above.sum(-1)
    chosen = above | (tied & (_prefix_count(tied) <= remaining[:, None]))
    ranks = _prefix_count(chosen)
    targets = jnp.broadcast_to(jnp.arange(1, k + 1, dtype=jnp.int32), (rows, k))
    return jax.vmap(functools.partial(jnp.searchsorted, side="left"))(
        ranks, targets
    ).astype(jnp.int32)


def _sparsecore_top_k(
    scores: jax.Array,
    k: int,
    lengths: jax.Array,
    scheduling_group_id: int | None = None,
    *,
    ascending: bool = False,
) -> jax.Array:
    """Select visible IDs with -1 suffix padding using V4 SparseCore top-k.

    ``main``'s ``sparsecore_topk`` emits unsorted indices on its cooperative
    multi-subcore path, so callers requiring ascending IDs (such as candidate
    block publication for the FP8 bitmap fast path) set ``ascending=True``.
    """
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import sparsecore_topk
    from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
        get_vllm_model_wrapper_context,
        has_vllm_model_wrapper_context,
    )

    if not supports_topk_width(k):
        masked = jnp.where(
            jnp.arange(scores.shape[1]) < lengths[:, None], scores, -jnp.inf
        )
        values, ids = jax.lax.top_k(masked, k)
        return _compact_selected(jnp.where(values > -jnp.inf, ids, -1))
    select = functools.partial(
        sparsecore_topk, k=k, scheduling_group_id=scheduling_group_id
    )
    mesh = (
        get_vllm_model_wrapper_context().mesh
        if has_vllm_model_wrapper_context()
        else None
    )
    if mesh is None or mesh.size == 1:
        selected = select(scores, row_lengths=lengths)
    else:
        # Mosaic calls need manual partitioning; every device selects locally.
        selected = jax.shard_map(
            lambda s, n: select(s, row_lengths=n),
            mesh=mesh,
            in_specs=(P(), P()),
            out_specs=P(),
            check_vma=False,
        )(scores, lengths)
    return _compact_selected(selected) if ascending else selected


def _visible_top_k(
    scores: jax.Array,
    k: int,
    bound: jax.Array,
    lengths: jax.Array | None = None,
    unordered: bool = False,
) -> jax.Array:
    """Select within the smallest bucket covering bound, or stream unordered rows.

    Ordered IDs ascend by column with -1 padding at the tail. Masked scores
    become -1. Input columns beyond each visible length are -inf.
    """
    width = scores.shape[1]
    if (
        unordered
        and lengths is not None
        and width >= 2048
        and width % 16 == 0
        and k % 16 == 0
        and _has_sparsecore()
    ):
        return _sparsecore_top_k(scores, k, jnp.minimum(lengths, width))

    def select(columns, scores):
        scores = scores[:, :columns]
        if scores.shape[0] >= 16 and columns >= 2048:
            return _threshold_top_k(scores, k)
        return jnp.sort(jax.lax.top_k(scores, k)[1], axis=-1)

    buckets = []
    bucket = max(k, 1024)
    while bucket < width:
        buckets.append(bucket)
        bucket *= 2
    buckets.append(width)
    if len(buckets) == 1:
        ids = select(width, scores)
    else:
        branch = jnp.searchsorted(jnp.asarray(buckets[:-1]), bound, side="left")
        ids = jax.lax.switch(
            branch, [functools.partial(select, b) for b in buckets], scores
        )
    values = jnp.take_along_axis(scores, ids, axis=1)
    ids = jnp.where(values > -jnp.inf, ids, -1)
    return _compact_selected(ids)


def publish_candidate_blocks(
    scores,
    lengths,
    count,
    block_size,
    unordered,
    *,
    block_scores=None,
    scheduling_group_id=None,
):
    """Match vLLM candidate_blocks.py: per-query block maxima and newest block.

    Rows ascend with -1 suffix padding, so FP8 candidate metadata skips its sort.
    """
    lengths = jnp.clip(lengths, 0, scores.shape[1])
    if block_scores is None:
        block_scores = publication.candidate_block_scores(
            scores, lengths, block_size=block_size
        )

    blocks = block_scores.shape[1]
    cand_k = min(count, blocks)
    # Wider k falls back to `lax.top_k` inside `_sparsecore_top_k`.
    if (
        unordered
        and blocks >= 2048
        and blocks % 16 == 0
        and supports_topk_width(cand_k)
        and _has_sparsecore()
    ):
        block_lengths = (lengths + block_size - 1) // block_size
        published = _sparsecore_top_k(
            block_scores,
            cand_k,
            jnp.minimum(block_lengths, blocks),
            scheduling_group_id,
            ascending=True,
        ).astype(jnp.int32)
    else:
        values, ids = jax.lax.top_k(block_scores, cand_k)
        published = _compact_selected(jnp.where(values > -jnp.inf, ids, -1))
    return jnp.pad(published, ((0, 0), (0, count - cand_k)), constant_values=-1)


def select_indices_from_scores(
    scores: jax.Array,
    lengths: jax.Array,
    candidates: jax.Array,
    topk: int,
    block_size: int,
    candidate_write: bool,
    sparse_logits: bool,
    unordered: bool = False,
    batch_max: jax.Array | None = None,
    *,
    start: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Source publishes candidates without filtering its own selection.

    ``unordered``: see ``_visible_top_k`` (the selection may come back in any
    order with ``-1`` anywhere; FP8 attention re-sorts via ``compact_records``).
    ``batch_max``: the whole batch's longest length when ``scores`` holds only
    part of the batch's queries (defaults to ``lengths.max()``).
    """
    count, width = scores.shape
    if topk < 1 or width < 1 or block_size < 1:
        raise ValueError("Positive top-k, score width and block size required")
    if candidate_write and sparse_logits:
        raise ValueError("Candidate sources must not use sparse logits")
    if candidates.ndim != 2 or (start is None and candidates.shape[0] != count):
        raise ValueError("Candidate rows must match query rows")
    lengths = jnp.clip(lengths.reshape(count), 0, width)
    batch_max = (
        lengths.max() if batch_max is None else jnp.clip(batch_max.max(), 0, width)
    )
    scores = jnp.where(jnp.arange(width) < lengths[:, None], scores, -jnp.inf)
    published = candidates
    limited = candidates.shape[1] * block_size < width
    if candidate_write and limited:
        published = publish_candidate_blocks(
            scores, lengths, candidates.shape[1], block_size, unordered
        )
    elif sparse_logits and limited:
        if start is not None:
            candidates = jnp.take(
                candidates,
                start + jnp.arange(count),
                axis=0,
                mode="fill",
                fill_value=-1,
            )
        blocks = (width + block_size - 1) // block_size
        # One extra column absorbs invalid IDs; align the scatter rows to 128.
        ids = jnp.where((candidates >= 0) & (candidates < blocks), candidates, blocks)
        membership = jnp.zeros((count, (blocks // 128 + 1) * 128), jnp.int32)
        membership = membership.at[jnp.arange(count)[:, None], ids].add(1)
        allowed = jnp.repeat(membership[:, :blocks] > 0, block_size, axis=1)[:, :width]
        scores = jnp.where(allowed | (batch_max <= topk), scores, -jnp.inf)
    return _visible_top_k(
        scores, min(topk, width), lengths.max(), lengths, unordered
    ), published
