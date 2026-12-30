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
"""Pool scoring and top-k selection for the GLM-5.3-Flash kpool indexer.

The Index-K cache uses the packed FP8 page layout of
``kernels.index_selection.fp8.cache`` with one record per pool.
On TPU the scores come from ``fp8_paged_mqa_logits`` and the selection from the
SparseCore top-k kernels. The pure-JAX functions here define the same results
for CPU tests and for backends without those kernels.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import (
    sparsecore_topk,
    supports_topk_width,
)
from vllm_torchtpu.kernels.glm53_dsa.kpool import (
    INDEX_TOPK_POOLS,
    unpack_index_records,
)
from vllm_torchtpu.kernels.index_selection import streaming_topk
from vllm_torchtpu.kernels.index_selection.fp8.cache import (
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
    as_int32,
)

# The SparseCore direct selector is used from this score width up.
_SPARSECORE_MIN_WIDTH = 2048


def gather_index_records(
    banks: tuple[jax.Array, ...], records: jax.Array, layout: PackedFP8Layout
) -> tuple[jax.Array, jax.Array]:
    """Read packed records as raw words.

    Args:
        banks: One or two int32 or uint32 ``[rows, 128]`` owners.
        records: int32 logical record ids of any shape.
        layout: Placement of the pages inside the banks.

    Returns:
        ``(words [..., 33] int32, valid [...] bool)``; invalid ids read zeros.
    """
    layout.validate(tuple(bank.shape[0] for bank in banks))
    shape = records.shape
    flat = records.reshape(-1)
    capacity = layout.pages * layout.page_size
    valid = (flat >= 0) & (flat < capacity)
    safe = jnp.clip(flat, 0, capacity - 1)
    base = layout.page_offset + (safe // layout.page_size) * layout.page_stride
    addresses = (
        base[:, None] * PAGE_RECORDS
        + jnp.arange(PAGE_ROWS)[None, :] * layout.page_size
        + (safe % layout.page_size)[:, None]
    )
    words = jnp.zeros(addresses.shape, jnp.int32)
    offset = 0
    for bank in banks:
        local = addresses // PAGE_RECORDS - offset
        active = valid[:, None] & (local >= 0) & (local < bank.shape[0])
        gathered = bank[jnp.clip(local, 0, bank.shape[0] - 1), addresses % PAGE_RECORDS]
        words = jnp.where(active, as_int32(gathered), words)
        offset += bank.shape[0]
    return words.reshape(*shape, PAGE_ROWS), valid.reshape(shape)


def paged_index_scores_reference(
    q: jax.Array,
    kv_cache: jax.Array | tuple[jax.Array, ...],
    weights: jax.Array,
    context_lens: jax.Array,
    block_table: jax.Array,
    *,
    query_start_loc: jax.Array,
    max_model_len: int,
    q_scale: jax.Array,
    cache_layout: PackedFP8Layout | None = None,
    fp32_head_reduce: bool = True,
) -> jax.Array:
    """Pure-JAX twin of ``fp8_paged_mqa_logits`` (same arguments and output).

    ``score[t, j] = k_scale[j] * sum_h relu(q[t, h] . k[j]) * weights[t, h] *
    q_scale[t, h]`` for ``j < context_lens[t]``, ``-inf`` elsewhere. With
    ``fp32_head_reduce=False`` the relu output and the weights are rounded to
    bf16 before the head sum, as the packed-bf16 kernel path does.
    """
    tokens = q.shape[0]
    banks = kv_cache if isinstance(kv_cache, tuple) else (kv_cache,)
    layout = cache_layout or PackedFP8Layout(
        sum(bank.shape[0] for bank in banks) // PAGE_ROWS
    )
    page_size = layout.page_size
    request = (
        jnp.searchsorted(query_start_loc, jnp.arange(tokens), side="right").astype(
            jnp.int32
        )
        - 1
    )
    request = jnp.clip(request, 0, block_table.shape[0] - 1)
    keys = jnp.arange(max_model_len, dtype=jnp.int32)
    page_column = jnp.minimum(keys // page_size, block_table.shape[1] - 1)
    pages = block_table[:, page_column]
    record_ids = jnp.where(pages >= 0, pages * page_size + keys % page_size, -1)
    words, valid = gather_index_records(banks, record_ids, layout)
    k_values, k_scales = unpack_index_records(words)
    visible = valid[request] & (keys[None, :] < context_lens[:, None])
    # Pages past a row's visible keys may hold any bytes (stale records, KDA
    # state); zero them so no NaN reaches the visible scores.
    k_values = jnp.where(visible[..., None], k_values.astype(jnp.float32)[request], 0.0)
    k_scales = jnp.where(visible, k_scales[request], 0.0)
    head_weights = weights.astype(jnp.float32) * q_scale.astype(jnp.float32)
    logits = jnp.einsum(
        "thd,tjd->thj",
        q.astype(jnp.float32),
        k_values,
        precision=jax.lax.Precision.HIGHEST,
    )
    if fp32_head_reduce:
        products = jnp.maximum(logits, 0.0) * head_weights[:, :, None]
    else:
        relu = jnp.maximum(logits.astype(jnp.bfloat16), 0).astype(jnp.float32)
        bf16_weights = head_weights.astype(jnp.bfloat16).astype(jnp.float32)
        products = relu * bf16_weights[:, :, None]
    scores = jnp.sum(products, axis=1) * k_scales
    return jnp.where(visible, scores, -jnp.inf)


def _topk_reference(scores: jax.Array, lengths: jax.Array, k: int) -> jax.Array:
    columns = jnp.arange(scores.shape[1], dtype=jnp.int32)[None, :]
    visible = columns < lengths[:, None]
    masked = jnp.where(visible, scores, -jnp.inf)
    _, ids = jax.lax.top_k(masked, k)
    return jnp.where(ids < lengths[:, None], ids, -1).astype(jnp.int32)


def reads_only_visible(width: int, k: int, *, use_sparsecore: bool = True) -> bool:
    """Whether :func:`select_pools` takes the streaming SparseCore top-k
    (unordered), which reads no score at or past a row's length; the other
    paths read the whole row."""
    return (
        use_sparsecore
        and width >= k
        and jax.default_backend() == "tpu"
        and streaming_topk.is_supported(width, k)
    )


def select_pools(
    scores: jax.Array,
    lengths: jax.Array,
    k: int = INDEX_TOPK_POOLS,
    *,
    use_sparsecore: bool = True,
) -> jax.Array:
    """Top-``k`` visible pools per row, unordered, -1 padded.

    Args:
        scores: ``[T, W]`` fp32 pool scores (finite where visible).
        lengths: ``[T]`` int32 visible pool counts, clipped to ``W``.
        k: Pools to select; rows with fewer visible pools select all of them.
        use_sparsecore: Allow the SparseCore kernels when the backend has them.

    Returns:
        ``[T, k]`` int32 pool ids.
    """
    rows, width = scores.shape
    lengths = jnp.clip(lengths, 0, width).astype(jnp.int32)
    if width < k:
        padded = jnp.pad(scores, ((0, 0), (0, k - width)), constant_values=-jnp.inf)
        return _topk_reference(padded, lengths, k)
    if rows > 0 and reads_only_visible(width, k, use_sparsecore=use_sparsecore):
        return streaming_topk.streaming_topk(
            scores, valid_lengths=lengths, k=k, unordered=True
        )
    if (
        use_sparsecore
        and jax.default_backend() == "tpu"
        and rows > 0
        and supports_topk_width(k)
        and width >= _SPARSECORE_MIN_WIDTH
        and width % 16 == 0
    ):
        ids = sparsecore_topk(scores, k, lengths)
        assert isinstance(ids, jax.Array)
        return ids
    return _topk_reference(scores, lengths, k)
