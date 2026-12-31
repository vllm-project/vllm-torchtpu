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
"""Thin ``pallas.jax_op`` custom-op bridge for DeepSeek-V4.1 paged indexer."""

import jax
import torch
from torch_tpu._internal import pallas

from vllm_torchtpu.kernels.experimental.deepseek_v41.indexer import (
    paged_indexer_topk,
)


def _reshape_k_pool(k_pool: jax.Array, page_rows: int) -> jax.Array:
    # Fold 2D or 3D root pools into [num_pages, page_rows, width] inside the
    # JAX bridge instead of requiring callers to reshape before custom-op entry.
    # Preserve k_pool.shape[-1] so malformed last dimensions fail kernel checks.
    if page_rows < 0:
        raise ValueError(f"page_rows must be >= 0, got {page_rows}.")
    if page_rows == 0:
        return k_pool
    if k_pool.ndim == 3 and k_pool.shape[1] == page_rows:
        return k_pool
    if k_pool.ndim not in (2, 3):
        raise ValueError(
            f"k_pool must be 2D or 3D when page_rows > 0, got shape {k_pool.shape}."
        )
    total_rows = (
        k_pool.shape[0] if k_pool.ndim == 2 else k_pool.shape[0] * k_pool.shape[1]
    )
    if total_rows % page_rows != 0:
        raise ValueError(
            f"k_pool total rows ({total_rows}) must be divisible by "
            f"page_rows ({page_rows})."
        )
    return k_pool.reshape(total_rows // page_rows, page_rows, k_pool.shape[-1])


def _paged_indexer_topk_jax(
    q: jax.Array,
    weights: jax.Array,
    k_pool: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    topk: int,
    candidate_indices: jax.Array | None,
    compress_ratio: int,
    page_rows: int = 0,
) -> jax.Array:
    k_pool = _reshape_k_pool(k_pool, page_rows)
    return paged_indexer_topk(
        q,
        weights,
        k_pool,
        block_tables,
        seq_lens,
        cu_q_lens,
        topk=topk,
        candidate_indices=candidate_indices,
        compress_ratio=compress_ratio,
    )


def _validate_candidate_block_args(
    candidate_block_size: int,
    candidate_topk_blocks: int,
) -> None:
    # Avoid delegating <= 0 values: paged_indexer_topk returns one Array for (0, 0),
    # and FakeTensorMode skips _jax so negative blocks would fail with RuntimeError.
    if candidate_block_size <= 0 or candidate_topk_blocks <= 0:
        raise ValueError(
            "candidate_block_size and candidate_topk_blocks must be > 0, "
            f"got ({candidate_block_size}, {candidate_topk_blocks})."
        )


def _paged_indexer_topk_with_candidates_jax(
    q: jax.Array,
    weights: jax.Array,
    k_pool: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    topk: int,
    candidate_block_size: int,
    candidate_topk_blocks: int,
    compress_ratio: int,
    page_rows: int = 0,
) -> tuple[jax.Array, jax.Array]:
    _validate_candidate_block_args(candidate_block_size, candidate_topk_blocks)
    k_pool = _reshape_k_pool(k_pool, page_rows)
    return paged_indexer_topk(
        q,
        weights,
        k_pool,
        block_tables,
        seq_lens,
        cu_q_lens,
        topk=topk,
        compress_ratio=compress_ratio,
        candidate_block_size=candidate_block_size,
        candidate_topk_blocks=candidate_topk_blocks,
    )


_paged_indexer_topk_op = pallas.jax_op(
    "pallas::dsv41_paged_indexer_topk",
    _paged_indexer_topk_jax,
)


@_paged_indexer_topk_op.register_fake
def _fake_paged_indexer_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    topk: int,
    candidate_indices: torch.Tensor | None,
    compress_ratio: int,
    page_rows: int = 0,
) -> torch.Tensor:
    del weights, k_pool, block_tables, seq_lens, cu_q_lens
    del candidate_indices, compress_ratio, page_rows
    return q.new_empty((q.shape[0], topk), dtype=torch.int32)


_paged_indexer_topk_with_candidates_op = pallas.jax_op(
    "pallas::dsv41_paged_indexer_topk_with_candidates",
    _paged_indexer_topk_with_candidates_jax,
)


@_paged_indexer_topk_with_candidates_op.register_fake
def _fake_paged_indexer_topk_with_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    topk: int,
    candidate_block_size: int,
    candidate_topk_blocks: int,
    compress_ratio: int,
    page_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    del weights, k_pool, block_tables, seq_lens, cu_q_lens
    del candidate_block_size, compress_ratio, page_rows
    return (
        q.new_empty((q.shape[0], topk), dtype=torch.int32),
        q.new_empty((q.shape[0], candidate_topk_blocks), dtype=torch.int32),
    )


def dsv41_paged_indexer_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    topk: int,
    candidate_indices: torch.Tensor | None = None,
    compress_ratio: int = 1,
    page_rows: int = 0,
) -> torch.Tensor:
    """Gather paged single-bank index rows and return ``int32[T, topk]`` top-k ids.

    Scores pre-permuted split ``[even, odd]`` ``q: bf16[T, H, 128]``
    (``[q0, q2, ..., q126 | q1, q3, ..., q127]``) and ``weights: f32[T, H, 1]``
    against split-BF16 ``k_pool: int32[P, page_rows, 128]`` (with
    ``page_rows % 8 == 0``, or a 2D/3D root pool folded inside the JAX bridge
    when ``page_rows > 0``).
    """
    return _paged_indexer_topk_op(
        q,
        weights,
        k_pool,
        block_tables,
        seq_lens,
        cu_q_lens,
        int(topk),
        candidate_indices,
        int(compress_ratio),
        int(page_rows),
    )


def dsv41_paged_indexer_topk_with_candidates(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    topk: int,
    candidate_block_size: int,
    candidate_topk_blocks: int,
    compress_ratio: int = 1,
    page_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(int32[T, topk], int32[T, candidate_topk_blocks])`` top-k and block ids.

    Scores pre-permuted split ``[even, odd]`` ``q: bf16[T, H, 128]``
    (``[q0, q2, ..., q126 | q1, q3, ..., q127]``) and ``weights: f32[T, H, 1]``
    against split-BF16 ``k_pool: int32[P, page_rows, 128]`` (with
    ``page_rows % 8 == 0``, or a 2D/3D root pool folded inside the JAX bridge
    when ``page_rows > 0``) with
    ``candidate_block_size > 0`` and ``candidate_topk_blocks > 0``.
    """
    block_size = int(candidate_block_size)
    topk_blocks = int(candidate_topk_blocks)
    _validate_candidate_block_args(block_size, topk_blocks)
    return _paged_indexer_topk_with_candidates_op(
        q,
        weights,
        k_pool,
        block_tables,
        seq_lens,
        cu_q_lens,
        int(topk),
        block_size,
        topk_blocks,
        int(compress_ratio),
        int(page_rows),
    )


__all__ = [
    "dsv41_paged_indexer_topk",
    "dsv41_paged_indexer_topk_with_candidates",
]
