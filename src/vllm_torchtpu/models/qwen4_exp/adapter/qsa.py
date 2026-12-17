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
"""PyTorch-to-JAX bridge for Qwen4Exp QSA (query-selected sparse attention)."""

from __future__ import annotations

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name
from vllm_torchtpu.models.qwen4_exp.kernels import qsa as qsa_kernel

# Positions of the buffers ``_qsa_op`` donates. ``main_pool`` sits right before
# them and is only read, so it must never be donated.
INDEX_POOL_ARGNUM = 9
RAW_RING_ARGNUM = 10


def qsa_attention(
    *,
    q: torch.Tensor,
    index_q: torch.Tensor,
    raw_keys: torch.Tensor,
    dense_out: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    index_cos_sin: torch.Tensor,
    pooled_cos_sin: torch.Tensor,
    k_norm_weight: torch.Tensor,
    kv_scales: torch.Tensor,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    raw_ring_indices: torch.Tensor | None = None,
    index_block_tables: torch.Tensor | None = None,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> torch.Tensor:
    """Runs sparse QSA attention and updates the indexer cache in place.

    ``index_pool`` is ``bfloat16[num_index_pages, blocks_per_index_page // 2,
    2, index_head_dim]`` and ``raw_ring`` is ``bfloat16[num_ring_slots,
    ring_size, index_head_dim]``; both are donated and written back.
    ``raw_ring_indices`` is the ``int32[num_reqs]`` ring slot of each request
    (``None``: slot ``r`` for request ``r``). ``index_block_tables`` are the
    page tables of ``index_pool`` (``None``: it shares ``block_tables``).
    """
    out, new_index_pool, new_raw_ring = _qsa_op(
        q,
        index_q,
        raw_keys,
        dense_out,
        positions.to(torch.int32),
        query_start_loc.to(torch.int32),
        seq_lens.to(torch.int32),
        block_tables.to(torch.int32),
        main_pool,
        index_pool,
        raw_ring,
        index_cos_sin,
        pooled_cos_sin,
        k_norm_weight,
        kv_scales,
        None if raw_ring_indices is None else raw_ring_indices.to(torch.int32),
        None if index_block_tables is None else index_block_tables.to(torch.int32),
        num_kv_heads,
        compress_ratio,
        topk_blocks,
        scale,
        norm_eps,
        token_batch,
    )
    # Donation plus copy_ is aliased in place by XLA.
    index_pool.copy_(new_index_pool)
    raw_ring.copy_(new_raw_ring)
    return out


@pallas.jax_op(
    hashed_op_name("pallas::qwen4_exp_qsa", qsa_kernel),
    donate_argnums=(INDEX_POOL_ARGNUM, RAW_RING_ARGNUM),
)
def _qsa_op(
    q: jax.Array,
    index_q: jax.Array,
    raw_keys: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    raw_ring: jax.Array,
    index_cos_sin: jax.Array,
    pooled_cos_sin: jax.Array,
    k_norm_weight: jax.Array,
    kv_scales: jax.Array,
    raw_ring_indices: jax.Array | None,
    index_block_tables: jax.Array | None,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return qsa_kernel.qsa_attention(
        q=q,
        index_q=index_q,
        raw_keys=raw_keys,
        dense_out=dense_out,
        positions=positions,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_tables=block_tables,
        main_pool=main_pool,
        index_pool=index_pool,
        raw_ring=raw_ring,
        index_cos_sin=index_cos_sin,
        pooled_cos_sin=pooled_cos_sin,
        k_norm_weight=k_norm_weight,
        kv_scales=kv_scales,
        num_kv_heads=num_kv_heads,
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        scale=scale,
        norm_eps=norm_eps,
        raw_ring_indices=raw_ring_indices,
        index_block_tables=index_block_tables,
        token_batch=token_batch,
    )


@_qsa_op.register_fake
def _(
    q: torch.Tensor,
    index_q: torch.Tensor,
    raw_keys: torch.Tensor,
    dense_out: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    index_cos_sin: torch.Tensor,
    pooled_cos_sin: torch.Tensor,
    k_norm_weight: torch.Tensor,
    kv_scales: torch.Tensor,
    raw_ring_indices: torch.Tensor | None,
    index_block_tables: torch.Tensor | None,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del q, index_q, raw_keys, positions, query_start_loc, seq_lens, block_tables
    del main_pool, index_cos_sin, pooled_cos_sin, k_norm_weight, kv_scales
    del raw_ring_indices, index_block_tables
    del num_kv_heads, compress_ratio, topk_blocks, scale, norm_eps, token_batch
    return (
        torch.empty_like(dense_out),
        torch.empty_like(index_pool),
        torch.empty_like(raw_ring),
    )
