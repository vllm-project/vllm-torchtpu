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
"""PyTorch-to-JAX bridge for MiniMax M3 sparse attention (`kernels/msa.py`)."""

from __future__ import annotations

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.minimax_m3.kernels import msa as msa_kernel


def msa_attention(
    *,
    q: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    dense_out: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    scale: float,
) -> torch.Tensor:
    """Runs MSA (`kernels/msa.py`) and writes ``index_k`` into ``index_pool``."""
    out, new_index_pool = _msa_op(
        q,
        index_q,
        index_k,
        dense_out,
        positions.to(torch.int32),
        query_start_loc.to(torch.int32),
        seq_lens.to(torch.int32),
        block_tables.to(torch.int32),
        main_pool,
        index_pool,
        num_kv_heads,
        block_size,
        topk_blocks,
        local_blocks,
        scale,
    )
    # Donation plus copy_ is aliased in place by XLA.
    index_pool.copy_(new_index_pool)
    return out


@pallas.jax_op("pallas::minimax_m3_msa", donate_argnums=(9,))
def _msa_op(
    q: jax.Array,
    index_q: jax.Array,
    index_k: jax.Array,
    dense_out: jax.Array,
    positions: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    main_pool: jax.Array,
    index_pool: jax.Array,
    num_kv_heads: int,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    scale: float,
) -> tuple[jax.Array, jax.Array]:
    return msa_kernel.msa_attention(
        q=q,
        index_q=index_q,
        index_k=index_k,
        dense_out=dense_out,
        positions=positions,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_tables=block_tables,
        main_pool=main_pool,
        index_pool=index_pool,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        topk_blocks=topk_blocks,
        local_blocks=local_blocks,
        scale=scale,
    )


@_msa_op.register_fake
def _(
    q: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    dense_out: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del q, index_q, index_k, positions, query_start_loc, seq_lens, block_tables
    del main_pool, num_kv_heads, block_size, topk_blocks, local_blocks, scale
    return torch.empty_like(dense_out), torch.empty_like(index_pool)
