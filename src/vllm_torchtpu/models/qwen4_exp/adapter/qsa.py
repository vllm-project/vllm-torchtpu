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
"""PyTorch bridges for Qwen4Exp QSA (query-selected sparse attention).

``qsa_attention`` runs the plain-XLA kernel in ``kernels/qsa.py``.
``tokamax_qsa_attention`` runs tokamax's fused ``qsa_attention`` op, which also
writes the main KV pool and keeps compact indexer caches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name
from vllm_torchtpu.models.qwen4_exp.kernels import qsa as qsa_kernel

if TYPE_CHECKING:
    from collections.abc import Callable

    TokamaxQsaOp = Callable[
        ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]

# Positions of the buffers ``_qsa_op`` donates. ``main_pool`` sits right before
# them and is only read, so it must never be donated.
INDEX_POOL_ARGNUM = 9
RAW_RING_ARGNUM = 10
# Re-exported for `layers/attention/qsa.py` (layers cannot import kernels directly).
INDEX_POOL_PACKING = qsa_kernel.INDEX_POOL_PACKING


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
    raw_ring_indices: torch.Tensor,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> torch.Tensor:
    """Runs sparse QSA attention and updates the indexer cache in place.

    ``index_pool`` is ``bfloat16[num_index_pages, blocks_per_index_page // 2,
    2, index_head_dim]`` (sharing ``block_tables`` with ``main_pool``) and
    ``raw_ring`` is ``bfloat16[num_ring_slots, ring_size, index_head_dim]``;
    both are donated and written back. ``raw_ring_indices`` is the
    ``int32[num_reqs]`` ring slot of each request; negative or out-of-range
    slots drop ring writes.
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
        raw_ring_indices.to(torch.int32),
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


def load_tokamax_qsa_op() -> TokamaxQsaOp:
    """Lazily imports tokamax's PyTorch ``qsa_attention`` op singleton."""
    # Lazy import avoids TPU custom-op registration at module import time on
    # CPU; callers invoke it once at layer init so torch.compile never traces a
    # cold import.
    from tokamax.experimental.torch_tpu import ops as tokamax_ops  # noqa: PLC0415

    return cast("TokamaxQsaOp", tokamax_ops.qsa_attention)


def _as_int32(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else tensor.to(torch.int32)


def tokamax_qsa_attention(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    main_pool: torch.Tensor,
    index_pool: torch.Tensor,
    raw_ring: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_tables: torch.Tensor,
    distribution: torch.Tensor,
    index_norm_weight: torch.Tensor,
    index_block_tables: torch.Tensor | None,
    raw_ring_indices: torch.Tensor,
    compress_ratio: int,
    topk_blocks: int,
    rope_dim: int,
    rope_theta: float,
    scale: float,
    norm_eps: float,
    prefill_group_size: int,
    k_scale: float | None,
    v_scale: float | None,
) -> torch.Tensor:
    """Runs tokamax ``qsa_attention`` and updates the three pools in place.

    ``q``/``k`` carry RoPE; ``index_q``/``index_k`` do not (tokamax applies
    it). Returns the attention output before output gating. tokamax's
    ``QsaConfig`` validates shapes, dtypes, page geometry and KV scales. The op
    donates ``main_pool``, ``index_pool`` and ``raw_ring``; donation plus
    ``copy_`` is aliased in place by XLA.
    """
    op = load_tokamax_qsa_op()
    out, new_main_pool, new_index_pool, new_raw_ring = op(
        q,
        k,
        v,
        index_q,
        index_k,
        main_pool,
        index_pool,
        raw_ring,
        seq_lens.to(torch.int32),
        query_start_loc.to(torch.int32),
        block_tables.to(torch.int32),
        distribution.to(torch.int32),
        None,  # index_weights: tokamax defaults to index_head_dim**-0.5.
        index_norm_weight,
        _as_int32(index_block_tables),
        raw_ring_indices.to(torch.int32),
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        rope_dim=rope_dim,
        rope_theta=rope_theta,
        scale=scale,
        norm_eps=norm_eps,
        prefill_group_size=prefill_group_size,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    main_pool.copy_(new_main_pool)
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
    raw_ring_indices: jax.Array,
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
        raw_ring_indices=raw_ring_indices,
        num_kv_heads=num_kv_heads,
        compress_ratio=compress_ratio,
        topk_blocks=topk_blocks,
        scale=scale,
        norm_eps=norm_eps,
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
    raw_ring_indices: torch.Tensor,
    num_kv_heads: int,
    compress_ratio: int,
    topk_blocks: int,
    scale: float,
    norm_eps: float,
    token_batch: int = qsa_kernel.SPARSE_TOKEN_BATCH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del q, index_q, raw_keys, positions, query_start_loc, seq_lens, block_tables
    del main_pool, index_cos_sin, pooled_cos_sin, k_norm_weight, kv_scales
    del raw_ring_indices
    del num_kv_heads, compress_ratio, topk_blocks, scale, norm_eps, token_batch
    return (
        torch.empty_like(dense_out),
        torch.empty_like(index_pool),
        torch.empty_like(raw_ring),
    )
