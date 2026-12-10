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
"""Capacity buffer sizing, DP-column reachability, and overflow detection."""

from __future__ import annotations

import fractions
import math

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.ragged_a2a.row_copy import ROW_LANES
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    RaggedA2AConfig,
    RaggedA2AMesh,
    validate_copies_per_rank,
)

# One TPU vector lane group (ROW_LANES = 128 lanes) aligns route-capacity
# buckets to native vector-register width for mask, sort, and one-hot ops.
_ROUTE_TILE: int = ROW_LANES
# Caps capacity factors at 2x when all full routes already fit under the
# one-hot permute threshold, keeping capacity buffers smaller than full size.
_ONEHOT_FALLBACK_FACTOR: float = 2.0


def member_index(ids: jax.Array, ep_rank: jax.Array, mesh: RaggedA2AMesh) -> jax.Array:
    """Return DP member hosting each expert in this TP column, else ``dp_size``.

    Args:
        ids: Physical expert slot IDs of arbitrary shape.
        ep_rank: Scalar EP rank index of the calling rank.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.

    Returns:
        Int32 DP-column member indices in ``[0, dp_size]`` where ``dp_size``
        marks experts outside this TP column or unrouted sentinels.
    """
    owner = ids // mesh.local_num_experts
    routed = (ids >= 0) & (owner < mesh.ep_size)
    here = routed & (owner % mesh.tp_size == ep_rank % mesh.tp_size)
    return jnp.where(here, owner // mesh.tp_size, mesh.dp_size)


def exchange_need(
    gathered_ids: jax.Array, ep_rank: jax.Array, mesh: RaggedA2AMesh
) -> jax.Array:
    """Determine which DP-column members each token in the group must reach.

    Args:
        gathered_ids: DP-group physical expert IDs ``[dp, S, K]``.
        ep_rank: Scalar EP rank index of the calling rank.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.

    Returns:
        Boolean matrix ``[dp, S, dp]`` marking token-to-member reachability.
    """
    dest = member_index(gathered_ids, ep_rank, mesh)
    hits = jax.nn.one_hot(dest, mesh.dp_size + 1, dtype=jnp.int32)[..., : mesh.dp_size]
    return hits.max(axis=2) > 0


def _resolve_capacity_factors(config: RaggedA2AConfig) -> tuple[float, float | None]:
    """Validate and normalize ``(capacity_factor, route_factor)`` from config.

    Args:
        config: Static Ragged A2A MoE configuration.

    Returns:
        Tuple ``(capacity_factor, optional_route_factor)`` where
        ``capacity_factor == 0.0`` disables capacity mode.

    Raises:
        ValueError: If either factor is non-finite or negative, or if a
            positive ``route_factor`` is supplied with capacity mode disabled.
    """
    cap_factor = 0.0 if config.capacity_factor is None else config.capacity_factor
    route_raw = 0.0 if config.route_factor is None else config.route_factor
    if (
        not math.isfinite(cap_factor)
        or not math.isfinite(route_raw)
        or cap_factor < 0.0
        or route_raw < 0.0
    ):
        msg = (
            "exchange_capacity requires finite non-negative capacity_factor and "
            f"route_factor; got capacity_factor={config.capacity_factor}, "
            f"route_factor={config.route_factor}"
        )
        raise ValueError(msg)
    if cap_factor == 0.0 and route_raw > 0.0:
        msg = (
            "exchange_capacity requires a positive capacity_factor when "
            f"route_factor > 0; got capacity_factor={config.capacity_factor}, "
            f"route_factor={config.route_factor}"
        )
        raise ValueError(msg)
    return cap_factor, (route_raw if route_raw > 0.0 else None)


def exchange_capacity(
    mesh: RaggedA2AMesh, num_tokens: int, config: RaggedA2AConfig
) -> tuple[int, int]:
    """Compute static capacity buffer dimensions ``(rows, routes)`` per rank.

    Args:
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.
        num_tokens: Tokens per DP engine.
        config: Static capacity factors, top-k, SparseCore threshold, and copy count.

    Returns:
        Tuple ``(capacity_rows, capacity_routes)`` aligned to tile multiples.

    Raises:
        ValueError: If mesh dimensions, ``num_tokens``, ``topk``, ``row_tile``,
            ``copies_per_rank``, or capacity/route factors are out of bounds.
    """
    if (
        mesh.dp_size <= 0
        or mesh.tp_size <= 0
        or mesh.local_num_experts <= 0
        or num_tokens <= 0
        or config.topk <= 0
        or config.capacity_row_tile <= 0
    ):
        msg = (
            "exchange_capacity requires positive mesh, num_tokens, topk, and "
            f"capacity_row_tile; got mesh={mesh}, num_tokens={num_tokens}, "
            f"topk={config.topk}, tile={config.capacity_row_tile}"
        )
        raise ValueError(msg)
    factor, route_factor = _resolve_capacity_factors(config)
    validate_copies_per_rank(config.copies_per_rank, mesh.local_num_experts)

    slots = mesh.dp_size * num_tokens
    if factor <= 0.0:
        return slots, slots * config.topk

    if (
        config.use_sparse_core
        and slots * config.topk <= config.onehot_moe_permute_threshold
    ):
        factor = min(factor, _ONEHOT_FALLBACK_FACTOR)
        route_factor = min(route_factor or factor, _ONEHOT_FALLBACK_FACTOR)

    primary_per_rank = mesh.local_num_experts - config.copies_per_rank
    num_ranks = mesh.ep_size
    num_experts = num_ranks * primary_per_rank
    # Hypergeometric miss probability: exact rational product avoids float64
    # rounding noise (e.g. 288.00000000000006 -> ceil 289 -> extra 32-row tile).
    miss = fractions.Fraction(1)
    for idx in range(config.topk):
        if idx >= num_experts:
            miss = fractions.Fraction(0)
            break
        miss *= fractions.Fraction(
            max(num_experts - primary_per_rank - idx, 0), num_experts - idx
        )

    row_tile = config.capacity_row_tile
    factor_exact = fractions.Fraction(str(factor))
    route_factor_exact = fractions.Fraction(str(route_factor or factor))
    raw_rows = math.ceil(factor_exact * slots * (1 - miss))
    rows = min(-(-raw_rows // row_tile) * row_tile, slots)
    raw_routes = math.ceil(route_factor_exact * slots * config.topk / num_ranks)
    routes = min(-(-raw_routes // _ROUTE_TILE) * _ROUTE_TILE, rows * config.topk)
    if not (config.use_sparse_core and routes <= config.onehot_moe_permute_threshold):
        return rows, rows * config.topk
    return rows, routes


def capacity_overflow(
    gathered_ids: jax.Array,
    mesh: RaggedA2AMesh,
    *,
    rows: int,
    routes: int,
) -> jax.Array:
    """Return whether any rank exceeds its row or route capacity buffer.

    Args:
        gathered_ids: DP-group physical expert IDs ``[dp, S, K]``.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.
        rows: Row capacity per rank.
        routes: Route capacity per rank.

    Returns:
        Scalar boolean array uniform across all ranks.
    """
    dp_size, num_tokens, _ = gathered_ids.shape
    num_ranks = mesh.ep_size
    owner = gathered_ids // mesh.local_num_experts
    owner = jnp.where((gathered_ids >= 0) & (owner < num_ranks), owner, num_ranks)
    hit = owner[..., None] == jnp.arange(num_ranks, dtype=jnp.int32)
    rank_routes = hit.sum(axis=(0, 1, 2), dtype=jnp.int32)
    rows_hit = hit.any(axis=2)
    recv_rows = rows_hit.sum(axis=(0, 1), dtype=jnp.int32)
    send_rows = rows_hit.reshape(dp_size, num_tokens, dp_size, mesh.tp_size).sum(
        axis=(1, 2), dtype=jnp.int32
    )
    excess = jnp.concatenate(
        [rank_routes - routes, recv_rows - rows, send_rows.reshape(-1) - rows]
    )
    return excess.max() > 0
