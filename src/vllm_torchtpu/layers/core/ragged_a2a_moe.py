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
"""Canonical Ragged All-to-All expert-parallel exchange and owner combine.

Tokens are replicated across TP ranks of each DP engine, and each TP rank
exchanges only within its DP column so each token travels only to peers hosting
at least one of its routed experts. Capacity-bounded exchanges size buffers and
route plans to a multiple of the uniform mean and fall back via ``jax.lax.cond``
to the full-size exchange on overflow, keeping outputs invariant to capacity.

With ``owner_combine=True`` and block-scaled weights admitted by
``scatter_moe_supported`` and ``mlp_scatter_supported``, each rank scatters
route outputs to token owners and runs the fused owner-combine tail (including
optional shared-expert partials) inside ``fused_moe_scatter_planned``.
Unadmitted shapes or unscaled bfloat16 experts fall back cleanly to
``fused_moe_func`` with return partials and ``owner_tp_sum``.
"""

from __future__ import annotations

import dataclasses
import fractions
import functools
import math
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.collectives.dma_all_gather import dma_all_gather
from vllm_torchtpu.kernels.megablox.exchange_plan import (
    ExchangePlanConfig,
    ExchangePlanGeometry,
    exchange_plan,
    exchange_plan_supported,
    max_packed_slots,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    SCATTER_CAPACITY_COLLECTIVE_ID,
    SCATTER_FULL_COLLECTIVE_ID,
    SCATTER_ROW_SUBLANES,
    MlpOptions,
    MlpWeights,
    OwnerRouteTable,
    OwnerTailInputs,
    ScatterExtraInputs,
    ScatterOptions,
    mlp_scatter_supported,
)
from vllm_torchtpu.kernels.megablox.row_copy import copy_send_rows, copy_send_rows_fits
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    PlannedScatterInputs,
    PlannedScatterOptions,
    ScatterMoESupportConfig,
    ScatterMoEWeights,
    ScatterRoutePlan,
    fused_moe_func,
    fused_moe_scatter_planned,
    scatter_moe_supported,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm_torchtpu.kernels.megablox.exchange_plan import ExchangePlan

logger = init_logger(__name__)

DP_AXIS: str = "dp"
TP_AXIS: str = "tp"
# Owner-order bits packed below the slot ID when replicas are active (topk <= 16).
ROUTE_ORDER_BITS: int = 4
# Packed route word carrying expert ID -1 and bfloat16 weight +0.0.
EMPTY_ROUTE_WORD: int = -1 << 16

_ROW_TILE: int = 16
_ROUTE_TILE: int = 128
# Caps capacity factors at 2x when all full routes already fit under the
# one-hot permute threshold, keeping capacity buffers smaller than full size.
_ONEHOT_FALLBACK_FACTOR: float = 2.0
_ROUTE_WEIGHT_SHIFT: int = 16
_LOW_U16_MASK: int = 0xFFFF
_INT32_VALUE_BITS: int = 31
# Strictly exceeds any valid owner key (> ep_size * local_num_experts),
# placing unrouted -1 slots after all valid routes in owner order for all dtypes.
_INVALID_OWNER_KEY_BASE: int = 1 << 24
_ROW_LANES: int = 128
_ROW_PACK_BYTES: int = 32
_HIDDEN_NDIM: int = 2
_WEIGHT_NDIM: int = 3
_SCALE_3D_NDIM: int = 3
_FP4_BITS: int = 4
_REPLICAS_NDIM: int = 2
_REPLICAS_ROWS: int = 3
# Coprime-stride mixing constants distributing each token's routes uniformly
# across primary + replica instances using only that token's own expert IDs.
_HASH_TOTAL_MUL: int = 1031
_HASH_PRIMARY_MUL: int = 7
_HASH_SHIFT: int = 3


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AMesh:
    """Expert-parallel ``(dp, tp)`` mesh geometry for one MoE layer."""

    dp_size: int
    tp_size: int
    local_num_experts: int

    @property
    def ep_size(self) -> int:
        """Total number of EP ranks across the ``(dp, tp)`` mesh."""
        return self.dp_size * self.tp_size


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AConfig:
    """Static dispatch, capacity, combine, and copy-slot settings.

    When ``replicas`` is supplied, ``copies_per_rank`` must equal the number
    of redundant copy slots per rank (``replicas.shape[1] // ep_size``) and
    primary-space router IDs (``0..E-1``) are remapped into physical slots via
    ``primary_to_physical_slots``.
    """

    topk: int
    activation: str
    use_sparse_core: bool
    onehot_moe_permute_threshold: int
    rhs_quant_dtype: jnp.dtype | None = None
    skip_padded_tokens: bool = False
    capacity_factor: float = 0.0
    route_factor: float = 0.0
    capacity_row_tile: int = _ROW_TILE
    owner_combine: bool = False
    copies_per_rank: int = 0


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AWeights:
    """Per-rank expert MLP weights and optional block scales."""

    w1: jax.Array
    w2: jax.Array
    w1_scale: jax.Array | None = None
    w2_scale: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AInputs:
    """Dynamic per-step inputs to ``ragged_a2a_moe`` and ``ragged_a2a_moe_local``.

    Caller contracts:
        - ``experts_start`` has shape ``[1]`` and follows row-major
          ``(DP_AXIS, TP_AXIS)`` numbering:
          ``(dp_pos * tp_size + tp_rank) * local_num_experts``.
        - ``hidden_states``, ``topk_weights``, and ``topk_ids`` MUST be
          identical across all TP peers within each DP engine.
        - When ``replicas`` is provided, row 2 holds 1-based contiguous copy
          indices ``1..num_copies_for_primary`` for each replicated primary.
    """

    hidden_states: jax.Array
    topk_weights: jax.Array
    topk_ids: jax.Array
    experts_start: jax.Array
    shared: jax.Array | None = None
    replicas: jax.Array | None = None
    replica_plan: jax.Array | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class OwnerRouteConfig:
    """Static mesh, activation dtype, and padding-skip settings for owner tables."""

    mesh: RaggedA2AMesh
    dtype: jnp.dtype
    skip_padded_tokens: bool = False


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class RoutePlanInputs:
    """Dynamic gathered routing arrays consumed by ``route_plan``."""

    gathered_ids: jax.Array
    in_row: jax.Array
    fits: jax.Array
    experts_start: jax.Array
    gathered_weights: jax.Array | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class RoutePlanConfig:
    """Static local expert count, buffer bounds, and destination callback."""

    local_num_experts: int
    rows: int
    routes: int
    dests: Callable[[jax.Array], tuple[jax.Array, jax.Array, int, int]]


class GatheredRouting(NamedTuple):
    """DP-group gathered routing IDs, packed words, weights, and row reader."""

    ids: jax.Array
    read_routes: Callable[[jax.Array], tuple[jax.Array, jax.Array]]
    words: jax.Array | None
    weights: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _OwnerCombineContext:
    """Context for fused owner-combine scatter dispatch."""

    inputs: RaggedA2AInputs
    weights: RaggedA2AWeights
    mesh: RaggedA2AMesh
    config: RaggedA2AConfig
    collective_id: int
    serving_ids: jax.Array | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _ExchangeContext:
    """Shared exchange inputs, weights, routing callbacks, and combine mode."""

    inputs: RaggedA2AInputs
    weights: RaggedA2AWeights
    mesh: RaggedA2AMesh
    config: RaggedA2AConfig
    read_routes: Callable[[jax.Array], tuple[jax.Array, jax.Array]]
    gathered_weights: jax.Array | None
    dests: Callable[[jax.Array], tuple[jax.Array, jax.Array, int, int]]
    owner_ctx: _OwnerCombineContext | None


@dataclasses.dataclass(frozen=True, slots=True)
class _CapacityInputs:
    """Capacity exchange routing tensors, bounds, and optional kernel plan."""

    send_ids: jax.Array
    gathered_ids: jax.Array
    overflow: jax.Array
    rows: int
    routes: int
    planned: ExchangePlan | None = None


class _CapacitySchedule(NamedTuple):
    """Computed send/receive sizes, offsets, landing slots, and row indices."""

    send_start: jax.Array
    send_sizes: jax.Array
    send_landing: jax.Array
    recv_start: jax.Array
    recv_sizes: jax.Array
    back_landing: jax.Array
    send_index: jax.Array
    send_count: jax.Array
    out_row_t: jax.Array
    in_row: jax.Array
    need_in: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _PreparedStep:
    """Validated inputs, capacities, scatter flags, and gathered DP routing."""

    phys_inputs: RaggedA2AInputs
    weights: RaggedA2AWeights
    mesh: RaggedA2AMesh
    config: RaggedA2AConfig
    rows: int
    routes: int
    full_fused: bool
    capacity_fused: bool
    use_plan_kernel: bool
    replica_fields: bool
    balanced: bool
    serving: jax.Array | None
    routing: GatheredRouting
    gathered_ids: jax.Array
    gathered_order: jax.Array | None
    gathered_weights: jax.Array | None


def _validate_copies_per_rank(copies_per_rank: int, local_num_experts: int) -> None:
    """Raise ``ValueError`` if ``copies_per_rank`` is outside valid bounds."""
    if not (0 <= copies_per_rank < local_num_experts):
        msg = (
            f"copies_per_rank ({copies_per_rank}) must lie in [0, {local_num_experts})"
        )
        raise ValueError(msg)


def primary_to_physical_slots(
    topk_ids: jax.Array,
    *,
    primary_per_rank: int,
    copies_per_rank: int,
) -> jax.Array:
    """Map primary-space expert IDs to physical slots with trailing copy slots.

    Any negative sentinel ID is normalized to ``-1`` for both
    ``copies_per_rank == 0`` and ``copies_per_rank > 0``.

    Args:
        topk_ids: Primary-space expert IDs ``0..E-1`` or negative sentinels.
        primary_per_rank: Primary expert slots per EP rank.
        copies_per_rank: Trailing redundant copy slots per EP rank.

    Returns:
        Int32 physical slot IDs with negative sentinels normalized to ``-1``.

    Raises:
        ValueError: If ``primary_per_rank <= 0`` or ``copies_per_rank < 0``.
    """
    if primary_per_rank <= 0:
        msg = f"primary_per_rank must be positive, got {primary_per_rank}"
        raise ValueError(msg)
    if copies_per_rank < 0:
        msg = f"copies_per_rank must be non-negative, got {copies_per_rank}"
        raise ValueError(msg)
    ids = topk_ids.astype(jnp.int32)
    if copies_per_rank == 0:
        return jnp.where(ids >= 0, ids, jnp.int32(-1))
    return jnp.where(
        ids >= 0, ids + (ids // primary_per_rank) * copies_per_rank, jnp.int32(-1)
    )


def pack_served_routes(serving: jax.Array, order: jax.Array) -> jax.Array:
    """Pack a serving slot and owner order into the 16-bit route ID field.

    Args:
        serving: Physical slot IDs (or ``-1`` for unrouted slots).
        order: Per-token owner-order positions in ``0..(1 << ROUTE_ORDER_BITS) - 1``.

    Returns:
        Int32 packed ID fields.
    """
    return jnp.left_shift(serving.astype(jnp.int32), ROUTE_ORDER_BITS) | order.astype(
        jnp.int32
    )


def unpack_served_routes(fields: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Unpack ``(serving_slot, owner_order)`` from packed route ID fields.

    Args:
        fields: Packed int32 route ID fields from ``pack_served_routes``.

    Returns:
        Tuple ``(serving_slot, owner_order)`` preserving ``-1`` sentinels.
    """
    order = jnp.bitwise_and(fields, (1 << ROUTE_ORDER_BITS) - 1)
    return jnp.right_shift(fields, ROUTE_ORDER_BITS), order


def unpack_route_words(routes: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Unpack 32-bit route words into ``(id_field, bf16_weight)``.

    Args:
        routes: Packed int32 words (ID upper 16 bits, bf16 weight lower 16 bits).

    Returns:
        Tuple ``(id_fields_int32, weights_bf16)``.
    """
    weights = jax.lax.bitcast_convert_type(
        jnp.bitwise_and(routes, _LOW_U16_MASK).astype(jnp.uint16), jnp.bfloat16
    )
    return jnp.right_shift(routes, _ROUTE_WEIGHT_SHIFT), weights


def serving_slots(
    topk_ids: jax.Array,
    replicas: jax.Array,
    *,
    total_slots: int | None = None,
) -> jax.Array:
    """Choose each route's serving slot among its primary and active replicas.

    ``replicas`` row 2 holds 1-based copy indices (``1..num_copies``). If a
    selected index is absent from ``replicas`` or its ``replica_slot`` is
    out of range (``< 0`` or ``>= total_slots`` when provided), the route
    safely falls back to its primary ``topk_ids``.

    Args:
        topk_ids: Physical primary expert IDs ``[S, K]`` (``-1`` unrouted).
        replicas: ``[3, C]`` table ``[replica_slot, primary_slot, replica_idx]``.
        total_slots: Optional exclusive upper bound on valid physical slots.

    Returns:
        Int32 serving slots ``[S, K]`` depending only on each token's own IDs.
    """
    replica_slot, primary, replica = replicas[0], replicas[1], replicas[2]
    routed = topk_ids >= 0
    hit = (topk_ids[..., None] == primary) & routed[..., None]
    instances = 1 + hit.sum(axis=-1, dtype=jnp.int32)
    total = jnp.where(routed, topk_ids, 0).sum(axis=-1, keepdims=True, dtype=jnp.int32)
    pick = (
        jnp.right_shift(
            total * _HASH_TOTAL_MUL + topk_ids * _HASH_PRIMARY_MUL, _HASH_SHIFT
        )
        % instances
    )
    valid_replica = replica_slot >= 0
    if total_slots is not None:
        valid_replica = valid_replica & (replica_slot < total_slots)
    matched = hit & (replica == pick[..., None]) & valid_replica
    served = jnp.where(matched, replica_slot, 0)
    return jnp.where(
        matched.any(axis=-1), served.sum(axis=-1, dtype=jnp.int32), topk_ids
    )


def primary_slots(slots: jax.Array, replicas: jax.Array) -> jax.Array:
    """Map redundant copy slots back to their primary physical slots.

    Args:
        slots: Serving physical slots of arbitrary shape.
        replicas: ``[3, C]`` table ``[replica_slot, primary_slot, replica_idx]``.

    Returns:
        Int32 array with copy slots replaced by their primary slots.
    """
    replica_slot, primary = replicas[0], replicas[1]
    hit = (slots[..., None] == replica_slot) & (primary >= 0)
    from_replica = jnp.where(hit, primary, 0).sum(axis=-1, dtype=jnp.int32)
    return jnp.where(hit.any(axis=-1), from_replica, slots)


def _member_index(ids: jax.Array, ep_rank: jax.Array, mesh: RaggedA2AMesh) -> jax.Array:
    """Return DP member hosting each expert in this TP column, else ``dp_size``."""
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
    dest = _member_index(gathered_ids, ep_rank, mesh)
    hits = jax.nn.one_hot(dest, mesh.dp_size + 1, dtype=jnp.int32)[..., : mesh.dp_size]
    return hits.max(axis=2) > 0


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
    if (
        not math.isfinite(config.capacity_factor)
        or not math.isfinite(config.route_factor)
        or config.capacity_factor < 0.0
        or config.route_factor < 0.0
    ):
        msg = (
            "exchange_capacity requires finite non-negative capacity_factor and "
            f"route_factor; got capacity_factor={config.capacity_factor}, "
            f"route_factor={config.route_factor}"
        )
        raise ValueError(msg)
    _validate_copies_per_rank(config.copies_per_rank, mesh.local_num_experts)

    slots = mesh.dp_size * num_tokens
    factor = config.capacity_factor
    if factor <= 0.0:
        return slots, slots * config.topk

    route_factor = config.route_factor or None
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


def gather_routing(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    interpret: bool = False,
) -> GatheredRouting:
    """All-gather DP-group routing via ``dma_all_gather`` when bf16-packable.

    Sanitizes out-of-range ID fields (outside signed 16-bit packed range
    ``[-(1 << ROUTE_ORDER_BITS), 1 << 15)``) to ``-1`` before packing so OOB
    IDs can never wrap around into valid slot numbers.

    Args:
        topk_ids: Local engine route IDs (or packed ``(slot, order)``) ``[S, K]``.
        topk_weights: Local engine routing weights ``[S, K]``.
        interpret: Whether ``dma_all_gather`` runs in CPU interpret mode.

    Returns:
        ``GatheredRouting`` with gathered IDs, weights, words, and row reader.
    """
    if topk_weights.dtype != jnp.bfloat16:
        ids = jax.lax.all_gather(topk_ids.astype(jnp.int32), DP_AXIS)
        weights = jax.lax.all_gather(topk_weights, DP_AXIS)

        def _read_unpacked(rows: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Read ``(ids, weights)`` for flat source rows with safe fill."""
            flat_ids = ids.reshape(-1, ids.shape[-1])
            flat_weights = weights.reshape(-1, weights.shape[-1])
            return (
                flat_ids.at[rows].get(mode="fill", fill_value=-1),
                flat_weights.at[rows].get(mode="fill", fill_value=0),
            )

        return GatheredRouting(ids, _read_unpacked, None, weights)

    raw_ids = topk_ids.astype(jnp.int32)
    in_pack_range = (raw_ids >= -(1 << ROUTE_ORDER_BITS)) & (
        raw_ids < max_packed_slots(0)
    )
    safe_ids = jnp.where(in_pack_range, raw_ids, jnp.int32(-1))
    bits = jax.lax.bitcast_convert_type(topk_weights, jnp.uint16).astype(jnp.int32)
    routes = jnp.left_shift(safe_ids, _ROUTE_WEIGHT_SHIFT) | bits
    words = dma_all_gather(routes.T, axis=DP_AXIS, interpret=interpret)
    packed = jnp.swapaxes(words, 1, 2)
    packed_flat = packed.reshape(-1, packed.shape[-1])
    gathered_ids, gathered_weights = unpack_route_words(packed)

    def _read_packed(rows: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Read packed route words for flat source rows and unpack them."""
        fetched = packed_flat.at[rows].get(mode="fill", fill_value=EMPTY_ROUTE_WORD)
        return unpack_route_words(fetched)

    return GatheredRouting(gathered_ids, _read_packed, words, gathered_weights)


def owner_route_key(
    ids: jax.Array, mesh: RaggedA2AMesh
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(valid, key, tp_rank, dp_pos)`` for owner-order sorting.

    Args:
        ids: Physical expert slot IDs of arbitrary shape.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.

    Returns:
        Tuple ``(valid, sort_key, tp_rank, dp_pos)``.
    """
    rank = ids // mesh.local_num_experts
    valid = (ids >= 0) & (rank < mesh.ep_size)
    tp_rank = rank % mesh.tp_size
    dp_pos = rank // mesh.tp_size
    key = (
        tp_rank * mesh.dp_size + dp_pos
    ) * mesh.local_num_experts + ids % mesh.local_num_experts
    return valid, key, tp_rank, dp_pos


def owner_order(ids: jax.Array, mesh: RaggedA2AMesh) -> jax.Array:
    """Compute each route's position in owner-key order (invalid IDs last).

    Breaks ties by ``(key, k_idx)`` for all routes so the returned order is
    always a strict permutation of ``0..K-1`` even if a token routes to
    duplicate expert IDs.

    Args:
        ids: Physical expert slot IDs ``[..., K]``.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.

    Returns:
        Int32 permutation of ``0..K-1`` along the trailing axis.
    """
    topk = ids.shape[-1]
    valid, key, _, _ = owner_route_key(ids, mesh)
    k_idx = jnp.arange(topk, dtype=jnp.int32)
    masked_key = jnp.where(valid, key, _INVALID_OWNER_KEY_BASE)
    less = masked_key[..., None, :] < masked_key[..., :, None]
    tie = (masked_key[..., None, :] == masked_key[..., :, None]) & (
        k_idx[None, :] < k_idx[:, None]
    )
    return (less | tie).sum(axis=-1, dtype=jnp.int32)


def _rank_along_k(key: jax.Array) -> jax.Array:
    """Rank keys stably along axis 0 of ``[K, dp, S]`` breaking ties by slot index."""
    topk = key.shape[0]
    k_idx = jnp.arange(topk, dtype=jnp.int32)
    less = key[:, None] < key[None, :]
    tie = (key[:, None] == key[None, :]) & (k_idx[:, None] < k_idx[None, :])[
        ..., None, None
    ]
    return (less | tie).sum(axis=0, dtype=jnp.int32)


def owner_dests(
    ids: jax.Array,
    mesh: RaggedA2AMesh,
    *,
    order: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, int, int]:
    """Compute owner-combine scatter destinations for ``route_plan``.

    Args:
        ids: K-major physical expert IDs ``[K, dp, S]``.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.
        order: Optional precomputed K-major owner order ``[K, dp, S]``.

    Returns:
        Tuple ``(dest_member [dp, S], dest_row [K, dp, S], ep_size, blk * K)``.
    """
    topk, _, num_tokens = ids.shape
    tokens_per_tp = -(-num_tokens // mesh.tp_size)
    src_member = jnp.arange(mesh.dp_size, dtype=jnp.int32)[:, None]
    tok_idx = jnp.arange(num_tokens, dtype=jnp.int32)[None, :]
    dest_member = src_member * mesh.tp_size + tok_idx // tokens_per_tp
    if order is None:
        valid, key, _, _ = owner_route_key(ids, mesh)
        order = _rank_along_k(jnp.where(valid, key, _INVALID_OWNER_KEY_BASE))
    dest_row = order * tokens_per_tp + tok_idx % tokens_per_tp
    return dest_member, dest_row, mesh.ep_size, tokens_per_tp * topk


def owner_remote_routes(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    serving_ids: jax.Array,
    ep_rank: jax.Array,
    config: OwnerRouteConfig,
) -> jax.Array:
    """Count remote expert output rows expected by owner rank ``ep_rank``.

    Evaluates ``!= 0`` in float32 before activation-dtype rounding so remote
    counts match ``route_plan`` bit-for-bit, and requires ``serving_ids`` to
    lie inside ``[0, ep_size * local_num_experts)``.

    Args:
        topk_ids: Owned tokens' primary physical IDs ``[N, K]``.
        topk_weights: Owned tokens' routing weights ``[N, K]``.
        serving_ids: Physical serving slot IDs ``[N, K]``.
        ep_rank: Scalar EP rank of this owner.
        config: Mesh geometry, activation dtype, and padding skip flag.

    Returns:
        Scalar int32 count of incoming remote scatter rows.
    """
    valid, _, _, _ = owner_route_key(topk_ids, config.mesh)
    raw_weights = topk_weights.astype(jnp.float32)
    finite_weights = jnp.where(jnp.isfinite(raw_weights), raw_weights, 0.0)
    if config.skip_padded_tokens:
        valid = valid & (finite_weights != 0)
    total_slots = config.mesh.ep_size * config.mesh.local_num_experts
    serving_in_bounds = (serving_ids >= 0) & (serving_ids < total_slots)
    remote = (
        valid
        & serving_in_bounds
        & (serving_ids // config.mesh.local_num_experts != ep_rank)
    )
    return remote.sum(dtype=jnp.int32)


def owner_routes(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    config: OwnerRouteConfig,
) -> OwnerRouteTable:
    """Build owner-order route metadata tables ``[K, N]`` for owner combine.

    Args:
        topk_ids: Owned tokens' primary physical IDs ``[N, K]``.
        topk_weights: Owned tokens' routing weights ``[N, K]``.
        config: Mesh geometry, activation rounding dtype, and padding skip flag.

    Returns:
        ``OwnerRouteTable`` with ``tp_rank``, ``dp_pos``, ``sent``, and ``weight``.
    """
    topk = topk_ids.shape[1]
    tp_size = config.mesh.tp_size
    valid, _, tp_rank, dp_pos = owner_route_key(topk_ids, config.mesh)
    raw_weights = topk_weights.astype(jnp.float32)
    finite_weights = jnp.where(jnp.isfinite(raw_weights), raw_weights, 0.0)
    sent = valid & (finite_weights != 0) if config.skip_padded_tokens else valid
    rounded_weights = finite_weights.astype(config.dtype).astype(jnp.float32)
    order = owner_order(topk_ids, config.mesh)
    pick = order[:, :, None] == jnp.arange(topk, dtype=jnp.int32)

    def _gather_pos(values: jax.Array) -> jax.Array:
        """Select each owner-order position along axis 1 and transpose to ``[K, N]``."""
        return jnp.where(pick, values[:, :, None], 0).sum(axis=1).T

    return OwnerRouteTable(
        tp_rank=_gather_pos(jnp.where(valid, tp_rank, tp_size)).astype(jnp.int32),
        dp_pos=_gather_pos(dp_pos).astype(jnp.int32),
        sent=(pick & sent[:, :, None]).any(axis=1).T.astype(jnp.int32),
        weight=jnp.where(pick, rounded_weights[:, :, None], 0.0)
        .sum(axis=1)
        .T.astype(jnp.float32),
    )


def owner_tp_sum(partial: jax.Array, *, tp_size: int) -> jax.Array:
    """Reduce TP-rank ``[S, H]`` partials in owner float32 rank order.

    Args:
        partial: Local TP rank partial activations ``[S, H]``.
        tp_size: Number of TP ranks per engine.

    Returns:
        TP-reduced activations ``[S, H]`` in ``partial.dtype``.

    Raises:
        ValueError: If ``partial.ndim != 2``, ``tp_size <= 0``, or ``tp_size``
            disagrees with the active ``TP_AXIS`` mesh size.
    """
    if partial.ndim != _HIDDEN_NDIM:
        msg = f"owner_tp_sum requires 2-D partial [S, H], got shape {partial.shape}"
        raise ValueError(msg)
    if tp_size <= 0:
        msg = f"owner_tp_sum requires tp_size > 0, got {tp_size}"
        raise ValueError(msg)
    if tp_size == 1:
        return partial
    axis_tp = jax.lax.axis_size(TP_AXIS)
    if axis_tp != tp_size:
        msg = f"owner_tp_sum tp_size ({tp_size}) disagrees with TP axis ({axis_tp})"
        raise ValueError(msg)
    num_tokens = partial.shape[0]
    tokens_per_tp = -(-num_tokens // tp_size)
    rows = jnp.pad(partial, ((0, tokens_per_tp * tp_size - num_tokens), (0, 0)))
    rows = jax.lax.all_to_all(
        rows.reshape(tp_size, tokens_per_tp, -1), TP_AXIS, 0, 0, tiled=False
    )
    acc = rows[0].astype(jnp.float32)
    for rank_idx in range(1, tp_size):
        acc = acc + rows[rank_idx].astype(jnp.float32)
    owned = acc.astype(partial.dtype)
    return jax.lax.all_gather(owned, TP_AXIS, tiled=True)[:num_tokens]


def _route_plan_wide(
    expert: jax.Array,
    token: jax.Array,
    dest: tuple[jax.Array, jax.Array, int, int],
    config: RoutePlanConfig,
) -> ScatterRoutePlan:
    """Sort routes whose destinations exceed one packed 32-bit key."""
    member, row, member_bits, row_bits = dest
    topk, num_members, num_tokens = expert.shape
    num_routes = num_members * num_tokens * topk
    expert_bits = config.local_num_experts.bit_length()
    route_bits = max(1, (num_routes - 1).bit_length())
    if expert_bits + route_bits > _INT32_VALUE_BITS:
        msg = (
            f"route_plan packed key exceeds int32 range: "
            f"local_num_experts={config.local_num_experts}, num_routes={num_routes}"
        )
        raise ValueError(msg)

    route_idx = (
        jnp.arange(num_members * num_tokens, dtype=jnp.int32).reshape(
            1, num_members, num_tokens
        )
        * topk
        + jnp.arange(topk, dtype=jnp.int32)[:, None, None]
    )
    key = jnp.left_shift(expert, route_bits) | route_idx
    dest_bits = member_bits + row_bits
    if max(1, config.rows.bit_length()) + dest_bits <= _INT32_VALUE_BITS:
        payload = (
            jnp.left_shift(token, dest_bits) | jnp.left_shift(member, row_bits) | row
        )
        sorted_key, sorted_payload = jax.lax.sort(
            (key.reshape(-1), payload.reshape(-1)), num_keys=1
        )
        sorted_key = sorted_key[: config.routes]
        sorted_payload = sorted_payload[: config.routes]
        token_sorted = jnp.right_shift(sorted_payload, dest_bits)
        dest_member = jnp.right_shift(sorted_payload, row_bits) & (
            (1 << member_bits) - 1
        )
        dest_row = sorted_payload & ((1 << row_bits) - 1)
    else:
        sorted_key, token_sorted, dest_member, dest_row = jax.lax.sort(
            tuple(arr.reshape(-1) for arr in (key, token, member, row)), num_keys=1
        )
        sorted_key = sorted_key[: config.routes]
        token_sorted = token_sorted[: config.routes]
        dest_member = dest_member[: config.routes]
        dest_row = dest_row[: config.routes]

    kept_experts = jnp.right_shift(sorted_key, route_bits)
    group_sizes = jnp.bincount(kept_experts, length=config.local_num_experts + 1)[
        : config.local_num_experts
    ].astype(jnp.int32)
    return ScatterRoutePlan(token_sorted, group_sizes, dest_member, dest_row)


def route_plan(inputs: RoutePlanInputs, config: RoutePlanConfig) -> ScatterRoutePlan:
    """Build this rank's expert-ordered local ``ScatterRoutePlan``.

    Args:
        inputs: Gathered routing IDs, receive rows, fit flag, expert offset,
            and optional gathered routing weights.
        config: Static local expert count, row/route capacities, and destination
            callback.

    Returns:
        ``ScatterRoutePlan`` with ``group_sizes.sum() <= config.routes``.

    Raises:
        ValueError: If ``config.rows <= 0`` or ``config.routes`` is outside
            ``(0, inputs.gathered_ids.size]``.
    """
    if config.rows <= 0 or not (0 < config.routes <= inputs.gathered_ids.size):
        msg = (
            f"route_plan requires rows > 0 and 0 < routes <= "
            f"{inputs.gathered_ids.size}; got rows={config.rows}, "
            f"routes={config.routes}"
        )
        raise ValueError(msg)
    ids = jnp.moveaxis(inputs.gathered_ids, -1, 0)
    local = ids - inputs.experts_start[0]
    valid = (local >= 0) & (local < config.local_num_experts) & inputs.fits
    if inputs.gathered_weights is not None:
        weights = jnp.moveaxis(inputs.gathered_weights, -1, 0).astype(jnp.float32)
        weights = jnp.where(jnp.isfinite(weights), weights, 0.0)
        valid = valid & (weights != 0)

    member, row, total_members, recv_rows = config.dests(ids)
    expert = jnp.where(valid, local, config.local_num_experts)
    member = jnp.broadcast_to(member[None], ids.shape)

    expert_bits = config.local_num_experts.bit_length()
    token_bits = max(1, (config.rows - 1).bit_length())
    member_bits = max(1, (total_members - 1).bit_length())
    row_bits = max(1, (recv_rows - 1).bit_length())
    dest_bits = member_bits + row_bits

    if expert_bits + token_bits + dest_bits <= _INT32_VALUE_BITS:
        token = jnp.where(valid, inputs.in_row[None], 0)
        key = (
            jnp.left_shift(expert, token_bits + dest_bits)
            | jnp.left_shift(token, dest_bits)
            | jnp.left_shift(member, row_bits)
            | row
        )
        sorted_key = jax.lax.sort(key.reshape(-1))[: config.routes]
        kept_experts = jnp.right_shift(sorted_key, token_bits + dest_bits)
        computed = kept_experts < config.local_num_experts
        group_sizes = jnp.bincount(kept_experts, length=config.local_num_experts + 1)[
            : config.local_num_experts
        ].astype(jnp.int32)
        token_sorted = jnp.right_shift(sorted_key, dest_bits) & ((1 << token_bits) - 1)
        token_sorted = jnp.where(computed, token_sorted, config.rows)
        dest_member = jnp.right_shift(sorted_key, row_bits) & ((1 << member_bits) - 1)
        dest_row = sorted_key & ((1 << row_bits) - 1)
        return ScatterRoutePlan(token_sorted, group_sizes, dest_member, dest_row)

    token = jnp.where(valid, inputs.in_row[None], config.rows)
    return _route_plan_wide(expert, token, (member, row, member_bits, row_bits), config)


def _tile_rows(arr: jax.Array) -> jax.Array:
    """Reshape ``[R, H]`` into whole-tile rows ``[R, sublanes, H // sublanes]``."""
    rows, hidden = arr.shape
    sublanes = _ROW_PACK_BYTES // arr.dtype.itemsize
    if hidden % (sublanes * _ROW_LANES) == 0:
        return arr.reshape(rows, sublanes, hidden // sublanes)
    return arr.reshape(rows, 1, hidden)


def _can_copy_send_rows(hidden_states: jax.Array, rows: int) -> bool:
    """Return whether ``copy_send_rows`` supports this dtype, width, and budget."""
    try:
        budget = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    except ValueError:
        return False
    num_tokens, hidden = hidden_states.shape
    return copy_send_rows_fits(
        num_tokens, hidden, rows, hidden_states.dtype, vmem_budget_bytes=budget
    )


def _gather_send_buffer(
    hidden_states: jax.Array,
    send_index: jax.Array,
    send_count: jax.Array,
    rows: int,
) -> jax.Array:
    """Gather whole-tile send rows via ``copy_send_rows`` when supported.

    ``copy_send_rows`` preserves raw bit patterns for normal values, whereas
    subnormal/NaN payloads may differ in representation from the plain gather
    fallback ``_tile_rows(hidden_states[send_index])``; padded NaN rows are
    never transmitted or accumulated by active routes.
    """
    if _can_copy_send_rows(hidden_states, rows):
        return copy_send_rows(hidden_states, send_index, send_count, rows)
    return _tile_rows(hidden_states[send_index])


def _exclusive_cumsum(arr: jax.Array, axis: int) -> jax.Array:
    """Compute an exclusive int32 cumulative sum along ``axis``."""
    return jnp.cumsum(arr, axis=axis, dtype=jnp.int32) - arr


def _run_local_moe_fallback(
    received: jax.Array,
    recv_weights: jax.Array,
    recv_ids: jax.Array,
    ctx: _ExchangeContext,
    max_local_routes: int,
) -> jax.Array:
    """Invoke ``fused_moe_func`` on received rows for non-scatter paths."""
    return fused_moe_func(
        received,
        ctx.weights.w1,
        ctx.weights.w2,
        ctx.weights.w1_scale,
        ctx.weights.w2_scale,
        None,
        None,
        recv_weights,
        recv_ids,
        experts_start=ctx.inputs.experts_start[0],
        topk=ctx.config.topk,
        activation=ctx.config.activation,
        use_ep=True,
        use_sparse_core=ctx.config.use_sparse_core,
        onehot_moe_permute_threshold=ctx.config.onehot_moe_permute_threshold,
        rhs_quant_dtype=ctx.config.rhs_quant_dtype,
        skip_padded_tokens=ctx.config.skip_padded_tokens,
        max_local_routes=max_local_routes,
    )


def _owner_combine(
    received: jax.Array,
    plan: ScatterRoutePlan,
    ep_rank: jax.Array,
    fits: jax.Array,
    owner_ctx: _OwnerCombineContext,
) -> jax.Array:
    """Run ``fused_moe_scatter_planned`` with fused owner-combine tail."""
    inputs, mesh, config = owner_ctx.inputs, owner_ctx.mesh, owner_ctx.config
    num_tokens = inputs.hidden_states.shape[0]
    tokens_per_tp = -(-num_tokens // mesh.tp_size)
    my_tp = ep_rank % mesh.tp_size
    dp_pos = ep_rank // mesh.tp_size
    pad = tokens_per_tp * mesh.tp_size - num_tokens

    ids_pad = jnp.pad(inputs.topk_ids, ((0, pad), (0, 0)), constant_values=-1)
    weights_pad = jnp.pad(inputs.topk_weights, ((0, pad), (0, 0)))
    owned_ids = jax.lax.dynamic_slice_in_dim(
        ids_pad, my_tp * tokens_per_tp, tokens_per_tp
    )
    owned_weights = jax.lax.dynamic_slice_in_dim(
        weights_pad, my_tp * tokens_per_tp, tokens_per_tp
    )
    owned_serving = owned_ids
    if owner_ctx.serving_ids is not None:
        served_pad = jnp.pad(
            owner_ctx.serving_ids, ((0, pad), (0, 0)), constant_values=-1
        )
        owned_serving = jax.lax.dynamic_slice_in_dim(
            served_pad, my_tp * tokens_per_tp, tokens_per_tp
        )

    route_cfg = OwnerRouteConfig(
        mesh=mesh,
        dtype=inputs.hidden_states.dtype,
        skip_padded_tokens=config.skip_padded_tokens,
    )
    remote = owner_remote_routes(
        owned_ids, owned_weights, owned_serving, ep_rank, route_cfg
    )
    expected = jnp.where(fits, remote, jnp.int32(0))

    extra: ScatterExtraInputs | None = None
    if inputs.shared is not None:
        total_padded = tokens_per_tp * mesh.tp_size
        tok_idx = jnp.arange(total_padded, dtype=jnp.int32)
        shared_padded = jnp.pad(inputs.shared, ((0, pad), (0, 0)))
        counts = jnp.array(
            [(mesh.tp_size - 1) * tokens_per_tp, total_padded], jnp.int32
        )
        extra = ScatterExtraInputs(
            rows=shared_padded.reshape(total_padded, SCATTER_ROW_SUBLANES, -1),
            dest_member=dp_pos * mesh.tp_size + tok_idx // tokens_per_tp,
            dest_row=my_tp * tokens_per_tp + tok_idx % tokens_per_tp,
            expected_counts=jnp.where(fits, counts, 0).astype(jnp.int32),
        )

    tail = OwnerTailInputs(
        routes=owner_routes(owned_ids, owned_weights, route_cfg),
        fits=jnp.asarray(fits, jnp.int32)[None],
    )
    scatter_in = PlannedScatterInputs(
        hidden_states=received,
        route_plan=plan,
        member_id=jnp.asarray(ep_rank, jnp.int32)[None],
        expected_recv=expected[None],
        extra=extra,
        tail=tail,
    )
    scatter_w = MlpWeights(
        w1=owner_ctx.weights.w1,
        w2=owner_ctx.weights.w2,
        w1_scale=owner_ctx.weights.w1_scale,
        w2_scale=owner_ctx.weights.w2_scale,
    )
    scatter_opts = PlannedScatterOptions(
        activation=config.activation,
        num_recv_rows=tokens_per_tp * config.topk,
        axes=(DP_AXIS, TP_AXIS),
        axis_sizes=(mesh.dp_size, mesh.tp_size),
        collective_id=owner_ctx.collective_id,
        num_extra_recv_rows=(
            tokens_per_tp * mesh.tp_size if inputs.shared is not None else 0
        ),
        rhs_quant_dtype=config.rhs_quant_dtype,
    )
    result = fused_moe_scatter_planned(scatter_in, scatter_w, options=scatter_opts)
    return cast("jax.Array", result).reshape(tokens_per_tp * mesh.tp_size, -1)[
        :num_tokens
    ]


def _full_exchange(gathered_ids: jax.Array, ctx: _ExchangeContext) -> jax.Array:
    """Run the full-size DP ragged exchange (one ``S``-row region per DP member)."""
    hidden_states = ctx.inputs.hidden_states
    num_tokens, hidden = hidden_states.shape
    mesh = ctx.mesh
    ep_rank = ctx.inputs.experts_start[0] // mesh.local_num_experts
    dp_pos = ep_rank // mesh.tp_size
    slots = mesh.dp_size * num_tokens

    member = jnp.arange(mesh.dp_size, dtype=jnp.int32)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    region = member * num_tokens
    landing = jnp.full((mesh.dp_size,), dp_pos * num_tokens, dtype=jnp.int32)

    need_out = (
        _member_index(ctx.inputs.topk_ids, ep_rank, mesh)[:, :, None] == member
    ).any(axis=1)
    send_sizes = need_out.sum(axis=0, dtype=jnp.int32)
    pos_out = jnp.cumsum(need_out, axis=0, dtype=jnp.int32) - 1
    slot_out = jnp.where(need_out, region[None, :] + pos_out, slots)
    send_index = (
        jnp.zeros((slots,), jnp.int32)
        .at[slot_out.reshape(-1)]
        .set(jnp.broadcast_to(token[:, None], need_out.shape).reshape(-1), mode="drop")
    )
    send_count = jnp.max(jnp.where(slot_out < slots, slot_out + 1, 0), initial=0)[None]

    need_in = (_member_index(gathered_ids, ep_rank, mesh) == dp_pos).any(axis=2)
    recv_sizes = need_in.sum(axis=1, dtype=jnp.int32)
    pos_in = jnp.cumsum(need_in, axis=1, dtype=jnp.int32) - 1

    sent = _gather_send_buffer(hidden_states, send_index, send_count, slots)
    received = jax.lax.ragged_all_to_all(
        sent,
        jnp.zeros_like(sent),
        region,
        send_sizes,
        landing,
        recv_sizes,
        axis_name=DP_AXIS,
    ).reshape(slots, hidden)

    if ctx.owner_ctx is not None:
        always_fits = jnp.bool_(1)
        routes_plan = route_plan(
            RoutePlanInputs(
                gathered_ids=gathered_ids,
                in_row=region[:, None] + pos_in,
                fits=always_fits,
                experts_start=ctx.inputs.experts_start,
                gathered_weights=ctx.gathered_weights,
            ),
            RoutePlanConfig(
                local_num_experts=mesh.local_num_experts,
                rows=slots,
                routes=slots * ctx.config.topk,
                dests=ctx.dests,
            ),
        )
        return _owner_combine(
            received, routes_plan, ep_rank, always_fits, ctx.owner_ctx
        )

    slot_in = jnp.where(need_in, region[:, None] + pos_in, slots)
    source_row = (
        jnp.full((slots,), slots, jnp.int32)
        .at[slot_in.reshape(-1)]
        .set((region[:, None] + token[None, :]).reshape(-1), mode="drop")
    )
    recv_ids, recv_weights = ctx.read_routes(source_row)
    partial = _run_local_moe_fallback(
        received, recv_weights, recv_ids, ctx, slots * ctx.config.topk
    )

    returned = _tile_rows(partial)
    back = jax.lax.ragged_all_to_all(
        returned,
        jnp.zeros_like(returned),
        region,
        recv_sizes,
        landing,
        send_sizes,
        axis_name=DP_AXIS,
    ).reshape(slots, hidden)
    back = jnp.concatenate([back, jnp.zeros((1, hidden), back.dtype)], axis=0)
    return back[slot_out.T].astype(jnp.float32).sum(axis=0).astype(hidden_states.dtype)


def _build_capacity_schedule(
    cap: _CapacityInputs, ctx: _ExchangeContext, ep_rank: jax.Array, dp_pos: jax.Array
) -> _CapacitySchedule:
    """Compute compacted send/receive sizes, offsets, and indices for capacity mode."""
    mesh = ctx.mesh
    num_tokens = ctx.inputs.hidden_states.shape[0]
    member = jnp.arange(mesh.dp_size, dtype=jnp.int32)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    fits = jnp.logical_not(cap.overflow)

    need_out = (_member_index(cap.send_ids, ep_rank, mesh)[:, :, None] == member).any(
        axis=1
    ) & fits
    need = exchange_need(cap.gathered_ids, ep_rank, mesh) & fits
    need_in = (need & (member == dp_pos)).any(axis=2)
    counts = need.sum(axis=1, dtype=jnp.int32)
    send_sizes = need_out.sum(axis=0, dtype=jnp.int32)
    recv_sizes = need_in.sum(axis=1, dtype=jnp.int32)
    send_start = _exclusive_cumsum(send_sizes, 0)
    recv_start = _exclusive_cumsum(recv_sizes, 0)
    earlier = (member < dp_pos).astype(jnp.int32)
    send_landing = (counts * earlier[:, None]).sum(axis=0)
    back_landing = (counts * earlier[None, :]).sum(axis=1)

    need_out_t = need_out.T
    out_row_t = jnp.where(
        need_out_t,
        send_start[:, None] + jnp.cumsum(need_out_t, axis=1, dtype=jnp.int32) - 1,
        cap.rows,
    )
    send_index = (
        jnp.zeros((cap.rows,), jnp.int32)
        .at[out_row_t.reshape(-1)]
        .set(
            jnp.broadcast_to(token[None, :], need_out_t.shape).reshape(-1),
            mode="drop",
        )
    )
    send_count = send_sizes.sum(dtype=jnp.int32)[None]
    in_row = recv_start[:, None] + jnp.cumsum(need_in, axis=1, dtype=jnp.int32) - 1
    return _CapacitySchedule(
        send_start,
        send_sizes,
        send_landing,
        recv_start,
        recv_sizes,
        back_landing,
        send_index,
        send_count,
        out_row_t,
        in_row,
        need_in,
    )


def _capacity_exchange(cap: _CapacityInputs, ctx: _ExchangeContext) -> jax.Array:
    """Run the compacted capacity exchange sized to ``(cap.rows, cap.routes)``."""
    hidden_states = ctx.inputs.hidden_states
    num_tokens, hidden = hidden_states.shape
    mesh = ctx.mesh
    ep_rank = ctx.inputs.experts_start[0] // mesh.local_num_experts
    dp_pos = ep_rank // mesh.tp_size
    fits = jnp.logical_not(cap.overflow)

    # Short-circuit fallback schedule tracing when exchange_plan already
    # produced the forward scatter schedule for fused owner combine.
    if ctx.owner_ctx is not None and cap.planned is not None:
        plan_out = cap.planned
        sent = _gather_send_buffer(
            hidden_states, plan_out.send_index, plan_out.count, cap.rows
        )
        received = jax.lax.ragged_all_to_all(
            sent,
            jnp.zeros_like(sent),
            plan_out.send_start,
            plan_out.send_sizes,
            plan_out.send_landing,
            plan_out.recv_sizes,
            axis_name=DP_AXIS,
        ).reshape(cap.rows, hidden)
        routes_plan = route_plan(
            RoutePlanInputs(
                gathered_ids=cap.gathered_ids,
                in_row=plan_out.in_row,
                fits=fits,
                experts_start=ctx.inputs.experts_start,
                gathered_weights=ctx.gathered_weights,
            ),
            RoutePlanConfig(
                local_num_experts=mesh.local_num_experts,
                rows=cap.rows,
                routes=cap.routes,
                dests=ctx.dests,
            ),
        )
        return _owner_combine(received, routes_plan, ep_rank, fits, ctx.owner_ctx)

    sched = _build_capacity_schedule(cap, ctx, ep_rank, dp_pos)
    sent = _gather_send_buffer(
        hidden_states, sched.send_index, sched.send_count, cap.rows
    )
    received = jax.lax.ragged_all_to_all(
        sent,
        jnp.zeros_like(sent),
        sched.send_start,
        sched.send_sizes,
        sched.send_landing,
        sched.recv_sizes,
        axis_name=DP_AXIS,
    ).reshape(cap.rows, hidden)

    if ctx.owner_ctx is not None:
        routes_plan = route_plan(
            RoutePlanInputs(
                gathered_ids=cap.gathered_ids,
                in_row=sched.in_row,
                fits=fits,
                experts_start=ctx.inputs.experts_start,
                gathered_weights=ctx.gathered_weights,
            ),
            RoutePlanConfig(
                local_num_experts=mesh.local_num_experts,
                rows=cap.rows,
                routes=cap.routes,
                dests=ctx.dests,
            ),
        )
        return _owner_combine(received, routes_plan, ep_rank, fits, ctx.owner_ctx)

    member = jnp.arange(mesh.dp_size, dtype=jnp.int32)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    slot_in = jnp.where(sched.need_in, sched.in_row, cap.rows)
    source_id = (member[:, None] * num_tokens + token[None, :]).reshape(-1)
    source_row = (
        jnp.full((cap.rows,), mesh.dp_size * num_tokens, jnp.int32)
        .at[slot_in.reshape(-1)]
        .set(source_id, mode="drop")
    )
    recv_ids, recv_weights = ctx.read_routes(source_row)
    partial = _run_local_moe_fallback(received, recv_weights, recv_ids, ctx, cap.routes)

    returned = _tile_rows(partial)
    back = jax.lax.ragged_all_to_all(
        returned,
        jnp.zeros_like(returned),
        sched.recv_start,
        sched.recv_sizes,
        sched.back_landing,
        sched.send_sizes,
        axis_name=DP_AXIS,
    ).reshape(cap.rows, hidden)
    back = jnp.concatenate([back, jnp.zeros((1, hidden), back.dtype)], axis=0)
    return (
        back[sched.out_row_t]
        .astype(jnp.float32)
        .sum(axis=0)
        .astype(hidden_states.dtype)
    )


def _validate_replicas(
    replicas: jax.Array,
    topk_weights: jax.Array,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> int:
    """Validate replica table invariants and return redundant slots per rank."""
    if (
        replicas.ndim != _REPLICAS_NDIM
        or replicas.shape[0] != _REPLICAS_ROWS
        or replicas.shape[1] <= 0
        or replicas.shape[1] % mesh.ep_size != 0
    ):
        msg = (
            f"replicas must have shape [3, ep_size * copies], got "
            f"{replicas.shape} for ep_size={mesh.ep_size}"
        )
        raise ValueError(msg)
    num_redundant = replicas.shape[1] // mesh.ep_size
    if num_redundant >= mesh.local_num_experts:
        msg = (
            f"num_redundant ({num_redundant}) must be smaller than "
            f"local_num_experts ({mesh.local_num_experts})"
        )
        raise ValueError(msg)
    if config.copies_per_rank != num_redundant:
        msg = (
            f"copies_per_rank ({config.copies_per_rank}) must match "
            f"replicas table ({num_redundant} per rank)"
        )
        raise ValueError(msg)
    if not config.owner_combine:
        msg = "expert replicas require owner_combine=True"
        raise ValueError(msg)
    if topk_weights.dtype != jnp.bfloat16:
        msg = (
            f"expert replicas require bfloat16 routing weights, "
            f"got {topk_weights.dtype}"
        )
        raise ValueError(msg)
    max_topk = 1 << ROUTE_ORDER_BITS
    if config.topk > max_topk:
        msg = f"expert replicas require topk <= {max_topk}, got {config.topk}"
        raise ValueError(msg)
    total_slots = mesh.ep_size * mesh.local_num_experts
    if total_slots > max_packed_slots(ROUTE_ORDER_BITS):
        msg = f"{total_slots} physical expert slots do not fit in packed routing"
        raise ValueError(msg)
    return num_redundant


def _validate_tensor_shapes(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> None:
    """Validate operand ranks, matching batch/expert shapes, and shared dtypes."""
    hidden = inputs.hidden_states
    if hidden.ndim != _HIDDEN_NDIM or hidden.shape[0] <= 0 or hidden.shape[1] <= 0:
        msg = f"hidden_states must be non-empty 2-D [S, H], got shape {hidden.shape}"
        raise ValueError(msg)
    num_tokens = hidden.shape[0]
    if inputs.topk_ids.shape != (
        num_tokens,
        config.topk,
    ) or inputs.topk_weights.shape != (num_tokens, config.topk):
        msg = (
            f"topk_ids {inputs.topk_ids.shape} and topk_weights "
            f"{inputs.topk_weights.shape} must match ({num_tokens}, {config.topk})"
        )
        raise ValueError(msg)
    if inputs.experts_start.shape != (1,):
        msg = f"experts_start must have shape (1,), got {inputs.experts_start.shape}"
        raise ValueError(msg)
    if inputs.shared is not None and (
        inputs.shared.shape != hidden.shape or inputs.shared.dtype != hidden.dtype
    ):
        msg = (
            f"shared {inputs.shared.shape} ({inputs.shared.dtype}) must match "
            f"hidden_states {hidden.shape} ({hidden.dtype})"
        )
        raise ValueError(msg)
    if (
        weights.w1.ndim != _WEIGHT_NDIM
        or weights.w2.ndim != _WEIGHT_NDIM
        or weights.w1.shape[0] != mesh.local_num_experts
        or weights.w2.shape[0] != mesh.local_num_experts
    ):
        msg = (
            f"w1 {weights.w1.shape} and w2 {weights.w2.shape} must be 3-D with "
            f"leading local_num_experts={mesh.local_num_experts}"
        )
        raise ValueError(msg)


def _validate_local_args(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> tuple[jax.Array, int]:
    """Validate local operands and return ``(physical_topk_ids, effective_copies)``."""
    _validate_tensor_shapes(inputs, weights, mesh, config)
    if (weights.w1_scale is None) != (weights.w2_scale is None):
        msg = "ragged_a2a_moe requires both scales or neither"
        raise ValueError(msg)
    if inputs.shared is not None and not config.owner_combine:
        msg = "shared output requires owner_combine=True"
        raise ValueError(msg)
    if inputs.replica_plan is not None and inputs.replicas is None:
        msg = "replica_plan requires replicas"
        raise ValueError(msg)
    _validate_copies_per_rank(config.copies_per_rank, mesh.local_num_experts)

    total_slots = mesh.ep_size * mesh.local_num_experts
    if inputs.topk_weights.dtype == jnp.bfloat16 and total_slots > max_packed_slots(0):
        msg = f"{total_slots} physical expert slots exceed packed bf16 route range"
        raise ValueError(msg)

    effective_copies = config.copies_per_rank
    if inputs.replicas is not None:
        effective_copies = _validate_replicas(
            inputs.replicas, inputs.topk_weights, mesh, config
        )
    primary_per_rank = mesh.local_num_experts - effective_copies
    physical_ids = primary_to_physical_slots(
        inputs.topk_ids,
        primary_per_rank=primary_per_rank,
        copies_per_rank=effective_copies,
    )
    sanitized_ids = jnp.where(
        (physical_ids >= 0) & (physical_ids < total_slots),
        physical_ids,
        jnp.int32(-1),
    )
    return sanitized_ids, effective_copies


def _scale_spec_4d(scale: jax.Array) -> jax.ShapeDtypeStruct:
    """Return a 4-D ``ShapeDtypeStruct`` matching ``fused_moe_gmm`` scale layout."""
    if scale.ndim == _SCALE_3D_NDIM:
        shape = (scale.shape[0], scale.shape[1], 1, scale.shape[2])
    else:
        shape = scale.shape
    return jax.ShapeDtypeStruct(shape, scale.dtype)


def _supports_owner_scatter(
    bounds: tuple[int, int],
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> bool:
    """Return whether fused owner-tail scatter supports this step."""
    if not config.owner_combine or weights.w1_scale is None or weights.w2_scale is None:
        return False
    recv_rows, max_local_routes = bounds
    try:
        # Probe TPU availability; ValueError is expected only during CPU host tests.
        pltpu.get_tpu_info()
    except ValueError:
        logger.warning_once(
            "Owner scatter unavailable for mesh=%s hidden=%s max_local_routes=%d "
            "(get_tpu_info unavailable); falling back to "
            "fused_moe_func + owner_tp_sum.",
            mesh,
            inputs.hidden_states.shape,
            max_local_routes,
        )
        return False
    num_tokens, hidden = inputs.hidden_states.shape
    dtype = inputs.hidden_states.dtype
    hidden_spec = jax.ShapeDtypeStruct((recv_rows, hidden), dtype)
    scatter_weights = ScatterMoEWeights(
        w1=weights.w1,
        w2=weights.w2,
        w1_scale=weights.w1_scale,
        w2_scale=weights.w2_scale,
    )
    support_cfg = ScatterMoESupportConfig(
        num_routes=max_local_routes,
        max_local_routes=max_local_routes,
        activation=config.activation,
        use_sparse_core=config.use_sparse_core,
        onehot_moe_permute_threshold=config.onehot_moe_permute_threshold,
        rhs_quant_dtype=config.rhs_quant_dtype,
    )
    if not scatter_moe_supported(hidden_spec, scatter_weights, support_cfg):
        logger.warning_once(
            "Owner scatter declined for mesh=%s hidden=%s max_local_routes=%d "
            "(scatter_moe_supported returned False); falling back to "
            "fused_moe_func + owner_tp_sum.",
            mesh,
            inputs.hidden_states.shape,
            max_local_routes,
        )
        return False
    w1_s4d = _scale_spec_4d(weights.w1_scale)
    w2_s4d = _scale_spec_4d(weights.w2_scale)
    is_fp4 = (
        jnp.issubdtype(weights.w1.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(weights.w1.dtype) == _FP4_BITS
    )
    mlp_opts = MlpOptions(
        fuse_act=config.activation,
        down_parts=1,
        maybe_quantize_lhs=not is_fp4,
        rhs_quant_dtype=config.rhs_quant_dtype,
    )
    tokens_per_tp = -(-num_tokens // mesh.tp_size)
    has_extra = inputs.shared is not None
    scatter_opts = ScatterOptions(
        num_recv_rows=tokens_per_tp * config.topk,
        num_extra_recv_rows=tokens_per_tp * mesh.tp_size if has_extra else 0,
        axes=(DP_AXIS, TP_AXIS),
        axis_sizes=(mesh.dp_size, mesh.tp_size),
        collective_id=SCATTER_FULL_COLLECTIVE_ID,
        mlp=mlp_opts,
        tail_topk=config.topk,
        tail_extra_rows_per_token=mesh.tp_size if has_extra else 0,
    )
    mlp_w = MlpWeights(w1=weights.w1, w2=weights.w2, w1_scale=w1_s4d, w2_scale=w2_s4d)
    lhs_spec = jax.ShapeDtypeStruct((max_local_routes, hidden), dtype)
    group_sizes_spec = jax.ShapeDtypeStruct((mesh.local_num_experts,), jnp.int32)
    supported = mlp_scatter_supported(lhs_spec, mlp_w, group_sizes_spec, scatter_opts)
    if not supported:
        logger.warning_once(
            "Owner scatter declined for mesh=%s hidden=%s max_local_routes=%d "
            "(mlp_scatter_supported returned False); falling back to "
            "fused_moe_func + owner_tp_sum.",
            mesh,
            inputs.hidden_states.shape,
            max_local_routes,
        )
    return supported


def _warn_ignored_replicas(
    inputs: RaggedA2AInputs,
    mesh: RaggedA2AMesh,
    *,
    replica_fields: bool,
    balanced: bool,
) -> None:
    """Log a deduplicated warning when supplied replica tables are inactive."""
    if inputs.replicas is not None and not replica_fields:
        logger.warning_once(
            "Ignoring replicas for mesh=%s hidden=%s because fused capacity "
            "owner scatter is inactive; routing to primary slots only.",
            mesh,
            inputs.hidden_states.shape,
        )
    elif inputs.replica_plan is not None and not balanced:
        logger.warning_once(
            "Ignoring replica_plan for mesh=%s hidden=%s because exchange_plan "
            "is inactive; falling back to static serving_slots.",
            mesh,
            inputs.hidden_states.shape,
        )


def _finish_output(
    out: jax.Array,
    inputs: RaggedA2AInputs,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
    *,
    reduced: bool,
) -> jax.Array:
    """Finalize TP reduction for non-scatter ``owner_combine`` fallback paths."""
    if config.owner_combine and not reduced:
        if inputs.shared is not None:
            out = (out.astype(jnp.float32) + inputs.shared.astype(jnp.float32)).astype(
                out.dtype
            )
        return owner_tp_sum(out, tp_size=mesh.tp_size)
    return out


def _prepare_step(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> _PreparedStep:
    """Validate inputs, resolve capacities/flags, and gather DP routing."""
    physical_ids, effective_copies = _validate_local_args(inputs, weights, mesh, config)
    phys_inputs = dataclasses.replace(inputs, topk_ids=physical_ids)
    num_tokens = phys_inputs.hidden_states.shape[0]
    slots = mesh.dp_size * num_tokens
    rows, routes = exchange_capacity(
        mesh, num_tokens, dataclasses.replace(config, copies_per_rank=effective_copies)
    )
    full_fused = _supports_owner_scatter(
        (slots, slots * config.topk), phys_inputs, weights, mesh, config
    )
    capacity_fused = rows < slots and _supports_owner_scatter(
        (rows, routes), phys_inputs, weights, mesh, config
    )
    replica_fields = phys_inputs.replicas is not None and capacity_fused
    use_plan_kernel = (
        rows < slots
        and capacity_fused
        and phys_inputs.topk_weights.dtype == jnp.bfloat16
        and exchange_plan_supported(
            ExchangePlanGeometry(
                num_members=mesh.dp_size,
                tp_size=mesh.tp_size,
                num_tokens=num_tokens,
                topk=config.topk,
                slots_per_rank=mesh.local_num_experts,
                order_bits=ROUTE_ORDER_BITS if replica_fields else 0,
            )
        )
    )
    balanced = (
        replica_fields and phys_inputs.replica_plan is not None and use_plan_kernel
    )
    _warn_ignored_replicas(
        phys_inputs, mesh, replica_fields=replica_fields, balanced=balanced
    )

    serving: jax.Array | None = None
    routed_ids = physical_ids
    if replica_fields and phys_inputs.replicas is not None:
        if not balanced:
            total_slots = mesh.ep_size * mesh.local_num_experts
            raw_serving = serving_slots(
                physical_ids, phys_inputs.replicas, total_slots=total_slots
            )
            serving = jnp.where(
                (raw_serving >= 0) & (raw_serving < total_slots),
                raw_serving,
                physical_ids,
            )
        order = owner_order(physical_ids, mesh)
        routed_ids = pack_served_routes(
            physical_ids if balanced else cast("jax.Array", serving), order
        )

    routing = gather_routing(routed_ids, phys_inputs.topk_weights)
    gathered_ids = routing.ids
    gathered_order: jax.Array | None = None
    if replica_fields:
        gathered_ids, gathered_order = unpack_served_routes(routing.ids)
    gathered_weights = routing.weights if config.skip_padded_tokens else None
    return _PreparedStep(
        phys_inputs=phys_inputs,
        weights=weights,
        mesh=mesh,
        config=config,
        rows=rows,
        routes=routes,
        full_fused=full_fused,
        capacity_fused=capacity_fused,
        use_plan_kernel=use_plan_kernel,
        replica_fields=replica_fields,
        balanced=balanced,
        serving=serving,
        routing=routing,
        gathered_ids=gathered_ids,
        gathered_order=gathered_order,
        gathered_weights=gathered_weights,
    )


def _execute_full_branch(step: _PreparedStep) -> jax.Array:
    """Execute the full-size exchange serving primary physical slots."""
    full_ids = step.gathered_ids
    full_read = step.routing.read_routes
    if step.balanced:

        def _read_balanced(src_rows: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Unpack primary physical slots from packed balanced fields."""
            fields, w_rows = step.routing.read_routes(src_rows)
            return unpack_served_routes(fields)[0], w_rows

        full_read = _read_balanced
    elif step.serving is not None and step.phys_inputs.replicas is not None:
        replicas = step.phys_inputs.replicas
        full_ids = primary_slots(step.gathered_ids, replicas)

        def _read_primaries(src_rows: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Map packed replica serving slots back to primary slots."""
            fields, w_rows = step.routing.read_routes(src_rows)
            return primary_slots(unpack_served_routes(fields)[0], replicas), w_rows

        full_read = _read_primaries

    full_owner = (
        _OwnerCombineContext(
            inputs=step.phys_inputs,
            weights=step.weights,
            mesh=step.mesh,
            config=step.config,
            collective_id=SCATTER_FULL_COLLECTIVE_ID,
        )
        if step.full_fused
        else None
    )
    full_ctx = _ExchangeContext(
        inputs=step.phys_inputs,
        weights=step.weights,
        mesh=step.mesh,
        config=step.config,
        read_routes=full_read,
        gathered_weights=step.gathered_weights,
        dests=functools.partial(owner_dests, mesh=step.mesh),
        owner_ctx=full_owner,
    )
    out_full = _full_exchange(full_ids, full_ctx)
    return _finish_output(
        out_full,
        step.phys_inputs,
        step.mesh,
        step.config,
        reduced=full_owner is not None,
    )


def _execute_capacity_branch(step: _PreparedStep) -> tuple[jax.Array, jax.Array]:
    """Run capacity planning and exchange, returning ``(overflow, output)``."""
    mesh = step.mesh
    ep_rank = step.phys_inputs.experts_start[0] // mesh.local_num_experts
    planned: ExchangePlan | None = None
    capacity_ids = step.gathered_ids
    serving = step.serving
    if step.use_plan_kernel and step.routing.words is not None:
        plan_cfg = ExchangePlanConfig(
            tp_size=mesh.tp_size,
            slots_per_rank=mesh.local_num_experts,
            rows=step.rows,
            routes=step.routes,
            order_bits=ROUTE_ORDER_BITS if step.replica_fields else 0,
        )
        plan = exchange_plan(
            step.routing.words,
            ep_rank[None].astype(jnp.int32),
            plan_cfg,
            replica_plan=step.phys_inputs.replica_plan if step.balanced else None,
        )
        planned = plan
        overflow = plan.overflow
        if step.balanced and plan.serving is not None:
            capacity_ids = jnp.moveaxis(plan.serving, 0, -1)
            serving = jax.lax.dynamic_index_in_dim(
                capacity_ids, ep_rank // mesh.tp_size, keepdims=False
            )
    else:
        overflow = capacity_overflow(
            step.gathered_ids, mesh, rows=step.rows, routes=step.routes
        )

    cap_dests: Callable[[jax.Array], tuple[jax.Array, jax.Array, int, int]] = (
        functools.partial(owner_dests, mesh=mesh)
    )
    if step.replica_fields and step.gathered_order is not None:
        cap_dests = functools.partial(
            owner_dests, mesh=mesh, order=jnp.moveaxis(step.gathered_order, -1, 0)
        )
    cap_owner = (
        _OwnerCombineContext(
            inputs=step.phys_inputs,
            weights=step.weights,
            mesh=mesh,
            config=step.config,
            collective_id=SCATTER_CAPACITY_COLLECTIVE_ID,
            serving_ids=serving,
        )
        if step.capacity_fused
        else None
    )
    cap_ctx = _ExchangeContext(
        inputs=step.phys_inputs,
        weights=step.weights,
        mesh=mesh,
        config=step.config,
        read_routes=step.routing.read_routes,
        gathered_weights=step.gathered_weights,
        dests=cap_dests,
        owner_ctx=cap_owner,
    )
    cap_in = _CapacityInputs(
        send_ids=step.phys_inputs.topk_ids if serving is None else serving,
        gathered_ids=capacity_ids,
        overflow=overflow,
        rows=step.rows,
        routes=step.routes,
        planned=planned,
    )
    out_cap = _capacity_exchange(cap_in, cap_ctx)
    out_cap = _finish_output(
        out_cap, step.phys_inputs, mesh, step.config, reduced=cap_owner is not None
    )
    return overflow, out_cap


def ragged_a2a_moe_local(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    *,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> jax.Array:
    """Execute one per-rank Ragged A2A MoE step inside ``shard_map``.

    Args:
        inputs: Per-rank hidden states, routing weights/IDs, expert offset, and
            optional shared-expert partial and replica tables.
        weights: Per-rank gate/up and down weights and optional block scales.
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.
        config: Static top-k, activation, capacity, combine, and copy settings.

    Returns:
        Per-rank MoE output ``[S, H]`` (TP-reduced when ``owner_combine`` is True).
    """
    step = _prepare_step(inputs, weights, mesh, config)
    slots = mesh.dp_size * step.phys_inputs.hidden_states.shape[0]
    if step.rows >= slots:
        return _execute_full_branch(step)

    overflow, out_cap = _execute_capacity_branch(step)

    def _run_full() -> jax.Array:
        """Fallback to full-size exchange on capacity overflow."""
        return _execute_full_branch(step)

    def _keep_capacity() -> jax.Array:
        """Return capacity exchange output when no rank overflowed."""
        return out_cap

    return jax.lax.cond(overflow, _run_full, _keep_capacity)


def ragged_a2a_moe(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    *,
    mesh: jax.sharding.Mesh,
    config: RaggedA2AConfig,
) -> jax.Array:
    """Global-view ``shard_map`` entry for canonical Ragged A2A MoE.

    Args:
        inputs: Stacked per-rank dynamic inputs ``[dp, tp, ...]``.
        weights: Stacked per-rank weights and optional scales ``[dp, tp, ...]``.
        mesh: 2-D JAX mesh with axes ``(DP_AXIS, TP_AXIS)``.
        config: Static exchange, capacity, and owner-combine configuration.

    Returns:
        Stacked MoE outputs ``[dp, tp, S, H]``.

    Raises:
        ValueError: If ``mesh`` lacks ``DP_AXIS``/``TP_AXIS`` or ``weights.w1``
            has fewer than 3 dimensions.
    """
    if DP_AXIS not in mesh.shape or TP_AXIS not in mesh.shape:
        msg = (
            f"ragged_a2a_moe requires mesh axes ({DP_AXIS!r}, {TP_AXIS!r}), "
            f"got {tuple(mesh.shape)}"
        )
        raise ValueError(msg)
    if weights.w1.ndim < _WEIGHT_NDIM:
        msg = (
            f"ragged_a2a_moe requires stacked weights.w1 with ndim >= 3, "
            f"got shape {weights.w1.shape}"
        )
        raise ValueError(msg)
    mesh_dims = RaggedA2AMesh(
        dp_size=mesh.shape[DP_AXIS],
        tp_size=mesh.shape[TP_AXIS],
        local_num_experts=weights.w1.shape[2],
    )
    spec = P(DP_AXIS, TP_AXIS)

    def _body(loc_in: RaggedA2AInputs, loc_w: RaggedA2AWeights) -> jax.Array:
        """Strip leading mesh axes and run ``ragged_a2a_moe_local``."""
        unstacked_in = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_in)
        unstacked_w = jax.tree_util.tree_map(lambda arr: arr[0, 0], loc_w)
        return ragged_a2a_moe_local(
            unstacked_in, unstacked_w, mesh=mesh_dims, config=config
        )[None, None]

    mapped = jax.shard_map(
        _body,
        mesh=mesh,
        in_specs=(spec, spec),
        out_specs=spec,
        check_vma=False,
    )
    return mapped(inputs, weights)
