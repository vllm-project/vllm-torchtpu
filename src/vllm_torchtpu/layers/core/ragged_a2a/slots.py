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
"""Physical slot remapping, route packing, replica lookup, and DP gather."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.collectives.dma_all_gather import dma_all_gather
from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import (
    EMPTY_ROUTE_WORD,
    ROUTE_HASH_PRIMARY_MUL,
    ROUTE_HASH_SHIFT,
    ROUTE_HASH_TOTAL_MUL,
    max_packed_slots,
)
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    DP_AXIS,
    MAX_PACKED_SLOTS,
    MAX_RAGGED_A2A_TOPK,
    ROUTE_ORDER_BITS,
    GatheredRouting,
)

_INT32_MAX: int = (1 << 31) - 1
_ROUTE_WEIGHT_SHIFT: int = 16
_LOW_U16_MASK: int = 0xFFFF
_ROUTE_ORDER_MASK: int = MAX_RAGGED_A2A_TOPK - 1


def primary_to_physical_slots(
    topk_ids: jax.Array,
    *,
    primary_per_rank: int,
    copies_per_rank: int,
) -> jax.Array:
    """Map primary-space expert IDs to physical slots with trailing copy slots.

    Any negative sentinel ID or positive ID whose mapped physical slot would
    overflow signed ``int32`` is normalized to ``-1`` for both
    ``copies_per_rank == 0`` and ``copies_per_rank > 0``.

    Args:
        topk_ids: Primary-space expert IDs ``0..E-1`` or negative sentinels.
        primary_per_rank: Primary expert slots per EP rank.
        copies_per_rank: Trailing redundant copy slots per EP rank.

    Returns:
        Int32 physical slot IDs with negative and overflowing IDs set to ``-1``.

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
    slots_per_rank = primary_per_rank + copies_per_rank
    max_safe_id = (_INT32_MAX // slots_per_rank) * primary_per_rank + min(
        primary_per_rank - 1, _INT32_MAX % slots_per_rank
    )
    valid = (ids >= 0) & (ids <= jnp.int32(max_safe_id))
    safe_ids = jnp.where(valid, ids, jnp.int32(0))
    mapped = safe_ids + (safe_ids // primary_per_rank) * copies_per_rank
    return jnp.where(valid, mapped, jnp.int32(-1))


def pack_served_routes(serving: jax.Array, order: jax.Array) -> jax.Array:
    """Pack a serving slot and owner order into the 16-bit route ID field.

    Out-of-range ``serving`` values outside ``[0, MAX_PACKED_SLOTS)`` are
    normalized to ``-1`` so they cannot wrap the signed 16-bit route-word
    field, and ``order`` is masked to its low ``ROUTE_ORDER_BITS`` bits so it
    cannot corrupt ``serving``.

    Args:
        serving: Physical slot IDs (or ``-1`` for unrouted slots).
        order: Per-token owner-order positions in ``0..MAX_RAGGED_A2A_TOPK - 1``.

    Returns:
        Int32 packed ID fields.
    """
    serving_i32 = serving.astype(jnp.int32)
    in_range = (serving_i32 >= 0) & (serving_i32 < MAX_PACKED_SLOTS)
    safe_serving = jnp.where(in_range, serving_i32, jnp.int32(-1))
    safe_order = jnp.bitwise_and(order.astype(jnp.int32), _ROUTE_ORDER_MASK)
    return jnp.left_shift(safe_serving, ROUTE_ORDER_BITS) | safe_order


def unpack_served_routes(fields: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Unpack ``(serving_slot, owner_order)`` from packed fields, keeping ``-1``."""
    order = jnp.bitwise_and(fields, _ROUTE_ORDER_MASK)
    return jnp.right_shift(fields, ROUTE_ORDER_BITS), order


def unpack_route_words(routes: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Unpack 32-bit route words into ``(id_fields_int32, weights_bf16)``."""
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
    safely falls back to its primary ``topk_ids``. If a table repeats a
    ``(primary_slot, replica_idx)`` entry, the first valid match is selected
    rather than summing multiple slot IDs. Uses the canonical
    ``ROUTE_HASH_*`` token-local multipliers from ``exchange_plan`` so static
    serving assignment remains invariant to token batch position (unlike
    per-step balanced bisection, which additionally mixes member/lane terms).

    Args:
        topk_ids: Physical primary expert IDs ``[S, K]`` (``-1`` unrouted).
        replicas: ``[3, C]`` table ``[replica_slot, primary_slot, replica_idx]``.
        total_slots: Optional exclusive upper bound on valid physical slots.

    Returns:
        Int32 serving slots ``[S, K]`` depending only on each token's own IDs.
    """
    topk_ids_i32 = topk_ids.astype(jnp.int32)
    if replicas.shape[1] == 0:
        return topk_ids_i32
    replica_slot = replicas[0].astype(jnp.int32)
    primary = replicas[1].astype(jnp.int32)
    replica = replicas[2].astype(jnp.int32)
    routed = topk_ids_i32 >= 0
    hit = (topk_ids_i32[..., None] == primary) & routed[..., None]
    instances = 1 + hit.sum(axis=-1, dtype=jnp.int32)
    total = jnp.where(routed, topk_ids_i32, 0).sum(
        axis=-1, keepdims=True, dtype=jnp.int32
    )
    pick = (
        jnp.right_shift(
            total * ROUTE_HASH_TOTAL_MUL + topk_ids_i32 * ROUTE_HASH_PRIMARY_MUL,
            ROUTE_HASH_SHIFT,
        )
        % instances
    )
    valid_replica = replica_slot >= 0
    if total_slots is not None:
        valid_replica = valid_replica & (replica_slot < total_slots)
    matched = hit & (replica == pick[..., None]) & valid_replica
    first_idx = jnp.argmax(matched, axis=-1)
    from_replica = replica_slot[first_idx]
    return jnp.where(matched.any(axis=-1), from_replica, topk_ids_i32)


def primary_slots(slots: jax.Array, replicas: jax.Array) -> jax.Array:
    """Map redundant copy slots back to their primary physical slots.

    Unrouted negative slots (``slots < 0``) and disabled replica table rows
    (``replica_slot < 0`` or ``primary < 0``) are never matched. If a table
    repeats a ``replica_slot`` entry, the first valid match is selected rather
    than summing multiple primary IDs.

    Args:
        slots: Serving physical slots of arbitrary shape.
        replicas: ``[3, C]`` table ``[replica_slot, primary_slot, replica_idx]``.

    Returns:
        Int32 array with copy slots replaced by their primary slots.
    """
    slots_i32 = slots.astype(jnp.int32)
    if replicas.shape[1] == 0:
        return slots_i32
    replica_slot = replicas[0].astype(jnp.int32)
    primary = replicas[1].astype(jnp.int32)
    hit = (
        (slots_i32[..., None] >= 0)
        & (replica_slot >= 0)
        & (primary >= 0)
        & (slots_i32[..., None] == replica_slot)
    )
    first_idx = jnp.argmax(hit, axis=-1)
    from_replica = primary[first_idx]
    return jnp.where(hit.any(axis=-1), from_replica, slots_i32)


def gather_routing(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    interpret: bool = False,
) -> GatheredRouting:
    """All-gather DP-group routing via ``dma_all_gather`` when bf16-packable.

    Sanitizes out-of-range ID fields (outside signed 16-bit packed range
    ``[-(1 << ROUTE_ORDER_BITS), max_packed_slots(0))``) to ``-1`` before
    packing so out-of-range IDs can never wrap around into valid slot numbers.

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
    in_pack_range = (raw_ids >= -MAX_RAGGED_A2A_TOPK) & (raw_ids < max_packed_slots(0))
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
