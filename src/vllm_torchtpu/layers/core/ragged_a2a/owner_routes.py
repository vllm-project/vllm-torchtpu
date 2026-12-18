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
"""Owner-order routing, TP reduction, and expert-sorted route planning."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.megablox.gmm_v2_scatter import OwnerRouteTable
from vllm_torchtpu.layers.core.fused_moe_gmm import ScatterRoutePlan
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    TP_AXIS,
    OwnerRouteConfig,
    RaggedA2AMesh,
    RoutePlanConfig,
    RoutePlanInputs,
)

_HIDDEN_NDIM: int = 2
_INT32_VALUE_BITS: int = 31


def _invalid_owner_key(mesh: RaggedA2AMesh) -> jax.Array:
    """Return the int32 sentinel owner key strictly greater than every valid key.

    Valid owner keys span ``[0, mesh.ep_size * mesh.local_num_experts)``.

    Args:
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.

    Returns:
        Scalar int32 key ``mesh.ep_size * mesh.local_num_experts``.

    Raises:
        ValueError: If total physical slots exceed signed int32 range.
    """
    total_slots = mesh.ep_size * mesh.local_num_experts
    if total_slots < 0 or total_slots >= (1 << _INT32_VALUE_BITS):
        msg = (
            f"owner route key sentinel exceeds int32 range for mesh={mesh} "
            f"(total_slots={total_slots})"
        )
        raise ValueError(msg)
    return jnp.int32(total_slots)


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
    masked_key = jnp.where(valid, key, _invalid_owner_key(mesh))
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
        order = _rank_along_k(jnp.where(valid, key, _invalid_owner_key(mesh)))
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

    Non-finite routing weights are always zeroed before rounding (matching the
    one-hot local-routes path in ``fused_moe_func``, which is the only path
    that admits fused owner scatter) so NaN/Inf weights cannot poison the
    owner-tail reduction.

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
        ValueError: If ``config.local_num_experts <= 0``, ``config.rows <= 0``,
            or ``config.routes`` is outside ``(0, inputs.gathered_ids.size]``.
    """
    if config.local_num_experts <= 0:
        msg = (
            "route_plan requires local_num_experts > 0, "
            f"got local_num_experts={config.local_num_experts}"
        )
        raise ValueError(msg)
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
