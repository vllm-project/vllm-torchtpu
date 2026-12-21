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
"""Shared types, constants, and validation helpers for Ragged A2A MoE."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, NamedTuple

import jax

from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import max_packed_slots
from vllm_torchtpu.kernels.ragged_a2a.row_copy import ROW_SUBLANES

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax.numpy as jnp

# Defined locally in layers/core rather than imported from distributed/ep_mesh
# to preserve the pure-JAX import firewall (ep_mesh imports torch and vllm).
DP_AXIS: str = "dp"
TP_AXIS: str = "tp"
# Owner-order bits packed below the slot ID when replicas are active (topk <= 16).
ROUTE_ORDER_BITS: int = 4
MAX_RAGGED_A2A_TOPK: int = 1 << ROUTE_ORDER_BITS
MAX_PACKED_SLOTS: int = max_packed_slots(ROUTE_ORDER_BITS)


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AMesh:
    """Expert-parallel ``(dp, tp)`` mesh geometry for one MoE layer.

    Attributes:
        dp_size: Number of data-parallel engines along ``DP_AXIS``.
        tp_size: Number of tensor-parallel ranks per engine along ``TP_AXIS``.
        local_num_experts: Physical expert slots hosted on each EP rank.
    """

    dp_size: int
    tp_size: int
    local_num_experts: int

    @property
    def ep_size(self) -> int:
        """Return total number of EP ranks across the ``(dp, tp)`` mesh."""
        return self.dp_size * self.tp_size


@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AConfig:
    """Static dispatch, capacity, combine, and copy-slot settings.

    When ``replicas`` is supplied, ``copies_per_rank`` must equal the number
    of redundant copy slots per rank (``replicas.shape[1] // ep_size``) and
    primary-space router IDs (``0..E-1``) are remapped into physical slots via
    ``primary_to_physical_slots``.

    Attributes:
        topk: Number of experts selected per token.
        activation: Fused gate/up activation function name.
        use_sparse_core: Whether SparseCore EP one-hot thresholds are enabled.
        onehot_moe_permute_threshold: Maximum local routes eligible for one-hot
            permute/combine and fused owner scatter.
        rhs_quant_dtype: Optional logical dtype for packed RHS carriers.
        skip_padded_tokens: Whether zero-weight and non-finite-weight routes are
            masked to ``-1`` as padding before exchange and combine.
        capacity_factor: Optional row capacity multiplier over the uniform
            hypergeometric mean (``None`` or ``0.0`` disables capacity mode).
        route_factor: Optional route capacity multiplier over the uniform mean
            (defaults to ``capacity_factor`` when ``None`` or ``0.0``; must not
            be positive when ``capacity_factor`` is disabled; applies only when
            ``use_sparse_core=True`` and routes fit within
            ``onehot_moe_permute_threshold``, otherwise routes equal
            ``rows * topk``).
        capacity_row_tile: Row tile alignment for capacity buffers (defaults to
            ``ROW_SUBLANES``).
        owner_combine: Whether to combine expert outputs on token-owner ranks
            and reduce across ``TP_AXIS``.
        copies_per_rank: Number of trailing redundant copy slots per EP rank.
        owner_output_mode_enabled: Explicit static flag resolved outside
            ``shard_map``/JIT indicating whether owner-output combine mode is
            enabled for fallback ``fused_moe_func`` / ``scatter_moe_supported``.
    """

    topk: int
    activation: str
    use_sparse_core: bool
    onehot_moe_permute_threshold: int
    rhs_quant_dtype: jnp.dtype | None = None
    skip_padded_tokens: bool = False
    capacity_factor: float | None = None
    route_factor: float | None = None
    capacity_row_tile: int = ROW_SUBLANES
    owner_combine: bool = False
    copies_per_rank: int = 0
    owner_output_mode_enabled: bool = False


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class RaggedA2AWeights:
    """Per-rank expert MLP weights and optional block scales.

    Attributes:
        w1: Gate/up projection weights ``[E_local, H, 2*I]``.
        w2: Down projection weights ``[E_local, I, H]``.
        w1_scale: Optional gate/up block scales (3-D or 4-D FP32).
        w2_scale: Optional down block scales (3-D or 4-D FP32).
    """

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
        - When provided, ``replicas`` and ``replica_plan`` MUST be identical
          across all EP ranks so sender and owner serving assignments match.
        - When ``replicas`` is provided, row 2 holds 1-based contiguous copy
          indices ``1..num_copies_for_primary`` for each replicated primary.

    Attributes:
        hidden_states: Input activations ``[S, H]``.
        topk_weights: Routing weights ``[S, K]``.
        topk_ids: Primary-space expert IDs ``[S, K]`` (``-1`` unrouted).
        experts_start: Single-element ``int32[1]`` starting physical slot index.
        shared: Optional shared-expert partial ``[S, H]`` (requires
            ``owner_combine=True``).
        replicas: Optional ``[3, ep_size * copies_per_rank]`` int32 replica map.
        replica_plan: Optional ``REPLICA_PLAN_SHAPE`` int32 bisection table for
            balanced per-step replica assignment.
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
    """Static mesh, activation dtype, and padding-skip settings for owner tables.

    Attributes:
        mesh: Static ``(dp, tp, local_num_experts)`` geometry.
        dtype: Activation rounding dtype applied to owner weights.
        skip_padded_tokens: Whether zero/non-finite weights are marked unsent.
    """

    mesh: RaggedA2AMesh
    dtype: jnp.dtype
    skip_padded_tokens: bool = False


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class RoutePlanInputs:
    """Dynamic gathered routing arrays consumed by ``route_plan``.

    Attributes:
        gathered_ids: DP-group physical expert IDs ``[dp, S, K]``.
        in_row: Receive-buffer row indices ``[dp, S]``.
        fits: Scalar bool indicating whether this branch fits capacity.
        experts_start: Single-element ``int32[1]`` starting physical slot index.
        gathered_weights: Optional gathered routing weights ``[dp, S, K]`` for
            zero/non-finite filtering.
    """

    gathered_ids: jax.Array
    in_row: jax.Array
    fits: jax.Array
    experts_start: jax.Array
    gathered_weights: jax.Array | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class RoutePlanConfig:
    """Static local expert count, buffer bounds, and destination callback.

    Attributes:
        local_num_experts: Positive number of physical experts on this rank.
        rows: Positive receive-buffer row capacity.
        routes: Positive local route capacity ``<= gathered_ids.size``.
        dests: Callback mapping K-major IDs ``[K, dp, S]`` to
            ``(dest_member, dest_row, total_members, recv_rows)``.
    """

    local_num_experts: int
    rows: int
    routes: int
    dests: Callable[[jax.Array], tuple[jax.Array, jax.Array, int, int]]


class GatheredRouting(NamedTuple):
    """DP-group gathered routing IDs, packed words, weights, and row reader.

    Attributes:
        ids: Gathered route IDs (or packed ``(slot, order)``) ``[dp, S, K]``.
        read_routes: Callback reading ``(ids, weights)`` for flat source rows.
        words: Optional packed int32 DMA words ``[dp, K, S]`` for bf16 weights.
        weights: Gathered routing weights ``[dp, S, K]``.
    """

    ids: jax.Array
    read_routes: Callable[[jax.Array], tuple[jax.Array, jax.Array]]
    words: jax.Array | None
    weights: jax.Array


def packed_slots_fit(total_slots: int) -> bool:
    """Return whether ``total_slots`` lies in ``(0, MAX_PACKED_SLOTS]``."""
    return 0 < total_slots <= MAX_PACKED_SLOTS


def validate_copies_per_rank(copies_per_rank: int, local_num_experts: int) -> None:
    """Raise ``ValueError`` unless ``0 <= copies_per_rank < local_num_experts``."""
    if not (0 <= copies_per_rank < local_num_experts):
        msg = (
            f"copies_per_rank ({copies_per_rank}) must lie in [0, {local_num_experts})"
        )
        raise ValueError(msg)
