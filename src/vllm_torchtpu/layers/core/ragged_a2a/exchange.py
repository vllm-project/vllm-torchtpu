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
"""Ragged all-to-all MoE exchange orchestration and fused owner combine."""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.megablox.gmm_v2_mlp import MlpOptions, MlpWeights
from vllm_torchtpu.kernels.megablox.gmm_v2_scatter import (
    SCATTER_CAPACITY_COLLECTIVE_ID,
    SCATTER_FULL_COLLECTIVE_ID,
    OwnerTailInputs,
    ScatterExtraInputs,
    ScatterOptions,
    scatter_rows_supported,
)
from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import (
    REPLICA_PLAN_SHAPE,
    REPLICA_TABLE_ROWS,
    ExchangePlanConfig,
    ExchangePlanGeometry,
    exchange_plan,
    exchange_plan_supported,
    max_packed_slots,
    replica_plan_supported,
)
from vllm_torchtpu.kernels.ragged_a2a.row_copy import (
    ROW_LANES,
    ROW_SUBLANES,
    copy_send_rows,
    copy_send_rows_fits,
    row_copy_supported,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    PlannedScatterInputs,
    PlannedScatterOptions,
    ScatterMoESupportConfig,
    ScatterMoEWeights,
    ScatterRoutePlan,
    fused_moe_func,
    fused_moe_scatter_planned,
    is_fp4_weight,
    scatter_moe_supported,
)
from vllm_torchtpu.layers.core.ragged_a2a.capacity import (
    capacity_overflow,
    exchange_capacity,
    exchange_need,
    member_index,
)
from vllm_torchtpu.layers.core.ragged_a2a.owner_routes import (
    owner_dests,
    owner_order,
    owner_remote_routes,
    owner_routes,
    owner_tp_sum,
    route_plan,
)
from vllm_torchtpu.layers.core.ragged_a2a.slots import (
    gather_routing,
    pack_served_routes,
    primary_slots,
    primary_to_physical_slots,
    serving_slots,
    unpack_served_routes,
)
from vllm_torchtpu.layers.core.ragged_a2a.types import (
    DP_AXIS,
    MAX_RAGGED_A2A_TOPK,
    ROUTE_ORDER_BITS,
    TP_AXIS,
    GatheredRouting,
    OwnerRouteConfig,
    RaggedA2AConfig,
    RaggedA2AInputs,
    RaggedA2AMesh,
    RaggedA2AWeights,
    RoutePlanConfig,
    RoutePlanInputs,
    packed_slots_fit,
    validate_copies_per_rank,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm_torchtpu.kernels.ragged_a2a.exchange_plan import ExchangePlan

logger = init_logger(__name__)

# Packed row stripe width in bytes: ROW_SUBLANES (16) bf16 elements = 32 bytes,
# matching TPU whole-tile packing across ROW_LANES (128) lanes (4 KiB/tile).
_ROW_PACK_BYTES: int = ROW_SUBLANES * jnp.dtype(jnp.bfloat16).itemsize
_HIDDEN_NDIM: int = 2
_WEIGHT_NDIM: int = 3
_REPLICAS_NDIM: int = 2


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


def _tile_rows(arr: jax.Array) -> jax.Array:
    """Reshape ``[R, H]`` into whole-tile rows ``[R, sublanes, H // sublanes]``."""
    rows, hidden = arr.shape
    sublanes = _ROW_PACK_BYTES // arr.dtype.itemsize
    if hidden % (sublanes * ROW_LANES) == 0:
        return arr.reshape(rows, sublanes, hidden // sublanes)
    return arr.reshape(rows, 1, hidden)


def _probe_tpu_vmem_bytes(context: str) -> int | None:
    """Return TPU VMEM capacity in bytes, or ``None`` when no TPU is active."""
    try:
        return int(pltpu.get_tpu_info().vmem_capacity_bytes)
    except ValueError:
        logger.warning_once(
            "%s unavailable (pltpu.get_tpu_info failed); falling back to "
            "host-compatible path.",
            context,
        )
        return None


def _can_copy_send_rows(hidden_states: jax.Array, rows: int) -> bool:
    """Return whether ``copy_send_rows`` supports this dtype, width, and budget."""
    num_tokens, hidden = hidden_states.shape
    if not row_copy_supported(hidden_states.dtype, hidden):
        return False
    budget = _probe_tpu_vmem_bytes("copy_send_rows")
    if budget is None:
        return False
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
        owner_output_mode_enabled=ctx.config.owner_output_mode_enabled,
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
            rows=shared_padded.reshape(total_padded, ROW_SUBLANES, -1),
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
        member_index(ctx.inputs.topk_ids, ep_rank, mesh)[:, :, None] == member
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

    need_in = (member_index(gathered_ids, ep_rank, mesh) == dp_pos).any(axis=2)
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

    need_out = (member_index(cap.send_ids, ep_rank, mesh)[:, :, None] == member).any(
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
        or replicas.shape[0] != REPLICA_TABLE_ROWS
        or replicas.shape[1] <= 0
        or replicas.shape[1] % mesh.ep_size != 0
    ):
        msg = (
            f"replicas must have shape [{REPLICA_TABLE_ROWS}, ep_size * copies], got "
            f"{replicas.shape} for ep_size={mesh.ep_size}"
        )
        raise ValueError(msg)
    num_redundant = replicas.shape[1] // mesh.ep_size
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
    if config.topk > MAX_RAGGED_A2A_TOPK:
        msg = (
            f"expert replicas require topk <= {MAX_RAGGED_A2A_TOPK}, got {config.topk}"
        )
        raise ValueError(msg)
    total_slots = mesh.ep_size * mesh.local_num_experts
    if not packed_slots_fit(total_slots):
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


def _validate_replica_plan_operand(
    replica_plan: jax.Array | None, replicas: jax.Array | None
) -> None:
    """Validate optional ``replica_plan`` pairing, shape, and dtype up front."""
    if replica_plan is None:
        return
    if replicas is None:
        msg = "replica_plan requires replicas"
        raise ValueError(msg)
    if replica_plan.shape != REPLICA_PLAN_SHAPE:
        msg = (
            f"replica_plan must have shape {REPLICA_PLAN_SHAPE}, "
            f"got {replica_plan.shape}"
        )
        raise ValueError(msg)
    if replica_plan.dtype != jnp.int32:
        msg = f"replica_plan requires int32 dtype, got {replica_plan.dtype}"
        raise ValueError(msg)


def _validate_local_args(
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> tuple[jax.Array, int]:
    """Validate local operands and return ``(physical_topk_ids, effective_copies)``."""
    if (
        mesh.dp_size <= 0
        or mesh.tp_size <= 0
        or mesh.local_num_experts <= 0
        or config.topk <= 0
    ):
        msg = (
            "ragged_a2a_moe_local requires positive dp_size, tp_size, "
            f"local_num_experts, and topk; got mesh={mesh}, topk={config.topk}"
        )
        raise ValueError(msg)
    _validate_tensor_shapes(inputs, weights, mesh, config)
    if (weights.w1_scale is None) != (weights.w2_scale is None):
        msg = "ragged_a2a_moe requires both scales or neither"
        raise ValueError(msg)
    if inputs.shared is not None and not config.owner_combine:
        msg = "shared output requires owner_combine=True"
        raise ValueError(msg)
    _validate_replica_plan_operand(inputs.replica_plan, inputs.replicas)
    validate_copies_per_rank(config.copies_per_rank, mesh.local_num_experts)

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
    total_primary = mesh.ep_size * primary_per_rank
    raw_ids = inputs.topk_ids.astype(jnp.int32)
    valid_primary = (raw_ids >= 0) & (raw_ids < total_primary)
    if config.skip_padded_tokens:
        weights_f32 = inputs.topk_weights.astype(jnp.float32)
        valid_primary = valid_primary & jnp.isfinite(weights_f32) & (weights_f32 != 0)
    bounded_primary = jnp.where(valid_primary, raw_ids, jnp.int32(-1))
    physical_ids = primary_to_physical_slots(
        bounded_primary,
        primary_per_rank=primary_per_rank,
        copies_per_rank=effective_copies,
    )
    return physical_ids, effective_copies


def _supports_owner_scatter(
    bounds: tuple[int, int],
    inputs: RaggedA2AInputs,
    weights: RaggedA2AWeights,
    mesh: RaggedA2AMesh,
    config: RaggedA2AConfig,
) -> bool:
    """Return whether fused owner-tail scatter supports this step."""
    if (
        not config.owner_combine
        or weights.w1_scale is None
        or weights.w2_scale is None
        or not config.use_sparse_core
        or config.owner_output_mode_enabled
    ):
        return False
    recv_rows, max_local_routes = bounds
    num_tokens, hidden = inputs.hidden_states.shape
    dtype = inputs.hidden_states.dtype
    if (
        recv_rows <= 0
        or not (0 < max_local_routes <= config.onehot_moe_permute_threshold)
        or not scatter_rows_supported(dtype, hidden)
    ):
        return False
    if _probe_tpu_vmem_bytes("owner_scatter") is None:
        return False
    hidden_spec = jax.ShapeDtypeStruct((recv_rows, hidden), dtype)
    tokens_per_tp = -(-num_tokens // mesh.tp_size)
    has_extra = inputs.shared is not None
    scatter_opts = ScatterOptions(
        num_recv_rows=tokens_per_tp * config.topk,
        num_extra_recv_rows=tokens_per_tp * mesh.tp_size if has_extra else 0,
        axes=(DP_AXIS, TP_AXIS),
        axis_sizes=(mesh.dp_size, mesh.tp_size),
        collective_id=SCATTER_FULL_COLLECTIVE_ID,
        mlp=MlpOptions(
            fuse_act=config.activation,
            down_parts=1,
            maybe_quantize_lhs=not is_fp4_weight(weights.w1),
            rhs_quant_dtype=config.rhs_quant_dtype,
        ),
        tail_topk=config.topk,
        tail_extra_rows_per_token=mesh.tp_size if has_extra else 0,
    )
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
        owner_output_mode_enabled=config.owner_output_mode_enabled,
        scatter_options=scatter_opts,
    )
    supported = scatter_moe_supported(hidden_spec, scatter_weights, support_cfg)
    if not supported:
        logger.warning_once(
            "Owner scatter declined for mesh=%s hidden=%s max_local_routes=%d "
            "(scatter_moe_supported returned False); falling back to "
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
            "or replica_plan_supported is inactive; falling back to static "
            "serving_slots.",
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
        replica_fields
        and phys_inputs.replica_plan is not None
        and use_plan_kernel
        and replica_plan_supported(mesh.ep_size, mesh.local_num_experts)
    )
    _warn_ignored_replicas(
        phys_inputs, mesh, replica_fields=replica_fields, balanced=balanced
    )

    serving: jax.Array | None = None
    routed_ids = physical_ids
    if replica_fields and phys_inputs.replicas is not None:
        if not balanced:
            total_slots = mesh.ep_size * mesh.local_num_experts
            serving = serving_slots(
                physical_ids, phys_inputs.replicas, total_slots=total_slots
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
