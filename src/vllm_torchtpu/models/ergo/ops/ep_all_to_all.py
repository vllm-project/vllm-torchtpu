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
"""All-to-All EP dispatch/combine custom op for ErgoMoE on TPU."""

import functools
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple, NotRequired, TypedDict, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
)
from vllm_torchtpu.kernels import fp8_wire
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    Dimensions,
    InputConfigs,
    TileSizes,
    calculate_tiling,
    get_packing_factor,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ERGO_EP_A2A_OP_NAME = "pallas::ergo_ep_all_to_all"
_PREFIX_FAST_TILE_M = 64
_PREFIX_TILE_M = 128
_PREFIX_LARGE_TILE_M = 512
_PREFIX_LARGE_MIN_ROWS = 4096
_PREFIX_LARGE_MIN_T_SHARD = 64
# Below this capacity (e.g. T=16 where m=512), lax.switch over (64, 128, full)
# avoids lax.fori_loop overhead while halving active tile work at c=1..16.
_PREFIX_MIN_ROWS = 512
# Tiered bucket policy for quantized GMM on TPU:
# - m <= 1024 (T<=32 on EP32): static tm=64 (at HBM SOL, zero reload risk).
# - 1024 < m <= 4096 (T=64/128): per-layer lax.cond(max(group_sizes) <= 64,
#   tm=64, tm=128) so unskewed layers get spill-free tm=64 while hot-expert
#   layers keep 128-row headroom without multi-tile weight reloads.
# - m > 4096 (prefill) or BF16: keep default calculate_tiling (tm=256).
_SMALL_GMM_MAX_ROWS = 1024
_MID_GMM_MAX_ROWS = 4096
# XLA:TPU ragged_all_to_all splits trailing dim > 4096 into (2, hidden // 2) with
# T(2,128). Convert dispatch (M, 2, hidden // 2) -> (M, hidden) and combine norm
# (M, hidden) -> (M, 2, hidden // 2) only over active prefix tiles (64 rows at
# m <= _PREFIX_MIN_ROWS, 128 rows above) so XLA skips full-capacity copies.
_RAGGED_A2A_CHUNK_COLS = 4096
# Keep dispatch/combine gathers at <=16 MiB (1024 x 8192 x 2 B) so XLA keeps
# them on TC/VPU instead of contending on SparseCore alongside ragged_all_to_all.
_GATHER_CHUNK_ROWS = 1024
# Dynamic receive capacity tiers selected from global max_recv for large
# buckets (full_cap > _MID_GMM_MAX_ROWS), avoiding 1 GiB+ HBM transfers when
# live rows per core are small (e.g. steady-state single-prompt prefill).
_RECV_CAPACITY_TIERS = (512, 1024, 4096, 8192)
_RECV_CAPACITY_TIERS_WITH_2048 = (512, 1024, 2048, 4096, 8192)
_DP_INTERLEAVE_MIN_T_SHARD = 32
_EXPERT_SPLIT2_MIN_T_SHARD = 64
_DYN_REPLICA_MIN_T_SHARD = 128
_DYN_REPLICA_MIN_T_SHARD_64 = 64
_DYN_REPLICA_ITERS = 8
_DYN_REPLICA_DAMP = 0.8
_BF16_EXACT_MAX_EXPERTS = 256
_COMBINE_T_CHUNK = 128
_COMBINE_T_CHUNK_LARGE = 256
_COMBINE_R_TILE = 1024
_COMBINE_R_TILE_FAST = 2048
_COMBINE_C_TILE_LARGE = 512
_COMBINE_C_TILE_SMALL = 128
_COMBINE_C_TILE_FAST_CANDIDATES = (2048, 1536, 1024, 512, 256, 128)
_COMBINE_VMEM_FRACTION = 0.8
_OUTPUT_NORM_TILE_M = 128
_OUTPUT_NORM_MAX_EXPERTS = 32
_OUTPUT_NORM_VMEM_FRACTION = 0.8
_DISPATCH_GATHER_R_TILE = 128
_DISPATCH_GATHER_MAX_T_SHARD = 256
_DISPATCH_GATHER_VMEM_FRACTION = 0.8
_RETILE_LARGE_TILE_M = 256
_RETILE_VMEM_FRACTION = 0.8
_FP8_WIRE_LANE_ALIGN = 128
# Minimum row tile for the int32 FP8 wire kernels (retile+dequant, fused output
# norm, combine-reduce) and the row padding of the combine buffer when it fits
# one tile. A tiling choice (a multiple of the 8-row int32 sublane tile), not a
# uint8 DMA requirement: the wire is int32 end to end.
_FP8_WIRE_MIN_ROW_TILE = 32
_OPS: dict[tuple[Any, ...], Callable[..., torch.Tensor]] = {}
_RANK_BUFFERS: dict[tuple[int, str], torch.Tensor] = {}


def _ep_to_mesh_indices(
    ep_size: int,
    mesh_rank_order: tuple[int, ...] | None,
) -> list[int]:
    """Return inverse map ``ep_rank -> mesh_idx`` for ``mesh_rank_order``."""
    order = tuple(range(ep_size)) if mesh_rank_order is None else tuple(mesh_rank_order)
    if tuple(sorted(order)) != tuple(range(ep_size)):
        raise ValueError(f"EP rank order must permute range({ep_size}); got {order}")
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = mesh_idx
    return ep_to_mesh


def build_dp_peer_groups(
    ep_size: int,
    dp_size: int,
    mesh_rank_order: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], ...]:
    """Return mesh-index peer groups pairing matching TP ranks across DP."""
    if dp_size <= 1 or ep_size <= 0 or ep_size % dp_size != 0:
        raise ValueError(
            f"dp_size ({dp_size}) must be > 1 and divide ep_size ({ep_size})"
        )
    tp_size = ep_size // dp_size
    ep_to_mesh = _ep_to_mesh_indices(ep_size, mesh_rank_order)
    return tuple(
        tuple(ep_to_mesh[dp * tp_size + tp] for dp in range(dp_size))
        for tp in range(tp_size)
    )


def build_tp_peer_groups(
    ep_size: int,
    dp_size: int,
    mesh_rank_order: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], ...]:
    """Return mesh-index peer groups ordered by ``tp_rank`` per DP replica."""
    if dp_size <= 0 or ep_size <= 0 or ep_size % dp_size != 0:
        raise ValueError(
            f"dp_size ({dp_size}) must be > 0 and divide ep_size ({ep_size})"
        )
    tp_size = ep_size // dp_size
    if tp_size <= 1:
        raise ValueError(
            f"tp_size ({tp_size}) must be > 1 (ep={ep_size}, dp={dp_size})"
        )
    ep_to_mesh = _ep_to_mesh_indices(ep_size, mesh_rank_order)
    return tuple(
        tuple(ep_to_mesh[dp * tp_size + tp] for tp in range(tp_size))
        for dp in range(dp_size)
    )


def _resolve_tp_peer_groups(
    *,
    ep_size: int,
    dp_groups: tuple[tuple[int, ...], ...] | None,
    tp_groups: tuple[tuple[int, ...], ...] | None,
) -> tuple[tuple[int, ...], ...] | None:
    """Resolve explicit TP ``psum_scatter`` peer groups when ``tp_size > 1``."""
    if tp_groups is not None:
        return tp_groups if (tp_groups and len(tp_groups[0]) > 1) else None
    if dp_groups is not None:
        if len(dp_groups) <= 1:
            return None
        return tuple(
            tuple(dp_groups[tp][dp] for tp in range(len(dp_groups)))
            for dp in range(len(dp_groups[0]))
        )
    if ep_size > 1:
        return (tuple(range(ep_size)),)
    return None


def _dp_all_to_all(
    arr: jax.Array,
    *,
    axis_name: str,
    dp_groups: tuple[tuple[int, ...], ...],
) -> jax.Array:
    """Self-inverse DP-axis ``all_to_all`` interleaving tokens across peers."""
    return lax.all_to_all(
        arr,
        axis_name=axis_name,
        split_axis=0,
        concat_axis=0,
        axis_index_groups=dp_groups,
        tiled=True,
    )


def _is_fp8_halves_wire(x: jax.Array) -> bool:
    """Whether ``x`` is the int32 FP8 halves wire ``(M, 2, cols // 8 + 128)``."""
    return x.dtype == jnp.int32 and x.ndim == 3 and x.shape[1] == 2


def _dp_interleave_inputs(
    x_shard: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    *,
    axis_name: str,
    dp_groups: tuple[tuple[int, ...], ...],
    num_experts: int,
    topk_weights_float32: bool,
    fp8_dp: bool = False,
    keep_packed_halves: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Interleave ``(x_shard, topk_weights, topk_ids)`` across DP peers.

    With ``fp8_dp`` and ``keep_packed_halves`` the returned ``x_shard`` stays in
    the int32 FP8 halves wire ``(M, 2, cols // 8 + 128)`` when the dtype and width
    allow it, and is BF16 otherwise; use ``_is_fp8_halves_wire`` on the result
    rather than assuming from the flags.

    When ``num_experts <= 256``, every valid id in ``[0, num_experts)`` and the
    normalized sentinel ``-1`` are exact and finite in ``bfloat16``, avoiding
    XLA's slow ``s32`` collective path and packing ``(topk_weights, topk_ids)``
    into one ``bf16`` collective whenever ``topk_weights`` uses activation dtype.
    """
    orig_dtype = x_shard.dtype
    dp_col_align = (8 if keep_packed_halves else 4) * _FP8_WIRE_LANE_ALIGN
    if (
        fp8_dp
        and orig_dtype == jnp.bfloat16
        and x_shard.ndim == 2
        and x_shard.shape[-1] % dp_col_align == 0
    ):
        if keep_packed_halves:
            x_packed = fp8_wire.b32_pack_s32_halves(
                x_shard, lane_align=_FP8_WIRE_LANE_ALIGN
            )
            x_shard = _dp_all_to_all(x_packed, axis_name=axis_name, dp_groups=dp_groups)
        else:
            x_packed = fp8_wire.b32_pack_s32_2d(
                x_shard, lane_align=_FP8_WIRE_LANE_ALIGN
            )
            x_packed = _dp_all_to_all(
                x_packed, axis_name=axis_name, dp_groups=dp_groups
            )
            x_shard = fp8_wire.b32_unpack_s32_2d(
                x_packed, lane_align=_FP8_WIRE_LANE_ALIGN, out_dtype=orig_dtype
            )
    else:
        x_shard = _dp_all_to_all(x_shard, axis_name=axis_name, dp_groups=dp_groups)
    if num_experts <= _BF16_EXACT_MAX_EXPERTS:
        valid_ids = (topk_ids >= 0) & (topk_ids < num_experts)
        safe_ids = jnp.where(valid_ids, topk_ids, -1)
        if not topk_weights_float32 and orig_dtype == jnp.bfloat16:
            packed_meta = jnp.concatenate(
                [topk_weights.astype(jnp.bfloat16), safe_ids.astype(jnp.bfloat16)],
                axis=-1,
            )
            packed_meta = _dp_all_to_all(
                packed_meta, axis_name=axis_name, dp_groups=dp_groups
            )
            tw_bf16, ti_bf16 = jnp.split(packed_meta, 2, axis=-1)
            return (
                x_shard,
                tw_bf16.astype(topk_weights.dtype),
                ti_bf16.astype(jnp.int32),
            )
        topk_weights = _dp_all_to_all(
            topk_weights, axis_name=axis_name, dp_groups=dp_groups
        )
        ti_bf16 = _dp_all_to_all(
            safe_ids.astype(jnp.bfloat16), axis_name=axis_name, dp_groups=dp_groups
        )
        return x_shard, topk_weights, ti_bf16.astype(jnp.int32)

    topk_weights = _dp_all_to_all(
        topk_weights, axis_name=axis_name, dp_groups=dp_groups
    )
    topk_ids = _dp_all_to_all(topk_ids, axis_name=axis_name, dp_groups=dp_groups)
    return x_shard, topk_weights, topk_ids


def _resolve_dp_world_size() -> int:
    try:
        from vllm.distributed.parallel_state import get_dp_group

        dp_group = get_dp_group()
        return int(dp_group.world_size) if dp_group is not None else 1
    except (AssertionError, AttributeError, ImportError, RuntimeError):
        return 1


def build_expert_to_slot_map(
    ep_size: int,
    num_experts: int,
    mesh_rank_order: tuple[int, ...] | None,
    logical_expert_to_slot: Sequence[int] | None = None,
    *,
    num_slots: int | None = None,
) -> tuple[int, ...]:
    """Map global expert id ``g`` to ``mesh_idx * e_local + local_e``.

    When ``ep_mesh`` is ordered by ascending TPU device id, mesh position ``m``
    holds the experts of EP rank ``mesh_rank_order[m]``. When
    ``logical_expert_to_slot`` is provided, ``g`` first maps to logical slot
    ``s = logical_expert_to_slot[g]`` (with rank ``s // e_local`` and local
    slot ``s % e_local``), then composes with ``mesh_rank_order``.
    """
    effective_slots = num_experts if num_slots is None else num_slots
    if (
        ep_size <= 0
        or num_experts <= 0
        or effective_slots < num_experts
        or effective_slots % ep_size != 0
    ):
        raise ValueError(
            f"num_slots ({effective_slots}) must be >= num_experts ({num_experts}) "
            f"and divisible by ep_size ({ep_size})"
        )
    e_local = effective_slots // ep_size
    order = tuple(range(ep_size)) if mesh_rank_order is None else tuple(mesh_rank_order)
    if tuple(sorted(order)) != tuple(range(ep_size)):
        raise ValueError(f"EP rank order must permute range({ep_size}); got {order}")
    if logical_expert_to_slot is None:
        if effective_slots != num_experts:
            raise ValueError(
                "num_slots != num_experts requires explicit logical_expert_to_slot"
            )
        logical_slots = tuple(range(num_experts))
    else:
        logical_slots = tuple(int(s) for s in logical_expert_to_slot)
        if len(logical_slots) != num_experts:
            raise ValueError(
                f"logical_expert_to_slot length ({len(logical_slots)}) "
                f"must equal {num_experts}"
            )
        if num_slots is None:
            if sorted(logical_slots) != list(range(num_experts)):
                raise ValueError(
                    f"logical_expert_to_slot must permute range({num_experts})"
                )
        elif any(not (0 <= s < effective_slots) for s in logical_slots):
            raise ValueError(
                f"logical_expert_to_slot entries must be in [0, {effective_slots})"
            )
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = mesh_idx
    return tuple(
        ep_to_mesh[s // e_local] * e_local + (s % e_local) for s in logical_slots
    )


def _compute_global_expert_counts(
    topk_ids: jax.Array,
    *,
    num_experts: int,
    axis_name: str,
    ep_size: int | None = None,
    me: jax.Array | None = None,
) -> jax.Array:
    """Gather local valid expert counts via async SC ``ragged_all_to_all`` and sum."""
    flat_ids = topk_ids.reshape(-1)
    valid = (flat_ids >= 0) & (flat_ids < num_experts)
    safe_ids = jnp.where(valid, flat_ids, num_experts)
    local_ec = (
        safe_ids[:, None] == jnp.arange(num_experts, dtype=jnp.int32)[None, :]
    ).sum(axis=0, dtype=jnp.int32)
    if ep_size is None:
        return lax.psum(local_ec, axis_name=axis_name)
    # Use 2D ragged_all_to_all (mirroring all_counts) so global_ec runs on async
    # SparseCore and overlaps AG/DP all_to_all instead of stalling on sync psum.
    rank_idx = lax.axis_index(axis_name) if me is None else me
    ones = jnp.ones((ep_size,), dtype=jnp.int32)
    all_ec = lax.ragged_all_to_all(
        local_ec[None, :],
        jnp.empty((ep_size, num_experts), dtype=jnp.int32),
        jnp.zeros((ep_size,), dtype=jnp.int32),
        ones,
        jnp.full((ep_size,), rank_idx, dtype=jnp.int32),
        ones,
        axis_name=axis_name,
    )
    return all_ec.sum(axis=0, dtype=jnp.int32)


def _select_dynamic_replica_slots(
    clipped_ids: jax.Array,
    slot_map: jax.Array,
    global_ec: jax.Array,
    *,
    ep_size: int,
    e_local: int,
    num_experts: int,
    me: jax.Array,
    balance_es2_phases: bool,
    n_iters: int = _DYN_REPLICA_ITERS,
) -> jax.Array:
    """Route each entry in ``clipped_ids`` to a load-balanced replica slot."""
    num_copies = slot_map.shape[0]
    rank_grid = slot_map // e_local
    if balance_es2_phases:
        local_s = slot_map % e_local
        phase_grid = (local_s ^ (local_s >> 1)) & 1
        bucket_grid = rank_grid * 2 + phase_grid
        num_buckets = ep_size * 2
    else:
        bucket_grid = rank_grid
        num_buckets = ep_size

    # Binary unique mask M[e, b] so repeated blind-fallback entries in slot_map
    # do not double-count load in multiplicative-weight updates. Reusing
    # bucket_oh for probs avoids SparseCore gather offload that stalls AG/a2a.
    bucket_oh = jax.nn.one_hot(bucket_grid, num_buckets, dtype=jnp.float32)
    mask = jnp.minimum(bucket_oh.sum(axis=0), 1.0)
    dup_cnt = (
        (slot_map[:, None, :] == slot_map[None, :, :]).sum(axis=0).astype(jnp.float32)
    )

    w = mask / jnp.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    ec = global_ec.astype(jnp.float32)
    # Row-normalized w keeps sum(ec @ w) == sum(ec) invariant across iterations,
    # eliminating a scalar reduction inside every unrolled iteration.
    mean_h = ec.sum() / float(num_buckets)
    has_tokens = mean_h > 0.0
    safe_mean_h = jnp.maximum(mean_h, 1.0)
    for _ in range(n_iters):
        h = ec @ w
        scale = jnp.power(safe_mean_h / jnp.maximum(h, 1.0), _DYN_REPLICA_DAMP)
        w = w * jnp.where(has_tokens, scale, 1.0)[None, :]
        w = w / jnp.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    probs = jnp.einsum("ceb,eb->ce", bucket_oh, w) / dup_cnt
    probs = probs / jnp.maximum(probs.sum(axis=0, keepdims=True), 1e-12)
    cdf_inner = jnp.cumsum(probs, axis=0)[:-1]

    # Deterministic per-(rank, route) quasi-random U in (0, 1) over 4096 bins.
    n_routes = clipped_ids.shape[0]
    route_idx = jnp.arange(n_routes, dtype=jnp.uint32)
    h_val = (route_idx * jnp.uint32(0x9E3779B1)) ^ (
        me.astype(jnp.uint32) * jnp.uint32(0x85EBCA6B)
    )
    h_val = h_val ^ (h_val >> jnp.uint32(16))
    h_val = h_val * jnp.uint32(0x7FEB352D)
    h_val = h_val ^ (h_val >> jnp.uint32(15))
    u = (((h_val & jnp.uint32(0xFFF)).astype(jnp.float32)) + 0.5) * (1.0 / 4096.0)

    # Share a single one-hot projection for both CDF lookup and slot selection so
    # XLA keeps routing on TC/VPU without HBM/SC gather stalls before AG.
    id_oh = jax.nn.one_hot(clipped_ids, num_experts, dtype=jnp.float32)
    cdf_tok = id_oh @ cdf_inner.T
    copy_idx = (cdf_tok <= u[:, None]).sum(axis=1, dtype=jnp.int32)
    slot_tok = jnp.matmul(
        id_oh,
        slot_map.T.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ).astype(jnp.int32)
    return (slot_tok * jax.nn.one_hot(copy_idx, num_copies, dtype=jnp.int32)).sum(
        axis=1
    )


def _resolve_route_slots(
    topk_ids: jax.Array,
    slot_map: jax.Array,
    *,
    ep_size: int,
    num_experts: int,
    effective_slots: int,
    topk: int,
    me: jax.Array,
    axis_name: str,
    dyn_replica: bool = False,
    dyn_replica_min_t_shard: int | None = None,
    global_ec: jax.Array | None = None,
    balance_es2_phases: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map local ``topk_ids`` routes to logical slots and compute per-slot counts."""
    t_shard = topk_ids.shape[0]
    flat_ids = topk_ids.reshape(-1)
    n_routes = flat_ids.shape[0]
    valid_flat = (flat_ids >= 0) & (flat_ids < num_experts)
    clipped_ids = jnp.clip(flat_ids, 0, num_experts - 1)
    has_replicas = slot_map.ndim == 2 and slot_map.shape[0] > 1
    dr_min_t = (
        _DYN_REPLICA_MIN_T_SHARD
        if dyn_replica_min_t_shard is None
        else int(dyn_replica_min_t_shard)
    )
    if dyn_replica and has_replicas:
        if t_shard >= dr_min_t:
            ec = (
                _compute_global_expert_counts(
                    topk_ids,
                    num_experts=num_experts,
                    axis_name=axis_name,
                    ep_size=ep_size,
                    me=me,
                )
                if global_ec is None
                else global_ec
            )
            chosen = _select_dynamic_replica_slots(
                clipped_ids,
                slot_map,
                ec,
                ep_size=ep_size,
                e_local=effective_slots // ep_size,
                num_experts=num_experts,
                me=me,
                balance_es2_phases=balance_es2_phases,
            )
            flat_slots = jnp.where(valid_flat, chosen, effective_slots)
        else:
            # Small buckets (e.g. decode) use copy0 only so extra slots stay empty.
            flat_slots = jnp.where(
                valid_flat, slot_map[0, clipped_ids], effective_slots
            )
    elif has_replicas:
        num_copies = slot_map.shape[0]
        route_idx = jnp.arange(n_routes, dtype=jnp.int32)
        parity = (
            ((route_idx // topk) + (route_idx % topk)) & 1
            if num_copies == 2
            else ((route_idx // topk) + (route_idx % topk)) % num_copies
        )
        flat_slots = jnp.where(
            valid_flat, slot_map[parity, clipped_ids], effective_slots
        )
    else:
        slot_1d = slot_map.reshape((num_experts,))
        flat_slots = jnp.where(valid_flat, slot_1d[clipped_ids], effective_slots)
    slot_counts = (
        flat_slots[:, None] == jnp.arange(effective_slots, dtype=jnp.int32)[None, :]
    ).sum(axis=0, dtype=jnp.int32)
    return flat_slots, valid_flat, slot_counts


def compute_a2a_routing_tables(
    topk_ids: jax.Array,
    slot_map: jax.Array,
    ep_size: int,
    num_experts: int,
    axis_name: str,
    *,
    num_slots: int | None = None,
    topk: int | None = None,
    me: jax.Array | None = None,
    dyn_replica: bool = False,
    dyn_replica_min_t_shard: int | None = None,
    global_ec: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort local routes by destination slot and gather global send/recv tables."""
    effective_slots = num_experts if num_slots is None else num_slots
    n_routes = topk_ids.size
    k_eff = topk_ids.shape[1] if topk is None else topk
    rank_idx = lax.axis_index(axis_name) if me is None else me
    flat_slots, valid_flat, slot_counts = _resolve_route_slots(
        topk_ids,
        slot_map,
        ep_size=ep_size,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=k_eff,
        me=rank_idx,
        axis_name=axis_name,
        dyn_replica=dyn_replica,
        dyn_replica_min_t_shard=dyn_replica_min_t_shard,
        global_ec=global_ec,
        balance_es2_phases=False,
    )

    # Use 2D ragged_all_to_all instead of all_gather so ep_counts always lowers
    # to async SparseCore comms (unaffected by the SC all_gather offload floor),
    # letting XLA LHS overlap argsort/gather/send_buf with the collective wait.
    ones = jnp.ones((ep_size,), dtype=jnp.int32)
    all_counts = lax.ragged_all_to_all(
        slot_counts[None, :],
        jnp.empty((ep_size, effective_slots), dtype=jnp.int32),
        jnp.zeros((ep_size,), dtype=jnp.int32),
        ones,
        jnp.full((ep_size,), rank_idx, dtype=jnp.int32),
        ones,
        axis_name=axis_name,
    )

    perm = jnp.argsort(flat_slots, stable=True)
    inv_perm = jnp.empty_like(perm).at[perm].set(jnp.arange(n_routes, dtype=jnp.int32))
    all_send_offsets = jnp.cumsum(all_counts, axis=1, dtype=jnp.int32) - all_counts

    e_local = effective_slots // ep_size
    counts_by_dst_e_src = jnp.transpose(
        all_counts.reshape((ep_size, ep_size, e_local)), (1, 2, 0)
    )
    flat_dst = counts_by_dst_e_src.reshape((ep_size, e_local * ep_size))
    dst_offsets_by_dst_e_src = (
        jnp.cumsum(flat_dst, axis=1, dtype=jnp.int32) - flat_dst
    ).reshape((ep_size, e_local, ep_size))

    return (
        perm,
        inv_perm,
        valid_flat.reshape(topk_ids.shape),
        all_counts,
        all_send_offsets,
        dst_offsets_by_dst_e_src,
    )


def _retile_tile_step(
    tile_idx: jax.Array,
    dst: jax.Array,
    *,
    src: jax.Array,
    cols: int,
    tile_m: int = _PREFIX_TILE_M,
) -> jax.Array:
    start = tile_idx * tile_m
    tile = lax.dynamic_slice(src, (start, 0, 0), (tile_m, 2, cols // 2))
    return lax.dynamic_update_slice(dst, tile.reshape((tile_m, cols)), (start, 0))


def _retile_full(recv_buf: jax.Array, *, cols: int) -> jax.Array:
    return recv_buf.reshape((recv_buf.shape[0], cols))


def _select_large_prefix_tile_m(m: int, *, use_large_prefix_tile: bool = True) -> int:
    if (
        use_large_prefix_tile
        and m >= _PREFIX_LARGE_MIN_ROWS
        and m % _PREFIX_LARGE_TILE_M == 0
    ):
        return _PREFIX_LARGE_TILE_M
    return _PREFIX_TILE_M


def _can_use_pallas_retile_dispatch(recv_buf: jax.Array, *, tile_m: int) -> bool:
    """Return whether 3D->2D dispatch retile fits the VMEM Pallas kernel."""
    if recv_buf.ndim != 3 or recv_buf.shape[1] != 2:
        return False
    m, _, half_cols = recv_buf.shape
    return (
        recv_buf.dtype == jnp.bfloat16
        and m >= tile_m
        and m % tile_m == 0
        and half_cols % 128 == 0
    )


def _retile_dispatch_kernel(
    in_ref: Any,
    out_ref: Any,
    *,
    tile_m: int,
    cols: int,
) -> None:
    """Reshape ``(tile_m, 2, cols // 2)`` -> ``(tile_m, cols)`` inside VMEM."""
    out_ref[...] = in_ref[...].reshape((tile_m, cols))


def _run_pallas_retile_dispatch(
    recv_buf: jax.Array,
    valid_count: jax.Array,
    *,
    tile_m: int,
) -> jax.Array:
    """Run pipelined VMEM Pallas retile over active ``[0:valid_count)`` prefix tiles."""
    m, two, half_cols = recv_buf.shape
    cols = two * half_cols
    num_tiles = pl.cdiv(valid_count, tile_m)
    tpu_info = _try_get_tpu_info()
    interpret = tpu_info is None
    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(tpu_info.vmem_capacity_bytes * _RETILE_VMEM_FRACTION),
        )
    )
    return pl.pallas_call(
        functools.partial(_retile_dispatch_kernel, tile_m=tile_m, cols=cols),
        out_shape=jax.ShapeDtypeStruct((m, cols), recv_buf.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_tiles,),
            in_specs=[pl.BlockSpec((tile_m, 2, half_cols), lambda i: (i, 0, 0))],
            out_specs=pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(recv_buf)


def _can_use_pallas_retile_dequant_dispatch_s32(
    recv_buf: jax.Array, *, tile_m: int
) -> bool:
    """Return whether FP8/s32 3D->2D dispatch retile+dequant fits Pallas."""
    if recv_buf.ndim != 3 or recv_buf.shape[1] != 2:
        return False
    m, _, packed_plus_scale = recv_buf.shape
    packed_cols = packed_plus_scale - _FP8_WIRE_LANE_ALIGN
    return (
        recv_buf.dtype == jnp.int32
        and tile_m >= _FP8_WIRE_MIN_ROW_TILE
        and m >= tile_m
        and m % tile_m == 0
        and packed_cols >= 128
        and packed_cols % 128 == 0
    )


def _retile_dequant_dispatch_s32_kernel(
    in_ref: Any,
    out_ref: Any,
    *,
    tile_m: int,
    packed_cols: int,
    out_dtype: jnp.dtype,
) -> None:
    """Fused VMEM FP8 unpack + 3D->2D retile of the int32 block-32 wire.

    ``(tile_m, 2, q + 128) int32 -> (tile_m, 8 * q) out_dtype``; each half carries
    128 per-lane f32 scales in its trailing 128 lanes.
    """
    half_cols = packed_cols * 4
    chunk = 256 if packed_cols % 256 == 0 else 128
    n_sc = chunk // _FP8_WIRE_LANE_ALIGN
    for h in range(2):
        s_s32 = in_ref[:, h, pl.ds(packed_cols, _FP8_WIRE_LANE_ALIGN)]
        s_f32 = lax.bitcast_convert_type(s_s32, jnp.float32)
        scale = jnp.concatenate([s_f32] * n_sc, axis=1) if n_sc > 1 else s_f32
        h_base = h * half_cols
        for c in range(0, packed_cols, chunk):
            q0, q1, q2, q3 = fp8_wire.unpack_fp8_quad_s32(in_ref[:, h, pl.ds(c, chunk)])
            out_ref[:, pl.ds(h_base + 0 * packed_cols + c, chunk)] = (
                q0.astype(jnp.float32) * scale
            ).astype(out_dtype)
            out_ref[:, pl.ds(h_base + 1 * packed_cols + c, chunk)] = (
                q1.astype(jnp.float32) * scale
            ).astype(out_dtype)
            out_ref[:, pl.ds(h_base + 2 * packed_cols + c, chunk)] = (
                q2.astype(jnp.float32) * scale
            ).astype(out_dtype)
            out_ref[:, pl.ds(h_base + 3 * packed_cols + c, chunk)] = (
                q3.astype(jnp.float32) * scale
            ).astype(out_dtype)


def _run_pallas_retile_dequant_dispatch_s32(
    recv_buf: jax.Array,
    valid_count: jax.Array,
    *,
    tile_m: int,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Run the pipelined int32 retile+dequant over active ``[0:valid_count)`` tiles."""
    m, _, packed_plus_scale = recv_buf.shape
    packed_cols = packed_plus_scale - _FP8_WIRE_LANE_ALIGN
    cols = packed_cols * 8
    num_tiles = pl.cdiv(valid_count, tile_m)
    tpu_info = _try_get_tpu_info()
    interpret = tpu_info is None
    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(tpu_info.vmem_capacity_bytes * _RETILE_VMEM_FRACTION),
        )
    )
    return pl.pallas_call(
        functools.partial(
            _retile_dequant_dispatch_s32_kernel,
            tile_m=tile_m,
            packed_cols=packed_cols,
            out_dtype=out_dtype,
        ),
        out_shape=jax.ShapeDtypeStruct((m, cols), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tile_m, 2, packed_plus_scale), lambda i: (i, 0, 0))
            ],
            out_specs=pl.BlockSpec((tile_m, cols), lambda i: (i, 0)),
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(recv_buf)


@functools.partial(
    jax.jit,
    static_argnames=("use_large_prefix_tile", "fuse_retile_prefix", "out_dtype"),
)
def _retile_dispatch_prefix(
    recv_buf: jax.Array,
    valid_count: jax.Array,
    *,
    use_large_prefix_tile: bool = True,
    fuse_retile_prefix: bool = False,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Convert 3D dispatch ``(m, 2, cols // 2)`` or int32 FP8 wire to ``(m, cols)``."""
    if recv_buf.dtype == jnp.int32:
        m = recv_buf.shape[0]
        pallas_tile_m = (
            _PREFIX_FAST_TILE_M
            if m <= _PREFIX_MIN_ROWS
            else (
                _RETILE_LARGE_TILE_M
                if use_large_prefix_tile and m >= _PREFIX_LARGE_MIN_ROWS
                else _PREFIX_TILE_M
            )
        )
        if _can_use_pallas_retile_dequant_dispatch_s32(recv_buf, tile_m=pallas_tile_m):
            return _run_pallas_retile_dequant_dispatch_s32(
                recv_buf, valid_count, tile_m=pallas_tile_m, out_dtype=out_dtype
            )
        return fp8_wire.b32_unpack_s32_halves(
            recv_buf, lane_align=_FP8_WIRE_LANE_ALIGN, out_dtype=out_dtype
        )
    if recv_buf.ndim == 2:
        return recv_buf
    m = recv_buf.shape[0]
    cols = recv_buf.shape[1] * recv_buf.shape[2]
    if fuse_retile_prefix:
        pallas_tile_m = (
            _PREFIX_FAST_TILE_M
            if m <= _PREFIX_MIN_ROWS
            else (
                _RETILE_LARGE_TILE_M
                if use_large_prefix_tile and m >= _PREFIX_LARGE_MIN_ROWS
                else _PREFIX_TILE_M
            )
        )
        if _can_use_pallas_retile_dispatch(recv_buf, tile_m=pallas_tile_m):
            return _run_pallas_retile_dispatch(
                recv_buf, valid_count, tile_m=pallas_tile_m
            )
    tile_m = (
        _PREFIX_FAST_TILE_M
        if m <= _PREFIX_MIN_ROWS
        else _select_large_prefix_tile_m(m, use_large_prefix_tile=use_large_prefix_tile)
    )
    if m <= _PREFIX_TILE_M or m % tile_m != 0:
        return _retile_full(recv_buf, cols=cols)
    num_tiles = (valid_count + (tile_m - 1)) // tile_m
    dst = jnp.empty((m, cols), dtype=recv_buf.dtype)
    return lax.fori_loop(
        0,
        num_tiles,
        functools.partial(_retile_tile_step, src=recv_buf, cols=cols, tile_m=tile_m),
        dst,
    )


def _small_batch_branch_idx(valid_count: jax.Array) -> jax.Array:
    """Map ``valid_count`` at ``m <= _PREFIX_MIN_ROWS`` to 64 / 128 / full branch."""
    return jnp.where(
        valid_count <= _PREFIX_FAST_TILE_M,
        jnp.int32(0),
        jnp.where(valid_count <= _PREFIX_TILE_M, jnp.int32(1), jnp.int32(2)),
    )


def _relu2_tile_step(
    tile_idx: jax.Array, buf: jax.Array, *, cols: int, tile_m: int = _PREFIX_TILE_M
) -> jax.Array:
    start = tile_idx * tile_m
    tile = lax.dynamic_slice(buf, (start, 0), (tile_m, cols))
    act = jnp.square(jax.nn.relu(tile.astype(jnp.float32))).astype(buf.dtype)
    return lax.dynamic_update_slice(buf, act, (start, 0))


def _relu2_full(x: jax.Array) -> jax.Array:
    return jnp.square(jax.nn.relu(x.astype(jnp.float32))).astype(x.dtype)


def _relu2_single_tile(x: jax.Array, *, cols: int, tile_m: int) -> jax.Array:
    return _relu2_tile_step(jnp.int32(0), x, cols=cols, tile_m=tile_m)


@functools.partial(jax.jit, static_argnames=("use_large_prefix_tile",))
def _apply_relu2_prefix(
    x: jax.Array,
    valid_count: jax.Array,
    *,
    use_large_prefix_tile: bool = True,
) -> jax.Array:
    """Apply ``relu(x) ** 2`` only over the valid ``[0:valid_count)`` prefix."""
    m, cols = x.shape
    if m <= _PREFIX_MIN_ROWS:
        if m <= _PREFIX_TILE_M or m % _PREFIX_TILE_M != 0:
            return _relu2_full(x)
        return lax.switch(
            _small_batch_branch_idx(valid_count),
            [
                functools.partial(
                    _relu2_single_tile, cols=cols, tile_m=_PREFIX_FAST_TILE_M
                ),
                functools.partial(_relu2_single_tile, cols=cols, tile_m=_PREFIX_TILE_M),
                _relu2_full,
            ],
            x,
        )
    tile_m = _select_large_prefix_tile_m(m, use_large_prefix_tile=use_large_prefix_tile)
    if m % tile_m != 0:
        return _relu2_full(x)
    num_tiles = (valid_count + (tile_m - 1)) // tile_m
    return lax.fori_loop(
        0, num_tiles, functools.partial(_relu2_tile_step, cols=cols, tile_m=tile_m), x
    )


def _norm_prefix_rows(
    rows: jax.Array,
    row_offset: jax.Array | int,
    valid_count: jax.Array,
    ends: jax.Array | None,
    expert_output_scale: jax.Array,
    e_local: int,
    *,
    eps: float,
    out_dtype: jnp.dtype,
) -> jax.Array:
    row_idx = row_offset + jnp.arange(rows.shape[0], dtype=jnp.int32)
    is_valid = row_idx < valid_count
    rows_f32 = jnp.where(is_valid[:, None], rows, 0).astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(jnp.square(rows_f32), axis=-1, keepdims=True) + eps)
    if e_local == 1:
        scales = expert_output_scale[0][None, :].astype(jnp.float32)
    else:
        assert ends is not None
        local_exp = jnp.minimum(
            (row_idx[:, None] >= ends[None, :]).sum(axis=1), e_local - 1
        )
        scales = expert_output_scale[local_exp].astype(jnp.float32)
    return (rows_f32 * inv_rms * scales).astype(out_dtype)


def _norm_tile_step(
    tile_idx: jax.Array,
    dst_buf: jax.Array,
    *,
    src: jax.Array,
    valid_count: jax.Array,
    ends: jax.Array | None,
    expert_output_scale: jax.Array,
    e_local: int,
    scale_hidden: int,
    eps: float,
    out_dtype: jnp.dtype,
    tile_m: int = _PREFIX_TILE_M,
) -> jax.Array:
    start = tile_idx * tile_m
    tile = lax.dynamic_slice(src, (start, 0), (tile_m, scale_hidden))
    normed_tile = _norm_prefix_rows(
        tile,
        start,
        valid_count,
        ends,
        expert_output_scale,
        e_local,
        eps=eps,
        out_dtype=out_dtype,
    )
    if dst_buf.ndim == 3:
        split_tile = normed_tile.reshape((tile_m, 2, scale_hidden // 2))
        return lax.dynamic_update_slice(dst_buf, split_tile, (start, 0, 0))
    return lax.dynamic_update_slice(dst_buf, normed_tile, (start, 0))


def _norm_single_tile_branch(
    operands: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array],
    *,
    e_local: int,
    scale_hidden: int,
    eps: float,
    out_dtype: jnp.dtype,
    tile_m: int,
) -> jax.Array:
    dst_buf, gmm2_res, valid_count, ends, expert_output_scale = operands
    return _norm_tile_step(
        jnp.int32(0),
        dst_buf,
        src=gmm2_res,
        valid_count=valid_count,
        ends=ends,
        expert_output_scale=expert_output_scale,
        e_local=e_local,
        scale_hidden=scale_hidden,
        eps=eps,
        out_dtype=out_dtype,
        tile_m=tile_m,
    )


def _norm_full_branch(
    operands: tuple[
        jax.Array | None, jax.Array, jax.Array, jax.Array | None, jax.Array
    ],
    *,
    m: int,
    e_local: int,
    scale_hidden: int,
    split_combine: bool,
    eps: float,
    out_dtype: jnp.dtype,
) -> jax.Array:
    _, gmm2_res, valid_count, ends, expert_output_scale = operands
    out = _norm_prefix_rows(
        gmm2_res[:, :scale_hidden],
        0,
        valid_count,
        ends,
        expert_output_scale,
        e_local,
        eps=eps,
        out_dtype=out_dtype,
    )
    if split_combine:
        return out.reshape((m, 2, scale_hidden // 2))
    return out


def _can_use_pallas_output_norm(
    gmm2_res: jax.Array,
    e_local: int,
    scale_hidden: int,
    out_dtype: jnp.dtype,
    *,
    split_combine: bool,
) -> bool:
    """Return whether ``_apply_expert_output_norm`` meets VMEM Pallas invariants."""
    m, cols = gmm2_res.shape
    minor_cols = scale_hidden // 2 if split_combine else scale_hidden
    return (
        gmm2_res.dtype == jnp.bfloat16
        and out_dtype == jnp.bfloat16
        and cols == scale_hidden
        and 1 <= e_local <= _OUTPUT_NORM_MAX_EXPERTS
        and m >= _OUTPUT_NORM_TILE_M
        and m % _OUTPUT_NORM_TILE_M == 0
        and minor_cols % 128 == 0
    )


def _find_expert_idx(ends_smem: Any, row: jax.Array, e_local: int) -> jax.Array:
    """Return the first active expert index whose cumulative end exceeds ``row``."""
    e_idx = jnp.int32(0)
    for e in range(e_local - 1):
        e_idx = e_idx + (ends_smem[e] <= row).astype(jnp.int32)
    return e_idx


def _select_norm_col_chunk(cols: int) -> int:
    """Pick the largest sublane-friendly column chunk <= 1024 dividing ``cols``."""
    for chunk in (1024, 512, 256):
        if cols % chunk == 0:
            return chunk
    return 128


def _output_norm_kernel(
    ends_smem: Any,
    gmm2_ref: Any,
    scale_ref: Any,
    out_ref: Any,
    *,
    tile_m: int,
    e_local: int,
    scale_hidden: int,
    eps: float,
    out_dtype: jnp.dtype,
    split_combine: bool,
) -> None:
    """Fused FP32 RMSNorm + VMEM expert-scale multiply directly into combine layout."""
    ti = pl.program_id(0)
    start = ti * tile_m
    valid_count = ends_smem[e_local - 1]
    half_cols = scale_hidden // 2
    minor_cols = half_cols if split_combine else scale_hidden
    pass1_chunk = _select_norm_col_chunk(scale_hidden)
    col_chunk = _select_norm_col_chunk(minor_cols)
    inv_hidden = jnp.float32(1.0 / scale_hidden)

    def _load_valid_f32(
        r_off: jax.Array, col_off: int, width: int, is_valid_row: jax.Array
    ) -> jax.Array:
        raw = gmm2_ref[pl.ds(r_off, 8), pl.ds(col_off, width)].astype(jnp.float32)
        return jnp.where(jnp.broadcast_to(is_valid_row, (8, width)), raw, 0.0)

    def _compute_chunk(
        r_off: jax.Array,
        col_off: int,
        is_valid_row: jax.Array,
        inv_rms_b: jax.Array,
        scale_8: jax.Array,
    ) -> jax.Array:
        x_c = _load_valid_f32(r_off, col_off, col_chunk, is_valid_row)
        return (x_c * inv_rms_b * scale_8).astype(out_dtype)

    def _write_block(
        r_off: jax.Array,
        scale_fn: Callable[[int], jax.Array],
        is_valid_row: jax.Array,
        inv_rms_b: jax.Array,
    ) -> None:
        if split_combine:
            for c in range(0, half_cols, col_chunk):
                out0 = _compute_chunk(r_off, c, is_valid_row, inv_rms_b, scale_fn(c))
                out1 = _compute_chunk(
                    r_off,
                    half_cols + c,
                    is_valid_row,
                    inv_rms_b,
                    scale_fn(half_cols + c),
                )
                out_ref[pl.ds(r_off, 8), 0:1, pl.ds(c, col_chunk)] = out0[:, None, :]
                out_ref[pl.ds(r_off, 8), 1:2, pl.ds(c, col_chunk)] = out1[:, None, :]
        else:
            for c in range(0, scale_hidden, col_chunk):
                out_ref[pl.ds(r_off, 8), pl.ds(c, col_chunk)] = _compute_chunk(
                    r_off, c, is_valid_row, inv_rms_b, scale_fn(c)
                )

    def _process_sublane_block(blk_idx: jax.Array, _: None) -> None:
        r_off = blk_idx * 8
        row_start = start + r_off
        row_idx = row_start + lax.broadcasted_iota(jnp.int32, (8, 1), 0)
        is_valid_row = row_idx < valid_count
        sum_sq = jnp.zeros((8, 1), dtype=jnp.float32)
        for c in range(0, scale_hidden, pass1_chunk):
            x_c = _load_valid_f32(r_off, c, pass1_chunk, is_valid_row)
            sum_sq = sum_sq + jnp.sum(jnp.square(x_c), axis=-1, keepdims=True)
        inv_rms_b = jnp.broadcast_to(
            lax.rsqrt(sum_sq * inv_hidden + eps), (8, col_chunk)
        )

        has_valid = row_start < valid_count
        last_row = jnp.where(
            has_valid, jnp.minimum(row_start + 7, valid_count - 1), row_start
        )
        e_start = _find_expert_idx(ends_smem, row_start, e_local)
        e_end = _find_expert_idx(ends_smem, last_row, e_local)

        def _single_expert_pass2(_: None) -> None:
            def _scale_single(col_off: int) -> jax.Array:
                return jnp.broadcast_to(
                    scale_ref[e_start, 0:1, pl.ds(col_off, col_chunk)],
                    (8, col_chunk),
                )

            _write_block(r_off, _scale_single, is_valid_row, inv_rms_b)

        def _boundary_pass2(_: None) -> None:
            def _scale_boundary(col_off: int) -> jax.Array:
                def _accum(e: jax.Array, acc: jax.Array) -> jax.Array:
                    prev_end = jnp.where(
                        e == 0, jnp.int32(0), ends_smem[jnp.maximum(e - 1, 0)]
                    )
                    curr_end = ends_smem[e]
                    mask = jnp.broadcast_to(
                        (row_idx >= prev_end) & (row_idx < curr_end),
                        (8, col_chunk),
                    )
                    s_e = jnp.broadcast_to(
                        scale_ref[e, 0:1, pl.ds(col_off, col_chunk)],
                        (8, col_chunk),
                    )
                    return jnp.where(mask, s_e, acc)

                return lax.fori_loop(
                    e_start,
                    e_end + 1,
                    _accum,
                    jnp.zeros((8, col_chunk), dtype=jnp.float32),
                )

            _write_block(r_off, _scale_boundary, is_valid_row, inv_rms_b)

        if e_local == 1:
            _single_expert_pass2(None)
        else:
            lax.cond(e_start == e_end, _single_expert_pass2, _boundary_pass2, None)

    lax.fori_loop(0, tile_m // 8, _process_sublane_block, None)


def _run_pallas_output_norm(
    gmm2_res: jax.Array,
    group_sizes: jax.Array,
    expert_output_scale: jax.Array,
    *,
    eps: float,
    out_dtype: jnp.dtype,
    split_combine: bool,
) -> jax.Array:
    """Execute fused per-expert output norm over active ``[0:valid_count)`` tiles."""
    m, scale_hidden = gmm2_res.shape
    e_local = expert_output_scale.shape[0]
    tile_m = _OUTPUT_NORM_TILE_M
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    valid_count = ends[e_local - 1]
    num_tiles = pl.cdiv(valid_count, tile_m)
    scale_f32 = expert_output_scale[:, None, :].astype(jnp.float32)
    half_cols = scale_hidden // 2
    out_shape = jax.ShapeDtypeStruct(
        (m, 2, half_cols) if split_combine else (m, scale_hidden),
        out_dtype,
    )
    tpu_info = _try_get_tpu_info()
    interpret = tpu_info is None
    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(
                tpu_info.vmem_capacity_bytes * _OUTPUT_NORM_VMEM_FRACTION
            ),
        )
    )
    pipeline_mode = pl.Buffered(buffer_count=2)
    out_spec = (
        pl.BlockSpec(
            (tile_m, 2, half_cols),
            lambda _i, _e: (_i, 0, 0),
            pipeline_mode=pipeline_mode,
        )
        if split_combine
        else pl.BlockSpec(
            (tile_m, scale_hidden),
            lambda _i, _e: (_i, 0),
            pipeline_mode=pipeline_mode,
        )
    )
    return pl.pallas_call(
        functools.partial(
            _output_norm_kernel,
            tile_m=tile_m,
            e_local=e_local,
            scale_hidden=scale_hidden,
            eps=eps,
            out_dtype=out_dtype,
            split_combine=split_combine,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec(
                    (tile_m, scale_hidden),
                    lambda i, _e: (i, 0),
                    pipeline_mode=pipeline_mode,
                ),
                pl.BlockSpec((e_local, 1, scale_hidden), lambda i, _e: (0, 0, 0)),
            ],
            out_specs=out_spec,
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(ends, gmm2_res, scale_f32)


def _output_norm_fp8_s32_b32_kernel(
    ends_smem: Any,
    gmm2_ref: Any,
    scale_ref: Any,
    out_ref: Any,
    y_buf: Any,
    *,
    tile_m: int,
    e_local: int,
    scale_hidden: int,
    eps: float,
) -> None:
    """Single-pass FP32 RMSNorm + expert scale + int32 block-32 FP8 wire pack."""
    ti = pl.program_id(0)
    start = ti * tile_m
    valid_count = ends_smem[e_local - 1]
    half_cols = scale_hidden // 2
    eighth = half_cols // 4
    pass1_chunk = _select_norm_col_chunk(scale_hidden)
    col_chunk = _FP8_WIRE_LANE_ALIGN
    inv_hidden = jnp.float32(1.0 / scale_hidden)

    def _load_valid_f32(
        r_off: jax.Array, col_off: int, width: int, is_valid_row: jax.Array
    ) -> jax.Array:
        raw = gmm2_ref[pl.ds(r_off, 8), pl.ds(col_off, width)].astype(jnp.float32)
        return jnp.where(jnp.broadcast_to(is_valid_row, (8, width)), raw, 0.0)

    def _write_block_fp8_s32(
        r_off: jax.Array,
        scale_fn: Callable[[int], jax.Array],
        is_valid_row: jax.Array,
        inv_rms_b: jax.Array,
    ) -> None:
        for h in range(2):
            h_base = h * half_cols
            amax_128 = jnp.zeros((8, col_chunk), dtype=jnp.float32)
            # Single pass over gmm2_ref & scale_ref: normalize once into y_buf.
            for c in range(0, half_cols, col_chunk):
                y_c = (
                    _load_valid_f32(r_off, h_base + c, col_chunk, is_valid_row)
                    * inv_rms_b
                    * scale_fn(h_base + c)
                )
                y_buf[:, pl.ds(c, col_chunk)] = y_c
                abs_y = jnp.where(jnp.isfinite(y_c), jnp.abs(y_c), 0.0)
                amax_128 = jnp.maximum(amax_128, abs_y)
            scale_128, inv_s_128 = fp8_wire.b32_lane_scales(amax_128)
            out_ref[pl.ds(r_off, 8), h : h + 1, pl.ds(eighth, col_chunk)] = (
                lax.bitcast_convert_type(scale_128, jnp.int32)[:, None, :]
            )
            for c in range(0, eighth, col_chunk):
                y0 = y_buf[:, pl.ds(0 * eighth + c, col_chunk)]
                y1 = y_buf[:, pl.ds(1 * eighth + c, col_chunk)]
                y2 = y_buf[:, pl.ds(2 * eighth + c, col_chunk)]
                y3 = y_buf[:, pl.ds(3 * eighth + c, col_chunk)]
                q0 = lax.bitcast_convert_type(
                    fp8_wire.quantize(y0, inv_s_128), jnp.uint8
                )
                q1 = lax.bitcast_convert_type(
                    fp8_wire.quantize(y1, inv_s_128), jnp.uint8
                )
                q2 = lax.bitcast_convert_type(
                    fp8_wire.quantize(y2, inv_s_128), jnp.uint8
                )
                q3 = lax.bitcast_convert_type(
                    fp8_wire.quantize(y3, inv_s_128), jnp.uint8
                )
                out_ref[pl.ds(r_off, 8), h : h + 1, pl.ds(c, col_chunk)] = (
                    fp8_wire.pack_fp8_quad_s32(q0, q1, q2, q3)[:, None, :]
                )

    def _process_sublane_block(blk_idx: jax.Array, _: None) -> None:
        r_off = blk_idx * 8
        row_start = start + r_off
        row_idx = row_start + lax.broadcasted_iota(jnp.int32, (8, 1), 0)
        is_valid_row = row_idx < valid_count
        sum_sq = jnp.zeros((8, 1), dtype=jnp.float32)
        for c in range(0, scale_hidden, pass1_chunk):
            x_c = _load_valid_f32(r_off, c, pass1_chunk, is_valid_row)
            sum_sq = sum_sq + jnp.sum(jnp.square(x_c), axis=-1, keepdims=True)
        inv_rms_b = jnp.broadcast_to(
            lax.rsqrt(sum_sq * inv_hidden + eps), (8, col_chunk)
        )

        has_valid = row_start < valid_count
        last_row = jnp.where(
            has_valid, jnp.minimum(row_start + 7, valid_count - 1), row_start
        )
        e_start = _find_expert_idx(ends_smem, row_start, e_local)
        e_end = _find_expert_idx(ends_smem, last_row, e_local)

        def _single_expert_pass2(_: None) -> None:
            def _scale_single(col_off: int) -> jax.Array:
                return jnp.broadcast_to(
                    scale_ref[e_start, 0:1, pl.ds(col_off, col_chunk)],
                    (8, col_chunk),
                )

            _write_block_fp8_s32(r_off, _scale_single, is_valid_row, inv_rms_b)

        def _boundary_pass2(_: None) -> None:
            def _scale_boundary(col_off: int) -> jax.Array:
                def _accum(e: jax.Array, acc: jax.Array) -> jax.Array:
                    prev_end = jnp.where(
                        e == 0, jnp.int32(0), ends_smem[jnp.maximum(e - 1, 0)]
                    )
                    curr_end = ends_smem[e]
                    mask = jnp.broadcast_to(
                        (row_idx >= prev_end) & (row_idx < curr_end),
                        (8, col_chunk),
                    )
                    s_e = jnp.broadcast_to(
                        scale_ref[e, 0:1, pl.ds(col_off, col_chunk)],
                        (8, col_chunk),
                    )
                    return jnp.where(mask, s_e, acc)

                return lax.fori_loop(
                    e_start,
                    e_end + 1,
                    _accum,
                    jnp.zeros((8, col_chunk), dtype=jnp.float32),
                )

            _write_block_fp8_s32(r_off, _scale_boundary, is_valid_row, inv_rms_b)

        if e_local == 1:
            _single_expert_pass2(None)
        else:
            lax.cond(e_start == e_end, _single_expert_pass2, _boundary_pass2, None)

    lax.fori_loop(0, tile_m // 8, _process_sublane_block, None)


def _run_pallas_output_norm_fp8_s32_b32(
    gmm2_res: jax.Array,
    group_sizes: jax.Array,
    expert_output_scale: jax.Array,
    *,
    eps: float,
) -> jax.Array:
    """Execute fused output norm + block-32 exact-f32 FP8 s32 pack over active tiles."""
    m, scale_hidden = gmm2_res.shape
    e_local = expert_output_scale.shape[0]
    tile_m = _OUTPUT_NORM_TILE_M
    assert tile_m >= _FP8_WIRE_MIN_ROW_TILE
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    valid_count = ends[e_local - 1]
    num_tiles = pl.cdiv(valid_count, tile_m)
    scale_f32 = expert_output_scale[:, None, :].astype(jnp.float32)
    packed_cols = scale_hidden // 8 + _FP8_WIRE_LANE_ALIGN
    out_shape = jax.ShapeDtypeStruct((m, 2, packed_cols), jnp.int32)
    tpu_info = _try_get_tpu_info()
    interpret = tpu_info is None
    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(
                tpu_info.vmem_capacity_bytes * _OUTPUT_NORM_VMEM_FRACTION
            ),
        )
    )
    pipeline_mode = pl.Buffered(buffer_count=2)
    return pl.pallas_call(
        functools.partial(
            _output_norm_fp8_s32_b32_kernel,
            tile_m=tile_m,
            e_local=e_local,
            scale_hidden=scale_hidden,
            eps=eps,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec(
                    (tile_m, scale_hidden),
                    lambda i, _e: (i, 0),
                    pipeline_mode=pipeline_mode,
                ),
                pl.BlockSpec((e_local, 1, scale_hidden), lambda i, _e: (0, 0, 0)),
            ],
            out_specs=pl.BlockSpec(
                (tile_m, 2, packed_cols),
                lambda _i, _e: (_i, 0, 0),
                pipeline_mode=pipeline_mode,
            ),
            scratch_shapes=[pltpu.VMEM((8, scale_hidden // 2), jnp.float32)],
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(ends, gmm2_res, scale_f32)


@functools.partial(
    jax.jit,
    static_argnames=(
        "eps",
        "out_dtype",
        "combine_chunk_cols",
        "use_large_prefix_tile",
        "fuse_output_norm",
        "fp8_combine",
    ),
)
def _apply_expert_output_norm(
    gmm2_res: jax.Array,
    group_sizes: jax.Array,
    expert_output_scale: jax.Array,
    *,
    eps: float,
    out_dtype: jnp.dtype,
    combine_chunk_cols: int | None = None,
    use_large_prefix_tile: bool = True,
    fuse_output_norm: bool = False,
    fp8_combine: bool = False,
) -> jax.Array:
    """Compact FP32 RMSNorm + per-expert scale over ``[0:valid_count)``."""
    e_local, scale_hidden = expert_output_scale.shape
    m, cols = gmm2_res.shape
    chunk_cols = (
        _RAGGED_A2A_CHUNK_COLS if combine_chunk_cols is None else combine_chunk_cols
    )
    split_combine = scale_hidden == cols and cols > chunk_cols and cols % 2 == 0
    want_fp8_combine = (
        fp8_combine
        and split_combine
        and out_dtype == jnp.bfloat16
        and scale_hidden % (8 * _FP8_WIRE_LANE_ALIGN) == 0
    )
    if (
        want_fp8_combine
        and fuse_output_norm
        and _can_use_pallas_output_norm(
            gmm2_res,
            e_local,
            scale_hidden,
            out_dtype,
            split_combine=split_combine,
        )
    ):
        return _run_pallas_output_norm_fp8_s32_b32(
            gmm2_res,
            group_sizes,
            expert_output_scale,
            eps=eps,
        )
    if want_fp8_combine:
        bf16_normed = _apply_expert_output_norm(
            gmm2_res,
            group_sizes,
            expert_output_scale,
            eps=eps,
            out_dtype=out_dtype,
            combine_chunk_cols=combine_chunk_cols,
            use_large_prefix_tile=use_large_prefix_tile,
            fuse_output_norm=fuse_output_norm,
            fp8_combine=False,
        )
        bf16_2d = bf16_normed.reshape((m, scale_hidden))
        return fp8_wire.b32_pack_s32_halves(bf16_2d, lane_align=_FP8_WIRE_LANE_ALIGN)
    if fuse_output_norm and _can_use_pallas_output_norm(
        gmm2_res,
        e_local,
        scale_hidden,
        out_dtype,
        split_combine=split_combine,
    ):
        return _run_pallas_output_norm(
            gmm2_res,
            group_sizes,
            expert_output_scale,
            eps=eps,
            out_dtype=out_dtype,
            split_combine=split_combine,
        )
    valid_count = group_sizes.sum(dtype=jnp.int32)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
    tile_m = (
        _PREFIX_TILE_M
        if m <= _PREFIX_MIN_ROWS
        else _select_large_prefix_tile_m(m, use_large_prefix_tile=use_large_prefix_tile)
    )
    if scale_hidden != cols or m <= _PREFIX_TILE_M or m % tile_m != 0:
        return _norm_full_branch(
            (None, gmm2_res, valid_count, ends, expert_output_scale),
            m=m,
            e_local=e_local,
            scale_hidden=scale_hidden,
            split_combine=split_combine,
            eps=eps,
            out_dtype=out_dtype,
        )
    # Allocate split_combine output buffer outside lax.switch so XLA keeps it
    # in HBM S(0) for downstream ragged_all_to_all instead of promoting the
    # conditional output to VMEM S(1) and inserting a full-buffer S(1)->HBM copy.
    dst_buf = (
        jnp.empty((m, 2, scale_hidden // 2), dtype=out_dtype)
        if split_combine
        else gmm2_res
    )
    if m <= _PREFIX_MIN_ROWS:
        tile_kw = dict(
            e_local=e_local,
            scale_hidden=scale_hidden,
            eps=eps,
            out_dtype=out_dtype,
        )
        return lax.switch(
            _small_batch_branch_idx(valid_count),
            [
                functools.partial(
                    _norm_single_tile_branch, tile_m=_PREFIX_FAST_TILE_M, **tile_kw
                ),
                functools.partial(
                    _norm_single_tile_branch, tile_m=_PREFIX_TILE_M, **tile_kw
                ),
                functools.partial(
                    _norm_full_branch,
                    m=m,
                    e_local=e_local,
                    scale_hidden=scale_hidden,
                    split_combine=split_combine,
                    eps=eps,
                    out_dtype=out_dtype,
                ),
            ],
            (dst_buf, gmm2_res, valid_count, ends, expert_output_scale),
        )
    num_tiles = (valid_count + (tile_m - 1)) // tile_m
    step = functools.partial(
        _norm_tile_step,
        src=gmm2_res,
        valid_count=valid_count,
        ends=ends,
        expert_output_scale=expert_output_scale,
        e_local=e_local,
        scale_hidden=scale_hidden,
        eps=eps,
        out_dtype=out_dtype,
        tile_m=tile_m,
    )
    return lax.fori_loop(0, num_tiles, step, dst_buf)


def _capped_bucket_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    *,
    max_buckets: int,
) -> TileSizes:
    """Cap ``calculate_tiling`` bucket count to bound VMEM spills and reloads."""
    base = calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
    if base.bucket_base is not None:
        return TileSizes(
            tile_m=min(base.tile_m, max_buckets * base.bucket_base),
            tile_k=base.tile_k,
            tile_n=base.tile_n,
            bucket_base=base.bucket_base,
        )
    return base


_small_m_mx_tiling = functools.partial(_capped_bucket_tiling, max_buckets=1)
_mid_m_mx_tiling = functools.partial(_capped_bucket_tiling, max_buckets=2)

_GmmPairOperands = tuple[
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array,
]


def _run_moe_gmm_pair(
    operands: _GmmPairOperands,
    *,
    out_dtype: jnp.dtype,
    rhs_quant_dtype: jnp.dtype | None,
    tile_info: Any = None,
    use_large_prefix_tile: bool = True,
    rhs_scale_buffer_count: int = 2,
    fuse_gmm_relu2: bool = False,
) -> jax.Array:
    """Execute GMM1 -> prefix ReLU^2 -> GMM2 with an optional tiling policy."""
    (
        gmm1_in,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        group_offset,
        valid_count,
    ) = operands
    tile_kw = {"tile_info": tile_info} if tile_info is not None else {}
    gmm1_res = fused_moe_gmm.gmm_wrapper(
        gmm1_in,
        w1,
        w1_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        fuse_act="relu2" if fuse_gmm_relu2 else None,
        preferred_element_type=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_scale_buffer_count=rhs_scale_buffer_count,
        **tile_kw,
    )
    gmm1_act = (
        gmm1_res
        if fuse_gmm_relu2
        else _apply_relu2_prefix(
            gmm1_res, valid_count, use_large_prefix_tile=use_large_prefix_tile
        )
    )
    return fused_moe_gmm.gmm_wrapper(
        gmm1_act,
        w2,
        w2_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        rhs_scale_buffer_count=rhs_scale_buffer_count,
        **tile_kw,
    )


def _run_moe_gmm_ffn(
    operands: _GmmPairOperands,
    *,
    recv_capacity: int,
    out_dtype: jnp.dtype,
    rhs_quant_dtype: jnp.dtype | None,
    use_large_prefix_tile: bool = True,
    gmm_mid_tiling: bool = False,
    rhs_scale_buffer_count: int = 2,
    fuse_gmm_relu2: bool = False,
) -> jax.Array:
    """Dispatch tiered MXFP4 tiling across small, dynamic mid-M, and large batches."""
    pair_kw = dict(
        out_dtype=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        use_large_prefix_tile=use_large_prefix_tile,
        rhs_scale_buffer_count=rhs_scale_buffer_count,
        fuse_gmm_relu2=fuse_gmm_relu2,
    )
    if rhs_quant_dtype is not None and recv_capacity <= _SMALL_GMM_MAX_ROWS:
        return _run_moe_gmm_pair(
            operands,
            tile_info=_mid_m_mx_tiling if gmm_mid_tiling else _small_m_mx_tiling,
            **pair_kw,
        )
    if rhs_quant_dtype is not None and recv_capacity <= _MID_GMM_MAX_ROWS:
        if gmm_mid_tiling:
            return _run_moe_gmm_pair(
                operands,
                tile_info=_mid_m_mx_tiling,
                **pair_kw,
            )
        group_sizes = operands[5]
        return lax.cond(
            jnp.max(group_sizes) <= _PREFIX_FAST_TILE_M,
            functools.partial(
                _run_moe_gmm_pair, tile_info=_small_m_mx_tiling, **pair_kw
            ),
            functools.partial(_run_moe_gmm_pair, tile_info=_mid_m_mx_tiling, **pair_kw),
            operands,
        )
    return _run_moe_gmm_pair(
        operands,
        tile_info=None,
        **pair_kw,
    )


def _can_use_pallas_dispatch_gather(
    x_shard: jax.Array,
    n_routes: int,
    *,
    split_dispatch: bool,
) -> bool:
    """Return whether pre-dispatch gather fits the VMEM-resident Pallas path."""
    t_shard, hidden_size = x_shard.shape
    minor_cols = hidden_size // 2 if split_dispatch else hidden_size
    return (
        x_shard.dtype == jnp.bfloat16
        and 1 <= t_shard <= _DISPATCH_GATHER_MAX_T_SHARD
        and n_routes >= _DISPATCH_GATHER_R_TILE
        and n_routes % _DISPATCH_GATHER_R_TILE == 0
        and minor_cols % 128 == 0
    )


def _dispatch_gather_kernel(
    x_ref: Any,
    tok_ref: Any,
    out_ref: Any,
    *,
    r_tile: int,
    t_pad: int,
    hidden_size: int,
    split_dispatch: bool,
) -> None:
    """Gather ``x_ref[tok_ref]`` via NaN-safe VMEM MXU matmul into dispatch layout."""
    x_v = x_ref[...]
    # Mask non-finite unused padding rows before MXU matmul so 0 * NaN/Inf cannot leak.
    x_clean = jnp.where(jnp.isfinite(x_v.astype(jnp.float32)), x_v, 0)
    tok_blk = tok_ref[...]
    if t_pad == 128:
        iota = lax.broadcasted_iota(jnp.int32, (r_tile, 128), 1)
        sel = (tok_blk == iota).astype(jnp.bfloat16)
    else:
        tok_rep = jnp.tile(tok_blk, (1, t_pad // 128))
        iota = lax.broadcasted_iota(jnp.int32, (r_tile, t_pad), 1)
        sel = (tok_rep == iota).astype(jnp.bfloat16)
    gathered = jnp.matmul(sel, x_clean, preferred_element_type=jnp.float32).astype(
        jnp.bfloat16
    )
    if split_dispatch:
        out_ref[...] = gathered.reshape((r_tile, 2, hidden_size // 2))
    else:
        out_ref[...] = gathered


def _run_pallas_dispatch_gather(
    x_shard: jax.Array,
    tok_idx: jax.Array,
    *,
    split_dispatch: bool,
) -> jax.Array:
    """Execute VMEM-resident Pallas pre-dispatch gather directly into HBM layout."""
    t_shard, hidden_size = x_shard.shape
    n_routes = tok_idx.shape[0]
    r_tile = _DISPATCH_GATHER_R_TILE
    t_pad = ((t_shard + 127) // 128) * 128
    x_pad = (
        jnp.pad(x_shard, ((0, t_pad - t_shard), (0, 0))) if t_pad > t_shard else x_shard
    )
    tok_2d = jnp.broadcast_to(tok_idx[:, None], (n_routes, 128))
    half_cols = hidden_size // 2
    out_shape = jax.ShapeDtypeStruct(
        (n_routes, 2, half_cols) if split_dispatch else (n_routes, hidden_size),
        x_shard.dtype,
    )
    tpu_info = _try_get_tpu_info()
    interpret = tpu_info is None
    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=int(
                tpu_info.vmem_capacity_bytes * _DISPATCH_GATHER_VMEM_FRACTION
            ),
        )
    )
    out_spec = (
        pl.BlockSpec((r_tile, 2, half_cols), lambda ri: (ri, 0, 0))
        if split_dispatch
        else pl.BlockSpec((r_tile, hidden_size), lambda ri: (ri, 0))
    )
    return pl.pallas_call(
        functools.partial(
            _dispatch_gather_kernel,
            r_tile=r_tile,
            t_pad=t_pad,
            hidden_size=hidden_size,
            split_dispatch=split_dispatch,
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_routes // r_tile,),
            in_specs=[
                pl.BlockSpec((t_pad, hidden_size), lambda _ri: (0, 0)),
                pl.BlockSpec((r_tile, 128), lambda ri: (ri, 0)),
            ],
            out_specs=out_spec,
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(x_pad, tok_2d)


@functools.partial(
    jax.jit,
    static_argnames=(
        "split_dispatch",
        "fuse_dispatch_gather",
        "fp8_dispatch",
        "already_packed",
    ),
)
def _prepare_dispatch_buffer(
    x_shard: jax.Array,
    tok_idx: jax.Array,
    *,
    split_dispatch: bool,
    fuse_dispatch_gather: bool = False,
    fp8_dispatch: bool = False,
    already_packed: bool = False,
) -> jax.Array:
    """Gather ``x_shard[tok_idx]`` into 3D/2D ``ragged_all_to_all`` send buffer."""
    if fp8_dispatch:
        if already_packed:
            dispatch_src = x_shard
        else:
            dispatch_src = fp8_wire.b32_pack_s32_halves(
                x_shard, lane_align=_FP8_WIRE_LANE_ALIGN
            )
        return _gather_rows_chunked(dispatch_src, tok_idx)
    if fuse_dispatch_gather and _can_use_pallas_dispatch_gather(
        x_shard, tok_idx.shape[0], split_dispatch=split_dispatch
    ):
        return _run_pallas_dispatch_gather(
            x_shard, tok_idx, split_dispatch=split_dispatch
        )
    t_shard, hidden_size = x_shard.shape
    dispatch_src = (
        x_shard.reshape((t_shard, 2, hidden_size // 2)) if split_dispatch else x_shard
    )
    return _gather_rows_chunked(dispatch_src, tok_idx)


def _gather_rows_chunked(src: jax.Array, indices: jax.Array) -> jax.Array:
    """Gather rows in ``_GATHER_CHUNK_ROWS`` slices to avoid SC gather offload."""
    n = indices.shape[0]
    if n <= _GATHER_CHUNK_ROWS:
        return src[indices]
    return jnp.concatenate(
        [
            src[indices[s : min(s + _GATHER_CHUNK_ROWS, n)]]
            for s in range(0, n, _GATHER_CHUNK_ROWS)
        ],
        axis=0,
    )


def _select_recv_capacity_tiers(
    full_cap: int, *, min_cap: int, include_2048: bool = False
) -> tuple[int, ...]:
    """Return ascending receive capacity tiers for large buckets."""
    if full_cap <= _MID_GMM_MAX_ROWS:
        return (full_cap,)
    base_tiers = (
        _RECV_CAPACITY_TIERS_WITH_2048
        if include_2048 and _RECV_CAPACITY_TIERS == (512, 1024, 4096, 8192)
        else _RECV_CAPACITY_TIERS
    )
    return tuple(c for c in base_tiers if min_cap < c < full_cap) + (full_cap,)


def _select_tier_branch_idx(max_recv: jax.Array, tiers: tuple[int, ...]) -> jax.Array:
    """Map scalar ``max_recv`` to the smallest tier index ``tiers[i] >= max_recv``."""
    bounds = jnp.asarray(tiers[:-1], dtype=jnp.int32)
    return jnp.sum(max_recv > bounds, dtype=jnp.int32)


def _try_get_tpu_info() -> Any | None:
    """Return active TPU hardware info (real or abstract mesh), or None on CPU."""
    try:
        return pltpu.get_tpu_info()
    except ValueError:
        return None


def _build_combine_selector_chunk(
    inv_2d_chunk: jax.Array,
    valid_2d_chunk: jax.Array,
    topk_weights_chunk: jax.Array,
    *,
    r_pad: int,
    t_pad: int,
    topk_weights_float32: bool,
    in_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Build selector matrix chunk(s) and valid source-row mask."""
    weight_dtype = jnp.float32 if topk_weights_float32 else in_dtype
    w = jnp.where(valid_2d_chunk, topk_weights_chunk.astype(weight_dtype), 0)
    safe_inv = jnp.where(valid_2d_chunk, inv_2d_chunk, -1)
    one_hot = jax.nn.one_hot(safe_inv, r_pad, dtype=jnp.float32)
    sel = (one_hot * w.astype(jnp.float32)[:, :, None]).sum(axis=1)
    row_valid = jnp.any(one_hot > 0, axis=(0, 1))
    rows = inv_2d_chunk.shape[0]
    if t_pad > rows:
        sel = jnp.pad(sel, ((0, t_pad - rows), (0, 0)))

    if in_dtype != jnp.bfloat16:
        return (sel.astype(in_dtype),), row_valid
    s_hi = sel.astype(jnp.bfloat16)
    if not topk_weights_float32:
        return (s_hi,), row_valid
    # 3 BF16 passes span all 24 float32 mantissa bits without losing weight precision.
    rem1 = sel - s_hi.astype(jnp.float32)
    s_mid = rem1.astype(jnp.bfloat16)
    s_lo = (rem1 - s_mid.astype(jnp.float32)).astype(jnp.bfloat16)
    return (s_hi, s_mid, s_lo), row_valid


def _matmul_selector_accum(
    c_clean: jax.Array,
    s_refs: tuple[Any, ...],
    acc: jax.Array,
) -> jax.Array:
    """Accumulate ``sum_i (s_refs[i] @ c_clean)`` in float32."""
    for s_ref in s_refs:
        acc = acc + jnp.matmul(s_ref[...], c_clean, preferred_element_type=jnp.float32)
    return acc


def _dma_store_combine_halves(
    out_hbm_ref: Any,
    out_refs: tuple[Any, ...],
    sem: Any,
    *,
    ci: Any,
    c_tile: int,
    half_cols: int,
) -> None:
    """Async-DMA VMEM output half-tiles into ``out_hbm_ref``."""
    dmas = [
        pltpu.make_async_copy(
            out_ref,
            out_hbm_ref.at[:, pl.ds(h * half_cols + ci * c_tile, c_tile)],
            sem.at[h],
        )
        for h, out_ref in enumerate(out_refs)
    ]
    for dma in dmas:
        dma.start()
    for dma in dmas:
        dma.wait()


def _combine_reduce_kernel(
    *refs: Any,
    is_split_3d: bool,
    r_tile: int,
    c_tile: int,
    n_r: int,
    n_sel: int,
    half_cols: int,
    out_dtype: jnp.dtype,
) -> None:
    """Stream native 2-D/3-D combine buffer tiles into ``(t_pad, hidden)``."""
    n_halves = 2 if is_split_3d else 1
    s_refs = refs[:n_sel]
    rv_ref, c_ref, out_hbm_ref = refs[n_sel : n_sel + 3]
    acc_refs = refs[n_sel + 3 : n_sel + 3 + n_halves]
    out_refs = refs[n_sel + 3 + n_halves : n_sel + 3 + 2 * n_halves]
    sem = refs[n_sel + 3 + 2 * n_halves]
    ci, ri = pl.program_id(0), pl.program_id(1)

    @pl.when(ri == 0)
    def _zero() -> None:
        for acc_ref in acc_refs:
            acc_ref[...] = jnp.zeros_like(acc_ref)

    c_blk = c_ref[...]
    rv = jnp.broadcast_to(rv_ref[:, 0:1], (r_tile, c_tile))
    # Clear unused/invalid source rows in VMEM before MXU matmul so 0 * NaN
    # cannot leak from uninitialized combine_out slots.
    for h in range(n_halves):
        c_half = c_blk[:, h, :] if is_split_3d else c_blk
        c_clean = jnp.where(rv, c_half, 0)
        acc_refs[h][...] = _matmul_selector_accum(c_clean, s_refs, acc_refs[h][...])

    @pl.when(ri == n_r - 1)
    def _store() -> None:
        for h in range(n_halves):
            out_refs[h][...] = acc_refs[h][...].astype(out_dtype)
        _dma_store_combine_halves(
            out_hbm_ref,
            out_refs,
            sem,
            ci=ci,
            c_tile=c_tile,
            half_cols=half_cols,
        )


def _select_combine_fast_tiles(
    *,
    t_pad: int,
    r_pad: int,
    minor_cols: int,
    n_sel: int,
    out_dtype: jnp.dtype,
    tpu_info: Any | None,
    is_split_3d: bool = False,
) -> tuple[int, int]:
    """Select largest VMEM-fitting ``(r_tile, c_tile)`` for fast 2-D/3-D combine."""
    # Interpret mode has no physical VMEM limit; still exercise wider fast tiles.
    vmem_budget = (
        int(tpu_info.vmem_capacity_bytes * _COMBINE_VMEM_FRACTION)
        if tpu_info is not None
        else (1 << 30)
    )
    out_bytes = 2 if out_dtype == jnp.bfloat16 else 4
    n_halves = 2 if is_split_3d else 1
    r_candidates: list[int] = []
    if r_pad >= _COMBINE_R_TILE_FAST and r_pad % _COMBINE_R_TILE_FAST == 0:
        r_candidates.append(_COMBINE_R_TILE_FAST)
    r_fallback = min(_COMBINE_R_TILE, r_pad)
    if r_fallback not in r_candidates:
        r_candidates.append(r_fallback)
    for r_cand in r_candidates:
        n_r = r_pad // r_cand
        for c_cand in _COMBINE_C_TILE_FAST_CANDIDATES:
            if minor_cols % c_cand != 0:
                continue
            eff_c = c_cand * n_halves
            # rv_2d lowers to s32[r_cand, 128] (4 B/elem).
            in_bytes = 2 * (
                n_sel * t_pad * r_cand * 2 + r_cand * 128 * 4 + r_cand * eff_c * 2
            )
            if n_r == 1 and not is_split_3d:
                work_bytes = 2 * t_pad * eff_c * out_bytes
            elif n_r == 1:
                work_bytes = t_pad * eff_c * out_bytes
            else:
                # Account for acc_refs + acc_refs-addition live range + out_refs.
                work_bytes = t_pad * eff_c * (8 + out_bytes)
            # Include jnp.where predicate mask alongside selector & matmul accum.
            temp_bytes = (
                n_sel * t_pad * r_cand * 2
                + n_sel * t_pad * eff_c * 4
                + r_cand * eff_c // 8
            )
            if in_bytes + work_bytes + temp_bytes <= vmem_budget:
                return r_cand, c_cand
    c_default = (
        _COMBINE_C_TILE_LARGE
        if minor_cols % _COMBINE_C_TILE_LARGE == 0
        else _COMBINE_C_TILE_SMALL
    )
    return r_fallback, c_default


def _combine_reduce_fast_kernel(
    *refs: Any,
    is_split_3d: bool,
    t_pad: int,
    r_tile: int,
    c_tile: int,
    n_r: int,
    n_sel: int,
    half_cols: int,
    out_dtype: jnp.dtype,
) -> None:
    """Fast 2-D/native-3-D combine kernel with stacked selectors and pipelined store."""
    n_halves = 2 if is_split_3d else 1
    eff_c = c_tile * n_halves
    s_refs = refs[:n_sel]
    rv_ref, c_ref = refs[n_sel], refs[n_sel + 1]
    # Reshaping (r_tile, 2, c_tile) -> (r_tile, 2 * c_tile) keeps minor pairs
    # contiguous in VMEM and avoids Mosaic's 3D slice VALU explosion.
    c_2d = c_ref[...].reshape((r_tile, eff_c)) if is_split_3d else c_ref[...]
    # Clear unused/invalid source rows in VMEM before MXU matmul so 0 * NaN
    # cannot leak from uninitialized combine_out slots.
    c_clean = jnp.where(jnp.broadcast_to(rv_ref[:, 0:1], (r_tile, eff_c)), c_2d, 0)
    if n_sel == 1:
        acc_tile = jnp.matmul(
            s_refs[0][...], c_clean, preferred_element_type=jnp.float32
        )
    else:
        # Concatenating BF16 selector passes lets MXU stream c_clean once instead
        # of spilling c_clean across separate matmuls.
        s_cat = jnp.concatenate([s_ref[...] for s_ref in s_refs], axis=0)
        prod = jnp.matmul(s_cat, c_clean, preferred_element_type=jnp.float32)
        acc_tile = prod[0:t_pad]
        for s_idx in range(1, n_sel):
            acc_tile = acc_tile + prod[s_idx * t_pad : (s_idx + 1) * t_pad]

    if n_r == 1 and not is_split_3d:
        out_ref = refs[n_sel + 2]
        out_ref[...] = acc_tile.astype(out_dtype)
        return

    ci = pl.program_id(0)
    if n_r == 1:
        # is_split_3d=True, single row tile: scatter the two halves to HBM.
        out_hbm_ref = refs[n_sel + 2]
        out_refs = refs[n_sel + 3 : n_sel + 5]
        sem = refs[n_sel + 5]
        out_refs[0][...] = acc_tile[:, :c_tile].astype(out_dtype)
        out_refs[1][...] = acc_tile[:, c_tile:].astype(out_dtype)
        _dma_store_combine_halves(
            out_hbm_ref,
            out_refs,
            sem,
            ci=ci,
            c_tile=c_tile,
            half_cols=half_cols,
        )
        return

    out_hbm_ref = refs[n_sel + 2]
    acc_refs = refs[n_sel + 3 : n_sel + 3 + n_halves]
    out_refs = refs[n_sel + 3 + n_halves : n_sel + 3 + 2 * n_halves]
    sem = refs[n_sel + 3 + 2 * n_halves]
    ri = pl.program_id(1)

    @pl.when(ri == 0)
    def _zero() -> None:
        for acc_ref in acc_refs:
            acc_ref[...] = jnp.zeros_like(acc_ref)

    if is_split_3d:
        acc_refs[0][...] = acc_refs[0][...] + acc_tile[:, :c_tile]
        acc_refs[1][...] = acc_refs[1][...] + acc_tile[:, c_tile:]
    else:
        acc_refs[0][...] = acc_refs[0][...] + acc_tile

    @pl.when(ri == n_r - 1)
    def _store() -> None:
        for h in range(n_halves):
            out_refs[h][...] = acc_refs[h][...].astype(out_dtype)
        _dma_store_combine_halves(
            out_hbm_ref,
            out_refs,
            sem,
            ci=ci,
            c_tile=c_tile,
            half_cols=half_cols,
        )


def _run_pallas_combine_chunk(
    combine_padded: jax.Array,
    selectors: tuple[jax.Array, ...],
    rv_2d: jax.Array,
    *,
    t_pad: int,
    r_pad: int,
    hidden_size: int,
    out_dtype: jnp.dtype,
    tpu_info: Any | None,
    combine_fast: bool = False,
) -> jax.Array:
    """Run one Pallas combine-reduction chunk on native 3-D or 2-D layout."""
    is_split_3d = combine_padded.ndim == 3
    n_halves = 2 if is_split_3d else 1
    minor_cols = hidden_size // n_halves
    n_sel = len(selectors)
    interpret = tpu_info is None

    if combine_fast:
        r_tile, c_tile = _select_combine_fast_tiles(
            t_pad=t_pad,
            r_pad=r_pad,
            minor_cols=minor_cols,
            n_sel=n_sel,
            out_dtype=out_dtype,
            tpu_info=tpu_info,
            is_split_3d=is_split_3d,
        )
        n_r = r_pad // r_tile
        c_shape = (r_tile, 2, c_tile) if is_split_3d else (r_tile, c_tile)
        if n_r == 1:
            sel_spec = pl.BlockSpec((t_pad, r_tile), lambda ci: (0, 0))
            rv_spec = pl.BlockSpec((r_tile, 128), lambda ci: (0, 0))
            c_spec = pl.BlockSpec(
                c_shape,
                (lambda ci: (0, 0, ci)) if is_split_3d else (lambda ci: (0, ci)),
            )
            if is_split_3d:
                out_spec: Any = pl.BlockSpec(memory_space=pltpu.HBM)
                scratch_shapes: list[Any] = [
                    *(pltpu.VMEM((t_pad, c_tile), out_dtype),) * 2,
                    pltpu.SemaphoreType.DMA((2,)),
                ]
            else:
                out_spec = pl.BlockSpec((t_pad, c_tile), lambda ci: (0, ci))
                scratch_shapes = []
            grid: tuple[int, ...] = (minor_cols // c_tile,)
            dim_sem: tuple[Literal["parallel", "arbitrary"], ...] = ("parallel",)
        else:
            sel_spec = pl.BlockSpec((t_pad, r_tile), lambda ci, ri: (0, ri))
            rv_spec = pl.BlockSpec((r_tile, 128), lambda ci, ri: (ri, 0))
            c_spec = pl.BlockSpec(
                c_shape,
                (lambda ci, ri: (ri, 0, ci))
                if is_split_3d
                else (lambda ci, ri: (ri, ci)),
            )
            out_spec = pl.BlockSpec(memory_space=pltpu.HBM)
            grid = (minor_cols // c_tile, n_r)
            scratch_shapes = [
                *(pltpu.VMEM((t_pad, c_tile), jnp.float32),) * n_halves,
                *(pltpu.VMEM((t_pad, c_tile), out_dtype),) * n_halves,
                pltpu.SemaphoreType.DMA((n_halves,)),
            ]
            dim_sem = ("parallel", "arbitrary")
        fast_compiler_params = (
            None
            if interpret
            else pltpu.CompilerParams(
                dimension_semantics=dim_sem,
                vmem_limit_bytes=int(
                    tpu_info.vmem_capacity_bytes * _COMBINE_VMEM_FRACTION
                ),
            )
        )
        return pl.pallas_call(
            functools.partial(
                _combine_reduce_fast_kernel,
                is_split_3d=is_split_3d,
                t_pad=t_pad,
                r_tile=r_tile,
                c_tile=c_tile,
                n_r=n_r,
                n_sel=n_sel,
                half_cols=minor_cols,
                out_dtype=out_dtype,
            ),
            out_shape=jax.ShapeDtypeStruct((t_pad, hidden_size), out_dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=grid,
                in_specs=[*(sel_spec,) * n_sel, rv_spec, c_spec],
                out_specs=out_spec,
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=fast_compiler_params,
            interpret=interpret,
        )(*selectors, rv_2d, combine_padded)

    c_tile = (
        _COMBINE_C_TILE_LARGE
        if minor_cols % _COMBINE_C_TILE_LARGE == 0
        else _COMBINE_C_TILE_SMALL
    )
    r_tile = min(_COMBINE_R_TILE, r_pad)

    sel_spec = pl.BlockSpec((t_pad, r_tile), lambda ci, ri: (0, ri))
    rv_spec = pl.BlockSpec((r_tile, 128), lambda ci, ri: (ri, 0))
    c_shape = (r_tile, 2, c_tile) if is_split_3d else (r_tile, c_tile)
    c_spec = pl.BlockSpec(
        c_shape,
        (lambda ci, ri: (ri, 0, ci)) if is_split_3d else (lambda ci, ri: (ri, ci)),
    )
    scratch_shapes = [
        *(pltpu.VMEM((t_pad, c_tile), jnp.float32),) * n_halves,
        *(pltpu.VMEM((t_pad, c_tile), out_dtype),) * n_halves,
        pltpu.SemaphoreType.DMA((n_halves,)),
    ]
    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=int(tpu_info.vmem_capacity_bytes * _COMBINE_VMEM_FRACTION),
        )
    )
    return pl.pallas_call(
        functools.partial(
            _combine_reduce_kernel,
            is_split_3d=is_split_3d,
            r_tile=r_tile,
            c_tile=c_tile,
            n_r=r_pad // r_tile,
            n_sel=n_sel,
            half_cols=minor_cols,
            out_dtype=out_dtype,
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad, hidden_size), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(minor_cols // c_tile, r_pad // r_tile),
            in_specs=[*(sel_spec,) * n_sel, rv_spec, c_spec],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(*selectors, rv_2d, combine_padded)


def _reduce_combine_mxu_fallback(
    combine_out: jax.Array,
    inv_perm: jax.Array,
    valid_2d: jax.Array,
    topk_weights: jax.Array,
    *,
    t_shard: int,
    topk: int,
    hidden_size: int,
    topk_weights_float32: bool,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Pure-JAX one-hot contraction fallback for unaligned test shapes."""
    selectors, row_valid = _build_combine_selector_chunk(
        inv_perm.reshape((t_shard, topk)),
        valid_2d,
        topk_weights,
        r_pad=t_shard * topk,
        t_pad=t_shard,
        topk_weights_float32=topk_weights_float32,
        in_dtype=combine_out.dtype,
        out_dtype=out_dtype,
    )
    bcast = (slice(None),) + (None,) * (combine_out.ndim - 1)
    c_clean = jnp.where(row_valid[bcast], combine_out, 0)
    eqn = "tr,rhc->thc" if combine_out.ndim == 3 else "tr,rc->tc"
    dots = [
        jnp.einsum(eqn, sel, c_clean, preferred_element_type=jnp.float32)
        for sel in selectors
    ]
    acc = dots[0]
    for dot in dots[1:]:
        acc = acc + dot
    return acc.astype(out_dtype).reshape((t_shard, hidden_size))


def _dma_store_combine_eighths(
    out_hbm_ref: Any,
    out_refs: tuple[Any, ...],
    sem: Any,
    *,
    ci: Any,
    c_tile: int,
    eighth: int,
) -> None:
    """Async-DMA 8 VMEM eighth-tiles into HBM."""
    dmas = [
        pltpu.make_async_copy(
            out_ref,
            out_hbm_ref.at[:, pl.ds(q * eighth + ci * c_tile, c_tile)],
            sem.at[q],
        )
        for q, out_ref in enumerate(out_refs)
    ]
    for dma in dmas:
        dma.start()
    for dma in dmas:
        dma.wait()


def _combine_reduce_fast_fp8_s32_kernel(
    *refs: Any,
    t_pad: int,
    r_tile: int,
    c_tile: int,
    n_r: int,
    n_sel: int,
    eighth: int,
    out_dtype: jnp.dtype,
) -> None:
    """Fused lane-strided block-32 FP8 s32 dequant + MXU weighted combine reduction."""
    eff_c = c_tile * 2
    s_refs = refs[:n_sel]
    rv_ref, c_ref, sc_ref = refs[n_sel], refs[n_sel + 1], refs[n_sel + 2]
    # Reshape (r_tile, 2, c_tile) -> (r_tile, eff_c) BEFORE VALU unpack so all
    # bitshifts/casts/multiplies run on full 2D (8x128) vector tiles instead of
    # 3D dim=2 padded sublanes (avoids Mosaic 4x 3D-slice VALU explosion).
    p32 = lax.bitcast_convert_type(c_ref[...].reshape((r_tile, eff_c)), jnp.uint32)
    s_2d = lax.bitcast_convert_type(
        sc_ref[...].reshape((r_tile, 2 * _FP8_WIRE_LANE_ALIGN)), jnp.float32
    )
    n_sc = c_tile // _FP8_WIRE_LANE_ALIGN
    if n_sc > 1:
        s0 = s_2d[:, :_FP8_WIRE_LANE_ALIGN]
        s1 = s_2d[:, _FP8_WIRE_LANE_ALIGN:]
        scale = jnp.concatenate([*([s0] * n_sc), *([s1] * n_sc)], axis=1)
    else:
        scale = s_2d
    rv_mask = jnp.broadcast_to(rv_ref[:, 0:1], (r_tile, eff_c))
    # Clear unused/invalid rows once before the 4-byte loop (0x00 FP8 * 0.0 = 0.0,
    # immune to NaN in uninitialized combine_out payload or scale slots).
    p32 = jnp.where(rv_mask, p32, jnp.uint32(0))
    scale = jnp.where(rv_mask, scale, jnp.float32(0.0))
    s_mat = (
        s_refs[0][...]
        if n_sel == 1
        else jnp.concatenate([s_ref[...] for s_ref in s_refs], axis=0)
    )

    def _compute_acc(byte_idx: int) -> jax.Array:
        if byte_idx == 0:
            q_u8 = (p32 & jnp.uint32(0xFF)).astype(jnp.uint8)
        elif byte_idx == 3:
            q_u8 = (p32 >> jnp.uint32(24)).astype(jnp.uint8)
        else:
            q_u8 = ((p32 >> jnp.uint32(byte_idx * 8)) & jnp.uint32(0xFF)).astype(
                jnp.uint8
            )
        q_fp8 = lax.bitcast_convert_type(q_u8, fp8_wire.FP8)
        d = (q_fp8.astype(jnp.float32) * scale).astype(jnp.bfloat16)
        prod = jnp.matmul(s_mat, d, preferred_element_type=jnp.float32)
        if n_sel == 1:
            return prod
        acc = prod[0:t_pad]
        for s_idx in range(1, n_sel):
            acc = acc + prod[s_idx * t_pad : (s_idx + 1) * t_pad]
        return acc

    ci = pl.program_id(0)
    if n_r == 1:
        out_hbm_ref = refs[n_sel + 3]
        out_refs = refs[n_sel + 4 : n_sel + 12]
        sem = refs[n_sel + 12]
        for k in range(4):
            acc = _compute_acc(k)
            out_refs[k][...] = acc[:, :c_tile].astype(out_dtype)
            out_refs[4 + k][...] = acc[:, c_tile:].astype(out_dtype)
        _dma_store_combine_eighths(
            out_hbm_ref, out_refs, sem, ci=ci, c_tile=c_tile, eighth=eighth
        )
        return

    out_hbm_ref = refs[n_sel + 3]
    acc_refs = refs[n_sel + 4 : n_sel + 12]
    same_dtype = out_dtype == jnp.float32
    if same_dtype:
        out_refs = acc_refs
        sem = refs[n_sel + 12]
    else:
        out_refs = refs[n_sel + 12 : n_sel + 20]
        sem = refs[n_sel + 20]
    ri = pl.program_id(1)

    @pl.when(ri == 0)
    def _zero() -> None:
        for acc_ref in acc_refs:
            acc_ref[...] = jnp.zeros_like(acc_ref)

    for k in range(4):
        acc = _compute_acc(k)
        acc_refs[k][...] = acc_refs[k][...] + acc[:, :c_tile]
        acc_refs[4 + k][...] = acc_refs[4 + k][...] + acc[:, c_tile:]

    @pl.when(ri == n_r - 1)
    def _store() -> None:
        if not same_dtype:
            for q in range(8):
                out_refs[q][...] = acc_refs[q][...].astype(out_dtype)
        _dma_store_combine_eighths(
            out_hbm_ref, out_refs, sem, ci=ci, c_tile=c_tile, eighth=eighth
        )


def _run_pallas_combine_fp8_s32_chunk(
    combine_padded: jax.Array,
    selectors: tuple[jax.Array, ...],
    rv_2d: jax.Array,
    *,
    t_pad: int,
    r_pad: int,
    hidden_size: int,
    out_dtype: jnp.dtype,
    tpu_info: Any | None,
) -> jax.Array:
    """Run one fused FP8/s32 block-32 dequant + combine-reduction Pallas chunk."""
    eighth = hidden_size // 8
    scale_block_idx = eighth // _FP8_WIRE_LANE_ALIGN
    n_sel = len(selectors)
    interpret = tpu_info is None
    vmem_budget = (
        int(tpu_info.vmem_capacity_bytes * _COMBINE_VMEM_FRACTION)
        if tpu_info is not None
        else (1 << 30)
    )
    out_bytes = 2 if out_dtype == jnp.bfloat16 else 4
    same_dtype = out_dtype == jnp.float32
    r_tile = min(512, _COMBINE_R_TILE, r_pad)
    assert r_tile >= _FP8_WIRE_MIN_ROW_TILE
    assert r_pad % r_tile == 0
    n_r = r_pad // r_tile
    c_tile = 128
    for c_cand in (256, 128):
        if eighth % c_cand != 0:
            continue
        eff_c = 2 * c_cand
        in_bytes = 2 * (
            n_sel * t_pad * r_tile * 2
            + r_tile * 128 * 4
            + r_tile * eff_c * 4
            + r_tile * 2 * 128 * 4
        )
        per_tile_bytes = out_bytes if (n_r == 1 or same_dtype) else (4 + out_bytes)
        work_bytes = 8 * t_pad * c_cand * per_tile_bytes
        # Sequential per-quarter compute keeps only one (d, prod) live at a time.
        temp_bytes = (
            n_sel * t_pad * r_tile * 2 + n_sel * t_pad * eff_c * 4 + r_tile * eff_c * 2
        )
        if in_bytes + work_bytes + temp_bytes <= vmem_budget:
            c_tile = c_cand
            break

    if n_r == 1:
        sel_spec = pl.BlockSpec((t_pad, r_tile), lambda ci: (0, 0))
        rv_spec = pl.BlockSpec((r_tile, 128), lambda ci: (0, 0))
        c_spec = pl.BlockSpec((r_tile, 2, c_tile), lambda ci: (0, 0, ci))
        sc_spec = pl.BlockSpec(
            (r_tile, 2, _FP8_WIRE_LANE_ALIGN), lambda ci: (0, 0, scale_block_idx)
        )
        grid: tuple[int, ...] = (eighth // c_tile,)
        dim_sem: tuple[Literal["parallel", "arbitrary"], ...] = ("parallel",)
        scratch_shapes: list[Any] = [
            *(pltpu.VMEM((t_pad, c_tile), out_dtype),) * 8,
            pltpu.SemaphoreType.DMA((8,)),
        ]
    else:
        sel_spec = pl.BlockSpec((t_pad, r_tile), lambda ci, ri: (0, ri))
        rv_spec = pl.BlockSpec((r_tile, 128), lambda ci, ri: (ri, 0))
        c_spec = pl.BlockSpec((r_tile, 2, c_tile), lambda ci, ri: (ri, 0, ci))
        sc_spec = pl.BlockSpec(
            (r_tile, 2, _FP8_WIRE_LANE_ALIGN), lambda ci, ri: (ri, 0, scale_block_idx)
        )
        grid = (eighth // c_tile, n_r)
        dim_sem = ("parallel", "arbitrary")
        if same_dtype:
            scratch_shapes = [
                *(pltpu.VMEM((t_pad, c_tile), jnp.float32),) * 8,
                pltpu.SemaphoreType.DMA((8,)),
            ]
        else:
            scratch_shapes = [
                *(pltpu.VMEM((t_pad, c_tile), jnp.float32),) * 8,
                *(pltpu.VMEM((t_pad, c_tile), out_dtype),) * 8,
                pltpu.SemaphoreType.DMA((8,)),
            ]

    compiler_params = (
        None
        if interpret
        else pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_budget,
        )
    )
    return pl.pallas_call(
        functools.partial(
            _combine_reduce_fast_fp8_s32_kernel,
            t_pad=t_pad,
            r_tile=r_tile,
            c_tile=c_tile,
            n_r=n_r,
            n_sel=n_sel,
            eighth=eighth,
            out_dtype=out_dtype,
        ),
        out_shape=jax.ShapeDtypeStruct((t_pad, hidden_size), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[*(sel_spec,) * n_sel, rv_spec, c_spec, sc_spec],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=compiler_params,
        interpret=interpret,
    )(*selectors, rv_2d, combine_padded, combine_padded)


def _reduce_combine_outputs_fused(
    combine_out: jax.Array,
    inv_perm: jax.Array,
    valid_2d: jax.Array,
    topk_weights: jax.Array,
    *,
    t_shard: int,
    topk: int,
    hidden_size: int,
    topk_weights_float32: bool,
    out_dtype: jnp.dtype,
    combine_t_chunk_256: bool = False,
    combine_fast: bool = False,
) -> jax.Array:
    """Fused column-tiled unpermute + weighted reduction directly off combine_out."""
    if combine_out.dtype == jnp.int32:
        eighth = hidden_size // 8
        if (
            combine_out.ndim != 3
            or combine_out.shape[1] != 2
            or combine_out.shape[2] != eighth + _FP8_WIRE_LANE_ALIGN
            or eighth % _FP8_WIRE_LANE_ALIGN != 0
            or out_dtype not in (jnp.bfloat16, jnp.float32)
        ):
            unpacked = fp8_wire.b32_unpack_s32_halves(
                combine_out, lane_align=_FP8_WIRE_LANE_ALIGN, out_dtype=jnp.bfloat16
            )
            return _reduce_combine_mxu_fallback(
                unpacked,
                inv_perm,
                valid_2d,
                topk_weights,
                t_shard=t_shard,
                topk=topk,
                hidden_size=hidden_size,
                topk_weights_float32=topk_weights_float32,
                out_dtype=out_dtype,
            )
        n_routes = t_shard * topk
        r_tile_cap = min(512, _COMBINE_R_TILE)
        r_align = r_tile_cap if n_routes > r_tile_cap else _FP8_WIRE_MIN_ROW_TILE
        r_pad = ((n_routes + r_align - 1) // r_align) * r_align
        combine_padded = (
            jnp.pad(combine_out, ((0, r_pad - n_routes), (0, 0), (0, 0)))
            if r_pad > n_routes
            else combine_out
        )
        inv_2d = inv_perm.reshape((t_shard, topk))
        tpu_info = _try_get_tpu_info()
        t_chunk = (
            _COMBINE_T_CHUNK_LARGE
            if combine_t_chunk_256 and _COMBINE_T_CHUNK == 128
            else _COMBINE_T_CHUNK
        )
        chunks: list[jax.Array] = []
        for t_start in range(0, t_shard, t_chunk):
            t_end = min(t_start + t_chunk, t_shard)
            rows = t_end - t_start
            t_pad = ((rows + 7) // 8) * 8
            selectors, row_valid = _build_combine_selector_chunk(
                inv_2d[t_start:t_end],
                valid_2d[t_start:t_end],
                topk_weights[t_start:t_end],
                r_pad=r_pad,
                t_pad=t_pad,
                topk_weights_float32=topk_weights_float32,
                in_dtype=jnp.bfloat16,
                out_dtype=out_dtype,
            )
            rv_2d = jnp.broadcast_to(row_valid[:, None], (r_pad, 128))
            out_chunk = _run_pallas_combine_fp8_s32_chunk(
                combine_padded,
                selectors,
                rv_2d,
                t_pad=t_pad,
                r_pad=r_pad,
                hidden_size=hidden_size,
                out_dtype=out_dtype,
                tpu_info=tpu_info,
            )
            chunks.append(out_chunk[:rows])
        return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)

    is_split_3d = combine_out.ndim == 3
    minor_cols = hidden_size // 2 if is_split_3d else hidden_size
    if (
        combine_out.dtype != jnp.bfloat16
        or out_dtype not in (jnp.bfloat16, jnp.float32)
        or minor_cols % _COMBINE_C_TILE_SMALL != 0
    ):
        return _reduce_combine_mxu_fallback(
            combine_out,
            inv_perm,
            valid_2d,
            topk_weights,
            t_shard=t_shard,
            topk=topk,
            hidden_size=hidden_size,
            topk_weights_float32=topk_weights_float32,
            out_dtype=out_dtype,
        )

    n_routes = t_shard * topk
    r_align = _COMBINE_R_TILE if n_routes > _COMBINE_R_TILE else 8
    r_pad = ((n_routes + r_align - 1) // r_align) * r_align
    if r_pad > n_routes:
        pad_axes = (
            ((0, r_pad - n_routes), (0, 0), (0, 0))
            if is_split_3d
            else ((0, r_pad - n_routes), (0, 0))
        )
        combine_padded = jnp.pad(combine_out, pad_axes)
    else:
        combine_padded = combine_out

    inv_2d = inv_perm.reshape((t_shard, topk))
    tpu_info = _try_get_tpu_info()
    t_chunk = (
        _COMBINE_T_CHUNK_LARGE
        if combine_t_chunk_256 and _COMBINE_T_CHUNK == 128
        else _COMBINE_T_CHUNK
    )
    chunks: list[jax.Array] = []
    for t_start in range(0, t_shard, t_chunk):
        t_end = min(t_start + t_chunk, t_shard)
        rows = t_end - t_start
        t_pad = ((rows + 7) // 8) * 8
        selectors, row_valid = _build_combine_selector_chunk(
            inv_2d[t_start:t_end],
            valid_2d[t_start:t_end],
            topk_weights[t_start:t_end],
            r_pad=r_pad,
            t_pad=t_pad,
            topk_weights_float32=topk_weights_float32,
            in_dtype=combine_out.dtype,
            out_dtype=out_dtype,
        )
        rv_2d = jnp.broadcast_to(row_valid[:, None], (r_pad, 128))
        out_chunk = _run_pallas_combine_chunk(
            combine_padded,
            selectors,
            rv_2d,
            t_pad=t_pad,
            r_pad=r_pad,
            hidden_size=hidden_size,
            out_dtype=out_dtype,
            tpu_info=tpu_info,
            combine_fast=combine_fast,
        )
        chunks.append(out_chunk[:rows])
    return chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)


def _reduce_combine_outputs(
    combine_out: jax.Array,
    inv_perm: jax.Array,
    valid_2d: jax.Array,
    topk_weights: jax.Array,
    *,
    t_shard: int,
    topk: int,
    hidden_size: int,
    topk_weights_float32: bool,
    out_dtype: jnp.dtype,
    fuse_combine_reduce: bool = False,
    combine_t_chunk_256: bool = False,
    combine_fast: bool = False,
) -> jax.Array:
    """Unpermute combined rows in their native shape, weight, and sum in chunks."""
    if fuse_combine_reduce:
        return _reduce_combine_outputs_fused(
            combine_out,
            inv_perm,
            valid_2d,
            topk_weights,
            t_shard=t_shard,
            topk=topk,
            hidden_size=hidden_size,
            topk_weights_float32=topk_weights_float32,
            out_dtype=out_dtype,
            combine_t_chunk_256=combine_t_chunk_256,
            combine_fast=combine_fast,
        )
    if combine_out.dtype == jnp.int32:
        combine_out = fp8_wire.b32_unpack_s32_halves(
            combine_out, lane_align=_FP8_WIRE_LANE_ALIGN, out_dtype=jnp.bfloat16
        )
    out_tail = combine_out.shape[1:]
    bcast_tail = (1,) * len(out_tail)
    weight_dtype = jnp.float32 if topk_weights_float32 else combine_out.dtype
    acc_dtype = jnp.result_type(combine_out.dtype, weight_dtype, out_dtype)
    w = jnp.where(valid_2d, topk_weights.astype(weight_dtype), 0)
    n_routes = t_shard * topk
    chunk_tok = max(1, _GATHER_CHUNK_ROWS // topk)
    if n_routes <= _GATHER_CHUNK_ROWS or t_shard <= chunk_tok:
        unpermuted = combine_out[inv_perm].reshape((t_shard, topk, *out_tail))
        valid_mask = valid_2d.reshape((t_shard, topk, *bcast_tail))
        unpermuted = jnp.where(valid_mask, unpermuted, 0)
        summed = (
            (unpermuted * w.reshape((t_shard, topk, *bcast_tail)))
            .sum(axis=1, dtype=acc_dtype)
            .astype(out_dtype)
        )
        return summed.reshape((t_shard, hidden_size))

    inv_2d = inv_perm.reshape((t_shard, topk))
    chunks = []
    for s in range(0, t_shard, chunk_tok):
        e = min(s + chunk_tok, t_shard)
        rows = e - s
        sub_inv = inv_2d[s:e].reshape((-1,))
        sub_unperm = combine_out[sub_inv].reshape((rows, topk, *out_tail))
        sub_valid = valid_2d[s:e].reshape((rows, topk, *bcast_tail))
        sub_unperm = jnp.where(sub_valid, sub_unperm, 0)
        sub_w = w[s:e].reshape((rows, topk, *bcast_tail))
        chunks.append(
            (sub_unperm * sub_w).sum(axis=1, dtype=acc_dtype).astype(out_dtype)
        )
    return jnp.concatenate(chunks, axis=0).reshape((t_shard, hidden_size))


def _shared_expert_partial(
    x_full: jax.Array,
    shared_up_w: jax.Array,
    shared_down_w: jax.Array,
) -> jax.Array:
    """Compute ``down(relu2(up(x_full)))`` inside a combine-overlapped block."""
    hidden = jnp.dot(x_full, shared_up_w, preferred_element_type=x_full.dtype)
    activated = jnp.square(jax.nn.relu(hidden))
    return jnp.dot(activated, shared_down_w, preferred_element_type=x_full.dtype)


class _SharedA2AKw(TypedDict):
    """Keyword options forwarded across A2A entrypoints."""

    ep_size: int
    num_experts: int
    topk: int
    activation: str
    expert_to_slot: tuple[int, ...]
    rhs_quant_dtype: jnp.dtype | None
    topk_weights_float32: bool
    expert_output_norm_eps: float
    num_slots: int | None
    dp_groups: tuple[tuple[int, ...], ...] | None
    dp_interleave: NotRequired[bool | None]
    dp_interleave_min_t_shard: int | None
    tp_groups: NotRequired[tuple[tuple[int, ...], ...] | None]
    incond_shared_rs: NotRequired[bool | None]
    fuse_combine_reduce: bool | None
    combine_t_chunk_256: bool | None
    combine_fast: NotRequired[bool | None]
    gmm_mid_tiling: bool | None
    gmm_scale_buf3: bool | None
    fuse_gmm_relu2: bool | None
    fuse_output_norm: bool | None
    fuse_dispatch_gather: bool | None
    fuse_retile_prefix: bool | None
    expert_split2: bool | None
    expert_split2_min_t_shard: int | None
    dyn_replica: bool | None
    dyn_replica_min_t_shard: NotRequired[int | None]
    recv_tier_2048: bool | None
    fp8_dispatch: NotRequired[bool | None]
    fp8_combine: NotRequired[bool | None]
    fp8_dp: NotRequired[bool | None]


class _LocalA2AKw(_SharedA2AKw):
    axis_name: str


class _A2AKw(_SharedA2AKw):
    mesh: Any


class _Es2Prep(NamedTuple):
    """Pre-dispatch buffers and per-phase routing tables for Expert-Split 2-Phase."""

    dispatch_buf: jax.Array
    input_offsets_0: jax.Array
    send_sizes_0: jax.Array
    output_offsets_0: jax.Array
    recv_sizes_0: jax.Array
    group_sizes_0: jax.Array
    valid_count_0: jax.Array
    input_offsets_2_0: jax.Array
    output_offsets_2_0: jax.Array
    max_recv_0: jax.Array
    valid_0_2d: jax.Array
    input_offsets_1: jax.Array
    send_sizes_1: jax.Array
    output_offsets_1: jax.Array
    recv_sizes_1: jax.Array
    group_sizes_1: jax.Array
    valid_count_1: jax.Array
    input_offsets_2_1: jax.Array
    output_offsets_2_1: jax.Array
    max_recv_1: jax.Array
    valid_1_2d: jax.Array
    inv_perm_0: jax.Array
    inv_perm_1: jax.Array
    e0_local: int
    e1_local: int


def _prepare_es2_routing(
    x_shard: jax.Array,
    topk_ids: jax.Array,
    slot_map: jax.Array,
    *,
    ep_size: int,
    num_experts: int,
    e_local: int,
    effective_slots: int,
    topk: int,
    axis_name: str,
    me: jax.Array,
    split_dispatch: bool,
    fuse_dispatch_gather: bool,
    dyn_replica: bool = False,
    dyn_replica_min_t_shard: int | None = None,
    global_ec: jax.Array | None = None,
    fp8_dispatch: bool = False,
    already_packed: bool = False,
) -> _Es2Prep:
    """Partition local slots 50/50 via Gray-code parity and build 2-phase tables."""
    t_shard = x_shard.shape[0]
    n_routes = topk_ids.size
    e0_slots = tuple(s for s in range(e_local) if ((s ^ (s >> 1)) & 1) == 0)
    e1_slots = tuple(s for s in range(e_local) if ((s ^ (s >> 1)) & 1) == 1)
    e0_local, e1_local = len(e0_slots), len(e1_slots)
    sub_idx_list = [0] * e_local
    is_e1_list = [False] * e_local
    for i, s in enumerate(e0_slots):
        sub_idx_list[s] = i
    for i, s in enumerate(e1_slots):
        sub_idx_list[s] = i
        is_e1_list[s] = True
    is_e1_arr = jnp.asarray(is_e1_list, dtype=jnp.bool_)
    sub_idx_arr = jnp.asarray(sub_idx_list, dtype=jnp.int32)
    e0_idx_arr = jnp.asarray(e0_slots, dtype=jnp.int32)
    e1_idx_arr = jnp.asarray(e1_slots, dtype=jnp.int32)

    flat_slots, valid_flat, slot_counts = _resolve_route_slots(
        topk_ids,
        slot_map,
        ep_size=ep_size,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=topk,
        me=me,
        axis_name=axis_name,
        dyn_replica=dyn_replica,
        dyn_replica_min_t_shard=dyn_replica_min_t_shard,
        global_ec=global_ec,
        balance_es2_phases=True,
    )
    ones = jnp.ones((ep_size,), dtype=jnp.int32)
    all_counts = lax.ragged_all_to_all(
        slot_counts[None, :],
        jnp.empty((ep_size, effective_slots), dtype=jnp.int32),
        jnp.zeros((ep_size,), dtype=jnp.int32),
        ones,
        jnp.full((ep_size,), me, dtype=jnp.int32),
        ones,
        axis_name=axis_name,
    )

    dst_rank = flat_slots // e_local
    local_slot = flat_slots % e_local
    route_is_e1 = is_e1_arr[local_slot]
    route_sub_idx = sub_idx_arr[local_slot]
    in_e0 = valid_flat & (~route_is_e1)
    in_e1 = valid_flat & route_is_e1
    e0_total_slots = ep_size * e0_local
    e1_total_slots = ep_size * e1_local
    phase_slot = jnp.where(
        in_e0,
        dst_rank * e0_local + route_sub_idx,
        jnp.where(
            in_e1,
            e0_total_slots + dst_rank * e1_local + route_sub_idx,
            effective_slots,
        ),
    )
    perm = jnp.argsort(phase_slot, stable=True)
    inv_perm = jnp.empty_like(perm).at[perm].set(jnp.arange(n_routes, dtype=jnp.int32))

    counts_3d = all_counts.reshape((ep_size, ep_size, e_local))
    counts_0_3d = counts_3d[:, :, e0_idx_arr]
    counts_1_3d = counts_3d[:, :, e1_idx_arr]
    counts_0 = counts_0_3d.reshape((ep_size, e0_total_slots))
    counts_1 = counts_1_3d.reshape((ep_size, e1_total_slots))
    send_off_0 = jnp.cumsum(counts_0, axis=1, dtype=jnp.int32) - counts_0
    send_off_1 = jnp.cumsum(counts_1, axis=1, dtype=jnp.int32) - counts_1

    send_sizes_0 = lax.dynamic_slice(counts_0, (me, 0), (1, e0_total_slots)).reshape(
        (-1,)
    )
    n_e0 = send_sizes_0.sum(dtype=jnp.int32)
    input_offsets_0 = lax.dynamic_slice(
        send_off_0, (me, 0), (1, e0_total_slots)
    ).reshape((-1,))
    send_sizes_1 = lax.dynamic_slice(counts_1, (me, 0), (1, e1_total_slots)).reshape(
        (-1,)
    )
    input_offsets_1 = (
        lax.dynamic_slice(send_off_1, (me, 0), (1, e1_total_slots)).reshape((-1,))
        + n_e0
    )

    def _phase_recv_tables(
        c_3d: jax.Array, c_2d: jax.Array, send_off: jax.Array, phase_e: int
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        total_p = ep_size * phase_e
        dst_3d = jnp.transpose(c_3d, (1, 2, 0))
        dst_flat = dst_3d.reshape((ep_size, total_p))
        dst_off = (jnp.cumsum(dst_flat, axis=1, dtype=jnp.int32) - dst_flat).reshape(
            (ep_size, phase_e, ep_size)
        )
        out_off_1 = lax.dynamic_slice(
            dst_off, (0, 0, me), (ep_size, phase_e, 1)
        ).reshape((total_p,))
        recv_sz_1 = lax.dynamic_slice(
            c_2d, (0, me * phase_e), (ep_size, phase_e)
        ).reshape((total_p,))
        in_off_2 = (
            lax.dynamic_slice(dst_off, (me, 0, 0), (1, phase_e, ep_size))
            .reshape((phase_e, ep_size))
            .T.reshape((total_p,))
        )
        out_off_2 = lax.dynamic_slice(
            send_off, (0, me * phase_e), (ep_size, phase_e)
        ).reshape((total_p,))
        max_r = jnp.max(c_3d.sum(axis=(0, 2), dtype=jnp.int32))
        return out_off_1, recv_sz_1, in_off_2, out_off_2, max_r

    (
        output_offsets_0,
        recv_sizes_0,
        input_offsets_2_0,
        output_offsets_2_0,
        max_recv_0,
    ) = _phase_recv_tables(counts_0_3d, counts_0, send_off_0, e0_local)
    (
        output_offsets_1,
        recv_sizes_1,
        input_offsets_2_1,
        output_offsets_2_1,
        max_recv_1,
    ) = _phase_recv_tables(counts_1_3d, counts_1, send_off_1, e1_local)

    # Zero-mask inactive local expert slots so gmm_v2 and output_norm index full
    # weight/scale parameters without allocating HBM weight slices.
    full_gs = lax.dynamic_slice(all_counts, (0, me * e_local), (ep_size, e_local)).sum(
        axis=0, dtype=jnp.int32
    )
    group_sizes_0 = jnp.where(~is_e1_arr, full_gs, 0)
    group_sizes_1 = jnp.where(is_e1_arr, full_gs, 0)
    valid_count_0 = group_sizes_0.sum(dtype=jnp.int32)
    valid_count_1 = group_sizes_1.sum(dtype=jnp.int32)

    dispatch_buf = _prepare_dispatch_buffer(
        x_shard,
        perm // topk,
        split_dispatch=split_dispatch,
        fuse_dispatch_gather=fuse_dispatch_gather,
        fp8_dispatch=fp8_dispatch,
        already_packed=already_packed,
    )
    inv_perm_1 = jnp.where(in_e1, inv_perm - n_e0, 0)
    return _Es2Prep(
        dispatch_buf=dispatch_buf,
        input_offsets_0=input_offsets_0,
        send_sizes_0=send_sizes_0,
        output_offsets_0=output_offsets_0,
        recv_sizes_0=recv_sizes_0,
        group_sizes_0=group_sizes_0,
        valid_count_0=valid_count_0,
        input_offsets_2_0=input_offsets_2_0,
        output_offsets_2_0=output_offsets_2_0,
        max_recv_0=max_recv_0,
        valid_0_2d=in_e0.reshape((t_shard, topk)),
        input_offsets_1=input_offsets_1,
        send_sizes_1=send_sizes_1,
        output_offsets_1=output_offsets_1,
        recv_sizes_1=recv_sizes_1,
        group_sizes_1=group_sizes_1,
        valid_count_1=valid_count_1,
        input_offsets_2_1=input_offsets_2_1,
        output_offsets_2_1=output_offsets_2_1,
        max_recv_1=max_recv_1,
        valid_1_2d=in_e1.reshape((t_shard, topk)),
        inv_perm_0=inv_perm,
        inv_perm_1=inv_perm_1,
        e0_local=e0_local,
        e1_local=e1_local,
    )


def _run_local_moe_compute(
    recv_buf: jax.Array,
    group_sizes: jax.Array,
    valid_count: jax.Array,
    *,
    tier_cap: int,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    expert_output_scale: jax.Array,
    group_offset: jax.Array,
    hidden_size: int,
    padded_hidden_size: int,
    out_dtype: jnp.dtype,
    rhs_quant_dtype: jnp.dtype | None,
    expert_output_norm_eps: float,
    use_large_prefix_tile: bool,
    use_fused_retile: bool,
    use_gmm_mid_tiling: bool,
    scale_buf_count: int,
    use_fuse_gmm_relu2: bool,
    use_fused_norm: bool,
    fp8_combine: bool = False,
) -> jax.Array:
    """Execute retile -> GMM1 -> ReLU2 -> GMM2 -> output norm on ``recv_buf``."""
    gmm1_in = _retile_dispatch_prefix(
        recv_buf,
        valid_count,
        use_large_prefix_tile=use_large_prefix_tile,
        fuse_retile_prefix=use_fused_retile,
        out_dtype=out_dtype,
    )
    if padded_hidden_size > hidden_size:
        gmm1_in = jnp.pad(gmm1_in, ((0, 0), (0, padded_hidden_size - hidden_size)))
    gmm2_res = _run_moe_gmm_ffn(
        (
            gmm1_in,
            w1,
            w1_scale,
            w2,
            w2_scale,
            group_sizes,
            group_offset,
            valid_count,
        ),
        recv_capacity=tier_cap,
        out_dtype=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        use_large_prefix_tile=use_large_prefix_tile,
        gmm_mid_tiling=use_gmm_mid_tiling,
        rhs_scale_buffer_count=scale_buf_count,
        fuse_gmm_relu2=use_fuse_gmm_relu2,
    )
    return _apply_expert_output_norm(
        gmm2_res,
        group_sizes,
        expert_output_scale,
        eps=expert_output_norm_eps,
        out_dtype=out_dtype,
        combine_chunk_cols=_RAGGED_A2A_CHUNK_COLS,
        use_large_prefix_tile=use_large_prefix_tile,
        fuse_output_norm=use_fused_norm,
        fp8_combine=fp8_combine,
    )


def ergo_ep_all_to_all_local(
    x_shard: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    expert_output_scale: jax.Array,
    rank: jax.Array,
    *,
    ep_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    expert_to_slot: tuple[int, ...],
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    axis_name: str = EP_AXIS_NAME,
    slot_map_override: jax.Array | None = None,
    num_slots: int | None = None,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
    dp_interleave: bool | None = None,
    dp_interleave_min_t_shard: int | None = None,
    tp_groups: tuple[tuple[int, ...], ...] | None = None,
    incond_shared_rs: bool | None = None,
    fuse_combine_reduce: bool | None = None,
    combine_t_chunk_256: bool | None = None,
    combine_fast: bool | None = None,
    gmm_mid_tiling: bool | None = None,
    gmm_scale_buf3: bool | None = None,
    fuse_gmm_relu2: bool | None = None,
    fuse_output_norm: bool | None = None,
    fuse_dispatch_gather: bool | None = None,
    fuse_retile_prefix: bool | None = None,
    expert_split2: bool | None = None,
    expert_split2_min_t_shard: int | None = None,
    dyn_replica: bool | None = None,
    dyn_replica_min_t_shard: int | None = None,
    recv_tier_2048: bool | None = None,
    fp8_dispatch: bool | None = None,
    fp8_combine: bool | None = None,
    fp8_dp: bool | None = None,
    x_full: jax.Array | None = None,
    shared_up_w: jax.Array | None = None,
    shared_down_w: jax.Array | None = None,
) -> Any:
    """Shard body: dispatch -> local GMM + output norm -> combine -> weighted sum."""
    if activation != "relu2_no_mul":
        raise NotImplementedError(
            f"Ergo EP all-to-all supports relu2_no_mul only, got {activation!r}"
        )
    if dp_interleave is True and dp_groups is None:
        raise ValueError("dp_interleave=True requires explicit dp_groups")
    shared_args = (x_full, shared_up_w, shared_down_w)
    has_shared = any(arg is not None for arg in shared_args)
    if has_shared and not all(arg is not None for arg in shared_args):
        raise ValueError(
            "x_full, shared_up_w, and shared_down_w must all be provided together"
        )
    use_incond_shared_rs = (
        bool(envs.VLLM_TPU_ERGO_EP_INCOND_SHARED_RS)
        if incond_shared_rs is None
        else bool(incond_shared_rs)
    )
    resolved_tp_groups = (
        _resolve_tp_peer_groups(
            ep_size=ep_size, dp_groups=dp_groups, tp_groups=tp_groups
        )
        if (has_shared and use_incond_shared_rs)
        else None
    )

    def _compute_shared_res() -> jax.Array:
        assert (
            x_full is not None and shared_up_w is not None and shared_down_w is not None
        )
        res = _shared_expert_partial(x_full, shared_up_w, shared_down_w)
        if resolved_tp_groups is not None:
            res = lax.psum_scatter(
                res,
                axis_name=axis_name,
                scatter_dimension=0,
                tiled=True,
                axis_index_groups=resolved_tp_groups,
            )
        return res

    use_gmm_mid_tiling = (
        bool(envs.VLLM_TPU_ERGO_EP_GMM_MID_TILING)
        if gmm_mid_tiling is None
        else gmm_mid_tiling
    )
    use_gmm_scale_buf3 = (
        bool(envs.VLLM_TPU_ERGO_EP_GMM_SCALE_BUF3)
        if gmm_scale_buf3 is None
        else gmm_scale_buf3
    )
    use_fuse_gmm_relu2 = (
        bool(envs.VLLM_TPU_ERGO_EP_GMM_FUSE_RELU2)
        if fuse_gmm_relu2 is None
        else fuse_gmm_relu2
    )
    scale_buf_count = 3 if use_gmm_scale_buf3 else 2
    t_shard, hidden_size = x_shard.shape
    use_large_prefix_tile = t_shard >= _PREFIX_LARGE_MIN_T_SHARD
    dp_size = len(dp_groups[0]) if dp_groups else 0
    idp_active = bool(dp_groups) if dp_interleave is None else bool(dp_interleave)
    min_t_shard = (
        _DP_INTERLEAVE_MIN_T_SHARD
        if dp_interleave_min_t_shard is None
        else dp_interleave_min_t_shard
    )
    use_dp_interleave = (
        idp_active
        and dp_groups is not None
        and dp_size > 1
        and t_shard > min_t_shard
        and t_shard % dp_size == 0
    )
    slot_map = (
        slot_map_override.reshape((-1, num_experts))
        if slot_map_override is not None
        else jnp.asarray(expert_to_slot, dtype=jnp.int32)
    )
    use_dyn_replica = (
        bool(envs.VLLM_TPU_ERGO_EP_DYN_REPLICA)
        if dyn_replica is None
        else bool(dyn_replica)
    )
    dr_min_t = (
        (
            _DYN_REPLICA_MIN_T_SHARD_64
            if envs.VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64
            else _DYN_REPLICA_MIN_T_SHARD
        )
        if dyn_replica_min_t_shard is None
        else int(dyn_replica_min_t_shard)
    )
    use_recv_tier_2048 = (
        bool(envs.VLLM_TPU_ERGO_EP_RECV_TIER_2048)
        if recv_tier_2048 is None
        else bool(recv_tier_2048)
    )
    act_dtype = x_shard.dtype
    # Dispatch and combine ship rows as int32 halves, (M, 2, hidden // 8 + 128),
    # so each half must split into four 128-lane column groups. The DP-only
    # exchange ships whole rows, (M, hidden // 4 + 128), and needs half that.
    fp8_halves_ok = (
        act_dtype == jnp.bfloat16 and hidden_size % (8 * _FP8_WIRE_LANE_ALIGN) == 0
    )
    fp8_rows_ok = (
        act_dtype == jnp.bfloat16 and hidden_size % (4 * _FP8_WIRE_LANE_ALIGN) == 0
    )
    use_fp8_dispatch = (
        bool(envs.VLLM_TPU_ERGO_EP_A2A_FP8_DISPATCH)
        if fp8_dispatch is None
        else bool(fp8_dispatch)
    ) and fp8_halves_ok
    use_fp8_combine = (
        bool(envs.VLLM_TPU_ERGO_EP_A2A_FP8_COMBINE)
        if fp8_combine is None
        else bool(fp8_combine)
    ) and fp8_halves_ok
    use_fp8_dp = (
        bool(envs.VLLM_TPU_ERGO_EP_A2A_FP8_DP) if fp8_dp is None else bool(fp8_dp)
    ) and fp8_rows_ok
    # The combine output norm only emits the FP8 wire when it splits rows into
    # halves, i.e. hidden > _RAGGED_A2A_CHUNK_COLS (see _apply_expert_output_norm);
    # below that the combine all-to-all silently stays BF16. Log what is in effect.
    logger.info_once(
        "Ergo EP all-to-all FP8 wire in effect | hidden=%d | dispatch=%s"
        " | combine=%s | dp=%s",
        hidden_size,
        use_fp8_dispatch,
        use_fp8_combine and hidden_size > _RAGGED_A2A_CHUNK_COLS,
        use_fp8_dp,
    )
    me = rank[0, 0]
    has_replicas = slot_map.ndim == 2 and slot_map.shape[0] > 1
    # Launch global_ec via async SC ragged_all_to_all before DP interleave so XLA LHS
    # can overlap it with both DP all-to-alls and sequence-parallel AG; global counts
    # across EP ranks are invariant to DP interleave.
    global_ec = (
        _compute_global_expert_counts(
            topk_ids,
            num_experts=num_experts,
            axis_name=axis_name,
            ep_size=ep_size,
            me=me,
        )
        if use_dyn_replica and has_replicas and t_shard >= dr_min_t
        else None
    )
    dp_kept_packed = False
    if use_dp_interleave:
        assert dp_groups is not None
        x_shard, topk_weights, topk_ids = _dp_interleave_inputs(
            x_shard,
            topk_weights,
            topk_ids,
            axis_name=axis_name,
            dp_groups=dp_groups,
            num_experts=num_experts,
            topk_weights_float32=topk_weights_float32,
            fp8_dp=use_fp8_dp,
            keep_packed_halves=use_fp8_dp and use_fp8_dispatch,
        )
        # Derive from what was actually returned: the helper falls back to the
        # BF16 exchange when the dtype or width does not fit the FP8 wire.
        dp_kept_packed = _is_fp8_halves_wire(x_shard)
    effective_slots = num_experts if num_slots is None else num_slots
    e_local = effective_slots // ep_size
    n_routes = t_shard * topk
    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)
    padded_hidden_size = w1.shape[1] * get_packing_factor(w1.dtype, rhs_quant_dtype)
    group_offset = jnp.array([0], dtype=jnp.int32)
    use_fused_dispatch = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER)
        if fuse_dispatch_gather is None
        else fuse_dispatch_gather
    )
    use_fused_retile = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX)
        if fuse_retile_prefix is None
        else fuse_retile_prefix
    )
    use_fused_norm = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM)
        if fuse_output_norm is None
        else fuse_output_norm
    )
    use_fused_combine = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE)
        if fuse_combine_reduce is None
        else fuse_combine_reduce
    )
    use_combine_t_chunk_256 = (
        bool(envs.VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256)
        if combine_t_chunk_256 is None
        else bool(combine_t_chunk_256)
    )
    use_combine_fast = (
        bool(envs.VLLM_TPU_ERGO_EP_COMBINE_FAST)
        if combine_fast is None
        else bool(combine_fast)
    )
    es2_enabled = (
        bool(envs.VLLM_TPU_ERGO_EP_EXPERT_SPLIT2)
        if expert_split2 is None
        else bool(expert_split2)
    )
    es2_min_t = (
        _EXPERT_SPLIT2_MIN_T_SHARD
        if expert_split2_min_t_shard is None
        else int(expert_split2_min_t_shard)
    )
    use_es2 = es2_enabled and t_shard >= es2_min_t and e_local >= 2

    def _run_local_compute(
        recv_buf: jax.Array,
        group_sizes: jax.Array,
        valid_count: jax.Array,
        tier_cap: int,
    ) -> jax.Array:
        return _run_local_moe_compute(
            recv_buf,
            group_sizes,
            valid_count,
            tier_cap=tier_cap,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            expert_output_scale=expert_output_scale,
            group_offset=group_offset,
            hidden_size=hidden_size,
            padded_hidden_size=padded_hidden_size,
            out_dtype=act_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            expert_output_norm_eps=expert_output_norm_eps,
            use_large_prefix_tile=use_large_prefix_tile,
            use_fused_retile=use_fused_retile,
            use_gmm_mid_tiling=use_gmm_mid_tiling,
            scale_buf_count=scale_buf_count,
            use_fuse_gmm_relu2=use_fuse_gmm_relu2,
            use_fused_norm=use_fused_norm,
            fp8_combine=use_fp8_combine,
        )

    if use_es2:
        e0_local = sum(1 for s in range(e_local) if ((s ^ (s >> 1)) & 1) == 0)
        e1_local = e_local - e0_local
        e0_full_cap = ep_size * t_shard * min(topk, e0_local)
        e1_full_cap = ep_size * t_shard * min(topk, e1_local)
        max_full_cap = max(e0_full_cap, e1_full_cap)
        split_dispatch = (
            min(e0_full_cap, e1_full_cap) >= _PREFIX_TILE_M
            and hidden_size > _RAGGED_A2A_CHUNK_COLS
            and hidden_size % 2 == 0
        )
        es2 = _prepare_es2_routing(
            x_shard,
            topk_ids,
            slot_map,
            ep_size=ep_size,
            num_experts=num_experts,
            e_local=e_local,
            effective_slots=effective_slots,
            topk=topk,
            axis_name=axis_name,
            me=me,
            split_dispatch=split_dispatch,
            fuse_dispatch_gather=use_fused_dispatch,
            dyn_replica=use_dyn_replica,
            dyn_replica_min_t_shard=dr_min_t,
            global_ec=global_ec,
            fp8_dispatch=use_fp8_dispatch,
            already_packed=dp_kept_packed,
        )

        def run_es2_tier(
            _unused: None = None, *, tier_cap: int
        ) -> jax.Array | tuple[jax.Array, jax.Array]:
            cap0 = min(tier_cap, e0_full_cap)
            cap1 = min(tier_cap, e1_full_cap)
            recv_0 = lax.ragged_all_to_all(
                es2.dispatch_buf,
                jnp.empty(
                    (cap0, *es2.dispatch_buf.shape[1:]), dtype=es2.dispatch_buf.dtype
                ),
                es2.input_offsets_0,
                es2.send_sizes_0,
                es2.output_offsets_0,
                es2.recv_sizes_0,
                axis_name=axis_name,
            )
            recv_1 = lax.ragged_all_to_all(
                es2.dispatch_buf,
                jnp.empty(
                    (cap1, *es2.dispatch_buf.shape[1:]), dtype=es2.dispatch_buf.dtype
                ),
                es2.input_offsets_1,
                es2.send_sizes_1,
                es2.output_offsets_1,
                es2.recv_sizes_1,
                axis_name=axis_name,
            )
            normed_0 = _run_local_compute(
                recv_0, es2.group_sizes_0, es2.valid_count_0, cap0
            )
            comb_0 = lax.ragged_all_to_all(
                normed_0,
                jnp.empty((n_routes, *normed_0.shape[1:]), dtype=normed_0.dtype),
                es2.input_offsets_2_0,
                es2.recv_sizes_0,
                es2.output_offsets_2_0,
                es2.send_sizes_0,
                axis_name=axis_name,
            )
            normed_1 = _run_local_compute(
                recv_1, es2.group_sizes_1, es2.valid_count_1, cap1
            )
            comb_1 = lax.ragged_all_to_all(
                normed_1,
                jnp.empty((n_routes, *normed_1.shape[1:]), dtype=normed_1.dtype),
                es2.input_offsets_2_1,
                es2.recv_sizes_1,
                es2.output_offsets_2_1,
                es2.send_sizes_1,
                axis_name=axis_name,
            )
            out_0 = _reduce_combine_outputs(
                comb_0,
                es2.inv_perm_0,
                es2.valid_0_2d,
                topk_weights,
                t_shard=t_shard,
                topk=topk,
                hidden_size=hidden_size,
                topk_weights_float32=topk_weights_float32,
                out_dtype=jnp.float32,
                fuse_combine_reduce=use_fused_combine,
                combine_t_chunk_256=use_combine_t_chunk_256,
                combine_fast=use_combine_fast,
            )
            shared_res = _compute_shared_res() if has_shared else None
            out_1 = _reduce_combine_outputs(
                comb_1,
                es2.inv_perm_1,
                es2.valid_1_2d,
                topk_weights,
                t_shard=t_shard,
                topk=topk,
                hidden_size=hidden_size,
                topk_weights_float32=topk_weights_float32,
                out_dtype=jnp.float32,
                fuse_combine_reduce=use_fused_combine,
                combine_t_chunk_256=use_combine_t_chunk_256,
                combine_fast=use_combine_fast,
            )
            out_joined = (out_0 + out_1).astype(act_dtype)
            if shared_res is not None:
                return out_joined, shared_res
            return out_joined

        es2_tiers = _select_recv_capacity_tiers(
            max_full_cap,
            min_cap=_PREFIX_TILE_M if split_dispatch else 0,
            include_2048=use_recv_tier_2048,
        )
        if len(es2_tiers) == 1:
            es2_res = run_es2_tier(tier_cap=es2_tiers[0])
        else:
            max_recv = jnp.maximum(es2.max_recv_0, es2.max_recv_1)
            branch_idx = _select_tier_branch_idx(max_recv, es2_tiers)
            es2_res = lax.switch(
                branch_idx,
                [functools.partial(run_es2_tier, tier_cap=c) for c in es2_tiers],
                None,
            )
        if has_shared:
            assert isinstance(es2_res, tuple)
            out_shard, shared_partial = es2_res
        else:
            assert not isinstance(es2_res, tuple)
            out_shard = es2_res
            shared_partial = None
    else:
        (
            perm,
            inv_perm,
            valid_2d,
            all_counts,
            all_send_offsets,
            dst_offsets_by_dst_e_src,
        ) = compute_a2a_routing_tables(
            topk_ids,
            slot_map,
            ep_size,
            num_experts,
            axis_name,
            num_slots=effective_slots,
            topk=topk,
            me=me,
            dyn_replica=use_dyn_replica,
            dyn_replica_min_t_shard=dr_min_t,
            global_ec=global_ec,
        )

        input_offsets_1 = lax.dynamic_slice(
            all_send_offsets, (me, 0), (1, effective_slots)
        ).reshape((effective_slots,))
        send_sizes_1 = lax.dynamic_slice(
            all_counts, (me, 0), (1, effective_slots)
        ).reshape((effective_slots,))
        output_offsets_1 = lax.dynamic_slice(
            dst_offsets_by_dst_e_src, (0, 0, me), (ep_size, e_local, 1)
        ).reshape((effective_slots,))
        recv_sizes_1 = lax.dynamic_slice(
            all_counts, (0, me * e_local), (ep_size, e_local)
        ).reshape((effective_slots,))

        # Distinct top-k experts per token (and at most one copy per rank) bound any
        # rank's received rows to global_tokens * min(topk, e_local) without dropping.
        full_recv_capacity = ep_size * t_shard * min(topk, e_local)
        split_dispatch = (
            full_recv_capacity > _PREFIX_TILE_M
            and hidden_size > _RAGGED_A2A_CHUNK_COLS
            and hidden_size % 2 == 0
        )
        # Compute token index directly from sorted route index:
        # pair_tok[perm] == perm // topk, avoiding a gather on SC.
        tok_idx = perm // topk
        dispatch_buf = _prepare_dispatch_buffer(
            x_shard,
            tok_idx,
            split_dispatch=split_dispatch,
            fuse_dispatch_gather=use_fused_dispatch,
            fp8_dispatch=use_fp8_dispatch,
            already_packed=dp_kept_packed,
        )

        group_sizes = lax.dynamic_slice(
            all_counts, (0, me * e_local), (ep_size, e_local)
        ).sum(axis=0, dtype=jnp.int32)
        valid_count = group_sizes.sum(dtype=jnp.int32)

        input_offsets_2 = (
            lax.dynamic_slice(
                dst_offsets_by_dst_e_src, (me, 0, 0), (1, e_local, ep_size)
            )
            .reshape((e_local, ep_size))
            .T.reshape((effective_slots,))
        )
        output_offsets_2 = lax.dynamic_slice(
            all_send_offsets, (0, me * e_local), (ep_size, e_local)
        ).reshape((effective_slots,))

        def run_tier(
            _unused: None = None, *, tier_cap: int
        ) -> jax.Array | tuple[jax.Array, jax.Array]:
            recv_buf = lax.ragged_all_to_all(
                dispatch_buf,
                jnp.empty(
                    (tier_cap, *dispatch_buf.shape[1:]), dtype=dispatch_buf.dtype
                ),
                input_offsets_1,
                send_sizes_1,
                output_offsets_1,
                recv_sizes_1,
                axis_name=axis_name,
            )
            normed = _run_local_compute(recv_buf, group_sizes, valid_count, tier_cap)
            combine_res = lax.ragged_all_to_all(
                normed,
                jnp.empty((n_routes, *normed.shape[1:]), dtype=normed.dtype),
                input_offsets_2,
                recv_sizes_1,
                output_offsets_2,
                send_sizes_1,
                axis_name=axis_name,
            )
            if has_shared:
                return combine_res, _compute_shared_res()
            return combine_res

        tiers = _select_recv_capacity_tiers(
            full_recv_capacity,
            min_cap=_PREFIX_TILE_M if split_dispatch else 0,
            include_2048=use_recv_tier_2048,
        )
        if len(tiers) == 1:
            tier_res = run_tier(tier_cap=tiers[0])
        else:
            recv_by_rank = all_counts.reshape((ep_size, ep_size, e_local)).sum(
                axis=(0, 2), dtype=jnp.int32
            )
            max_recv = jnp.max(recv_by_rank)
            branch_idx = _select_tier_branch_idx(max_recv, tiers)
            tier_res = lax.switch(
                branch_idx,
                [functools.partial(run_tier, tier_cap=c) for c in tiers],
                None,
            )
        if has_shared:
            assert isinstance(tier_res, tuple)
            combine_out, shared_partial = tier_res
        else:
            assert not isinstance(tier_res, tuple)
            combine_out = tier_res
            shared_partial = None

        out_shard = _reduce_combine_outputs(
            combine_out,
            inv_perm,
            valid_2d,
            topk_weights,
            t_shard=t_shard,
            topk=topk,
            hidden_size=hidden_size,
            topk_weights_float32=topk_weights_float32,
            out_dtype=act_dtype,
            fuse_combine_reduce=use_fused_combine,
            combine_t_chunk_256=use_combine_t_chunk_256,
            combine_fast=use_combine_fast,
        )
    if use_dp_interleave:
        assert dp_groups is not None
        if use_fp8_dp and use_fp8_combine:
            out_packed = fp8_wire.b32_pack_s32_2d(
                out_shard, lane_align=_FP8_WIRE_LANE_ALIGN
            )
            out_packed = _dp_all_to_all(
                out_packed, axis_name=axis_name, dp_groups=dp_groups
            )
            out_shard = fp8_wire.b32_unpack_s32_2d(
                out_packed, lane_align=_FP8_WIRE_LANE_ALIGN, out_dtype=act_dtype
            )
        else:
            out_shard = _dp_all_to_all(
                out_shard, axis_name=axis_name, dp_groups=dp_groups
            )
    if shared_partial is not None:
        return out_shard, shared_partial
    return out_shard


def ergo_ep_all_to_all(
    x_shard: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    expert_output_scale: jax.Array,
    rank: jax.Array,
    *,
    mesh: Any,
    ep_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    expert_to_slot: tuple[int, ...],
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    axis_name: str = EP_AXIS_NAME,
    slot_map_override: jax.Array | None = None,
    num_slots: int | None = None,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
    dp_interleave: bool | None = None,
    dp_interleave_min_t_shard: int | None = None,
    tp_groups: tuple[tuple[int, ...], ...] | None = None,
    incond_shared_rs: bool | None = None,
    fuse_combine_reduce: bool | None = None,
    combine_t_chunk_256: bool | None = None,
    combine_fast: bool | None = None,
    gmm_mid_tiling: bool | None = None,
    gmm_scale_buf3: bool | None = None,
    fuse_gmm_relu2: bool | None = None,
    fuse_output_norm: bool | None = None,
    fuse_dispatch_gather: bool | None = None,
    fuse_retile_prefix: bool | None = None,
    expert_split2: bool | None = None,
    expert_split2_min_t_shard: int | None = None,
    dyn_replica: bool | None = None,
    dyn_replica_min_t_shard: int | None = None,
    recv_tier_2048: bool | None = None,
    fp8_dispatch: bool | None = None,
    fp8_combine: bool | None = None,
    fp8_dp: bool | None = None,
    x_full: jax.Array | None = None,
    shared_up_w: jax.Array | None = None,
    shared_down_w: jax.Array | None = None,
) -> Any:
    """Run ``ergo_ep_all_to_all_local`` under ``jax.shard_map`` over ``mesh``."""
    spec = PartitionSpec(axis_name)
    has_scales = w1_scale is not None and w2_scale is not None
    has_slot_map = slot_map_override is not None
    shared_args = (x_full, shared_up_w, shared_down_w)
    has_shared = any(arg is not None for arg in shared_args)
    if has_shared and not all(arg is not None for arg in shared_args):
        raise ValueError(
            "x_full, shared_up_w, and shared_down_w must all be provided together"
        )
    common_kw: _LocalA2AKw = {
        "ep_size": ep_size,
        "num_experts": num_experts,
        "topk": topk,
        "activation": activation,
        "expert_to_slot": expert_to_slot,
        "rhs_quant_dtype": rhs_quant_dtype,
        "topk_weights_float32": topk_weights_float32,
        "expert_output_norm_eps": expert_output_norm_eps,
        "axis_name": axis_name,
        "num_slots": num_slots,
        "dp_groups": dp_groups,
        "dp_interleave": dp_interleave,
        "dp_interleave_min_t_shard": dp_interleave_min_t_shard,
        "tp_groups": tp_groups,
        "incond_shared_rs": incond_shared_rs,
        "fuse_combine_reduce": fuse_combine_reduce,
        "combine_t_chunk_256": combine_t_chunk_256,
        "combine_fast": combine_fast,
        "gmm_mid_tiling": gmm_mid_tiling,
        "gmm_scale_buf3": gmm_scale_buf3,
        "fuse_gmm_relu2": fuse_gmm_relu2,
        "fuse_output_norm": fuse_output_norm,
        "fuse_dispatch_gather": fuse_dispatch_gather,
        "fuse_retile_prefix": fuse_retile_prefix,
        "expert_split2": expert_split2,
        "expert_split2_min_t_shard": expert_split2_min_t_shard,
        "dyn_replica": dyn_replica,
        "dyn_replica_min_t_shard": dyn_replica_min_t_shard,
        "recv_tier_2048": recv_tier_2048,
        "fp8_dispatch": fp8_dispatch,
        "fp8_combine": fp8_combine,
        "fp8_dp": fp8_dp,
    }

    base_args: tuple[jax.Array, ...] = (
        (
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
        )
        if has_scales
        else (
            x_shard,
            w1,
            w2,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
        )
    )
    if has_scales:
        assert w1_scale is not None and w2_scale is not None
    extra_args: list[jax.Array] = []
    if slot_map_override is not None:
        extra_args.append(slot_map_override)
    if has_shared:
        assert (
            x_full is not None and shared_up_w is not None and shared_down_w is not None
        )
        extra_args.extend((x_full, shared_up_w, shared_down_w))
    args = (*base_args, *extra_args)

    def body(*shard_args: jax.Array) -> Any:
        base_n = 9 if has_scales else 7
        if has_scales:
            xs, w1_l, w2_l, w1s_l, w2s_l, tw, ti, eos, r = shard_args[:9]
        else:
            xs, w1_l, w2_l, tw, ti, eos, r = shard_args[:7]
            w1s_l = w2s_l = None
        idx = base_n
        sm_override = shard_args[idx] if has_slot_map else None
        if has_slot_map:
            idx += 1
        if has_shared:
            xf, shu, shd = shard_args[idx], shard_args[idx + 1], shard_args[idx + 2]
            return ergo_ep_all_to_all_local(
                xs,
                w1_l,
                w2_l,
                w1s_l,
                w2s_l,
                tw,
                ti,
                eos,
                r,
                slot_map_override=sm_override,
                x_full=xf,
                shared_up_w=shu,
                shared_down_w=shd,
                **common_kw,
            )
        return ergo_ep_all_to_all_local(
            xs,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            tw,
            ti,
            eos,
            r,
            slot_map_override=sm_override,
            **common_kw,
        )

    out_specs: Any = (spec, spec) if has_shared else spec
    sm = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * len(args),
        out_specs=out_specs,
        check_vma=False,
    )
    return sm(*args)


def _build_ergo_ep_a2a_op(
    mesh: Any,
    *,
    ep_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    expert_to_slot: tuple[int, ...],
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    has_scales: bool,
    use_slot_map_input: bool = False,
    num_slots: int | None = None,
    slot_map_copies: int = 1,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
    dp_interleave_min_t_shard: int = _DP_INTERLEAVE_MIN_T_SHARD,
    tp_groups: tuple[tuple[int, ...], ...] | None = None,
    incond_shared_rs: bool = False,
    fuse_combine_reduce: bool = False,
    combine_t_chunk_256: bool = False,
    combine_fast: bool = False,
    gmm_mid_tiling: bool = False,
    gmm_scale_buf3: bool = False,
    fuse_gmm_relu2: bool = False,
    fuse_output_norm: bool = False,
    fuse_dispatch_gather: bool = False,
    fuse_retile_prefix: bool = False,
    expert_split2: bool = False,
    expert_split2_min_t_shard: int = _EXPERT_SPLIT2_MIN_T_SHARD,
    dyn_replica: bool = False,
    dyn_replica_min_t_shard: int = _DYN_REPLICA_MIN_T_SHARD,
    recv_tier_2048: bool = False,
    fp8_dispatch: bool = False,
    fp8_combine: bool = False,
    fp8_dp: bool = False,
    include_shared_expert: bool = False,
) -> Callable[..., Any]:
    effective_slots = num_experts if num_slots is None else num_slots
    copies_key = slot_map_copies if use_slot_map_input else 0
    idp_min_key = dp_interleave_min_t_shard if dp_groups is not None else 0
    es2_min_key = expert_split2_min_t_shard if expert_split2 else 0
    dyn_replica_key = (
        dyn_replica if (use_slot_map_input and slot_map_copies > 1) else False
    )
    dr_min_key = dyn_replica_min_t_shard if dyn_replica_key else 0
    combine_t256_key = combine_t_chunk_256 if fuse_combine_reduce else False
    combine_fast_key = combine_fast if fuse_combine_reduce else False
    resolved_tp_groups = (
        _resolve_tp_peer_groups(
            ep_size=ep_size, dp_groups=dp_groups, tp_groups=tp_groups
        )
        if (include_shared_expert and incond_shared_rs)
        else None
    )
    incond_rs_key = resolved_tp_groups is not None
    key = (
        ep_size,
        num_experts,
        effective_slots,
        topk,
        activation,
        expert_to_slot,
        rhs_quant_dtype,
        topk_weights_float32,
        expert_output_norm_eps,
        has_scales,
        use_slot_map_input,
        copies_key,
        dp_groups,
        idp_min_key,
        fuse_combine_reduce,
        combine_t256_key,
        combine_fast_key,
        gmm_mid_tiling,
        gmm_scale_buf3,
        fuse_gmm_relu2,
        fuse_output_norm,
        fuse_dispatch_gather,
        fuse_retile_prefix,
        expert_split2,
        es2_min_key,
        dyn_replica_key,
        dr_min_key,
        recv_tier_2048,
        fp8_dispatch,
        fp8_combine,
        fp8_dp,
        include_shared_expert,
        incond_rs_key,
        resolved_tp_groups,
    )
    cached = _OPS.get(key)
    if cached is not None:
        return cached

    name = ERGO_EP_A2A_OP_NAME if not _OPS else f"{ERGO_EP_A2A_OP_NAME}_{len(_OPS)}"
    kw: _A2AKw = {
        "mesh": mesh,
        "ep_size": ep_size,
        "num_experts": num_experts,
        "topk": topk,
        "activation": activation,
        "expert_to_slot": expert_to_slot,
        "rhs_quant_dtype": rhs_quant_dtype,
        "topk_weights_float32": topk_weights_float32,
        "expert_output_norm_eps": expert_output_norm_eps,
        "num_slots": effective_slots,
        "dp_groups": dp_groups,
        "dp_interleave_min_t_shard": dp_interleave_min_t_shard,
        "tp_groups": resolved_tp_groups,
        "incond_shared_rs": incond_rs_key,
        "fuse_combine_reduce": fuse_combine_reduce,
        "combine_t_chunk_256": combine_t_chunk_256,
        "combine_fast": combine_fast,
        "gmm_mid_tiling": gmm_mid_tiling,
        "gmm_scale_buf3": gmm_scale_buf3,
        "fuse_gmm_relu2": fuse_gmm_relu2,
        "fuse_output_norm": fuse_output_norm,
        "fuse_dispatch_gather": fuse_dispatch_gather,
        "fuse_retile_prefix": fuse_retile_prefix,
        "expert_split2": expert_split2,
        "expert_split2_min_t_shard": expert_split2_min_t_shard,
        "dyn_replica": dyn_replica,
        "dyn_replica_min_t_shard": dyn_replica_min_t_shard,
        "recv_tier_2048": recv_tier_2048,
        "fp8_dispatch": fp8_dispatch,
        "fp8_combine": fp8_combine,
        "fp8_dp": fp8_dp,
    }

    def run_bf16(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            **kw,
        )

    def run_bf16_slot_map(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        slot_map: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            slot_map_override=slot_map,
            **kw,
        )

    def run_mxfp4(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            **kw,
        )

    def run_mxfp4_slot_map(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        slot_map: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            slot_map_override=slot_map,
            **kw,
        )

    def run_bf16_shared(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        x_full: jax.Array,
        shared_up_w: jax.Array,
        shared_down_w: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            x_full=x_full,
            shared_up_w=shared_up_w,
            shared_down_w=shared_down_w,
            **kw,
        )

    def run_bf16_slot_map_shared(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        slot_map: jax.Array,
        x_full: jax.Array,
        shared_up_w: jax.Array,
        shared_down_w: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            slot_map_override=slot_map,
            x_full=x_full,
            shared_up_w=shared_up_w,
            shared_down_w=shared_down_w,
            **kw,
        )

    def run_mxfp4_shared(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        x_full: jax.Array,
        shared_up_w: jax.Array,
        shared_down_w: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            x_full=x_full,
            shared_up_w=shared_up_w,
            shared_down_w=shared_down_w,
            **kw,
        )

    def run_mxfp4_slot_map_shared(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        slot_map: jax.Array,
        x_full: jax.Array,
        shared_up_w: jax.Array,
        shared_down_w: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            slot_map_override=slot_map,
            x_full=x_full,
            shared_up_w=shared_up_w,
            shared_down_w=shared_down_w,
            **kw,
        )

    spec = PartitionSpec(EP_AXIS_NAME)
    num_inputs = (
        (9 if has_scales else 7)
        + (1 if use_slot_map_input else 0)
        + (3 if include_shared_expert else 0)
    )
    if include_shared_expert:
        if has_scales:
            op_fn: Any = (
                run_mxfp4_slot_map_shared if use_slot_map_input else run_mxfp4_shared
            )
        else:
            op_fn = run_bf16_slot_map_shared if use_slot_map_input else run_bf16_shared
    elif has_scales:
        op_fn = run_mxfp4_slot_map if use_slot_map_input else run_mxfp4
    else:
        op_fn = run_bf16_slot_map if use_slot_map_input else run_bf16
    op = jax_op(
        name,
        op_fn,
        mesh=mesh,
        input_partition_specs=cast(Any, (spec,) * num_inputs),
        output_partition_specs=cast(
            Any, (spec, spec) if include_shared_expert else spec
        ),
    )
    if include_shared_expert:
        if incond_rs_key:

            def _fake_shared(x_shard: torch.Tensor, *_args: Any, **_kwargs: Any):
                return torch.empty_like(x_shard), torch.empty_like(x_shard)

        else:
            # `shared_inputs = (x_full, shared_up_w, shared_down_w)` sits at the
            # tail of `_args` after `x_shard`.
            x_full_idx = num_inputs - 4

            def _fake_shared(x_shard: torch.Tensor, *_args: Any, **_kwargs: Any):
                return torch.empty_like(x_shard), torch.empty_like(_args[x_full_idx])

        op.register_fake(_fake_shared)
    else:
        op.register_fake(lambda x_shard, *_args, **_kwargs: torch.empty_like(x_shard))
    _OPS[key] = op
    return op


def get_rank_buffer(mesh_index: int, device: torch.device) -> torch.Tensor:
    """Return a cached ``(1, 1)`` int32 tensor holding this rank's EP mesh index."""
    key = (mesh_index, str(device))
    buf = _RANK_BUFFERS.get(key)
    if buf is None:
        buf = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
        _RANK_BUFFERS[key] = buf
    return buf


def build_slot_map_buffer(
    ep_size: int,
    num_experts: int,
    logical_expert_to_slot: Sequence[int] | Sequence[Sequence[int]],
    device: torch.device,
    *,
    num_slots: int | None = None,
) -> torch.Tensor:
    """Build ``(1, num_experts)`` or ``(1, num_copies, num_experts)`` slot map."""
    order = ep_rank_order()
    if logical_expert_to_slot and isinstance(logical_expert_to_slot[0], Sequence):
        rows = [
            list(
                build_expert_to_slot_map(
                    ep_size,
                    num_experts,
                    order,
                    cast(Sequence[int], row),
                    num_slots=num_slots,
                )
            )
            for row in logical_expert_to_slot
        ]
        return torch.tensor([rows], dtype=torch.int32, device=device)
    slot_map = build_expert_to_slot_map(
        ep_size,
        num_experts,
        order,
        cast(Sequence[int], logical_expert_to_slot),
        num_slots=num_slots,
    )
    return torch.tensor([list(slot_map)], dtype=torch.int32, device=device)


def prebuild_ergo_ep_all_to_all(
    *,
    num_experts: int,
    topk: int,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    has_scales: bool,
    device: torch.device,
    use_slot_map_input: bool = False,
    num_slots: int | None = None,
    slot_map_copies: int = 1,
    dp_interleave: bool | None = None,
    dp_size: int | None = None,
    dp_interleave_min_t_shard: int | None = None,
    fuse_combine_reduce: bool | None = None,
    combine_t_chunk_256: bool | None = None,
    combine_fast: bool | None = None,
    gmm_mid_tiling: bool | None = None,
    gmm_scale_buf3: bool | None = None,
    fuse_gmm_relu2: bool | None = None,
    fuse_output_norm: bool | None = None,
    fuse_dispatch_gather: bool | None = None,
    fuse_retile_prefix: bool | None = None,
    expert_split2: bool | None = None,
    expert_split2_min_t_shard: int | None = None,
    dyn_replica: bool | None = None,
    dyn_replica_min_t_shard: int | None = None,
    recv_tier_2048: bool | None = None,
    fp8_dispatch: bool | None = None,
    fp8_combine: bool | None = None,
    fp8_dp: bool | None = None,
    include_shared_expert: bool = False,
    incond_shared_rs: bool | None = None,
) -> tuple[Callable[..., Any], torch.Tensor] | None:
    """Resolve ``ep_mesh`` outside compile tracing and build the Ergo A2A op."""
    mesh = build_ep_mesh()
    if mesh is None:
        return None
    ep_size = int(mesh.shape[EP_AXIS_NAME])
    mesh_index = ep_mesh_index()
    assert mesh_index is not None
    order = ep_rank_order()
    expert_to_slot = build_expert_to_slot_map(ep_size, num_experts, order)
    effective_slots = num_experts if num_slots is None else num_slots
    use_idp = (
        bool(envs.VLLM_TPU_ERGO_EP_DP_INTERLEAVE)
        if dp_interleave is None
        else bool(dp_interleave)
    )
    resolved_dp_size = _resolve_dp_world_size() if dp_size is None else int(dp_size)
    dp_groups = (
        build_dp_peer_groups(ep_size, resolved_dp_size, order)
        if (use_idp and resolved_dp_size > 1)
        else None
    )
    idp_min_t = (
        int(envs.VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD)
        if dp_interleave_min_t_shard is None
        else int(dp_interleave_min_t_shard)
    )
    use_fused_combine = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE)
        if fuse_combine_reduce is None
        else fuse_combine_reduce
    )
    use_combine_t_chunk_256 = (
        bool(envs.VLLM_TPU_ERGO_EP_COMBINE_T_CHUNK_256)
        if combine_t_chunk_256 is None
        else bool(combine_t_chunk_256)
    )
    use_combine_fast = (
        bool(envs.VLLM_TPU_ERGO_EP_COMBINE_FAST)
        if combine_fast is None
        else bool(combine_fast)
    )
    use_gmm_mid_tiling = (
        bool(envs.VLLM_TPU_ERGO_EP_GMM_MID_TILING)
        if gmm_mid_tiling is None
        else bool(gmm_mid_tiling)
    )
    use_gmm_scale_buf3 = (
        bool(envs.VLLM_TPU_ERGO_EP_GMM_SCALE_BUF3)
        if gmm_scale_buf3 is None
        else bool(gmm_scale_buf3)
    )
    use_fuse_gmm_relu2 = (
        bool(envs.VLLM_TPU_ERGO_EP_GMM_FUSE_RELU2)
        if fuse_gmm_relu2 is None
        else bool(fuse_gmm_relu2)
    )
    use_fused_norm = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_OUTPUT_NORM)
        if fuse_output_norm is None
        else fuse_output_norm
    )
    use_fused_dispatch = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_DISPATCH_GATHER)
        if fuse_dispatch_gather is None
        else fuse_dispatch_gather
    )
    use_fused_retile = (
        bool(envs.VLLM_TPU_ERGO_EP_FUSE_RETILE_PREFIX)
        if fuse_retile_prefix is None
        else fuse_retile_prefix
    )
    use_es2 = (
        bool(envs.VLLM_TPU_ERGO_EP_EXPERT_SPLIT2)
        if expert_split2 is None
        else bool(expert_split2)
    )
    es2_min_t = (
        _EXPERT_SPLIT2_MIN_T_SHARD
        if expert_split2_min_t_shard is None
        else int(expert_split2_min_t_shard)
    )
    use_dyn_replica = (
        bool(envs.VLLM_TPU_ERGO_EP_DYN_REPLICA)
        if dyn_replica is None
        else bool(dyn_replica)
    )
    dr_min_t = (
        (
            _DYN_REPLICA_MIN_T_SHARD_64
            if envs.VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64
            else _DYN_REPLICA_MIN_T_SHARD
        )
        if dyn_replica_min_t_shard is None
        else int(dyn_replica_min_t_shard)
    )
    use_recv_tier_2048 = (
        bool(envs.VLLM_TPU_ERGO_EP_RECV_TIER_2048)
        if recv_tier_2048 is None
        else bool(recv_tier_2048)
    )
    use_fp8_dispatch = (
        bool(envs.VLLM_TPU_ERGO_EP_A2A_FP8_DISPATCH)
        if fp8_dispatch is None
        else bool(fp8_dispatch)
    )
    use_fp8_combine = (
        bool(envs.VLLM_TPU_ERGO_EP_A2A_FP8_COMBINE)
        if fp8_combine is None
        else bool(fp8_combine)
    )
    use_fp8_dp = (
        bool(envs.VLLM_TPU_ERGO_EP_A2A_FP8_DP) if fp8_dp is None else bool(fp8_dp)
    )
    use_incond_shared_rs = (
        bool(envs.VLLM_TPU_ERGO_EP_INCOND_SHARED_RS)
        if incond_shared_rs is None
        else bool(incond_shared_rs)
    )
    tp_size = ep_size // resolved_dp_size if resolved_dp_size > 0 else ep_size
    tp_groups = (
        build_tp_peer_groups(ep_size, resolved_dp_size, order)
        if (include_shared_expert and use_incond_shared_rs and tp_size > 1)
        else None
    )
    op = _build_ergo_ep_a2a_op(
        mesh,
        ep_size=ep_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        expert_to_slot=expert_to_slot,
        rhs_quant_dtype=rhs_quant_dtype,
        topk_weights_float32=topk_weights_float32,
        expert_output_norm_eps=expert_output_norm_eps,
        has_scales=has_scales,
        use_slot_map_input=use_slot_map_input,
        num_slots=effective_slots,
        slot_map_copies=slot_map_copies,
        dp_groups=dp_groups,
        dp_interleave_min_t_shard=idp_min_t,
        tp_groups=tp_groups,
        incond_shared_rs=use_incond_shared_rs,
        fuse_combine_reduce=use_fused_combine,
        combine_t_chunk_256=use_combine_t_chunk_256,
        combine_fast=use_combine_fast,
        gmm_mid_tiling=use_gmm_mid_tiling,
        gmm_scale_buf3=use_gmm_scale_buf3,
        fuse_gmm_relu2=use_fuse_gmm_relu2,
        fuse_output_norm=use_fused_norm,
        fuse_dispatch_gather=use_fused_dispatch,
        fuse_retile_prefix=use_fused_retile,
        expert_split2=use_es2,
        expert_split2_min_t_shard=es2_min_t,
        dyn_replica=use_dyn_replica,
        dyn_replica_min_t_shard=dr_min_t,
        recv_tier_2048=use_recv_tier_2048,
        fp8_dispatch=use_fp8_dispatch,
        fp8_combine=use_fp8_combine,
        fp8_dp=use_fp8_dp,
        include_shared_expert=include_shared_expert,
    )
    rank_buf = get_rank_buffer(mesh_index, device)
    logger.info_once(
        "Ergo EP all-to-all armed | ep=%d | experts=%d | slots=%d | topk=%d"
        " | mxfp4=%s | slot_map=%s | dp_interleave=%s (dp=%d, min_t=%d)"
        " | fuse_combine=%s (t256=%s, fast=%s) | gmm_mid=%s | scale_buf3=%s"
        " | fuse_relu2=%s | fuse_norm=%s | fuse_dispatch=%s | fuse_retile=%s"
        " | es2=%s (min_t=%d) | dyn_replica=%s (min_t=%d) | recv_tier_2048=%s"
        " | fp8_wire_requested=(disp=%s, comb=%s, dp=%s)"
        " | overlap_shared=%s (incond_rs=%s)",
        ep_size,
        num_experts,
        effective_slots,
        topk,
        has_scales,
        use_slot_map_input,
        dp_groups is not None,
        resolved_dp_size,
        idp_min_t,
        use_fused_combine,
        use_combine_t_chunk_256,
        use_combine_fast,
        use_gmm_mid_tiling,
        use_gmm_scale_buf3,
        use_fuse_gmm_relu2,
        use_fused_norm,
        use_fused_dispatch,
        use_fused_retile,
        use_es2,
        es2_min_t,
        use_dyn_replica,
        dr_min_t,
        use_recv_tier_2048,
        use_fp8_dispatch,
        use_fp8_combine,
        use_fp8_dp,
        include_shared_expert,
        tp_groups is not None,
    )
    return op, rank_buf
