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
"""Fused MoE MLP with overlapped remote-DMA scatter and optional owner tail.

Each routed expert tile runs gate/up and down projections through the shared
``gmm_v2_mlp`` primitives into a double-buffered VMEM stage, then launches
local and remote DMAs directly into each owner's receive buffer while the next
expert streams in. When ``inputs.tail`` is supplied, each rank also runs a
fused owner-combine tail that weights and sums its owned tokens in float32 and
pushes completed blocks to TP peers.

Source provenance: adapted from vllm-project/vllm-torchtpu#2821 (Yin Lin).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, Protocol, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    MetadataRef,
    _get_lhs_sublane_size,
    align_to,
    fill_metadata,
    get_cost_estimate,
)
from vllm_torchtpu.kernels.megablox.gmm_v2_mlp import (
    MlpConfigs,
    MlpOptions,
    MlpWeights,
    _AsyncCopy,
    _build_mlp_configs,
    _mlp_accumulate_block,
    _mlp_compiler_vmem_limit_bytes,
    _mlp_compute_bucket_idx,
    _mlp_find_first_group,
    _mlp_options_valid,
    _mlp_prefetch_first_group,
    _mlp_row_mask,
    _mlp_run_up_parts,
    _mlp_shapes_valid,
    _mlp_tile_metadata,
    _mlp_transfer_down,
    _mlp_vmem_bytes,
    _mlp_vmem_limit_bytes,
    _MlpBlockSlice,
    _MlpGroupFlow,
    _MlpIndexMaps,
    _MlpInputRefs,
    _MlpScalarRefs,
    _MlpScratchRefs,
    _MlpStepContext,
    _MlpTileWindow,
    _MlpTransferRefs,
    _run_async_copies,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_ArrayOrStruct = jax.Array | jax.ShapeDtypeStruct

# Distinct barrier semaphore IDs for full-size (7) and capacity (8) scatter
# launches, separate from IDs 0-6 used by other collective kernels in this repo.
SCATTER_FULL_COLLECTIVE_ID: int = 7
SCATTER_CAPACITY_COLLECTIVE_ID: int = 8

# Sublanes per packed bfloat16 output row: each row of width H is laid out as
# [16, H // 16] whole tiles so arbitrary row offsets stay tile-aligned for DMA.
SCATTER_ROW_SUBLANES: int = 16
_SCATTER_ROW_LANES: int = 128
_LHS_NDIM: int = 2
_WEIGHT_NDIM: int = 3
_SCATTER_STAGE_SLOTS: int = 2
_SCATTER_IN_FLIGHT_SLOTS: int = 4
_EXTRA_NUM_SEMS: int = 3
_EXTRA_COUNTS_LEN: int = 2
_OWNER_TAIL_NUM_SEMS: int = 7
_OWNER_TAIL_PAIR_AXES: int = 2
# Candidate owned-token chunk sizes per double-buffered stage slot: capped at 4
# so typical decode shapes (topk + tp_size + 1 <= 16) fit inside tile_m=64
# without expanding VMEM, stepping down by powers of two to keep tile_m % chunk == 0.
_OWNER_TAIL_CHUNK_CANDIDATES: tuple[int, ...] = (4, 2, 1)
_TP_CHIP_PAIR_SIZE: int = 4
# Max rows awaited per make_async_copy.wait() step in _wait_rows; matches
# MlpOptions.DEFAULT_TILE_ROWS (64) to bound DMA descriptor length per wait
# while keeping loop iterations small for large receive counts.
_WAIT_ROWS: int = 64
# Semaphore indices inside _OwnerTailRefs.sems (length 7):
# [0..1] load slots, [2..3] local out stores, [4..5] remote pushes, [6] forward.
_TAIL_SEM_LOCAL_BASE: int = 2
_TAIL_SEM_REMOTE_BASE: int = 4
_TAIL_SEM_FORWARD: int = 6


class _RemoteAsyncCopy(Protocol):
    """Structural interface for Pallas remote asynchronous DMA descriptors."""

    def start(self) -> None:
        """Start the asynchronous remote DMA transfer."""

    def wait_send(self) -> None:
        """Wait until the local source buffer is safe to reuse."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class OwnerRouteTable:
    """Owner-order route metadata tables consumed by ``owner_token_sum``.

    Precondition: for each token, valid entries (``0 <= tp_rank < tp_size``)
    must be grouped into contiguous runs by ``(tp_rank, dp_pos)`` (for example,
    sorted by ``(tp_rank, dp_pos)``).

    Attributes:
        tp_rank: Expert TP rank per ``[topk, num_tokens]`` (``tp_size`` if none).
        dp_pos: Expert DP position per ``[topk, num_tokens]``.
        sent: Non-zero flag per ``[topk, num_tokens]`` when a route output lands.
        weight: Float32 routing weight per ``[topk, num_tokens]``.
    """

    tp_rank: jax.Array
    dp_pos: jax.Array
    sent: jax.Array
    weight: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class OwnerTokenSumSpec:
    """Static reduction geometry for ``owner_token_sum``.

    Attributes:
        topk: Number of routed experts per token.
        tp_size: Tensor-parallel group size.
        dtype: Activation rounding dtype applied per DP member and TP rank.
        row_shape: Shape of one token row (for example ``(16, H // 16)``).
    """

    topk: int
    tp_size: int
    dtype: jnp.dtype
    row_shape: tuple[int, ...]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class ScatterTargets:
    """Per-row destination arrays and member identity for ``gmm_v2_mlp_scatter``.

    Attributes:
        dest_member: Destination mesh member index per routed row ``int32[size_m]``.
        dest_row: Destination receive-buffer row per routed row ``int32[size_m]``.
        member_id: Single-element ``int32[1]`` identifying this mesh member.
        expected_recv: Single-element ``int32[1]`` count of remote rows landing here.
    """

    dest_member: jax.Array
    dest_row: jax.Array
    member_id: jax.Array
    expected_recv: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class ScatterExtraInputs:
    """Extra rows sent once at kernel entry, overlapping expert computation.

    Attributes:
        rows: Source rows in HBM ``[num_extra, row_sublanes, row_lanes]``.
        dest_member: Destination mesh member per extra row ``int32[num_extra]``.
        dest_row: Destination receive row per extra row ``int32[num_extra]``.
        expected_counts: ``int32[2]`` holding ``[incoming_remote, outgoing_total]``.
    """

    rows: jax.Array
    dest_member: jax.Array
    dest_row: jax.Array
    expected_counts: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class OwnerTailInputs:
    """Owner-tail routing metadata and step-fit flag for ``gmm_v2_mlp_scatter``.

    Contracts:
        - ``fits[0]`` MUST be uniform across all TP peers of each engine; a
          mismatch deadlocks peer DMAs and semaphore waits.
        - When ``fits[0] == 0``, the tail skips all sums and pushes, leaving
          ``tail_out`` unspecified (callers must not read it).
        - At ``tp_size == 4``, the peer-forwarding path assumes ranks ``(0, 1)``
          and ``(2, 3)`` form chip-local sibling pairs.

    Attributes:
        routes: Owner-order route metadata ``[topk, tokens_per_tp_rank]`` for
            owned tokens.
        fits: Single-element ``int32[1]`` flag; ``0`` skips tail sums and pushes.
    """

    routes: OwnerRouteTable
    fits: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class ScatterInputs:
    """Grouped dynamic inputs for ``gmm_v2_mlp_scatter``.

    Attributes:
        lhs: Routed input activations ``[size_m, size_k]``.
        group_sizes: Per-group routed row counts ``int32[size_lhs_group]``.
        group_offset: Starting local group index ``int32[1]`` or scalar.
        targets: Per-row destinations, local member id, and incoming row count.
        extra: Optional extra rows sent once at entry.
        tail: Optional owner-tail routing metadata for fused owner combine.
    """

    lhs: jax.Array
    group_sizes: jax.Array
    group_offset: jax.Array
    targets: ScatterTargets
    extra: ScatterExtraInputs | None = None
    tail: OwnerTailInputs | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class ScatterOptions:
    """Static mesh, buffer, and MLP options for ``gmm_v2_mlp_scatter``.

    Attributes:
        num_recv_rows: Row capacity of the primary receive buffer.
        axes: Ordered distinct mesh axis names numbering members row-major.
        axis_sizes: Member count for each axis in ``axes``.
        mlp: Static fused MLP options (``down_parts`` must be ``1``).
        collective_id: Non-negative barrier semaphore collective identifier.
        num_extra_recv_rows: Row capacity of the optional secondary receive buffer.
        tail_topk: Optional owner-tail top-k count for static admission and
            validation of owner-tail stage tiling and VMEM scratch budget.
        tail_extra_rows_per_token: Extra rows per owned token staged by the
            owner tail (``0`` without shared experts, ``axis_sizes[1]`` with
            shared experts).
    """

    num_recv_rows: int
    axes: tuple[str, ...]
    axis_sizes: tuple[int, ...]
    mlp: MlpOptions
    collective_id: int = SCATTER_FULL_COLLECTIVE_ID
    num_extra_recv_rows: int = 0
    tail_topk: int | None = None
    tail_extra_rows_per_token: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class _ExtraRowRefs:
    """Kernel refs for extra rows sent once at entry of ``gmm_v2_mlp_scatter``."""

    rows: jax.Array
    member: jax.Array
    row: jax.Array
    expected: jax.Array
    recv: jax.Array
    sems: jax.Array
    counts: jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _OwnerTailRefs:
    """Kernel refs for ``gmm_v2_mlp_scatter``'s fused owner-combine tail."""

    routes: OwnerRouteTable
    fits: jax.Array
    out: jax.Array
    sems: jax.Array
    recv_sems: jax.Array
    tp_size: int
    chunk: int


@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterRefs:
    """Kernel refs for ``gmm_v2_mlp_scatter`` row sends and optional tail."""

    dest_member: jax.Array
    dest_row: jax.Array
    me: jax.Array
    expected: jax.Array
    recv: jax.Array
    stage: jax.Array
    send_sems: jax.Array
    local_sems: jax.Array
    recv_sem: jax.Array
    in_flight: jax.Array
    axes: tuple[str, ...]
    axis_sizes: tuple[int, ...]
    extra: _ExtraRowRefs | None = None
    tail: _OwnerTailRefs | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterExtraScalarRefs:
    """SMEM scalar-prefetch refs for optional ``extra`` scatter rows."""

    dest_member: jax.Array
    dest_row: jax.Array
    expected_counts: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterScalarRefs:
    """SMEM scalar-prefetch PyTree passed to ``_mlp_scatter_kernel_main``."""

    mlp: _MlpScalarRefs
    targets: ScatterTargets
    extra: _ScatterExtraScalarRefs | None = None
    tail: OwnerTailInputs | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterInputRefs:
    """HBM input PyTree passed to ``_mlp_scatter_kernel_main``."""

    mlp: _MlpInputRefs
    extra_rows: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterOutputRefs:
    """HBM output PyTree returned by ``_mlp_scatter_kernel_main``."""

    recv: jax.Array
    extra_recv: jax.Array | None = None
    tail_out: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterScratchRefs:
    """VMEM/SMEM/DMA scratch PyTree passed to ``_mlp_scatter_kernel_main``."""

    mlp: _MlpScratchRefs
    stage: jax.Array
    send_sems: jax.Array
    local_sems: jax.Array
    recv_sem: jax.Array
    in_flight: jax.Array
    extra_sems: jax.Array | None = None
    extra_counts: jax.Array | None = None
    tail_sems: jax.Array | None = None
    tail_recv_sems: jax.Array | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterKernelConfig:
    """Static kernel configuration bound into ``_mlp_scatter_kernel_main``."""

    cfgs: MlpConfigs
    axes: tuple[str, ...]
    axis_sizes: tuple[int, ...]
    tail_cfg: tuple[int, int] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _MlpTileDispatch:
    """Per-tile context, bucket index, and group flow for down-projection helpers."""

    ctx: _MlpStepContext
    bucket_idx: jax.Array
    group_flow: _MlpGroupFlow


@dataclasses.dataclass(frozen=True, slots=True)
class _OwnerTailContext:
    """Trace-time refs and topology coordinates shared by ``_owner_tail`` helpers."""

    scatter: _ScatterRefs
    tail: _OwnerTailRefs
    recv: jax.Array
    shared: jax.Array | None
    groups: jax.Array
    sums_idx: int
    my_tp: jax.Array
    first_tp: jax.Array
    other_core: jax.Array | None
    partner_tp: jax.Array | None
    peers: tuple[jax.Array, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class _TailChunkSlice:
    """Token offset, length, and double-buffer slot for one owner-tail DMA chunk."""

    start: int | jax.Array
    length: int
    slot: int | jax.Array


@dataclasses.dataclass(frozen=True, slots=True)
class _ScatterLaunchPlan:
    """Validated configs, VMEM budget, stage rows, and optional tail layout."""

    cfgs: MlpConfigs
    vmem_limit_bytes: int
    stage_rows: int
    tail_cfg: tuple[int, int] | None


def scatter_rows_supported(dtype: jax.typing.DTypeLike, size_n: int) -> bool:
    """Return whether ``dtype`` is bfloat16 and ``size_n`` is a 2048 multiple."""
    return (
        jnp.dtype(dtype) == jnp.bfloat16
        and size_n > 0
        and size_n % (SCATTER_ROW_SUBLANES * _SCATTER_ROW_LANES) == 0
    )


def member_device(
    index: int | jax.Array,
    axes: tuple[str, ...],
    axis_sizes: tuple[int, ...],
) -> dict[str | tuple[str, ...], int | jax.Array]:
    """Return mesh coordinates for row-major member ``index`` across ``axes``."""
    coords: dict[str | tuple[str, ...], int | jax.Array] = {}
    remaining = index
    for axis_name, axis_size in zip(reversed(axes[1:]), reversed(axis_sizes[1:])):
        coords[axis_name] = remaining % axis_size
        remaining = remaining // axis_size
    coords[axes[0]] = remaining
    return coords


def _signal_all(
    sem: jax.Array,
    axes: tuple[str, ...],
    axis_sizes: tuple[int, ...],
) -> None:
    """Signal every member in ``axes`` once on ``sem`` and wait for all signals."""
    total = math.prod(axis_sizes)
    for member_idx in range(total):
        pl.semaphore_signal(
            sem,
            1,
            device_id=member_device(member_idx, axes, axis_sizes),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(sem, total)


def _member_barrier(axes: tuple[str, ...], axis_sizes: tuple[int, ...]) -> None:
    """Two-round entry barrier across ``axes`` separating consecutive launches."""
    _signal_all(pltpu.get_barrier_semaphore(), axes, axis_sizes)

    def _second_round(second: jax.Array) -> None:
        """Run the scoped second barrier round on ``second``."""
        _signal_all(second, axes, axis_sizes)

    pl.run_scoped(_second_round, pltpu.SemaphoreType.REGULAR)


def _wait_rows(sem: object, ref: jax.Array, rows: int | jax.Array) -> None:
    """Block until ``rows`` rows of ``ref``'s row width complete on ``sem``."""
    max_wait = min(_WAIT_ROWS, ref.shape[0])

    def _wait_chunk(chunk_idx: jax.Array, carry: jax.Array) -> jax.Array:
        """Wait for one bounded chunk of rows on ``sem``."""
        chunk = jnp.minimum(max_wait, rows - chunk_idx * max_wait)
        pltpu.make_async_copy(
            ref.at[pl.ds(0, chunk)], ref.at[pl.ds(0, chunk)], sem
        ).wait()
        return carry

    num_iters = (rows + max_wait - 1) // max_wait
    lax.fori_loop(0, num_iters, _wait_chunk, jnp.int32(0))


def owner_token_sum(
    routes: OwnerRouteTable,
    token_idx: int | jax.Array,
    read_row: Callable[[int], jax.Array],
    read_shared: Callable[[int], jax.Array] | None,
    spec: OwnerTokenSumSpec,
) -> jax.Array:
    """Sum owned token ``token_idx`` in float32 matching owner-combine rounding.

    For each expert TP rank in ``[0, spec.tp_size)``, each DP member's routed
    outputs are weighted and summed in float32 in expert order and rounded once
    to ``spec.dtype``; DP member partials are summed in float32 and rounded
    once to ``spec.dtype``; when ``read_shared`` is provided, each TP rank's
    partial adds that rank's shared-expert partial with one rounding; finally
    TP ranks sum in rank order in float32. Precondition: for each token, valid
    entries (``0 <= tp_rank < spec.tp_size``) must be grouped into contiguous
    runs by ``(tp_rank, dp_pos)`` (for example, sorted by ``(tp_rank, dp_pos)``).
    Out-of-range ``tp_rank`` entries (``< 0`` or ``>= spec.tp_size``) are
    excluded consistently regardless of whether ``read_shared`` is provided.

    Args:
        routes: Owner-order route metadata tables ``[topk, num_tokens]``.
        token_idx: Owned token index within the tables.
        read_row: Callback ``read_row(route_pos) -> [row_shape]`` reading route
            output row ``route_pos``.
        read_shared: Optional callback ``read_shared(tp_rank) -> [row_shape]``
            reading TP rank ``tp_rank``'s shared-expert partial.
        spec: Static top-k count, TP size, rounding dtype, and row shape.

    Returns:
        Float32 accumulated MoE output of shape ``spec.row_shape``.
    """
    acc_member = jnp.zeros(spec.row_shape, jnp.float32)
    acc_rank = jnp.zeros(spec.row_shape, jnp.float32)
    out = jnp.zeros(spec.row_shape, jnp.float32)
    parts = [jnp.zeros(spec.row_shape, jnp.float32) for _ in range(spec.tp_size)]
    for route_pos in range(spec.topk):
        rank_val = routes.tp_rank[route_pos, token_idx]
        dp_val = routes.dp_pos[route_pos, token_idx]
        row_val = read_row(route_pos).astype(jnp.float32)
        prod = jnp.where(
            routes.sent[route_pos, token_idx] != 0,
            routes.weight[route_pos, token_idx] * row_val,
            0.0,
        )
        if route_pos > 0:
            new_rank = rank_val != routes.tp_rank[route_pos - 1, token_idx]
            new_member = jnp.logical_or(
                new_rank, dp_val != routes.dp_pos[route_pos - 1, token_idx]
            )
            acc_rank = jnp.where(new_rank, 0.0, acc_rank)
            acc_member = jnp.where(new_member, 0.0, acc_member)
        acc_member = acc_member + prod
        in_group = jnp.logical_and(rank_val >= 0, rank_val < spec.tp_size)
        if route_pos + 1 < spec.topk:
            end_rank = routes.tp_rank[route_pos + 1, token_idx] != rank_val
            end_member = jnp.logical_or(
                end_rank, routes.dp_pos[route_pos + 1, token_idx] != dp_val
            )
        else:
            end_rank = True
            end_member = True
        member_part = acc_member.astype(spec.dtype).astype(jnp.float32)
        acc_rank = acc_rank + jnp.where(
            jnp.logical_and(in_group, end_member), member_part, 0.0
        )
        rank_part = acc_rank.astype(spec.dtype).astype(jnp.float32)
        rank_done = jnp.logical_and(in_group, end_rank)
        if read_shared is None:
            out = out + jnp.where(rank_done, rank_part, 0.0)
        else:
            parts = [
                jnp.where(
                    jnp.logical_and(rank_done, rank_val == tp_idx),
                    rank_part,
                    parts[tp_idx],
                )
                for tp_idx in range(spec.tp_size)
            ]
    if read_shared is not None:
        for tp_idx in range(spec.tp_size):
            combined = read_shared(tp_idx).astype(jnp.float32) + parts[tp_idx]
            out = out + combined.astype(spec.dtype).astype(jnp.float32)
    return out


def _read_stage_route_row(
    groups: jax.Array,
    slot: int | jax.Array,
    item_idx: int,
    route_pos: int,
) -> jax.Array:
    """Read one staged route row from ``groups[slot, route_pos, item_idx]``."""
    return groups[slot, route_pos, item_idx]


def _read_stage_shared_row(
    groups: jax.Array,
    slot: int | jax.Array,
    base_group: int,
    item_idx: int,
    tp_idx: int,
) -> jax.Array:
    """Read one staged shared partial at ``(slot, base_group + tp_idx, item_idx)``."""
    return groups[slot, base_group + tp_idx, item_idx]


def _tail_pushes(
    ctx: _OwnerTailContext,
) -> tuple[tuple[jax.Array, object], ...]:
    """Return ``(member_id, recv_sem)`` remote push targets for this TP rank."""
    peer_sem = ctx.tail.recv_sems.at[0]
    if (
        ctx.tail.tp_size == _TP_CHIP_PAIR_SIZE
        and ctx.partner_tp is not None
        and ctx.other_core is not None
    ):
        partner_sem = ctx.tail.recv_sems.at[1]
        return (
            (ctx.first_tp + ctx.partner_tp, partner_sem),
            (ctx.other_core, peer_sem),
        )
    return tuple((peer, peer_sem) for peer in ctx.peers)


def _tail_load_copies(
    ctx: _OwnerTailContext,
    chunk_slice: _TailChunkSlice,
) -> tuple[_AsyncCopy, ...]:
    """Build HBM-to-VMEM load descriptors for ``groups[slot, 0:sums_idx]``."""
    topk = ctx.tail.routes.tp_rank.shape[0]
    sem = ctx.tail.sems.at[chunk_slice.slot]
    route_copy = pltpu.make_async_copy(
        ctx.recv.at[:, pl.ds(chunk_slice.start, chunk_slice.length)],
        ctx.groups.at[chunk_slice.slot, pl.ds(0, topk), pl.ds(0, chunk_slice.length)],
        sem,
    )
    if ctx.shared is None:
        return (route_copy,)
    shared_copy = pltpu.make_async_copy(
        ctx.shared.at[:, pl.ds(chunk_slice.start, chunk_slice.length)],
        ctx.groups.at[
            chunk_slice.slot,
            pl.ds(topk, ctx.tail.tp_size),
            pl.ds(0, chunk_slice.length),
        ],
        sem,
    )
    return (route_copy, shared_copy)


def _tail_store_copies(
    ctx: _OwnerTailContext,
    chunk_slice: _TailChunkSlice,
) -> tuple[_AsyncCopy, tuple[_RemoteAsyncCopy, ...]]:
    """Build local and remote output DMA descriptors for one summed chunk."""
    tokens_per_tp_rank = ctx.tail.routes.tp_rank.shape[1]
    src = ctx.groups.at[chunk_slice.slot, ctx.sums_idx, pl.ds(0, chunk_slice.length)]
    dst = ctx.tail.out.at[
        pl.ds(ctx.my_tp * tokens_per_tp_rank + chunk_slice.start, chunk_slice.length)
    ]
    local_copy = pltpu.make_async_copy(
        src, dst, ctx.tail.sems.at[_TAIL_SEM_LOCAL_BASE + chunk_slice.slot]
    )
    remote_copies: list[_RemoteAsyncCopy] = []
    send_sem = ctx.tail.sems.at[_TAIL_SEM_REMOTE_BASE + chunk_slice.slot]
    for member_id, recv_sem in _tail_pushes(ctx):
        remote_copies.append(
            pltpu.make_async_remote_copy(
                src,
                dst,
                send_sem,
                recv_sem,
                device_id=member_device(
                    member_id, ctx.scatter.axes, ctx.scatter.axis_sizes
                ),
                device_id_type=pl.DeviceIdType.MESH,
            )
        )
    return local_copy, tuple(remote_copies)


def _tail_start_or_wait_copies(
    ctx: _OwnerTailContext,
    chunk_slice: _TailChunkSlice,
    *,
    start: bool,
) -> None:
    """Start or wait on local and remote store copies for ``chunk_slice``."""
    local_copy, remote_copies = _tail_store_copies(ctx, chunk_slice)
    if start:
        local_copy.start()
        for remote_copy in remote_copies:
            remote_copy.start()
    else:
        local_copy.wait()
        for remote_copy in remote_copies:
            remote_copy.wait_send()


def _tail_compute_chunk(
    ctx: _OwnerTailContext,
    chunk_slice: _TailChunkSlice,
) -> None:
    """Sum every owned token in ``chunk_slice`` into ``groups[slot, sums_idx]``."""
    topk = ctx.tail.routes.tp_rank.shape[0]
    row_shape = ctx.scatter.recv.shape[1:]
    dtype = ctx.scatter.stage.dtype
    spec = OwnerTokenSumSpec(
        topk=topk,
        tp_size=ctx.tail.tp_size,
        dtype=dtype,
        row_shape=row_shape,
    )
    for item_idx in range(chunk_slice.length):
        read_row = functools.partial(
            _read_stage_route_row, ctx.groups, chunk_slice.slot, item_idx
        )
        read_shared = (
            None
            if ctx.shared is None
            else functools.partial(
                _read_stage_shared_row, ctx.groups, chunk_slice.slot, topk, item_idx
            )
        )
        summed = owner_token_sum(
            ctx.tail.routes,
            chunk_slice.start + item_idx,
            read_row,
            read_shared,
            spec,
        )
        ctx.groups[chunk_slice.slot, ctx.sums_idx, item_idx] = summed.astype(dtype)


def _tail_run_sum_loop(
    ctx: _OwnerTailContext,
    num_full_chunks: int,
    rest: int,
) -> None:
    """Run double-buffered load, sum, and push stages across all owned chunks."""
    chunk = ctx.tail.chunk
    first_len = chunk if num_full_chunks > 0 else rest
    _run_async_copies(
        _tail_load_copies(ctx, _TailChunkSlice(0, first_len, 0)), start=True
    )

    def _full_step(chunk_idx: jax.Array, carry: jax.Array) -> jax.Array:
        """Process one full chunk with overlapped next-chunk prefetch."""
        slot = lax.rem(chunk_idx, _SCATTER_STAGE_SLOTS)
        if num_full_chunks > 1:

            def _prefetch_next_full() -> None:
                """Start loading the next full chunk into the opposite slot."""
                nxt = _TailChunkSlice((chunk_idx + 1) * chunk, chunk, 1 - slot)
                _run_async_copies(_tail_load_copies(ctx, nxt), start=True)

            pl.when(chunk_idx + 1 < num_full_chunks)(_prefetch_next_full)

        if rest > 0:

            def _prefetch_rest() -> None:
                """Start loading the trailing partial chunk into the opposite slot."""
                nxt = _TailChunkSlice(num_full_chunks * chunk, rest, 1 - slot)
                _run_async_copies(_tail_load_copies(ctx, nxt), start=True)

            pl.when(chunk_idx + 1 == num_full_chunks)(_prefetch_rest)

        cur = _TailChunkSlice(chunk_idx * chunk, chunk, slot)
        _run_async_copies(_tail_load_copies(ctx, cur), start=False)

        def _wait_prev_slot() -> None:
            """Wait until the sums from two chunks ago have left this slot."""
            prev = _TailChunkSlice(
                (chunk_idx - _SCATTER_STAGE_SLOTS) * chunk, chunk, slot
            )
            _tail_start_or_wait_copies(ctx, prev, start=False)

        pl.when(chunk_idx >= _SCATTER_STAGE_SLOTS)(_wait_prev_slot)
        _tail_compute_chunk(ctx, cur)
        _tail_start_or_wait_copies(ctx, cur, start=True)
        return carry

    if num_full_chunks > 0:
        lax.fori_loop(0, num_full_chunks, _full_step, jnp.int32(0))
    if rest > 0:
        rest_slot = num_full_chunks % _SCATTER_STAGE_SLOTS
        rest_slice = _TailChunkSlice(num_full_chunks * chunk, rest, rest_slot)
        _run_async_copies(_tail_load_copies(ctx, rest_slice), start=False)
        if num_full_chunks >= _SCATTER_STAGE_SLOTS:
            prev = _TailChunkSlice(
                (num_full_chunks - _SCATTER_STAGE_SLOTS) * chunk,
                chunk,
                rest_slot,
            )
            _tail_start_or_wait_copies(ctx, prev, start=False)
        _tail_compute_chunk(ctx, rest_slice)
        _tail_start_or_wait_copies(ctx, rest_slice, start=True)


def _tail_forward_tp4(ctx: _OwnerTailContext) -> None:
    """Wait for the partner block on ``recv_sems[1]`` and forward to sibling."""
    if ctx.partner_tp is None or ctx.other_core is None:
        msg = "_tail_forward_tp4 requires partner_tp and other_core coordinates"
        raise ValueError(msg)
    tokens_per_tp_rank = ctx.tail.routes.tp_rank.shape[1]
    forward_sem = ctx.tail.sems.at[_TAIL_SEM_FORWARD]
    peer_sem = ctx.tail.recv_sems.at[0]
    partner_sem = ctx.tail.recv_sems.at[1]
    other_device = member_device(
        ctx.other_core, ctx.scatter.axes, ctx.scatter.axis_sizes
    )
    partner_base = ctx.partner_tp * tokens_per_tp_rank
    _wait_rows(partner_sem, ctx.tail.out, tokens_per_tp_rank)
    rows = ctx.tail.out.at[pl.ds(partner_base, tokens_per_tp_rank)]
    pltpu.make_async_remote_copy(
        rows,
        rows,
        forward_sem,
        peer_sem,
        device_id=other_device,
        device_id_type=pl.DeviceIdType.MESH,
    ).start()


def _owner_tail(scatter: _ScatterRefs, tail: _OwnerTailRefs) -> None:
    """Execute the fused owner-combine tail once all incoming rows have landed."""
    topk, tokens_per_tp_rank = tail.routes.tp_rank.shape
    tp_size, chunk = tail.tp_size, tail.chunk
    row_shape = scatter.recv.shape[1:]
    me = scatter.me[0]
    my_tp = lax.rem(me, tp_size)
    first_tp = me - my_tp
    recv = scatter.recv.reshape(topk, tokens_per_tp_rank, *row_shape)
    shared = (
        None
        if scatter.extra is None
        else scatter.extra.recv.reshape(tp_size, tokens_per_tp_rank, *row_shape)
    )
    groups = scatter.stage.reshape(
        _SCATTER_STAGE_SLOTS, scatter.stage.shape[1] // chunk, chunk, *row_shape
    )
    sums_idx = topk + (0 if shared is None else tp_size)
    num_full_chunks, rest = divmod(tokens_per_tp_rank, chunk)
    chunks = [(idx * chunk, chunk) for idx in range(num_full_chunks)]
    if rest > 0:
        chunks.append((num_full_chunks * chunk, rest))

    if tp_size == _TP_CHIP_PAIR_SIZE:
        other_core: jax.Array | None = first_tp + my_tp + 1 - 2 * lax.rem(my_tp, 2)
        partner_tp: jax.Array | None = lax.rem(my_tp + 2, _TP_CHIP_PAIR_SIZE)
        peers: tuple[jax.Array, ...] = ()
        expected_peer_rows = 2 * tokens_per_tp_rank
    else:
        other_core = None
        partner_tp = None
        peers = tuple(
            first_tp + lax.rem(my_tp + offset, tp_size) for offset in range(1, tp_size)
        )
        expected_peer_rows = (tp_size - 1) * tokens_per_tp_rank

    ctx = _OwnerTailContext(
        scatter=scatter,
        tail=tail,
        recv=recv,
        shared=shared,
        groups=groups,
        sums_idx=sums_idx,
        my_tp=my_tp,
        first_tp=first_tp,
        other_core=other_core,
        partner_tp=partner_tp,
        peers=peers,
    )

    def _run_tail() -> None:
        """Sum owned chunks, forward partner blocks if TP=4, and drain DMAs."""
        with jax.named_scope("tail_sum"):
            _tail_run_sum_loop(ctx, num_full_chunks, rest)
        if tp_size == _TP_CHIP_PAIR_SIZE:
            with jax.named_scope("tail_peers"):
                _tail_forward_tp4(ctx)
        with jax.named_scope("tail_push"):
            start_drain = max(0, len(chunks) - _SCATTER_STAGE_SLOTS)
            for chunk_idx in range(start_drain, len(chunks)):
                chunk_start, chunk_len = chunks[chunk_idx]
                drain_slice = _TailChunkSlice(
                    chunk_start, chunk_len, chunk_idx % _SCATTER_STAGE_SLOTS
                )
                _tail_start_or_wait_copies(ctx, drain_slice, start=False)
            if tp_size == _TP_CHIP_PAIR_SIZE:
                _wait_rows(
                    tail.sems.at[_TAIL_SEM_FORWARD], tail.out, tokens_per_tp_rank
                )
        if tp_size > 1:
            with jax.named_scope("tail_peers"):
                _wait_rows(tail.recv_sems.at[0], tail.out, expected_peer_rows)

    pl.when(tail.fits[0] != 0)(_run_tail)


def _scatter_send_extra_rows(scatter: _ScatterRefs, extra: _ExtraRowRefs) -> None:
    """Launch async local and remote DMAs for all active ``extra`` rows at entry."""
    me = scatter.me[0]
    num_to_send = jnp.clip(extra.expected[1], 0, extra.rows.shape[0])

    def _send_one(
        row_idx: jax.Array, counts: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """Dispatch one extra row via local or remote async DMA."""
        member_id = extra.member[row_idx]
        src = extra.rows.at[pl.ds(row_idx, 1)]
        dst = extra.recv.at[pl.ds(extra.row[row_idx], 1)]
        is_local = member_id == me

        def _launch_local() -> None:
            """Launch local HBM-to-HBM DMA for this member's extra row."""
            pltpu.make_async_copy(src, dst, extra.sems.at[1]).start()

        def _launch_remote() -> None:
            """Launch remote HBM-to-HBM DMA to destination peer ``member_id``."""
            pltpu.make_async_remote_copy(
                src,
                dst,
                extra.sems.at[0],
                extra.sems.at[2],
                device_id=member_device(member_id, scatter.axes, scatter.axis_sizes),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

        pl.when(is_local)(_launch_local)
        pl.when(jnp.logical_not(is_local))(_launch_remote)
        local_flag = is_local.astype(jnp.int32)
        return counts[0] + 1 - local_flag, counts[1] + local_flag

    remote_cnt, local_cnt = lax.fori_loop(
        0, num_to_send, _send_one, (jnp.int32(0), jnp.int32(0))
    )
    extra.counts[0] = remote_cnt
    extra.counts[1] = local_cnt


def _scatter_send_tile_rows(
    scatter: _ScatterRefs,
    slot: jax.Array,
    m_offset: jax.Array,
    window: _MlpTileWindow,
) -> None:
    """Launch local and remote DMAs for every active output row in ``slot``."""
    me = scatter.me[0]

    def _send_one(
        local_idx: jax.Array, counts: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """Dispatch row ``m_offset + local_idx`` from VMEM stage to its target."""
        global_row = m_offset + local_idx
        member_id = scatter.dest_member[global_row]
        src = scatter.stage.at[slot, pl.ds(local_idx, 1)]
        dst = scatter.recv.at[pl.ds(scatter.dest_row[global_row], 1)]
        is_local = member_id == me

        def _launch_local() -> None:
            """Start local VMEM-to-HBM copy for a row owned by this member."""
            pltpu.make_async_copy(src, dst, scatter.local_sems.at[slot]).start()

        def _launch_remote() -> None:
            """Start remote VMEM-to-HBM copy to destination member ``member_id``."""
            pltpu.make_async_remote_copy(
                src,
                dst,
                scatter.send_sems.at[slot],
                scatter.recv_sem.at[0],
                device_id=member_device(member_id, scatter.axes, scatter.axis_sizes),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

        pl.when(is_local)(_launch_local)
        pl.when(jnp.logical_not(is_local))(_launch_remote)
        local_flag = is_local.astype(jnp.int32)
        return counts[0] + 1 - local_flag, counts[1] + local_flag

    remote_cnt, local_cnt = lax.fori_loop(
        window.m_start_local,
        window.m_end_local,
        _send_one,
        (jnp.int32(0), jnp.int32(0)),
    )
    scatter.in_flight[slot] = remote_cnt
    scatter.in_flight[_SCATTER_STAGE_SLOTS + slot] = local_cnt


def _mlp_down_to_stage(
    inter_ref: jax.Array,
    stage_ref: jax.Array,
    slot: jax.Array,
    ctx: _MlpStepContext,
    bucket_m: int,
) -> None:
    """Compute down projection (single part) into double-buffered ``stage_ref``."""
    cfgs = ctx.cfgs
    scratch = ctx.refs.scratch
    matmul_col_size = pltpu.get_tpu_info().mxu_column_size
    tiled_lhs_2d = inter_ref.reshape(-1, cfgs.size_inter)
    w_ref = cast("jax.Array", scratch.w2_slots.at[0])
    s_ref = cast("jax.Array", scratch.w2_scale_slots.at[0])
    size_n = cfgs.down.dims.size_n
    row_mask = _mlp_row_mask((bucket_m, matmul_col_size), ctx.window)
    out_chunks: list[jax.Array] = []
    for start_n in range(0, size_n, matmul_col_size):
        block = _MlpBlockSlice(bucket_m, start_n, start_n + matmul_col_size)
        acc_n = _mlp_accumulate_block(tiled_lhs_2d, w_ref, s_ref, cfgs.down, block)
        acc_masked = jnp.where(row_mask, acc_n, 0)
        out_n = acc_masked.astype(stage_ref.dtype)
        # Normalize -0.0 -> +0.0 across the active bucket to match two-call gmm_v2
        # and _mlp_finalize_out_sublanes (including carried partial trailing sublanes).
        out_chunks.append(out_n + jnp.zeros_like(out_n))
    stage_ref[slot, :bucket_m] = jnp.concatenate(out_chunks, axis=1).reshape(
        bucket_m, stage_ref.shape[2], stage_ref.shape[3]
    )


def _mlp_run_down_to_stage(
    inter_ref: jax.Array,
    scatter: _ScatterRefs,
    slot: jax.Array,
    dispatch: _MlpTileDispatch,
) -> None:
    """Wait on prior stage slot and down weights, project into stage, and prefetch."""
    ctx = dispatch.ctx
    cfgs = ctx.cfgs
    group_flow = dispatch.group_flow
    with jax.named_scope("mlp_wait_stage"):
        _wait_rows(scatter.send_sems.at[slot], scatter.recv, scatter.in_flight[slot])
        _wait_rows(
            scatter.local_sems.at[slot],
            scatter.recv,
            scatter.in_flight[_SCATTER_STAGE_SLOTS + slot],
        )
    with jax.named_scope("mlp_wait_down0"):
        pl.when(group_flow.is_new_group)(
            functools.partial(
                _mlp_transfer_down,
                ctx.refs,
                0,
                group_flow.group_id,
                cfgs,
                start=False,
            )
        )
    with jax.named_scope("mlp_down0"):
        lax.switch(
            dispatch.bucket_idx,
            [
                functools.partial(
                    _mlp_down_to_stage,
                    inter_ref,
                    scatter.stage,
                    slot,
                    ctx,
                    bucket_m,
                )
                for bucket_m in cfgs.bucket_sizes
            ],
        )
    pl.when(group_flow.fetch_next)(
        functools.partial(
            _mlp_transfer_down,
            ctx.refs,
            0,
            group_flow.next_group_id,
            cfgs,
            start=True,
        )
    )


def _scatter_wait_all_done(scatter: _ScatterRefs) -> None:
    """Drain all outgoing and incoming scatter and optional extra-row DMAs."""
    for slot_idx in range(_SCATTER_STAGE_SLOTS):
        _wait_rows(
            scatter.send_sems.at[slot_idx],
            scatter.recv,
            scatter.in_flight[slot_idx],
        )
        _wait_rows(
            scatter.local_sems.at[slot_idx],
            scatter.recv,
            scatter.in_flight[_SCATTER_STAGE_SLOTS + slot_idx],
        )
    _wait_rows(
        scatter.recv_sem.at[0], scatter.recv, jnp.maximum(scatter.expected[0], 0)
    )
    extra = scatter.extra
    if extra is not None:
        _wait_rows(extra.sems.at[0], extra.recv, extra.counts[0])
        _wait_rows(extra.sems.at[1], extra.recv, extra.counts[1])
        _wait_rows(extra.sems.at[2], extra.recv, jnp.maximum(extra.expected[0], 0))


def _assemble_scatter_refs(
    scalar_refs: _ScatterScalarRefs,
    input_refs: _ScatterInputRefs,
    out_refs: _ScatterOutputRefs,
    scratch_refs: _ScatterScratchRefs,
    config: _ScatterKernelConfig,
) -> _ScatterRefs:
    """Build ``_ScatterRefs`` with optional extra-row and owner-tail refs."""
    extra_refs: _ExtraRowRefs | None = None
    if (
        scalar_refs.extra is not None
        and input_refs.extra_rows is not None
        and out_refs.extra_recv is not None
        and scratch_refs.extra_sems is not None
        and scratch_refs.extra_counts is not None
    ):
        extra_refs = _ExtraRowRefs(
            rows=input_refs.extra_rows,
            member=scalar_refs.extra.dest_member,
            row=scalar_refs.extra.dest_row,
            expected=scalar_refs.extra.expected_counts,
            recv=out_refs.extra_recv,
            sems=scratch_refs.extra_sems,
            counts=scratch_refs.extra_counts,
        )
    tail_refs: _OwnerTailRefs | None = None
    if (
        config.tail_cfg is not None
        and scalar_refs.tail is not None
        and out_refs.tail_out is not None
        and scratch_refs.tail_sems is not None
        and scratch_refs.tail_recv_sems is not None
    ):
        tp_size, chunk = config.tail_cfg
        tail_refs = _OwnerTailRefs(
            routes=scalar_refs.tail.routes,
            fits=scalar_refs.tail.fits,
            out=out_refs.tail_out,
            sems=scratch_refs.tail_sems,
            recv_sems=scratch_refs.tail_recv_sems,
            tp_size=tp_size,
            chunk=chunk,
        )
    return _ScatterRefs(
        dest_member=scalar_refs.targets.dest_member,
        dest_row=scalar_refs.targets.dest_row,
        me=scalar_refs.targets.member_id,
        expected=scalar_refs.targets.expected_recv,
        recv=out_refs.recv,
        stage=scratch_refs.stage,
        send_sems=scratch_refs.send_sems,
        local_sems=scratch_refs.local_sems,
        recv_sem=scratch_refs.recv_sem,
        in_flight=scratch_refs.in_flight,
        axes=config.axes,
        axis_sizes=config.axis_sizes,
        extra=extra_refs,
        tail=tail_refs,
    )


def _mlp_scatter_kernel_main(
    scalar_refs: _ScatterScalarRefs,
    input_refs: _ScatterInputRefs,
    out_refs: _ScatterOutputRefs,
    scratch_refs: _ScatterScratchRefs,
    *,
    config: _ScatterKernelConfig,
) -> None:
    """Entry point for the fused MoE MLP + remote-DMA scatter Pallas kernel."""
    cfgs = config.cfgs
    up = cfgs.up
    dims = up.dims
    sub = dims.size_lhs_sublane
    mlp_scratch = scratch_refs.mlp
    refs = _MlpTransferRefs(inputs=input_refs.mlp, scratch=mlp_scratch)
    scatter = _assemble_scatter_refs(
        scalar_refs, input_refs, out_refs, scratch_refs, config
    )

    group_offset = scalar_refs.mlp.group_offset[0]
    max_num_group = group_offset + dims.size_group
    first_lhs_group = _mlp_find_first_group(
        scalar_refs.mlp.group_sizes, group_offset, max_num_group
    )
    _mlp_prefetch_first_group(refs, first_lhs_group, group_offset, cfgs)

    # Synchronize all members before any peer can write into a receive buffer.
    _member_barrier(scatter.axes, scatter.axis_sizes)
    for slot_idx in range(_SCATTER_IN_FLIGHT_SLOTS):
        scatter.in_flight[slot_idx] = 0

    tiled = dataclasses.replace(
        up, tiles=dataclasses.replace(up.tiles, tile_m=cfgs.tile_m)
    )
    num_gm = fill_metadata(
        scalar_refs.mlp.group_sizes,
        scalar_refs.mlp.group_offset,
        mlp_scratch.metadata,
        cfgs=tiled,
    )

    def _tile_body(tiled_lhs_ref: jax.Array) -> None:
        """Compute one gm tile into VMEM stage and scatter active output rows."""
        gm_id = pl.program_id(0)
        slot = lax.rem(gm_id, _SCATTER_STAGE_SLOTS)
        m_offset, window, group_flow = _mlp_tile_metadata(
            mlp_scratch.metadata, gm_id, num_gm, sub
        )
        ctx = _MlpStepContext(refs=refs, window=window, cfgs=cfgs)
        bucket_idx = _mlp_compute_bucket_idx(window.m_end_local, cfgs.bucket_sizes)
        _mlp_run_up_parts(tiled_lhs_ref, mlp_scratch.inter, ctx, bucket_idx, group_flow)
        _mlp_run_down_to_stage(
            mlp_scratch.inter,
            scatter,
            slot,
            _MlpTileDispatch(ctx=ctx, bucket_idx=bucket_idx, group_flow=group_flow),
        )
        with jax.named_scope("mlp_send_rows"):
            _scatter_send_tile_rows(scatter, slot, m_offset, window)

    if scatter.extra is not None:
        _scatter_send_extra_rows(scatter, scatter.extra)
    index_maps = _MlpIndexMaps(mlp_scratch.metadata, sub)
    bounded = pl.BoundedSlice(cfgs.tile_m // sub)
    lhs_spec = pl.BlockSpec((bounded, sub, dims.size_k), index_maps.lhs_index_map)
    lhs_in = input_refs.mlp.lhs.reshape(-1, sub, input_refs.mlp.lhs.shape[-1])
    pltpu.emit_pipeline(_tile_body, grid=(num_gm,), in_specs=(lhs_spec,))(lhs_in)

    _scatter_wait_all_done(scatter)
    if scatter.tail is not None:
        _owner_tail(scatter, scatter.tail)


def _scatter_kernel_entry(
    scalar_refs: _ScatterScalarRefs,
    input_refs: _ScatterInputRefs,
    out_refs: _ScatterOutputRefs,
    *,
    config: _ScatterKernelConfig,
    scratch_spec: _ScatterScratchRefs,
) -> None:
    """Allocate scoped scratch buffers and run ``_mlp_scatter_kernel_main``."""
    # Allocate inside run_scoped so sub-byte VMEM weight slots (e.g. FP4) stay
    # packed at their logical bit width instead of 1 byte/element.
    pl.run_scoped(
        functools.partial(
            _mlp_scatter_kernel_main,
            scalar_refs,
            input_refs,
            out_refs,
            config=config,
        ),
        scratch_spec,
    )


def _scatter_options_valid(options: ScatterOptions) -> bool:
    """Validate static mesh axes, buffer sizes, collective ID, and down parts."""
    if (
        options.collective_id < 0
        or options.num_recv_rows <= 0
        or options.num_extra_recv_rows < 0
        or options.mlp.down_parts != 1
        or not options.axes
        or len(options.axes) != len(options.axis_sizes)
        or len(set(options.axes)) != len(options.axes)
        or any(not axis_name for axis_name in options.axes)
        or any(axis_size <= 0 for axis_size in options.axis_sizes)
        or options.tail_extra_rows_per_token < 0
    ):
        return False
    return options.tail_topk is not None or options.tail_extra_rows_per_token == 0


def _owner_tail_stage_layout(
    tile_m: int,
    tp_size: int,
    topk: int,
    extra_rows_per_token: int,
) -> tuple[int, tuple[int, int]] | None:
    """Derive ``(stage_rows, (tp_size, chunk))`` for owner-tail stage tiling."""
    if tile_m <= 0 or tp_size <= 0 or topk <= 0 or extra_rows_per_token < 0:
        return None
    per_token = topk + extra_rows_per_token + 1
    max_stage = max(tile_m, per_token)
    chunk = next(
        (
            cand
            for cand in _OWNER_TAIL_CHUNK_CANDIDATES
            if per_token * cand <= max_stage and tile_m % cand == 0
        ),
        1,
    )
    stage_rows = max(tile_m, per_token * chunk)
    if stage_rows % chunk != 0 or stage_rows // chunk < per_token:
        return None
    return stage_rows, (tp_size, chunk)


def _extract_tail_dims(
    options: ScatterOptions,
    tail: OwnerTailInputs | None,
    tp_size: int,
    *,
    has_extra: bool,
) -> tuple[int, int, bool] | None:
    """Extract ``(topk, tokens_per_tp_rank, has_extra)`` from options or ``tail``."""
    if tail is None:
        topk = options.tail_topk
        if topk is None or topk <= 0:
            return None
        extra_enabled = options.tail_extra_rows_per_token != 0
        if extra_enabled and options.tail_extra_rows_per_token != tp_size:
            return None
        return topk, options.num_recv_rows // topk, extra_enabled
    routes = tail.routes
    if routes.tp_rank.ndim != _LHS_NDIM or tail.fits.shape != (1,):
        return None
    topk, tokens_per_tp_rank = routes.tp_rank.shape
    expected_shape = (topk, tokens_per_tp_rank)
    if (
        routes.dp_pos.shape != expected_shape
        or routes.sent.shape != expected_shape
        or routes.weight.shape != expected_shape
    ):
        return None
    return topk, tokens_per_tp_rank, has_extra


def _resolve_owner_tail_layout(
    tile_m: int,
    options: ScatterOptions,
    tail: OwnerTailInputs | None = None,
    *,
    has_extra: bool = False,
) -> tuple[int, tuple[int, int]] | None:
    """Validate owner-tail geometry and derive ``(stage_rows, (tp_size, chunk))``."""
    if len(options.axes) != _OWNER_TAIL_PAIR_AXES:
        return None
    tp_size = options.axis_sizes[1]
    dims = _extract_tail_dims(options, tail, tp_size, has_extra=has_extra)
    if dims is None:
        return None
    topk, tokens_per_tp_rank, extra_enabled = dims
    expected_extra_recv = tp_size * tokens_per_tp_rank if extra_enabled else 0
    if (
        topk <= 0
        or tokens_per_tp_rank <= 0
        or options.num_recv_rows != topk * tokens_per_tp_rank
        or options.num_extra_recv_rows != expected_extra_recv
    ):
        return None
    return _owner_tail_stage_layout(
        tile_m, tp_size, topk, tp_size if extra_enabled else 0
    )


def _validate_scatter_targets_and_extra(
    inputs: ScatterInputs,
    options: ScatterOptions,
    size_n: int,
) -> None:
    """Validate dynamic target and optional extra-row shapes before DMA launch."""
    size_m = inputs.lhs.shape[0]
    targets = inputs.targets
    if (
        targets.dest_member.shape != (size_m,)
        or targets.dest_row.shape != (size_m,)
        or targets.member_id.shape != (1,)
        or targets.expected_recv.shape != (1,)
    ):
        msg = (
            "gmm_v2_mlp_scatter target arrays do not match lhs row count or "
            f"scalar shape: lhs={inputs.lhs.shape}, "
            f"dest_member={targets.dest_member.shape}, "
            f"dest_row={targets.dest_row.shape}, "
            f"member_id={targets.member_id.shape}, "
            f"expected_recv={targets.expected_recv.shape}"
        )
        raise ValueError(msg)
    if inputs.extra is not None:
        extra = inputs.extra
        if extra.rows.ndim != _WEIGHT_NDIM or extra.rows.shape[0] <= 0:
            msg = (
                "gmm_v2_mlp_scatter extra.rows must be 3-D with positive leading "
                f"row count, got shape={extra.rows.shape}"
            )
            raise ValueError(msg)
        row_tail = (SCATTER_ROW_SUBLANES, size_n // SCATTER_ROW_SUBLANES)
        if (
            options.num_extra_recv_rows <= 0
            or extra.rows.shape[1:] != row_tail
            or extra.rows.dtype != inputs.lhs.dtype
            or extra.dest_member.shape != (extra.rows.shape[0],)
            or extra.dest_row.shape != (extra.rows.shape[0],)
            or extra.expected_counts.shape != (_EXTRA_COUNTS_LEN,)
        ):
            msg = (
                "gmm_v2_mlp_scatter extra row inputs do not match scatter layout: "
                f"rows={extra.rows.shape} ({extra.rows.dtype}), expected_tail="
                f"{row_tail} ({inputs.lhs.dtype}), "
                f"num_extra_recv_rows={options.num_extra_recv_rows}, "
                f"dest_member={extra.dest_member.shape}, "
                f"dest_row={extra.dest_row.shape}, "
                f"expected_counts={extra.expected_counts.shape}"
            )
            raise ValueError(msg)


def _make_scatter_launch_plan(
    lhs_padded: _ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: _ArrayOrStruct,
    group_offset: _ArrayOrStruct,
    options: ScatterOptions,
) -> _ScatterLaunchPlan | None:
    """Validate MLP + scatter config, optional owner-tail tiling, and VMEM budget."""
    if (
        not _scatter_options_valid(options)
        or not _mlp_options_valid(options.mlp)
        or not _mlp_shapes_valid(lhs_padded, weights, group_sizes, options.mlp)
        or lhs_padded.shape[0] <= 0
        or weights.w1_scale is None
        or weights.w2_scale is None
    ):
        return None
    if not scatter_rows_supported(lhs_padded.dtype, weights.w2.shape[2]):
        return None
    cfgs = _build_mlp_configs(
        lhs_padded, weights, group_sizes, group_offset, options.mlp
    )
    if cfgs is None or not scatter_rows_supported(
        lhs_padded.dtype, cfgs.down.dims.size_n
    ):
        return None
    stage_rows = cfgs.tile_m
    tail_cfg: tuple[int, int] | None = None
    if options.tail_topk is not None:
        tail_layout = _resolve_owner_tail_layout(cfgs.tile_m, options)
        if tail_layout is None:
            return None
        stage_rows, tail_cfg = tail_layout
    tpu_info = pltpu.get_tpu_info()
    vmem_limit_bytes = _mlp_vmem_limit_bytes(options.mlp, tpu_info.vmem_capacity_bytes)
    scale_sublane_tiling = tpu_info.get_sublane_tiling(jnp.float32)
    required_vmem = _mlp_vmem_bytes(
        cfgs,
        weights.w1_scale.shape[1],
        weights.w2_scale.shape[1],
        scale_sublane_tiling=scale_sublane_tiling,
        stage_rows=stage_rows,
    )
    if required_vmem > vmem_limit_bytes:
        return None
    return _ScatterLaunchPlan(
        cfgs=cfgs,
        vmem_limit_bytes=vmem_limit_bytes,
        stage_rows=stage_rows,
        tail_cfg=tail_cfg,
    )


def mlp_scatter_supported(
    lhs: _ArrayOrStruct,
    weights: MlpWeights,
    group_sizes: _ArrayOrStruct,
    options: ScatterOptions,
) -> bool:
    """Return whether ``gmm_v2_mlp_scatter`` supports these static specs.

    When ``options.tail_topk`` is set, also validates owner-tail stage tiling
    and the combined VMEM scratch footprint using the exact same checks
    enforced by ``gmm_v2_mlp_scatter``.

    Args:
        lhs: Routed activations or shape/dtype spec ``[size_m, size_k]``.
        weights: Gate/up and down weights with 4-D block scales.
        group_sizes: Per-group row counts array or spec ``[size_lhs_group]``.
        options: Static scatter, optional owner-tail, and MLP execution options.

    Returns:
        True when ``gmm_v2_mlp_scatter`` can execute the given configuration.
    """
    if (
        not _scatter_options_valid(options)
        or not _mlp_options_valid(options.mlp)
        or not _mlp_shapes_valid(lhs, weights, group_sizes, options.mlp)
        or lhs.shape[0] <= 0
        or not scatter_rows_supported(lhs.dtype, weights.w2.shape[2])
    ):
        return False
    sub = _get_lhs_sublane_size(lhs.dtype, lhs.shape[0])
    padded = jax.ShapeDtypeStruct(
        (align_to(lhs.shape[0], sub), lhs.shape[1]), lhs.dtype
    )
    plan = _make_scatter_launch_plan(
        padded,
        weights,
        group_sizes,
        jax.ShapeDtypeStruct((1,), jnp.int32),
        options,
    )
    return plan is not None


def _build_scatter_scratch_spec(
    plan: _ScatterLaunchPlan,
    weights: MlpWeights,
    inputs: ScatterInputs,
    lhs_dtype: jnp.dtype,
) -> _ScatterScratchRefs:
    """Construct the Pallas VMEM/SMEM/semaphore scratch PyTree for scatter launch."""
    cfgs = plan.cfgs
    up, down = cfgs.up, cfgs.down
    dims = up.dims
    sub = dims.size_lhs_sublane
    size_n = down.dims.size_n
    up_parts = cfgs.up_parts
    up_part = cfgs.up_part_size
    if weights.w1_scale is None or weights.w2_scale is None:
        msg = (
            "gmm_v2_mlp_scatter requires 4-D block scales, got "
            f"w1_scale={weights.w1_scale is not None}, "
            f"w2_scale={weights.w2_scale is not None}"
        )
        raise ValueError(msg)
    w1_num_blocks = weights.w1_scale.shape[1]
    w2_num_blocks = weights.w2_scale.shape[1]
    max_num_gm = dims.size_group + pl.cdiv(dims.size_m, cfgs.tile_m) - 1

    mlp_scratch = _MlpScratchRefs(
        w1_gate_slots=cast(
            "jax.Array", pltpu.VMEM((up_parts, dims.size_k, up_part), weights.w1.dtype)
        ),
        w1_up_slots=cast(
            "jax.Array", pltpu.VMEM((up_parts, dims.size_k, up_part), weights.w1.dtype)
        ),
        w1_gate_scale_slots=cast(
            "jax.Array",
            pltpu.VMEM((up_parts, w1_num_blocks, 1, up_part), jnp.float32),
        ),
        w1_up_scale_slots=cast(
            "jax.Array",
            pltpu.VMEM((up_parts, w1_num_blocks, 1, up_part), jnp.float32),
        ),
        w2_slots=cast(
            "jax.Array", pltpu.VMEM((1, cfgs.size_inter, size_n), weights.w2.dtype)
        ),
        w2_scale_slots=cast(
            "jax.Array", pltpu.VMEM((1, w2_num_blocks, 1, size_n), jnp.float32)
        ),
        inter=cast(
            "jax.Array",
            pltpu.VMEM((cfgs.tile_m // sub, sub, cfgs.size_inter), up.out_dtype),
        ),
        partial_out=None,
        metadata=MetadataRef(
            gm_id_to_group_id=cast("jax.Array", pltpu.SMEM((max_num_gm,), jnp.int32)),
            gm_id_to_m_offset=cast(
                "jax.Array", pltpu.SMEM((max_num_gm + 1,), jnp.int32)
            ),
        ),
        semaphores=cast("jax.Array", pltpu.SemaphoreType.DMA((up_parts + 1,))),
    )
    extra_sems = (
        cast("jax.Array", pltpu.SemaphoreType.DMA((_EXTRA_NUM_SEMS,)))
        if inputs.extra is not None
        else None
    )
    extra_counts = (
        cast("jax.Array", pltpu.SMEM((_EXTRA_COUNTS_LEN,), jnp.int32))
        if inputs.extra is not None
        else None
    )
    tail_sems: jax.Array | None = None
    tail_recv_sems: jax.Array | None = None
    if inputs.tail is not None and plan.tail_cfg is not None:
        tp_size, _chunk = plan.tail_cfg
        tail_sems = cast("jax.Array", pltpu.SemaphoreType.DMA((_OWNER_TAIL_NUM_SEMS,)))
        # O(1) receive semaphores: [peer, partner] at TP=4, [peer] otherwise.
        num_recv_sems = 2 if tp_size == _TP_CHIP_PAIR_SIZE else 1
        tail_recv_sems = cast("jax.Array", pltpu.SemaphoreType.DMA((num_recv_sems,)))
    return _ScatterScratchRefs(
        mlp=mlp_scratch,
        stage=cast(
            "jax.Array",
            pltpu.VMEM(
                (
                    _SCATTER_STAGE_SLOTS,
                    plan.stage_rows,
                    SCATTER_ROW_SUBLANES,
                    size_n // SCATTER_ROW_SUBLANES,
                ),
                lhs_dtype,
            ),
        ),
        send_sems=cast("jax.Array", pltpu.SemaphoreType.DMA((_SCATTER_STAGE_SLOTS,))),
        local_sems=cast("jax.Array", pltpu.SemaphoreType.DMA((_SCATTER_STAGE_SLOTS,))),
        recv_sem=cast("jax.Array", pltpu.SemaphoreType.DMA((1,))),
        in_flight=cast("jax.Array", pltpu.SMEM((_SCATTER_IN_FLIGHT_SLOTS,), jnp.int32)),
        extra_sems=extra_sems,
        extra_counts=extra_counts,
        tail_sems=tail_sems,
        tail_recv_sems=tail_recv_sems,
    )


def _prepare_scatter_plan(
    inputs: ScatterInputs,
    weights: MlpWeights,
    lhs_padded: jax.Array,
    group_offset: jax.Array,
    options: ScatterOptions,
) -> _ScatterLaunchPlan:
    """Validate all scatter + owner-tail constraints and combined VMEM budget."""
    plan = _make_scatter_launch_plan(
        lhs_padded, weights, inputs.group_sizes, group_offset, options
    )
    if plan is None or weights.w1_scale is None or weights.w2_scale is None:
        msg = (
            "gmm_v2_mlp_scatter does not support these inputs: "
            f"lhs={lhs_padded.shape} ({lhs_padded.dtype}), "
            f"w1={weights.w1.shape} ({weights.w1.dtype}), "
            f"w2={weights.w2.shape} ({weights.w2.dtype}), "
            f"num_recv_rows={options.num_recv_rows}, axes={options.axes}, "
            f"axis_sizes={options.axis_sizes}, collective_id={options.collective_id}, "
            f"down_parts={options.mlp.down_parts}"
        )
        raise ValueError(msg)
    if inputs.tail is None:
        if options.tail_topk is not None:
            msg = (
                "gmm_v2_mlp_scatter received options.tail_topk="
                f"{options.tail_topk} without inputs.tail"
            )
            raise ValueError(msg)
        return plan
    if options.tail_topk is not None:
        expected_extra = options.axis_sizes[1] if inputs.extra is not None else 0
        if (
            inputs.tail.routes.tp_rank.ndim != _LHS_NDIM
            or inputs.tail.routes.tp_rank.shape[0] != options.tail_topk
            or expected_extra != options.tail_extra_rows_per_token
        ):
            msg = (
                "gmm_v2_mlp_scatter options tail settings disagree with inputs.tail: "
                f"options.tail_topk={options.tail_topk}, "
                f"options.tail_extra_rows_per_token="
                f"{options.tail_extra_rows_per_token}, "
                f"tp_rank={inputs.tail.routes.tp_rank.shape}, "
                f"has_extra={inputs.extra is not None}"
            )
            raise ValueError(msg)
    tail_layout = _resolve_owner_tail_layout(
        plan.cfgs.tile_m,
        options,
        inputs.tail,
        has_extra=inputs.extra is not None,
    )
    if tail_layout is None:
        msg = (
            "gmm_v2_mlp_scatter does not support this owner tail: "
            f"axes={options.axes}, axis_sizes={options.axis_sizes}, "
            f"tp_rank={inputs.tail.routes.tp_rank.shape}, "
            f"fits={inputs.tail.fits.shape}, "
            f"num_recv_rows={options.num_recv_rows}, "
            f"num_extra_recv_rows={options.num_extra_recv_rows}"
        )
        raise ValueError(msg)
    stage_rows, tail_cfg = tail_layout
    tpu_info = pltpu.get_tpu_info()
    required_vmem = _mlp_vmem_bytes(
        plan.cfgs,
        weights.w1_scale.shape[1],
        weights.w2_scale.shape[1],
        scale_sublane_tiling=tpu_info.get_sublane_tiling(jnp.float32),
        stage_rows=stage_rows,
    )
    if required_vmem > plan.vmem_limit_bytes:
        msg = (
            "gmm_v2_mlp_scatter owner tail exceeds VMEM budget: "
            f"required={required_vmem}, limit={plan.vmem_limit_bytes}"
        )
        raise ValueError(msg)
    return _ScatterLaunchPlan(
        cfgs=plan.cfgs,
        vmem_limit_bytes=plan.vmem_limit_bytes,
        stage_rows=stage_rows,
        tail_cfg=tail_cfg,
    )


def _pad_scatter_inputs(
    inputs: ScatterInputs,
) -> tuple[jax.Array, ScatterTargets, jax.Array]:
    """Sublane-pad ``lhs`` and per-row target arrays and normalize ``group_offset``."""
    lhs = inputs.lhs
    dest_member = inputs.targets.dest_member
    dest_row = inputs.targets.dest_row
    size_m = lhs.shape[0]
    size_lhs_sublane = _get_lhs_sublane_size(lhs.dtype, size_m)
    padded_size_m = align_to(size_m, size_lhs_sublane)
    if padded_size_m != size_m:
        pad = padded_size_m - size_m
        lhs = jnp.pad(lhs, ((0, pad), (0, 0)))
        dest_member = jnp.pad(dest_member, (0, pad))
        dest_row = jnp.pad(dest_row, (0, pad))
    group_offset = inputs.group_offset
    if jnp.isscalar(group_offset):
        group_offset = group_offset[None]
    targets = ScatterTargets(
        dest_member=dest_member,
        dest_row=dest_row,
        member_id=inputs.targets.member_id,
        expected_recv=inputs.targets.expected_recv,
    )
    return lhs, targets, group_offset


def _build_scatter_out_shape(
    inputs: ScatterInputs,
    plan: _ScatterLaunchPlan,
    options: ScatterOptions,
    lhs_dtype: jnp.dtype,
) -> _ScatterOutputRefs:
    """Build the HBM ``out_shape`` PyTree for ``gmm_v2_mlp_scatter``."""
    size_n = plan.cfgs.down.dims.size_n
    row_lanes = size_n // SCATTER_ROW_SUBLANES
    recv_shape = cast(
        "jax.Array",
        pltpu.HBM((options.num_recv_rows, SCATTER_ROW_SUBLANES, row_lanes), lhs_dtype),
    )
    extra_recv_shape = (
        cast(
            "jax.Array",
            pltpu.HBM(
                (options.num_extra_recv_rows, *inputs.extra.rows.shape[1:]),
                inputs.extra.rows.dtype,
            ),
        )
        if inputs.extra is not None
        else None
    )
    tail_out_shape: jax.Array | None = None
    if inputs.tail is not None and plan.tail_cfg is not None:
        tp_size, _ = plan.tail_cfg
        tokens_per_tp_rank = inputs.tail.routes.tp_rank.shape[1]
        tail_out_shape = cast(
            "jax.Array",
            pltpu.HBM(
                (tp_size * tokens_per_tp_rank, SCATTER_ROW_SUBLANES, row_lanes),
                lhs_dtype,
            ),
        )
    return _ScatterOutputRefs(
        recv=recv_shape, extra_recv=extra_recv_shape, tail_out=tail_out_shape
    )


def _scatter_kernel_name(
    cfgs: MlpConfigs,
    options: ScatterOptions,
    *,
    has_extra: bool,
    has_tail: bool,
) -> str:
    """Format the Pallas kernel name for ``gmm_v2_mlp_scatter``."""
    dims = cfgs.up.dims
    size_n = cfgs.down.dims.size_n
    name = (
        f"gmm_v2_mlp_scatter-g_{dims.size_group}-m_{dims.size_m}-k_{dims.size_k}"
        f"-act_{options.mlp.fuse_act}-n_{dims.size_n}-out_n_{size_n}-tm_{cfgs.tile_m}"
        f"-bm_{'_'.join(map(str, cfgs.bucket_sizes))}-p_{cfgs.up_parts}"
        f"-c{options.collective_id}"
    )
    if has_extra:
        name += "-x"
    if has_tail:
        name += "-t"
    return name


@jax.jit(static_argnames=["options"])
def gmm_v2_mlp_scatter(
    inputs: ScatterInputs,
    weights: MlpWeights,
    *,
    options: ScatterOptions,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Run ``gmm_v2_mlp`` and DMA each output row to its owner's receive buffer.

    Output row ``j`` is written to row ``dest_row[j]`` of member
    ``dest_member[j]``'s receive buffer as soon as its down projection completes,
    overlapping transfers with subsequent experts. When ``inputs.extra`` is set,
    those rows transfer at entry overlapping expert compute. When ``inputs.tail``
    is set, this member sums its owned tokens in chunks and pushes the summed
    blocks to all TP peers of its engine, returning ``[tp_size *
    tokens_per_tp_rank, 16, size_n // 16]``.

    DMA bounds contract:
        Because the kernel compiles with ``disable_bounds_checks=True``, callers
        MUST guarantee that for every active row ``j < group_sizes.sum()``,
        ``0 <= dest_member[j] < math.prod(axis_sizes)`` and
        ``0 <= dest_row[j] < options.num_recv_rows`` (and for ``inputs.extra``,
        ``0 <= extra.dest_member[i] < math.prod(axis_sizes)`` and
        ``0 <= extra.dest_row[i] < options.num_extra_recv_rows`` for every
        ``i < extra.expected_counts[1]``). Out-of-range indices are not clamped
        and write out of bounds.

    Owner-tail contracts:
        - ``inputs.tail.fits[0]`` MUST be uniform across all TP peers of each
          engine; a mismatch deadlocks peer DMAs and semaphore waits.
        - When ``inputs.tail.fits[0] == 0``, the tail skips all sums and pushes,
          leaving ``tail_out`` unspecified (callers must not read it).
        - At ``tp_size == 4``, the peer-forwarding path assumes consecutive TP
          ranks ``(0, 1)`` and ``(2, 3)`` form chip-local sibling pairs.

    Args:
        inputs: Grouped dynamic inputs (activations, group sizes, targets, and
            optional extra rows and owner tail).
        weights: Gate/up and down weights with 4-D block scales.
        options: Static mesh axes, receive capacities, collective ID, and MLP
            tiling options.

    Returns:
        When ``inputs.tail`` is provided, the engine's summed output
        ``[tp_size * tokens_per_tp_rank, 16, size_n // 16]`` (valid only when
        ``inputs.tail.fits[0] != 0``). Otherwise ``recv`` when ``inputs.extra``
        is None, or ``(recv, extra_recv)`` when ``inputs.extra`` is provided.

    Raises:
        ValueError: If shapes, dtypes, DMA bounds, tail geometry, or VMEM budget
            checks fail.
    """
    if inputs.lhs.ndim != _LHS_NDIM:
        msg = f"gmm_v2_mlp_scatter requires 2-D lhs, got shape {inputs.lhs.shape}"
        raise ValueError(msg)
    if inputs.lhs.shape[0] <= 0:
        msg = (
            "gmm_v2_mlp_scatter does not support empty activations "
            f"(size_m <= 0), got shape {inputs.lhs.shape}"
        )
        raise ValueError(msg)
    if weights.w2.ndim == _WEIGHT_NDIM:
        _validate_scatter_targets_and_extra(inputs, options, weights.w2.shape[2])
    lhs, targets, group_offset = _pad_scatter_inputs(inputs)
    plan = _prepare_scatter_plan(inputs, weights, lhs, group_offset, options)
    cfgs = plan.cfgs
    w1_scale = cast("jax.Array", weights.w1_scale).astype(jnp.float32)
    w2_scale = cast("jax.Array", weights.w2_scale).astype(jnp.float32)

    scratch_spec = _build_scatter_scratch_spec(plan, weights, inputs, lhs.dtype)
    hbm_ref = cast("jax.Array", pl.BlockSpec(memory_space=pltpu.HBM))
    extra_scalar = (
        _ScatterExtraScalarRefs(
            dest_member=inputs.extra.dest_member,
            dest_row=inputs.extra.dest_row,
            expected_counts=inputs.extra.expected_counts,
        )
        if inputs.extra is not None
        else None
    )
    extra_rows_in = (
        pltpu.with_memory_space_constraint(inputs.extra.rows, pltpu.HBM)
        if inputs.extra is not None
        else None
    )
    scalar_inputs = _ScatterScalarRefs(
        mlp=_MlpScalarRefs(group_sizes=inputs.group_sizes, group_offset=group_offset),
        targets=targets,
        extra=extra_scalar,
        tail=inputs.tail,
    )
    tensor_inputs = _ScatterInputRefs(
        mlp=_MlpInputRefs(
            lhs=lhs,
            w1=cast("jax.Array", weights.w1),
            w1_scale=w1_scale,
            w2=cast("jax.Array", weights.w2),
            w2_scale=w2_scale,
        ),
        extra_rows=extra_rows_in,
    )
    in_spec = _ScatterInputRefs(
        mlp=_MlpInputRefs(
            lhs=hbm_ref, w1=hbm_ref, w1_scale=hbm_ref, w2=hbm_ref, w2_scale=hbm_ref
        ),
        extra_rows=hbm_ref if inputs.extra is not None else None,
    )
    out_specs = _ScatterOutputRefs(
        recv=hbm_ref,
        extra_recv=hbm_ref if inputs.extra is not None else None,
        tail_out=hbm_ref if inputs.tail is not None else None,
    )
    cost_up = get_cost_estimate(cfgs.up)
    cost_down = get_cost_estimate(cfgs.down)
    cost = pl.CostEstimate(
        flops=cost_up.flops + cost_down.flops,
        bytes_accessed=cost_up.bytes_accessed + cost_down.bytes_accessed,
        transcendentals=0,
    )
    kernel_cfg = _ScatterKernelConfig(
        cfgs=cfgs,
        axes=options.axes,
        axis_sizes=options.axis_sizes,
        tail_cfg=plan.tail_cfg,
    )
    compiler_vmem_limit_bytes = _mlp_compiler_vmem_limit_bytes(
        options.mlp, pltpu.get_tpu_info().vmem_capacity_bytes
    )
    result: _ScatterOutputRefs = pl.pallas_call(
        functools.partial(
            _scatter_kernel_entry, config=kernel_cfg, scratch_spec=scratch_spec
        ),
        out_shape=_build_scatter_out_shape(inputs, plan, options, lhs.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[in_spec],
            out_specs=out_specs,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=compiler_vmem_limit_bytes,
            disable_bounds_checks=True,
            collective_id=options.collective_id,
        ),
        name=_scatter_kernel_name(
            cfgs,
            options,
            has_extra=inputs.extra is not None,
            has_tail=inputs.tail is not None,
        ),
        cost_estimate=cost,
    )(scalar_inputs, tensor_inputs)
    if inputs.tail is not None and result.tail_out is not None:
        return result.tail_out
    if inputs.extra is not None and result.extra_recv is not None:
        return (result.recv, result.extra_recv)
    return result.recv
