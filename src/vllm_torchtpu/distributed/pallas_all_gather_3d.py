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
"""Multi-color micro-batched bidirectional open-line 3D Pallas all-gather.

On non-wrapped 3D meshes such as 2x2x4 (16 chips) and 2x4x4 (32 chips), XLA's
``ReplicaGroupsOn2DPlane`` and ``ReplicaGroupsOn3DPlane`` reject axes of size
> 2 without wraparound, collapsing full all-gathers to a single 1D link
(~170 GB/s). Splitting local rows into tile-aligned colors with permuted
3-axis orders and bidirectional open-line flooding (``+1`` / ``-1``, zero
wraparound hops) via ``pltpu.make_async_remote_copy`` drives all three torus
axes simultaneously with exact 3-way link balance:

- ``2x2x2`` (8 chips):  3 colors, weights ``(1, 1, 1)`` -> 3.00x balance.
- ``2x2x4`` (16 chips): 4 colors, weights ``(1, 1, 2, 2)`` -> 3.00x balance.
- ``2x4x4`` (32 chips): 4 colors, weights ``(17, 17, 28, 28)`` -> 3.00x balance.

Colors are further split into row micro-batches scheduled by a deterministic
compile-time event order with per-``(color, mb, dir)`` DMA semaphores and zero
cross-color stage barriers, so short phases feed downstream axes immediately
while long phases are still in flight. Writes go directly into contiguous HBM
row slices of ``out_ref[rank, r0:r1, :]`` so ``out_ref.reshape(N * M_loc, K)``
returns exact rank order with zero copy and zero transpose.
"""

import hashlib
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SUPPORTED_PALLAS_AG3D_SIZES = (8, 16, 32)
SUPPORTED_AG_MODES = ("default", "pallas_3d")
_COLLECTIVE_ID = 19
_COLLECTIVE_ID_BF16 = 21
_COLLECTIVE_ID_DC_S8 = 22
_COLLECTIVE_ID_DC_BF16 = 23


def _select_ag3d_collective_id(itemsize: int, *, path: str, distinct_cid: bool) -> int:
    if not distinct_cid:
        return _COLLECTIVE_ID
    if path == "direct":
        return _COLLECTIVE_ID_DC_S8 if itemsize == 1 else _COLLECTIVE_ID_DC_BF16
    return _COLLECTIVE_ID if itemsize == 1 else _COLLECTIVE_ID_BF16


def _run_exit_barrier(pl_mod: Any, exit_sem: Any, n: int) -> None:
    for r in range(n):
        pl_mod.semaphore_signal(
            exit_sem,
            inc=1,
            device_id=(r,),
            device_id_type=pl_mod.DeviceIdType.MESH,
        )
    pl_mod.semaphore_wait(exit_sem, n)


@dataclass(frozen=True)
class AG3DPlan:
    num_devices: int
    extents: tuple[int, int, int]
    orders: tuple[tuple[int, int, int], ...]
    weights: tuple[int, ...]
    # coords_table[rank] = normalized (x, y, z) in [0, Ex) x [0, Ey) x [0, Ez).
    coords_table: tuple[tuple[int, int, int], ...]
    # dev_at[x][y][z] = mesh rank in [0, N).
    dev_at: tuple[tuple[tuple[int, ...], ...], ...]
    summary: str


@dataclass(frozen=True)
class AG3DEvent:
    slot: int
    color: int
    mb: int
    phase: int
    step: int
    axis: int
    r_start: int
    r_width: int
    processed: tuple[int, ...]
    prefixes: tuple[tuple[int, ...], ...]


def _canonical_3d_extents(num_devices: int) -> tuple[int, int, int]:
    if num_devices == 8:
        return (2, 2, 2)
    if num_devices == 16:
        return (2, 2, 4)
    if num_devices == 32:
        return (2, 4, 4)
    raise ValueError(
        f"Unsupported pallas_3d AG device count {num_devices}; "
        f"expected one of {SUPPORTED_PALLAS_AG3D_SIZES}"
    )


def _balanced_orders_and_weights(
    extents: tuple[int, int, int],
) -> tuple[tuple[tuple[int, int, int], ...], tuple[int, ...]]:
    s = sorted(extents)
    if s == [2, 2, 2]:
        return ((0, 1, 2), (1, 2, 0), (2, 0, 1)), (1, 1, 1)
    if s == [2, 2, 4]:
        ax_b = extents.index(4)
        other = [ax for ax in range(3) if ax != ax_b]
        ax_a, ax_s = other[0], other[1]
        # 4-color exact balance (loads per color: (4,8,3),(8,4,3),(1,8,6),(8,1,6)):
        # weights (1, 1, 2, 2) -> (x, y, z) = (30, 30, 30) / 6 = (5, 5, 5).
        return (
            (ax_b, ax_a, ax_s),
            (ax_b, ax_s, ax_a),
            (ax_a, ax_b, ax_s),
            (ax_s, ax_b, ax_a),
        ), (1, 1, 2, 2)
    if s == [2, 4, 4]:
        ax_s = extents.index(2)
        other = [ax for ax in range(3) if ax != ax_s]
        ax_a, ax_b = other[0], other[1]
        # 4-color balance ((1,6,24),(1,24,6),(16,3,12),(16,12,3)); weights 17,17,28,28.
        # weights (17, 17, 28, 28) -> (x, y, z) = (930, 930, 930) / 90 = 10.33.
        return (
            (ax_s, ax_a, ax_b),
            (ax_s, ax_b, ax_a),
            (ax_a, ax_b, ax_s),
            (ax_b, ax_a, ax_s),
        ), (17, 17, 28, 28)
    raise ValueError(f"Unsupported 3D extents {extents} for pallas_3d AG")


def make_ag3d_plan(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[AG3DPlan | None, str]:
    """Build a verified bidirectional open-line 3D AG plan from device coords."""
    n = len(coords)
    if n not in SUPPORTED_PALLAS_AG3D_SIZES:
        return (
            None,
            f"pallas_3d AG requires N in {SUPPORTED_PALLAS_AG3D_SIZES}, got {n}",
        )
    if any(c is None for c in coords):
        ex, ey, ez = _canonical_3d_extents(n)
        resolved = [(i % ex, (i // ex) % ey, i // (ex * ey)) for i in range(n)]
        tag = "no_coords_canonical"
    else:
        resolved = [tuple(int(v) for v in c) for c in coords if c is not None]
        if any(len(c) != 3 for c in resolved):
            return None, "pallas_3d AG requires 3D device coords"
        tag = "coords"

    axes_vals = [sorted({c[ax] for c in resolved}) for ax in range(3)]
    extents = (len(axes_vals[0]), len(axes_vals[1]), len(axes_vals[2]))
    if sorted(extents) not in ([2, 2, 2], [2, 2, 4], [2, 4, 4]):
        return None, f"pallas_3d AG requires 2x2x2/2x2x4/2x4x4 extents, got {extents}"
    if extents[0] * extents[1] * extents[2] != n:
        return None, f"pallas_3d AG extents {extents} do not cover {n} devices"

    val_to_idx = [{v: i for i, v in enumerate(axes_vals[ax])} for ax in range(3)]
    norm = tuple(
        (val_to_idx[0][c[0]], val_to_idx[1][c[1]], val_to_idx[2][c[2]])
        for c in resolved
    )
    if len(set(norm)) != n:
        return None, "pallas_3d AG found duplicate normalized 3D coords"

    ex, ey, ez = extents
    grid = [[[-1 for _ in range(ez)] for _ in range(ey)] for _ in range(ex)]
    for rank, (x, y, z) in enumerate(norm):
        grid[x][y][z] = rank
    if any(grid[x][y][z] < 0 for x in range(ex) for y in range(ey) for z in range(ez)):
        return None, "pallas_3d AG mesh grid is incomplete"

    orders, weights = _balanced_orders_and_weights(extents)
    dev_at = tuple(tuple(tuple(row) for row in plane) for plane in grid)
    summary = f"{tag} extents={extents} orders={orders} weights={weights}"
    return (
        AG3DPlan(
            num_devices=n,
            extents=extents,
            orders=orders,
            weights=weights,
            coords_table=norm,
            dev_at=dev_at,
            summary=summary,
        ),
        summary,
    )


def _compute_split_units(
    m_loc: int,
    weights: Sequence[int],
    *,
    row_unit: int,
) -> list[int]:
    if m_loc <= 0 or m_loc % row_unit != 0:
        return []
    total_units = m_loc // row_unit
    w_sum = sum(weights)
    raw = [total_units * w / w_sum for w in weights]
    units = [int(r) for r in raw]
    rem = total_units - sum(units)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - units[i], reverse=True)
    for idx in order[:rem]:
        units[idx] += 1
    return units


def compute_row_splits(
    m_loc: int,
    weights: Sequence[int],
    *,
    row_unit: int,
) -> tuple[tuple[int, int], ...]:
    """Split ``m_loc`` rows into contiguous ``row_unit``-aligned slices."""
    units = _compute_split_units(m_loc, weights, row_unit=row_unit)
    splits: list[tuple[int, int]] = []
    start = 0
    for u in units:
        if u > 0:
            width = u * row_unit
            splits.append((start, width))
            start += width
    return tuple(splits)


def assign_row_splits(
    m_loc: int,
    weights: Sequence[int],
    orders: Sequence[tuple[int, int, int]],
    *,
    row_unit: int,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int, int], ...]]:
    """Split ``m_loc`` rows and pair each non-empty slice with its original order."""
    units = _compute_split_units(m_loc, weights, row_unit=row_unit)
    splits: list[tuple[int, int]] = []
    active_orders: list[tuple[int, int, int]] = []
    start = 0
    for u, axis_order in zip(units, orders):
        if u > 0:
            width = u * row_unit
            splits.append((start, width))
            active_orders.append(axis_order)
            start += width
    return tuple(splits), tuple(active_orders)


def compute_link_loads(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    row_splits: Sequence[tuple[int, int]],
) -> tuple[float, float, float]:
    """Compute worst directed link load (in rows) per axis (x, y, z)."""
    loads = [0.0, 0.0, 0.0]
    for order, (_, width) in zip(orders, row_splits):
        held = 1
        for d in order:
            ext = extents[d]
            loads[d] += (ext - 1) * held * width
            held *= ext
    return (loads[0], loads[1], loads[2])


def _find_axis_strides(plan: AG3DPlan) -> tuple[int, int, int] | None:
    """Return affine ``(sx, sy, sz)`` strides if ``dev_at`` is linear, else None."""
    ex, ey, ez = plan.extents
    d0 = int(plan.dev_at[0][0][0])
    sx = int(plan.dev_at[1][0][0]) - d0 if ex > 1 else 0
    sy = int(plan.dev_at[0][1][0]) - d0 if ey > 1 else 0
    sz = int(plan.dev_at[0][0][1]) - d0 if ez > 1 else 0
    for x in range(ex):
        for y in range(ey):
            for z in range(ez):
                if int(plan.dev_at[x][y][z]) != d0 + sx * x + sy * y + sz * z:
                    return None
    return (sx, sy, sz)


def _contiguous_runs(offsets: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Group integer offsets into maximal ascending ``(start, count)`` runs."""
    if not offsets:
        return ()
    s = sorted(offsets)
    runs: list[tuple[int, int]] = []
    start = prev = s[0]
    for v in s[1:]:
        if v == prev + 1:
            prev = v
        else:
            runs.append((start, prev - start + 1))
            start = prev = v
    runs.append((start, prev - start + 1))
    return tuple(runs)


def _event_prefix_runs(
    ev: AG3DEvent, strides: tuple[int, int, int]
) -> tuple[tuple[int, int], ...]:
    """Maximal contiguous rank-offset runs for ``ev.prefixes`` on affine meshes."""
    offs = [
        sum(pv * strides[pd] for pd, pv in zip(ev.processed, pref))
        for pref in ev.prefixes
    ]
    return _contiguous_runs(offs)


_AG3D_VMEM_SOFT_LIMIT_MIB = 104.0
_AG3D_VMEM_LIMIT_BYTES = 96 * 1024 * 1024
_AG3D_VMEM_EXPANDED_LIMIT_BYTES = 104 * 1024 * 1024
_AG3D_VMEM_MAX_LIMIT_BYTES = 112 * 1024 * 1024


def _resolve_ag3d_overrides() -> tuple[
    int, int, bool, bool, bool, bool, bool, bool, int, bool, bool, bool, bool, bool
]:
    from vllm_torchtpu import envs

    return (
        int(envs.TPU_PALLAS_AG3D_ROW_UNIT),
        int(envs.TPU_PALLAS_AG3D_NUM_MB),
        bool(envs.TPU_PALLAS_AG3D_WORK_HBM),
        bool(envs.TPU_PALLAS_AG3D_WORK_VMEM),
        bool(envs.TPU_PALLAS_AG3D_16CH_3C),
        bool(envs.TPU_PALLAS_AG3D_EXIT_BARRIER),
        bool(envs.TPU_PALLAS_AG3D_DISTINCT_CID),
        bool(envs.TPU_PALLAS_AG3D_WAVE_ACK),
        int(envs.TPU_PALLAS_AG3D_WAVE_ACK_RD),
        bool(envs.TPU_PALLAS_AG3D_WAVE_ACK_DB),
        bool(envs.TPU_PALLAS_AG3D_WAVE_ACK_EARLY_STORE),
        bool(envs.TPU_PALLAS_AG3D_WAVE_ACK_DIRECT_VMEM),
        bool(envs.TPU_PALLAS_AG3D_WAVE_ACK_NEIGHBOR_SYNC),
        bool(envs.TPU_PALLAS_AG3D_WAVE_ACK_MB128),
    )


def _resolve_effective_ag3d_plan(plan: AG3DPlan, *, use_16ch_3c: bool) -> AG3DPlan:
    """Optionally swap 16ch cur4 for the 3-color (1,3,4) plan (93.0% eff)."""
    if not use_16ch_3c or sorted(plan.extents) != [2, 2, 4]:
        return plan
    long_ax = max(range(3), key=lambda d: plan.extents[d])
    s0, s1 = [d for d in range(3) if d != long_ax]
    # For extents=(2,2,4), gives ((0,1,2), (2,0,1), (2,1,0)) with weights (2,3,3)
    # and nmb=3: c0 is canonical identity (128 rows), non-id is 384 rows (48 MiB
    # s8 / 96 MiB bf16 -> both fit in VMEM!), and 93.0% schedule efficiency.
    orders_3c = (
        (s0, s1, long_ax),
        (long_ax, s0, s1),
        (long_ax, s1, s0),
    )
    return AG3DPlan(
        num_devices=plan.num_devices,
        extents=plan.extents,
        orders=orders_3c,
        weights=(2, 3, 3),
        coords_table=plan.coords_table,
        dev_at=plan.dev_at,
        summary=f"ag3d_16ch_3c({plan.extents})",
    )


def _build_scatter_runs(rank_of_pos_c: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    """Split ``rank_of_pos[c]`` into maximal contiguous runs.

    Each tuple is ``(pos0, dst0, length)``.
    """
    n = int(rank_of_pos_c.shape[0])
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        dst0 = int(rank_of_pos_c[i])
        j = i + 1
        while j < n and int(rank_of_pos_c[j]) == dst0 + (j - i):
            j += 1
        runs.append((i, dst0, j - i))
        i = j
    return tuple(runs)


def _select_ag3d_vmem_limit_bytes(total_vmem_mib: float) -> int:
    if total_vmem_mib > 96.0:
        return _AG3D_VMEM_MAX_LIMIT_BYTES
    if total_vmem_mib > 88.0:
        return _AG3D_VMEM_EXPANDED_LIMIT_BYTES
    return _AG3D_VMEM_LIMIT_BYTES


def build_ag3d_slot_perm_tables(
    plan: AG3DPlan, orders: Sequence[tuple[int, int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``rank_of_pos[c, pos]`` and ``pos_of_rank[c, rank]`` for AG3D.

    Position ``pos = i2 * (e1 * e0) + i1 * e0 + i0`` in ``(o2, o1, o0)`` order
    makes every AG3D phase's source/dest ranks a single flat contiguous slice
    in per-slot HBM scratch (phase 0: 1 rank, phase 1: e0, phase 2: e1 * e0).
    """
    n = plan.num_devices
    extents = plan.extents
    dev_at = plan.dev_at
    num_colors = len(orders)
    rank_of_pos = np.zeros((num_colors, n), dtype=np.int32)
    pos_of_rank = np.zeros((num_colors, n), dtype=np.int32)
    for c, order in enumerate(orders):
        o0, o1, o2 = order
        e0, e1, e2 = extents[o0], extents[o1], extents[o2]
        pos = 0
        for i2 in range(e2):
            for i1 in range(e1):
                for i0 in range(e0):
                    coord = [0, 0, 0]
                    coord[o0] = i0
                    coord[o1] = i1
                    coord[o2] = i2
                    r = int(dev_at[coord[0]][coord[1]][coord[2]])
                    rank_of_pos[c, pos] = r
                    pos_of_rank[c, r] = pos
                    pos += 1
    return rank_of_pos, pos_of_rank


def _disable_sem_checks() -> bool:
    from vllm_torchtpu import envs

    return bool(envs.TPU_PALLAS_3D_DISABLE_SEM_CHECKS)


def _select_row_unit(
    m_loc: int,
    itemsize: int,
    extents: tuple[int, int, int] = (2, 2, 2),
    override: int = 0,
) -> int | None:
    if override > 0:
        if m_loc % override == 0:
            return override
        logger.warning_once(
            "TPU_PALLAS_AG3D_ROW_UNIT=%d does not divide m_loc=%d; ignoring override.",
            override,
            m_loc,
        )
    # TPU i8 layout uses 64-row major tiles ((64, 128)(4, 1)); Mosaic rejects
    # DMA slices whose row offset or width is not 64-aligned when >= 64 (or
    # non-divisor of 64 such as 48/96). TPU bf16 HBM/VMEM packed tiles are
    # 16 rows ((8, 128)(2, 1)); smaller tiles can fail BoundsCheck 3 on
    # dma.hbm_to_vmem for unaligned row counts, so never auto-select
    # row_unit < 16.
    del extents, itemsize
    preferred = (64, 32, 16)
    for u in preferred:
        if m_loc % u == 0:
            return u
    return None


def _select_micro_batches(
    splits: Sequence[tuple[int, int]],
    row_unit: int,
    extents: tuple[int, int, int] = (2, 2, 2),
    override: int = 0,
) -> int:
    del splits, row_unit
    if override > 0:
        return override
    # Keep DMA descriptor / scalar-spill counts low:
    # - 8ch (2x2x2): 1 mb/color hits 88.9-98.9% eff with only 3 slots / 9 events.
    # - 16ch/32ch: 2 mb/color cuts DMA_GENERAL ~2-3.3x vs nmb=8 while keeping
    #   ~78-85% schedule eff (eliminating the ~115-120 us fixed launch overhead).
    if sorted(extents) == [2, 2, 2]:
        return 1
    return 2


def build_ag3d_schedule(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    splits: Sequence[tuple[int, int]],
    *,
    row_unit: int,
    num_mb: int | None = None,
) -> tuple[tuple[AG3DEvent, ...], int, float]:
    """Build a deadlock-free, barrier-free static micro-batch schedule.

    Returns ``(events, num_slots, simulated_wall_rows)``. Every slot corresponds
    to one ``(color, micro_batch)`` slice and advances strictly causally through
    ``(phase, step)`` events using a greedy earliest-finish-time model on the
    three torus axes (all ranks execute the identical event sequence).
    """
    if num_mb is None:
        num_mb = _select_micro_batches(splits, row_unit, extents)

    slot_queues: list[list[AG3DEvent]] = []
    slot_idx = 0
    for c, ((r_start, r_width), order) in enumerate(zip(splits, orders)):
        mb_count = min(num_mb, max(1, r_width // row_unit))
        mb_splits = compute_row_splits(r_width, [1] * mb_count, row_unit=row_unit)
        for mb, (rel_start, mb_w) in enumerate(mb_splits):
            abs_start = r_start + rel_start
            q: list[AG3DEvent] = []
            for p in range(3):
                d = order[p]
                processed = order[:p]
                prefixes = (
                    tuple(itertools.product(*(range(extents[pd]) for pd in processed)))
                    if processed
                    else ((),)
                )
                for s in range(extents[d] - 1):
                    q.append(
                        AG3DEvent(
                            slot=slot_idx,
                            color=c,
                            mb=mb,
                            phase=p,
                            step=s,
                            axis=d,
                            r_start=abs_start,
                            r_width=mb_w,
                            processed=processed,
                            prefixes=prefixes,
                        )
                    )
            slot_queues.append(q)
            slot_idx += 1

    # Greedy earliest-ready, earliest-phase, largest-step-first scheduling
    # across the 3 bidirectional axes (pushes 88-99% corner-egress efficiency
    # on 2x2x2, 2x2x4, and 2x4x4). For a step with `prefixes` on axis `d`,
    # worst directed link cost in rows is `len(prefixes) * r_width`.
    num_slots = len(slot_queues)
    axis_busy = [0.0, 0.0, 0.0]
    slot_ready = [0.0] * num_slots
    slot_pos = [0] * num_slots
    events: list[AG3DEvent] = []
    remaining = sum(len(q) for q in slot_queues)
    while remaining > 0:
        best_key: tuple[float, float, float, int] | None = None
        best_si = -1
        for si in range(num_slots):
            pos = slot_pos[si]
            q = slot_queues[si]
            if pos >= len(q):
                continue
            ev = q[pos]
            cost = float(len(ev.prefixes) * ev.r_width)
            start_t = max(axis_busy[ev.axis], slot_ready[si])
            key = (start_t, float(ev.phase), -cost, si)
            if best_key is None or key < best_key:
                best_key = key
                best_si = si
        pos = slot_pos[best_si]
        ev = slot_queues[best_si][pos]
        cost = float(len(ev.prefixes) * ev.r_width)
        start_t = max(axis_busy[ev.axis], slot_ready[best_si])
        end_t = start_t + cost
        axis_busy[ev.axis] = end_t
        slot_ready[best_si] = end_t
        events.append(ev)
        slot_pos[best_si] = pos + 1
        remaining -= 1

    return tuple(events), num_slots, max(axis_busy)


def pallas_3d_all_gather_jax(
    x: jax.Array,
    axis_name: str,
    plan: AG3DPlan,
    *,
    barrier: bool = True,
    interpret: Any = False,
    row_unit_override: int | None = None,
    num_mb_override: int | None = None,
    work_hbm_override: bool | None = None,
    work_vmem_override: bool | None = None,
    use_16ch_3c_override: bool | None = None,
    exit_barrier_override: bool | None = None,
    distinct_cid_override: bool | None = None,
    wave_ack_override: bool | None = None,
    wave_ack_rd_override: int | None = None,
    wave_ack_db_override: bool | None = None,
    wave_ack_early_store_override: bool | None = None,
    wave_ack_direct_vmem_override: bool | None = None,
    wave_ack_neighbor_sync_override: bool | None = None,
    wave_ack_mb128_override: bool | None = None,
) -> jax.Array:
    """Gather 2D ``x`` [M_loc, K] -> [N * M_loc, K] via open-line 3D RDMA."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    m_loc, k = x.shape
    if (
        row_unit_override is None
        or num_mb_override is None
        or work_hbm_override is None
        or work_vmem_override is None
        or use_16ch_3c_override is None
        or exit_barrier_override is None
        or distinct_cid_override is None
        or wave_ack_override is None
        or wave_ack_rd_override is None
        or wave_ack_db_override is None
        or wave_ack_early_store_override is None
        or wave_ack_direct_vmem_override is None
        or wave_ack_neighbor_sync_override is None
        or wave_ack_mb128_override is None
    ):
        (
            env_ru,
            env_nmb,
            env_wh,
            env_wv,
            env_3c,
            env_eb,
            env_dcid,
            env_wack,
            env_wack_rd,
            env_wack_db,
            env_wack_es,
            env_wack_dv,
            env_wack_ns,
            env_wack_m128,
        ) = _resolve_ag3d_overrides()
        ru_ovr = env_ru if row_unit_override is None else row_unit_override
        nmb_ovr = env_nmb if num_mb_override is None else num_mb_override
        use_work_hbm = env_wh if work_hbm_override is None else work_hbm_override
        use_work_vmem = env_wv if work_vmem_override is None else work_vmem_override
        use_16ch_3c = env_3c if use_16ch_3c_override is None else use_16ch_3c_override
        use_exit_barrier = (
            env_eb if exit_barrier_override is None else exit_barrier_override
        )
        use_distinct_cid = (
            env_dcid if distinct_cid_override is None else distinct_cid_override
        )
        use_wave_ack = env_wack if wave_ack_override is None else wave_ack_override
        wack_rd = env_wack_rd if wave_ack_rd_override is None else wave_ack_rd_override
        wack_db = env_wack_db if wave_ack_db_override is None else wave_ack_db_override
        wack_es = (
            env_wack_es
            if wave_ack_early_store_override is None
            else wave_ack_early_store_override
        )
        wack_dv = (
            env_wack_dv
            if wave_ack_direct_vmem_override is None
            else wave_ack_direct_vmem_override
        )
        wack_ns = (
            env_wack_ns
            if wave_ack_neighbor_sync_override is None
            else wave_ack_neighbor_sync_override
        )
        wack_m128 = (
            env_wack_m128
            if wave_ack_mb128_override is None
            else wave_ack_mb128_override
        )
    else:
        (
            ru_ovr,
            nmb_ovr,
            use_work_hbm,
            use_work_vmem,
            use_16ch_3c,
            use_exit_barrier,
            use_distinct_cid,
            use_wave_ack,
            wack_rd,
            wack_db,
            wack_es,
            wack_dv,
            wack_ns,
            wack_m128,
        ) = (
            row_unit_override,
            num_mb_override,
            work_hbm_override,
            work_vmem_override,
            use_16ch_3c_override,
            exit_barrier_override,
            distinct_cid_override,
            wave_ack_override,
            wave_ack_rd_override,
            wave_ack_db_override,
            wave_ack_early_store_override,
            wave_ack_direct_vmem_override,
            wave_ack_neighbor_sync_override,
            wave_ack_mb128_override,
        )
    plan = _resolve_effective_ag3d_plan(plan, use_16ch_3c=use_16ch_3c)
    if use_wave_ack:
        if k % 128 != 0:
            logger.warning_once(
                "pallas_3d AG wave_ack falling back to jax.lax.all_gather: "
                "k=%d not divisible by 128 (m_loc=%d, dtype=%s).",
                k,
                m_loc,
                x.dtype,
            )
            return jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=True)
        res_wack = _pallas_3d_ag_wave_ack(
            x,
            axis_name,
            plan,
            barrier=barrier,
            distinct_cid=use_distinct_cid,
            ring_depth=wack_rd,
            double_buf=wack_db,
            early_store=wack_es,
            direct_vmem=wack_dv,
            neighbor_sync=wack_ns,
            allow_mb128=wack_m128,
            interpret=interpret,
        )
        if res_wack is None:
            logger.warning_once(
                "pallas_3d AG wave_ack falling back to jax.lax.all_gather "
                "for m_loc=%d, k=%d, dtype=%s.",
                m_loc,
                k,
                x.dtype,
            )
            return jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=True)
        return res_wack
    row_unit = _select_row_unit(m_loc, x.dtype.itemsize, plan.extents, ru_ovr)
    if row_unit is None or k % 128 != 0:
        logger.warning_once(
            "pallas_3d AG falling back to jax.lax.all_gather: "
            "row_unit=%s, m_loc=%d, k=%d, dtype=%s.",
            row_unit,
            m_loc,
            k,
            x.dtype,
        )
        return jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=True)
    splits, active_orders = assign_row_splits(
        m_loc, plan.weights, plan.orders, row_unit=row_unit
    )
    if not splits:
        logger.warning_once(
            "pallas_3d AG falling back to jax.lax.all_gather: "
            "no row splits for m_loc=%d, row_unit=%d.",
            m_loc,
            row_unit,
        )
        return jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=True)
    if x.dtype.itemsize == 1 and any(
        (r_start % 64 != 0)
        or (r_width >= 64 and r_width % 64 != 0)
        or (r_width < 64 and 64 % r_width != 0)
        for r_start, r_width in splits
    ):
        logger.warning_once(
            "pallas_3d AG falling back to jax.lax.all_gather: "
            "int8 splits %s not 64-aligned (m_loc=%d).",
            splits,
            m_loc,
        )
        return jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=True)

    n = plan.num_devices
    extents = plan.extents
    if nmb_ovr <= 0 and use_16ch_3c and sorted(extents) == [2, 2, 4]:
        num_mb = 3
    else:
        num_mb = _select_micro_batches(splits, row_unit, extents, nmb_ovr)
    events, num_slots, _ = build_ag3d_schedule(
        extents, active_orders, splits, row_unit=row_unit, num_mb=num_mb
    )
    coords_np = np.asarray(plan.coords_table, dtype=np.int32)
    dev_at_np = np.asarray(plan.dev_at, dtype=np.int32)

    if use_work_vmem:
        res_vmem = _pallas_3d_ag_work_vmem(
            x,
            axis_name,
            plan,
            events,
            num_slots,
            active_orders,
            coords_np,
            dev_at_np,
            barrier=barrier,
            exit_barrier=use_exit_barrier,
            distinct_cid=use_distinct_cid,
            interpret=interpret,
        )
        if res_vmem is not None:
            return res_vmem

    if use_work_hbm:
        return _pallas_3d_ag_work_hbm(
            x,
            axis_name,
            plan,
            events,
            num_slots,
            active_orders,
            coords_np,
            dev_at_np,
            barrier=barrier,
            exit_barrier=use_exit_barrier,
            distinct_cid=use_distinct_cid,
            interpret=interpret,
        )

    strides = _find_axis_strides(plan)
    ev_runs = (
        tuple(_event_prefix_runs(ev, strides) for ev in events)
        if strides is not None
        else None
    )

    def _kernel(
        coords_ref,
        dev_at_ref,
        x_ref,
        out_ref,
        ici_send,
        ici_recv,
        loc_sem,
        second_barrier,
        *extra_sems,
    ) -> None:
        me = jax.lax.axis_index(axis_name)
        my_coord = [coords_ref[me, ax] for ax in range(3)]

        def _dev_of(coord_list):
            return dev_at_ref[coord_list[0], coord_list[1], coord_list[2]]

        if barrier:
            bsem = pltpu.get_barrier_semaphore()
            for r in range(n):
                pl.semaphore_signal(
                    bsem,
                    inc=1,
                    device_id=(r,),
                    device_id_type=pl.DeviceIdType.MESH,
                )

        # Stage own [M_loc, K] slice directly into HBM out_ref[me, :, :] while
        # the global entry barrier is in flight.
        own_cp = pltpu.make_async_copy(x_ref, out_ref.at[me], loc_sem)
        own_cp.start()
        own_cp.wait()
        if barrier:
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), n)
            # Double-barrier prevents a lagging peer's delayed call-#1 bsem
            # signal from unblocking another rank's call-#2 entry barrier when
            # reusing collective_id across invocations.
            for r in range(n):
                pl.semaphore_signal(
                    second_barrier,
                    inc=1,
                    device_id=(r,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(second_barrier, n)

        def _wait_event(ev_idx: int, ev: AG3DEvent) -> None:
            d = ev.axis
            ext = extents[d]
            s = ev.step
            r_sl = pl.ds(ev.r_start, ev.r_width)
            runs = None if ev_runs is None else ev_runs[ev_idx]
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                    can_recv = (my_coord[d] > 0) & (my_coord[d] - 1 - s >= 0)
                    recv_d = my_coord[d] - 1 - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s
                    can_recv = (my_coord[d] < ext - 1) & (my_coord[d] + 1 + s < ext)
                    recv_d = my_coord[d] + 1 + s

                @pl.when(can_send)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    direction=direction,
                    src_d=src_d,
                    r_sl=r_sl,
                    runs=runs,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    if runs is not None:
                        bc = list(my_coord)
                        for pd in ev.processed:
                            bc[pd] = 0
                        bc[d] = src_d
                        base_rank = _dev_of(bc)
                        for off0, k_ranks in runs:
                            if k_ranks == 1:
                                sl = out_ref.at[base_rank + off0, r_sl, :]
                            else:
                                sl = out_ref.at[
                                    pl.ds(base_rank + off0, k_ranks), r_sl, :
                                ]
                            pltpu.make_async_remote_copy(
                                sl,
                                sl,
                                ici_send.at[ev.slot, d_idx],
                                ici_recv.at[ev_idx, d_idx],
                                device_id=(peer,),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).wait_send()
                    else:
                        for pref in ev.prefixes:
                            sc = list(my_coord)
                            for pd, pv in zip(ev.processed, pref):
                                sc[pd] = pv
                            sc[d] = src_d
                            s_rank = _dev_of(sc)
                            sl = out_ref.at[s_rank, r_sl, :]
                            pltpu.make_async_remote_copy(
                                sl,
                                sl,
                                ici_send.at[ev.slot, d_idx],
                                ici_recv.at[ev_idx, d_idx],
                                device_id=(peer,),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).wait_send()

                @pl.when(can_recv)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    recv_d=recv_d,
                    r_sl=r_sl,
                    runs=runs,
                ):
                    if runs is not None:
                        bc = list(my_coord)
                        for pd in ev.processed:
                            bc[pd] = 0
                        bc[d] = recv_d
                        base_rank = _dev_of(bc)
                        for off0, k_ranks in runs:
                            if k_ranks == 1:
                                sl = out_ref.at[base_rank + off0, r_sl, :]
                            else:
                                sl = out_ref.at[
                                    pl.ds(base_rank + off0, k_ranks), r_sl, :
                                ]
                            pltpu.make_async_copy(
                                sl, sl, ici_recv.at[ev_idx, d_idx]
                            ).wait_recv()
                    else:
                        for pref in ev.prefixes:
                            rc = list(my_coord)
                            for pd, pv in zip(ev.processed, pref):
                                rc[pd] = pv
                            rc[d] = recv_d
                            r_rank = _dev_of(rc)
                            sl = out_ref.at[r_rank, r_sl, :]
                            pltpu.make_async_copy(
                                sl, sl, ici_recv.at[ev_idx, d_idx]
                            ).wait_recv()

        prev_by_slot: dict[int, tuple[int, AG3DEvent]] = {}
        for ev_idx, ev in enumerate(events):
            prev = prev_by_slot.get(ev.slot)
            if prev is not None:
                _wait_event(prev[0], prev[1])

            d = ev.axis
            ext = extents[d]
            s = ev.step
            r_sl = pl.ds(ev.r_start, ev.r_width)
            runs = None if ev_runs is None else ev_runs[ev_idx]
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s

                @pl.when(can_send)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    src_d=src_d,
                    direction=direction,
                    r_sl=r_sl,
                    runs=runs,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    if runs is not None:
                        bc = list(my_coord)
                        for pd in ev.processed:
                            bc[pd] = 0
                        bc[d] = src_d
                        base_rank = _dev_of(bc)
                        for off0, k_ranks in runs:
                            if k_ranks == 1:
                                sl = out_ref.at[base_rank + off0, r_sl, :]
                            else:
                                sl = out_ref.at[
                                    pl.ds(base_rank + off0, k_ranks), r_sl, :
                                ]
                            pltpu.make_async_remote_copy(
                                sl,
                                sl,
                                ici_send.at[ev.slot, d_idx],
                                ici_recv.at[ev_idx, d_idx],
                                device_id=(peer,),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()
                    else:
                        for pref in ev.prefixes:
                            sc = list(my_coord)
                            for pd, pv in zip(ev.processed, pref):
                                sc[pd] = pv
                            sc[d] = src_d
                            s_rank = _dev_of(sc)
                            sl = out_ref.at[s_rank, r_sl, :]
                            pltpu.make_async_remote_copy(
                                sl,
                                sl,
                                ici_send.at[ev.slot, d_idx],
                                ici_recv.at[ev_idx, d_idx],
                                device_id=(peer,),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()

            prev_by_slot[ev.slot] = (ev_idx, ev)

        # Drain every slot's final send + recv before returning so no DMA stays
        # in flight across consecutive layers.
        for slot in range(num_slots):
            prev_idx, prev_ev = prev_by_slot[slot]
            _wait_event(prev_idx, prev_ev)
        if barrier and use_exit_barrier:
            _run_exit_barrier(pl, extra_sems[0], n)

    num_events = len(events)
    dc_scratch = [
        pltpu.SemaphoreType.DMA((num_slots, 2)),
        pltpu.SemaphoreType.DMA((num_events, 2)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.REGULAR,
    ]
    if barrier and use_exit_barrier:
        dc_scratch.append(pltpu.SemaphoreType.REGULAR)
    dc_cid = _select_ag3d_collective_id(
        x.dtype.itemsize, path="direct", distinct_cid=use_distinct_cid
    )
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((n, m_loc, k), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=dc_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=dc_cid,
            has_side_effects=True,
            skip_device_barrier=True,
            disable_semaphore_checks=_disable_sem_checks(),
        ),
        interpret=interpret,
        name=f"pallas_3d_ag_n{n}",
    )(jnp.asarray(coords_np), jnp.asarray(dev_at_np), x)
    return out.reshape(n * m_loc, k)


_AG3D_WAVE_ACK_VMEM_SOFT_LIMIT_MIB = 96.0


@dataclass(frozen=True)
class AG3DMicroOp:
    color: int
    phase: int
    step: int
    axis: int
    g_off: int
    g_size: int
    buf: int


def _select_ag3d_wave_ack_params(
    plan: AG3DPlan,
    m_loc: int,
    k: int,
    itemsize: int,
    *,
    ring_depth: int = 1,
    double_buf: bool = False,
    direct_vmem: bool = False,
    allow_mb128: bool = False,
) -> (
    tuple[
        int,
        int,
        float,
        tuple[tuple[int, int], ...],
        tuple[tuple[int, int, int], ...],
        bool,
    ]
    | None
):
    """Pick wave-ack params ``(mb, max_group, mib, splits, orders, eff_db)``.

    When ``ring_depth == 1`` and ``not double_buf`` (WAVE_ACK v1 default),
    preserves exact mb-first selection. With v2 (``ring_depth > 1`` or
    ``double_buf``), prefers configs with ``g >= min(4, max_span)`` so e.g.
    32ch bf16 selects ``mb=32/16, g=8`` (30 starts) instead of ``mb=64, g=1``
    (124 starts), and cleanly drops ``eff_db`` to ``False`` when double
    buffering would force ``g < 4``. With ``direct_vmem=True``, ``recv_vmem``
    is eliminated (``0 MiB``), keeping ``g=8`` across all shapes.
    """
    n = plan.num_devices
    # TPU bf16 packed HBM tiles are 16 rows ((8, 128)(2, 1)); never
    # auto-select mb=8 (small row tiles fail BoundsCheck 3 on dma.hbm_to_vmem
    # for unaligned row counts). Unaligned m_loc falls back cleanly to stock
    # jax.lax.all_gather.
    if direct_vmem and allow_mb128:
        mb_cands = (128, 64) if itemsize == 1 else (128, 64, 32, 16)
    else:
        mb_cands = (64,) if itemsize == 1 else (64, 32, 16)
    rd = max(1, int(ring_depth))

    def _search(db: bool, min_g_req: int | None):
        num_bufs = 2 if db else 1
        for mb in mb_cands:
            if m_loc <= 0 or m_loc % mb != 0:
                continue
            splits, active_orders = assign_row_splits(
                m_loc, plan.weights, plan.orders, row_unit=mb
            )
            if not splits:
                continue
            if itemsize == 1 and any(r0 % 64 != 0 or rw % 64 != 0 for r0, rw in splits):
                continue
            nc = len(splits)
            if allow_mb128 and mb == 128 and nc < len(plan.orders):
                # Never trade color count (e.g. 32ch 4c -> 2c) for larger mb.
                continue
            max_span = max(
                plan.extents[o[0]] * plan.extents[o[1]] for o in active_orders
            )
            min_g = 1 if min_g_req is None else min(min_g_req, max_span)
            work_mib = num_bufs * nc * n * mb * k * itemsize / (1024 * 1024)
            if work_mib > _AG3D_WAVE_ACK_VMEM_SOFT_LIMIT_MIB:
                continue
            if direct_vmem:
                return mb, max_span, work_mib, splits, active_orders, db
            for g in (8, 4, 2, 1):
                if g > max_span and g != 1:
                    continue
                if g < min_g:
                    continue
                recv_mib = 3 * 2 * rd * g * mb * k * itemsize / (1024 * 1024)
                total_mib = work_mib + recv_mib
                if total_mib <= _AG3D_WAVE_ACK_VMEM_SOFT_LIMIT_MIB:
                    return mb, g, total_mib, splits, active_orders, db
        return None

    if direct_vmem:
        db_cands = (True, False) if double_buf else (False,)
        for db in db_cands:
            res = _search(db, None)
            if res is not None:
                return res
        return None
    if rd == 1 and not double_buf:
        return _search(False, None)
    db_cands = (True, False) if double_buf else (False,)
    for db in db_cands:
        res = _search(db, 4)
        if res is not None:
            return res
    for db in db_cands:
        res = _search(db, None)
        if res is not None:
            return res
    return None


def build_ag3d_wave_dispatch_plan(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    *,
    ring_depth: int = 1,
    max_group: int = 8,
) -> tuple[tuple[str, AG3DMicroOp], ...]:
    """Build a static EFT start/drain micro-op plan with credit-1 ack pacing."""
    num_colors = len(orders)
    color_stages: list[list[tuple[int, int, int, tuple[tuple[int, int], ...]]]] = []
    for order in orders:
        stages: list[tuple[int, int, int, tuple[tuple[int, int], ...]]] = []
        held = 1
        for p in range(3):
            d = order[p]
            ext = extents[d]
            chunks: list[tuple[int, int]] = []
            off = 0
            while off < held:
                sz = min(max_group, held - off)
                chunks.append((off, sz))
                off += sz
            chunk_t = tuple(chunks)
            for s in range(ext - 1):
                stages.append((p, s, d, chunk_t))
            held *= ext
        color_stages.append(stages)

    cur_stage = [0] * num_colors
    cur_ch = [0] * num_colors
    color_rem_ranks = [
        sum(sz for _, _, _, chunks in color_stages[c] for _, sz in chunks)
        for c in range(num_colors)
    ]
    axis_inflight: list[list[tuple[int, int, AG3DMicroOp]]] = [[], [], []]
    color_inflight_stage: list[dict[int, int]] = [{} for _ in range(num_colors)]
    stage_done: list[dict[int, int]] = [{} for _ in range(num_colors)]
    axis_free = [0, 0, 0]
    axis_seq = [0, 0, 0]
    actions: list[tuple[str, AG3DMicroOp]] = []

    def _has_earlier_inflight(c: int, st_idx: int) -> bool:
        return any(s < st_idx and cnt > 0 for s, cnt in color_inflight_stage[c].items())

    def _drain_axis(ax: int) -> None:
        t_end, st_idx, op = axis_inflight[ax].pop(0)
        actions.append(("drain", op))
        cnt = color_inflight_stage[op.color][st_idx] - 1
        if cnt == 0:
            del color_inflight_stage[op.color][st_idx]
        else:
            color_inflight_stage[op.color][st_idx] = cnt
        stage_done[op.color][st_idx] = max(stage_done[op.color].get(st_idx, 0), t_end)

    def _try_start_axis(ax: int) -> bool:
        if len(axis_inflight[ax]) >= ring_depth:
            return False
        best_key: tuple[int, int, int] | None = None
        best_c = -1
        for c in range(num_colors):
            st_idx = cur_stage[c]
            if st_idx >= len(color_stages[c]):
                continue
            p, _, d, _ = color_stages[c][st_idx]
            if d != ax or _has_earlier_inflight(c, st_idx):
                continue
            key = (p, -color_rem_ranks[c], c)
            if best_key is None or key < best_key:
                best_key = key
                best_c = c
        if best_c < 0:
            return False
        st_idx = cur_stage[best_c]
        p, s, d, chunks = color_stages[best_c][st_idx]
        g_off, g_size = chunks[cur_ch[best_c]]
        buf = axis_seq[ax] % ring_depth
        axis_seq[ax] += 1
        op = AG3DMicroOp(
            color=best_c,
            phase=p,
            step=s,
            axis=d,
            g_off=g_off,
            g_size=g_size,
            buf=buf,
        )
        t_start = max(axis_free[ax], stage_done[best_c].get(st_idx - 1, 0))
        t_end = t_start + g_size
        axis_free[ax] = t_end
        actions.append(("start", op))
        axis_inflight[ax].append((t_end, st_idx, op))
        color_inflight_stage[best_c][st_idx] = (
            color_inflight_stage[best_c].get(st_idx, 0) + 1
        )
        color_rem_ranks[best_c] -= g_size
        cur_ch[best_c] += 1
        if cur_ch[best_c] >= len(chunks):
            cur_ch[best_c] = 0
            cur_stage[best_c] += 1
        return True

    while any(cur_stage[c] < len(color_stages[c]) for c in range(num_colors)):
        progressed = False
        idle_times = [
            axis_free[ax] for ax in range(3) if len(axis_inflight[ax]) < ring_depth
        ]
        if idle_times:
            min_idle_t = min(idle_times)
            for ax in range(3):
                while axis_inflight[ax] and axis_inflight[ax][0][0] <= min_idle_t:
                    _drain_axis(ax)
                    progressed = True
        for ax in sorted(range(3), key=lambda a: (axis_free[a], -a)):
            if _try_start_axis(ax):
                progressed = True
        if progressed:
            continue
        best_drain_ax = min(
            (ax for ax in range(3) if axis_inflight[ax]),
            key=lambda a: (axis_inflight[a][0][0], axis_inflight[a][0][2].phase, a),
        )
        _drain_axis(best_drain_ax)

    while any(axis_inflight):
        best_drain_ax = min(
            (ax for ax in range(3) if axis_inflight[ax]),
            key=lambda a: (axis_inflight[a][0][0], a),
        )
        _drain_axis(best_drain_ax)

    return tuple(actions)


def _pallas_3d_ag_wave_ack(
    x: jax.Array,
    axis_name: str,
    plan: AG3DPlan,
    *,
    barrier: bool,
    distinct_cid: bool = False,
    ring_depth: int = 1,
    double_buf: bool = False,
    early_store: bool = False,
    direct_vmem: bool = False,
    neighbor_sync: bool = False,
    allow_mb128: bool = False,
    interpret: Any = False,
) -> jax.Array | None:
    """Wave-looped RS3D-contract AG3D: VMEM-only RDMA, bounded ack_sem.

    v1 defaults (``ring_depth=1, double_buf=False, early_store=False,
    direct_vmem=False``) use 14 DMA sems and stay byte-identical. v2 enables
    double-buffered recv_vmem (``ring_depth=2``), cross-wave double-buffered
    work_vmem (``double_buf``), per-color overlapped HBM scatter
    (``early_store``), and optional ``direct_vmem`` (RDMA straight into peer
    ``work_vmem`` with per-wave double_barrier, eliminating ``recv_vmem`` and
    the 22.9/45.2 MB VMEM->VMEM copy while keeping ``g=8`` on all shapes).
    v5 adds opt-in ``neighbor_sync`` (1-hop ``ack_sem[ax, d_idx, ring_depth]``
    replacing inter-wave global double_barrier) and ``allow_mb128``.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_loc, k = x.shape
    n = plan.num_devices
    extents = plan.extents
    ring_depth = int(ring_depth)
    if ring_depth not in (1, 2):
        raise ValueError(
            f"TPU_PALLAS_AG3D_WAVE_ACK_RD must be 1 or 2, got {ring_depth}."
        )
    if neighbor_sync and not direct_vmem:
        logger.warning_once(
            "TPU_PALLAS_AG3D_WAVE_ACK_NEIGHBOR_SYNC=1 requires "
            "TPU_PALLAS_AG3D_WAVE_ACK_DIRECT_VMEM=1; ignoring."
        )
    use_neighbor_sync = bool(neighbor_sync and direct_vmem)
    sel = _select_ag3d_wave_ack_params(
        plan,
        m_loc,
        k,
        x.dtype.itemsize,
        ring_depth=ring_depth,
        double_buf=double_buf,
        direct_vmem=direct_vmem,
        allow_mb128=allow_mb128,
    )
    if sel is None:
        logger.warning_once(
            "pallas_3d AG wave_ack could not fit VMEM for m_loc=%d, k=%d, dtype=%s.",
            m_loc,
            k,
            x.dtype,
        )
        return None
    mb_rows, max_group, total_vmem_mib, splits, active_orders, eff_db = sel
    num_colors = len(splits)
    vmem_limit_bytes = (
        _AG3D_VMEM_EXPANDED_LIMIT_BYTES
        if total_vmem_mib > 88.0
        else _AG3D_VMEM_LIMIT_BYTES
    )
    rank_of_pos_np, pos_of_rank_np = build_ag3d_slot_perm_tables(plan, active_orders)
    scatter_runs = tuple(
        _build_scatter_runs(rank_of_pos_np[c]) for c in range(num_colors)
    )

    counts = [w // mb_rows for _, w in splits]
    base_starts = [s for s, _ in splits]
    waves: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
    done = [0] * num_colors
    while any(done[c] < counts[c] for c in range(num_colors)):
        active = tuple(c for c in range(num_colors) if done[c] < counts[c])
        iters = min(counts[c] - done[c] for c in active)
        offsets = tuple(base_starts[c] + done[c] * mb_rows for c in active)
        waves.append((active, offsets, iters))
        for c in active:
            done[c] += iters

    flat_steps = [
        (w_idx, active, tuple(off + mi * mb_rows for off in offsets))
        for w_idx, (active, offsets, iters) in enumerate(waves)
        for mi in range(iters)
    ]
    use_db_pipeline = eff_db and 1 < len(flat_steps) <= 8
    if eff_db and not use_db_pipeline:
        # Re-select non-DB so we don't reserve wasted work_vmem buffer space.
        sel_nodb = _select_ag3d_wave_ack_params(
            plan,
            m_loc,
            k,
            x.dtype.itemsize,
            ring_depth=ring_depth,
            double_buf=False,
            direct_vmem=direct_vmem,
            allow_mb128=allow_mb128,
        )
        if sel_nodb is None:
            logger.warning_once(
                "pallas_3d AG wave_ack non-DB fallback could not fit VMEM for "
                "m_loc=%d, k=%d, dtype=%s.",
                m_loc,
                k,
                x.dtype,
            )
            return None
        mb_rows, max_group, total_vmem_mib, splits, active_orders, _ = sel_nodb
        num_colors = len(splits)
        vmem_limit_bytes = (
            _AG3D_VMEM_EXPANDED_LIMIT_BYTES
            if total_vmem_mib > 88.0
            else _AG3D_VMEM_LIMIT_BYTES
        )
        rank_of_pos_np, pos_of_rank_np = build_ag3d_slot_perm_tables(
            plan, active_orders
        )
        scatter_runs = tuple(
            _build_scatter_runs(rank_of_pos_np[c]) for c in range(num_colors)
        )
        counts = [w // mb_rows for _, w in splits]
        base_starts = [s for s, _ in splits]
        waves = []
        done = [0] * num_colors
        while any(done[c] < counts[c] for c in range(num_colors)):
            active = tuple(c for c in range(num_colors) if done[c] < counts[c])
            iters = min(counts[c] - done[c] for c in active)
            offsets = tuple(base_starts[c] + done[c] * mb_rows for c in active)
            waves.append((active, offsets, iters))
            for c in active:
                done[c] += iters

    coords_np = np.asarray(plan.coords_table, dtype=np.int32)
    dev_at_np = np.asarray(plan.dev_at, dtype=np.int32)
    cid = _select_ag3d_collective_id(
        x.dtype.itemsize, path="work_vmem", distinct_cid=distinct_cid
    )

    def _kernel(
        coords_ref,
        dev_at_ref,
        pos_of_rank_ref,
        x_ref,
        out_ref,
        work_vmem,
        recv_vmem,
        ici_send,
        ici_recv,
        ack_sem,
        loc_load_sem,
        loc_store_sem,
        second_barrier,
    ) -> None:
        me = jax.lax.axis_index(axis_name)
        my_coord = (coords_ref[me, 0], coords_ref[me, 1], coords_ref[me, 2])

        def _dev_of(c: Sequence[Any]):
            return dev_at_ref[c[0], c[1], c[2]]

        def _pos_start(
            order: tuple[int, int, int], phase: int, d_coord: Any, g_off: int
        ):
            o0, o1, o2 = order
            e0 = extents[o0]
            e1 = extents[o1]
            if phase == 0:
                return my_coord[o2] * (e1 * e0) + my_coord[o1] * e0 + d_coord
            if phase == 1:
                return my_coord[o2] * (e1 * e0) + d_coord * e0 + g_off
            return d_coord * (e1 * e0) + g_off

        def _wv(slot: int, c: int, idx: Any = None):
            base = work_vmem.at[slot, c] if use_db_pipeline else work_vmem.at[c]
            return base if idx is None else base.at[idx]

        def _lsem(slot: int):
            return loc_load_sem.at[slot] if use_db_pipeline else loc_load_sem

        def _ssem(slot: int):
            return loc_store_sem.at[slot] if use_db_pipeline else loc_store_sem

        def _do_double_barrier() -> None:
            bsem = pltpu.get_barrier_semaphore()
            for peer in range(n):
                pl.semaphore_signal(
                    bsem,
                    inc=1,
                    device_id=(peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(bsem, n)
            for peer in range(n):
                pl.semaphore_signal(
                    second_barrier,
                    inc=1,
                    device_id=(peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(second_barrier, n)

        # Complete full double-barrier strictly BEFORE any stage/ICI DMA (matches RS3D).
        if barrier:
            _do_double_barrier()

        def _neighbor_wave_sync() -> None:
            # 1-hop neighbor handshake proving prior store_cps drained AND
            # current load_cps finished before any neighbor sends into
            # work_vmem for this wave (~1 us vs ~17-20 us global double barrier).
            # Signal peer's slot (1 - d_idx) so wait on d_idx pairs 1-for-1.
            for ax in range(3):
                for d_idx, direction in ((0, 1), (1, -1)):
                    has_peer = (
                        my_coord[ax] < extents[ax] - 1
                        if direction == 1
                        else my_coord[ax] > 0
                    )

                    @pl.when(has_peer)
                    def _(ax=ax, d_idx=d_idx, direction=direction):
                        peer_coord = list(my_coord)
                        peer_coord[ax] = my_coord[ax] + direction
                        pl.semaphore_signal(
                            ack_sem.at[ax, 1 - d_idx, ring_depth],
                            inc=1,
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )

            for ax in range(3):
                for d_idx, direction in ((0, 1), (1, -1)):
                    has_peer = (
                        my_coord[ax] < extents[ax] - 1
                        if direction == 1
                        else my_coord[ax] > 0
                    )

                    @pl.when(has_peer)
                    def _(ax=ax, d_idx=d_idx):
                        pl.semaphore_wait(ack_sem.at[ax, d_idx, ring_depth], 1)

        # Credit-1 1-hop ack invariant per physical (axis, dir, buf).
        for ax in range(3):
            for d_idx in (0, 1):
                for buf in range(ring_depth):
                    pl.semaphore_signal(ack_sem.at[ax, d_idx, buf], inc=1)

        def _start_op(slot: int, c: int, op: AG3DMicroOp) -> None:
            d = op.axis
            ext = extents[d]
            s = op.step
            buf = op.buf
            g_size = op.g_size
            order = active_orders[c]
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s

                @pl.when(can_send)
                def _(
                    slot=slot,
                    c=c,
                    d=d,
                    d_idx=d_idx,
                    buf=buf,
                    direction=direction,
                    src_d=src_d,
                    order=order,
                    phase=op.phase,
                    g_off=op.g_off,
                    g_size=g_size,
                ):
                    pl.semaphore_wait(ack_sem.at[d, d_idx, buf], 1)
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    pos0 = _pos_start(order, phase, src_d, g_off)
                    src_sl = _wv(slot, c, pl.ds(pos0, g_size))
                    dst_sl = (
                        src_sl
                        if direct_vmem
                        else recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                    )
                    pltpu.make_async_remote_copy(
                        src_sl,
                        dst_sl,
                        ici_send.at[d, d_idx, buf],
                        ici_recv.at[d, d_idx, buf],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

        def _drain_op(slot: int, c: int, op: AG3DMicroOp) -> None:
            d = op.axis
            ext = extents[d]
            s = op.step
            buf = op.buf
            g_size = op.g_size
            order = active_orders[c]
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                    can_recv = (my_coord[d] > 0) & (my_coord[d] - 1 - s >= 0)
                    recv_d = my_coord[d] - 1 - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s
                    can_recv = (my_coord[d] < ext - 1) & (my_coord[d] + 1 + s < ext)
                    recv_d = my_coord[d] + 1 + s

                @pl.when(can_send)
                def _(
                    slot=slot,
                    c=c,
                    d=d,
                    d_idx=d_idx,
                    buf=buf,
                    direction=direction,
                    src_d=src_d,
                    order=order,
                    phase=op.phase,
                    g_off=op.g_off,
                    g_size=g_size,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    pos0 = _pos_start(order, phase, src_d, g_off)
                    src_sl = _wv(slot, c, pl.ds(pos0, g_size))
                    dst_sl = (
                        src_sl
                        if direct_vmem
                        else recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                    )
                    pltpu.make_async_remote_copy(
                        src_sl,
                        dst_sl,
                        ici_send.at[d, d_idx, buf],
                        ici_recv.at[d, d_idx, buf],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).wait_send()

                @pl.when(can_recv)
                def _(
                    slot=slot,
                    c=c,
                    d=d,
                    d_idx=d_idx,
                    buf=buf,
                    direction=direction,
                    recv_d=recv_d,
                    order=order,
                    phase=op.phase,
                    g_off=op.g_off,
                    g_size=g_size,
                ):
                    pos0 = _pos_start(order, phase, recv_d, g_off)
                    if direct_vmem:
                        w_sl = _wv(slot, c, pl.ds(pos0, g_size))
                        pltpu.make_async_copy(
                            w_sl, w_sl, ici_recv.at[d, d_idx, buf]
                        ).wait_recv()
                    else:
                        r_sl = recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                        pltpu.make_async_copy(
                            r_sl, r_sl, ici_recv.at[d, d_idx, buf]
                        ).wait_recv()
                        w_ds = pl.ds(pos0, g_size)
                        if use_db_pipeline:
                            work_vmem[slot, c, w_ds] = r_sl[...]
                        else:
                            work_vmem[c, w_ds] = r_sl[...]
                    sender_coord = list(my_coord)
                    sender_coord[d] = my_coord[d] - direction
                    pl.semaphore_signal(
                        ack_sem.at[d, d_idx, buf],
                        inc=1,
                        device_id=(_dev_of(sender_coord),),
                        device_id_type=pl.DeviceIdType.MESH,
                    )

        def _start_load_step(
            slot: int, active: tuple[int, ...], row_offs: Sequence[Any]
        ) -> list[Any]:
            cps = []
            sem = _lsem(slot)
            for c, row_off in zip(active, row_offs):
                me_pos = pos_of_rank_ref[c, me]
                cp = pltpu.make_async_copy(
                    x_ref.at[pl.ds(row_off, mb_rows), :],
                    _wv(slot, c, me_pos),
                    sem,
                )
                cp.start()
                cps.append(cp)
            return cps

        def _start_store_color(slot: int, c: int, row_off: Any, cps: list[Any]) -> None:
            row_sl = pl.ds(row_off, mb_rows)
            sem = _ssem(slot)
            for pos0, dst0, run_len in scatter_runs[c]:
                if run_len == n:
                    cp = pltpu.make_async_copy(
                        _wv(slot, c),
                        out_ref.at[:, row_sl, :],
                        sem,
                    )
                elif run_len == 1:
                    cp = pltpu.make_async_copy(
                        _wv(slot, c, pos0),
                        out_ref.at[dst0, row_sl, :],
                        sem,
                    )
                else:
                    cp = pltpu.make_async_copy(
                        _wv(slot, c, pl.ds(pos0, run_len)),
                        out_ref.at[pl.ds(dst0, run_len), row_sl, :],
                        sem,
                    )
                cp.start()
                cps.append(cp)

        wave_actions = []
        wave_last_drain = []
        for active, _, _ in waves:
            sub_orders = tuple(active_orders[c] for c in active)
            actions = build_ag3d_wave_dispatch_plan(
                extents,
                sub_orders,
                ring_depth=ring_depth,
                max_group=max_group,
            )
            last_drain: dict[int, int] = {}
            for idx, (kind, op) in enumerate(actions):
                if kind == "drain":
                    last_drain[active[op.color]] = idx
            wave_actions.append(actions)
            wave_last_drain.append(last_drain)

        if use_db_pipeline:
            load_cps_by_slot: list[list[Any]] = [[], []]
            store_cps_by_slot: list[list[Any]] = [[], []]
            w0, a0, offs0 = flat_steps[0]
            load_cps_by_slot[0] = _start_load_step(0, a0, offs0)
            for t, (w_idx, active, row_offs) in enumerate(flat_steps):
                cur = t % 2
                nxt = 1 - cur
                for cp in load_cps_by_slot[cur]:
                    cp.wait()
                load_cps_by_slot[cur] = []
                # In direct_vmem mode, sync peers after load completes so no
                # faster peer overwrites work_vmem[cur] during load or prior store.
                if direct_vmem and barrier and t > 0:
                    if use_neighbor_sync:
                        _neighbor_wave_sync()
                    else:
                        _do_double_barrier()

                if t + 1 < len(flat_steps):
                    if store_cps_by_slot[nxt]:
                        for cp in store_cps_by_slot[nxt]:
                            cp.wait()
                        store_cps_by_slot[nxt] = []
                    _, na, noffs = flat_steps[t + 1]
                    load_cps_by_slot[nxt] = _start_load_step(nxt, na, noffs)

                off_by_c = {c: ro for c, ro in zip(active, row_offs)}
                actions = wave_actions[w_idx]
                last_drain = wave_last_drain[w_idx]
                for idx, (kind, op) in enumerate(actions):
                    c = active[op.color]
                    if kind == "start":
                        _start_op(cur, c, op)
                    else:
                        _drain_op(cur, c, op)
                        if early_store and last_drain.get(c) == idx:
                            _start_store_color(
                                cur, c, off_by_c[c], store_cps_by_slot[cur]
                            )
                if not early_store:
                    for c, ro in zip(active, row_offs):
                        _start_store_color(cur, c, ro, store_cps_by_slot[cur])

            for slot in (0, 1):
                for cp in store_cps_by_slot[slot]:
                    cp.wait()
        else:
            for w_idx, (active, offsets, iters) in enumerate(waves):
                actions = wave_actions[w_idx]
                last_drain = wave_last_drain[w_idx]

                def _run_wave_mb(
                    mi,
                    _,
                    w_idx=w_idx,
                    active=active,
                    offsets=offsets,
                    actions=actions,
                    last_drain=last_drain,
                ) -> None:
                    row_offs = tuple(off + mi * mb_rows for off in offsets)
                    load_cps = _start_load_step(0, active, row_offs)
                    for cp in load_cps:
                        cp.wait()
                    if direct_vmem and barrier:
                        # Ensure every peer completed prior store_cps and current
                        # load_cps before any peer remote-DMAs into work_vmem.
                        # Step (w_idx=0, mi=0) is already covered by entry barrier.
                        sync_fn = (
                            _neighbor_wave_sync
                            if use_neighbor_sync
                            else _do_double_barrier
                        )
                        if w_idx > 0:
                            sync_fn()
                        else:

                            @pl.when(mi > 0)
                            def _():
                                sync_fn()

                    off_by_c = {c: ro for c, ro in zip(active, row_offs)}
                    store_cps: list[Any] = []
                    for idx, (kind, op) in enumerate(actions):
                        c = active[op.color]
                        if kind == "start":
                            _start_op(0, c, op)
                        else:
                            _drain_op(0, c, op)
                            if early_store and last_drain.get(c) == idx:
                                _start_store_color(0, c, off_by_c[c], store_cps)
                    if not early_store:
                        for c, ro in zip(active, row_offs):
                            _start_store_color(0, c, ro, store_cps)
                    for cp in store_cps:
                        cp.wait()
                    return None

                jax.lax.fori_loop(0, iters, _run_wave_mb, None)

        for ax in range(3):
            for d_idx in (0, 1):
                for buf in range(ring_depth):
                    pl.semaphore_wait(ack_sem.at[ax, d_idx, buf], 1)

    work_shape = (
        (2, num_colors, n, mb_rows, k)
        if use_db_pipeline
        else (num_colors, n, mb_rows, k)
    )
    recv_shape = (
        (1, 1, 1, 1, 1, 128)
        if direct_vmem
        else (3, 2, ring_depth, max_group, mb_rows, k)
    )
    loc_sem_shape = (
        pltpu.SemaphoreType.DMA((2,)) if use_db_pipeline else pltpu.SemaphoreType.DMA
    )
    from vllm_torchtpu import envs as _envs

    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((n, m_loc, k), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM(work_shape, x.dtype),
                pltpu.VMEM(recv_shape, x.dtype),
                pltpu.SemaphoreType.DMA((3, 2, ring_depth)),
                pltpu.SemaphoreType.DMA((3, 2, ring_depth)),
                pltpu.SemaphoreType.REGULAR(
                    (3, 2, ring_depth + (1 if use_neighbor_sync else 0))
                ),
                loc_sem_shape,
                loc_sem_shape,
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=cid,
            has_side_effects=True,
            skip_device_barrier=True,
            disable_semaphore_checks=_envs.TPU_PALLAS_3D_DISABLE_SEM_CHECKS,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=f"pallas_3d_ag_wave_ack_n{n}",
    )(
        jnp.asarray(coords_np),
        jnp.asarray(dev_at_np),
        jnp.asarray(pos_of_rank_np),
        x,
    )
    return out.reshape(n * m_loc, k)


def _pallas_3d_ag_work_vmem(
    x: jax.Array,
    axis_name: str,
    plan: AG3DPlan,
    events: Sequence[AG3DEvent],
    num_slots: int,
    active_orders: Sequence[tuple[int, int, int]],
    coords_np: np.ndarray,
    dev_at_np: np.ndarray,
    *,
    barrier: bool,
    exit_barrier: bool = False,
    distinct_cid: bool = False,
    interpret: Any,
) -> jax.Array | None:
    """Coalesced 3D AG using legal VMEM scratch buffers for non-id slots.

    Returns ``None`` when non-identity buffers exceed ``_AG3D_VMEM_SOFT_LIMIT_MIB``
    so the caller falls back cleanly to ``direct_coalesced``.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_loc, k = x.shape
    n = plan.num_devices
    extents = plan.extents
    slot_meta: dict[int, tuple[int, int, int]] = {}
    last_ev_idx: dict[int, int] = {}
    for ev_i, ev in enumerate(events):
        if ev.slot not in slot_meta:
            slot_meta[ev.slot] = (ev.color, ev.r_start, ev.r_width)
        last_ev_idx[ev.slot] = ev_i
    drain_order = sorted(range(num_slots), key=lambda s: (last_ev_idx[s], s))
    rank_of_pos_np, pos_of_rank_np = build_ag3d_slot_perm_tables(plan, active_orders)
    id_range = np.arange(n, dtype=np.int32)
    is_id_color = tuple(
        bool(np.array_equal(rank_of_pos_np[c], id_range))
        for c in range(len(active_orders))
    )
    non_id_slots = [s for s in range(num_slots) if not is_id_color[slot_meta[s][0]]]
    work_vmem_mib = sum(
        n * slot_meta[s][2] * k * x.dtype.itemsize for s in non_id_slots
    ) / (1024 * 1024)
    if work_vmem_mib > _AG3D_VMEM_SOFT_LIMIT_MIB:
        logger.warning_once(
            "pallas_3d AG work_vmem requires %.1f MiB > %.1f MiB limit for "
            "m_loc=%d, k=%d, dtype=%s; falling back to direct_coalesced.",
            work_vmem_mib,
            _AG3D_VMEM_SOFT_LIMIT_MIB,
            m_loc,
            k,
            x.dtype,
        )
        return None
    vmem_limit_bytes = _select_ag3d_vmem_limit_bytes(work_vmem_mib)
    slot_buf_idx = {s: idx for idx, s in enumerate(non_id_slots)}
    scatter_runs = tuple(
        _build_scatter_runs(rank_of_pos_np[c]) for c in range(len(active_orders))
    )

    def _kernel(
        coords_ref,
        dev_at_ref,
        pos_of_rank_ref,
        x_ref,
        out_ref,
        *scratch,
    ) -> None:
        num_bufs = len(non_id_slots)
        slot_bufs = scratch[:num_bufs]
        ici_send, ici_recv, loc_sem, second_barrier, *extra_sems = scratch[num_bufs:]
        me = jax.lax.axis_index(axis_name)
        my_coord = (coords_ref[me, 0], coords_ref[me, 1], coords_ref[me, 2])

        def _dev_of(c: Sequence[Any]):
            return dev_at_ref[c[0], c[1], c[2]]

        def _pos_span(order: tuple[int, int, int], phase: int, d_coord: Any):
            o0, o1, o2 = order
            e0 = extents[o0]
            e1 = extents[o1]
            if phase == 0:
                return my_coord[o2] * (e1 * e0) + my_coord[o1] * e0 + d_coord, 1
            if phase == 1:
                return my_coord[o2] * (e1 * e0) + d_coord * e0, e0
            return d_coord * (e1 * e0), e1 * e0

        if barrier:
            bsem = pltpu.get_barrier_semaphore()
            for r in range(n):
                pl.semaphore_signal(
                    bsem,
                    inc=1,
                    device_id=(r,),
                    device_id_type=pl.DeviceIdType.MESH,
                )

        # Stage only identity slots into out_ref[me] (avoiding full-tensor
        # HBM->HBM copy) and stage non-id slots directly into VMEM scratch.
        stage_cps = []
        for s in range(num_slots):
            c, r0, rw = slot_meta[s]
            r_sl = pl.ds(r0, rw)
            if s in slot_buf_idx:
                my_pos = pos_of_rank_ref[c, me]
                stage_cps.append(
                    pltpu.make_async_copy(
                        x_ref.at[r_sl, :],
                        slot_bufs[slot_buf_idx[s]].at[my_pos],
                        loc_sem,
                    )
                )
            else:
                stage_cps.append(
                    pltpu.make_async_copy(
                        x_ref.at[r_sl, :],
                        out_ref.at[me, r_sl, :],
                        loc_sem,
                    )
                )
        for cp in stage_cps:
            cp.start()
        for cp in stage_cps:
            cp.wait()
        if barrier:
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), n)
            for r in range(n):
                pl.semaphore_signal(
                    second_barrier,
                    inc=1,
                    device_id=(r,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(second_barrier, n)

        def _slice_for(ev: AG3DEvent, d_coord: Any):
            order = active_orders[ev.color]
            pos0, k_ranks = _pos_span(order, ev.phase, d_coord)
            if ev.slot in slot_buf_idx:
                buf = slot_bufs[slot_buf_idx[ev.slot]]
                return buf.at[pos0] if k_ranks == 1 else buf.at[pl.ds(pos0, k_ranks)]
            r_sl = pl.ds(ev.r_start, ev.r_width)
            if k_ranks == 1:
                return out_ref.at[pos0, r_sl, :]
            return out_ref.at[pl.ds(pos0, k_ranks), r_sl, :]

        def _wait_event(ev_idx: int, ev: AG3DEvent) -> None:
            d = ev.axis
            ext = extents[d]
            s = ev.step
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                    can_recv = (my_coord[d] > 0) & (my_coord[d] - 1 - s >= 0)
                    recv_d = my_coord[d] - 1 - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s
                    can_recv = (my_coord[d] < ext - 1) & (my_coord[d] + 1 + s < ext)
                    recv_d = my_coord[d] + 1 + s

                @pl.when(can_send)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    src_d=src_d,
                    direction=direction,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    sl = _slice_for(ev, src_d)
                    pltpu.make_async_remote_copy(
                        sl,
                        sl,
                        ici_send.at[ev.slot, d_idx],
                        ici_recv.at[ev_idx, d_idx],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).wait_send()

                @pl.when(can_recv)
                def _(ev_idx=ev_idx, ev=ev, d_idx=d_idx, recv_d=recv_d):
                    sl = _slice_for(ev, recv_d)
                    pltpu.make_async_copy(
                        sl, sl, ici_recv.at[ev_idx, d_idx]
                    ).wait_recv()

        prev_by_slot: dict[int, tuple[int, AG3DEvent]] = {}
        for ev_idx, ev in enumerate(events):
            prev = prev_by_slot.get(ev.slot)
            if prev is not None:
                _wait_event(prev[0], prev[1])
            d = ev.axis
            ext = extents[d]
            s = ev.step
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s

                @pl.when(can_send)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    src_d=src_d,
                    direction=direction,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    sl = _slice_for(ev, src_d)
                    pltpu.make_async_remote_copy(
                        sl,
                        sl,
                        ici_send.at[ev.slot, d_idx],
                        ici_recv.at[ev_idx, d_idx],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

            prev_by_slot[ev.slot] = (ev_idx, ev)

        scatter_cps = []
        for slot in drain_order:
            prev_idx, prev_ev = prev_by_slot[slot]
            _wait_event(prev_idx, prev_ev)
            if slot in slot_buf_idx:
                c, r0, rw = slot_meta[slot]
                buf = slot_bufs[slot_buf_idx[slot]]
                r_sl = pl.ds(r0, rw)
                for pos0, dst0, run_len in scatter_runs[c]:
                    if run_len == 1:
                        cp = pltpu.make_async_copy(
                            buf.at[pos0], out_ref.at[dst0, r_sl, :], loc_sem
                        )
                    else:
                        cp = pltpu.make_async_copy(
                            buf.at[pl.ds(pos0, run_len)],
                            out_ref.at[pl.ds(dst0, run_len), r_sl, :],
                            loc_sem,
                        )
                    cp.start()
                    scatter_cps.append(cp)
        for cp in scatter_cps:
            cp.wait()
        if barrier and exit_barrier:
            _run_exit_barrier(pl, extra_sems[0], n)

    num_events = len(events)
    work_shapes = [pltpu.VMEM((n, slot_meta[s][2], k), x.dtype) for s in non_id_slots]
    wv_scratch = [
        *work_shapes,
        pltpu.SemaphoreType.DMA((num_slots, 2)),
        pltpu.SemaphoreType.DMA((num_events, 2)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.REGULAR,
    ]
    if barrier and exit_barrier:
        wv_scratch.append(pltpu.SemaphoreType.REGULAR)
    wv_cid = _select_ag3d_collective_id(
        x.dtype.itemsize, path="work_vmem", distinct_cid=distinct_cid
    )
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((n, m_loc, k), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=wv_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=wv_cid,
            has_side_effects=True,
            skip_device_barrier=True,
            disable_semaphore_checks=_disable_sem_checks(),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=f"pallas_3d_ag_n{n}",
    )(
        jnp.asarray(coords_np),
        jnp.asarray(dev_at_np),
        jnp.asarray(pos_of_rank_np),
        x,
    )
    return out.reshape(n * m_loc, k)


def _pallas_3d_ag_work_hbm(
    x: jax.Array,
    axis_name: str,
    plan: AG3DPlan,
    events: Sequence[AG3DEvent],
    num_slots: int,
    active_orders: Sequence[tuple[int, int, int]],
    coords_np: np.ndarray,
    dev_at_np: np.ndarray,
    *,
    barrier: bool,
    exit_barrier: bool = False,
    distinct_cid: bool = False,
    interpret: Any,
) -> jax.Array:
    """Order-indexed HBM scratch AG3D: exactly 1 contiguous remote DMA/event."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_loc, k = x.shape
    n = plan.num_devices
    extents = plan.extents
    slot_meta: list[tuple[int, int, int]] = [(-1, 0, 0)] * num_slots
    for ev in events:
        if slot_meta[ev.slot][0] == -1:
            slot_meta[ev.slot] = (ev.color, ev.r_start, ev.r_width)
    rank_of_pos_np, pos_of_rank_np = build_ag3d_slot_perm_tables(plan, active_orders)
    id_range = np.arange(n, dtype=np.int32)
    is_id_color = tuple(
        bool(np.array_equal(rank_of_pos_np[c], id_range))
        for c in range(len(active_orders))
    )
    non_id_slots = [s for s in range(num_slots) if not is_id_color[slot_meta[s][0]]]
    slot_buf_idx = {s: idx for idx, s in enumerate(non_id_slots)}

    def _kernel(
        coords_ref,
        dev_at_ref,
        rank_of_pos_ref,
        pos_of_rank_ref,
        x_ref,
        out_ref,
        *scratch,
    ) -> None:
        num_bufs = len(non_id_slots)
        slot_bufs = scratch[:num_bufs]
        ici_send, ici_recv, loc_sem, second_barrier, *extra_sems = scratch[num_bufs:]
        me = jax.lax.axis_index(axis_name)
        my_coord = (coords_ref[me, 0], coords_ref[me, 1], coords_ref[me, 2])

        def _dev_of(c: Sequence[Any]):
            return dev_at_ref[c[0], c[1], c[2]]

        def _pos_span(order: tuple[int, int, int], phase: int, d_coord: Any):
            o0, o1, o2 = order
            e0 = extents[o0]
            e1 = extents[o1]
            if phase == 0:
                return my_coord[o2] * (e1 * e0) + my_coord[o1] * e0 + d_coord, 1
            if phase == 1:
                return my_coord[o2] * (e1 * e0) + d_coord * e0, e0
            return d_coord * (e1 * e0), e1 * e0

        if barrier:
            bsem = pltpu.get_barrier_semaphore()
            for r in range(n):
                pl.semaphore_signal(
                    bsem,
                    inc=1,
                    device_id=(r,),
                    device_id_type=pl.DeviceIdType.MESH,
                )

        # Stage local shard into out_ref[me] and each non-id slot's my_pos
        # while the global entry barrier is in flight.
        stage_cps = [pltpu.make_async_copy(x_ref, out_ref.at[me], loc_sem)]
        for s in non_id_slots:
            c, r0, rw = slot_meta[s]
            my_pos = pos_of_rank_ref[c, me]
            stage_cps.append(
                pltpu.make_async_copy(
                    x_ref.at[pl.ds(r0, rw), :],
                    slot_bufs[slot_buf_idx[s]].at[my_pos],
                    loc_sem,
                )
            )
        for cp in stage_cps:
            cp.start()
        for cp in stage_cps:
            cp.wait()
        if barrier:
            pl.semaphore_wait(pltpu.get_barrier_semaphore(), n)
            for r in range(n):
                pl.semaphore_signal(
                    second_barrier,
                    inc=1,
                    device_id=(r,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(second_barrier, n)

        def _slice_for(ev: AG3DEvent, d_coord: Any):
            order = active_orders[ev.color]
            pos0, k_ranks = _pos_span(order, ev.phase, d_coord)
            if ev.slot in slot_buf_idx:
                buf = slot_bufs[slot_buf_idx[ev.slot]]
                return buf.at[pos0] if k_ranks == 1 else buf.at[pl.ds(pos0, k_ranks)]
            r_sl = pl.ds(ev.r_start, ev.r_width)
            if k_ranks == 1:
                return out_ref.at[pos0, r_sl, :]
            return out_ref.at[pl.ds(pos0, k_ranks), r_sl, :]

        def _wait_event(ev_idx: int, ev: AG3DEvent) -> None:
            d = ev.axis
            ext = extents[d]
            s = ev.step
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                    can_recv = (my_coord[d] > 0) & (my_coord[d] - 1 - s >= 0)
                    recv_d = my_coord[d] - 1 - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s
                    can_recv = (my_coord[d] < ext - 1) & (my_coord[d] + 1 + s < ext)
                    recv_d = my_coord[d] + 1 + s

                @pl.when(can_send)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    src_d=src_d,
                    direction=direction,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    sl = _slice_for(ev, src_d)
                    pltpu.make_async_remote_copy(
                        sl,
                        sl,
                        ici_send.at[ev.slot, d_idx],
                        ici_recv.at[ev_idx, d_idx],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).wait_send()

                @pl.when(can_recv)
                def _(ev_idx=ev_idx, ev=ev, d_idx=d_idx, recv_d=recv_d):
                    sl = _slice_for(ev, recv_d)
                    pltpu.make_async_copy(
                        sl, sl, ici_recv.at[ev_idx, d_idx]
                    ).wait_recv()

        prev_by_slot: dict[int, tuple[int, AG3DEvent]] = {}
        for ev_idx, ev in enumerate(events):
            prev = prev_by_slot.get(ev.slot)
            if prev is not None:
                _wait_event(prev[0], prev[1])
            d = ev.axis
            ext = extents[d]
            s = ev.step
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] - s >= 0)
                    src_d = my_coord[d] - s
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] + s < ext)
                    src_d = my_coord[d] + s

                @pl.when(can_send)
                def _(
                    ev_idx=ev_idx,
                    ev=ev,
                    d=d,
                    d_idx=d_idx,
                    src_d=src_d,
                    direction=direction,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    sl = _slice_for(ev, src_d)
                    pltpu.make_async_remote_copy(
                        sl,
                        sl,
                        ici_send.at[ev.slot, d_idx],
                        ici_recv.at[ev_idx, d_idx],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

            prev_by_slot[ev.slot] = (ev_idx, ev)

        scatter_cps = []
        for slot in range(num_slots):
            prev_idx, prev_ev = prev_by_slot[slot]
            _wait_event(prev_idx, prev_ev)
            if slot in slot_buf_idx:
                c, r0, rw = slot_meta[slot]
                buf = slot_bufs[slot_buf_idx[slot]]
                r_sl = pl.ds(r0, rw)
                for pos in range(n):
                    dst_r = rank_of_pos_ref[c, pos]
                    cp = pltpu.make_async_copy(
                        buf.at[pos], out_ref.at[dst_r, r_sl, :], loc_sem
                    )
                    cp.start()
                    scatter_cps.append(cp)
        for cp in scatter_cps:
            cp.wait()
        if barrier and exit_barrier:
            _run_exit_barrier(pl, extra_sems[0], n)

    num_events = len(events)
    work_shapes = [pltpu.HBM((n, slot_meta[s][2], k), x.dtype) for s in non_id_slots]
    wh_scratch = [
        *work_shapes,
        pltpu.SemaphoreType.DMA((num_slots, 2)),
        pltpu.SemaphoreType.DMA((num_events, 2)),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.REGULAR,
    ]
    if barrier and exit_barrier:
        wh_scratch.append(pltpu.SemaphoreType.REGULAR)
    wh_cid = _select_ag3d_collective_id(
        x.dtype.itemsize, path="work_hbm", distinct_cid=distinct_cid
    )
    out = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((n, m_loc, k), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=wh_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=wh_cid,
            has_side_effects=True,
            skip_device_barrier=True,
            disable_semaphore_checks=_disable_sem_checks(),
        ),
        interpret=interpret,
        name=f"pallas_3d_ag_n{n}",
    )(
        jnp.asarray(coords_np),
        jnp.asarray(dev_at_np),
        jnp.asarray(rank_of_pos_np),
        jnp.asarray(pos_of_rank_np),
        x,
    )
    return out.reshape(n * m_loc, k)


def resolve_mesh_device_coords(
    raw_devices: Sequence[Any],
    *,
    force: bool = False,
) -> tuple[list[tuple[int, ...] | None], str]:
    """Resolve physical 3D coords in exact ``raw_devices`` mesh order.

    ``torch_tpu``'s ``get_pallas_mesh`` constructs abstract ``_PallasDevice``
    objects without ``.coords``, which silently forces ``no_coords_canonical``
    in ``make_ag3d_plan`` / ``make_rs3d_plan`` / ``make_ag2d_plan``. On
    non-symmetric meshes (e.g. 32ch ``2x4x4`` with rank-ordered DCP meshes),
    that mismatches real physical ``(x, y, z)`` and wormhole-routes 2-3 hops.

    When ``TPU_PALLAS_3D_REAL_COORDS=1``, looks up ``device.id -> coords`` via
    ``tpu_distributed.global_device_attributes()`` (local, zero-collective),
    falling back to coordinates gathered once by ``build_ep_mesh``.
    """
    n = len(raw_devices)
    if n == 0:
        return [], "empty"
    direct = [getattr(d, "coords", None) for d in raw_devices]
    typed_direct: list[tuple[int, ...] | None] = [
        tuple(int(v) for v in c) for c in direct if c is not None and len(c) == 3
    ]
    if len(typed_direct) == n:
        return typed_direct, "device.coords"

    enabled = force
    if not enabled:
        from vllm_torchtpu import envs

        enabled = bool(envs.TPU_PALLAS_3D_REAL_COORDS)
    if not enabled:
        return [None] * n, "disabled_no_coords"

    dev_ids = [getattr(d, "id", None) for d in raw_devices]
    int_ids = [int(i) for i in dev_ids if i is not None]
    if len(int_ids) != n:
        raise RuntimeError(
            f"TPU_PALLAS_3D_REAL_COORDS=1 requires mesh devices with `.id` "
            f"(got {len(int_ids)}/{n})."
        )

    from vllm_torchtpu.distributed.ep_mesh import (
        get_gathered_device_coords,
        lookup_global_device_coords,
    )

    by_id = get_gathered_device_coords()
    if by_id and all(i in by_id for i in int_ids):
        return [by_id[i] for i in int_ids], "ep_mesh_gathered"

    resolved_by_id = lookup_global_device_coords(int_ids)
    return [resolved_by_id[i] for i in int_ids], "global_device_attributes"


_OP_CACHE: dict[tuple[Any, str, AG3DPlan], Any] = {}


def build_pallas_3d_all_gather_op(mesh: Any, axis_name: str) -> Any | None:
    """Build (and cache) a ``pallas.jax_op`` wrapping open-line 3D AG."""
    from vllm_torchtpu.distributed.hier_reduce_scatter import agreed_refusal_reason

    n = None if mesh is None else mesh.shape.get(axis_name)
    plan: AG3DPlan | None = None
    coords: list[tuple[int, ...] | None] = []
    coords_src = ""
    reason = ""
    refusal_reason: str | None = None

    if n not in SUPPORTED_PALLAS_AG3D_SIZES:
        refusal_reason = f"pallas_3d AG unsupported size {n}"
    else:
        raw = getattr(mesh, "devices", ())
        raw_devices = list(raw.flat) if hasattr(raw, "flat") else list(raw)
        if len(raw_devices) == n:
            coords, coords_src = resolve_mesh_device_coords(raw_devices)
        else:
            coords = [None] * n
            coords_src = "size_mismatch"
        plan, reason = make_ag3d_plan(coords)
        if plan is None:
            refusal_reason = reason

    agreed = agreed_refusal_reason(refusal_reason)
    if agreed is not None or plan is None:
        if n in SUPPORTED_PALLAS_AG3D_SIZES:
            logger.warning(
                "pallas_3d AG topology/rank check failed for TP=EP=%s (%s); "
                "returning None for stock all-gather fallback.",
                n,
                agreed or reason,
            )
        return None

    key = (mesh, axis_name, plan)
    cached = _OP_CACHE.get(key)
    if cached is not None:
        return cached

    logger.info(
        "pallas_3d AG plan | n=%d | coords_src=%s | summary=%s | coords=%s",
        n,
        coords_src,
        reason,
        coords,
    )
    from torch.tpu import pallas

    spec = P(axis_name, None)
    sharded_ag = jax.shard_map(
        lambda x: pallas_3d_all_gather_jax(x, axis_name, plan),
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )

    def fn(x: jax.Array) -> jax.Array:
        return sharded_ag(x)

    mesh_raw = getattr(mesh, "devices", ())
    mesh_devs = list(mesh_raw.flat) if hasattr(mesh_raw, "flat") else list(mesh_raw)
    dev_ids = tuple(getattr(d, "id", repr(d)) for d in mesh_devs)
    plan_tag = hashlib.sha256(f"{plan!r}|{dev_ids!r}".encode()).hexdigest()
    op = pallas.jax_op(
        f"pallas::subgroup_all_gather_3d_tp{n}_{plan_tag}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: x.new_empty((x.shape[0] * n, x.shape[1])))
    _OP_CACHE[key] = op
    return op
