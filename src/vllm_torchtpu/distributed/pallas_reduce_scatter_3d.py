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
"""Coalesced 3-axis concurrent open-line 3D Pallas bf16 reduce-scatter (v4).

Exact dual/reverse of ``pallas_all_gather_3d`` for non-wrapped 3D meshes
(2x2x2, 2x2x4, 2x4x4). Drives all three torus axes simultaneously using
bidirectional inward open-line reduction (zero wraparound hops) with zero
quantization error and ZERO intermediate HBM round-trips:

- ``2x2x2`` (8 chips):  3 colors, ``mb=32, g=4, rd=2`` (64 MiB VMEM, 2 MiB p0).
- ``2x2x4`` (16 chips): 4 colors, ``mb=16, g=4, rd=2`` (52 MiB VMEM, 1 MiB p0/p1).
- ``2x4x4`` (32 chips): 4 colors, ``mb=16, g=4, rd=2`` (80 MiB VMEM, 1 MiB p0/p1).

Key v4 improvements over v3:
1. **Color-order-indexed ``work_vmem``:** Stores each color's ``N`` shards in
   ``(order[0], order[1], order[2])`` order via precomputed SMEM permutation
   tables (identity fast-path keeps a single ``[N, mb_rows, H]`` HBM load).
   Every stage's ``rem_coords`` span is now 100% contiguous in ``work_vmem``.
2. **Contiguous ``rc`` coalescing (``g`` in ``{1, 2, 4}``):** Coalesces up to
   ``g`` target ranks into a single ``1-2 MiB`` remote DMA, cutting
   ``DMA_DONE_WAIT`` and remote ``ack`` RTT counts by up to ``4x`` with one
   vectorized ``vadd.bf16`` over ``[g, mb_rows, H]``.
3. Preserves v3's 3-axis concurrent dispatch, physical-link ``(ax, dir, buf)``
   ``recv_vmem``/semaphores, double-buffered ``work_vmem[2]``, and ``out_vmem``
   + single whole-ref exit ``VMEM -> HBM`` store (zero dynamic HBM slices
   inside ``scf.for``).
"""

import itertools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.distributed.pallas_all_gather_3d import (
    SUPPORTED_PALLAS_AG3D_SIZES,
    AG3DPlan,
    compute_row_splits,
    make_ag3d_plan,
)

logger = logging.getLogger(__name__)

SUPPORTED_PALLAS_RS3D_SIZES = SUPPORTED_PALLAS_AG3D_SIZES
_COLLECTIVE_ID = 20
_VMEM_SOFT_LIMIT_MIB = 88.0
_VMEM_SINGLE_BUF_SOFT_LIMIT_MIB = 104.0
_VMEM_LIMIT_BYTES = 96 * 1024 * 1024
_VMEM_EXPANDED_LIMIT_BYTES = 104 * 1024 * 1024
_VMEM_MAX_LIMIT_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class RS3DEvent:
    slot: int
    color: int
    mb: int
    phase: int
    step: int
    axis: int
    dist: int
    r_start: int
    r_width: int
    remaining: tuple[int, ...]
    rem_coords: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class RS3DMicroOp:
    color: int
    phase: int
    step: int
    axis: int
    dist: int
    g_off: int
    g_size: int
    buf: int


def make_rs2d_plan(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[AG3DPlan | None, str]:
    """Build a balanced 2D/1D open-line RS plan for DCP subgroups (2x4, 2x2, 1x2).

    Requires explicit physical coordinates (no canonical fallback) so interleaved
    sub-mesh rank orderings like 32ch DCP=8 [(0,0),(0,1),(1,0),(1,1),(0,2),(0,3),
    (1,2),(1,3)] map onto their exact 1-hop open-line topology.
    """
    n = len(coords)
    if n not in (2, 4, 8):
        return None, f"pallas_2d RS requires N in (2, 4, 8), got {n}"
    if any(c is None or len(c) != 3 for c in coords):
        return None, "pallas_2d RS requires explicit 3D physical coords"
    typed = [(int(c[0]), int(c[1]), int(c[2])) for c in coords if c is not None]
    axes_vals = [sorted({c[d] for c in typed}) for d in range(3)]
    for d, vals in enumerate(axes_vals):
        if vals != list(range(vals[0], vals[0] + len(vals))):
            return None, f"pallas_2d RS non-contiguous axis {d}: {vals}"
    extents = (len(axes_vals[0]), len(axes_vals[1]), len(axes_vals[2]))
    if extents[0] * extents[1] * extents[2] != n:
        return None, f"pallas_2d RS coords do not fill box {extents} for N={n}"
    norm = [
        (c[0] - axes_vals[0][0], c[1] - axes_vals[1][0], c[2] - axes_vals[2][0])
        for c in typed
    ]
    if len(set(norm)) != n:
        return None, "pallas_2d RS duplicate coords"
    dev_at = [
        [[-1 for _ in range(extents[2])] for _ in range(extents[1])]
        for _ in range(extents[0])
    ]
    for r, (x, y, z) in enumerate(norm):
        dev_at[x][y][z] = r
    dev_at_t = tuple(tuple(tuple(zs) for zs in ys) for ys in dev_at)
    s = sorted(extents)
    if s == [1, 2, 4]:
        ax1 = extents.index(1)
        ax2 = extents.index(2)
        ax4 = extents.index(4)
        # c0=(ax4,ax2,ax1) loads (ax4=6, ax2=1); c1=(ax2,ax4,ax1) loads (ax4=3, ax2=4).
        # weights=(1, 5) gives exact 2.00x balance: (21, 21) / 48 = 0.4375x total.
        orders: tuple[tuple[int, int, int], ...] = (
            (ax4, ax2, ax1),
            (ax2, ax4, ax1),
        )
        weights: tuple[int, ...] = (1, 5)
    elif s == [1, 2, 2]:
        ax1 = extents.index(1)
        other = [a for a in range(3) if a != ax1]
        orders = ((other[0], other[1], ax1), (other[1], other[0], ax1))
        weights = (1, 1)
    elif s == [1, 1, 2]:
        ax2 = extents.index(2)
        other = [a for a in range(3) if a != ax2]
        orders = ((ax2, other[0], other[1]),)
        weights = (1,)
    else:
        return None, f"pallas_2d RS unsupported extents {extents}"
    return (
        AG3DPlan(
            num_devices=n,
            extents=extents,
            orders=orders,
            weights=weights,
            coords_table=tuple(norm),
            dev_at=dev_at_t,
            summary=f"rs2d(ext={extents},w={weights})",
        ),
        f"rs2d(ext={extents},w={weights})",
    )


def make_rs3d_plan(
    coords: Sequence[tuple[int, ...] | None],
) -> tuple[AG3DPlan | None, str]:
    """Build a 3D RS plan by reversing the balanced AG3D color orders."""
    ag_plan, summary = make_ag3d_plan(coords)
    if ag_plan is None:
        return None, summary
    rs_orders = tuple((o[2], o[1], o[0]) for o in ag_plan.orders)
    return (
        AG3DPlan(
            num_devices=ag_plan.num_devices,
            extents=ag_plan.extents,
            orders=rs_orders,
            weights=ag_plan.weights,
            coords_table=ag_plan.coords_table,
            dev_at=ag_plan.dev_at,
            summary=f"rs3d({summary})",
        ),
        f"rs3d({summary})",
    )


def compute_rs_link_loads(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    row_splits: Sequence[tuple[int, int]],
) -> tuple[float, float, float]:
    """Compute worst directed link load (in rows) per axis (x, y, z)."""
    n = extents[0] * extents[1] * extents[2]
    loads = [0.0, 0.0, 0.0]
    for order, (_, width) in zip(orders, row_splits):
        alive = n
        for d in order:
            ext = extents[d]
            alive //= ext
            loads[d] += (ext - 1) * alive * width
    return (loads[0], loads[1], loads[2])


def build_color_perm_tables(
    plan: AG3DPlan, orders: Sequence[tuple[int, int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``rank_of_pos[c, pos]`` and ``pos_of_rank[c, rank]`` tables.

    Position ``pos`` lays out each color's ``N`` shards in lexicographic
    ``(order[0], order[1], order[2])`` order so every phase's ``rem_coords``
    form a single contiguous slice in ``work_vmem``.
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
        for i0 in range(e0):
            for i1 in range(e1):
                for i2 in range(e2):
                    coord = [0, 0, 0]
                    coord[o0] = i0
                    coord[o1] = i1
                    coord[o2] = i2
                    r = int(dev_at[coord[0]][coord[1]][coord[2]])
                    rank_of_pos[c, pos] = r
                    pos_of_rank[c, r] = pos
                    pos += 1
    return rank_of_pos, pos_of_rank


def build_load_runs(rank_of_pos_c: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    """Split ``rank_of_pos[c]`` into maximal contiguous runs.

    Each tuple is ``(pos0, src0, length)``.
    """
    n = int(rank_of_pos_c.shape[0])
    runs: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        src0 = int(rank_of_pos_c[i])
        j = i + 1
        while j < n and int(rank_of_pos_c[j]) == src0 + (j - i):
            j += 1
        runs.append((i, src0, j - i))
        i = j
    return tuple(runs)


_SUPPORTED_FP8_WIRE_MODES = (
    "off",
    "raw",
    "row_bf16",
    "int8_e8m0_b128",
    "int8_b128_bf16",
    "int8_col_bf16",
    "int8_16sl_bf16",
)
_INT8_WIRE_MODES = (
    "int8_e8m0_b128",
    "int8_b128_bf16",
    "int8_col_bf16",
    "int8_16sl_bf16",
)
_SCALED_WIRE_MODES = (
    "row_bf16",
    "int8_e8m0_b128",
    "int8_b128_bf16",
    "int8_col_bf16",
    "int8_16sl_bf16",
)
_INT8_16SL_COUNT = 16
_FP8_E4M3_MAX = 448.0
_INT8_MAX = 127.0
_FP8_ROW_MIN_SCALE = 1e-6


def _resolve_rs3d_overrides() -> tuple[
    int, int, int, bool, str, bool, bool, str, bool, bool, bool
]:
    from vllm_torchtpu import envs

    return (
        int(envs.TPU_PALLAS_RS3D_MB_ROWS),
        int(envs.TPU_PALLAS_RS3D_COALESCE_G),
        int(envs.TPU_PALLAS_RS3D_RING_DEPTH),
        bool(envs.TPU_PALLAS_RS3D_DOUBLE_BUF),
        str(envs.TPU_PALLAS_RS3D_DISPATCH_MODE or "legacy").lower(),
        bool(envs.TPU_PALLAS_RS3D_16CH_3C),
        bool(envs.TPU_PALLAS_RS3D_PER_COLOR_LOAD),
        str(envs.TPU_PALLAS_RS3D_FP8_WIRE or "off").strip().lower(),
        bool(envs.TPU_PALLAS_RS3D_SINGLE_DMA),
        bool(envs.TPU_RS3D_SHDN_STREAM),
        bool(envs.TPU_RS3D_SHDN_RES_TILED),
    )


def _fp8_row_quant_dequant_bf16(src_2d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pure-bf16 per-row e4m3fn quantization matching the RS3D wire path."""
    amax = jnp.max(jnp.abs(src_2d), axis=-1, keepdims=True)
    s_bf16 = jnp.maximum(
        amax * jnp.asarray(1.0 / _FP8_E4M3_MAX, dtype=jnp.bfloat16),
        jnp.asarray(_FP8_ROW_MIN_SCALE, dtype=jnp.bfloat16),
    )
    inv_s = jnp.asarray(1.0, dtype=jnp.bfloat16) / s_bf16
    scaled = jnp.clip(
        src_2d * inv_s,
        jnp.asarray(-_FP8_E4M3_MAX, dtype=jnp.bfloat16),
        jnp.asarray(_FP8_E4M3_MAX, dtype=jnp.bfloat16),
    )
    return scaled.astype(jnp.float8_e4m3fn), s_bf16


def _int8_b128_quant_bf16(
    src_2d: jax.Array,
    *,
    use_e8m0: bool,
    bitcast_fn: Any = jax.lax.bitcast_convert_type,
) -> tuple[jax.Array, jax.Array]:
    """Pure-bf16 per-128-lane int8 quantization (e8m0 power-of-two or bf16 scale)."""
    r, h = src_2d.shape
    xb = src_2d.reshape(r, h // 128, 128)
    amax = jnp.max(jnp.abs(xb), axis=-1, keepdims=True)
    if use_e8m0:
        au = bitcast_fn(amax, jnp.uint16).astype(jnp.int32)
        e_fl = jax.lax.shift_right_logical(au, 7) & 0xFF
        # floor(log2(amax)) - 6 maps [2^e, 2^(e+1)) to [64, 128), clipping only >127.
        s_exp = jnp.clip(e_fl, 7, 254) - 6
        inv_exp = 254 - s_exp
        s_bf16 = bitcast_fn(
            jax.lax.shift_left(s_exp, 7).astype(jnp.uint16), jnp.bfloat16
        )
        inv_s = bitcast_fn(
            jax.lax.shift_left(inv_exp, 7).astype(jnp.uint16), jnp.bfloat16
        )
    else:
        s_bf16 = jnp.maximum(
            amax * jnp.asarray(1.0 / _INT8_MAX, dtype=jnp.bfloat16),
            jnp.asarray(_FP8_ROW_MIN_SCALE, dtype=jnp.bfloat16),
        )
        inv_s = jnp.asarray(1.0, dtype=jnp.bfloat16) / s_bf16
    q_i8 = jnp.clip(
        jnp.rint(xb * inv_s),
        jnp.asarray(-_INT8_MAX, dtype=jnp.bfloat16),
        jnp.asarray(_INT8_MAX, dtype=jnp.bfloat16),
    ).astype(jnp.int8)
    return q_i8.reshape(r, h), s_bf16.reshape(r, h // 128)


def _int8_col_quant_bf16(src_2d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Strict-2D axis=0 per-channel int8 quantization with bf16 scale (rint)."""
    amax = jnp.max(jnp.abs(src_2d), axis=0, keepdims=True)
    s_bf16 = jnp.maximum(
        amax * jnp.asarray(1.0 / _INT8_MAX, dtype=jnp.bfloat16),
        jnp.asarray(_FP8_ROW_MIN_SCALE, dtype=jnp.bfloat16),
    )
    inv_s = jnp.asarray(1.0, dtype=jnp.bfloat16) / s_bf16
    q_i8 = jnp.clip(
        jnp.rint(src_2d * inv_s),
        jnp.asarray(-_INT8_MAX, dtype=jnp.bfloat16),
        jnp.asarray(_INT8_MAX, dtype=jnp.bfloat16),
    ).astype(jnp.int8)
    return q_i8, jnp.broadcast_to(s_bf16, (8, src_2d.shape[1]))


def _int8_16sl_quant_bf16(src_2d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Strict-2D 16-slice per-row int8 quantization with bf16 scales (rint)."""
    _, h = src_2d.shape
    sl_w = h // _INT8_16SL_COUNT
    qs = []
    ss = []
    inv_127 = jnp.asarray(1.0 / _INT8_MAX, dtype=jnp.bfloat16)
    min_s = jnp.asarray(_FP8_ROW_MIN_SCALE, dtype=jnp.bfloat16)
    one = jnp.asarray(1.0, dtype=jnp.bfloat16)
    lo = jnp.asarray(-_INT8_MAX, dtype=jnp.bfloat16)
    hi = jnp.asarray(_INT8_MAX, dtype=jnp.bfloat16)
    for k in range(_INT8_16SL_COUNT):
        sl = src_2d[:, k * sl_w : (k + 1) * sl_w]
        amax = jnp.max(jnp.abs(sl), axis=-1, keepdims=True)
        s = jnp.maximum(amax * inv_127, min_s)
        inv_s = one / s
        qs.append(jnp.clip(jnp.rint(sl * inv_s), lo, hi).astype(jnp.int8))
        ss.append(s)
    return jnp.concatenate(qs, axis=-1), jnp.concatenate(ss, axis=-1)


def _resolve_effective_plan(plan: AG3DPlan, *, use_16ch_3c: bool) -> AG3DPlan:
    """Optionally swap 16ch cur4 for a 3-color plan starting on all 3 axes."""
    if not use_16ch_3c or sorted(plan.extents) != [2, 2, 4]:
        return plan
    long_ax = max(range(3), key=lambda d: plan.extents[d])
    s0, s1 = [d for d in range(3) if d != long_ax]
    # For extents=(2,2,4), gives ((2,1,0), (1,0,2), (0,1,2)) so c0 is canonical
    # identity (1 contiguous HBM load run) and every axis starts in phase 0.
    orders_3c = (
        (long_ax, s1, s0),
        (s1, s0, long_ax),
        (s0, s1, long_ax),
    )
    return AG3DPlan(
        num_devices=plan.num_devices,
        extents=plan.extents,
        orders=orders_3c,
        weights=(1, 1, 1),
        coords_table=plan.coords_table,
        dev_at=plan.dev_at,
        summary=f"rs3d_16ch_3c({plan.extents})",
    )


def _select_vmem_mb_rows(
    m_loc: int,
    extents: tuple[int, int, int],
    override: int = 0,
    *,
    double_buf: bool = True,
    use_16ch_3c: bool = False,
) -> int | None:
    if override > 0 and m_loc % override == 0:
        return override
    s = sorted(extents)
    if (
        use_16ch_3c
        and not double_buf
        and s == [2, 2, 4]
        and m_loc >= 192
        and m_loc % 64 == 0
    ):
        return 64
    # Never auto-select mb_rows < 16 (TPU bf16 packed HBM tiles are 16 rows;
    # explicit override still allows unit tests to exercise mb_rows=8).
    cands = (32, 16) if s == [2, 2, 2] or not double_buf else (16,)
    for u in cands:
        if m_loc % u == 0:
            return u
    return None


def _select_vmem_limit_bytes(total_vmem_mib: float) -> int:
    if total_vmem_mib > 110.0:
        return _VMEM_MAX_LIMIT_BYTES
    if total_vmem_mib > 96.0:
        return 112 * 1024 * 1024
    if total_vmem_mib > _VMEM_SOFT_LIMIT_MIB:
        return _VMEM_EXPANDED_LIMIT_BYTES
    return _VMEM_LIMIT_BYTES


def _select_coalesce_group(
    num_colors: int,
    n: int,
    m_loc: int,
    mb_rows: int,
    h: int,
    itemsize: int,
    ring_depth: int,
    override: int = 0,
    *,
    double_buf: bool = True,
) -> tuple[int, float]:
    """Pick largest power-of-2 coalesced rank count fitting VMEM budget."""
    num_bufs = 2 if double_buf else 1
    soft_limit = _VMEM_SOFT_LIMIT_MIB if double_buf else _VMEM_SINGLE_BUF_SOFT_LIMIT_MIB
    work_mib = num_bufs * num_colors * n * mb_rows * h * itemsize / (1024 * 1024)
    out_mib = m_loc * h * itemsize / (1024 * 1024)
    if override > 0:
        cands = tuple(g for g in (4, 2, 1) if g <= override) or (1,)
    else:
        cands = (4, 2, 1)
    for g in cands:
        recv_mib = 3 * 2 * ring_depth * g * mb_rows * h * itemsize / (1024 * 1024)
        total_mib = work_mib + out_mib + recv_mib
        if total_mib <= soft_limit:
            return g, total_mib
    recv_mib = 3 * 2 * ring_depth * mb_rows * h * itemsize / (1024 * 1024)
    return 1, work_mib + out_mib + recv_mib


def build_rs3d_schedule(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    splits: Sequence[tuple[int, int]],
    *,
    row_unit: int,
    num_mb: int = 1,
) -> tuple[tuple[RS3DEvent, ...], int, float]:
    """Build a static RS3D event schedule for one micro-batch wave."""
    del row_unit, num_mb
    slot_queues: list[list[RS3DEvent]] = []
    for c, ((r_start, r_width), order) in enumerate(zip(splits, orders)):
        q: list[RS3DEvent] = []
        for p in range(3):
            d = order[p]
            ext = extents[d]
            remaining = order[p + 1 :]
            rem_coords = (
                tuple(itertools.product(*(range(extents[rd]) for rd in remaining)))
                if remaining
                else ((),)
            )
            for s in range(ext - 1):
                dist = (ext - 1) - s
                q.append(
                    RS3DEvent(
                        slot=c,
                        color=c,
                        mb=0,
                        phase=p,
                        step=s,
                        axis=d,
                        dist=dist,
                        r_start=r_start,
                        r_width=r_width,
                        remaining=remaining,
                        rem_coords=rem_coords,
                    )
                )
        slot_queues.append(q)

    num_slots = len(slot_queues)
    axis_busy = [0.0, 0.0, 0.0]
    slot_ready = [0.0] * num_slots
    slot_pos = [0] * num_slots
    events: list[RS3DEvent] = []
    left = sum(len(q) for q in slot_queues)
    while left > 0:
        best_key: tuple[float, float, float, int] | None = None
        best_si = -1
        for si in range(num_slots):
            pos = slot_pos[si]
            q = slot_queues[si]
            if pos >= len(q):
                continue
            ev = q[pos]
            cost = float(len(ev.rem_coords) * ev.r_width)
            start_t = max(axis_busy[ev.axis], slot_ready[si])
            key = (start_t, float(ev.phase), -cost, si)
            if best_key is None or key < best_key:
                best_key = key
                best_si = si
        pos = slot_pos[best_si]
        ev = slot_queues[best_si][pos]
        cost = float(len(ev.rem_coords) * ev.r_width)
        start_t = max(axis_busy[ev.axis], slot_ready[best_si])
        end_t = start_t + cost
        axis_busy[ev.axis] = end_t
        slot_ready[best_si] = end_t
        events.append(ev)
        slot_pos[best_si] = pos + 1
        left -= 1

    return tuple(events), num_slots, max(axis_busy)


def build_rs3d_dispatch_plan(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    *,
    ring_depth: int = 2,
    max_group: int = 4,
    dispatch_mode: str = "legacy",
) -> tuple[tuple[str, RS3DMicroOp], ...]:
    """Build a deadlock-free coalesced 3-axis concurrent dispatch plan.

    Each stage ``(phase, step)`` of color ``c`` covers a contiguous span of
    length ``L = prod(extents[rd] for rd in order[phase+1:])`` in color ``c``'s
    order-indexed ``work_vmem``. The span is split into contiguous chunks of
    static size ``g_use = min(L, max_group)`` (always exact for power-of-2
    extents and ``max_group``).

    ``dispatch_mode="eft"`` schedules axes in ascending estimated-free-time
    order and drains completed heads before advancing busy axes, preventing
    axis-0 starvation on ``2x4x4`` meshes.
    """
    if dispatch_mode not in ("legacy", "eft"):
        raise ValueError(
            f"Invalid dispatch_mode={dispatch_mode!r}; expected 'legacy' or 'eft'."
        )
    use_eft = dispatch_mode == "eft"
    num_colors = len(orders)
    color_stages: list[list[tuple[int, int, int, int, list[tuple[int, int]]]]] = []
    color_rem_ranks: list[int] = []
    for order in orders:
        o0, o1, o2 = order
        stages = []
        tot = 0
        span_lens = (extents[o1] * extents[o2], extents[o2], 1)
        for p in range(3):
            d = order[p]
            ext = extents[d]
            span_len = span_lens[p]
            g_use = min(span_len, max_group)
            assert span_len % g_use == 0, (
                f"span_len={span_len} not divisible by g_use={g_use}"
            )
            chunks = [(off, g_use) for off in range(0, span_len, g_use)]
            for s in range(ext - 1):
                dist = (ext - 1) - s
                stages.append((p, s, d, dist, chunks))
                tot += span_len
        color_stages.append(stages)
        color_rem_ranks.append(tot)

    cur_stage = [0] * num_colors
    cur_ch = [0] * num_colors
    axis_seq = [0, 0, 0]
    axis_free = [0, 0, 0]
    axis_inflight: list[list[tuple[int, int, RS3DMicroOp]]] = [[], [], []]
    color_inflight_stage: list[dict[int, int]] = [{} for _ in range(num_colors)]
    stage_done: list[dict[int, int]] = [{} for _ in range(num_colors)]
    actions: list[tuple[str, RS3DMicroOp]] = []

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
            p, _, d, _, _ = color_stages[c][st_idx]
            if d != ax:
                continue
            if _has_earlier_inflight(c, st_idx):
                continue
            key = (p, -color_rem_ranks[c], c)
            if best_key is None or key < best_key:
                best_key = key
                best_c = c
        if best_c < 0:
            return False
        st_idx = cur_stage[best_c]
        p, s, d, dist, chunks = color_stages[best_c][st_idx]
        g_off, g_size = chunks[cur_ch[best_c]]
        buf = axis_seq[ax] % ring_depth
        axis_seq[ax] += 1
        op = RS3DMicroOp(
            color=best_c,
            phase=p,
            step=s,
            axis=d,
            dist=dist,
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

    if use_eft:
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
    else:
        while any(cur_stage[c] < len(color_stages[c]) for c in range(num_colors)):
            started = False
            for ax in range(3):
                if _try_start_axis(ax):
                    started = True
            if started:
                continue
            drained = False
            for ax in range(3):
                if len(axis_inflight[ax]) >= ring_depth:
                    _drain_axis(ax)
                    drained = True
            if drained:
                continue
            best_drain_ax = -1
            best_drain_key: tuple[int, int] | None = None
            for ax in range(3):
                if not axis_inflight[ax]:
                    continue
                _, _, op = axis_inflight[ax][0]
                key = (op.phase, ax)
                if best_drain_key is None or key < best_drain_key:
                    best_drain_key = key
                    best_drain_ax = ax
            assert best_drain_ax >= 0
            _drain_axis(best_drain_ax)

        while any(axis_inflight):
            for ax in range(3):
                if axis_inflight[ax]:
                    _drain_axis(ax)

    return tuple(actions)


def _pack_int8_b128_single_dma_scales(
    s_2d: jax.Array, *, num_rows: int, n_h_blk: int
) -> jax.Array:
    """Tile per-row scales to 64 lanes before pairing into 128-lane wire rows."""
    s_64 = s_2d if n_h_blk == 64 else jnp.tile(s_2d, (1, 64 // n_h_blk))
    return s_64.reshape(num_rows // 2, 128)


def _compute_xla_shared_down(
    shared_act: jax.Array,
    shared_w: jax.Array,
    shared_w_scale: jax.Array,
    shared_gate: jax.Array | None,
    *,
    total_m: int,
    h: int,
    out_dtype: Any,
) -> jax.Array:
    """Compute unfused shared-expert down projection + gating/scale in XLA."""
    if shared_w.dtype == jnp.float8_e4m3fn:
        sa_f32 = shared_act.astype(jnp.float32)
        row_max = jnp.max(jnp.abs(sa_f32), axis=-1, keepdims=True)
        sa_scale = jnp.maximum(row_max / jnp.float32(448.0), jnp.float32(1e-12))
        lhs = jnp.clip(
            sa_f32 / sa_scale,
            jnp.float32(-448.0),
            jnp.float32(448.0),
        ).astype(jnp.float8_e4m3fn)
        sh = (
            jax.lax.dot_general(
                lhs,
                shared_w,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * sa_scale
        )
    else:
        sh = jax.lax.dot_general(
            shared_act.astype(out_dtype),
            shared_w,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    if shared_gate is not None:
        sh = sh * jax.nn.sigmoid(shared_gate.astype(jnp.float32)).reshape(total_m, 1)
    sh = sh * shared_w_scale.astype(jnp.float32).reshape(1, h)
    return sh.astype(out_dtype)


def pallas_3d_reduce_scatter_jax(
    x: jax.Array,
    axis_name: str,
    plan: AG3DPlan,
    *,
    barrier: bool = True,
    interpret: Any = False,
    mb_rows_override: int | None = None,
    coalesce_g_override: int | None = None,
    ring_depth_override: int | None = None,
    double_buf_override: bool | None = None,
    dispatch_mode_override: str | None = None,
    use_16ch_3c_override: bool | None = None,
    per_color_load_override: bool | None = None,
    shared_act: jax.Array | None = None,
    shared_w: jax.Array | None = None,
    shared_w_scale: jax.Array | None = None,
    shared_gate: jax.Array | None = None,
    collective_id: int = _COLLECTIVE_ID,
    mesh_is_2d: bool = False,
    fp8_wire_mode_override: str | None = None,
    x_wire_scale: jax.Array | None = None,
    single_dma_override: bool | None = None,
    shdn_stream_override: bool | None = None,
    shdn_res_tiled_override: bool | None = None,
) -> jax.Array:
    """Reduce-scatter 2D ``x`` [N * M_loc, H] -> [M_loc, H] via VMEM 3D RDMA."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    total_m, h = x.shape
    n = plan.num_devices
    if total_m % n != 0:
        raise ValueError(f"Leading dim {total_m} must be divisible by {n}")
    m_loc = total_m // n
    extents = plan.extents

    if (
        mb_rows_override is None
        or coalesce_g_override is None
        or ring_depth_override is None
        or double_buf_override is None
        or dispatch_mode_override is None
        or use_16ch_3c_override is None
        or per_color_load_override is None
        or fp8_wire_mode_override is None
        or single_dma_override is None
        or shdn_stream_override is None
        or shdn_res_tiled_override is None
    ):
        (
            env_mb,
            env_g,
            env_rd,
            env_db,
            env_disp,
            env_3c,
            env_pcl,
            env_fp8_wire,
            env_sdma,
            env_shdn_stream,
            env_shdn_res_tiled,
        ) = _resolve_rs3d_overrides()
        mb_ovr = env_mb if mb_rows_override is None else mb_rows_override
        g_ovr = env_g if coalesce_g_override is None else coalesce_g_override
        rd_ovr = env_rd if ring_depth_override is None else ring_depth_override
        double_buf = env_db if double_buf_override is None else double_buf_override
        dispatch_mode = (
            env_disp
            if dispatch_mode_override is None
            else dispatch_mode_override.lower()
        )
        use_16ch_3c = env_3c if use_16ch_3c_override is None else use_16ch_3c_override
        per_color_load = (
            env_pcl if per_color_load_override is None else per_color_load_override
        )
        fp8_wire_mode = (
            env_fp8_wire
            if fp8_wire_mode_override is None
            else fp8_wire_mode_override.strip().lower()
        )
        single_dma = (
            env_sdma if single_dma_override is None else bool(single_dma_override)
        )
        shdn_stream = (
            env_shdn_stream
            if shdn_stream_override is None
            else bool(shdn_stream_override)
        )
        shdn_res_tiled = (
            env_shdn_res_tiled
            if shdn_res_tiled_override is None
            else bool(shdn_res_tiled_override)
        )
    else:
        (
            mb_ovr,
            g_ovr,
            rd_ovr,
            double_buf,
            dispatch_mode,
            use_16ch_3c,
            per_color_load,
            fp8_wire_mode,
            single_dma,
            shdn_stream,
            shdn_res_tiled,
        ) = (
            mb_rows_override,
            coalesce_g_override,
            ring_depth_override,
            double_buf_override,
            dispatch_mode_override.lower(),
            use_16ch_3c_override,
            per_color_load_override,
            fp8_wire_mode_override.strip().lower(),
            bool(single_dma_override),
            bool(shdn_stream_override),
            bool(shdn_res_tiled_override),
        )
    if fp8_wire_mode not in _SUPPORTED_FP8_WIRE_MODES:
        raise ValueError(
            f"Invalid fp8_wire_mode={fp8_wire_mode!r}; "
            f"expected one of {_SUPPORTED_FP8_WIRE_MODES}."
        )

    plan = _resolve_effective_plan(plan, use_16ch_3c=use_16ch_3c)
    num_bufs = 2 if double_buf else 1
    mb_rows = _select_vmem_mb_rows(
        m_loc,
        extents,
        mb_ovr,
        double_buf=double_buf,
        use_16ch_3c=use_16ch_3c,
    )
    fuse_shared = (
        shared_act is not None and shared_w is not None and shared_w_scale is not None
    )
    out_dtype = jnp.dtype(jnp.bfloat16) if x_wire_scale is not None else x.dtype
    if fuse_shared:
        assert (
            shared_act is not None
            and shared_w is not None
            and shared_w_scale is not None
        )
        if shared_act.shape[0] != total_m or shared_w.shape != (shared_act.shape[1], h):
            raise ValueError(
                f"RS3D shared_down shape mismatch: sa={shared_act.shape}, "
                f"wd={shared_w.shape}, x={x.shape}"
            )
    if mb_rows is None or h % 128 != 0:
        if x_wire_scale is not None:
            raise ValueError(
                f"RS3D prequant input unsupported for mb_rows={mb_rows}, h={h}"
            )
        if fuse_shared:
            assert (
                shared_act is not None
                and shared_w is not None
                and shared_w_scale is not None
            )
            x = x + _compute_xla_shared_down(
                shared_act,
                shared_w,
                shared_w_scale,
                shared_gate,
                total_m=total_m,
                h=h,
                out_dtype=out_dtype,
            )
        return jax.lax.psum_scatter(
            x, axis_name=axis_name, scatter_dimension=0, tiled=True
        )
    splits = compute_row_splits(m_loc, plan.weights, row_unit=mb_rows)
    if not splits:
        if x_wire_scale is not None:
            raise ValueError("RS3D prequant input unsupported for empty splits")
        if fuse_shared:
            assert (
                shared_act is not None
                and shared_w is not None
                and shared_w_scale is not None
            )
            x = x + _compute_xla_shared_down(
                shared_act,
                shared_w,
                shared_w_scale,
                shared_gate,
                total_m=total_m,
                h=h,
                out_dtype=out_dtype,
            )
        return jax.lax.psum_scatter(
            x, axis_name=axis_name, scatter_dimension=0, tiled=True
        )

    num_colors = len(splits)
    active_orders = plan.orders[:num_colors]
    ring_depth = rd_ovr if rd_ovr >= 1 else 2
    max_group, total_vmem_mib = _select_coalesce_group(
        num_colors,
        n,
        m_loc,
        mb_rows,
        h,
        out_dtype.itemsize,
        ring_depth,
        override=g_ovr,
        double_buf=double_buf,
    )
    n_h_blk = h // 128
    is_int8_req = fp8_wire_mode in _INT8_WIRE_MODES
    is_16sl_req = fp8_wire_mode == "int8_16sl_bf16"
    is_col_req = fp8_wire_mode == "int8_col_bf16"
    use_fp8_wire = (
        fp8_wire_mode != "off"
        and out_dtype == jnp.bfloat16
        and mb_rows >= 16
        and mb_rows % 2 == 0
        and h % 128 == 0
        and (
            not is_int8_req
            or is_col_req
            or (is_16sl_req and h % (_INT8_16SL_COUNT * 128) == 0)
            or (not is_16sl_req and n_h_blk <= 128 and 128 % n_h_blk == 0)
        )
    )
    effective_fp8_wire = fp8_wire_mode if use_fp8_wire else "off"
    is_int8_wire = effective_fp8_wire in _INT8_WIRE_MODES
    is_col_wire = effective_fp8_wire == "int8_col_bf16"
    is_16sl_wire = effective_fp8_wire == "int8_16sl_bf16"
    use_fp8_scale = effective_fp8_wire in _SCALED_WIRE_MODES
    use_single_dma = (
        single_dma
        and use_fp8_scale
        and not is_col_wire
        and not is_16sl_wire
        and n_h_blk <= 64
        and 64 % n_h_blk == 0
    )
    use_sep_scale_dma = use_fp8_scale and not use_single_dma
    wire_h = h + 128 if use_single_dma else h
    # send_vmem + recv_vmem (each mb_rows//2) equals baseline recv_vmem bytes;
    # int8_col_bf16 sends one (8, h) scale tile (3.0 MiB total across axes).
    if not use_fp8_scale:
        fp8_scale_vmem_mib = 0.0
    elif is_col_wire:
        fp8_scale_vmem_mib = (2 * 3 * 2 * ring_depth * 8 * h * out_dtype.itemsize) / (
            1024.0 * 1024.0
        )
    else:
        fp8_scale_vmem_mib = (
            2
            * 3
            * 2
            * ring_depth
            * max_group
            * (mb_rows // 2 if use_single_dma else mb_rows)
            * 128
            * out_dtype.itemsize
        ) / (1024.0 * 1024.0)
    use_prequant_input = x_wire_scale is not None
    x_s_vmem_mib = 0.0
    if use_prequant_input:
        assert x_wire_scale is not None
        if double_buf or fuse_shared:
            raise ValueError(
                "RS3D prequant input requires double_buf=False and fuse_shared=False"
            )
        if not use_fp8_scale:
            raise ValueError(
                "RS3D prequant input requires scaled wire mode, "
                f"got {effective_fp8_wire!r}"
            )
        want_q_dtype = jnp.int8 if is_int8_wire else jnp.float8_e4m3fn
        if x.dtype != want_q_dtype:
            raise ValueError(
                f"RS3D prequant input expects x.dtype={want_q_dtype}, got {x.dtype}"
            )
        if is_col_wire:
            if x_wire_scale.dtype != jnp.bfloat16 or x_wire_scale.shape != (8, h):
                raise ValueError(
                    f"RS3D prequant int8_col_bf16 expects x_wire_scale bf16 (8, {h}), "
                    f"got {x_wire_scale.dtype} {x_wire_scale.shape}"
                )
            x_s_vmem_mib = (8 * h * out_dtype.itemsize) / (1024.0 * 1024.0)
        else:
            if x_wire_scale.dtype != jnp.bfloat16 or x_wire_scale.shape != (
                total_m,
                128,
            ):
                raise ValueError(
                    f"RS3D prequant input expects x_wire_scale bf16 ({total_m}, 128), "
                    f"got {x_wire_scale.dtype} {x_wire_scale.shape}"
                )
            x_s_vmem_mib = (num_colors * n * mb_rows * 128 * out_dtype.itemsize) / (
                1024.0 * 1024.0
            )
    has_sg = fuse_shared and shared_gate is not None
    use_sh_tmp = False
    sh_tmp_mib = 0.0
    sa_pack_32 = False
    sa_3d: jax.Array | None = None
    wd_is_f8 = False
    wds_2d: jax.Array | None = None
    sg_2d: jax.Array | None = None
    i_pad = 0
    wd_stream_h = 2048
    use_shdn_stream = False
    from vllm_torchtpu import envs as _envs

    weight_dma_prio = _envs.TPU_RS3D_SHDN_WEIGHT_DMA_PRIO
    disable_sem_checks = _envs.TPU_PALLAS_3D_DISABLE_SEM_CHECKS
    sh_tmp_h = h
    extra_vmem_mib = fp8_scale_vmem_mib + x_s_vmem_mib
    if fuse_shared:
        assert (
            shared_act is not None
            and shared_w is not None
            and shared_w_scale is not None
        )
        i_loc = shared_act.shape[1]
        i_pad = ((i_loc + 127) // 128) * 128
        if shared_act.shape[0] != total_m or shared_w.shape != (i_loc, h):
            raise ValueError(
                f"RS3D shared_down shape mismatch: sa={shared_act.shape}, "
                f"wd={shared_w.shape}, x={x.shape}"
            )
        if m_loc % 128 != 0:
            raise ValueError(f"RS3D shared_down requires m_loc % 128 == 0, got {m_loc}")
        orig_sa = shared_act
        orig_wd = shared_w
        if i_pad != i_loc:
            pad_i = i_pad - i_loc
            shared_act = jnp.pad(shared_act, ((0, 0), (0, pad_i)))
            shared_w = jnp.pad(shared_w, ((0, pad_i), (0, 0)))
        wd_is_f8 = shared_w.dtype == jnp.float8_e4m3fn
        wds_2d = shared_w_scale.astype(jnp.float32).reshape(1, h)
        sg_2d = (
            shared_gate.astype(out_dtype)
            .reshape(n, m_loc // 128, 128)
            .transpose(1, 0, 2)
            if has_sg and shared_gate is not None
            else jnp.zeros((1, 1, 128), dtype=out_dtype)
        )
        can_stream = (
            shdn_stream
            and not use_prequant_input
            and not use_fp8_wire
            and mb_rows >= 32
            and mb_rows % 16 == 0
            and h % wd_stream_h == 0
        )
        if can_stream:
            # Streaming sa_mb (n, mb_rows, i_pad) + ping-pong wd_tile
            # (2, i_pad, 2048) uses ~6.0 MiB extra VMEM (no sh_tmp) so
            # 16ch cur4 (mb=32) and 32ch db=F (mb=32) fit <= 104 MiB.
            # On 16CH_3C=1, default mb_rows=64 uses 104.0 MiB (110.05 > 104.0),
            # so retry mb_rows=32 locally here (leaving attn RS3D at mb=64).
            stream_bytes = (
                n * mb_rows * i_pad * out_dtype.itemsize
                + 2 * i_pad * wd_stream_h * shared_w.dtype.itemsize
                + h * 4
                + (sg_2d.size * out_dtype.itemsize if has_sg else 0)
            )
            stream_mib = stream_bytes / (1024.0 * 1024.0)
            if (total_vmem_mib + stream_mib) > 104.0 and g_ovr == 0 and max_group > 2:
                # Prefer shrinking coalesce group (e.g. 16ch 3c mb=64 g=4->2:
                # 48+8+24+6.05 = 86.05 <= 96 MiB) before lowering mb_rows=32
                # so attn RS3D and shdn_stream both keep mb_rows=64!
                for g_cand in (2, 1):
                    if g_cand >= max_group:
                        continue
                    g_try, tot_try = _select_coalesce_group(
                        num_colors,
                        n,
                        m_loc,
                        mb_rows,
                        h,
                        out_dtype.itemsize,
                        ring_depth,
                        g_cand,
                        double_buf=double_buf,
                    )
                    if (tot_try + stream_mib) <= 104.0:
                        max_group = g_try
                        total_vmem_mib = tot_try
                        break
            if (
                (total_vmem_mib + stream_mib) > 104.0
                and mb_ovr == 0
                and mb_rows > 32
                and m_loc % 32 == 0
            ):
                splits_32 = compute_row_splits(m_loc, plan.weights, row_unit=32)
                if splits_32:
                    g_32, tot_32 = _select_coalesce_group(
                        len(splits_32),
                        n,
                        m_loc,
                        32,
                        h,
                        out_dtype.itemsize,
                        ring_depth,
                        g_ovr,
                        double_buf=double_buf,
                    )
                    stream_bytes_32 = (
                        n * 32 * i_pad * out_dtype.itemsize
                        + 2 * i_pad * wd_stream_h * shared_w.dtype.itemsize
                        + h * 4
                        + (sg_2d.size * out_dtype.itemsize if has_sg else 0)
                    )
                    stream_mib_32 = stream_bytes_32 / (1024.0 * 1024.0)
                    if (tot_32 + stream_mib_32) <= 104.0:
                        mb_rows = 32
                        splits = splits_32
                        num_colors = len(splits_32)
                        active_orders = plan.orders[:num_colors]
                        max_group = g_32
                        total_vmem_mib = tot_32
                        stream_mib = stream_mib_32
            if (total_vmem_mib + stream_mib) <= 104.0:
                use_shdn_stream = True
                sa_pack_32 = False
                sa_3d = shared_act.astype(out_dtype).reshape(n, m_loc, i_pad)
                extra_vmem_mib = stream_mib
                use_sh_tmp = False
                sh_tmp_mib = 0.0
                logger.info(
                    "RS3D shdn_stream armed: n=%d, m_loc=%d, mb_rows=%d, nc=%d, "
                    "g=%d, base=%.1f MiB, stream=%.2f MiB, total=%.2f MiB.",
                    n,
                    m_loc,
                    mb_rows,
                    num_colors,
                    max_group,
                    total_vmem_mib,
                    stream_mib,
                    total_vmem_mib + stream_mib,
                )
            else:
                logger.warning(
                    "RS3D shdn_stream skipped (VMEM %.2f > 104.0 MiB): n=%d, "
                    "m_loc=%d, mb_rows=%d, base=%.1f, stream=%.2f.",
                    total_vmem_mib + stream_mib,
                    n,
                    m_loc,
                    mb_rows,
                    total_vmem_mib,
                    stream_mib,
                )
        elif shdn_stream:
            logger.warning(
                "RS3D shdn_stream skipped (ineligible): n=%d, mb_rows=%d, "
                "fp8_wire=%s, pq=%s, h=%d.",
                n,
                mb_rows,
                effective_fp8_wire,
                use_prequant_input,
                h,
            )
        if not use_shdn_stream:
            sa_pack_32 = mb_rows == 16
            sa_3d = (
                shared_act.astype(out_dtype).reshape(n, m_loc // 32, 32, i_pad)
                if sa_pack_32
                else shared_act.astype(out_dtype).reshape(n, m_loc, i_pad)
            )
            # VMEM: sa(bf16) + wd(f8 or bf16, no duplicate bf16 copy!) + wds(f32) + sg
            extra_bytes = (
                sa_3d.size * out_dtype.itemsize
                + i_pad * h * shared_w.dtype.itemsize
                + h * 4
                + (sg_2d.size * out_dtype.itemsize if has_sg else 0)
            )
            extra_vmem_mib = extra_bytes / (1024.0 * 1024.0)
            sh_tmp_mib = (n * mb_rows * h * out_dtype.itemsize) / (1024.0 * 1024.0)
            # Keep headroom under the 128 MiB limit for Mosaic register
            # allocator spill slots; shdn_res_tiled caps scratch at 98.0 MiB
            # so tiled reductions stay within the 112 MiB runtime budget.
            shdn_res_limit_mib = 98.0 if shdn_res_tiled else 104.0
            use_sh_tmp = (
                total_vmem_mib + extra_vmem_mib + sh_tmp_mib
            ) <= shdn_res_limit_mib
            if shdn_res_tiled and not use_sh_tmp and (mb_rows % 16 == 0):
                # Keep sa+wd (3.05 MiB) 100% resident (zero n_wt=4 DMA loop) and
                # shrink sh_tmp along H first (preserving g=4 & mb_rows), then
                # shrink g=4->2 if base+res alone exceeds 98.0 MiB.
                for h_cand in (4096, 2048, 1024):
                    if h_cand < h and h % h_cand == 0 and h_cand % 512 == 0:
                        tmp_cand = (n * mb_rows * h_cand * out_dtype.itemsize) / (
                            1024.0 * 1024.0
                        )
                        if (
                            total_vmem_mib + extra_vmem_mib + tmp_cand
                        ) <= shdn_res_limit_mib:
                            sh_tmp_h = h_cand
                            sh_tmp_mib = tmp_cand
                            use_sh_tmp = True
                            break
                if not use_sh_tmp and g_ovr == 0 and max_group > 1:
                    for g_cand in (2, 1):
                        if g_cand >= max_group:
                            continue
                        g_try, tot_try = _select_coalesce_group(
                            num_colors,
                            n,
                            m_loc,
                            mb_rows,
                            h,
                            out_dtype.itemsize,
                            ring_depth,
                            g_cand,
                            double_buf=double_buf,
                        )
                        for h_cand in (h, 4096, 2048, 1024):
                            if h % h_cand != 0 or h_cand % 512 != 0:
                                continue
                            tmp_cand = (n * mb_rows * h_cand * out_dtype.itemsize) / (
                                1024.0 * 1024.0
                            )
                            if (
                                tot_try + extra_vmem_mib + tmp_cand
                            ) <= shdn_res_limit_mib:
                                max_group = g_try
                                total_vmem_mib = tot_try
                                sh_tmp_h = h_cand
                                sh_tmp_mib = tmp_cand
                                use_sh_tmp = True
                                break
                        if use_sh_tmp:
                            break
                if use_sh_tmp:
                    logger.info(
                        "RS3D shdn_res_tiled armed: n=%d, m_loc=%d, mb_rows=%d, "
                        "nc=%d, g=%d, sh_tmp_h=%d, base=%.1f MiB, res=%.2f MiB, "
                        "sh_tmp=%.2f MiB, total=%.2f MiB.",
                        n,
                        m_loc,
                        mb_rows,
                        num_colors,
                        max_group,
                        sh_tmp_h,
                        total_vmem_mib,
                        extra_vmem_mib,
                        sh_tmp_mib,
                        total_vmem_mib + extra_vmem_mib + sh_tmp_mib,
                    )
                else:
                    logger.warning(
                        "RS3D shdn_res_tiled skipped (no fit <= 104.0 MiB): "
                        "n=%d, m_loc=%d, mb_rows=%d, nc=%d, g=%d, base=%.1f, res=%.2f.",
                        n,
                        m_loc,
                        mb_rows,
                        num_colors,
                        max_group,
                        total_vmem_mib,
                        extra_vmem_mib,
                    )
        if not use_shdn_stream and (
            not use_sh_tmp or (mb_rows % 16 != 0) or (h % 256 != 0)
        ):
            # Fused shared_down without sh_tmp hits VMEM limits on large batches.
            # mb_rows == 16 is handled via 32-row-aligned sa_vmem packing;
            # smaller/unaligned mb_rows or odd multiples of 128 in H (resident
            # kernel uses h_tile >= 256) fall back to unfused stock RS3D.
            sh = _compute_xla_shared_down(
                orig_sa,
                orig_wd,
                shared_w_scale,
                shared_gate if has_sg else None,
                total_m=total_m,
                h=h,
                out_dtype=out_dtype,
            )
            return pallas_3d_reduce_scatter_jax(
                x + sh,
                axis_name=axis_name,
                plan=plan,
                barrier=barrier,
                interpret=interpret,
                mb_rows_override=mb_rows_override,
                coalesce_g_override=coalesce_g_override,
                ring_depth_override=ring_depth_override,
                double_buf_override=double_buf_override,
                dispatch_mode_override=dispatch_mode_override,
                use_16ch_3c_override=use_16ch_3c_override,
                per_color_load_override=per_color_load_override,
                fp8_wire_mode_override=fp8_wire_mode_override,
                single_dma_override=single_dma_override,
                shdn_stream_override=False,
                shdn_res_tiled_override=False,
            )
        if not use_shdn_stream:
            extra_vmem_mib += sh_tmp_mib
    else:
        sa_pack_32 = False
        sa_3d = None
        wd_is_f8 = False
        wds_2d = None
        sg_2d = None
        use_sh_tmp = False
    vmem_limit_bytes = _select_vmem_limit_bytes(total_vmem_mib + extra_vmem_mib)
    if shdn_res_tiled and use_sh_tmp and sh_tmp_h < h:
        # Floor at 112 MiB so tiled sh_tmp <= 96 MiB (e.g. 16ch 3c rt4096/rt1024)
        # does not drop the scoped limit 112 -> 96 MiB and OOM on Mosaic spills.
        vmem_limit_bytes = max(vmem_limit_bytes, 112 * 1024 * 1024)
    use_per_color_load = per_color_load and not double_buf
    rank_of_pos_np, pos_of_rank_np = build_color_perm_tables(plan, active_orders)
    load_runs = tuple(build_load_runs(rank_of_pos_np[c]) for c in range(num_colors))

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

    coords_np = np.asarray(plan.coords_table, dtype=np.int32)
    dev_at_np = np.asarray(plan.dev_at, dtype=np.int32)
    x_3d = x.reshape(n, m_loc, h)
    x_s_3d = (
        (x_wire_scale if is_col_wire else x_wire_scale.reshape(n, m_loc, 128))
        if use_prequant_input and x_wire_scale is not None
        else None
    )

    def _kernel(
        coords_ref,
        dev_at_ref,
        pos_of_rank_ref,
        x_ref,
        *rest,
    ) -> None:
        if use_prequant_input:
            x_s_ref = rest[0]
            rem = rest[1:]
            out_ref, work_vmem, recv_vmem, out_vmem, x_s_vmem = rem[:5]
            rem = rem[5:]
            sa_ref = wd_ref = wds_ref = sg_ref = None
            sa_vmem = wd_vmem = wds_vmem = sg_vmem = sh_tmp_vmem = None
        elif fuse_shared:
            x_s_ref = x_s_vmem = None
            n_in = 4 if has_sg else 3
            sh_refs = rest[:n_in]
            rem = rest[n_in:]
            sa_ref, wd_ref, wds_ref = sh_refs[:3]
            sg_ref = sh_refs[3] if has_sg else None
            out_ref, work_vmem, recv_vmem, out_vmem = rem[:4]
            rem = rem[4:]
            sa_vmem, wd_vmem, wds_vmem = rem[:3]
            rem = rem[3:]
            if has_sg:
                sg_vmem = rem[0]
                rem = rem[1:]
            else:
                sg_vmem = None
            if use_sh_tmp:
                sh_tmp_vmem = rem[0]
                rem = rem[1:]
            else:
                sh_tmp_vmem = None
        else:
            x_s_ref = x_s_vmem = None
            out_ref, work_vmem, recv_vmem, out_vmem = rest[:4]
            rem = rest[4:]
            sa_ref = wd_ref = wds_ref = sg_ref = None
            sa_vmem = wd_vmem = wds_vmem = sg_vmem = sh_tmp_vmem = None
        if use_fp8_wire:
            send_vmem = rem[0]
            rem = rem[1:]
            if use_sep_scale_dma:
                s_send_vmem, s_recv_vmem = rem[:2]
                rem = rem[2:]
            else:
                s_send_vmem = s_recv_vmem = None
        else:
            send_vmem = s_send_vmem = s_recv_vmem = None
        ici_send, ici_recv = rem[:2]
        rem = rem[2:]
        if use_sep_scale_dma:
            s_ici_send, s_ici_recv = rem[:2]
            rem = rem[2:]
        else:
            s_ici_send = s_ici_recv = None
        if use_shdn_stream:
            ack_sem, loc_load_sem, loc_store_sem, second_barrier, shdn_sem = rem
        else:
            ack_sem, loc_load_sem, loc_store_sem, second_barrier = rem
            shdn_sem = None
        me = jax.lax.axis_index(axis_name)
        my_coord = (coords_ref[me, 0], coords_ref[me, 1], coords_ref[me, 2])

        def _dev_of(c: Sequence[Any]):
            return dev_at_ref[c[0], c[1], c[2]]

        def _dev_id(peer: Any):
            return {axis_name: peer} if mesh_is_2d else (peer,)

        def _pos_start(order: tuple[int, int, int], phase: int, t_d: Any, g_off: int):
            o0, o1, o2 = order
            e1 = extents[o1]
            e2 = extents[o2]
            if phase == 0:
                return t_d * (e1 * e2) + g_off
            if phase == 1:
                return my_coord[o0] * (e1 * e2) + t_d * e2 + g_off
            return my_coord[o0] * (e1 * e2) + my_coord[o1] * e2 + t_d

        if fuse_shared:
            # Start tiny prologue loads before barrier so HBM fetch overlaps
            # the entry double-barrier.
            if use_shdn_stream:
                assert shdn_sem is not None
                pltpu.make_async_copy(wds_ref, wds_vmem, shdn_sem.at[0]).start()
                if has_sg:
                    pltpu.make_async_copy(sg_ref, sg_vmem, shdn_sem.at[0]).start()
            else:
                psem = (
                    loc_load_sem.at[0, 0] if use_per_color_load else loc_load_sem.at[0]
                )
                pltpu.make_async_copy(sa_ref, sa_vmem, psem).start()
                pltpu.make_async_copy(wd_ref, wd_vmem, psem).start()
                pltpu.make_async_copy(wds_ref, wds_vmem, psem).start()
                if has_sg:
                    pltpu.make_async_copy(sg_ref, sg_vmem, psem).start()

        if barrier:
            bsem = pltpu.get_barrier_semaphore()
            for peer in range(n):
                pl.semaphore_signal(
                    bsem,
                    inc=1,
                    device_id=_dev_id(peer),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(bsem, n)
            for peer in range(n):
                pl.semaphore_signal(
                    second_barrier,
                    inc=1,
                    device_id=_dev_id(peer),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(second_barrier, n)

        if fuse_shared:
            if use_shdn_stream:
                assert shdn_sem is not None
                pltpu.make_async_copy(wds_vmem, wds_vmem, shdn_sem.at[0]).wait()
                if has_sg:
                    pltpu.make_async_copy(sg_vmem, sg_vmem, shdn_sem.at[0]).wait()
            else:
                psem = (
                    loc_load_sem.at[0, 0] if use_per_color_load else loc_load_sem.at[0]
                )
                pltpu.make_async_copy(sa_vmem, sa_vmem, psem).wait()
                pltpu.make_async_copy(wd_vmem, wd_vmem, psem).wait()
                pltpu.make_async_copy(wds_vmem, wds_vmem, psem).wait()
                if has_sg:
                    pltpu.make_async_copy(sg_vmem, sg_vmem, psem).wait()

        # Credit-1 1-hop ack invariant per physical (axis, dir, buf).
        for ax in range(3):
            for d_idx in (0, 1):
                for buf in range(ring_depth):
                    pl.semaphore_signal(ack_sem.at[ax, d_idx, buf], inc=1)

        def _pack_wire(
            src_2d: jax.Array,
        ) -> tuple[jax.Array, jax.Array | None]:
            if effective_fp8_wire == "raw":
                return (
                    pltpu.bitcast(src_2d.astype(jnp.float8_e4m3fn), jnp.bfloat16),
                    None,
                )
            if is_col_wire:
                q_b, s_8h = _int8_col_quant_bf16(src_2d)
                return pltpu.bitcast(q_b, jnp.bfloat16), s_8h
            if is_16sl_wire:
                q_b, s_16 = _int8_16sl_quant_bf16(src_2d)
                return pltpu.bitcast(q_b, jnp.bfloat16), jnp.tile(
                    s_16, (1, 128 // _INT8_16SL_COUNT)
                )
            if is_int8_wire:
                q_b, s_2d = _int8_b128_quant_bf16(
                    src_2d,
                    use_e8m0=effective_fp8_wire == "int8_e8m0_b128",
                    bitcast_fn=pltpu.bitcast,
                )
                q_pk = pltpu.bitcast(q_b, jnp.bfloat16)
                if use_single_dma:
                    # Tile each row's scales to 64 lanes before packing pairs of
                    # rows into 128-lane bf16 wire scale rows.
                    s_128 = _pack_int8_b128_single_dma_scales(
                        s_2d, num_rows=src_2d.shape[0], n_h_blk=n_h_blk
                    )
                else:
                    s_128 = jnp.tile(s_2d, (1, 128 // n_h_blk))
                return q_pk, s_128
            q_b, s_bf16 = _fp8_row_quant_dequant_bf16(src_2d)
            q_pk = pltpu.bitcast(q_b, jnp.bfloat16)
            if use_single_dma:
                s_128 = jnp.repeat(s_bf16.reshape(src_2d.shape[0] // 2, 2), 64, axis=-1)
            else:
                s_128 = jnp.broadcast_to(s_bf16, (src_2d.shape[0], 128))
            return q_pk, s_128

        def _unpack_wire(q_pk: jax.Array, s_128: jax.Array | None) -> jax.Array:
            if is_col_wire:
                assert s_128 is not None
                return (
                    pltpu.bitcast(q_pk, jnp.int8).astype(jnp.bfloat16) * s_128[0:1, :]
                )
            if is_16sl_wire:
                assert s_128 is not None
                sl_w = h // _INT8_16SL_COUNT
                q_bf = pltpu.bitcast(q_pk, jnp.int8).astype(jnp.bfloat16)
                return jnp.concatenate(
                    [
                        q_bf[:, k * sl_w : (k + 1) * sl_w] * s_128[:, k : k + 1]
                        for k in range(_INT8_16SL_COUNT)
                    ],
                    axis=-1,
                )
            if is_int8_wire:
                assert s_128 is not None
                q_bf = pltpu.bitcast(q_pk, jnp.int8).astype(jnp.bfloat16)
                r = q_bf.shape[0]
                return (
                    q_bf.reshape(r, n_h_blk, 128) * s_128[:, :n_h_blk, None]
                ).reshape(r, h)
            q_bf = pltpu.bitcast(q_pk, jnp.float8_e4m3fn).astype(jnp.bfloat16)
            if effective_fp8_wire == "raw":
                return q_bf
            assert s_128 is not None
            return q_bf * s_128[:, :1]

        def _start_op(slot: Any, c: int, op: RS3DMicroOp) -> None:
            d = op.axis
            ext = extents[d]
            dist = op.dist
            buf = op.buf
            g_size = op.g_size
            order = active_orders[c]
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] + dist < ext)
                    send_t = my_coord[d] + dist
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] - dist >= 0)
                    send_t = my_coord[d] - dist

                @pl.when(can_send)
                def _(
                    slot=slot,
                    c=c,
                    d=d,
                    d_idx=d_idx,
                    buf=buf,
                    direction=direction,
                    send_t=send_t,
                    order=order,
                    phase=op.phase,
                    g_off=op.g_off,
                    g_size=g_size,
                ):
                    pl.semaphore_wait(ack_sem.at[d, d_idx, buf], 1)
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    pos0 = _pos_start(order, phase, send_t, g_off)
                    if use_fp8_wire:
                        assert send_vmem is not None
                        src_2d = work_vmem[slot, c, pl.ds(pos0, g_size)].reshape(
                            g_size * mb_rows, h
                        )
                        q_pk, s_pk = _pack_wire(src_2d)
                        s_sl = send_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                        if use_single_dma:
                            assert s_pk is not None
                            # Direct slice assignment (avoid jnp.concat copy).
                            s_sl[:, :, :h] = q_pk.reshape(g_size, mb_rows // 2, h)
                            s_sl[:, :, h:] = s_pk.reshape(g_size, mb_rows // 2, 128)
                        else:
                            s_sl[...] = q_pk.reshape(g_size, mb_rows // 2, h)
                        pltpu.make_async_remote_copy(
                            s_sl,
                            recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            ici_send.at[d, d_idx, buf],
                            ici_recv.at[d, d_idx, buf],
                            device_id=_dev_id(peer),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()
                        if use_sep_scale_dma:
                            assert (
                                s_pk is not None
                                and s_send_vmem is not None
                                and s_recv_vmem is not None
                                and s_ici_send is not None
                                and s_ici_recv is not None
                            )
                            if is_col_wire:
                                ss_sl = s_send_vmem.at[d, d_idx, buf]
                                ss_sl[...] = s_pk
                                sr_sl = s_recv_vmem.at[d, d_idx, buf]
                            else:
                                ss_sl = s_send_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                                ss_sl[...] = s_pk.reshape(g_size, mb_rows, 128)
                                sr_sl = s_recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                            pltpu.make_async_remote_copy(
                                ss_sl,
                                sr_sl,
                                s_ici_send.at[d, d_idx, buf],
                                s_ici_recv.at[d, d_idx, buf],
                                device_id=_dev_id(peer),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()
                    else:
                        pltpu.make_async_remote_copy(
                            work_vmem.at[slot, c, pl.ds(pos0, g_size)],
                            recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            ici_send.at[d, d_idx, buf],
                            ici_recv.at[d, d_idx, buf],
                            device_id=_dev_id(peer),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()

        def _drain_op(slot: Any, c: int, op: RS3DMicroOp) -> None:
            d = op.axis
            ext = extents[d]
            dist = op.dist
            buf = op.buf
            g_size = op.g_size
            order = active_orders[c]
            for d_idx, direction in ((0, 1), (1, -1)):
                if direction == 1:
                    can_send = (my_coord[d] < ext - 1) & (my_coord[d] + dist < ext)
                    send_t = my_coord[d] + dist
                    can_recv = (my_coord[d] > 0) & (my_coord[d] - 1 + dist < ext)
                    recv_t = my_coord[d] - 1 + dist
                else:
                    can_send = (my_coord[d] > 0) & (my_coord[d] - dist >= 0)
                    send_t = my_coord[d] - dist
                    can_recv = (my_coord[d] < ext - 1) & (my_coord[d] + 1 - dist >= 0)
                    recv_t = my_coord[d] + 1 - dist

                @pl.when(can_send)
                def _(
                    slot=slot,
                    c=c,
                    d=d,
                    d_idx=d_idx,
                    buf=buf,
                    direction=direction,
                    send_t=send_t,
                    order=order,
                    phase=op.phase,
                    g_off=op.g_off,
                    g_size=g_size,
                ):
                    peer_coord = list(my_coord)
                    peer_coord[d] = my_coord[d] + direction
                    peer = _dev_of(peer_coord)
                    if use_fp8_wire:
                        assert send_vmem is not None
                        pltpu.make_async_remote_copy(
                            send_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            ici_send.at[d, d_idx, buf],
                            ici_recv.at[d, d_idx, buf],
                            device_id=_dev_id(peer),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).wait_send()
                        if use_sep_scale_dma:
                            assert (
                                s_send_vmem is not None
                                and s_recv_vmem is not None
                                and s_ici_send is not None
                                and s_ici_recv is not None
                            )
                            ss_sl = (
                                s_send_vmem.at[d, d_idx, buf]
                                if is_col_wire
                                else s_send_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                            )
                            sr_sl = (
                                s_recv_vmem.at[d, d_idx, buf]
                                if is_col_wire
                                else s_recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                            )
                            pltpu.make_async_remote_copy(
                                ss_sl,
                                sr_sl,
                                s_ici_send.at[d, d_idx, buf],
                                s_ici_recv.at[d, d_idx, buf],
                                device_id=_dev_id(peer),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).wait_send()
                    else:
                        pos0 = _pos_start(order, phase, send_t, g_off)
                        pltpu.make_async_remote_copy(
                            work_vmem.at[slot, c, pl.ds(pos0, g_size)],
                            recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            ici_send.at[d, d_idx, buf],
                            ici_recv.at[d, d_idx, buf],
                            device_id=_dev_id(peer),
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
                    recv_t=recv_t,
                    order=order,
                    phase=op.phase,
                    g_off=op.g_off,
                    g_size=g_size,
                ):
                    pos0 = _pos_start(order, phase, recv_t, g_off)
                    r_sl = recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                    pltpu.make_async_copy(
                        r_sl, r_sl, ici_recv.at[d, d_idx, buf]
                    ).wait_recv()
                    w_sl = pl.ds(pos0, g_size)
                    if use_fp8_wire:
                        if use_single_dma:
                            q_arr = r_sl[:, :, :h].reshape(g_size * (mb_rows // 2), h)
                            s_arr = r_sl[:, :, h:].reshape(g_size * mb_rows, 64)
                            dq = _unpack_wire(q_arr, s_arr).reshape(g_size, mb_rows, h)
                        else:
                            s_arr = None
                            if use_sep_scale_dma:
                                assert (
                                    s_recv_vmem is not None and s_ici_recv is not None
                                )
                                sr_sl = (
                                    s_recv_vmem.at[d, d_idx, buf]
                                    if is_col_wire
                                    else s_recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)]
                                )
                                pltpu.make_async_copy(
                                    sr_sl, sr_sl, s_ici_recv.at[d, d_idx, buf]
                                ).wait_recv()
                                s_arr = (
                                    sr_sl[...]
                                    if is_col_wire
                                    else sr_sl[...].reshape(g_size * mb_rows, 128)
                                )
                            dq = _unpack_wire(
                                r_sl[...].reshape(g_size * (mb_rows // 2), h),
                                s_arr,
                            ).reshape(g_size, mb_rows, h)
                        work_vmem[slot, c, w_sl] = work_vmem[slot, c, w_sl] + dq
                    else:
                        work_vmem[slot, c, w_sl] = work_vmem[slot, c, w_sl] + r_sl[...]
                    sender_coord = list(my_coord)
                    sender_coord[d] = my_coord[d] - direction
                    pl.semaphore_signal(
                        ack_sem.at[d, d_idx, buf],
                        inc=1,
                        device_id=_dev_id(_dev_of(sender_coord)),
                        device_id_type=pl.DeviceIdType.MESH,
                    )

        if use_prequant_input and is_col_wire:
            assert x_s_ref is not None and x_s_vmem is not None
            col_s_sem = (
                loc_load_sem.at[0, 0] if use_per_color_load else loc_load_sem.at[0]
            )
            col_s_cp = pltpu.make_async_copy(x_s_ref, x_s_vmem, col_s_sem)
            col_s_cp.start()
            col_s_cp.wait()

        for active, offsets, iters in waves:
            sub_orders = tuple(active_orders[c] for c in active)
            actions = build_rs3d_dispatch_plan(
                extents,
                sub_orders,
                ring_depth=ring_depth,
                max_group=max_group,
                dispatch_mode=dispatch_mode,
            )

            def _load_sem(slot: Any, c: int):
                return (
                    loc_load_sem.at[slot, c]
                    if use_per_color_load
                    else loc_load_sem.at[slot]
                )

            def _copy_load_color(
                slot: Any, mi: Any, c: int, off: int, *, wait: bool
            ) -> None:
                row_sl = pl.ds(off + mi * mb_rows, mb_rows)
                sem = _load_sem(slot, c)
                if use_prequant_input:
                    assert x_s_ref is not None and x_s_vmem is not None
                    half_rows = mb_rows // 2
                    for pos0, src0, run_len in load_runs[c]:
                        if run_len == n:
                            x_cp = pltpu.make_async_copy(
                                x_ref.at[:, row_sl, :],
                                work_vmem.at[slot, c, :, :half_rows, :].bitcast(
                                    x.dtype
                                ),
                                sem,
                            )
                            xs_cp = (
                                None
                                if is_col_wire
                                else pltpu.make_async_copy(
                                    x_s_ref.at[:, row_sl, :],
                                    x_s_vmem.at[c],
                                    sem,
                                )
                            )
                        elif run_len == 1:
                            x_cp = pltpu.make_async_copy(
                                x_ref.at[src0, row_sl, :],
                                work_vmem.at[slot, c, pos0, :half_rows, :].bitcast(
                                    x.dtype
                                ),
                                sem,
                            )
                            xs_cp = (
                                None
                                if is_col_wire
                                else pltpu.make_async_copy(
                                    x_s_ref.at[src0, row_sl, :],
                                    x_s_vmem.at[c, pos0],
                                    sem,
                                )
                            )
                        else:
                            x_cp = pltpu.make_async_copy(
                                x_ref.at[pl.ds(src0, run_len), row_sl, :],
                                work_vmem.at[
                                    slot, c, pl.ds(pos0, run_len), :half_rows, :
                                ].bitcast(x.dtype),
                                sem,
                            )
                            xs_cp = (
                                None
                                if is_col_wire
                                else pltpu.make_async_copy(
                                    x_s_ref.at[pl.ds(src0, run_len), row_sl, :],
                                    x_s_vmem.at[c, pl.ds(pos0, run_len)],
                                    sem,
                                )
                            )
                        if wait:
                            x_cp.wait()
                            if xs_cp is not None:
                                xs_cp.wait()
                        else:
                            x_cp.start()
                            if xs_cp is not None:
                                xs_cp.start()
                    if wait and use_per_color_load:
                        for pos0, _, run_len in load_runs[c]:
                            for pos in range(pos0, pos0 + run_len):
                                q_pk = work_vmem[slot, c, pos, :half_rows, :]
                                s_tile = (
                                    x_s_vmem[:, :] if is_col_wire else x_s_vmem[c, pos]
                                )
                                work_vmem[slot, c, pos, :, :] = _unpack_wire(
                                    q_pk, s_tile
                                )
                    return
                for pos0, src0, run_len in load_runs[c]:
                    if run_len == n:
                        cp = pltpu.make_async_copy(
                            x_ref.at[:, row_sl, :],
                            work_vmem.at[slot, c],
                            sem,
                        )
                    elif run_len == 1:
                        cp = pltpu.make_async_copy(
                            x_ref.at[src0, row_sl, :],
                            work_vmem.at[slot, c, pos0],
                            sem,
                        )
                    else:
                        cp = pltpu.make_async_copy(
                            x_ref.at[pl.ds(src0, run_len), row_sl, :],
                            work_vmem.at[slot, c, pl.ds(pos0, run_len)],
                            sem,
                        )
                    if wait:
                        cp.wait()
                    else:
                        cp.start()

            def _start_load(
                slot: Any,
                mi: Any,
                _active: tuple[int, ...] = active,
                _offsets: tuple[int, ...] = offsets,
            ) -> None:
                for c, off in zip(_active, _offsets):
                    _copy_load_color(slot, mi, c, off, wait=False)

            def _load_sg_tile(src0: int, run_len: int, row_start: Any) -> jax.Array:
                assert sg_vmem is not None
                # sg_vmem is (m_loc // 128, n, 128) so axis 0 is align=1; avoid
                # E2003 on mb_rows=32/64 sub-128 slicing along axis 1.
                blk = sg_vmem[row_start // 128, :, :]  # (n, 128)
                src_blk = blk if run_len == n else blk[pl.ds(src0, run_len), :]
                if mb_rows == 64:
                    lo, hi = jnp.split(src_blk, 2, axis=-1)
                    pick_hi = ((row_start // 64) & 1) != 0
                    return jnp.where(pick_hi, hi, lo)
                if mb_rows == 32:
                    q0, q1, q2, q3 = jnp.split(src_blk, 4, axis=-1)
                    q = (row_start // 32) & 3
                    return jnp.where(
                        q == 0, q0, jnp.where(q == 1, q1, jnp.where(q == 2, q2, q3))
                    )
                if mb_rows == 16:
                    parts = jnp.split(src_blk, 8, axis=-1)
                    idx = (row_start // 16) & 7
                    res = parts[7]
                    for qi in range(6, -1, -1):
                        res = jnp.where(idx == qi, parts[qi], res)
                    return res
                if mb_rows % 128 == 0:
                    return (
                        sg_vmem[
                            pl.ds(row_start // 128, mb_rows // 128),
                            slice(None) if run_len == n else pl.ds(src0, run_len),
                            :,
                        ]
                        .transpose(1, 0, 2)
                        .reshape(run_len, mb_rows)
                    )
                raise ValueError(
                    f"RS3D shared_down sg_vmem unsupported mb_rows={mb_rows}"
                )

            def _shared_color_core(
                dst_buf: Any,
                dst_is_add: bool,
                mi: Any,
                c: int,
                off: int,
                *,
                h_start: int = 0,
                h_len: int | None = None,
            ) -> None:
                assert (
                    sa_vmem is not None and wd_vmem is not None and wds_vmem is not None
                )
                row_start = off + mi * mb_rows
                row_sl = pl.ds(row_start, mb_rows)
                wds_all = wds_vmem[...]
                h_tile = 256 if (mb_rows >= 64 or h % 512 != 0) else 512
                if use_shdn_stream:
                    assert shdn_sem is not None
                    assert sa_ref is not None and wd_ref is not None
                    n_wt = h // wd_stream_h
                    sa_cp = pltpu.make_async_copy(
                        sa_ref.at[:, row_sl, :],
                        sa_vmem,
                        shdn_sem.at[0],
                    )
                    sa_cp.start()
                    wd0_cp = pltpu.make_async_copy(
                        wd_ref.at[:, pl.ds(0, wd_stream_h)],
                        wd_vmem.at[0],
                        shdn_sem.at[1],
                    )
                    if weight_dma_prio > 0:
                        wd0_cp.start(priority=weight_dma_prio)
                    else:
                        wd0_cp.start()
                    sa_cp.wait()
                    for wti in range(n_wt):
                        wt_slot = wti & 1
                        nxt_slot = 1 - wt_slot
                        pltpu.make_async_copy(
                            wd_vmem.at[wt_slot],
                            wd_vmem.at[wt_slot],
                            shdn_sem.at[1 + wt_slot],
                        ).wait()
                        if wti + 1 < n_wt:
                            wd_next_cp = pltpu.make_async_copy(
                                wd_ref.at[
                                    :, pl.ds((wti + 1) * wd_stream_h, wd_stream_h)
                                ],
                                wd_vmem.at[nxt_slot],
                                shdn_sem.at[1 + nxt_slot],
                            )
                            if weight_dma_prio > 0:
                                wd_next_cp.start(priority=weight_dma_prio)
                            else:
                                wd_next_cp.start()
                        wt_base = wti * wd_stream_h
                        num_h_tiles = wd_stream_h // h_tile
                        for pos0, src0, run_len in load_runs[c]:
                            if run_len == n:
                                sa_tile = sa_vmem[:, :, :]
                            elif run_len == 1:
                                sa_tile = sa_vmem[src0 : src0 + 1, :, :]
                            else:
                                sa_tile = sa_vmem[pl.ds(src0, run_len), :, :]
                            sa_2d = sa_tile.reshape(run_len * mb_rows, i_pad)
                            if has_sg:
                                sg_tile = _load_sg_tile(src0, run_len, row_start)
                                sig_2d = jax.nn.sigmoid(sg_tile.astype(jnp.float32))
                            else:
                                sig_2d = None
                            target_r = 32 if h_tile == 512 else 64
                            r_blk = (
                                target_r
                                if (run_len * mb_rows) % target_r == 0
                                and (target_r >= mb_rows or mb_rows % target_r == 0)
                                else mb_rows
                            )
                            sg_chunk = min(64, r_blk, mb_rows)
                            if sig_2d is not None:
                                _r_i = jax.lax.broadcasted_iota(
                                    jnp.int32, (sg_chunk, sg_chunk), 0
                                )
                                _c_i = jax.lax.broadcasted_iota(
                                    jnp.int32, (sg_chunk, sg_chunk), 1
                                )
                                _sg_diag = _r_i == _c_i
                            else:
                                _sg_diag = None
                            for r0 in range(0, run_len * mb_rows, r_blk):
                                sa_r = sa_2d[r0 : r0 + r_blk, :]
                                mul_r: jax.Array | None = None
                                if wd_is_f8:
                                    sa_f32 = sa_r.astype(jnp.float32)
                                    row_max = jnp.max(
                                        jnp.abs(sa_f32), axis=-1, keepdims=True
                                    )
                                    sa_scale = jnp.maximum(
                                        row_max / jnp.float32(448.0),
                                        jnp.float32(1e-12),
                                    )
                                    lhs_r = jnp.clip(
                                        sa_f32 / sa_scale,
                                        jnp.float32(-448.0),
                                        jnp.float32(448.0),
                                    ).astype(jnp.float8_e4m3fn)
                                    mul_r = sa_scale
                                else:
                                    lhs_r = sa_r
                                p_idx0 = r0 // mb_rows
                                sub_r = r0 % mb_rows
                                n_r = r_blk // mb_rows
                                if sig_2d is not None:
                                    assert _sg_diag is not None
                                    sg_cols: list[jax.Array] = []
                                    if r_blk < mb_rows:
                                        for c0 in range(sub_r, sub_r + r_blk, sg_chunk):
                                            part = sig_2d[
                                                p_idx0 : p_idx0 + 1,
                                                c0 : c0 + sg_chunk,
                                            ]
                                            sg_cols.append(
                                                jnp.sum(
                                                    jnp.where(
                                                        _sg_diag,
                                                        part,
                                                        jnp.float32(0.0),
                                                    ),
                                                    axis=1,
                                                    keepdims=True,
                                                )
                                            )
                                    else:
                                        for rk in range(n_r):
                                            row_v = sig_2d[
                                                p_idx0 + rk : p_idx0 + rk + 1, :
                                            ]
                                            for c0 in range(0, mb_rows, sg_chunk):
                                                part = row_v[:, c0 : c0 + sg_chunk]
                                                sg_cols.append(
                                                    jnp.sum(
                                                        jnp.where(
                                                            _sg_diag,
                                                            part,
                                                            jnp.float32(0.0),
                                                        ),
                                                        axis=1,
                                                        keepdims=True,
                                                    )
                                                )
                                    sig_r = (
                                        sg_cols[0]
                                        if len(sg_cols) == 1
                                        else jnp.concatenate(sg_cols, axis=0)
                                    )
                                    mul_r = sig_r if mul_r is None else mul_r * sig_r
                                p_off = pos0 + p_idx0
                                for hi in range(num_h_tiles):
                                    lh_sl = pl.ds(hi * h_tile, h_tile)
                                    gh_sl = pl.ds(wt_base + hi * h_tile, h_tile)
                                    wd_h = wd_vmem[wt_slot, :, lh_sl]
                                    sh = jax.lax.dot_general(
                                        lhs_r,
                                        wd_h,
                                        (((1,), (0,)), ((), ())),
                                        preferred_element_type=jnp.float32,
                                    )
                                    if mul_r is not None:
                                        sh = sh * mul_r
                                    sh = sh * wds_all[:, gh_sl]
                                    sh_out = sh.astype(out_dtype)
                                    if r_blk < mb_rows:
                                        r_sl = pl.ds(sub_r, r_blk)
                                        if dst_is_add:
                                            dst_buf[p_off, r_sl, gh_sl] = (
                                                dst_buf[p_off, r_sl, gh_sl] + sh_out
                                            )
                                        else:
                                            dst_buf[p_off, r_sl, gh_sl] = sh_out
                                    elif n_r == 1:
                                        if dst_is_add:
                                            dst_buf[p_off, :, gh_sl] = (
                                                dst_buf[p_off, :, gh_sl] + sh_out
                                            )
                                        else:
                                            dst_buf[p_off, :, gh_sl] = sh_out
                                    else:
                                        w_sl = pl.ds(p_off, n_r)
                                        sh_3d = sh_out.reshape(n_r, mb_rows, h_tile)
                                        if dst_is_add:
                                            dst_buf[w_sl, :, gh_sl] = (
                                                dst_buf[w_sl, :, gh_sl] + sh_3d
                                            )
                                        else:
                                            dst_buf[w_sl, :, gh_sl] = sh_3d
                    return
                for pos0, src0, run_len in load_runs[c]:
                    if sa_pack_32:
                        # sa_vmem is (n, m_loc // 32, 32, i_pad) so axis 1 is
                        # align=1; avoids E2003 (dim 1 % 32) on mb_rows=16.
                        if run_len == n:
                            sa_blk = sa_vmem[:, row_start // 32, :, :]
                        elif run_len == 1:
                            sa_blk = sa_vmem[src0 : src0 + 1, row_start // 32, :, :]
                        else:
                            sa_blk = sa_vmem[
                                pl.ds(src0, run_len), row_start // 32, :, :
                            ]
                        lo, hi = jnp.split(sa_blk, 2, axis=1)
                        sa_tile = jnp.where(((row_start // 16) & 1) != 0, hi, lo)
                    elif run_len == n:
                        sa_tile = sa_vmem[:, row_sl, :]
                    elif run_len == 1:
                        sa_tile = sa_vmem[src0 : src0 + 1, row_sl, :]
                    else:
                        sa_tile = sa_vmem[pl.ds(src0, run_len), row_sl, :]
                    sa_2d = sa_tile.reshape(run_len * mb_rows, i_pad)
                    if has_sg:
                        sg_tile = _load_sg_tile(src0, run_len, row_start)
                        sig_2d = jax.nn.sigmoid(sg_tile.astype(jnp.float32))
                    else:
                        sig_2d = None
                    # Keep f32 accumulator <= 64 KiB VREG-resident (zero VMEM spill).
                    target_r = 32 if h_tile == 512 else 64
                    r_blk = (
                        target_r
                        if (run_len * mb_rows) % target_r == 0
                        and (target_r >= mb_rows or mb_rows % target_r == 0)
                        else mb_rows
                    )
                    num_h_tiles = (h if h_len is None else h_len) // h_tile
                    # Transpose 1D gate rows [1, chunk] -> [chunk, 1] via masked
                    # reduction instead of reshape(..., 1) (Mosaic rejects
                    # shape_cast changing minor lane dim mb_rows -> 1).
                    sg_chunk = min(64, r_blk, mb_rows)
                    if sig_2d is not None:
                        _r_i = jax.lax.broadcasted_iota(
                            jnp.int32, (sg_chunk, sg_chunk), 0
                        )
                        _c_i = jax.lax.broadcasted_iota(
                            jnp.int32, (sg_chunk, sg_chunk), 1
                        )
                        _sg_diag = _r_i == _c_i
                    else:
                        _sg_diag = None
                    for r0 in range(0, run_len * mb_rows, r_blk):
                        # Quantize per r_blk (<= 64 rows) instead of holding
                        # full (run_len * mb_rows, i_pad) f32 live across loops.
                        sa_r = sa_2d[r0 : r0 + r_blk, :]
                        mul_r: jax.Array | None = None
                        if wd_is_f8:
                            sa_f32 = sa_r.astype(jnp.float32)
                            row_max = jnp.max(jnp.abs(sa_f32), axis=-1, keepdims=True)
                            sa_scale = jnp.maximum(
                                row_max / jnp.float32(448.0), jnp.float32(1e-12)
                            )
                            lhs_r = jnp.clip(
                                sa_f32 / sa_scale,
                                jnp.float32(-448.0),
                                jnp.float32(448.0),
                            ).astype(jnp.float8_e4m3fn)
                            mul_r = sa_scale
                        else:
                            lhs_r = sa_r
                        p_idx0 = r0 // mb_rows
                        sub_r = r0 % mb_rows
                        n_r = r_blk // mb_rows
                        if sig_2d is not None:
                            assert _sg_diag is not None
                            sg_cols: list[jax.Array] = []
                            if r_blk < mb_rows:
                                for c0 in range(sub_r, sub_r + r_blk, sg_chunk):
                                    part = sig_2d[
                                        p_idx0 : p_idx0 + 1, c0 : c0 + sg_chunk
                                    ]
                                    sg_cols.append(
                                        jnp.sum(
                                            jnp.where(
                                                _sg_diag,
                                                part,
                                                jnp.float32(0.0),
                                            ),
                                            axis=1,
                                            keepdims=True,
                                        )
                                    )
                            else:
                                for rk in range(n_r):
                                    row_v = sig_2d[p_idx0 + rk : p_idx0 + rk + 1, :]
                                    for c0 in range(0, mb_rows, sg_chunk):
                                        part = row_v[:, c0 : c0 + sg_chunk]
                                        sg_cols.append(
                                            jnp.sum(
                                                jnp.where(
                                                    _sg_diag,
                                                    part,
                                                    jnp.float32(0.0),
                                                ),
                                                axis=1,
                                                keepdims=True,
                                            )
                                        )
                            sig_r = (
                                sg_cols[0]
                                if len(sg_cols) == 1
                                else jnp.concatenate(sg_cols, axis=0)
                            )
                            mul_r = sig_r if mul_r is None else mul_r * sig_r
                        p_off = pos0 + p_idx0
                        for hi in range(num_h_tiles):
                            src_h_off = h_start + hi * h_tile
                            h_sl = pl.ds(src_h_off, h_tile)
                            dst_h_sl = (
                                h_sl
                                if (dst_is_add or h_len is None or h_len == h)
                                else pl.ds(hi * h_tile, h_tile)
                            )
                            wd_h = wd_vmem[:, h_sl]
                            sh = jax.lax.dot_general(
                                lhs_r,
                                wd_h,
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            if mul_r is not None:
                                sh = sh * mul_r
                            sh = sh * wds_all[:, h_sl]
                            sh_out = sh.astype(out_dtype)
                            if r_blk < mb_rows:
                                r_sl = pl.ds(sub_r, r_blk)
                                if dst_is_add:
                                    dst_buf[p_off, r_sl, dst_h_sl] = (
                                        dst_buf[p_off, r_sl, dst_h_sl] + sh_out
                                    )
                                else:
                                    dst_buf[p_off, r_sl, dst_h_sl] = sh_out
                            elif n_r == 1:
                                if dst_is_add:
                                    dst_buf[p_off, :, dst_h_sl] = (
                                        dst_buf[p_off, :, dst_h_sl] + sh_out
                                    )
                                else:
                                    dst_buf[p_off, :, dst_h_sl] = sh_out
                            else:
                                w_sl = pl.ds(p_off, n_r)
                                sh_3d = sh_out.reshape(n_r, mb_rows, h_tile)
                                if dst_is_add:
                                    dst_buf[w_sl, :, dst_h_sl] = (
                                        dst_buf[w_sl, :, dst_h_sl] + sh_3d
                                    )
                                else:
                                    dst_buf[w_sl, :, dst_h_sl] = sh_3d

            def _add_shared_color(slot: Any, mi: Any, c: int, off: int) -> None:
                if not fuse_shared:
                    return
                _shared_color_core(work_vmem.at[slot, c], True, mi, c, off)

            def _overlap_shared_color_wait(
                slot: Any, mi: Any, c: int, off: int, wait_fn
            ) -> None:
                assert sh_tmp_vmem is not None
                if sh_tmp_h == h:
                    _shared_color_core(sh_tmp_vmem, False, mi, c, off)
                    wait_fn()
                    work_vmem[slot, c] = work_vmem[slot, c] + sh_tmp_vmem[...]
                    return
                _shared_color_core(
                    sh_tmp_vmem, False, mi, c, off, h_start=0, h_len=sh_tmp_h
                )
                wait_fn()
                hs0 = pl.ds(0, sh_tmp_h)
                work_vmem[slot, c, :, :, hs0] = (
                    work_vmem[slot, c, :, :, hs0] + sh_tmp_vmem[...]
                )
                for hs in range(sh_tmp_h, h, sh_tmp_h):
                    _shared_color_core(
                        sh_tmp_vmem,
                        False,
                        mi,
                        c,
                        off,
                        h_start=hs,
                        h_len=sh_tmp_h,
                    )
                    hsl = pl.ds(hs, sh_tmp_h)
                    work_vmem[slot, c, :, :, hsl] = (
                        work_vmem[slot, c, :, :, hsl] + sh_tmp_vmem[...]
                    )

            def _wait_load(
                slot: Any,
                mi: Any,
                _active: tuple[int, ...] = active,
                _offsets: tuple[int, ...] = offsets,
            ) -> None:
                if fuse_shared and use_sh_tmp:
                    # Overlap color 0's shared_down compute with ALL colors'
                    # in-flight routed_out HBM DMAs, then drain ALL colors'
                    # loads before modifying work_vmem (loc_load_sem[slot] is
                    # shared across colors when not use_per_color_load).
                    c0, off0 = _active[0], _offsets[0]

                    def _wait_all() -> None:
                        for c, off in zip(_active, _offsets):
                            _copy_load_color(slot, mi, c, off, wait=True)

                    _overlap_shared_color_wait(slot, mi, c0, off0, _wait_all)
                    for c, off in zip(_active[1:], _offsets[1:]):
                        _add_shared_color(slot, mi, c, off)
                    return
                for c, off in zip(_active, _offsets):
                    _copy_load_color(slot, mi, c, off, wait=True)
                if use_prequant_input:
                    assert x_s_vmem is not None
                    half_rows = mb_rows // 2
                    for c in _active:
                        for pos0, _, run_len in load_runs[c]:
                            for pos in range(pos0, pos0 + run_len):
                                q_pk = work_vmem[slot, c, pos, :half_rows, :]
                                s_tile = (
                                    x_s_vmem[:, :] if is_col_wire else x_s_vmem[c, pos]
                                )
                                work_vmem[slot, c, pos, :, :] = _unpack_wire(
                                    q_pk, s_tile
                                )
                if fuse_shared:
                    for c, off in zip(_active, _offsets):
                        _add_shared_color(slot, mi, c, off)

            def _start_store(
                slot: Any,
                mi: Any,
                _active: tuple[int, ...] = active,
                _offsets: tuple[int, ...] = offsets,
            ) -> None:
                for c, off in zip(_active, _offsets):
                    me_pos = pos_of_rank_ref[c, me]
                    pltpu.make_async_copy(
                        work_vmem.at[slot, c, me_pos],
                        out_vmem.at[pl.ds(off + mi * mb_rows, mb_rows), :],
                        loc_store_sem.at[slot],
                    ).start()

            def _wait_store(
                slot: Any,
                mi: Any,
                _active: tuple[int, ...] = active,
                _offsets: tuple[int, ...] = offsets,
            ) -> None:
                for c, off in zip(_active, _offsets):
                    me_pos = pos_of_rank_ref[c, me]
                    pltpu.make_async_copy(
                        work_vmem.at[slot, c, me_pos],
                        out_vmem.at[pl.ds(off + mi * mb_rows, mb_rows), :],
                        loc_store_sem.at[slot],
                    ).wait()

            if double_buf:
                _start_load(0, 0)

                def _run_wave_mb(
                    mi,
                    _,
                    _iters: int = iters,
                    _actions: tuple[tuple[str, Any], ...] = actions,
                    _active: tuple[int, ...] = active,
                ) -> None:
                    cur = mi & 1
                    other = 1 - cur
                    _wait_load(cur, mi)

                    @pl.when(mi > 0)
                    def _():
                        _wait_store(other, mi - 1)

                    @pl.when(mi + 1 < _iters)
                    def _():
                        _start_load(other, mi + 1)

                    for kind, op in _actions:
                        c = _active[op.color]
                        if kind == "start":
                            _start_op(cur, c, op)
                        else:
                            _drain_op(cur, c, op)

                    _start_store(cur, mi)
                    return None

                jax.lax.fori_loop(0, iters, _run_wave_mb, None)
                _wait_store((iters - 1) & 1, iters - 1)
            else:

                def _run_wave_mb_single(
                    mi,
                    _,
                    _active: tuple[int, ...] = active,
                    _offsets: tuple[int, ...] = offsets,
                    _actions: tuple[tuple[str, Any], ...] = actions,
                ) -> None:
                    _start_load(0, mi)
                    if use_per_color_load:
                        load_waited = [False] * len(_active)
                        for kind, op in _actions:
                            ci = op.color
                            c = _active[ci]
                            if kind == "start":
                                if not load_waited[ci]:
                                    if fuse_shared and use_sh_tmp:
                                        _overlap_shared_color_wait(
                                            0,
                                            mi,
                                            c,
                                            _offsets[ci],
                                            lambda _c=c,
                                            _o=_offsets[ci],
                                            _mi=mi: _copy_load_color(
                                                0, _mi, _c, _o, wait=True
                                            ),
                                        )
                                    else:
                                        _copy_load_color(
                                            0, mi, c, _offsets[ci], wait=True
                                        )
                                        _add_shared_color(0, mi, c, _offsets[ci])
                                    load_waited[ci] = True
                                _start_op(0, c, op)
                            else:
                                _drain_op(0, c, op)
                        assert all(load_waited)
                    else:
                        _wait_load(0, mi)
                        for kind, op in _actions:
                            c = _active[op.color]
                            if kind == "start":
                                _start_op(0, c, op)
                            else:
                                _drain_op(0, c, op)
                    _start_store(0, mi)
                    _wait_store(0, mi)
                    return None

                jax.lax.fori_loop(0, iters, _run_wave_mb_single, None)

        for ax in range(3):
            for d_idx in (0, 1):
                for buf in range(ring_depth):
                    pl.semaphore_wait(ack_sem.at[ax, d_idx, buf], 1)

        # Single contiguous whole-ref VMEM -> HBM store (no dynamic HBM slice
        # inside scf.for).
        fin_cp = pltpu.make_async_copy(out_vmem, out_ref, loc_store_sem.at[0])
        fin_cp.start()
        fin_cp.wait()

    in_specs = [pl.BlockSpec(memory_space=pltpu.HBM)]
    call_args: list[Any] = [
        jnp.asarray(coords_np),
        jnp.asarray(dev_at_np),
        jnp.asarray(pos_of_rank_np),
        x_3d,
    ]
    recv_rows = mb_rows // 2 if use_fp8_wire else mb_rows
    scratch_shapes: list[Any] = [
        pltpu.VMEM((num_bufs, num_colors, n, mb_rows, h), out_dtype),
        pltpu.VMEM((3, 2, ring_depth, max_group, recv_rows, wire_h), out_dtype),
        pltpu.VMEM((m_loc, h), out_dtype),
    ]
    if use_prequant_input:
        assert x_s_3d is not None
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(x_s_3d)
        scratch_shapes.append(
            pltpu.VMEM(
                (8, h) if is_col_wire else (num_colors, n, mb_rows, 128), out_dtype
            )
        )
    if fuse_shared:
        assert sa_3d is not None and wds_2d is not None and shared_w is not None
        in_specs.extend([pl.BlockSpec(memory_space=pltpu.HBM)] * (4 if has_sg else 3))
        call_args.extend([sa_3d, shared_w, wds_2d])
        scratch_shapes.extend(
            [
                pltpu.VMEM(
                    (n, mb_rows, i_pad)
                    if use_shdn_stream
                    else (
                        (n, m_loc // 32, 32, i_pad) if sa_pack_32 else (n, m_loc, i_pad)
                    ),
                    out_dtype,
                ),
                pltpu.VMEM(
                    (2, i_pad, wd_stream_h) if use_shdn_stream else (i_pad, h),
                    shared_w.dtype,
                ),
                pltpu.VMEM((1, h), jnp.float32),
            ]
        )
        if has_sg:
            assert sg_2d is not None
            call_args.append(sg_2d)
            scratch_shapes.append(pltpu.VMEM((m_loc // 128, n, 128), out_dtype))
        if use_sh_tmp:
            scratch_shapes.append(pltpu.VMEM((n, mb_rows, sh_tmp_h), out_dtype))
    if use_fp8_wire:
        scratch_shapes.append(
            pltpu.VMEM((3, 2, ring_depth, max_group, recv_rows, wire_h), out_dtype)
        )
        if use_sep_scale_dma:
            s_tail = (8, h) if is_col_wire else (max_group, mb_rows, 128)
            scratch_shapes.extend(
                [
                    pltpu.VMEM((3, 2, ring_depth, *s_tail), out_dtype),
                    pltpu.VMEM((3, 2, ring_depth, *s_tail), out_dtype),
                ]
            )
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.DMA((3, 2, ring_depth)),
            pltpu.SemaphoreType.DMA((3, 2, ring_depth)),
        ]
    )
    if use_sep_scale_dma:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((3, 2, ring_depth)),
                pltpu.SemaphoreType.DMA((3, 2, ring_depth)),
            ]
        )
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.REGULAR((3, 2, ring_depth)),
            pltpu.SemaphoreType.DMA(
                (num_bufs, num_colors) if use_per_color_load else (num_bufs,)
            ),
            pltpu.SemaphoreType.DMA((num_bufs,)),
            pltpu.SemaphoreType.REGULAR,
        ]
    )
    if use_shdn_stream:
        scratch_shapes.append(pltpu.SemaphoreType.DMA((3,)))

    if use_fp8_wire:
        pq_tag = "_pq" if use_prequant_input else ""
        sd_tag = "_sdma" if use_single_dma else ""
        kernel_name = (
            f"pallas_3d_rs_shdn_fp8_{effective_fp8_wire}{sd_tag}_n{n}"
            if fuse_shared
            else f"pallas_3d_rs_fp8_{effective_fp8_wire}{pq_tag}{sd_tag}_n{n}"
        )
    else:
        kernel_name = (
            f"pallas_3d_rs_shdn_stream_n{n}"
            if use_shdn_stream
            else (
                f"pallas_3d_rs_shdn_rt{sh_tmp_h}_n{n}"
                if (fuse_shared and use_sh_tmp and sh_tmp_h < h)
                else (
                    f"pallas_3d_rs_shdn_n{n}"
                    if fuse_shared
                    else f"pallas_3d_rs_bf16_n{n}"
                )
            )
        )

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m_loc, h), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            has_side_effects=True,
            skip_device_barrier=True,
            disable_semaphore_checks=disable_sem_checks,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=kernel_name,
    )(*call_args)
