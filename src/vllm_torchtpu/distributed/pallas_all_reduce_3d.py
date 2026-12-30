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
"""Single-kernel fused 3D open-line Pallas bf16 all-reduce (RS + direct AG).

Targets decode buckets ``M=128..512, H=8192`` (``2..8 MiB`` bf16) where stock
XLA 1D ``all-reduce`` takes ``80..91 us/op`` (``~91..105 GB/s``) on 16ch/32ch.
Because the entire ``[M, H]`` tensor fits comfortably in VMEM (``<= 8 MiB``),
one kernel with one entry double-barrier performs:
  1. Single HBM -> ``work_vmem`` load (``<= 8 MiB``).
  2. Inward 3-axis open-line reduce-scatter in ``work_vmem``.
  3. 1-hop neighbor ``ack_sem`` sync (no second global barrier).
  4. Outward 3-axis direct-VMEM all-gather into peer ``work_vmem`` (zero
     ``recv_vmem`` copies, exact inverse of step 2).
  5. Single ``work_vmem`` -> HBM store (``<= 8 MiB``).

Zero intermediate HBM round-trips, zero quantization error, exact bf16 output.
"""

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from vllm_torchtpu.distributed.pallas_all_gather_3d import AG3DPlan
from vllm_torchtpu.distributed.pallas_reduce_scatter_3d import (
    build_color_perm_tables,
    build_load_runs,
    build_rs3d_dispatch_plan,
    make_rs3d_plan,
)
from vllm_torchtpu.math_utils import largest_divisor

_COLLECTIVE_ID = 24
_VMEM_LIMIT_BYTES = 96 * 1024 * 1024
SUPPORTED_PALLAS_AR3D_SIZES = (8, 16, 32)
_AR_OP_CACHE: dict[tuple[Any, str], Any] = {}


def _disable_sem_checks() -> bool:
    from vllm_torchtpu import envs

    return envs.TPU_PALLAS_3D_DISABLE_SEM_CHECKS


def _build_ar3d_colors(
    extents: tuple[int, int, int],
    m_loc: int,
    base_orders: Sequence[tuple[int, int, int]],
    max_colors_override: int | None = None,
    balanced_32ch: bool = False,
) -> tuple[tuple[tuple[int, int, int], ...], int, tuple[tuple[int, int], ...]] | None:
    """Pick balanced ``(active_orders, mb_rows, row_splits)`` for small ``m_loc``."""
    if m_loc < 8 or m_loc % 8 != 0:
        return None
    # Prefer the longest axes first when fewer than len(base_orders) colors fit
    # (e.g. 32ch M=512 -> m_loc=16 -> 2 colors of 8 rows). Putting the length-2
    # axis in phase=1 (`(long0, short, long1), (long1, short, long0)`) lowers
    # peak RS link load from 3.75 -> 3.375 MiB (-10%) at the same 7 stages.
    max_colors = min(len(base_orders), m_loc // 8)
    if max_colors_override is not None:
        max_colors = max(1, min(max_colors, max_colors_override))
    if max_colors == 2 and sorted(extents) == [2, 4, 4]:
        long_axes = [d for d in range(3) if extents[d] == 4]
        short_ax = [d for d in range(3) if extents[d] == 2][0]
        if balanced_32ch:
            orders: tuple[tuple[int, int, int], ...] = (
                (long_axes[0], short_ax, long_axes[1]),
                (long_axes[1], short_ax, long_axes[0]),
            )
        else:
            orders = (
                (long_axes[0], long_axes[1], short_ax),
                (long_axes[1], long_axes[0], short_ax),
            )
    elif max_colors == 1:
        orders = (base_orders[0],)
    else:
        orders = tuple(base_orders[:max_colors])

    # Split m_loc evenly in multiples of 8 sublanes.
    if m_loc % (len(orders) * 8) == 0:
        mb_rows = m_loc // len(orders)
        splits = tuple((c * mb_rows, mb_rows) for c in range(len(orders)))
        return orders, mb_rows, splits
    # Fallback: largest power-of-2 color count <= max_colors dividing m_loc // 8.
    k = 1
    while k * 2 <= max_colors and m_loc % (k * 2 * 8) == 0:
        k *= 2
    orders = orders[:k]
    mb_rows = m_loc // k
    splits = tuple((c * mb_rows, mb_rows) for c in range(k))
    return orders, mb_rows, splits


def _build_ag_stages(
    extents: tuple[int, int, int],
    orders: Sequence[tuple[int, int, int]],
    max_group: int,
) -> tuple[tuple[tuple[int, int, int, int, int, int], ...], ...]:
    """Build exact inverse AG stages ordered ``(phase=2->1->0, dist=1..ext-1)``.

    Each entry is ``(color, phase, axis, dist, g_off, g_size)``.
    """
    stages: list[tuple[tuple[int, int, int, int, int, int], ...]] = []
    max_ext = max(extents)
    for phase in (2, 1, 0):
        for dist in range(1, max_ext):
            wave: list[tuple[int, int, int, int, int, int]] = []
            for c, order in enumerate(orders):
                d = order[phase]
                ext = extents[d]
                if dist >= ext:
                    continue
                if phase == 0:
                    span = extents[order[1]] * extents[order[2]]
                elif phase == 1:
                    span = extents[order[2]]
                else:
                    span = 1
                g = min(max_group, span)
                for g_off in range(0, span, g):
                    g_size = min(g, span - g_off)
                    wave.append((c, phase, d, dist, g_off, g_size))
            if wave:
                stages.append(tuple(wave))
    return tuple(stages)


def pallas_3d_all_reduce_jax(
    x: jax.Array,
    axis_name: str,
    plan: AG3DPlan,
    *,
    barrier: bool = True,
    interpret: Any = False,
    ring_depth: int = 2,
    max_group: int = 8,
    barrier_free_ag: bool = True,
    max_colors: int | None = 2,
    dispatch_mode: str = "eft",
    entry_sync: str = "neighbor_bsem",
    balanced_32ch: bool = False,
) -> jax.Array:
    """Single-kernel fused 3D open-line bf16 all-reduce on ``[M, H]``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if entry_sync not in ("double_barrier", "neighbor_bsem", "native"):
        raise ValueError(
            f"Unsupported entry_sync={entry_sync!r}; "
            "expected 'double_barrier', 'neighbor_bsem', or 'native'."
        )

    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    total_m, h = x.shape
    n = plan.num_devices
    if total_m % n != 0 or h % 128 != 0:
        return jax.lax.psum(x, axis_name=axis_name)
    m_loc = total_m // n
    extents = plan.extents
    sel = _build_ar3d_colors(
        extents,
        m_loc,
        plan.orders,
        max_colors_override=max_colors,
        balanced_32ch=balanced_32ch,
    )
    if sel is None:
        return jax.lax.psum(x, axis_name=axis_name)
    active_orders, mb_rows, splits = sel
    num_colors = len(active_orders)
    out_dtype = x.dtype

    # Keep ring_depth >= 2 and ensure total VMEM fits comfortably under 96 MiB.
    use_x_vmem = num_colors > 1
    x_mib = total_m * h * out_dtype.itemsize / (1024**2) if use_x_vmem else 0.0
    rd = max(2, ring_depth)
    mg = max(1, min(max_group, max(extents) ** 2))
    while mg > 1:
        work_mib = num_colors * n * mb_rows * h * out_dtype.itemsize / (1024**2)
        recv_mib = 3 * 2 * rd * mg * mb_rows * h * out_dtype.itemsize / (1024**2)
        if work_mib + recv_mib + x_mib <= 88.0:
            break
        mg //= 2
    work_mib = num_colors * n * mb_rows * h * out_dtype.itemsize / (1024**2)
    recv_mib = 3 * 2 * rd * mg * mb_rows * h * out_dtype.itemsize / (1024**2)
    if work_mib + recv_mib + x_mib > 94.0:
        return jax.lax.psum(x, axis_name=axis_name)
    h_cap = 1024 if mb_rows >= 32 else 2048
    h_tile = 128 * largest_divisor(h // 128, h_cap // 128)

    rank_of_pos_np, _ = build_color_perm_tables(plan, active_orders)
    load_runs = tuple(build_load_runs(rank_of_pos_np[c]) for c in range(num_colors))
    rs_actions = build_rs3d_dispatch_plan(
        extents, active_orders, ring_depth=rd, max_group=mg, dispatch_mode=dispatch_mode
    )
    ag_stages = _build_ag_stages(extents, active_orders, max_group=mg)
    tot_ag_ops = sum(len(s) for s in ag_stages)
    if barrier_free_ag:
        ag_rd = rd
    else:
        # Give every AG micro-op on a given (axis, dir) inside one stage a unique
        # DMA semaphore slot so concurrent sends never alias ici_send/ici_recv.
        ag_rd = max(
            rd,
            *(
                max((sum(1 for x in s if x[2] == ax) for s in ag_stages), default=1)
                for ax in range(3)
            ),
        )
    coords_np = np.asarray(plan.coords_table, dtype=np.int32)
    dev_at_np = np.asarray(plan.dev_at, dtype=np.int32)
    x_3d = x.reshape(n, m_loc, h)

    def _kernel(
        coords_ref,
        dev_at_ref,
        x_ref,
        out_ref,
        work_vmem,
        recv_vmem,
        *scratch_rest,
    ) -> None:
        it = iter(scratch_rest)
        x_vmem = next(it) if use_x_vmem else None
        ici_send = next(it)
        ici_recv = next(it)
        ag_send_sem = next(it) if barrier_free_ag else None
        ag_recv_sem = next(it) if barrier_free_ag else None
        ack_sem = next(it)
        ag_sync_sem = next(it)
        loc_sem = next(it)
        second_barrier = next(it)
        me = jax.lax.axis_index(axis_name)
        my_coord = (coords_ref[me, 0], coords_ref[me, 1], coords_ref[me, 2])

        def _dev_of(c: Sequence[Any]):
            return dev_at_ref[c[0], c[1], c[2]]

        def _pos_start(order: tuple[int, int, int], phase: int, t_d: Any, g_off: int):
            o0, o1, o2 = order
            e1 = extents[o1]
            e2 = extents[o2]
            if phase == 0:
                return t_d * (e1 * e2) + g_off
            if phase == 1:
                return my_coord[o0] * (e1 * e2) + t_d * e2 + g_off
            return my_coord[o0] * (e1 * e2) + my_coord[o1] * e2 + t_d

        # 1. Start HBM -> VMEM load overlapped with the entry double-barrier.
        # For num_colors > 1, issue one whole-ref contiguous HBM -> x_vmem DMA
        # (avoiding non-zero sublane HBM slice offsets that trigger TPU
        # BoundsCheck 2 on bf16 (8,128)(2,1) layout) and permute inside VMEM.
        if use_x_vmem:
            assert x_vmem is not None
            pltpu.make_async_copy(x_ref, x_vmem, loc_sem).start()
        else:
            for c in range(num_colors):
                off, _ = splits[c]
                row_sl = pl.ds(off, mb_rows)
                for pos0, src0, run_len in load_runs[c]:
                    if run_len == n:
                        pltpu.make_async_copy(
                            x_ref.at[:, row_sl, :],
                            work_vmem.at[c],
                            loc_sem,
                        ).start()
                    elif run_len == 1:
                        pltpu.make_async_copy(
                            x_ref.at[src0, row_sl, :],
                            work_vmem.at[c, pos0],
                            loc_sem,
                        ).start()
                    else:
                        pltpu.make_async_copy(
                            x_ref.at[pl.ds(src0, run_len), row_sl, :],
                            work_vmem.at[c, pl.ds(pos0, run_len)],
                            loc_sem,
                        ).start()

        def _do_neighbor_sync(sem_ref: Any) -> None:
            # 1-hop neighbor sync (~1 us) pairs signal slot (1 - d_idx) with
            # wait slot d_idx across every physical torus link. Signal all axes
            # before waiting so the 3 axes overlap.
            for ax in range(3):
                ext = extents[ax]
                if ext <= 1:
                    continue
                for d_idx, direction in ((0, 1), (1, -1)):
                    has_peer = (
                        my_coord[ax] < ext - 1 if direction == 1 else my_coord[ax] > 0
                    )

                    @pl.when(has_peer)
                    def _(ax=ax, d_idx=d_idx, direction=direction, sem_ref=sem_ref):
                        peer_coord = list(my_coord)
                        peer_coord[ax] = my_coord[ax] + direction
                        pl.semaphore_signal(
                            sem_ref.at[ax, 1 - d_idx],
                            inc=1,
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )

            for ax in range(3):
                ext = extents[ax]
                if ext <= 1:
                    continue
                for d_idx, direction in ((0, 1), (1, -1)):
                    has_peer = (
                        my_coord[ax] < ext - 1 if direction == 1 else my_coord[ax] > 0
                    )

                    @pl.when(has_peer)
                    def _(ax=ax, d_idx=d_idx, sem_ref=sem_ref):
                        pl.semaphore_wait(sem_ref.at[ax, d_idx], 1)

        if barrier and entry_sync == "double_barrier":
            bsem = pltpu.get_barrier_semaphore()
            for peer in range(n):
                pl.semaphore_signal(
                    bsem, inc=1, device_id=(peer,), device_id_type=pl.DeviceIdType.MESH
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
        elif barrier and entry_sync == "neighbor_bsem":
            # 1-hop bsem + 1-hop second_barrier: <= 5 signals/chip (O(1) in N),
            # keeps collective_id valid, and blocks call t signals from leaking
            # into call t-1's bsem wait on consecutive skip_device_barrier=True calls.
            bsem = pltpu.get_barrier_semaphore()
            deg = jnp.int32(0)
            for ax in range(3):
                ext = extents[ax]
                if ext <= 1:
                    continue
                deg = (
                    deg
                    + (my_coord[ax] > 0).astype(jnp.int32)
                    + (my_coord[ax] < ext - 1).astype(jnp.int32)
                )
            for ax in range(3):
                ext = extents[ax]
                if ext <= 1:
                    continue
                for direction in (1, -1):
                    has_peer = (
                        my_coord[ax] < ext - 1 if direction == 1 else my_coord[ax] > 0
                    )

                    @pl.when(has_peer)
                    def _(ax=ax, direction=direction):
                        peer_coord = list(my_coord)
                        peer_coord[ax] = my_coord[ax] + direction
                        pl.semaphore_signal(
                            bsem,
                            inc=1,
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )

            pl.semaphore_wait(bsem, deg)
            for ax in range(3):
                ext = extents[ax]
                if ext <= 1:
                    continue
                for direction in (1, -1):
                    has_peer = (
                        my_coord[ax] < ext - 1 if direction == 1 else my_coord[ax] > 0
                    )

                    @pl.when(has_peer)
                    def _(ax=ax, direction=direction):
                        peer_coord = list(my_coord)
                        peer_coord[ax] = my_coord[ax] + direction
                        pl.semaphore_signal(
                            second_barrier,
                            inc=1,
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )

            pl.semaphore_wait(second_barrier, deg)

        # Wait all HBM -> VMEM loads.
        if use_x_vmem:
            assert x_vmem is not None
            pltpu.make_async_copy(x_ref, x_vmem, loc_sem).wait()
            num_h_tiles = h // h_tile

            def _scatter_h(hi, _):
                h_sl = pl.ds(hi * h_tile, h_tile)
                for c in range(num_colors):
                    off, _ = splits[c]
                    row_sl = pl.ds(off, mb_rows)
                    for pos in range(n):
                        src = int(rank_of_pos_np[c, pos])
                        work_vmem[c, pos, :, h_sl] = x_vmem[src, row_sl, h_sl]
                return None

            jax.lax.fori_loop(0, num_h_tiles, _scatter_h, None)
        else:
            for c in range(num_colors):
                off, _ = splits[c]
                row_sl = pl.ds(off, mb_rows)
                for pos0, src0, run_len in load_runs[c]:
                    if run_len == n:
                        pltpu.make_async_copy(
                            x_ref.at[:, row_sl, :], work_vmem.at[c], loc_sem
                        ).wait()
                    elif run_len == 1:
                        pltpu.make_async_copy(
                            x_ref.at[src0, row_sl, :], work_vmem.at[c, pos0], loc_sem
                        ).wait()
                    else:
                        pltpu.make_async_copy(
                            x_ref.at[pl.ds(src0, run_len), row_sl, :],
                            work_vmem.at[c, pl.ds(pos0, run_len)],
                            loc_sem,
                        ).wait()

        for ax in range(3):
            for d_idx in (0, 1):
                for buf in range(rd):
                    pl.semaphore_signal(ack_sem.at[ax, d_idx, buf], inc=1)

        # 2. Inward 3-axis open-line RS phase.
        for kind, op in rs_actions:
            c = op.color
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
                if kind == "start":

                    @pl.when(can_send)
                    def _(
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
                        pos0 = _pos_start(order, phase, send_t, g_off)
                        pltpu.make_async_remote_copy(
                            work_vmem.at[c, pl.ds(pos0, g_size)],
                            recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            ici_send.at[d, d_idx, buf],
                            ici_recv.at[d, d_idx, buf],
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).start()
                else:

                    @pl.when(can_send)
                    def _(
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
                        pos0 = _pos_start(order, phase, send_t, g_off)
                        pltpu.make_async_remote_copy(
                            work_vmem.at[c, pl.ds(pos0, g_size)],
                            recv_vmem.at[d, d_idx, buf, pl.ds(0, g_size)],
                            ici_send.at[d, d_idx, buf],
                            ici_recv.at[d, d_idx, buf],
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).wait_send()

                    @pl.when(can_recv)
                    def _(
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
                        work_vmem[c, w_sl] = work_vmem[c, w_sl] + r_sl[...]
                        sender_coord = list(my_coord)
                        sender_coord[d] = my_coord[d] - direction
                        pl.semaphore_signal(
                            ack_sem.at[d, d_idx, buf],
                            inc=1,
                            device_id=(_dev_of(sender_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        )

        for ax in range(3):
            for d_idx in (0, 1):
                for buf in range(rd):
                    pl.semaphore_wait(ack_sem.at[ax, d_idx, buf], 1)

        def _neighbor_sync() -> None:
            _do_neighbor_sync(ag_sync_sem)

        # 3. 1-hop neighbor sync before AG writes directly into peer work_vmem.
        _neighbor_sync()

        # 4. Outward 3-axis direct-VMEM AG phase (exact inverse of RS).
        if barrier_free_ag:
            assert ag_send_sem is not None and ag_recv_sem is not None
            # Every AG destination slot in work_vmem is write-once across all
            # stages (proven disjoint across phases 2->1->0 and directions), and
            # every op gets its own unique DMA send/recv semaphore slot. Hence
            # zero inter-stage neighbor syncs and deferred wait_send() at end!
            ag_flat: list[tuple[int, int, int, int, int, int, int]] = []
            op_id = 0
            for stage in ag_stages:
                stage_ops: list[tuple[int, int, int, int, int, int, int]] = []
                for entry in stage:
                    rec = (op_id, *entry)
                    stage_ops.append(rec)
                    ag_flat.append(rec)
                    op_id += 1
                for oid, c, phase, d, dist, g_off, g_size in stage_ops:
                    ext = extents[d]
                    order = active_orders[c]
                    for d_idx, ag_dir in ((0, -1), (1, 1)):
                        slot = oid * 2 + d_idx
                        if ag_dir == -1:
                            can_send = (my_coord[d] > 0) & (
                                my_coord[d] - 1 + dist < ext
                            )
                            send_t = my_coord[d] - 1 + dist
                        else:
                            can_send = (my_coord[d] < ext - 1) & (
                                my_coord[d] + 1 - dist >= 0
                            )
                            send_t = my_coord[d] + 1 - dist

                        @pl.when(can_send)
                        def _(
                            c=c,
                            d=d,
                            slot=slot,
                            ag_dir=ag_dir,
                            send_t=send_t,
                            order=order,
                            phase=phase,
                            g_off=g_off,
                            g_size=g_size,
                        ):
                            peer_coord = list(my_coord)
                            peer_coord[d] = my_coord[d] + ag_dir
                            pos0 = _pos_start(order, phase, send_t, g_off)
                            pltpu.make_async_remote_copy(
                                work_vmem.at[c, pl.ds(pos0, g_size)],
                                work_vmem.at[c, pl.ds(pos0, g_size)],
                                ag_send_sem.at[slot],
                                ag_recv_sem.at[slot],
                                device_id=(_dev_of(peer_coord),),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()

                for oid, c, phase, d, dist, g_off, g_size in stage_ops:
                    ext = extents[d]
                    order = active_orders[c]
                    for d_idx, ag_dir in ((0, -1), (1, 1)):
                        slot = oid * 2 + d_idx
                        if ag_dir == -1:
                            can_recv = (my_coord[d] < ext - 1) & (
                                my_coord[d] + dist < ext
                            )
                            recv_t = my_coord[d] + dist
                        else:
                            can_recv = (my_coord[d] > 0) & (my_coord[d] - dist >= 0)
                            recv_t = my_coord[d] - dist

                        @pl.when(can_recv)
                        def _(
                            c=c,
                            slot=slot,
                            recv_t=recv_t,
                            order=order,
                            phase=phase,
                            g_off=g_off,
                            g_size=g_size,
                        ):
                            pos0 = _pos_start(order, phase, recv_t, g_off)
                            w_sl = work_vmem.at[c, pl.ds(pos0, g_size)]
                            pltpu.make_async_copy(
                                w_sl, w_sl, ag_recv_sem.at[slot]
                            ).wait_recv()

            for oid, c, phase, d, dist, g_off, g_size in ag_flat:
                ext = extents[d]
                order = active_orders[c]
                for d_idx, ag_dir in ((0, -1), (1, 1)):
                    slot = oid * 2 + d_idx
                    if ag_dir == -1:
                        can_send = (my_coord[d] > 0) & (my_coord[d] - 1 + dist < ext)
                        send_t = my_coord[d] - 1 + dist
                    else:
                        can_send = (my_coord[d] < ext - 1) & (
                            my_coord[d] + 1 - dist >= 0
                        )
                        send_t = my_coord[d] + 1 - dist

                    @pl.when(can_send)
                    def _(
                        c=c,
                        d=d,
                        slot=slot,
                        ag_dir=ag_dir,
                        send_t=send_t,
                        order=order,
                        phase=phase,
                        g_off=g_off,
                        g_size=g_size,
                    ):
                        peer_coord = list(my_coord)
                        peer_coord[d] = my_coord[d] + ag_dir
                        pos0 = _pos_start(order, phase, send_t, g_off)
                        pltpu.make_async_remote_copy(
                            work_vmem.at[c, pl.ds(pos0, g_size)],
                            work_vmem.at[c, pl.ds(pos0, g_size)],
                            ag_send_sem.at[slot],
                            ag_recv_sem.at[slot],
                            device_id=(_dev_of(peer_coord),),
                            device_id_type=pl.DeviceIdType.MESH,
                        ).wait_send()
        else:
            for stage_idx, stage in enumerate(ag_stages):
                # Pre-issue all sends in this (phase, dist) stage with unique
                # per-(axis, dir) semaphore slots.
                ax_seq = [0, 0, 0]
                for c, phase, d, dist, g_off, g_size in stage:
                    ext = extents[d]
                    order = active_orders[c]
                    buf = ax_seq[d]
                    ax_seq[d] += 1
                    for d_idx, ag_dir in ((0, -1), (1, 1)):
                        if ag_dir == -1:
                            # Inverse of RS direction=+1
                            can_send = (my_coord[d] > 0) & (
                                my_coord[d] - 1 + dist < ext
                            )
                            send_t = my_coord[d] - 1 + dist
                        else:
                            # Inverse of RS direction=-1
                            can_send = (my_coord[d] < ext - 1) & (
                                my_coord[d] + 1 - dist >= 0
                            )
                            send_t = my_coord[d] + 1 - dist

                        @pl.when(can_send)
                        def _(
                            c=c,
                            d=d,
                            d_idx=d_idx,
                            buf=buf,
                            ag_dir=ag_dir,
                            send_t=send_t,
                            order=order,
                            phase=phase,
                            g_off=g_off,
                            g_size=g_size,
                        ):
                            peer_coord = list(my_coord)
                            peer_coord[d] = my_coord[d] + ag_dir
                            pos0 = _pos_start(order, phase, send_t, g_off)
                            pltpu.make_async_remote_copy(
                                work_vmem.at[c, pl.ds(pos0, g_size)],
                                work_vmem.at[c, pl.ds(pos0, g_size)],
                                ici_send.at[d, d_idx, buf],
                                ici_recv.at[d, d_idx, buf],
                                device_id=(_dev_of(peer_coord),),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).start()

                # Wait sends and recvs for this stage.
                ax_seq = [0, 0, 0]
                for c, phase, d, dist, g_off, g_size in stage:
                    ext = extents[d]
                    order = active_orders[c]
                    buf = ax_seq[d]
                    ax_seq[d] += 1
                    for d_idx, ag_dir in ((0, -1), (1, 1)):
                        if ag_dir == -1:
                            can_send = (my_coord[d] > 0) & (
                                my_coord[d] - 1 + dist < ext
                            )
                            send_t = my_coord[d] - 1 + dist
                            can_recv = (my_coord[d] < ext - 1) & (
                                my_coord[d] + dist < ext
                            )
                            recv_t = my_coord[d] + dist
                        else:
                            can_send = (my_coord[d] < ext - 1) & (
                                my_coord[d] + 1 - dist >= 0
                            )
                            send_t = my_coord[d] + 1 - dist
                            can_recv = (my_coord[d] > 0) & (my_coord[d] - dist >= 0)
                            recv_t = my_coord[d] - dist

                        @pl.when(can_send)
                        def _(
                            c=c,
                            d=d,
                            d_idx=d_idx,
                            buf=buf,
                            ag_dir=ag_dir,
                            send_t=send_t,
                            order=order,
                            phase=phase,
                            g_off=g_off,
                            g_size=g_size,
                        ):
                            peer_coord = list(my_coord)
                            peer_coord[d] = my_coord[d] + ag_dir
                            pos0 = _pos_start(order, phase, send_t, g_off)
                            pltpu.make_async_remote_copy(
                                work_vmem.at[c, pl.ds(pos0, g_size)],
                                work_vmem.at[c, pl.ds(pos0, g_size)],
                                ici_send.at[d, d_idx, buf],
                                ici_recv.at[d, d_idx, buf],
                                device_id=(_dev_of(peer_coord),),
                                device_id_type=pl.DeviceIdType.MESH,
                            ).wait_send()

                        @pl.when(can_recv)
                        def _(
                            c=c,
                            d=d,
                            d_idx=d_idx,
                            buf=buf,
                            recv_t=recv_t,
                            order=order,
                            phase=phase,
                            g_off=g_off,
                            g_size=g_size,
                        ):
                            pos0 = _pos_start(order, phase, recv_t, g_off)
                            w_sl = work_vmem.at[c, pl.ds(pos0, g_size)]
                            pltpu.make_async_copy(
                                w_sl, w_sl, ici_recv.at[d, d_idx, buf]
                            ).wait_recv()

                # Ensure every neighbor finished reading its stage before next stage
                # overwrites peer work_vmem slots. Final stage only feeds local store.
                if stage_idx + 1 < len(ag_stages):
                    _neighbor_sync()

        # 5. Store reduced work_vmem -> out_ref (exact reverse of step 1).
        if use_x_vmem:
            assert x_vmem is not None
            num_h_tiles = h // h_tile

            def _gather_h(hi, _):
                h_sl = pl.ds(hi * h_tile, h_tile)
                for c in range(num_colors):
                    off, _ = splits[c]
                    row_sl = pl.ds(off, mb_rows)
                    for pos in range(n):
                        src = int(rank_of_pos_np[c, pos])
                        x_vmem[src, row_sl, h_sl] = work_vmem[c, pos, :, h_sl]
                return None

            jax.lax.fori_loop(0, num_h_tiles, _gather_h, None)
            fin_cp = pltpu.make_async_copy(x_vmem, out_ref, loc_sem)
            fin_cp.start()
            fin_cp.wait()
        else:
            for c in range(num_colors):
                off, _ = splits[c]
                row_sl = pl.ds(off, mb_rows)
                for pos0, src0, run_len in load_runs[c]:
                    if run_len == n:
                        pltpu.make_async_copy(
                            work_vmem.at[c], out_ref.at[:, row_sl, :], loc_sem
                        ).start()
                    elif run_len == 1:
                        pltpu.make_async_copy(
                            work_vmem.at[c, pos0],
                            out_ref.at[src0, row_sl, :],
                            loc_sem,
                        ).start()
                    else:
                        pltpu.make_async_copy(
                            work_vmem.at[c, pl.ds(pos0, run_len)],
                            out_ref.at[pl.ds(src0, run_len), row_sl, :],
                            loc_sem,
                        ).start()

            for c in range(num_colors):
                off, _ = splits[c]
                row_sl = pl.ds(off, mb_rows)
                for pos0, src0, run_len in load_runs[c]:
                    if run_len == n:
                        pltpu.make_async_copy(
                            work_vmem.at[c], out_ref.at[:, row_sl, :], loc_sem
                        ).wait()
                    elif run_len == 1:
                        pltpu.make_async_copy(
                            work_vmem.at[c, pos0],
                            out_ref.at[src0, row_sl, :],
                            loc_sem,
                        ).wait()
                    else:
                        pltpu.make_async_copy(
                            work_vmem.at[c, pl.ds(pos0, run_len)],
                            out_ref.at[pl.ds(src0, run_len), row_sl, :],
                            loc_sem,
                        ).wait()

    scratch_shapes: list[Any] = [
        pltpu.VMEM((num_colors, n, mb_rows, h), out_dtype),
        pltpu.VMEM((3, 2, rd, mg, mb_rows, h), out_dtype),
    ]
    if use_x_vmem:
        scratch_shapes.append(pltpu.VMEM((n, m_loc, h), out_dtype))
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.DMA((3, 2, ag_rd)),
            pltpu.SemaphoreType.DMA((3, 2, ag_rd)),
        ]
    )
    if barrier_free_ag:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((tot_ag_ops * 2,)),
                pltpu.SemaphoreType.DMA((tot_ag_ops * 2,)),
            ]
        )
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.REGULAR((3, 2, rd)),
            pltpu.SemaphoreType.REGULAR((3, 2)),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.REGULAR,
        ]
    )

    out_3d = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((n, m_loc, h), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=(
                _COLLECTIVE_ID
                if entry_sync in ("double_barrier", "neighbor_bsem")
                else None
            ),
            has_side_effects=True,
            skip_device_barrier=(entry_sync != "native"),
            disable_semaphore_checks=_disable_sem_checks(),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name=f"pallas_3d_ar_bf16_n{n}",
    )(jnp.asarray(coords_np), jnp.asarray(dev_at_np), x_3d)
    return out_3d.reshape(total_m, h)


def build_pallas_3d_all_reduce_op(mesh: Any, axis_name: str) -> Any | None:
    """Build (and cache) a ``pallas.jax_op`` wrapping fused 3D bf16 all-reduce."""
    import logging

    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.distributed.pallas_all_gather_3d import (
        resolve_mesh_device_coords,
    )

    logger = logging.getLogger(__name__)
    n = None if mesh is None else mesh.shape.get(axis_name)
    if n not in SUPPORTED_PALLAS_AR3D_SIZES:
        return None
    raw = getattr(mesh, "devices", ())
    raw_devices = list(raw.flat) if hasattr(raw, "flat") else list(raw)
    if len(raw_devices) != n:
        return None
    coords, coords_src = resolve_mesh_device_coords(raw_devices)
    plan, reason = make_rs3d_plan(coords or [None] * n)
    logger.info(
        "pallas_3d_ar_bf16 plan | n=%d | coords_src=%s | summary=%s | coords=%s",
        n,
        coords_src,
        reason,
        coords,
    )
    if plan is None:
        logger.warning(
            "pallas_3d_ar_bf16 topology check failed (%s); falling back to stock AR.",
            reason,
        )
        return None
    key = (mesh, axis_name)
    cached = _AR_OP_CACHE.get(key)
    if cached is not None:
        return cached
    from torch.tpu import pallas

    spec = P(None, None)

    def sharded_fn(x: jax.Array) -> jax.Array:
        return pallas_3d_all_reduce_jax(
            x,
            axis_name,
            plan,
            ring_depth=2,
            max_group=8,
            barrier_free_ag=True,
            max_colors=2,
            dispatch_mode="eft",
            entry_sync="neighbor_bsem",
            balanced_32ch=False,
        )

    sharded_ar = jax.shard_map(
        sharded_fn,
        mesh=mesh,
        in_specs=(spec,),
        out_specs=spec,
        check_vma=False,
    )

    def fn(x: jax.Array) -> jax.Array:
        return sharded_ar(x)

    op = pallas.jax_op(
        f"pallas::pallas_3d_ar_bf16_tp{n}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda x: x.new_empty(x.shape))
    _AR_OP_CACHE[key] = op
    return op
