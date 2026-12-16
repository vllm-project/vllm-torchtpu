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
"""Row-streaming hierarchical reduce-scatter over 16 devices (tpu7x 2x2x2).

Streams row tiles through VMEM in a 4-slot software pipeline overlapping
intra-chip phase 1 (HBM load + D2D), all three 3D-hypercube inter-chip steps
(s0, s1, s2), and HBM output stores simultaneously:

- Grid step r finishes s2 + starts store of block r-3, issues phase 1 of block
  r+1, finishes phase 1 and issues s0 of block r, finishes s0 and issues s1 of
  block r-1, and finishes s1 and issues s2 of block r-2.
- Each block's hidden dimension is split natively inside VMEM into three
  128-lane-aligned column strips (e.g. H=8192 -> (2816, 2688, 2688) =
  (22, 21, 21) * 128), taking the three hypercube axes in cyclic orders
  (0,1,2), (1,2,0), (2,0,1). This keeps all 3 ICI axes active on every step
  with ZERO external padding/slicing HBM copy.
- Supports arbitrary chip-paired mesh permutations (e.g. DCP=2 Gray-code
  rank-ordered meshes) via `mesh_to_phys_chip`, keeping every remote DMA
  strictly 1-hop over physical ICI.
"""

import functools
import math
import os

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fp8_wire
from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
    _lookup_int,
    normalize_mesh_to_phys_chip,
)

_NUM_DEVICES = 16
_NUM_CHIPS = 8
_NUM_DIMS = 3
_SLOTS = 4
_LANE_ALIGN = 128
_SUBLANE_ALIGN = 8
_MAX_SUB_TILE = 16
_CANDIDATE_BLOCK_ROWS = (16, 32, 8)
_CANDIDATE_BLOCK_ROWS_NARROW = (32, 16, 8)
_CANDIDATE_BLOCK_ROWS_V3 = (32, 16, 8)
_CANDIDATE_BLOCK_ROWS_V3_NARROW = (64, 32, 16, 8)
_V3_QUANT_COL_TILE = 512
_V3_ADD_COL_TILE = 1024
_VMEM_LIMIT_BYTES = 56 << 20
_VMEM_HEADROOM_BYTES = 2 << 20


def hierrs_stream16_v3_enabled() -> bool:
    """True iff opt-in ``ERGO_HIERRS_STREAM16_V3=1`` is set (default off).

    Unrolled zero-spill, zero-``bf8``, zero-``scf.for``
    16-core 3D-hypercube reduce-scatter (``r32`` -> ``50`` blocks vs V1's
    ``100``, ``maxV <= 16V``, ``gt32=0``, ``bf8=0``, ``scf.for=0``, interleaved
    ``quantize -> send.start()``, and zero-reduction concat-dequant E8M0
    scales). 0-ULP bit-identical to V1 and V2.
    """
    return os.environ.get("ERGO_HIERRS_STREAM16_V3", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def col_splits_16(
    hidden: int,
    col_widths: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return `(starts, widths)` splitting `hidden` into 3 128-aligned strips."""
    if col_widths is None:
        if hidden % _LANE_ALIGN != 0 or hidden < _NUM_DIMS * _LANE_ALIGN:
            raise ValueError(
                f"hidden={hidden} must be a multiple of {_LANE_ALIGN} and >= "
                f"{_NUM_DIMS * _LANE_ALIGN}"
            )
        num_tiles = hidden // _LANE_ALIGN
        q, rem = divmod(num_tiles, _NUM_DIMS)
        widths = tuple(
            (q + (1 if h < rem else 0)) * _LANE_ALIGN for h in range(_NUM_DIMS)
        )
    else:
        widths = tuple(int(w) for w in col_widths)
        if (
            len(widths) != _NUM_DIMS
            or sum(widths) != hidden
            or any(w <= 0 or w % _LANE_ALIGN != 0 for w in widths)
        ):
            raise ValueError(
                f"col_widths={widths} must be 3 positive multiples of "
                f"{_LANE_ALIGN} summing to hidden={hidden}"
            )
    starts = (0, widths[0], widths[0] + widths[1])
    return starts, widths


def _vmem_buffers_16(
    hidden: int,
    block_rows: int,
    fp8_comm: bool,
    col_widths: tuple[int, int, int] | None = None,
    fp8_dynamic: bool = False,
) -> list[tuple[tuple[int, ...], str]]:
    """VMEM scratch buffers of `reduce_scatter_stream_16_local` as `(shape, kind)`.

    Order matches `_kernel`'s positional scratch arguments:
      sums, p1_recv_buf,
      s0_send_fp8_0..2, s0_recv_0..2,
      s1_send_fp8_0..2, s1_recv_0..2,
      s2_send_fp8_0..2, s2_recv_0..2.
    """
    _, widths = col_splits_16(hidden, col_widths)
    dyn = bool(fp8_comm and fp8_dynamic)
    wire_widths = tuple(w + _LANE_ALIGN for w in widths) if dyn else widths
    fp8_kind = "u8" if dyn else "fp8"
    wire_kind = "u8" if dyn else "wire"
    unused_4d = (1, 1, _SUBLANE_ALIGN, _LANE_ALIGN)
    unused_3d = (1, _SUBLANE_ALIGN, _LANE_ALIGN)
    bufs: list[tuple[tuple[int, ...], str]] = [
        ((_SLOTS, _NUM_CHIPS, block_rows, hidden), "x"),
        ((_SLOTS, _NUM_CHIPS, block_rows, hidden), "x"),
    ]
    for w in wire_widths:
        bufs.append(((_SLOTS, 4, block_rows, w) if fp8_comm else unused_4d, fp8_kind))
    for w in wire_widths:
        bufs.append(((_SLOTS, 4, block_rows, w), wire_kind))
    for w in wire_widths:
        bufs.append(((_SLOTS, 2, block_rows, w) if fp8_comm else unused_4d, fp8_kind))
    for w in wire_widths:
        bufs.append(((_SLOTS, 2, block_rows, w), wire_kind))
    for w in wire_widths:
        bufs.append(((_SLOTS, block_rows, w) if fp8_comm else unused_3d, fp8_kind))
    for w in wire_widths:
        bufs.append(((_SLOTS, block_rows, w), wire_kind))
    return bufs


def scratch_bytes_16(
    hidden: int,
    itemsize: int,
    block_rows: int,
    fp8_comm: bool = False,
    col_widths: tuple[int, int, int] | None = None,
    fp8_dynamic: bool = False,
) -> int:
    size = {"x": itemsize, "fp8": 1, "u8": 1, "wire": 1 if fp8_comm else itemsize}
    return sum(
        math.prod(shape) * size[kind]
        for shape, kind in _vmem_buffers_16(
            hidden, block_rows, fp8_comm, col_widths, fp8_dynamic=fp8_dynamic
        )
    )


def pick_block_rows_16(
    rows: int,
    hidden: int,
    itemsize: int,
    fp8_comm: bool = False,
    col_widths: tuple[int, int, int] | None = None,
    fp8_dynamic: bool = False,
    use_v3: bool | None = None,
) -> int | None:
    """Pick the best `block_rows` for 16-device 3D VMEM streaming, or None."""
    chunk, rem = divmod(rows, _NUM_DEVICES)
    if (
        rem != 0
        or chunk < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return None
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    v3 = hierrs_stream16_v3_enabled() if use_v3 is None else bool(use_v3)
    # In V3 (zero-spill col-tiled unrolled VPU + interleaved quant->send), prefer
    # r32 at H=8192 (46.66 MiB <= 54 MiB) and r64 at H<=4096 (47.31 MiB <= 54 MiB
    # on col-split routed RS calls) to eliminate 50% u8
    # (32x128) sublane padding waste and maximize ICI burst size.
    if v3:
        candidates = (
            _CANDIDATE_BLOCK_ROWS_V3_NARROW
            if hidden <= 4096
            else _CANDIDATE_BLOCK_ROWS_V3
        )
    else:
        candidates = (
            _CANDIDATE_BLOCK_ROWS_NARROW if hidden <= 4096 else _CANDIDATE_BLOCK_ROWS
        )
    for min_blocks in (_SLOTS, 1):
        for br in candidates:
            if (
                chunk % br == 0
                and chunk // br >= min_blocks
                and scratch_bytes_16(
                    hidden, itemsize, br, fp8_comm, col_widths, fp8_dynamic=fp8_dynamic
                )
                <= budget
            ):
                return br
    return None


def supports_stream_16(
    rows: int,
    hidden: int,
    itemsize: int,
    *,
    block_rows: int | None = None,
    fp8_comm: bool = False,
    fp8_dynamic: bool = False,
    col_widths: tuple[int, int, int] | None = None,
) -> bool:
    """Whether `rows x hidden` per device fits the 16-device 3D streaming kernel."""
    chunk, rem = divmod(rows, _NUM_DEVICES)
    if (
        rem != 0
        or chunk < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return False
    if col_widths is not None:
        try:
            col_splits_16(hidden, col_widths)
        except ValueError:
            return False
    if block_rows is None:
        return (
            pick_block_rows_16(
                rows,
                hidden,
                itemsize,
                fp8_comm,
                col_widths,
                fp8_dynamic=fp8_dynamic,
            )
            is not None
        )
    if block_rows < _SUBLANE_ALIGN or block_rows % _SUBLANE_ALIGN != 0:
        return False
    if chunk % block_rows != 0:
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return (
        scratch_bytes_16(
            hidden,
            itemsize,
            block_rows,
            fp8_comm,
            col_widths,
            fp8_dynamic=fp8_dynamic,
        )
        <= budget
    )


def _kernel(
    x_ref,
    o_ref,
    sums,
    p1_recv_buf,
    s0_send_fp8_0,
    s0_send_fp8_1,
    s0_send_fp8_2,
    s0_recv_0,
    s0_recv_1,
    s0_recv_2,
    s1_send_fp8_0,
    s1_send_fp8_1,
    s1_send_fp8_2,
    s1_recv_0,
    s1_recv_1,
    s1_recv_2,
    s2_send_fp8_0,
    s2_send_fp8_1,
    s2_send_fp8_2,
    s2_recv_0,
    s2_recv_1,
    s2_recv_2,
    load_sem,
    p1_send_sem,
    p1_recv_sem,
    s0_send_sem,
    s0_recv_sem,
    s1_send_sem,
    s1_recv_sem,
    s2_send_sem,
    s2_recv_sem,
    store_sem,
    p1_slot_free,
    s0_slot_free,
    s1_slot_free,
    s2_slot_free,
    *,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int, int],
    col_widths: tuple[int, int, int],
    fp8: bool,
    fp8_dynamic: bool,
    scale: float,
    inv_scale: float,
    kernel_order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None,
):
    s0_send_fp8 = (s0_send_fp8_0, s0_send_fp8_1, s0_send_fp8_2)
    s0_recv_buf = (s0_recv_0, s0_recv_1, s0_recv_2)
    s1_send_fp8 = (s1_send_fp8_0, s1_send_fp8_1, s1_send_fp8_2)
    s1_recv_buf = (s1_recv_0, s1_recv_1, s1_recv_2)
    s2_send_fp8 = (s2_send_fp8_0, s2_send_fp8_1, s2_send_fp8_2)
    s2_recv_buf = (s2_recv_0, s2_recv_1, s2_recv_2)

    sub_tile = 16 if (block_rows % 16 == 0) else 8
    assert block_rows % sub_tile == 0
    r = pl.program_id(0)
    me = jax.lax.axis_index(axis_name)
    bit = me % 2
    partner_bit = 1 - bit
    partner = me + 1 - 2 * bit
    logical = pl.DeviceIdType.LOGICAL

    if mesh_to_phys_chip is None:
        chip = me // 2
        neighbours = (
            (chip ^ 1) * 2 + bit,
            (chip ^ 2) * 2 + bit,
            (chip ^ 4) * 2 + bit,
        )
    else:
        inv_m2p = [0] * _NUM_CHIPS
        for mc, pc in enumerate(mesh_to_phys_chip):
            inv_m2p[pc] = mc
        inv_m2p_t = tuple(inv_m2p)
        chip = _lookup_int(mesh_to_phys_chip, me // 2)
        neighbours = tuple(
            _lookup_int(inv_m2p_t, chip ^ (1 << d)) * 2 + bit for d in range(_NUM_DIMS)
        )

    dim_bits = (chip & 1, (chip >> 1) & 1, (chip >> 2) & 1)

    # Column strip h reduces along hypercube dims (h, (h+1)%3, (h+2)%3).
    # After phase 1 each device holds 8 chip chunks:
    #   step 0 keeps the 4 chunks matching dim d0 = h,
    #   step 1 keeps the 2 chunks matching (d0, d1),
    #   step 2 keeps only its own chip's chunk.
    def step0_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        inv_b0 = (1 - dim_bits[d0]) * (1 << d0)
        return [
            inv_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def step0_keep_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        own_b0 = dim_bits[d0] * (1 << d0)
        return [
            own_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def step1_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + (1 - dim_bits[d1]) * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def step1_keep_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + dim_bits[d1] * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def step2_send_chip(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        return (
            dim_bits[d0] * (1 << d0)
            + dim_bits[d1] * (1 << d1)
            + (1 - dim_bits[d2]) * (1 << d2)
        )

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    def rows(c: int, b, blk):
        src = jnp.where(
            b == 0,
            jnp.int32(kernel_order[2 * c]),
            jnp.int32(kernel_order[2 * c + 1]),
        )
        return pl.ds(src * chunk_rows + blk * block_rows, block_rows)

    def p1_send(blk, sl, c: int):
        return pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rows(c, partner_bit, blk), :],
            dst_ref=p1_recv_buf.at[sl, c],
            send_sem=p1_send_sem.at[sl, c],
            recv_sem=p1_recv_sem.at[sl, c],
            device_id=partner,
            device_id_type=logical,
        )

    def load(blk, sl, c: int):
        return pltpu.make_async_copy(
            x_ref.at[rows(c, bit, blk), :], sums.at[sl, c], load_sem.at[sl, c]
        )

    def s0_send(sl, h: int, j: int):
        src = (
            s0_send_fp8[h].at[sl, j]
            if fp8
            else strip(sums.at[sl, step0_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s0_recv_buf[h].at[sl, j],
            send_sem=s0_send_sem.at[sl, h, j],
            recv_sem=s0_recv_sem.at[sl, h, j],
            device_id=neighbours[h],
            device_id_type=logical,
        )

    def s1_send(sl, h: int, j: int):
        src = (
            s1_send_fp8[h].at[sl, j]
            if fp8
            else strip(sums.at[sl, step1_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s1_recv_buf[h].at[sl, j],
            send_sem=s1_send_sem.at[sl, h, j],
            recv_sem=s1_recv_sem.at[sl, h, j],
            device_id=neighbours[(h + 1) % 3],
            device_id_type=logical,
        )

    def s2_send(sl, h: int):
        src = (
            s2_send_fp8[h].at[sl]
            if fp8
            else strip(sums.at[sl, step2_send_chip(h)], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s2_recv_buf[h].at[sl],
            send_sem=s2_send_sem.at[sl, h],
            recv_sem=s2_recv_sem.at[sl, h],
            device_id=neighbours[(h + 2) % 3],
            device_id_type=logical,
        )

    def store(blk, sl):
        return pltpu.make_async_copy(
            sums.at[sl, chip],
            o_ref.at[pl.ds(blk * block_rows, block_rows), :],
            store_sem.at[sl],
        )

    def wait_recv(buf, sem):
        pltpu.make_async_copy(buf, buf, sem).wait()

    def add_into(dst, src, w: int | None = None):
        del w
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dst[s, :] = dst[s, :] + src[s, :]

    def add_dequantized_into(dst, src, w: int):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            if fp8_dynamic:
                dq = fp8_wire.e8m0_dequantize_rows(
                    src[s, pl.ds(0, w)], src[s, pl.ds(w, _LANE_ALIGN)]
                )
            else:
                dq = fp8_wire.dequantize_to_bf16(src[s, :], scale)
            dst[s, :] = dst[s, :] + dq

    def quantize(dst, src, w: int):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            if fp8_dynamic:
                q_u8, e_u8 = fp8_wire.e8m0_quantize_rows(
                    src[s, :], lane_align=_LANE_ALIGN
                )
                dst[s, pl.ds(0, w)] = q_u8
                dst[s, pl.ds(w, _LANE_ALIGN)] = e_u8
            else:
                dst[s, :] = fp8_wire.quantize(src[s, :].astype(jnp.float32), inv_scale)

    add_received = add_dequantized_into if fp8 else add_into

    def signal_peers(sem, peers):
        for p in peers:
            pl.semaphore_signal(sem, 1, device_id=p, device_id_type=logical)

    def issue_p1(blk, sl):
        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(p1_slot_free.at[sl], 1)
            store(blk - _SLOTS, sl).wait()

        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).start()
            load(blk, sl, c).start()

    def finish_p1_issue_s0(blk, sl):
        for c in range(_NUM_CHIPS):
            load(blk, sl, c).wait()
            wait_recv(p1_recv_buf.at[sl, c], p1_recv_sem.at[sl, c])
            add_into(sums.at[sl, c], p1_recv_buf.at[sl, c])

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(p1_slot_free.at[sl], [partner])

        if fp8:
            for j in range(4):
                for h in range(_NUM_DIMS):
                    quantize(
                        s0_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step0_send_chips(h)[j]], h),
                        col_widths[h],
                    )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s0_slot_free.at[sl], _NUM_DIMS)

        # Interleave across h so all 3 ICI axes launch immediately on j=0.
        for j in range(4):
            for h in range(_NUM_DIMS):
                s0_send(sl, h, j).start()

    def finish_s0_issue_s1(blk, sl):
        for j in range(4):
            for h in range(_NUM_DIMS):
                wait_recv(s0_recv_buf[h].at[sl, j], s0_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, step0_keep_chips(h)[j]], h),
                    s0_recv_buf[h].at[sl, j],
                    col_widths[h],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s0_slot_free.at[sl], list(neighbours))

        if fp8:
            for j in range(2):
                for h in range(_NUM_DIMS):
                    quantize(
                        s1_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step1_send_chips(h)[j]], h),
                        col_widths[h],
                    )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s1_slot_free.at[sl], _NUM_DIMS)

        for j in range(2):
            for h in range(_NUM_DIMS):
                s1_send(sl, h, j).start()

    def finish_s1_issue_s2(blk, sl):
        for j in range(2):
            for h in range(_NUM_DIMS):
                wait_recv(s1_recv_buf[h].at[sl, j], s1_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, step1_keep_chips(h)[j]], h),
                    s1_recv_buf[h].at[sl, j],
                    col_widths[h],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s1_slot_free.at[sl], list(neighbours))

        if fp8:
            for h in range(_NUM_DIMS):
                quantize(
                    s2_send_fp8[h].at[sl],
                    strip(sums.at[sl, step2_send_chip(h)], h),
                    col_widths[h],
                )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s2_slot_free.at[sl], _NUM_DIMS)

        for h in range(_NUM_DIMS):
            s2_send(sl, h).start()

    def finish_s2_store(blk, sl):
        for h in range(_NUM_DIMS):
            wait_recv(s2_recv_buf[h].at[sl], s2_recv_sem.at[sl, h])
            add_received(
                strip(sums.at[sl, chip], h), s2_recv_buf[h].at[sl], col_widths[h]
            )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s2_slot_free.at[sl], list(neighbours))

        store(blk, sl).start()
        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).wait_send()
        for h in range(_NUM_DIMS):
            for j in range(4):
                s0_send(sl, h, j).wait_send()
            for j in range(2):
                s1_send(sl, h, j).wait_send()
            s2_send(sl, h).wait_send()

    slot = r % _SLOTS

    # Block r - 3 shares its slot with block r + 1, so it is finished first.
    @pl.when(r == 0)
    def _():
        issue_p1(0, 0)

    @pl.when(r >= 3)
    def _():
        finish_s2_store(r - 3, (r + _SLOTS - 3) % _SLOTS)

    @pl.when(r + 1 < num_blocks)
    def _():
        issue_p1(r + 1, (r + 1) % _SLOTS)

    finish_p1_issue_s0(r, slot)

    @pl.when(r >= 1)
    def _():
        finish_s0_issue_s1(r - 1, (r + _SLOTS - 1) % _SLOTS)

    @pl.when(r >= 2)
    def _():
        finish_s1_issue_s2(r - 2, (r + _SLOTS - 2) % _SLOTS)

    @pl.when(r == num_blocks - 1)
    def _():
        finish_s0_issue_s1(r, slot)
        if num_blocks >= 2:
            finish_s1_issue_s2(r - 1, (r + _SLOTS - 1) % _SLOTS)
        if num_blocks >= 3:
            finish_s2_store(r - 2, (r + _SLOTS - 2) % _SLOTS)
        finish_s1_issue_s2(r, slot)
        if num_blocks >= 2:
            finish_s2_store(r - 1, (r + _SLOTS - 1) % _SLOTS)
        finish_s2_store(r, slot)
        for back in range(min(_SLOTS, num_blocks)):
            store(r - back, (r + _SLOTS - back) % _SLOTS).wait()


def _kernel_v3(
    x_ref,
    o_ref,
    sums,
    p1_recv_buf,
    s0_send_fp8_0,
    s0_send_fp8_1,
    s0_send_fp8_2,
    s0_recv_0,
    s0_recv_1,
    s0_recv_2,
    s1_send_fp8_0,
    s1_send_fp8_1,
    s1_send_fp8_2,
    s1_recv_0,
    s1_recv_1,
    s1_recv_2,
    s2_send_fp8_0,
    s2_send_fp8_1,
    s2_send_fp8_2,
    s2_recv_0,
    s2_recv_1,
    s2_recv_2,
    load_sem,
    p1_send_sem,
    p1_recv_sem,
    s0_send_sem,
    s0_recv_sem,
    s1_send_sem,
    s1_recv_sem,
    s2_send_sem,
    s2_recv_sem,
    store_sem,
    p1_slot_free,
    s0_slot_free,
    s1_slot_free,
    s2_slot_free,
    *,
    axis_name: str,
    chunk_rows: int,
    block_rows: int,
    num_blocks: int,
    col_starts: tuple[int, int, int],
    col_widths: tuple[int, int, int],
    fp8: bool,
    fp8_dynamic: bool,
    scale: float,
    inv_scale: float,
    kernel_order: tuple[int, ...],
    mesh_to_phys_chip: tuple[int, ...] | None,
    col_tile: int = _V3_QUANT_COL_TILE,
    add_col_tile: int = _V3_ADD_COL_TILE,
):
    """Zero-spill, unrolled, interleaved-quant V3 of 16c 3D VMEM-streaming reduce-scatter.

    0-ULP bit-identical to `_kernel`, eliminating V1's 64-VREG spillstorm via
    statically unrolled column-tiled VPU ops (`<= 16` VREGs/vector, `scf.for=0`)
    and interleaving `quantize -> s*_send.start()` per strip so 67-75% of E8M0
    quantization hides directly behind active 3-axis ICI transfers.
    """
    s0_send_fp8 = (s0_send_fp8_0, s0_send_fp8_1, s0_send_fp8_2)
    s0_recv_buf = (s0_recv_0, s0_recv_1, s0_recv_2)
    s1_send_fp8 = (s1_send_fp8_0, s1_send_fp8_1, s1_send_fp8_2)
    s1_recv_buf = (s1_recv_0, s1_recv_1, s1_recv_2)
    s2_send_fp8 = (s2_send_fp8_0, s2_send_fp8_1, s2_send_fp8_2)
    s2_recv_buf = (s2_recv_0, s2_recv_1, s2_recv_2)

    hidden = sum(col_widths)
    r = pl.program_id(0)
    me = jax.lax.axis_index(axis_name)
    bit = me % 2
    partner_bit = 1 - bit
    partner = me + 1 - 2 * bit
    logical = pl.DeviceIdType.LOGICAL

    if mesh_to_phys_chip is None:
        chip = me // 2
        neighbours = (
            (chip ^ 1) * 2 + bit,
            (chip ^ 2) * 2 + bit,
            (chip ^ 4) * 2 + bit,
        )
    else:
        inv_m2p = [0] * _NUM_CHIPS
        for mc, pc in enumerate(mesh_to_phys_chip):
            inv_m2p[pc] = mc
        inv_m2p_t = tuple(inv_m2p)
        chip = _lookup_int(mesh_to_phys_chip, me // 2)
        neighbours = tuple(
            _lookup_int(inv_m2p_t, chip ^ (1 << d)) * 2 + bit for d in range(_NUM_DIMS)
        )

    dim_bits = (chip & 1, (chip >> 1) & 1, (chip >> 2) & 1)

    def step0_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        inv_b0 = (1 - dim_bits[d0]) * (1 << d0)
        return [
            inv_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def step0_keep_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        own_b0 = dim_bits[d0] * (1 << d0)
        return [
            own_b0 + j1 * (1 << d1) + j2 * (1 << d2)
            for j2 in range(2)
            for j1 in range(2)
        ]

    def step1_send_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + (1 - dim_bits[d1]) * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def step1_keep_chips(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        base = dim_bits[d0] * (1 << d0) + dim_bits[d1] * (1 << d1)
        return [base + j * (1 << d2) for j in range(2)]

    def step2_send_chip(h: int):
        d0, d1, d2 = h, (h + 1) % 3, (h + 2) % 3
        return (
            dim_bits[d0] * (1 << d0)
            + dim_bits[d1] * (1 << d1)
            + (1 - dim_bits[d2]) * (1 << d2)
        )

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    def rows(c: int, b, blk):
        src = jnp.where(
            b == 0,
            jnp.int32(kernel_order[2 * c]),
            jnp.int32(kernel_order[2 * c + 1]),
        )
        return pl.ds(src * chunk_rows + blk * block_rows, block_rows)

    def p1_send(blk, sl, c: int):
        return pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rows(c, partner_bit, blk), :],
            dst_ref=p1_recv_buf.at[sl, c],
            send_sem=p1_send_sem.at[sl, c],
            recv_sem=p1_recv_sem.at[sl, c],
            device_id=partner,
            device_id_type=logical,
        )

    def load(blk, sl, c: int):
        return pltpu.make_async_copy(
            x_ref.at[rows(c, bit, blk), :], sums.at[sl, c], load_sem.at[sl, c]
        )

    def s0_send(sl, h: int, j: int):
        src = (
            s0_send_fp8[h].at[sl, j]
            if fp8
            else strip(sums.at[sl, step0_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s0_recv_buf[h].at[sl, j],
            send_sem=s0_send_sem.at[sl, h, j],
            recv_sem=s0_recv_sem.at[sl, h, j],
            device_id=neighbours[h],
            device_id_type=logical,
        )

    def s1_send(sl, h: int, j: int):
        src = (
            s1_send_fp8[h].at[sl, j]
            if fp8
            else strip(sums.at[sl, step1_send_chips(h)[j]], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s1_recv_buf[h].at[sl, j],
            send_sem=s1_send_sem.at[sl, h, j],
            recv_sem=s1_recv_sem.at[sl, h, j],
            device_id=neighbours[(h + 1) % 3],
            device_id_type=logical,
        )

    def s2_send(sl, h: int):
        src = (
            s2_send_fp8[h].at[sl]
            if fp8
            else strip(sums.at[sl, step2_send_chip(h)], h)
        )
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=s2_recv_buf[h].at[sl],
            send_sem=s2_send_sem.at[sl, h],
            recv_sem=s2_recv_sem.at[sl, h],
            device_id=neighbours[(h + 2) % 3],
            device_id_type=logical,
        )

    def store(blk, sl):
        return pltpu.make_async_copy(
            sums.at[sl, chip],
            o_ref.at[pl.ds(blk * block_rows, block_rows), :],
            store_sem.at[sl],
        )

    def wait_recv(buf, sem):
        pltpu.make_async_copy(buf, buf, sem).wait()

    # Zero-spill statically unrolled column-tiled add.
    # TPU7x bf16 VMEM uses #tpu.tiled<(16,128)(2,1)>, requiring dim-0 stride % 16.
    _add_row_align = 16 if jnp.dtype(sums.dtype).itemsize == 2 else _SUBLANE_ALIGN
    if block_rows % 32 == 0:
        r_add = 32
    elif block_rows % _add_row_align == 0:
        r_add = _add_row_align
    else:
        r_add = _SUBLANE_ALIGN
    assert block_rows % r_add == 0
    eff_add_ct = min(add_col_tile, hidden)

    def add_into(dst, src, w: int | None = None):
        cols = hidden if w is None else w
        ct = min(eff_add_ct, cols)
        n_full, rem = divmod(cols, ct)

        def _add_chunk(rs):
            for ci in range(n_full):
                cs = pl.ds(ci * ct, ct)
                dst[rs, cs] = dst[rs, cs] + src[rs, cs]
            if rem > 0:
                cs = pl.ds(n_full * ct, rem)
                dst[rs, cs] = dst[rs, cs] + src[rs, cs]

        n_r_add = block_rows // r_add
        for ri in range(n_r_add):
            _add_chunk(pl.ds(ri * r_add, r_add))

    # Zero-spill native-u8-aligned unrolled E8M0/static FP8 quantize.
    r_q = 32 if (block_rows % 32 == 0) else (16 if (block_rows % 16 == 0) else 8)
    assert block_rows % r_q == 0
    n_r_q = block_rows // r_q

    def quantize(dst, src, w: int):
        ct = min(col_tile, w)
        n_full, rem = divmod(w, ct)

        def _quant_chunk(rs):
            if fp8_dynamic:
                init_amax = jnp.zeros((r_q, 1), dtype=jnp.float32)

                # Elementwise-fold all ct-wide tiles down to (r_q, 128)
                # before ONE single cross-lane reduction per strip (6x fewer
                # XLU cross-lane reductions, 0-ULP exact on finite >= 0).
                max_128 = None
                for ci in range(n_full):
                    xf = src[rs, pl.ds(ci * ct, ct)].astype(jnp.float32)
                    ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                    for sub_c in range(0, ct, _LANE_ALIGN):
                        sl_128 = ax[:, sub_c : sub_c + _LANE_ALIGN]
                        max_128 = (
                            sl_128
                            if max_128 is None
                            else jnp.maximum(max_128, sl_128)
                        )
                if rem > 0:
                    xf = src[rs, pl.ds(n_full * ct, rem)].astype(jnp.float32)
                    ax = jnp.where(jnp.isfinite(xf), jnp.abs(xf), 0.0)
                    for sub_c in range(0, rem, _LANE_ALIGN):
                        sl_128 = ax[:, sub_c : sub_c + _LANE_ALIGN]
                        max_128 = (
                            sl_128
                            if max_128 is None
                            else jnp.maximum(max_128, sl_128)
                        )
                amax = (
                    init_amax
                    if max_128 is None
                    else jnp.max(max_128, axis=-1, keepdims=True)
                )
                amax_u32 = lax.bitcast_convert_type(amax, jnp.uint32)
                exp_amax = (
                    (amax_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)
                ).astype(jnp.int32)
                e_scale = jnp.where(amax > 0.0, jnp.clip(exp_amax - 7, 1, 253), 127)
                inv_sc = lax.bitcast_convert_type(
                    ((254 - e_scale).astype(jnp.uint32)) << jnp.uint32(23),
                    jnp.float32,
                )
                dst[rs, pl.ds(w, _LANE_ALIGN)] = jnp.broadcast_to(
                    e_scale, (r_q, _LANE_ALIGN)
                ).astype(jnp.uint8)
                for ci in range(n_full):
                    cs = pl.ds(ci * ct, ct)
                    dst[rs, cs] = lax.bitcast_convert_type(
                        fp8_wire.quantize(
                            src[rs, cs].astype(jnp.float32), inv_sc
                        ),
                        jnp.uint8,
                    )
                if rem > 0:
                    cs = pl.ds(n_full * ct, rem)
                    dst[rs, cs] = lax.bitcast_convert_type(
                        fp8_wire.quantize(src[rs, cs].astype(jnp.float32), inv_sc),
                        jnp.uint8,
                    )
            else:
                for ci in range(n_full):
                    cs = pl.ds(ci * ct, ct)
                    dst[rs, cs] = fp8_wire.quantize(
                        src[rs, cs].astype(jnp.float32), inv_scale
                    )
                if rem > 0:
                    cs = pl.ds(n_full * ct, rem)
                    dst[rs, cs] = fp8_wire.quantize(
                        src[rs, cs].astype(jnp.float32), inv_scale
                    )

        for ri in range(n_r_q):
            _quant_chunk(pl.ds(ri * r_q, r_q))

    def add_dequantized_into(dst, src, w: int):
        ct = min(col_tile, w)
        n_full, rem = divmod(w, ct)

        def _dequant_chunk(rs):
            if fp8_dynamic:
                e_u16 = src[rs, pl.ds(w, _LANE_ALIGN)].astype(jnp.uint16)
                scale_bf16 = lax.bitcast_convert_type(
                    lax.shift_left(e_u16, jnp.uint16(7)), jnp.bfloat16
                )
                # All 128 lanes hold the identical per-row E8M0 scale byte;
                # concat along axis=1 eliminates 128-lane cross-lane XLU
                # reductions (0-ULP bit-exact).
                sc_128 = scale_bf16.astype(jnp.float32)
                sc_ct = (
                    sc_128
                    if ct == _LANE_ALIGN
                    else jnp.concatenate([sc_128] * (ct // _LANE_ALIGN), axis=1)
                )
                for ci in range(n_full):
                    cs = pl.ds(ci * ct, ct)
                    q_fp8 = lax.bitcast_convert_type(src[rs, cs], fp8_wire.FP8)
                    dst[rs, cs] = dst[rs, cs] + (
                        q_fp8.astype(jnp.float32) * sc_ct
                    ).astype(dst.dtype)
                if rem > 0:
                    cs = pl.ds(n_full * ct, rem)
                    sc_rem = (
                        sc_128
                        if rem == _LANE_ALIGN
                        else jnp.concatenate(
                            [sc_128] * (rem // _LANE_ALIGN), axis=1
                        )
                    )
                    q_fp8 = lax.bitcast_convert_type(src[rs, cs], fp8_wire.FP8)
                    dst[rs, cs] = dst[rs, cs] + (
                        q_fp8.astype(jnp.float32) * sc_rem
                    ).astype(dst.dtype)
            else:
                for ci in range(n_full):
                    cs = pl.ds(ci * ct, ct)
                    dst[rs, cs] = dst[rs, cs] + fp8_wire.dequantize_to_bf16(
                        src[rs, cs], scale
                    )
                if rem > 0:
                    cs = pl.ds(n_full * ct, rem)
                    dst[rs, cs] = dst[rs, cs] + fp8_wire.dequantize_to_bf16(
                        src[rs, cs], scale
                    )

        for ri in range(n_r_q):
            _dequant_chunk(pl.ds(ri * r_q, r_q))

    add_received = add_dequantized_into if fp8 else add_into

    def signal_peers(sem, peers):
        for p in peers:
            pl.semaphore_signal(sem, 1, device_id=p, device_id_type=logical)

    def issue_p1(blk, sl):
        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(p1_slot_free.at[sl], 1)
            store(blk - _SLOTS, sl).wait()

        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).start()
            load(blk, sl, c).start()

    def finish_p1_issue_s0(blk, sl):
        for c in range(_NUM_CHIPS):
            load(blk, sl, c).wait()
            wait_recv(p1_recv_buf.at[sl, c], p1_recv_sem.at[sl, c])
            add_into(sums.at[sl, c], p1_recv_buf.at[sl, c])

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(p1_slot_free.at[sl], [partner])

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s0_slot_free.at[sl], _NUM_DIMS)

        # Interleave quantize -> ICI send.start() per strip so all 3 ICI axes
        # start immediately on j=0 while j=1..3 quantize on VPU in parallel.
        for j in range(4):
            for h in range(_NUM_DIMS):
                if fp8:
                    quantize(
                        s0_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step0_send_chips(h)[j]], h),
                        col_widths[h],
                    )
                s0_send(sl, h, j).start()

    def finish_s0_issue_s1(blk, sl):
        for j in range(4):
            for h in range(_NUM_DIMS):
                wait_recv(s0_recv_buf[h].at[sl, j], s0_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, step0_keep_chips(h)[j]], h),
                    s0_recv_buf[h].at[sl, j],
                    col_widths[h],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s0_slot_free.at[sl], list(neighbours))

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s1_slot_free.at[sl], _NUM_DIMS)

        for j in range(2):
            for h in range(_NUM_DIMS):
                if fp8:
                    quantize(
                        s1_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step1_send_chips(h)[j]], h),
                        col_widths[h],
                    )
                s1_send(sl, h, j).start()

    def finish_s1_issue_s2(blk, sl):
        for j in range(2):
            for h in range(_NUM_DIMS):
                wait_recv(s1_recv_buf[h].at[sl, j], s1_recv_sem.at[sl, h, j])
                add_received(
                    strip(sums.at[sl, step1_keep_chips(h)[j]], h),
                    s1_recv_buf[h].at[sl, j],
                    col_widths[h],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s1_slot_free.at[sl], list(neighbours))

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s2_slot_free.at[sl], _NUM_DIMS)

        for h in range(_NUM_DIMS):
            if fp8:
                quantize(
                    s2_send_fp8[h].at[sl],
                    strip(sums.at[sl, step2_send_chip(h)], h),
                    col_widths[h],
                )
            s2_send(sl, h).start()

    def finish_s2_store(blk, sl):
        for h in range(_NUM_DIMS):
            wait_recv(s2_recv_buf[h].at[sl], s2_recv_sem.at[sl, h])
            add_received(
                strip(sums.at[sl, chip], h), s2_recv_buf[h].at[sl], col_widths[h]
            )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s2_slot_free.at[sl], list(neighbours))

        store(blk, sl).start()
        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).wait_send()
        for h in range(_NUM_DIMS):
            for j in range(4):
                s0_send(sl, h, j).wait_send()
            for j in range(2):
                s1_send(sl, h, j).wait_send()
            s2_send(sl, h).wait_send()

    slot = r % _SLOTS

    @pl.when(r == 0)
    def _():
        issue_p1(0, 0)

    @pl.when(r >= 3)
    def _():
        finish_s2_store(r - 3, (r + _SLOTS - 3) % _SLOTS)

    @pl.when(r + 1 < num_blocks)
    def _():
        issue_p1(r + 1, (r + 1) % _SLOTS)

    finish_p1_issue_s0(r, slot)

    @pl.when(r >= 1)
    def _():
        finish_s0_issue_s1(r - 1, (r + _SLOTS - 1) % _SLOTS)

    @pl.when(r >= 2)
    def _():
        finish_s1_issue_s2(r - 2, (r + _SLOTS - 2) % _SLOTS)

    @pl.when(r == num_blocks - 1)
    def _():
        finish_s0_issue_s1(r, slot)
        if num_blocks >= 2:
            finish_s1_issue_s2(r - 1, (r + _SLOTS - 1) % _SLOTS)
        if num_blocks >= 3:
            finish_s2_store(r - 2, (r + _SLOTS - 2) % _SLOTS)
        finish_s1_issue_s2(r, slot)
        if num_blocks >= 2:
            finish_s2_store(r - 1, (r + _SLOTS - 1) % _SLOTS)
        finish_s2_store(r, slot)
        for back in range(min(_SLOTS, num_blocks)):
            store(r - back, (r + _SLOTS - back) % _SLOTS).wait()


def reduce_scatter_stream_16_local(
    local_x: jax.Array,
    *,
    axis_name: str = "x",
    fp8_comm: bool = False,
    fp8_dynamic: bool = False,
    fp8_static_scale: float = 16.0,
    order: tuple[int, ...] | None = None,
    mesh_to_phys_chip: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    col_widths: tuple[int, int, int] | None = None,
    use_v3: bool | None = None,
    interpret: bool | pltpu.InterpretParams | None = None,
) -> jax.Array:
    """16-device 3D-hypercube VMEM-streaming reduce-scatter (zero external pad).

    Mesh index `m` receives the sum of input row block `order[m]` (or `m` when
    `order` is None). Pass `mesh_to_phys_chip` when mesh indices are not in
    ascending physical chip-pair order (e.g. DCP=2 Gray-code meshes).
    """
    v3 = hierrs_stream16_v3_enabled() if use_v3 is None else bool(use_v3)
    dyn = bool(fp8_comm and fp8_dynamic)
    rows_per_device, hidden = local_x.shape
    dtype = local_x.dtype
    itemsize = jnp.dtype(dtype).itemsize
    if block_rows is None:
        block_rows = pick_block_rows_16(
            rows_per_device,
            hidden,
            itemsize,
            fp8_comm=fp8_comm,
            col_widths=col_widths,
            fp8_dynamic=dyn,
            use_v3=v3,
        )
        if block_rows is None:
            raise ValueError(
                f"reduce_scatter_stream_16_local does not support shape "
                f"{rows_per_device}x{hidden} (itemsize={itemsize})"
            )
    else:
        if not supports_stream_16(
            rows_per_device,
            hidden,
            itemsize,
            block_rows=block_rows,
            fp8_comm=fp8_comm,
            fp8_dynamic=dyn,
            col_widths=col_widths,
        ):
            raise ValueError(
                f"reduce_scatter_stream_16_local does not support shape "
                f"{rows_per_device}x{hidden} with block_rows={block_rows}"
            )

    col_starts, resolved_widths = col_splits_16(hidden, col_widths)
    m2p = normalize_mesh_to_phys_chip(mesh_to_phys_chip, _NUM_CHIPS)
    raw_order = tuple(range(_NUM_DEVICES)) if order is None else tuple(order)
    if len(raw_order) != _NUM_DEVICES or sorted(raw_order) != list(range(_NUM_DEVICES)):
        raise ValueError(f"order must be a permutation of 0..15; got {raw_order}")
    if m2p is None:
        kernel_order = raw_order
    else:
        remapped = [0] * _NUM_DEVICES
        for mesh_idx, block_idx in enumerate(raw_order):
            phys_dev = m2p[mesh_idx // 2] * 2 + (mesh_idx % 2)
            remapped[phys_dev] = block_idx
        kernel_order = tuple(remapped)

    chunk_rows = rows_per_device // _NUM_DEVICES
    num_blocks = chunk_rows // block_rows
    fp8_dtype = jnp.float8_e4m3fn
    wire_dtype = fp8_dtype if fp8_comm else dtype
    kind_dtype = {"x": dtype, "fp8": fp8_dtype, "u8": jnp.uint8, "wire": wire_dtype}

    scratch = [
        *(
            pltpu.VMEM(shape, kind_dtype[kind])
            for shape, kind in _vmem_buffers_16(
                hidden, block_rows, fp8_comm, resolved_widths, fp8_dynamic=dyn
            )
        ),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((_SLOTS, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
        pltpu.SemaphoreType.REGULAR((_SLOTS,)),
    ]
    kernel_fn = _kernel_v3 if v3 else _kernel
    extra_v3_kwargs = (
        {
            "col_tile": _V3_QUANT_COL_TILE,
            "add_col_tile": _V3_ADD_COL_TILE,
        }
        if v3
        else {}
    )
    kernel = functools.partial(
        kernel_fn,
        axis_name=axis_name,
        chunk_rows=chunk_rows,
        block_rows=block_rows,
        num_blocks=num_blocks,
        col_starts=col_starts,
        col_widths=resolved_widths,
        fp8=fp8_comm,
        fp8_dynamic=dyn,
        scale=1.0 / fp8_static_scale,
        inv_scale=fp8_static_scale,
        kernel_order=kernel_order,
        mesh_to_phys_chip=m2p,
        **extra_v3_kwargs,
    )
    suffix = "_fp8_dyn" if dyn else ("_fp8" if fp8_comm else "")
    v3_tag = "_v3" if v3 else ""
    call_kwargs = {}
    if interpret is not None:
        call_kwargs["interpret"] = interpret
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((chunk_rows, hidden), dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=scratch,
            grid=(num_blocks,),
        ),
        name=f"hier_rs_stream16{v3_tag}_r{block_rows}{suffix}",
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        **call_kwargs,
    )(local_x)
