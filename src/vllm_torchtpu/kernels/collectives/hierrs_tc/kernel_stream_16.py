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

Streams row tiles through VMEM in a 4- or 5-slot software pipeline
overlapping intra-chip phase 1 (HBM load + D2D), all three 3D-hypercube
inter-chip steps (s0, s1, s2), and HBM output stores simultaneously:

- Grid step r runs: (on r == 0) issue phase 1 of block 0; (r + 1 < num_blocks)
  issue phase 1 of block r+1; finish phase 1 + issue s0 of block r; (r >= 1)
  finish s0 + issue s1 of block r-1; (r >= 2) finish s1 + issue s2 of block
  r-2; (r >= 3) finish s2 + start store of block r-3; and (on r == num_blocks
  - 1) the epilogue drains remaining blocks and waits on the last
  min(slots, num_blocks) HBM stores. With 4 slots, block r-3's finish moves
  to the head of the step, because block r+1 reuses its slot: the step then
  waits on an s2 issued at the end of the step before. A 5th slot, used
  whenever it fits in VMEM (`_slots_16`), lets that transfer land under the
  step's other stages.
- Each block's hidden dimension is split natively inside VMEM into three
  128-lane-aligned column strips (e.g. H=8192 -> (2816, 2688, 2688) =
  (22, 21, 21) * 128), taking the three hypercube axes in cyclic orders
  (0,1,2), (1,2,0), (2,0,1). This keeps all 3 ICI axes active on every step
  with no external padding or slicing HBM copy.

Kept separate from `kernel_stream.py` (8-core) because 8-core splits *rows* into
two equal halves with fixed `block_rows=128` and stacked 5-D VMEM refs, whereas
16-core splits *columns* into three generally *unequal* 128-aligned strips
(requiring three distinct VMEM scratch refs per stage) with dynamic `block_rows`
and sublane-tile-padded VMEM budgeting. Separating them leaves the 8-core hot
path untouched; they can be unified once 8-core moves to column-strip splitting
or shares a common Pallas pipeline helper.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fp8_wire

_NUM_DEVICES = 16
_NUM_CHIPS = 8
_NUM_DIMS = 3
_SLOTS = 4
# A 5th slot frees the s2 wait from the head of each grid step (see the module
# docstring): 389.5 -> 354.4 us per call at 16384 x 6144 rows per device, FP8
# rows, 32-row blocks, against an ICI floor near 342 us.
_LATE_S2_SLOTS = 5
_LANE_ALIGN = 128
_SUBLANE_ALIGN = 8
_MAX_SUB_TILE = 16
_CANDIDATE_BLOCK_ROWS = (64, 32, 16, 8)
_VMEM_LIMIT_BYTES = 56 << 20
_VMEM_HEADROOM_BYTES = 2 << 20
# With a per-row FP8 scale, each FP8 strip row carries its exponent in this many
# extra lanes (the narrowest lane-aligned tail).
_ROW_SCALE_LANES = _LANE_ALIGN


def _sub_tile_rows(block_rows: int) -> int:
    """Largest sublane-aligned VPU sub-tile dividing `block_rows`."""
    return math.gcd(block_rows, _MAX_SUB_TILE)


def col_splits_16(
    hidden: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return `(starts, widths)` splitting `hidden` into 3 128-aligned strips."""
    if hidden % _LANE_ALIGN != 0 or hidden < _NUM_DIMS * _LANE_ALIGN:
        raise ValueError(
            f"hidden={hidden} must be a multiple of {_LANE_ALIGN} and >= "
            f"{_NUM_DIMS * _LANE_ALIGN}"
        )
    num_tiles = hidden // _LANE_ALIGN
    # Use // and % instead of divmod so TorchDynamo traces SymInt shapes.
    q = num_tiles // _NUM_DIMS
    rem = num_tiles % _NUM_DIMS
    widths = (
        (q + (1 if rem > 0 else 0)) * _LANE_ALIGN,
        (q + (1 if rem > 1 else 0)) * _LANE_ALIGN,
        q * _LANE_ALIGN,
    )
    starts = (0, widths[0], widths[0] + widths[1])
    return starts, widths


def _vmem_buffers_16(
    hidden: int,
    block_rows: int,
    fp8_comm: bool,
    row_scale: bool = False,
    slots: int = _SLOTS,
) -> list[tuple[tuple[int, ...], str]]:
    """VMEM scratch buffers of `reduce_scatter_stream_16_local` as `(shape, kind)`.

    Order matches `_kernel`'s positional scratch arguments:
      sums, p1_recv_buf,
      s0_send_fp8_0..2, s0_recv_0..2,
      s1_send_fp8_0..2, s1_recv_0..2,
      s2_send_fp8_0..2, s2_recv_0..2.
    """
    _, data_widths = col_splits_16(hidden)
    tail = _ROW_SCALE_LANES if fp8_comm and row_scale else 0
    widths = tuple(w + tail for w in data_widths)
    unused_4d = (1, 1, _SUBLANE_ALIGN, _LANE_ALIGN)
    unused_3d = (1, _SUBLANE_ALIGN, _LANE_ALIGN)
    bufs: list[tuple[tuple[int, ...], str]] = [
        ((slots, _NUM_CHIPS, block_rows, hidden), "x"),
        ((slots, _NUM_CHIPS, block_rows, hidden), "x"),
    ]
    for w in widths:
        bufs.append(((slots, 4, block_rows, w) if fp8_comm else unused_4d, "fp8"))
    for w in widths:
        bufs.append(((slots, 4, block_rows, w), "wire"))
    for w in widths:
        bufs.append(((slots, 2, block_rows, w) if fp8_comm else unused_4d, "fp8"))
    for w in widths:
        bufs.append(((slots, 2, block_rows, w), "wire"))
    for w in widths:
        bufs.append(((slots, block_rows, w) if fp8_comm else unused_3d, "fp8"))
    for w in widths:
        bufs.append(((slots, block_rows, w), "wire"))
    return bufs


def _tiled_vmem_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    # On TPU v7x, each 8-sublane tile packs `4 // elem_bytes` rows per sublane
    # (16 rows for bf16, 32 rows for fp8), so narrower block_rows still occupy
    # a full packed tile in VMEM.
    row_tile = _SUBLANE_ALIGN * max(1, 4 // elem_bytes)
    padded_rows = ((shape[-2] + row_tile - 1) // row_tile) * row_tile
    return math.prod(shape[:-2]) * padded_rows * shape[-1] * elem_bytes


def scratch_bytes_16(
    hidden: int,
    itemsize: int,
    block_rows: int,
    fp8_comm: bool = False,
    row_scale: bool = False,
    slots: int = _SLOTS,
) -> int:
    """Estimated tile-padded VMEM scratch bytes for `reduce_scatter_stream_16_local`."""
    size = {"x": itemsize, "fp8": 1, "wire": 1 if fp8_comm else itemsize}
    return sum(
        _tiled_vmem_bytes(shape, size[kind])
        for shape, kind in _vmem_buffers_16(
            hidden, block_rows, fp8_comm, row_scale, slots
        )
    )


def _slots_16(
    hidden: int,
    itemsize: int,
    block_rows: int,
    fp8_comm: bool,
    row_scale: bool,
) -> int:
    """Pipeline slots for a call: 5 when they fit in VMEM, else 4.

    The block size is picked for 4 slots first, so the 5th slot never costs a
    smaller block.
    """
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    late = scratch_bytes_16(
        hidden, itemsize, block_rows, fp8_comm, row_scale, _LATE_S2_SLOTS
    )
    return _LATE_S2_SLOTS if late <= budget else _SLOTS


def supports_stream_16_hidden(
    hidden: int,
    itemsize: int = 2,
    *,
    fp8_comm: bool = False,
    row_scale: bool = False,
) -> bool:
    """Whether `hidden` splits into 3 128-aligned strips and fits in VMEM."""
    if hidden < _NUM_DIMS * _LANE_ALIGN or hidden % _LANE_ALIGN != 0:
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return (
        scratch_bytes_16(hidden, itemsize, _SUBLANE_ALIGN, fp8_comm, row_scale)
        <= budget
    )


def pick_block_rows_16(
    rows: int,
    hidden: int,
    itemsize: int,
    fp8_comm: bool = False,
    row_scale: bool = False,
) -> int | None:
    """Pick `block_rows` for 16-device 3D VMEM streaming, or None if unsupported."""
    chunk = rows // _NUM_DEVICES
    rem = rows % _NUM_DEVICES
    if (
        rem != 0
        or chunk < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return None
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    # Prefer the largest fitting tile that leaves at least 2 blocks in flight
    # to overlap phases; measured across 60 2x2x2 TPU v7x shapes (BF16/FP8),
    # `(64, 32, 16, 8)` with `min_blocks >= 2` is within 2.3% of oracle.
    for min_blocks in (2, 1):
        for br in _CANDIDATE_BLOCK_ROWS:
            if (
                chunk % br == 0
                and chunk // br >= min_blocks
                and scratch_bytes_16(hidden, itemsize, br, fp8_comm, row_scale)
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
    row_scale: bool = False,
) -> bool:
    """Whether `rows x hidden` per device fits the 16-device 3D streaming kernel."""
    chunk = rows // _NUM_DEVICES
    rem = rows % _NUM_DEVICES
    if (
        rem != 0
        or chunk < _SUBLANE_ALIGN
        or hidden % _LANE_ALIGN != 0
        or hidden < _NUM_DIMS * _LANE_ALIGN
    ):
        return False
    if block_rows is None:
        # Equivalent to pick_block_rows_16(...) is not None (8 divides every
        # candidate and has the smallest VMEM footprint), without adding
        # tile-choice guards on symbolic row counts during Dynamo tracing.
        return chunk % _SUBLANE_ALIGN == 0 and supports_stream_16_hidden(
            hidden, itemsize, fp8_comm=fp8_comm, row_scale=row_scale
        )
    if (
        block_rows < _SUBLANE_ALIGN
        or block_rows % _SUBLANE_ALIGN != 0
        or chunk % block_rows != 0
    ):
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return scratch_bytes_16(hidden, itemsize, block_rows, fp8_comm, row_scale) <= budget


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
    row_scale: bool,
    scale: float,
    inv_scale: float,
    order: tuple[int, ...],
    slots: int,
):
    s0_send_fp8 = (s0_send_fp8_0, s0_send_fp8_1, s0_send_fp8_2)
    s0_recv_buf = (s0_recv_0, s0_recv_1, s0_recv_2)
    s1_send_fp8 = (s1_send_fp8_0, s1_send_fp8_1, s1_send_fp8_2)
    s1_recv_buf = (s1_recv_0, s1_recv_1, s1_recv_2)
    s2_send_fp8 = (s2_send_fp8_0, s2_send_fp8_1, s2_send_fp8_2)
    s2_recv_buf = (s2_recv_0, s2_recv_1, s2_recv_2)

    sub_tile = _sub_tile_rows(block_rows)
    r = pl.program_id(0)
    me = jax.lax.axis_index(axis_name)
    bit = me % 2
    partner_bit = 1 - bit
    partner = me + 1 - 2 * bit
    logical = pl.DeviceIdType.LOGICAL

    chip = me // 2
    neighbours = (
        (chip ^ 1) * 2 + bit,
        (chip ^ 2) * 2 + bit,
        (chip ^ 4) * 2 + bit,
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
            jnp.int32(order[2 * c]),
            jnp.int32(order[2 * c + 1]),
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
            s2_send_fp8[h].at[sl] if fp8 else strip(sums.at[sl, step2_send_chip(h)], h)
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

    def add_into(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dst[s, :] = dst[s, :] + src[s, :]

    def add_dequantized_into(dst, src):
        width = dst.shape[-1]
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            if row_scale:
                k = src[s, pl.ds(width, _ROW_SCALE_LANES)].astype(jnp.float32)
                row = fp8_wire.exp2_int(-k[:, :1])
                dq = fp8_wire.dequantize_to_bf16(src[s, pl.ds(0, width)], row)
            else:
                dq = fp8_wire.dequantize_to_bf16(src[s, :], scale)
            dst[s, :] = dst[s, :] + dq

    def quantize(dst, src):
        width = src.shape[-1]
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            x = src[s, :].astype(jnp.float32)
            if row_scale:
                k = fp8_wire.row_exponent(x)
                dst[s, pl.ds(0, width)] = fp8_wire.quantize(x, fp8_wire.exp2_int(k))
                dst[s, pl.ds(width, _ROW_SCALE_LANES)] = jnp.broadcast_to(
                    k, (sub_tile, _ROW_SCALE_LANES)
                ).astype(fp8_wire.FP8)
            else:
                dst[s, :] = fp8_wire.quantize(x, inv_scale)

    add_received = add_dequantized_into if fp8 else add_into

    def signal_peers(sem, peers):
        for p in peers:
            pl.semaphore_signal(sem, 1, device_id=p, device_id_type=logical)

    def issue_p1(blk, sl):
        @pl.when(blk >= slots)
        def _():
            pl.semaphore_wait(p1_slot_free.at[sl], 1)
            store(blk - slots, sl).wait()

        for c in range(_NUM_CHIPS):
            p1_send(blk, sl, c).start()
            load(blk, sl, c).start()

    def finish_p1_issue_s0(blk, sl):
        for c in range(_NUM_CHIPS):
            load(blk, sl, c).wait()
            wait_recv(p1_recv_buf.at[sl, c], p1_recv_sem.at[sl, c])
            add_into(sums.at[sl, c], p1_recv_buf.at[sl, c])

        @pl.when(blk + slots < num_blocks)
        def _():
            signal_peers(p1_slot_free.at[sl], [partner])

        if fp8:
            for j in range(4):
                for h in range(_NUM_DIMS):
                    quantize(
                        s0_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step0_send_chips(h)[j]], h),
                    )

        @pl.when(blk >= slots)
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
                )

        @pl.when(blk + slots < num_blocks)
        def _():
            signal_peers(s0_slot_free.at[sl], list(neighbours))

        if fp8:
            for j in range(2):
                for h in range(_NUM_DIMS):
                    quantize(
                        s1_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, step1_send_chips(h)[j]], h),
                    )

        @pl.when(blk >= slots)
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
                )

        @pl.when(blk + slots < num_blocks)
        def _():
            signal_peers(s1_slot_free.at[sl], list(neighbours))

        if fp8:
            for h in range(_NUM_DIMS):
                quantize(
                    s2_send_fp8[h].at[sl],
                    strip(sums.at[sl, step2_send_chip(h)], h),
                )

        @pl.when(blk >= slots)
        def _():
            pl.semaphore_wait(s2_slot_free.at[sl], _NUM_DIMS)

        for h in range(_NUM_DIMS):
            s2_send(sl, h).start()

    def finish_s2_store(blk, sl):
        for h in range(_NUM_DIMS):
            wait_recv(s2_recv_buf[h].at[sl], s2_recv_sem.at[sl, h])
            add_received(strip(sums.at[sl, chip], h), s2_recv_buf[h].at[sl])

        @pl.when(blk + slots < num_blocks)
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

    def slot_of(blk):
        return blk % slots

    slot = slot_of(r)

    @pl.when(r == 0)
    def _():
        issue_p1(0, 0)

    if slots < _LATE_S2_SLOTS:
        # Block r - 3 shares its slot with block r + 1, so it is finished first.
        @pl.when(r >= 3)
        def _():
            finish_s2_store(r - 3, slot_of(r + slots - 3))

    @pl.when(r + 1 < num_blocks)
    def _():
        issue_p1(r + 1, slot_of(r + 1))

    finish_p1_issue_s0(r, slot)

    @pl.when(r >= 1)
    def _():
        finish_s0_issue_s1(r - 1, slot_of(r + slots - 1))

    @pl.when(r >= 2)
    def _():
        finish_s1_issue_s2(r - 2, slot_of(r + slots - 2))

    if slots >= _LATE_S2_SLOTS:

        @pl.when(r >= 3)
        def _():
            finish_s2_store(r - 3, slot_of(r + slots - 3))

    @pl.when(r == num_blocks - 1)
    def _():
        finish_s0_issue_s1(r, slot)
        if num_blocks >= 2:
            finish_s1_issue_s2(r - 1, slot_of(r + slots - 1))
        if num_blocks >= 3:
            finish_s2_store(r - 2, slot_of(r + slots - 2))
        finish_s1_issue_s2(r, slot)
        if num_blocks >= 2:
            finish_s2_store(r - 1, slot_of(r + slots - 1))
        finish_s2_store(r, slot)
        for back in range(min(slots, num_blocks)):
            store(r - back, slot_of(r + slots - back)).wait()


def reduce_scatter_stream_16_local(
    local_x: jax.Array,
    *,
    axis_name: str = "x",
    fp8_comm: bool = False,
    fp8_static_scale: float | None = 16.0,
    order: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """16-device 3D-hypercube VMEM-streaming reduce-scatter.

    Expects an ascending-device-id 2x2x2 mesh (8 chips x 2 TensorCores). Mesh
    index `m` receives the sum of input row block `order[m]` (or `m` when
    `order` is None). With `fp8_comm` and `fp8_static_scale=None`, every FP8
    strip row is scaled by its own power of two (`fp8_wire.row_exponent`).
    """
    row_scale = fp8_comm and fp8_static_scale is None
    static_scale = fp8_static_scale if fp8_comm else None
    rows_per_device, hidden = local_x.shape
    dtype = local_x.dtype
    itemsize = jnp.dtype(dtype).itemsize
    if block_rows is None:
        block_rows = pick_block_rows_16(
            rows_per_device, hidden, itemsize, fp8_comm=fp8_comm, row_scale=row_scale
        )
        if block_rows is None:
            raise ValueError(
                "reduce_scatter_stream_16_local does not support shape "
                f"{rows_per_device}x{hidden} (itemsize={itemsize}, fp8_comm={fp8_comm})"
            )
    elif not supports_stream_16(
        rows_per_device,
        hidden,
        itemsize,
        block_rows=block_rows,
        fp8_comm=fp8_comm,
        row_scale=row_scale,
    ):
        raise ValueError(
            "reduce_scatter_stream_16_local does not support shape "
            f"{rows_per_device}x{hidden} with block_rows={block_rows} "
            f"(fp8_comm={fp8_comm})"
        )

    slots = _slots_16(hidden, itemsize, block_rows, fp8_comm, row_scale)
    col_starts, col_widths = col_splits_16(hidden)
    resolved_order = tuple(range(_NUM_DEVICES)) if order is None else tuple(order)
    if len(resolved_order) != _NUM_DEVICES or sorted(resolved_order) != list(
        range(_NUM_DEVICES)
    ):
        raise ValueError(f"order must be a permutation of 0..15; got {resolved_order}")

    chunk_rows = rows_per_device // _NUM_DEVICES
    num_blocks = chunk_rows // block_rows
    wire_tag = "_fp8row" if row_scale else "_fp8" if fp8_comm else ""
    fp8_dtype = jnp.float8_e4m3fn
    wire_dtype = fp8_dtype if fp8_comm else dtype
    kind_dtype = {"x": dtype, "fp8": fp8_dtype, "wire": wire_dtype}

    scratch = [
        *(
            pltpu.VMEM(shape, kind_dtype[kind])
            for shape, kind in _vmem_buffers_16(
                hidden, block_rows, fp8_comm, row_scale, slots
            )
        ),
        pltpu.SemaphoreType.DMA((slots, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((slots, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((slots, _NUM_CHIPS)),
        pltpu.SemaphoreType.DMA((slots, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((slots, _NUM_DIMS, 4)),
        pltpu.SemaphoreType.DMA((slots, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((slots, _NUM_DIMS, 2)),
        pltpu.SemaphoreType.DMA((slots, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((slots, _NUM_DIMS)),
        pltpu.SemaphoreType.DMA((slots,)),
        pltpu.SemaphoreType.REGULAR((slots,)),
        pltpu.SemaphoreType.REGULAR((slots,)),
        pltpu.SemaphoreType.REGULAR((slots,)),
        pltpu.SemaphoreType.REGULAR((slots,)),
    ]
    kernel = functools.partial(
        _kernel,
        axis_name=axis_name,
        chunk_rows=chunk_rows,
        block_rows=block_rows,
        num_blocks=num_blocks,
        col_starts=col_starts,
        col_widths=col_widths,
        fp8=fp8_comm,
        row_scale=row_scale,
        scale=1.0 / static_scale if static_scale is not None else 0.0,
        inv_scale=static_scale if static_scale is not None else 0.0,
        order=resolved_order,
        slots=slots,
    )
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
        name=f"hier_rs_stream16_r{block_rows}{wire_tag}",
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
    )(local_x)
