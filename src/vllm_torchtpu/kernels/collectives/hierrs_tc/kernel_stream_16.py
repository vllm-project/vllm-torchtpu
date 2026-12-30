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

Streams row tiles through VMEM in a 4-slot pipeline overlapping phase 1, three
3D-hypercube inter-chip steps, and HBM stores. Block `r + 1` reuses block
`r - 3`'s slot, so each slot is drained and synchronized before reuse. Each
block's `hidden` splits natively into three 128-lane-aligned column strips
taking cyclic axes `(0, 1, 2)`, `(1, 2, 0)`, `(2, 0, 1)` with no padding.

Kept separate from `kernel_stream.py` (8-core) because 16-core splits columns
into three unequal strips (distinct scratch refs per stage) with dynamic
`block_rows` and tile-padded VMEM budgeting; merge once both share a helper.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import fp8_wire
from vllm_torchtpu.kernels.collectives.hierrs_tc.topology import (
    Topology,
    hcube_step_chips,
    rank_ordered_rows,
    signal_peers,
    wait_recv,
)

_NUM_DEVICES = 16
_NUM_CHIPS = 8
_NUM_DIMS = 3
_SLOTS = 4
_LANE_ALIGN = 128
_SUBLANE_ALIGN = 8
_MAX_SUB_TILE = 16
_CANDIDATE_BLOCK_ROWS = (64, 32, 16, 8)
_VMEM_LIMIT_BYTES = 56 << 20
_VMEM_HEADROOM_BYTES = 2 << 20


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
) -> list[tuple[tuple[int, ...], str] | None]:
    """VMEM scratch buffers of `reduce_scatter_stream_16_local` (`None` if unused).

    Order matches `_kernel`'s positional scratch arguments:
      sums, p1_recv_buf,
      s0_send_fp8_0..2, s0_recv_0..2,
      s1_send_fp8_0..2, s1_recv_0..2,
      s2_send_fp8_0..2, s2_recv_0..2.
    """
    _, widths = col_splits_16(hidden)
    bufs: list[tuple[tuple[int, ...], str] | None] = [
        ((_SLOTS, _NUM_CHIPS, block_rows, hidden), "x"),
        ((_SLOTS, _NUM_CHIPS, block_rows, hidden), "x"),
    ]
    for w in widths:
        bufs.append(((_SLOTS, 4, block_rows, w), "fp8") if fp8_comm else None)
    for w in widths:
        bufs.append(((_SLOTS, 4, block_rows, w), "wire"))
    for w in widths:
        bufs.append(((_SLOTS, 2, block_rows, w), "fp8") if fp8_comm else None)
    for w in widths:
        bufs.append(((_SLOTS, 2, block_rows, w), "wire"))
    for w in widths:
        bufs.append(((_SLOTS, block_rows, w), "fp8") if fp8_comm else None)
    for w in widths:
        bufs.append(((_SLOTS, block_rows, w), "wire"))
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
) -> int:
    """Estimated tile-padded VMEM scratch bytes for `reduce_scatter_stream_16_local`."""
    size = {"x": itemsize, "fp8": 1, "wire": 1 if fp8_comm else itemsize}
    return sum(
        _tiled_vmem_bytes(buf[0], size[buf[1]])
        for buf in _vmem_buffers_16(hidden, block_rows, fp8_comm)
        if buf is not None
    )


def supports_stream_16_hidden(
    hidden: int,
    itemsize: int = 2,
    *,
    fp8_comm: bool = False,
) -> bool:
    """Whether `hidden` splits into 3 128-aligned strips and fits in VMEM."""
    if hidden < _NUM_DIMS * _LANE_ALIGN or hidden % _LANE_ALIGN != 0:
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return scratch_bytes_16(hidden, itemsize, _SUBLANE_ALIGN, fp8_comm) <= budget


def pick_block_rows_16(
    rows: int,
    hidden: int,
    itemsize: int,
    fp8_comm: bool = False,
) -> int | None:
    """Pick `block_rows` for 16-device 3D VMEM streaming, or None if unsupported."""
    if not supports_stream_16(rows, hidden, itemsize, fp8_comm=fp8_comm):
        return None
    chunk = rows // _NUM_DEVICES
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    # Prefer the largest fitting tile that leaves at least 2 blocks in flight
    # to overlap phases; measured across 60 2x2x2 TPU v7x shapes (BF16/FP8),
    # `(64, 32, 16, 8)` with `min_blocks >= 2` is within 2.3% of oracle.
    for min_blocks in (2, 1):
        for br in _CANDIDATE_BLOCK_ROWS:
            if (
                chunk % br == 0
                and chunk // br >= min_blocks
                and scratch_bytes_16(hidden, itemsize, br, fp8_comm) <= budget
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
            hidden, itemsize, fp8_comm=fp8_comm
        )
    if (
        block_rows < _SUBLANE_ALIGN
        or block_rows % _SUBLANE_ALIGN != 0
        or chunk % block_rows != 0
    ):
        return False
    budget = _VMEM_LIMIT_BYTES - _VMEM_HEADROOM_BYTES
    return scratch_bytes_16(hidden, itemsize, block_rows, fp8_comm) <= budget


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
    scale: float,
    inv_scale: float,
    order: tuple[int, ...],
):
    s0_send_fp8 = (s0_send_fp8_0, s0_send_fp8_1, s0_send_fp8_2)
    s0_recv_buf = (s0_recv_0, s0_recv_1, s0_recv_2)
    s1_send_fp8 = (s1_send_fp8_0, s1_send_fp8_1, s1_send_fp8_2)
    s1_recv_buf = (s1_recv_0, s1_recv_1, s1_recv_2)
    s2_send_fp8 = (s2_send_fp8_0, s2_send_fp8_1, s2_send_fp8_2)
    s2_recv_buf = (s2_recv_0, s2_recv_1, s2_recv_2)

    sub_tile = _sub_tile_rows(block_rows)
    r = pl.program_id(0)
    topo = Topology(axis_name)
    bit = topo.cur_chiplet_bit
    chip = topo.cur_chip_id
    partner_bit = 1 - bit
    partner = topo.partner_id
    logical = pl.DeviceIdType.LOGICAL
    neighbours = tuple(topo.get_neighbor_device_id(d) for d in range(_NUM_DIMS))

    s0_send_chips = tuple(
        hcube_step_chips(chip, _NUM_DIMS, h, 0, send=True) for h in range(_NUM_DIMS)
    )
    s0_keep_chips = tuple(
        hcube_step_chips(chip, _NUM_DIMS, h, 0, send=False) for h in range(_NUM_DIMS)
    )
    s1_send_chips = tuple(
        hcube_step_chips(chip, _NUM_DIMS, h, 1, send=True) for h in range(_NUM_DIMS)
    )
    s1_keep_chips = tuple(
        hcube_step_chips(chip, _NUM_DIMS, h, 1, send=False) for h in range(_NUM_DIMS)
    )
    s2_send_chips = tuple(
        hcube_step_chips(chip, _NUM_DIMS, h, 2, send=True)[0] for h in range(_NUM_DIMS)
    )

    def strip(view, h: int):
        return view.at[:, pl.ds(col_starts[h], col_widths[h])]

    def rows(c: int, b, blk):
        return rank_ordered_rows(order, c, b, chunk_rows, blk, block_rows)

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
            else strip(sums.at[sl, s0_send_chips[h][j]], h)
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
            else strip(sums.at[sl, s1_send_chips[h][j]], h)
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
        src = s2_send_fp8[h].at[sl] if fp8 else strip(sums.at[sl, s2_send_chips[h]], h)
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

    def add_into(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dst[s, :] = dst[s, :] + src[s, :]

    def add_dequantized_into(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dq = fp8_wire.dequantize_to_bf16(src[s, :], scale)
            dst[s, :] = dst[s, :] + dq

    def quantize(dst, src):
        for i in range(block_rows // sub_tile):
            s = pl.ds(i * sub_tile, sub_tile)
            dst[s, :] = fp8_wire.quantize(src[s, :].astype(jnp.float32), inv_scale)

    add_received = add_dequantized_into if fp8 else add_into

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
            signal_peers(p1_slot_free.at[sl], [partner], device_id_type=logical)

        if fp8:
            for j in range(4):
                for h in range(_NUM_DIMS):
                    quantize(
                        s0_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, s0_send_chips[h][j]], h),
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
                    strip(sums.at[sl, s0_keep_chips[h][j]], h),
                    s0_recv_buf[h].at[sl, j],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s0_slot_free.at[sl], neighbours, device_id_type=logical)

        if fp8:
            for j in range(2):
                for h in range(_NUM_DIMS):
                    quantize(
                        s1_send_fp8[h].at[sl, j],
                        strip(sums.at[sl, s1_send_chips[h][j]], h),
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
                    strip(sums.at[sl, s1_keep_chips[h][j]], h),
                    s1_recv_buf[h].at[sl, j],
                )

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s1_slot_free.at[sl], neighbours, device_id_type=logical)

        if fp8:
            for h in range(_NUM_DIMS):
                quantize(
                    s2_send_fp8[h].at[sl],
                    strip(sums.at[sl, s2_send_chips[h]], h),
                )

        @pl.when(blk >= _SLOTS)
        def _():
            pl.semaphore_wait(s2_slot_free.at[sl], _NUM_DIMS)

        for h in range(_NUM_DIMS):
            s2_send(sl, h).start()

    def finish_s2_store(blk, sl):
        for h in range(_NUM_DIMS):
            wait_recv(s2_recv_buf[h].at[sl], s2_recv_sem.at[sl, h])
            add_received(strip(sums.at[sl, chip], h), s2_recv_buf[h].at[sl])

        @pl.when(blk + _SLOTS < num_blocks)
        def _():
            signal_peers(s2_slot_free.at[sl], neighbours, device_id_type=logical)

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


def reduce_scatter_stream_16_local(
    local_x: jax.Array,
    *,
    axis_name: str = "x",
    fp8_comm: bool = False,
    fp8_static_scale: float = 16.0,
    order: tuple[int, ...] | None = None,
    block_rows: int | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """16-device 3D-hypercube VMEM-streaming reduce-scatter.

    Expects an ascending-device-id 2x2x2 mesh (8 chips x 2 TensorCores). Mesh
    index `m` receives the sum of input row block `order[m]` (or `m` when
    `order` is None). When `fp8_comm` is True, `fp8_static_scale` multiplies
    partial sums before clipping to `+-448` (`float8_e4m3fn`), so calibrate per
    model (e.g. `16.0` for Qwen3.5-397B; `1.0` avoids clipping on Qwen3-235B).
    """
    if fp8_comm and fp8_static_scale <= 0:
        raise ValueError(f"fp8_static_scale must be > 0, got {fp8_static_scale}")
    rows_per_device, hidden = local_x.shape
    dtype = local_x.dtype
    itemsize = jnp.dtype(dtype).itemsize
    if block_rows is None:
        block_rows = pick_block_rows_16(
            rows_per_device, hidden, itemsize, fp8_comm=fp8_comm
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
    ):
        raise ValueError(
            "reduce_scatter_stream_16_local does not support shape "
            f"{rows_per_device}x{hidden} with block_rows={block_rows} "
            f"(fp8_comm={fp8_comm})"
        )

    col_starts, col_widths = col_splits_16(hidden)
    resolved_order = tuple(range(_NUM_DEVICES)) if order is None else tuple(order)
    if len(resolved_order) != _NUM_DEVICES or sorted(resolved_order) != list(
        range(_NUM_DEVICES)
    ):
        raise ValueError(f"order must be a permutation of 0..15; got {resolved_order}")

    chunk_rows = rows_per_device // _NUM_DEVICES
    num_blocks = chunk_rows // block_rows
    fp8_dtype = jnp.float8_e4m3fn
    wire_dtype = fp8_dtype if fp8_comm else dtype
    kind_dtype = {"x": dtype, "fp8": fp8_dtype, "wire": wire_dtype}

    scratch = [
        *(
            None if buf is None else pltpu.VMEM(buf[0], kind_dtype[buf[1]])
            for buf in _vmem_buffers_16(hidden, block_rows, fp8_comm)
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
    kernel = functools.partial(
        _kernel,
        axis_name=axis_name,
        chunk_rows=chunk_rows,
        block_rows=block_rows,
        num_blocks=num_blocks,
        col_starts=col_starts,
        col_widths=col_widths,
        fp8=fp8_comm,
        scale=1.0 / fp8_static_scale if fp8_comm else 1.0,
        inv_scale=fp8_static_scale if fp8_comm else 1.0,
        order=resolved_order,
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
        name=f"hier_rs_stream16_r{block_rows}{'_fp8' if fp8_comm else ''}",
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
    )(local_x)
