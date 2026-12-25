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

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info


def calculate_col_size(hidden_size: int, packing: int) -> int:
    """Calculates the max column size bounded by VMEM limits and
    hidden_size divisibility."""
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None, "SparseCore info is missing."
    lanes = sc_info.num_lanes

    target_bytes = sc_info.vmem_capacity_bytes * 0.8

    # Calculate max safe column size based on VMEM budget and aligne to 128.
    num_buffers = 2
    bytes_per_col = (lanes + lanes // packing) * 4 * num_buffers
    max_safe_col = int((target_bytes // bytes_per_col) // 128) * 128

    # Search for the largest divisor of hidden_size bounded by max_safe_col.
    # The first divisor found is the maximum.
    start_col = (min(hidden_size, max_safe_col) // 128) * 128
    for c in range(start_col, 127, -128):
        if hidden_size % c == 0:
            return c
    return max_safe_col


def main_kernel_v2(
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    start_vmem_ref: jax.Ref,
    end_vmem_ref: jax.Ref,
    idx_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *ring_refs: jax.Ref,
    core_axis_name: str,
    subcore_axis_name: str,
    col_size: int,
    rows_packed: bool,
):
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    hidden_size = in_hbm_ref.shape[-1]
    assert isinstance(hidden_size, int), (
        f"hidden_size must be int, got {type(hidden_size)}"
    )
    num_cores = jax.lax.axis_size((core_axis_name, subcore_axis_name))
    row_subchunk_size = num_simd_lanes

    recv_sem = sem_ref.at[0]

    copy_start = pltpu.make_async_copy(start_ref, start_vmem_ref.at[:1], recv_sem)
    copy_end = pltpu.make_async_copy(end_ref, end_vmem_ref.at[:1], recv_sem)
    copy_start.start()
    copy_end.start()
    copy_start.wait()
    copy_end.wait()

    start = start_vmem_ref[...][0]
    end = end_vmem_ref[...][0]

    dtype = out_hbm_ref.dtype
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    num_cols = pl.cdiv(hidden_size, col_size)
    unpack_col_chunk = 128
    assert col_size % unpack_col_chunk == 0

    core_index = lax.axis_index((core_axis_name, subcore_axis_name))

    # One pipeline per subcore over a contiguous run of the 16-row subchunks
    # that cover [start, end), with the run's indices loaded up front.
    sub_start = start // row_subchunk_size
    sub_end = pl.cdiv(end, row_subchunk_size)
    num_subchunks = jnp.maximum(sub_end - sub_start, 0)
    per_core = pl.cdiv(num_subchunks, num_cores)
    first = sub_start + core_index * per_core
    count = jnp.clip(sub_end - first, 0, per_core)
    # The scratch holds `per_core` subchunks' indices; a run that ends near the
    # end of `indices` loads from an earlier offset to stay in bounds.
    num_loaded = idx_vmem_ref.shape[0]
    load_offset = jnp.minimum(
        first * row_subchunk_size, indices_hbm_ref.shape[0] - num_loaded
    )
    load_offset = pl.multiple_of(load_offset, row_subchunk_size)
    skew = first * row_subchunk_size - load_offset
    copy_idx = pltpu.make_async_copy(
        indices_hbm_ref.at[pl.ds(load_offset, num_loaded)], idx_vmem_ref, recv_sem
    )
    copy_idx.start()
    copy_idx.wait()

    def subchunk_idxs(r):
        return idx_vmem_ref[pl.ds(skew + r * row_subchunk_size, row_subchunk_size)]

    # SparseCore `.bitcast()` leverages hardware Row-Packing for
    # 16-bit -> 32-bit conversion.
    # The logical row count halves, while physical column dimensions remain unchanged.
    out_hbm_i32 = out_hbm_ref.bitcast(jnp.int32)

    if rows_packed:
        _gather_packed_rows(
            in_hbm_ref,
            out_hbm_i32,
            idx_vmem_ref,
            skew,
            first,
            count,
            *ring_refs,
            num_simd_lanes=num_simd_lanes,
            col_size=col_size,
        )
        return

    in_hbm_i32 = in_hbm_ref.bitcast(jnp.int32)

    def col_loop(col_base, gather_ref, out_ref, idx_rem):
        col_slice = pl.ds(col_base, unpack_col_chunk)
        if packing == 1:
            gather_dt = gather_ref.bitcast(dtype)
            out_dt = out_ref.bitcast(dtype)
            out_dt[:, col_slice] = gather_dt[:, col_slice]
        else:
            # Manual bitwise extraction and packing for
            # packing >= 2 (bfloat16, int8, int4)
            # bf16: 0xFFFF, int8: 0xFF, int4: 0xF
            mask = (1 << dtype_bits) - 1
            shift_multiplier = dtype_bits.bit_length() - 1
            for i in range(num_simd_lanes // packing):
                packed_row = jnp.zeros((1, unpack_col_chunk), dtype=jnp.int32)
                for j in range(packing):
                    k = i * packing + j
                    dynamic_shift = jnp.left_shift(idx_rem[k], shift_multiplier)
                    val = jnp.bitwise_right_shift(
                        gather_ref[pl.ds(k, 1), col_slice], dynamic_shift
                    )
                    val = jnp.bitwise_and(val, mask)
                    pack_shift = j * dtype_bits
                    packed_row = jnp.bitwise_or(
                        packed_row, jnp.left_shift(val, pack_shift)
                    )
                out_ref[pl.ds(i, 1), col_slice] = packed_row

    def body(gather_ref, out_ref):
        # Equivalent to `idxs % packing`
        idx_rem = jnp.bitwise_and(subchunk_idxs(pl.program_id(0)), packing - 1)
        plsc.parallel_loop(0, col_size, step=unpack_col_chunk)(
            functools.partial(
                col_loop, gather_ref=gather_ref, out_ref=out_ref, idx_rem=idx_rem
            )
        )

    shift_amount = packing.bit_length() - 1
    pltpu.emit_pipeline(
        body,
        grid=(count, num_cols),
        in_specs=pl.BlockSpec(
            (pl.Indirect(row_subchunk_size), col_size),
            lambda r, col_id: (
                jnp.bitwise_right_shift(subchunk_idxs(r), shift_amount),
                col_id,
            ),
        ),
        out_specs=pl.BlockSpec(
            (row_subchunk_size // packing, col_size),
            lambda r, col_id: (first + r, col_id),
        ),
    )(in_hbm_i32, out_hbm_i32)


# Ring slots of the packed-rows gather: two gathers in flight beside one
# slot's writes.
_PACKED_RING_SLOTS = 3


def _packed_ring_col_size(half_width: int, lanes: int, budget_bytes: float) -> int:
    """The widest 128-multiple divisor of the packed width whose ring fits."""
    bytes_per_col = _PACKED_RING_SLOTS * lanes * 4
    for col in range(half_width, 127, -128):
        if half_width % col == 0 and col * bytes_per_col <= budget_bytes:
            return col
    raise ValueError(f"No packed gather column block fits {budget_bytes} bytes")


def _gather_packed_rows(
    in_hbm_ref,
    out_hbm_i32,
    idx_vmem_ref,
    skew,
    first,
    count,
    ring_ref,
    ring_sem_ref,
    *,
    num_simd_lanes,
    col_size,
):
    """The subchunks of ``pack_row_halves`` rows, through a ring of slots.

    A unit gathers 16 rows x ``col_size`` packed words into a slot. A gathered
    word holds a row's bf16 columns ``c`` and ``c + h/2``; each 128-column
    chunk is turned in place into the bf16 row pairs of output columns ``c``
    (slot rows 0-7, low halves) and ``c + h/2`` (rows 8-15, high halves), which
    two DMAs write straight from the slot. A slot is refilled once its writes
    land, so the gathers of the next units stay in flight while a unit is
    transformed and written: the kernel streams at the SparseCore DMA rate.
    """
    slots = ring_ref.shape[0]
    half_rows = num_simd_lanes // 2
    half_width = in_hbm_ref.shape[-1]
    num_cols = half_width // col_size
    units = count * num_cols
    in_sems, out_sems = ring_sem_ref.at[:slots], ring_sem_ref.at[slots:]

    def gather(u, slot):
        r, c = u // num_cols, u % num_cols
        idx = idx_vmem_ref.at[pl.ds(skew + r * num_simd_lanes, num_simd_lanes)]
        cols = pl.ds(pl.multiple_of(c * col_size, 128), col_size)
        return pltpu.make_async_copy(
            in_hbm_ref.at[idx, cols], ring_ref.at[slot], in_sems.at[slot]
        )

    def writes(u, slot):
        r, c = u // num_cols, u % num_cols
        rows = pl.ds(pl.multiple_of((first + r) * half_rows, half_rows), half_rows)
        return [
            pltpu.make_async_copy(
                ring_ref.at[slot, pl.ds(h * half_rows, half_rows)],
                out_hbm_i32.at[
                    rows,
                    pl.ds(pl.multiple_of(c * col_size + h * half_width, 128), col_size),
                ],
                out_sems.at[slot],
            )
            for h in range(2)
        ]

    def transform(slot):
        buf = ring_ref.at[slot]

        def col_loop(col_base):
            cols = pl.ds(col_base, 128)
            # Every row of the chunk is read before any is overwritten.
            rows = [buf[pl.ds(k, 1), cols] for k in range(num_simd_lanes)]
            for i in range(half_rows):
                a, b = rows[2 * i], rows[2 * i + 1]
                buf[pl.ds(i, 1), cols] = jnp.bitwise_or(
                    jnp.bitwise_and(a, 0xFFFF), jnp.left_shift(b, 16)
                )
                buf[pl.ds(half_rows + i, 1), cols] = jnp.bitwise_or(
                    lax.shift_right_logical(a, 16), jnp.bitwise_and(b, -0x10000)
                )

        plsc.parallel_loop(0, col_size, step=128)(col_loop)

    for slot in range(slots - 1):

        @pl.when(slot < units)
        def _():
            gather(slot, slot).start()

    # Unrolled by the ring size so every slot index is static.
    @pl.loop(0, pl.cdiv(units, slots))
    def _(step):
        for slot in range(slots):
            u = step * slots + slot
            prev = (slot - 1) % slots

            @pl.when(u < units)
            def _():
                gather(u, slot).wait()
                transform(slot)
                for w in writes(u, slot):
                    w.start()

                @pl.when(u >= 1)
                def _():
                    for w in writes(u - 1, prev):
                        w.wait()

                @pl.when(u + slots - 1 < units)
                def _():
                    gather(u + slots - 1, prev).start()

    for slot in range(slots):

        @pl.when((units > 0) & ((units - 1) % slots == slot))
        def _():
            for w in writes(units - 1, slot):
                w.wait()


def pack_row_halves(x: jax.Array) -> jax.Array:
    """bf16 ``[n, h]`` -> int32 ``[n, h/2]``: column ``c`` of a row in the low
    and column ``c + h/2`` in the high half of word ``[:, c]``, the packing
    ``ragged_gather_v2`` reads (``rows_packed=True``). A 32-bit array keeps one
    tiling through a collective, so a gather of the packed rows needs no
    relayout of its output before the SparseCore reads it, and a gathered row
    is the row's own bytes."""
    if x.dtype != jnp.bfloat16 or x.ndim != 2 or x.shape[1] % 2:
        raise ValueError(f"Packs bf16 [n, 2k] rows, got {x.dtype}{list(x.shape)}")
    u = lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32)
    half = x.shape[1] // 2
    return lax.bitcast_convert_type(u[:, :half] | (u[:, half:] << 16), jnp.int32)


def unpack_row_halves(x: jax.Array) -> jax.Array:
    """Inverse of ``pack_row_halves``."""
    u = lax.bitcast_convert_type(x, jnp.uint32)
    halves = jnp.concatenate([u & 0xFFFF, u >> 16], axis=1).astype(jnp.uint16)
    return lax.bitcast_convert_type(halves, jnp.bfloat16)


@functools.partial(jax.jit, static_argnames=("rows_packed",))
def ragged_gather_v2(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    *,
    rows_packed: bool = False,
) -> jax.Array:
    """Perform gather on indices within dynamic array start and end using BlockSpec.

    With ``rows_packed``, ``x`` is int32 ``[n, h/2]`` holding bf16 rows
    ``[n, h]`` (``pack_row_halves``) and the result is bf16."""

    assert x.ndim == 2, "Ragged gather only supports 2d inputs."
    assert indices.ndim == 1, "Ragged gather only supports 1d indices."

    if jnp.isscalar(start):
        start = start[None]
    if jnp.isscalar(end):
        end = end[None]

    if rows_packed:
        if x.dtype != jnp.int32:
            raise ValueError(f"Packed rows are int32, got {x.dtype}")
        dtype = jnp.bfloat16
    else:
        dtype = x.dtype
    if dtype not in (jnp.bfloat16, jnp.float32, jnp.int8, jnp.int4):
        raise ValueError(f"dtype must be f32, bf16, int8, or int4, but got {dtype}")

    sc_info = get_sparse_core_info()
    if sc_info is None:
        return (unpack_row_halves(x) if rows_packed else x)[indices]

    out_size = indices.size
    num_simd_lanes = sc_info.num_lanes
    num_cores = sc_info.num_cores * sc_info.num_subcores
    if rows_packed:
        if x.shape[1] % 128:
            raise ValueError(f"Packed rows need h/2 % 128 == 0, got {list(x.shape)}")
        hidden_size = 2 * x.shape[1]
        aligned_hidden_size = hidden_size
    else:
        hidden_size = x.shape[1]
        col_size = calculate_col_size(
            hidden_size, 32 // jax.dtypes.itemsize_bits(dtype)
        )
        aligned_hidden_size = pl.cdiv(hidden_size, col_size) * col_size

    out_pad_size = pl.cdiv(out_size, num_simd_lanes) * num_simd_lanes - out_size
    indices = jnp.pad(indices, ((0, out_pad_size)))
    # Each subcore loads the indices of its run of subchunks into VMEM.
    num_loaded = pl.cdiv(indices.size // num_simd_lanes, num_cores) * num_simd_lanes
    if 4 * num_loaded > 0.2 * sc_info.vmem_capacity_bytes:
        raise ValueError(f"{out_size} indices exceed the SparseCore index scratch")
    ring_scratch = []
    if rows_packed:
        # The ring is the packed path's only buffer: it takes what the index
        # scratch leaves of 90% of VMEM (whole rows at h/2 = 2304).
        col_size = _packed_ring_col_size(
            x.shape[1],
            num_simd_lanes,
            0.9 * sc_info.vmem_capacity_bytes - 4 * num_loaded,
        )
        ring_scratch = [
            pltpu.VMEM((_PACKED_RING_SLOTS, num_simd_lanes, col_size), jnp.int32),
            pltpu.SemaphoreType.DMA((2 * _PACKED_RING_SLOTS,)),
        ]

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    return core_map_helper.kernel(
        functools.partial(
            main_kernel_v2,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            col_size=col_size,
            rows_packed=rows_packed,
        ),
        out_type=jax.ShapeDtypeStruct(
            (out_size + out_pad_size, aligned_hidden_size), dtype
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=[
            pltpu.VMEM((16,), jnp.int32),
            pltpu.VMEM((16,), jnp.int32),
            pltpu.VMEM((num_loaded,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
            *ring_scratch,
        ],
        mesh=vector_mesh,
        name="sc_ragged_gather_v2",
    )(start, end, x, indices)[:out_size, :hidden_size]
