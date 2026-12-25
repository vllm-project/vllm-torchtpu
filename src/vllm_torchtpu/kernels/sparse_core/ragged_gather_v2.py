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

# The most indices one subcore stages at a time (a 4 KiB VMEM window).
MAX_INDEX_WINDOW = 1024


def _vmem_budget_bytes(sc_info) -> float:
    """A subcore's VMEM for gather buffers, beside the staged index window."""
    return sc_info.vmem_capacity_bytes * 0.8 - MAX_INDEX_WINDOW * 4


def calculate_col_size(hidden_size: int, packing: int, extra_cols: int = 0) -> int:
    """Calculates the max column size bounded by VMEM limits and
    hidden_size divisibility, beside the gather buffer of `extra_cols`
    columns of an `extra` array."""
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None, "SparseCore info is missing."
    lanes = sc_info.num_lanes

    # Calculate max safe column size based on VMEM budget and aligne to 128.
    # Packed rows also hold an unpacked output block; 32-bit rows leave the
    # gather buffer by DMA (`gather_rows`).
    num_buffers = 2
    target_bytes = _vmem_budget_bytes(sc_info)
    target_bytes -= lanes * extra_cols * 4 * num_buffers
    out_rows = lanes // packing if packing > 1 else 0
    bytes_per_col = (lanes + out_rows) * 4 * num_buffers
    max_safe_col = int((target_bytes // bytes_per_col) // 128) * 128

    # Search for the largest divisor of hidden_size bounded by max_safe_col.
    # The first divisor found is the maximum.
    start_col = (min(hidden_size, max_safe_col) // 128) * 128
    for c in range(start_col, 127, -128):
        if hidden_size % c == 0:
            return c
    return max_safe_col


def ring_slots(col_size: int, extra_cols: int = 0) -> int:
    """Buffers in the 32-bit rows' gather ring: three when they fit the VMEM
    budget `calculate_col_size` divides among two."""
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None, "SparseCore info is missing."
    slot_bytes = sc_info.num_lanes * (col_size + extra_cols) * 4
    return 3 if 3 * slot_bytes <= _vmem_budget_bytes(sc_info) else 2


def gathers_extra(hidden_size: int, dtype: jnp.dtype, extra_cols: int = 128) -> bool:
    """Whether `ragged_gather_v2` takes an `extra` array of `extra_cols`
    columns beside `x` rows of this width and dtype: 32-bit rows that move in
    one column chunk."""
    if get_sparse_core_info() is None:
        return True
    if jax.dtypes.itemsize_bits(dtype) != 32:
        return False
    return calculate_col_size(hidden_size, 1, extra_cols) >= hidden_size


def main_kernel_v2(
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    *refs: jax.Ref,
    core_axis_name: str,
    subcore_axis_name: str,
    index_window: int,
    has_extra: bool = False,
    num_slots: int = 0,
):
    # With `has_extra`, a second array of 32-bit rows is gathered by the same
    # indices: refs are its input, then both outputs, then the scratch. 32-bit
    # rows add a ring of `num_slots` gather buffers (and one for the extra
    # rows) and its semaphores.
    extra_in_ref = extra_out_ref = None
    if has_extra:
        extra_in_ref, out_hbm_ref, extra_out_ref, *refs = refs
    else:
        out_hbm_ref, *refs = refs
    start_vmem_ref, end_vmem_ref, idx_vmem_ref, sem_ref, *ring_refs = refs
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    hidden_size = in_hbm_ref.shape[-1]
    dtype_bits = jax.dtypes.itemsize_bits(out_hbm_ref.dtype)
    packing = 32 // dtype_bits
    extra_cols = 0 if extra_in_ref is None else extra_in_ref.shape[-1]
    col_size = calculate_col_size(hidden_size, packing, extra_cols)

    assert isinstance(hidden_size, int), (
        f"hidden_size must be int, got {type(hidden_size)}"
    )
    num_workers = jax.lax.axis_size((core_axis_name, subcore_axis_name))
    worker = lax.axis_index((core_axis_name, subcore_axis_name))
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

    # The rows [start, end) are split into 16-row sub-chunks, and every
    # subcore takes one contiguous run of them through a single pipeline, so
    # no subcore gathers rows past `end` beyond its last sub-chunk and the
    # pipeline fills once per call.
    start_chunk = start // row_subchunk_size
    end_chunk = pl.cdiv(end, row_subchunk_size)
    chunks_per_worker = pl.cdiv(jnp.maximum(end_chunk - start_chunk, 0), num_workers)
    my_first_chunk = start_chunk + worker * chunks_per_worker
    my_num_chunks = jnp.clip(end_chunk - my_first_chunk, 0, chunks_per_worker)

    num_cols = pl.cdiv(hidden_size, col_size)
    num_phys_cols = col_size

    # SparseCore `.bitcast()` leverages hardware Row-Packing for
    # 16-bit -> 32-bit conversion.
    # The logical row count halves, while physical column dimensions remain unchanged.
    in_hbm_i32 = in_hbm_ref.bitcast(jnp.int32)
    out_hbm_i32 = out_hbm_ref.bitcast(jnp.int32)

    def col_loop(col_base, gather_ref, out_ref, idx_rem, unpack_col_chunk):
        # Manual bitwise extraction and packing for packing >= 2 (bfloat16,
        # int8, int4); 32-bit rows take `gather_rows` instead.
        # bf16: 0xFFFF, int8: 0xFF, int4: 0xF
        col_slice = pl.ds(col_base, unpack_col_chunk)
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
                packed_row = jnp.bitwise_or(packed_row, jnp.left_shift(val, pack_shift))
            out_ref[pl.ds(i, 1), col_slice] = packed_row

    def chunk_indices(c, first_chunk, idx_window_base):
        # The indices of sub-chunk `first_chunk + c`, read from the staged window.
        offset = first_chunk * row_subchunk_size - idx_window_base
        return idx_vmem_ref[
            pl.ds(
                pl.multiple_of(offset + c * row_subchunk_size, row_subchunk_size),
                row_subchunk_size,
            )
        ]

    def inner_pipeline(
        gather_ref, out_ref, first_chunk, idx_window_base, unpack_col_chunk
    ):
        subchunk_idxs = chunk_indices(pl.program_id(0), first_chunk, idx_window_base)
        # Equivalent to `subchunk_idxs % packing`
        idx_rem = jnp.bitwise_and(subchunk_idxs, packing - 1)

        col_loop_fn = functools.partial(
            col_loop,
            gather_ref=gather_ref,
            out_ref=out_ref,
            idx_rem=idx_rem,
            unpack_col_chunk=unpack_col_chunk,
        )
        plsc.parallel_loop(0, num_phys_cols, step=unpack_col_chunk)(col_loop_fn)

    def gather_rows(first_chunk, num_chunks, idx_window_base):
        # 32-bit rows need no unpacking: each sub-chunk lands in a ring slot by
        # DMA and goes back to HBM by DMA, its write-back overlapping the
        # gathers of the next ones.
        rows_buf, *extra_buf, gather_sems, write_sems = ring_refs
        num_items = num_chunks * num_cols
        extra_in = extra_out = None
        if has_extra:
            extra_in = extra_in_ref.bitcast(jnp.int32)
            extra_out = extra_out_ref.bitcast(jnp.int32)

        def cols(item):
            return pl.ds((item % num_cols) * num_phys_cols, num_phys_cols)

        def gather_copies(item, slot):
            idx = chunk_indices(item // num_cols, first_chunk, idx_window_base)
            copies = [
                pltpu.make_async_copy(
                    in_hbm_i32.at[idx, cols(item)],
                    rows_buf.at[slot],
                    gather_sems.at[slot],
                )
            ]
            if has_extra:
                copies.append(
                    pltpu.make_async_copy(
                        extra_in.at[idx], extra_buf[0].at[slot], gather_sems.at[slot]
                    )
                )
            return copies

        def start_gather(item, slot):
            for copy in gather_copies(item, slot):
                copy.start()

        def write_copies(item, slot):
            # Push streams ignore a destination semaphore: each copy tracks its
            # source read (`wait_read`, the slot may be refilled), and
            # `wait_write` drains the stream once at the end.
            row = pl.multiple_of(
                (first_chunk + item // num_cols) * row_subchunk_size,
                row_subchunk_size,
            )
            out_rows = pl.ds(row, row_subchunk_size)
            copies = [
                pltpu.make_async_copy(
                    rows_buf.at[slot],
                    out_hbm_i32.at[out_rows, cols(item)],
                    src_sem=write_sems.at[slot],
                )
            ]
            if has_extra:
                copies.append(
                    pltpu.make_async_copy(
                        extra_buf[0].at[slot],
                        extra_out.at[out_rows],
                        src_sem=write_sems.at[slot],
                    )
                )
            return copies

        def wait_written_back(item, slot):
            for copy in write_copies(item, slot):
                copy.wait_read()

        def step(item, slot):
            for copy in gather_copies(item, slot):
                copy.wait()
            # The slot written back one step ago takes the next gather, issued
            # before this slot's write-back.
            prev = (slot - 1) % num_slots
            pl.when(item >= 1)(functools.partial(wait_written_back, item - 1, prev))
            pl.when(item + num_slots - 1 < num_items)(
                functools.partial(start_gather, item + num_slots - 1, prev)
            )
            for copy in write_copies(item, slot):
                copy.start()

        # A run can hold fewer items than the ring has slots.
        for slot in range(num_slots - 1):
            pl.when(slot < num_items)(functools.partial(start_gather, slot, slot))

        @pl.loop(0, pl.cdiv(num_items, num_slots))
        def _(ring_step):
            # Unrolled over the ring so every slot index is static.
            for slot in range(num_slots):
                item = ring_step * num_slots + slot
                pl.when(item < num_items)(functools.partial(step, item, slot))

        def drain(slot):
            wait_written_back(num_items - 1, slot)
            for copy in write_copies(num_items - 1, slot):
                copy.wait_write()

        last_slot = (num_items - 1) % num_slots
        for slot in range(num_slots):
            pl.when(last_slot == slot)(functools.partial(drain, slot))

    def run_window(first_chunk, num_chunks, idx_window_base):
        if packing == 1:
            gather_rows(first_chunk, num_chunks, idx_window_base)
            return
        # A one-iteration column loop would leave the pipeline's own loop
        # innermost, whose software pipelining compiles 20x longer.
        unpack_col_chunk = 128 if num_phys_cols > 128 else num_simd_lanes
        assert num_phys_cols % unpack_col_chunk == 0
        shift_amount = packing.bit_length() - 1
        gather_spec = pl.BlockSpec(
            (pl.Indirect(row_subchunk_size), num_phys_cols),
            lambda c, col_id: (
                jnp.bitwise_right_shift(
                    chunk_indices(c, first_chunk, idx_window_base), shift_amount
                ),
                col_id,
            ),
        )
        grid = (num_chunks, num_cols)
        pltpu.emit_pipeline(
            functools.partial(
                inner_pipeline,
                first_chunk=first_chunk,
                idx_window_base=idx_window_base,
                unpack_col_chunk=unpack_col_chunk,
            ),
            grid=grid,
            in_specs=gather_spec,
            out_specs=pl.BlockSpec(
                (row_subchunk_size // packing, num_phys_cols),
                lambda c, col_id: (first_chunk + c, col_id),
            ),
        )(in_hbm_i32, out_hbm_i32)

    def stage_window(first_chunk):
        # Clamped so the fixed-size window stays inside the index array.
        idx_window_base = jnp.minimum(
            first_chunk * row_subchunk_size,
            indices_hbm_ref.shape[0] - index_window,
        )
        idx_window_base = pl.multiple_of(idx_window_base, row_subchunk_size)
        pltpu.sync_copy(
            indices_hbm_ref.at[pl.ds(idx_window_base, index_window)], idx_vmem_ref
        )
        return idx_window_base

    window_chunks = index_window // row_subchunk_size
    if indices_hbm_ref.shape[0] <= index_window * num_workers:
        # One window holds any subcore's run.
        @pl.when(my_num_chunks > 0)
        def _():
            idx_window_base = stage_window(my_first_chunk)
            run_window(my_first_chunk, my_num_chunks, idx_window_base)

        return

    # A longer run goes through one pipeline per window of staged indices.
    @pl.loop(0, pl.cdiv(my_num_chunks, window_chunks))
    def _(window):
        first_chunk = my_first_chunk + window * window_chunks
        num_chunks = jnp.minimum(window_chunks, my_num_chunks - window * window_chunks)
        run_window(first_chunk, num_chunks, stage_window(first_chunk))


@jax.jit
def ragged_gather_v2(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    extra: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Perform gather on indices within dynamic array start and end using BlockSpec.

    Only rows [start, end) of the result are defined; the others are left
    unwritten. Needs 0 <= start and end <= indices.size.

    With `extra`, a second 2-D array with the same rows, its rows are gathered
    by the same indices in the same kernel and the pair is returned. Both must
    be 32-bit, and `x`'s rows must move as one column chunk.
    """

    assert x.ndim == 2, "Ragged gather only supports 2d inputs."
    assert indices.ndim == 1, "Ragged gather only supports 1d indices."

    if jnp.isscalar(start):
        start = start[None]
    if jnp.isscalar(end):
        end = end[None]

    dtype = x.dtype
    if dtype not in (jnp.bfloat16, jnp.float32, jnp.int32, jnp.int8, jnp.int4):
        raise ValueError(
            f"dtype must be f32, int32, bf16, int8, or int4, but got {dtype}"
        )

    sc_info = get_sparse_core_info()
    if sc_info is None:
        return x[indices] if extra is None else (x[indices], extra[indices])

    hidden_size = x.shape[-1]
    out_size = indices.size

    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    extra_cols = 0 if extra is None else extra.shape[-1]
    col_size = calculate_col_size(hidden_size, packing, extra_cols)

    aligned_hidden_size = ((hidden_size + col_size - 1) // col_size) * col_size
    if extra is not None and (
        packing != 1
        or aligned_hidden_size != col_size
        or extra.ndim != 2
        or extra.shape[0] != x.shape[0]
        or jax.dtypes.itemsize_bits(extra.dtype) != 32
        or extra.shape[1] % 128
    ):
        raise ValueError(
            "extra needs 32-bit rows of a multiple of 128 beside 32-bit x rows "
            f"that move in one column chunk; got x {x.dtype}{x.shape} "
            f"(column chunk {col_size}), extra {extra.dtype}{extra.shape}"
        )

    num_simd_lanes = sc_info.num_lanes
    num_workers = sc_info.num_cores * sc_info.num_subcores

    out_pad_size = -out_size % num_simd_lanes
    indices = jnp.pad(indices, ((0, out_pad_size)))
    # Room for the longest run of sub-chunks one subcore takes, up to the cap.
    num_chunks = (out_size + out_pad_size) // num_simd_lanes
    index_window = min(-(-num_chunks // num_workers) * num_simd_lanes, MAX_INDEX_WINDOW)

    scratch_types = [
        pltpu.VMEM((16,), jnp.int32),
        pltpu.VMEM((16,), jnp.int32),
        pltpu.VMEM((index_window,), jnp.int32),
        pltpu.SemaphoreType.DMA((1,)),
    ]
    num_slots = 0
    if packing == 1:
        num_slots = ring_slots(col_size, extra_cols)
        scratch_types.append(
            pltpu.VMEM((num_slots, num_simd_lanes, col_size), jnp.int32)
        )
        if extra is not None:
            scratch_types.append(
                pltpu.VMEM((num_slots, num_simd_lanes, extra_cols), jnp.int32)
            )
        scratch_types += [pltpu.SemaphoreType.DMA((num_slots,))] * 2

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out_type = jax.ShapeDtypeStruct(
        (out_size + out_pad_size, aligned_hidden_size), dtype
    )
    operands = (start, end, x, indices)
    if extra is not None:
        out_type = (
            out_type,
            jax.ShapeDtypeStruct(
                (out_size + out_pad_size, extra.shape[1]), extra.dtype
            ),
        )
        operands += (extra,)
    out = core_map_helper.kernel(
        functools.partial(
            main_kernel_v2,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            index_window=index_window,
            has_extra=extra is not None,
            num_slots=num_slots,
        ),
        out_type=out_type,
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=scratch_types,
        mesh=vector_mesh,
        name="sc_ragged_gather_v2",
    )(*operands)
    if extra is None:
        return out[:out_size, :hidden_size]
    return out[0][:out_size, :hidden_size], out[1][:out_size]
