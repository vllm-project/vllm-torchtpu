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


# Columns one inner-loop step unpacks: narrower steps than 128 ran the e4m3
# row unpack 13% faster on tpu7x (other dtypes and chips not measured).
_UNPACK_COL_CHUNK = 32


def main_kernel_v2(
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    *refs: jax.Ref,
    core_axis_name: str,
    subcore_axis_name: str,
    with_scales: bool = False,
):
    if with_scales:
        scale_hbm_ref, out_hbm_ref, scale_out_hbm_ref, *refs = refs
        *refs, scale_vmem_ref, scale_col_ref = refs
        start_vmem_ref, end_vmem_ref, idx_vmem_ref, sem_ref = refs
    else:
        out_hbm_ref, start_vmem_ref, end_vmem_ref, idx_vmem_ref, sem_ref = refs
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    lanes = sc_info.num_lanes
    hidden_size = in_hbm_ref.shape[-1]
    dtype = out_hbm_ref.dtype
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    col_size = calculate_col_size(hidden_size, packing)
    num_cols = pl.cdiv(hidden_size, col_size)
    assert col_size % _UNPACK_COL_CHUNK == 0

    copy_start = pltpu.make_async_copy(start_ref, start_vmem_ref.at[:1], sem_ref.at[0])
    copy_end = pltpu.make_async_copy(end_ref, end_vmem_ref.at[:1], sem_ref.at[0])
    copy_start.start()
    copy_end.start()
    copy_start.wait()
    copy_end.wait()
    start = start_vmem_ref[...][0]
    end = end_vmem_ref[...][0]

    # Rows [start, end) go in sub-chunks of `lanes` rows (one index vector),
    # split over all vector subcores as contiguous runs whose lengths differ by
    # at most one. A subcore's sub-chunks run one after another, so the call
    # costs the longest run and follows `end` in steps of lanes * subcores rows.
    num_workers = lax.axis_size((core_axis_name, subcore_axis_name))
    worker = lax.axis_index((core_axis_name, subcore_axis_name))
    first_sub = start // lanes
    last_sub = jnp.minimum(pl.cdiv(end, lanes), out_hbm_ref.shape[0] // lanes)
    num_sub = jnp.where(end <= start, 0, jnp.maximum(last_sub - first_sub, 0))
    base, rem = num_sub // num_workers, num_sub % num_workers
    count = base + (worker < rem).astype(jnp.int32)
    my_first = first_sub + worker * base + jnp.minimum(worker, rem)

    # SparseCore `.bitcast()` leverages hardware Row-Packing for
    # 16-bit -> 32-bit conversion.
    # The logical row count halves, while physical column dimensions remain unchanged.
    in_hbm_i32 = in_hbm_ref.bitcast(jnp.int32)
    out_hbm_i32 = out_hbm_ref.bitcast(jnp.int32)
    shift_amount = packing.bit_length() - 1

    def col_loop(col_base, gather_ref, out_ref, idx_rem):
        col_slice = pl.ds(col_base, _UNPACK_COL_CHUNK)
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
            for i in range(lanes // packing):
                packed_row = jnp.zeros((1, _UNPACK_COL_CHUNK), dtype=jnp.int32)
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
        subchunk_idxs = idx_vmem_ref[pl.ds(pl.program_id(0) * lanes, lanes)]
        # Equivalent to `subchunk_idxs % packing`
        idx_rem = jnp.bitwise_and(subchunk_idxs, packing - 1)
        plsc.parallel_loop(0, col_size, step=_UNPACK_COL_CHUNK)(
            functools.partial(
                col_loop, gather_ref=gather_ref, out_ref=out_ref, idx_rem=idx_rem
            )
        )

    @pl.when(count > 0)
    def _():
        idx_copy = pltpu.make_async_copy(
            indices_hbm_ref.at[
                pl.ds(pl.multiple_of(my_first * lanes, lanes), count * lanes)
            ],
            idx_vmem_ref.at[pl.ds(0, count * lanes)],
            sem_ref.at[0],
        )
        idx_copy.start()
        idx_copy.wait()
        pltpu.emit_pipeline(
            body,
            grid=(count, num_cols),
            in_specs=pl.BlockSpec(
                (pl.Indirect(lanes), col_size),
                lambda r, c: (
                    jnp.bitwise_right_shift(
                        idx_vmem_ref[pl.ds(r * lanes, lanes)], shift_amount
                    ),
                    c,
                ),
            ),
            out_specs=pl.BlockSpec(
                (lanes // packing, col_size), lambda r, c: (my_first + r, c)
            ),
        )(in_hbm_i32, out_hbm_i32)

        if with_scales:
            # Each gathered row's scale: one 16-index gather per sub-chunk.
            @pl.loop(0, count)
            def _(r):
                idx = idx_vmem_ref.at[pl.ds(pl.multiple_of(r * lanes, lanes), lanes)]
                pltpu.async_copy(
                    scale_hbm_ref.at[idx], scale_vmem_ref, sem_ref.at[0]
                ).wait()
                # [rows, 1], the layout gmm_v2's lhs_scale reads.
                lane = lax.broadcasted_iota(jnp.int32, (lanes,), 0)
                plsc.store_scatter(
                    scale_col_ref, [lane, jnp.zeros_like(lane)], scale_vmem_ref[...]
                )
                row = pl.multiple_of((my_first + r) * lanes, lanes)
                pltpu.async_copy(
                    scale_col_ref,
                    scale_out_hbm_ref.at[pl.ds(row, lanes)],
                    sem_ref.at[0],
                ).wait()


@functools.partial(jax.jit, static_argnames=("rows_dtype",))
def ragged_gather_v2(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    *,
    rows_dtype: jnp.dtype | None = None,
    row_scale: jax.Array | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Row ``i`` of the result is ``x[indices[i]]`` for ``i`` in ``[start, end)``.

    Rows outside ``[start, end)``, rounded out to multiples of the SparseCore
    lane count, are not written.

    ``rows_dtype``: ``x`` is 32-bit words ``[N / p, H]`` that hold rows of this
    narrower dtype, ``p = 32 / bits`` consecutive rows per word (the bytes of
    an ``[N, H]`` array's TensorCore tiles); the result is rows of that dtype.

    ``row_scale`` (f32 ``[N, 1]``): also gathers each row's scale, and returns
    (rows, f32 ``[len(indices), 1]`` scales) with the same rows written.
    """
    assert x.ndim == 2, "Ragged gather only supports 2d inputs."
    assert indices.ndim == 1, "Ragged gather only supports 1d indices."

    if jnp.isscalar(start):
        start = start[None]
    if jnp.isscalar(end):
        end = end[None]

    dtype = x.dtype
    if rows_dtype is not None:
        if dtype == jnp.uint32:
            x = jax.lax.bitcast_convert_type(x, jnp.int32)
        assert x.dtype == jnp.int32, dtype
        dtype = jnp.dtype(rows_dtype)
    if dtype not in (jnp.bfloat16, jnp.float32, jnp.int8, jnp.float8_e4m3fn, jnp.int4):
        raise ValueError(
            f"dtype must be f32, bf16, int8, float8_e4m3fn or int4, but got {dtype}"
        )

    sc_info = get_sparse_core_info()
    if sc_info is None:
        if rows_dtype is not None:
            x = words_to_rows(x, dtype)
        if row_scale is not None:
            return x[indices], row_scale[indices]
        return x[indices]

    hidden_size = x.shape[-1]
    out_size = indices.size

    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    col_size = calculate_col_size(hidden_size, packing)

    aligned_hidden_size = ((hidden_size + col_size - 1) // col_size) * col_size

    lanes = sc_info.num_lanes
    num_workers = sc_info.num_cores * sc_info.num_subcores
    padded_size = pl.cdiv(out_size, lanes) * lanes
    indices = jnp.pad(indices, (0, padded_size - out_size))
    max_run = pl.cdiv(padded_size // lanes, num_workers)
    # Words of subcore VMEM: the double-buffered row pipeline, the run's
    # indices, the two bound vectors and, with row_scale, a sub-chunk's
    # scales and their [lanes, 1] column (lane-padded).
    with_scales = row_scale is not None
    vmem_words = 2 * (lanes + lanes // packing) * col_size + max_run * lanes + 32
    if with_scales:
        vmem_words += lanes + lanes * 128  # the column in (8, 128) tiles
    if 4 * vmem_words > sc_info.vmem_capacity_bytes:
        raise ValueError(
            f"{out_size} indices need {4 * vmem_words} B of SparseCore VMEM, "
            f"over its {sc_info.vmem_capacity_bytes} B"
        )

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out_type = jax.ShapeDtypeStruct((padded_size, aligned_hidden_size), dtype)
    scratch_types = [
        pltpu.VMEM((16,), jnp.int32),
        pltpu.VMEM((16,), jnp.int32),
        pltpu.VMEM((max_run * lanes,), jnp.int32),
        pltpu.SemaphoreType.DMA((1,)),
    ]
    scales = ()
    if with_scales:
        out_type = (out_type, jax.ShapeDtypeStruct((padded_size, 1), jnp.float32))
        scratch_types += [
            pltpu.VMEM((lanes,), jnp.float32),
            pltpu.VMEM((lanes, 1), jnp.float32),
        ]
        scales = (row_scale.reshape(-1).astype(jnp.float32),)
    out = core_map_helper.kernel(
        functools.partial(
            main_kernel_v2,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            with_scales=with_scales,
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
    )(start, end, x, indices, *scales)
    if with_scales:
        rows, gathered_scales = out
        return rows[:out_size, :hidden_size], gathered_scales[:out_size]
    return out[:out_size, :hidden_size]


def words_to_rows(words: jax.Array, rows_dtype: jnp.dtype) -> jax.Array:
    """The ``[N, H]`` rows of ``rows_dtype`` that 32-bit ``words [N / p, H]``
    hold (`ragged_gather_v2`'s ``rows_dtype``). A relayout in XLA: for paths
    off the SparseCore gather."""
    bits = jax.dtypes.itemsize_bits(rows_dtype)
    per = 32 // bits
    words = words.astype(jnp.uint32)
    shifts = jnp.arange(per, dtype=jnp.uint32) * bits
    parts = (words[:, None, :] >> shifts[None, :, None]) & ((1 << bits) - 1)
    uint = jnp.dtype(f"uint{bits}")
    rows = parts.astype(uint).reshape(-1, words.shape[1])
    return jax.lax.bitcast_convert_type(rows, rows_dtype)
