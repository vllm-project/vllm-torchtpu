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
# Provenance: model-owned copy of
#   src/vllm_torchtpu/kernels/sparse_core/ragged_gather_v2.py
#   (reference at 2da662afb2f6a7). Qwen3.8 non-EP changes:
#   static trim_rows (keep padded row blocks without trimming copy) and
#   copy_mode="dma" (DMA-only gather for 32-bit packed FP8 rows).

from __future__ import annotations

import functools
from typing import Protocol, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info


class _BitcastableRef(Protocol):
    def bitcast(self, dtype: jax.typing.DTypeLike) -> jax.Ref: ...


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
    sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_row_subchunks: int,
    copy_mode: str = "vector",
) -> None:
    tpu_info = pltpu.get_tpu_info()
    sc_info = tpu_info.sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes
    hidden_size = in_hbm_ref.shape[-1]
    dtype_bits = jax.dtypes.itemsize_bits(out_hbm_ref.dtype)
    packing = 32 // dtype_bits
    col_size = calculate_col_size(hidden_size, packing)

    assert isinstance(hidden_size, int), (
        f"hidden_size must be int, got {type(hidden_size)}"
    )
    num_cores = jax.lax.axis_size((core_axis_name, subcore_axis_name))
    row_subchunk_size = num_simd_lanes
    row_chunk_size = row_subchunk_size * num_row_subchunks
    block_size = row_chunk_size * num_cores

    recv_sem = sem_ref.at[0]

    copy_start = pltpu.make_async_copy(start_ref, start_vmem_ref.at[:1], recv_sem)
    copy_end = pltpu.make_async_copy(end_ref, end_vmem_ref.at[:1], recv_sem)
    copy_start.start()
    copy_end.start()
    copy_start.wait()
    copy_end.wait()

    start = start_vmem_ref[...][0]
    end = end_vmem_ref[...][0]

    block_start = start // block_size
    block_end = pl.cdiv(end, block_size)
    num_blocks = block_end - block_start
    num_blocks = jnp.where(end <= start, 0, num_blocks)

    num_cols = pl.cdiv(hidden_size, col_size)

    dtype = out_hbm_ref.dtype
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits

    core_index = lax.axis_index((core_axis_name, subcore_axis_name))

    # SparseCore `.bitcast()` leverages hardware Row-Packing for
    # 16-bit -> 32-bit conversion.
    # The logical row count halves, while physical column dimensions remain unchanged.
    in_hbm_i32 = cast(_BitcastableRef, in_hbm_ref).bitcast(jnp.int32)
    out_hbm_i32 = cast(_BitcastableRef, out_hbm_ref).bitcast(jnp.int32)

    num_phys_cols = col_size

    # The outer pipeline runs on the Vector Core, hoisting the integer arithmetic
    # required to decode the row-packed indices. This prevents scalar-core instruction
    # starvation during the execution of the indirect `in_specs` block lambdas.

    # TODO(guoweij): The nested `emit_pipeline` design creates a pipeline bubble
    # (DMA wait) when the inner pipeline empties and restarts with new indices. This is
    # a known high-level API limitation, currently amortized by setting a large
    # num_row_subchunks and shouldn't be an issue for most use cases. We should still
    # monitor the bubble's impact on E2E performance and, if needed, manually
    # reimplement this using primitive operations to eliminate the bubble entirely.

    def col_loop(
        col_base: jax.Array,
        gather_ref: jax.Ref,
        out_ref: jax.Ref,
        idx_rem: jax.Array,
        unpack_col_chunk: int,
    ) -> None:
        col_slice = pl.ds(col_base, unpack_col_chunk)
        if packing == 1:
            gather_dt = cast(_BitcastableRef, gather_ref).bitcast(dtype)
            out_dt = cast(_BitcastableRef, out_ref).bitcast(dtype)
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

    def inner_pipeline(
        gather_ref: jax.Ref,
        out_ref: jax.Ref,
        idx_ref: jax.Ref,
        unpack_col_chunk: int,
    ) -> None:
        row_slice = pl.ds(pl.program_id(0) * row_subchunk_size, row_subchunk_size)
        subchunk_idxs = idx_ref[row_slice]
        if packing > 1:
            # Equivalent to `subchunk_idxs % packing`
            idx_rem = jnp.bitwise_and(subchunk_idxs, packing - 1)
        else:
            idx_rem = jnp.zeros_like(subchunk_idxs)

        col_loop_fn = functools.partial(
            col_loop,
            gather_ref=gather_ref,
            out_ref=out_ref,
            idx_rem=idx_rem,
            unpack_col_chunk=unpack_col_chunk,
        )
        plsc.parallel_loop(0, num_phys_cols, step=unpack_col_chunk)(col_loop_fn)

    def inner_dma(gather_ref: jax.Ref, b_global: jax.Array) -> None:
        # copy_mode="dma": write gathered 32-bit rows from VMEM to HBM directly
        # with no vector copy/unpack (used for 32-bit packed FP8 rows).
        # Wait synchronously so HBM drain completes before emit_pipeline reuses
        # gather_ref's double-buffered VMEM slot.
        r = pl.program_id(0)
        col_id = pl.program_id(1)
        row0 = (
            (b_global * num_cores + core_index) * num_row_subchunks + r
        ) * row_subchunk_size
        copy = pltpu.make_async_copy(
            gather_ref,
            out_hbm_i32.at[
                pl.ds(pl.multiple_of(row0, row_subchunk_size), row_subchunk_size),
                pl.ds(pl.multiple_of(col_id * num_phys_cols, 128), num_phys_cols),
            ],
            recv_sem,
        )
        copy.start()
        copy.wait()

    def outer_pipeline_dma(idx_ref: jax.Ref) -> None:
        b_global = pl.program_id(0) + block_start

        def _dma_in_index_map(
            r: jax.Array, col_id: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return (
                idx_ref[pl.ds(r * row_subchunk_size, row_subchunk_size)],
                col_id,
            )

        pltpu.emit_pipeline(
            functools.partial(inner_dma, b_global=b_global),
            grid=(num_row_subchunks, num_cols),
            in_specs=pl.BlockSpec(
                (pl.Indirect(row_subchunk_size), num_phys_cols),
                _dma_in_index_map,
            ),
        )(in_hbm_i32)

    def outer_pipeline(idx_ref: jax.Ref) -> None:
        b = pl.program_id(0)
        b_global = b + block_start

        unpack_col_chunk = 128
        assert num_phys_cols % unpack_col_chunk == 0
        shift_amount = packing.bit_length() - 1

        def _in_index_map(
            r: jax.Array, col_id: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return (
                jnp.bitwise_right_shift(
                    idx_ref[pl.ds(r * row_subchunk_size, row_subchunk_size)],
                    shift_amount,
                ),
                col_id,
            )

        def _out_index_map(
            r: jax.Array, col_id: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return (
                (b_global * num_cores + core_index) * num_row_subchunks + r,
                col_id,
            )

        pltpu.emit_pipeline(
            functools.partial(
                inner_pipeline, idx_ref=idx_ref, unpack_col_chunk=unpack_col_chunk
            ),
            grid=(num_row_subchunks, num_cols),
            in_specs=pl.BlockSpec(
                (pl.Indirect(row_subchunk_size), num_phys_cols),
                _in_index_map,
            ),
            out_specs=pl.BlockSpec(
                (row_subchunk_size // packing, num_phys_cols),
                _out_index_map,
            ),
        )(in_hbm_i32, out_hbm_i32)

    def _outer_index_map(b: jax.Array) -> tuple[jax.Array]:
        return ((b + block_start) * num_cores + core_index,)

    pltpu.emit_pipeline(
        outer_pipeline_dma if copy_mode == "dma" else outer_pipeline,
        grid=(num_blocks,),
        in_specs=pl.BlockSpec(
            (row_chunk_size,),
            _outer_index_map,
        ),
    )(indices_hbm_ref)


class _SparseCoreInfoLike(Protocol):
    @property
    def num_lanes(self) -> int: ...

    @property
    def num_cores(self) -> int: ...

    @property
    def num_subcores(self) -> int: ...


def _gather_blocking(out_size: int, sc_info: _SparseCoreInfoLike) -> tuple[int, int]:
    """Return ``(num_row_subchunks, block_size)`` for ``ragged_gather_v2``."""
    base_block_size = sc_info.num_lanes * sc_info.num_cores * sc_info.num_subcores
    # Calculate ideal num_row_subchunks to avoid too much padding overhead.
    num_row_subchunks = max(
        1, min(4, (out_size + base_block_size - 1) // base_block_size)
    )
    return num_row_subchunks, base_block_size * num_row_subchunks


def padded_gather_rows(out_size: int) -> int:
    """Row count returned by ``ragged_gather_v2(..., trim_rows=False)``."""
    sc_info = get_sparse_core_info()
    if sc_info is None:
        return out_size
    _, block_size = _gather_blocking(out_size, sc_info)
    return ((out_size + block_size - 1) // block_size) * block_size


@functools.partial(jax.jit, static_argnames=("trim_rows", "copy_mode"))
def ragged_gather_v2(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    trim_rows: bool = True,
    *,
    copy_mode: str = "vector",
) -> jax.Array:
    """Perform gather on indices within dynamic array start and end using BlockSpec.

    The kernel writes whole row blocks covering ``[start, end)``.
    ``trim_rows=False`` returns them untrimmed (tail slots within the last
    written block past ``indices.size`` read ``x[0]``), which spares the copy
    that trimming a large output costs when the consumer never reads them.
    ``copy_mode="dma"`` writes gathered 32-bit blocks directly to HBM by DMA
    with no vector copy/unpack (used for 32-bit packed FP8 rows)."""

    assert x.ndim == 2, "Ragged gather only supports 2d inputs."
    assert indices.ndim == 1, "Ragged gather only supports 1d indices."
    if copy_mode not in ("vector", "dma"):
        raise ValueError(f"copy_mode={copy_mode!r}: expected 'vector' or 'dma'")

    if jnp.isscalar(start):
        start = start[None]
    if jnp.isscalar(end):
        end = end[None]

    dtype = x.dtype
    if dtype not in (jnp.bfloat16, jnp.float32, jnp.int8, jnp.int4):
        raise ValueError(f"dtype must be f32, bf16, int8, or int4, but got {dtype}")
    if copy_mode == "dma" and dtype != jnp.float32:
        raise ValueError(f"copy_mode='dma' requires float32 input, got {dtype}")

    sc_info = get_sparse_core_info()
    if sc_info is None:
        return x[indices]

    hidden_size = x.shape[-1]
    out_size = indices.size

    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    col_size = calculate_col_size(hidden_size, packing)

    aligned_hidden_size = ((hidden_size + col_size - 1) // col_size) * col_size

    num_row_subchunks, block_size = _gather_blocking(out_size, sc_info)

    out_pad_size = ((out_size + block_size - 1) // block_size) * block_size - out_size
    indices = jnp.pad(indices, ((0, out_pad_size)))

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        functools.partial(
            main_kernel_v2,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_row_subchunks=num_row_subchunks,
            copy_mode=copy_mode,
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
            pltpu.SemaphoreType.DMA((1,)),
        ],
        mesh=vector_mesh,
        name="sc_ragged_gather_v2-dma" if copy_mode == "dma" else "sc_ragged_gather_v2",
    )(start, end, x, indices)
    return out[:out_size, :hidden_size] if trim_rows else out[:, :hidden_size]
