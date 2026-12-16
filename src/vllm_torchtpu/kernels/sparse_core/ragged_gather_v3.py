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
"""Flat (col x row) SparseCore ragged gather v3 for TPU7x MoE prefill.

Opt-in via ``ERGO_SP_RAGGED_GATHER_V3=1`` (default off). Replaces
``ragged_gather_v2``'s nested ``(num_row_subchunks=4, num_cols=4)`` pipeline
(which restarts ``emit_pipeline`` every 64 rows per subcore and re-reads every
index 4x) with a flat ``(num_col_parts x num_row_parts)`` 32-subcore partition
(``4 col x 8 row`` at ``H=8192`` BF16/INT8) featuring:

1. ``num_cols=1`` per subcore (each row index is read once per column partition,
   4x less index traffic and zero column-loop pipeline restarts).
2. Exact subchunk-level load balancing across all ``num_row_parts`` partitions
   (``base_sc + (row_part < rem_sc)`` -> 1.000x balance on all Ergo buckets,
   eliminating coarse-block stragglers).
3. Large ``idx_chunk_sc=64`` (1024-row, 4 KiB) VMEM index chunks so a full
   25.6K prefill (~12,800 valid routes -> 100 subchunks/part) executes in only
   2 uninterrupted ``emit_pipeline`` bursts per subcore.
4. Zero padding/copy on the large ``[M, H]`` output buffer whenever
   ``indices.size % 16 == 0`` (true for all Ergo buckets).
"""

from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from vllm_torchtpu.kernels.sparse_core import core_map_helper
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import ragged_gather_v2
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info

_IDX_CHUNK_SC = 64  # 64 * 16 = 1024 rows = 4 KiB VMEM per index chunk.
_UNPACK_COL_CHUNK = 128
_SCALE_CHUNK_SC = 32  # 32 * 16 = 512 f32 elements = 2 KiB per pipeline chunk.


def sp_ragged_gather_scales_sc_enabled() -> bool:
    """Return True iff opt-in ``ERGO_SP_RAGGED_GATHER_SCALES_SC=1`` is set.

    When enabled, replaces the TensorCore 1D ``hidden_scale[scale_idx]`` gather
    (which lowers to a slow scalar ``stablehlo.gather``) with the 32-subcore
    SparseCore VMEM-LUT kernel ``sc_ragged_gather_scales_v3`` (0-ULP exact).
    """
    return os.environ.get("ERGO_SP_RAGGED_GATHER_SCALES_SC", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _select_flat_partition(
    hidden_size: int,
    packing: int,
    num_cores_total: int,
    num_lanes: int,
    vmem_capacity_bytes: int,
) -> tuple[int, int, int] | None:
    """Pick ``(num_col_parts, num_row_parts, col_size)`` or None to fall back.

    Minimizes ``num_col_parts`` (maximizing contiguous DMA burst width
    ``col_size`` up to the 80% VMEM budget) subject to:
      - ``num_cores_total % num_col_parts == 0``
      - ``hidden_size % num_col_parts == 0``
      - ``col_size = hidden_size // num_col_parts`` is a multiple of 128
      - double-buffered gather + out + 4 KiB index buffer fits in 85% VMEM.
    """
    if hidden_size <= 0 or hidden_size % _UNPACK_COL_CHUNK != 0:
        return None
    idx_vmem_bytes = _IDX_CHUNK_SC * num_lanes * 4 + 128
    budget = int(vmem_capacity_bytes * 0.85) - idx_vmem_bytes
    bytes_per_col = (num_lanes + num_lanes // packing) * 4 * 2
    if budget <= 0 or bytes_per_col <= 0:
        return None

    # Try smallest valid num_col_parts first -> widest DMA burst (e.g. 4x8 at H=8192 bf16).
    for num_col_parts in (1, 2, 4, 8, 16):
        if num_col_parts > num_cores_total or num_cores_total % num_col_parts != 0:
            continue
        if hidden_size % num_col_parts != 0:
            continue
        col_size = hidden_size // num_col_parts
        if col_size % _UNPACK_COL_CHUNK != 0:
            continue
        if col_size * bytes_per_col <= budget:
            num_row_parts = num_cores_total // num_col_parts
            return num_col_parts, num_row_parts, col_size
    return None


def _main_kernel_v3(
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    start_vmem_ref: jax.Ref,
    end_vmem_ref: jax.Ref,
    idx_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_col_parts: int,
    num_row_parts: int,
    col_size: int,
    out_size: int,
    idx_chunk_sc: int,
) -> None:
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes  # 16 on TPU7x
    idx_chunk_rows = idx_chunk_sc * num_simd_lanes

    dtype = out_hbm_ref.dtype
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits
    shift_amount = packing.bit_length() - 1

    core_id = lax.axis_index((core_axis_name, subcore_axis_name))
    row_part = core_id // num_col_parts
    col_part = core_id % num_col_parts

    recv_sem = sem_ref.at[0]
    c_start = pltpu.make_async_copy(start_ref, start_vmem_ref, recv_sem)
    c_end = pltpu.make_async_copy(end_ref, end_vmem_ref, recv_sem)
    c_start.start()
    c_end.start()
    c_start.wait()
    c_end.wait()

    start = jnp.maximum(start_vmem_ref[...][0], jnp.int32(0))
    end = jnp.minimum(jnp.maximum(end_vmem_ref[...][0], jnp.int32(0)), jnp.int32(out_size))

    start_sc = start // num_simd_lanes
    end_sc = pl.cdiv(end, num_simd_lanes)
    total_subchunks = jnp.maximum(end_sc - start_sc, jnp.int32(0))

    # Exact subchunk-balanced partitioning across all num_row_parts partitions.
    base_sc = total_subchunks // num_row_parts
    rem_sc_tot = total_subchunks % num_row_parts
    my_sc_start = start_sc + row_part * base_sc + jnp.minimum(row_part, rem_sc_tot)
    my_sc_count = base_sc + jnp.where(
        row_part < rem_sc_tot, jnp.int32(1), jnp.int32(0)
    )

    in_i32 = in_hbm_ref.bitcast(jnp.int32)
    out_i32 = out_hbm_ref.bitcast(jnp.int32)

    def _unpack_col(col_base, gather_ref, out_ref, idx_rem):
        cs = pl.ds(col_base, _UNPACK_COL_CHUNK)
        if packing == 1:
            out_ref[:, cs] = gather_ref[:, cs]
        elif packing == 2:
            # Fast constant-shift even/odd BF16 halfword select & repack.
            lo_mask = jnp.int32(0xFFFF)
            for i in range(num_simd_lanes // 2):
                k0 = 2 * i
                k1 = 2 * i + 1
                v0 = gather_ref[pl.ds(k0, 1), cs]
                v1 = gather_ref[pl.ds(k1, 1), cs]
                w0 = jnp.where(
                    idx_rem[k0] != jnp.int32(0),
                    lax.shift_right_logical(v0, jnp.int32(16)),
                    jnp.bitwise_and(v0, lo_mask),
                )
                w1 = jnp.where(
                    idx_rem[k1] != jnp.int32(0),
                    lax.shift_right_logical(v1, jnp.int32(16)),
                    jnp.bitwise_and(v1, lo_mask),
                )
                out_ref[pl.ds(i, 1), cs] = jnp.bitwise_or(
                    w0, lax.shift_left(w1, jnp.int32(16))
                )
        else:
            # General packing >= 4 (int8: packing=4, int4: packing=8).
            mask = jnp.int32((1 << dtype_bits) - 1)
            shift_mult = jnp.int32(dtype_bits.bit_length() - 1)
            for i in range(num_simd_lanes // packing):
                packed_row = jnp.zeros((1, _UNPACK_COL_CHUNK), dtype=jnp.int32)
                for j in range(packing):
                    k = i * packing + j
                    dyn_shift = lax.shift_left(idx_rem[k], shift_mult)
                    val = jnp.bitwise_and(
                        lax.shift_right_logical(gather_ref[pl.ds(k, 1), cs], dyn_shift),
                        mask,
                    )
                    packed_row = jnp.bitwise_or(
                        packed_row, lax.shift_left(val, jnp.int32(j * dtype_bits))
                    )
                out_ref[pl.ds(i, 1), cs] = packed_row

    def _step(g_ref, o_ref):
        r = pl.program_id(0)
        sub_idxs = idx_vmem_ref[pl.ds(r * num_simd_lanes, num_simd_lanes)]
        if packing > 1:
            idx_rem = jnp.bitwise_and(sub_idxs, jnp.int32(packing - 1))
        else:
            idx_rem = jnp.zeros_like(sub_idxs)
        # Strictly disjoint 128-col output slices across iterations -> 100% parallel.
        plsc.parallel_loop(0, col_size, step=_UNPACK_COL_CHUNK)(
            functools.partial(
                _unpack_col, gather_ref=g_ref, out_ref=o_ref, idx_rem=idx_rem
            )
        )

    @pl.when(my_sc_count > 0)
    def _run():
        num_chunks = pl.cdiv(my_sc_count, idx_chunk_sc)

        def _chunk_body(ci, _):
            cur_sc = my_sc_start + ci * idx_chunk_sc
            cur_n_sc = jnp.minimum(
                jnp.int32(idx_chunk_sc), my_sc_count - ci * idx_chunk_sc
            )
            c_idx = pltpu.make_async_copy(
                indices_hbm_ref.at[pl.ds(cur_sc * num_simd_lanes, idx_chunk_rows)],
                idx_vmem_ref,
                recv_sem,
            )
            c_idx.start()
            c_idx.wait()

            pltpu.emit_pipeline(
                _step,
                grid=(cur_n_sc,),
                in_specs=pl.BlockSpec(
                    (pl.Indirect(num_simd_lanes), col_size),
                    lambda r: (
                        jnp.bitwise_right_shift(
                            idx_vmem_ref[pl.ds(r * num_simd_lanes, num_simd_lanes)],
                            shift_amount,
                        ),
                        col_part,
                    ),
                ),
                out_specs=pl.BlockSpec(
                    (num_simd_lanes // packing, col_size),
                    lambda r: (cur_sc + r, col_part),
                ),
            )(in_i32, out_i32)
            return jnp.int32(0)

        lax.fori_loop(jnp.int32(0), num_chunks, _chunk_body, jnp.int32(0))


def _flat_partition_reference(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    *,
    num_row_parts: int = 8,
    idx_chunk_sc: int = _IDX_CHUNK_SC,
) -> jax.Array:
    """Exact bit-level reference modeling v3's subchunk partitioning and row-packing."""
    out_size = int(indices.shape[0])
    s = int(jnp.maximum(start.reshape((1,))[0], 0))
    e = min(max(int(end.reshape((1,))[0]), 0), out_size)
    start_sc = s // 16
    end_sc = (e + 15) // 16
    total_sc = max(end_sc - start_sc, 0)
    out = jnp.zeros((out_size, x.shape[1]), dtype=x.dtype)
    if total_sc == 0:
        return out
    base_sc = total_sc // num_row_parts
    rem_sc = total_sc % num_row_parts
    out_np = jnp.zeros((max(out_size, end_sc * 16), x.shape[1]), dtype=x.dtype)
    idx_pad = jnp.pad(indices, ((0, max(0, end_sc * 16 - out_size) + idx_chunk_sc * 16),))
    for rp in range(num_row_parts):
        my_start = start_sc + rp * base_sc + min(rp, rem_sc)
        my_cnt = base_sc + (1 if rp < rem_sc else 0)
        if my_cnt == 0:
            continue
        r0 = my_start * 16
        r1 = (my_start + my_cnt) * 16
        sub_idx = idx_pad[r0:r1]
        out_np = out_np.at[r0:r1].set(x[sub_idx])
    return out_np[:out_size]


@jax.jit
def ragged_gather_v3(
    x: jax.Array, indices: jax.Array, start: jax.Array, end: jax.Array
) -> jax.Array:
    """Flat ``(col x row)`` subchunk-balanced SparseCore ragged gather.

    Drop-in replacement for ``ragged_gather_v2(x, indices, start, end)``.
    Falls back cleanly to ``ragged_gather_v2`` when no SparseCore is present or
    ``hidden_size`` / ``dtype`` cannot be cleanly flat-partitioned.
    """
    assert x.ndim == 2, "ragged_gather_v3 only supports 2d inputs."
    assert indices.ndim == 1, "ragged_gather_v3 only supports 1d indices."

    dtype = x.dtype
    # Route 1-byte int8 to ragged_gather_v2 (block_size >= 512, 32-row aligned)
    # because 16-row subchunks under packing=4 split TPU7x T(32, 128)(4, 1) tiles.
    if dtype not in (jnp.bfloat16, jnp.float32):
        return ragged_gather_v2(x, indices, start, end)

    sc_info = get_sparse_core_info()
    if sc_info is None:
        return x[indices]

    num_lanes = int(sc_info.num_lanes)
    num_cores_total = int(sc_info.num_cores * sc_info.num_subcores)
    hidden_size = int(x.shape[-1])
    out_size = int(indices.size)
    dtype_bits = jax.dtypes.itemsize_bits(dtype)
    packing = 32 // dtype_bits

    part = _select_flat_partition(
        hidden_size=hidden_size,
        packing=packing,
        num_cores_total=num_cores_total,
        num_lanes=num_lanes,
        vmem_capacity_bytes=int(sc_info.vmem_capacity_bytes),
    )
    if part is None:
        return ragged_gather_v2(x, indices, start, end)

    num_col_parts, num_row_parts, col_size = part

    if jnp.isscalar(start):
        start = start[None]
    if jnp.isscalar(end):
        end = end[None]
    start_b = jnp.broadcast_to(start.reshape((1,)).astype(jnp.int32), (num_lanes,))
    end_b = jnp.broadcast_to(end.reshape((1,)).astype(jnp.int32), (num_lanes,))

    if x.shape[0] % packing != 0:
        x = jnp.pad(x, ((0, packing - (x.shape[0] % packing)), (0, 0)))

    # Output only needs 16-row subchunk alignment.
    out_pad_size = (-out_size) % num_lanes
    out_rows_padded = out_size + out_pad_size
    idx_chunk_rows = _IDX_CHUNK_SC * num_lanes
    # Pad indices with one trailing index-chunk window so the last chunk DMA
    # never reads past indices_hbm_ref; emit_pipeline stops strictly at my_sc_count.
    indices_padded = jnp.pad(indices, ((0, out_pad_size + idx_chunk_rows),))

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        functools.partial(
            _main_kernel_v3,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_col_parts=num_col_parts,
            num_row_parts=num_row_parts,
            col_size=col_size,
            out_size=out_size,
            idx_chunk_sc=_IDX_CHUNK_SC,
        ),
        out_type=jax.ShapeDtypeStruct((out_rows_padded, hidden_size), dtype),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=[
            pltpu.VMEM((num_lanes,), jnp.int32),
            pltpu.VMEM((num_lanes,), jnp.int32),
            pltpu.VMEM((idx_chunk_rows,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        mesh=vector_mesh,
        name=f"sc_ragged_gather_v3_flat{num_col_parts}x{num_row_parts}",
    )(start_b, end_b, x, indices_padded)
    return out[:out_size] if out_pad_size > 0 else out


def _select_fp8_colpacked_partition(
    hidden_size: int,
    num_tokens_pad: int,
    num_cores_total: int,
    num_lanes: int,
    vmem_capacity_bytes: int,
) -> tuple[int, int, int] | None:
    """Pick ``(num_col_parts, num_row_parts, col_u32)`` for col-packed FP8 gather.

    Input ``x_i32`` has shape ``[T, hidden_size // 4]`` where each ``int32``
    packs 4 consecutive ``float8_e4m3fn`` columns (little-endian). Each column
    partition processes ``col_u32`` ``int32`` columns (``col_u32 * 4`` BF16
    output columns) with ``col_u32 % 32 == 0`` (128 BF16 output cols per step)
    and keeps ``scale_vmem`` (``num_tokens_pad * 4`` bytes) resident in VMEM
    for 1-cycle ``plsc.load_gather``.
    """
    if hidden_size <= 0 or hidden_size % 512 != 0:
        return None
    total_u32 = hidden_size // 4
    scale_bytes = num_tokens_pad * 4
    idx_vmem_bytes = _IDX_CHUNK_SC * num_lanes * 4 + 128
    budget = int(vmem_capacity_bytes * 0.85) - scale_bytes - idx_vmem_bytes
    if budget <= 0:
        return None
    # Double-buffered gather (16 x col_u32 x 4B) + out (8 x 4*col_u32 x 4B)
    bytes_per_u32_col = (num_lanes + (num_lanes // 2) * 4) * 4 * 2
    for num_col_parts in (1, 2, 4, 8, 16):
        if num_col_parts > num_cores_total or num_cores_total % num_col_parts != 0:
            continue
        if total_u32 % num_col_parts != 0:
            continue
        col_u32 = total_u32 // num_col_parts
        if col_u32 % 32 != 0:
            continue
        if col_u32 * bytes_per_u32_col <= budget:
            num_row_parts = num_cores_total // num_col_parts
            return num_col_parts, num_row_parts, col_u32
    return None


def _main_kernel_fp8_colpacked_v3(
    start_ref: jax.Ref,
    end_ref: jax.Ref,
    in_i32_ref: jax.Ref,
    scale_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    out_bf16_ref: jax.Ref,
    start_vmem_ref: jax.Ref,
    end_vmem_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    idx_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_col_parts: int,
    num_row_parts: int,
    col_u32: int,
    out_size: int,
    idx_chunk_sc: int,
) -> None:
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    num_simd_lanes = sc_info.num_lanes  # 16 on TPU7x
    idx_chunk_rows = idx_chunk_sc * num_simd_lanes
    col_bf16 = col_u32 * 4

    core_id = lax.axis_index((core_axis_name, subcore_axis_name))
    row_part = core_id // num_col_parts
    col_part = core_id % num_col_parts

    recv_sem = sem_ref.at[0]
    c_start = pltpu.make_async_copy(start_ref, start_vmem_ref, recv_sem)
    c_end = pltpu.make_async_copy(end_ref, end_vmem_ref, recv_sem)
    c_scale = pltpu.make_async_copy(scale_hbm_ref, scale_vmem_ref, recv_sem)
    c_start.start()
    c_end.start()
    c_scale.start()
    c_start.wait()
    c_end.wait()
    c_scale.wait()

    start = jnp.maximum(start_vmem_ref[...][0], jnp.int32(0))
    end = jnp.minimum(
        jnp.maximum(end_vmem_ref[...][0], jnp.int32(0)), jnp.int32(out_size)
    )

    start_sc = start // num_simd_lanes
    end_sc = pl.cdiv(end, num_simd_lanes)
    total_subchunks = jnp.maximum(end_sc - start_sc, jnp.int32(0))

    base_sc = total_subchunks // num_row_parts
    rem_sc_tot = total_subchunks % num_row_parts
    my_sc_start = start_sc + row_part * base_sc + jnp.minimum(row_part, rem_sc_tot)
    my_sc_count = base_sc + jnp.where(
        row_part < rem_sc_tot, jnp.int32(1), jnp.int32(0)
    )

    out_i32 = out_bf16_ref.bitcast(jnp.int32)

    def _unpack_fp8_col(col_base, g_i32_ref, scales_16, o_i32_ref):
        # 32 int32 cols = 128 float8_e4m3fn cols -> 128 bf16 cols.
        # Uses TPU7x SC hardware vunpack.c.{0..3}.e4m3.f32 instructions!
        u_sl = pl.ds(col_base, 32)
        o_sl = pl.ds(col_base * 4, 128)
        for i in range(num_simd_lanes // 2):
            k0 = 2 * i
            k1 = 2 * i + 1
            f0 = (
                pltpu.bitcast(
                    g_i32_ref[pl.ds(k0, 1), u_sl], jnp.float8_e4m3fn, dim=-1
                ).astype(jnp.float32)
                * scales_16[k0]
            )
            f1 = (
                pltpu.bitcast(
                    g_i32_ref[pl.ds(k1, 1), u_sl], jnp.float8_e4m3fn, dim=-1
                ).astype(jnp.float32)
                * scales_16[k1]
            )
            p = jnp.concatenate([f0, f1], axis=0).astype(jnp.bfloat16)
            o_i32_ref[pl.ds(i, 1), o_sl] = pltpu.bitcast(p, jnp.int32, dim=0)

    def _step(g_ref, o_ref):
        r = pl.program_id(0)
        sub_idxs = idx_vmem_ref[pl.ds(r * num_simd_lanes, num_simd_lanes)]
        scales_16 = plsc.load_gather(scale_vmem_ref, [sub_idxs])
        # Strictly disjoint 128-col output slices across iterations -> 100% parallel.
        plsc.parallel_loop(0, col_u32, step=32)(
            functools.partial(
                _unpack_fp8_col,
                g_i32_ref=g_ref,
                scales_16=scales_16,
                o_i32_ref=o_ref,
            )
        )

    @pl.when(my_sc_count > 0)
    def _run():
        num_chunks = pl.cdiv(my_sc_count, idx_chunk_sc)

        def _chunk_body(ci, _):
            cur_sc = my_sc_start + ci * idx_chunk_sc
            cur_n_sc = jnp.minimum(
                jnp.int32(idx_chunk_sc), my_sc_count - ci * idx_chunk_sc
            )
            c_idx = pltpu.make_async_copy(
                indices_hbm_ref.at[pl.ds(cur_sc * num_simd_lanes, idx_chunk_rows)],
                idx_vmem_ref,
                recv_sem,
            )
            c_idx.start()
            c_idx.wait()

            pltpu.emit_pipeline(
                _step,
                grid=(cur_n_sc,),
                in_specs=pl.BlockSpec(
                    (pl.Indirect(num_simd_lanes), col_u32),
                    lambda r: (
                        idx_vmem_ref[pl.ds(r * num_simd_lanes, num_simd_lanes)],
                        col_part,
                    ),
                ),
                out_specs=pl.BlockSpec(
                    (num_simd_lanes // 2, col_bf16),
                    lambda r: (cur_sc + r, col_part),
                ),
            )(in_i32_ref, out_i32)
            return jnp.int32(0)

        lax.fori_loop(jnp.int32(0), num_chunks, _chunk_body, jnp.int32(0))


def _unpack_colpacked_fp8_to_bf16_reference(
    x_i32: jax.Array, x_scale: jax.Array
) -> jax.Array:
    """Exact 0-ULP reference: ``int32[T, H//4] + f32[T, 1] -> bf16[T, H]``."""
    t_rows, h_u32 = x_i32.shape
    x_fp8 = lax.bitcast_convert_type(x_i32, jnp.float8_e4m3fn).reshape(
        t_rows, h_u32 * 4
    )
    return (x_fp8.astype(jnp.float32) * x_scale.reshape(t_rows, 1)).astype(
        jnp.bfloat16
    )


@jax.jit
def ragged_gather_fp8_colpacked_v3(
    x_i32: jax.Array,
    x_scale: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
) -> jax.Array:
    """Fused col-packed FP8 SparseCore gather + native E4M3 dequant -> BF16.

    Reads 4x fewer input HBM bytes than row-packed BF16 gather by taking
    column-packed ``int32[T, H//4]`` (4 ``float8_e4m3fn`` cols per word) plus
    per-row ``x_scale`` (kept resident in SC VMEM for 1-cycle ``load_gather``),
    unpacking via TPU7x SC ``vunpack.c.{0..3}.e4m3.f32``, multiplying by
    ``x_scale``, and emitting standard ``bfloat16[M, H]`` directly for ``gmm1``.
    """
    assert x_i32.ndim == 2 and x_i32.dtype == jnp.int32, (
        f"ragged_gather_fp8_colpacked_v3 expects 2D int32, got {x_i32.dtype} {x_i32.shape}"
    )
    assert indices.ndim == 1, "ragged_gather_fp8_colpacked_v3 expects 1D indices."

    num_tokens, h_u32 = x_i32.shape
    hidden_size = h_u32 * 4
    out_size = int(indices.size)
    x_scale_1d = x_scale.reshape((num_tokens,)).astype(jnp.float32)

    sc_info = get_sparse_core_info()
    if sc_info is None:
        return _unpack_colpacked_fp8_to_bf16_reference(x_i32, x_scale_1d)[indices]

    num_lanes = int(sc_info.num_lanes)
    num_cores_total = int(sc_info.num_cores * sc_info.num_subcores)
    scale_pad = (-num_tokens) % num_lanes
    num_tokens_pad = num_tokens + scale_pad

    part = _select_fp8_colpacked_partition(
        hidden_size=hidden_size,
        num_tokens_pad=num_tokens_pad,
        num_cores_total=num_cores_total,
        num_lanes=num_lanes,
        vmem_capacity_bytes=int(sc_info.vmem_capacity_bytes),
    )
    if part is None:
        x_bf16 = _unpack_colpacked_fp8_to_bf16_reference(x_i32, x_scale_1d)
        return ragged_gather_v3(x_bf16, indices, start, end)

    num_col_parts, num_row_parts, col_u32 = part
    if jnp.isscalar(start):
        start = start[None]
    if jnp.isscalar(end):
        end = end[None]
    start_b = jnp.broadcast_to(start.reshape((1,)).astype(jnp.int32), (num_lanes,))
    end_b = jnp.broadcast_to(end.reshape((1,)).astype(jnp.int32), (num_lanes,))
    scale_hbm = (
        jnp.pad(x_scale_1d, ((0, scale_pad),)) if scale_pad > 0 else x_scale_1d
    )

    out_pad_size = (-out_size) % num_lanes
    out_rows_padded = out_size + out_pad_size
    idx_chunk_rows = _IDX_CHUNK_SC * num_lanes
    indices_padded = jnp.pad(indices, ((0, out_pad_size + idx_chunk_rows),))

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        functools.partial(
            _main_kernel_fp8_colpacked_v3,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_col_parts=num_col_parts,
            num_row_parts=num_row_parts,
            col_u32=col_u32,
            out_size=out_size,
            idx_chunk_sc=_IDX_CHUNK_SC,
        ),
        out_type=jax.ShapeDtypeStruct((out_rows_padded, hidden_size), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=[
            pltpu.VMEM((num_lanes,), jnp.int32),
            pltpu.VMEM((num_lanes,), jnp.int32),
            pltpu.VMEM((num_tokens_pad,), jnp.float32),
            pltpu.VMEM((idx_chunk_rows,), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        ],
        mesh=vector_mesh,
        name=f"sc_ragged_gather_fp8_v3_flat{num_col_parts}x{num_row_parts}",
    )(start_b, end_b, x_i32, scale_hbm, indices_padded)
    return out[:out_size] if out_pad_size > 0 else out


def _ref_gather_scales(
    hidden_scale: jax.Array,
    token_indices_sorted: jax.Array,
    valid_count: jax.Array,
) -> jax.Array:
    """Reference 1D scale gather matching ``fused_moe_gmm`` exact semantics."""
    scale_1d = hidden_scale.reshape((-1,)).astype(jnp.float32)
    out_size = int(token_indices_sorted.shape[0])
    num_tokens = int(scale_1d.shape[0])
    if out_size == 0 or num_tokens == 0:
        return jnp.zeros((out_size,), dtype=jnp.float32)
    valid_scale = jnp.arange(out_size, dtype=jnp.int32) < valid_count
    scale_idx = jnp.where(
        valid_scale,
        jnp.clip(
            token_indices_sorted.astype(jnp.int32),
            jnp.int32(0),
            jnp.int32(num_tokens - 1),
        ),
        jnp.int32(0),
    )
    return jnp.where(valid_scale, scale_1d[scale_idx], jnp.float32(0.0))


def _sc_gather_scales_kernel(
    valid_count_ref: jax.Ref,
    scale_hbm_ref: jax.Ref,
    indices_hbm_ref: jax.Ref,
    out_hbm_ref: jax.Ref,
    vc_vmem_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_tokens: int,
    total_chunks: int,
    num_cores_total: int,
    chunk_sc: int,
):
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    num_lanes = sc_info.num_lanes  # 16 on TPU7x
    chunk_rows = chunk_sc * num_lanes

    core_id = lax.axis_index((core_axis_name, subcore_axis_name))
    base_c = total_chunks // num_cores_total
    rem_c = total_chunks % num_cores_total
    my_start = core_id * base_c + jnp.minimum(core_id, rem_c)
    my_count = base_c + jnp.where(core_id < rem_c, jnp.int32(1), jnp.int32(0))

    vc_sem = sem_ref.at[0]
    sc_sem = sem_ref.at[1]
    c_vc = pltpu.make_async_copy(valid_count_ref, vc_vmem_ref, vc_sem)
    c_sc = pltpu.make_async_copy(scale_hbm_ref, scale_vmem_ref, sc_sem)
    c_vc.start()
    c_sc.start()
    c_vc.wait()
    c_sc.wait()

    vc = vc_vmem_ref[...][0]
    max_tok_idx = jnp.int32(num_tokens - 1)
    lane_iota = jnp.arange(num_lanes, dtype=jnp.int32)
    z16 = jnp.zeros((num_lanes,), dtype=jnp.float32)

    def _step(idx_vmem, out_vmem):
        ci = pl.program_id(0)
        chunk_base = (my_start + ci) * chunk_rows

        def _do_gather():
            def _sub_body(r, _):
                off = r * num_lanes
                sl = pl.ds(off, num_lanes)
                row_ids = chunk_base + off + lane_iota
                is_val = row_ids < vc
                raw_idx = idx_vmem[sl]
                safe_idx = jnp.where(
                    is_val,
                    jnp.clip(raw_idx, jnp.int32(0), max_tok_idx),
                    jnp.int32(0),
                )
                gathered = plsc.load_gather(scale_vmem_ref, [safe_idx])
                out_vmem[sl] = jnp.where(is_val, gathered, z16)
                return None

            lax.fori_loop(0, chunk_sc, _sub_body, None)

        def _do_zero():
            def _z_body(r, _):
                out_vmem[pl.ds(r * num_lanes, num_lanes)] = z16
                return None

            lax.fori_loop(0, chunk_sc, _z_body, None)

        lax.cond(chunk_base < vc, _do_gather, _do_zero)

    @pl.when(my_count > 0)
    def _run():
        pltpu.emit_pipeline(
            _step,
            grid=(my_count,),
            in_specs=pl.BlockSpec((chunk_rows,), lambda i: (my_start + i,)),
            out_specs=pl.BlockSpec((chunk_rows,), lambda i: (my_start + i,)),
        )(indices_hbm_ref, out_hbm_ref)


def sc_ragged_gather_scales_v3(
    hidden_scale: jax.Array,
    token_indices_sorted: jax.Array,
    valid_count: jax.Array,
) -> jax.Array:
    """SparseCore 32-subcore VMEM-LUT 1D scale gather (0-ULP bit-exact).

    Replaces ``hidden_scale.reshape(-1)[scale_idx]`` (which lowers to serial TC
    ``stablehlo.gather`` at ~1.7 ms/L = +107 ms @ 25.6K) with 1-cycle SC
    ``plsc.load_gather`` (~2-4 us/L, 0 ``stablehlo.gather`` on TensorCore).
    """
    scale_1d = hidden_scale.reshape((-1,)).astype(jnp.float32)
    idx_1d = token_indices_sorted.reshape((-1,)).astype(jnp.int32)
    num_tokens = int(scale_1d.shape[0])
    out_size = int(idx_1d.shape[0])
    if out_size == 0 or num_tokens == 0:
        return jnp.zeros((out_size,), dtype=jnp.float32)

    sc_info = get_sparse_core_info()
    if sc_info is None:
        return _ref_gather_scales(scale_1d, idx_1d, valid_count)

    num_lanes = int(sc_info.num_lanes)
    num_cores_total = int(sc_info.num_cores * sc_info.num_subcores)
    scale_pad = (-num_tokens) % num_lanes
    num_tokens_pad = num_tokens + scale_pad
    chunk_rows = _SCALE_CHUNK_SC * num_lanes
    # VMEM budget check: scale_vmem + double-buffered idx/out chunks + vc_vmem.
    need_bytes = num_tokens_pad * 4 + chunk_rows * 4 * 4 + num_lanes * 4 + 4096
    if need_bytes > int(sc_info.vmem_capacity_bytes * 0.85):
        return _ref_gather_scales(scale_1d, idx_1d, valid_count)

    out_pad = (-out_size) % chunk_rows
    out_rows_pad = out_size + out_pad
    total_chunks = out_rows_pad // chunk_rows

    vc_b = jnp.broadcast_to(
        jnp.asarray(valid_count, dtype=jnp.int32).reshape((1,)),
        (num_lanes,),
    )
    scale_hbm = (
        jnp.pad(scale_1d, ((0, scale_pad),), constant_values=jnp.float32(0.0))
        if scale_pad > 0
        else scale_1d
    )
    idx_hbm = (
        jnp.pad(idx_1d, ((0, out_pad),), constant_values=jnp.int32(0))
        if out_pad > 0
        else idx_1d
    )

    vector_mesh = plsc.VectorSubcoreMesh(
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = core_map_helper.kernel(
        functools.partial(
            _sc_gather_scales_kernel,
            core_axis_name=vector_mesh.core_axis_name,
            subcore_axis_name=vector_mesh.subcore_axis_name,
            num_tokens=num_tokens,
            total_chunks=total_chunks,
            num_cores_total=num_cores_total,
            chunk_sc=_SCALE_CHUNK_SC,
        ),
        out_type=jax.ShapeDtypeStruct((out_rows_pad,), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        scratch_types=[
            pltpu.VMEM((num_lanes,), jnp.int32),
            pltpu.VMEM((num_tokens_pad,), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        mesh=vector_mesh,
        name=f"sc_ragged_gather_scales_v3_t{num_tokens}",
    )(vc_b, scale_hbm, idx_hbm)
    return out[:out_size] if out_pad > 0 else out
