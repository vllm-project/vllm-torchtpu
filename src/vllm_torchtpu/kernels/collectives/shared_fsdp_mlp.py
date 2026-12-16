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
"""Row-packed int32 <-> uint8 Pallas helpers for transient FSDP weight all-gather."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def fsdp_weight_ag_s32_enabled() -> bool:
    """``ERGO_FSDP_WEIGHT_AG_S32`` (default off): row-packed 32-bit FSDP weight AG.

    Packs local ``uint8`` FP8 weights into row-packed
    ``int32`` via zero-slice Pallas DMA bitcast (``T(32,128)(4,1) == T(8,128)``)
    and packs scale all-gathers to ``>= 544 KiB`` so ``libtpu 0.0.50`` offloads
    all FSDP weight/scale all-gathers asynchronously to SparseCore.
    """
    return _env_flag("ERGO_FSDP_WEIGHT_AG_S32", False)


def fsdp_row_pack_large_tile_enabled() -> bool:
    """``ERGO_FSDP_ROW_PACK_LARGE_TILE`` (default off): 1-2 MiB HBM DMA tiles
    with <=8V inner copy slices for ``pallas_u8_to_rowpacked_i32`` and
    ``pallas_rowpacked_i32_to_u8``.

    Eliminates the 5,120 x 16 KiB HBM DMA stall seen on live TPU7x XProf
    (``ergo_row_i32_to_u8_r16_c256`` = 154.02 ms / 64L on Wqkv), cutting DMA
    count by 64x-128x while preserving ``maxV <= 8V``, ``hwLive <= 16V``,
    ``gt16 == 0``, ``scf.for == 0``, and 0-ULP bit-exact output.
    """
    return _env_flag("ERGO_FSDP_ROW_PACK_LARGE_TILE", False)


def _pick_rowpack_large_tile(
    rows_i32: int, cols: int, max_bytes: int = 2 * 1024 * 1024
) -> tuple[int, int]:
    """Choose large HBM DMA block ``(br_i32, bc)`` <= ``max_bytes``."""
    if cols <= 2048 and cols % 128 == 0:
        bc = cols
    else:
        bc = 128
        for cand in (2048, 1024, 512, 256, 128):
            if cols % cand == 0:
                bc = cand
                break
    br_i32 = 8
    for cand in (256, 128, 64, 32, 16, 8):
        if rows_i32 % cand == 0 and cand * bc * 4 <= max_bytes:
            br_i32 = cand
            break
    return br_i32, bc


def _pick_dma_tile_2d(
    rows: int,
    cols: int,
    *,
    elem_bytes: int,
    row_align: int,
    target_bytes: int = 2 * 1024 * 1024,
) -> tuple[int, int]:
    """Pick large clean ``(br, bc)`` dividing ``(rows, cols)`` with ``br*bc*elem_bytes <= target_bytes``."""
    bc = 128
    for cand_c in (2048, 1024, 640, 512, 256, 128):
        if cols % cand_c == 0:
            bc = cand_c
            break
    max_r = max(row_align, target_bytes // (bc * elem_bytes))
    br = row_align
    for cand_r in (2048, 1024, 512, 256, 128, 64, 32, 16, 8):
        if cand_r >= row_align and cand_r <= max_r and rows % cand_r == 0:
            br = cand_r
            break
    return br, bc


def pallas_rowpacked_i32_to_u8_dma(
    x_i32: jax.Array,
    *,
    rows_i32: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Zero-VPU double-buffered pure-DMA ``int32[R//4, C] -> u8[R, C]`` unpack."""
    r4_in, c = int(x_i32.shape[0]), int(x_i32.shape[1])
    r4 = r4_in if rows_i32 is None else int(rows_i32)
    if (
        x_i32.dtype != jnp.int32
        or r4 <= 0
        or r4 > r4_in
        or r4 % 8 != 0
        or c % 128 != 0
    ):
        raise ValueError(
            f"pallas_rowpacked_i32_to_u8_dma requires int32 with 0<rows_i32<=r4_in, "
            f"rows_i32%8==0, c%128==0, got {x_i32.shape} rows_i32={rows_i32} {x_i32.dtype}"
        )
    br, bc = _pick_dma_tile_2d(r4, c, elem_bytes=4, row_align=8)
    n_c = c // bc
    n_tiles = (r4 // br) * n_c

    def _body(in_hbm, out_hbm, vmem_buf, in_sem, out_sem):
        def _rc(idx: int) -> tuple[int, int]:
            return (idx // n_c) * br, (idx % n_c) * bc

        def _in_cp(idx: int, slot: int):
            r0, c0 = _rc(idx)
            return pltpu.make_async_copy(
                in_hbm.at[pl.ds(r0, br), pl.ds(c0, bc)],
                vmem_buf.at[slot],
                in_sem.at[slot],
            )

        def _out_cp(idx: int, slot: int):
            r0, c0 = _rc(idx)
            return pltpu.make_async_copy(
                vmem_buf.at[slot].bitcast(jnp.uint8),
                out_hbm.at[pl.ds(r0 * 4, br * 4), pl.ds(c0, bc)],
                out_sem.at[slot],
            )

        _in_cp(0, 0).start()
        for t in range(n_tiles):
            s = t & 1
            if t + 1 < n_tiles:
                if t >= 1:
                    _out_cp(t - 1, s ^ 1).wait()
                _in_cp(t + 1, s ^ 1).start()
            _in_cp(t, s).wait()
            _out_cp(t, s).start()
        if n_tiles >= 2:
            _out_cp(n_tiles - 2, (n_tiles - 2) & 1).wait()
        _out_cp(n_tiles - 1, (n_tiles - 1) & 1).wait()

    return pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((r4 * 4, c), jnp.uint8),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((2, br, bc), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        name=f"ergo_row_i32_to_u8_dma_r{br}_c{bc}",
        interpret=interpret,
    )(x_i32)


def pallas_u8_to_rowpacked_i32(
    x_u8: jax.Array,
    *,
    block_rows: int | None = None,
    block_cols: int | None = None,
    large_tile: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Zero-slice ``u8[R, C] -> int32[R//4, C]`` row-pack matching TPU7x ``T(32,128)(4,1)``."""
    r, c = int(x_u8.shape[0]), int(x_u8.shape[1])
    if x_u8.dtype != jnp.uint8 or r % 32 != 0 or c % 128 != 0:
        raise ValueError(
            f"pallas_u8_to_rowpacked_i32 requires uint8 with r%32==0, c%128==0, "
            f"got {x_u8.shape} {x_u8.dtype}"
        )
    use_large = (
        fsdp_row_pack_large_tile_enabled() if large_tile is None else bool(large_tile)
    )
    if use_large and block_rows is None and block_cols is None:
        br_i32, bc = _pick_rowpack_large_tile(r // 4, c)
        br = br_i32 * 4
    else:
        br = (64 if r % 64 == 0 else 32) if block_rows is None else int(block_rows)
        bc = (256 if c % 256 == 0 else 128) if block_cols is None else int(block_cols)
    if br % 32 != 0 or r % br != 0 or bc % 128 != 0 or c % bc != 0:
        raise ValueError(
            f"Invalid block ({br}, {bc}) for shape ({r}, {c})"
        )

    br_i32 = br // 4
    sub_c = 128
    for cand in (512, 256, 128):
        if bc % cand == 0:
            sub_c = cand
            break
    sub_r_i32 = 16 if (br_i32 % 16 == 0 and (16 // 8) * (sub_c // 128) <= 8) else 8

    def _body(in_ref, out_ref):
        in_i32 = in_ref.bitcast(jnp.int32)
        if not use_large and block_rows is None and block_cols is None:
            out_ref[...] = in_i32[...]
            return
        for r0 in range(0, br_i32, sub_r_i32):
            for c0 in range(0, bc, sub_c):
                out_ref[pl.ds(r0, sub_r_i32), pl.ds(c0, sub_c)] = in_i32[
                    pl.ds(r0, sub_r_i32), pl.ds(c0, sub_c)
                ]

    tag = "_lt" if (use_large and block_rows is None and block_cols is None) else ""
    return pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((r // 4, c), jnp.int32),
        grid=(r // br, c // bc),
        in_specs=[pl.BlockSpec((br, bc), lambda ri, ci: (ri, ci))],
        out_specs=pl.BlockSpec((br // 4, bc), lambda ri, ci: (ri, ci)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"ergo_u8_to_row_i32_r{br}_c{bc}{tag}",
        interpret=interpret,
    )(x_u8)


def pallas_rowpacked_i32_to_u8(
    x_i32: jax.Array,
    *,
    rows_i32: int | None = None,
    block_rows: int | None = None,
    block_cols: int | None = None,
    large_tile: bool | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Zero-slice ``int32[R//4, C] -> u8[R, C]`` unpack inverting ``pallas_u8_to_rowpacked_i32``.

    When ``rows_i32`` is provided and strictly smaller than ``x_i32.shape[0]``,
    dispatches directly to ``pallas_rowpacked_i32_to_u8_dma(..., rows_i32=rows_i32)``
    to unpack only the leading ``rows_i32`` packed rows via pure async DMA with
    zero intermediate XLA HBM slice copy (e.g. ``[2056, 10240] -> [8192, 10240]``).
    """
    r4_in = int(x_i32.shape[0])
    if rows_i32 is not None and (int(rows_i32) <= 0 or int(rows_i32) > r4_in):
        raise ValueError(
            f"rows_i32={rows_i32} out of bounds for input rows {r4_in}"
        )
    if (
        block_rows is None
        and block_cols is None
        and rows_i32 is not None
        and int(rows_i32) < r4_in
    ):
        return pallas_rowpacked_i32_to_u8_dma(
            x_i32, rows_i32=rows_i32, interpret=interpret
        )
    if rows_i32 is not None and int(rows_i32) < r4_in:
        x_i32 = x_i32[: int(rows_i32), :]
    r4, c = int(x_i32.shape[0]), int(x_i32.shape[1])
    if x_i32.dtype != jnp.int32 or r4 % 8 != 0 or c % 128 != 0:
        raise ValueError(
            f"pallas_rowpacked_i32_to_u8 requires int32 with r4%8==0, c%128==0, "
            f"got {x_i32.shape} {x_i32.dtype}"
        )
    use_large = (
        fsdp_row_pack_large_tile_enabled() if large_tile is None else bool(large_tile)
    )
    if use_large and block_rows is None and block_cols is None:
        br, bc = _pick_rowpack_large_tile(r4, c)
    else:
        br = (16 if r4 % 16 == 0 else 8) if block_rows is None else int(block_rows)
        bc = (256 if c % 256 == 0 else 128) if block_cols is None else int(block_cols)
    if br % 8 != 0 or r4 % br != 0 or bc % 128 != 0 or c % bc != 0:
        raise ValueError(
            f"Invalid block ({br}, {bc}) for shape ({r4}, {c})"
        )

    sub_c = 128
    for cand in (512, 256, 128):
        if bc % cand == 0:
            sub_c = cand
            break
    sub_r_i32 = 16 if (br % 16 == 0 and (16 // 8) * (sub_c // 128) <= 8) else 8

    def _body(in_ref, out_ref):
        if not use_large and block_rows is None and block_cols is None:
            out_ref[...] = in_ref.bitcast(jnp.uint8)[...]
            return
        # Bitcast destination VMEM ref to int32 so every VMEM copy executes as
        # pure native (8,128) i32 vector.load/vector.store with ZERO i8 vector
        # ops / spurious RMW (fixes the 10.7x per-byte slowdown from i8 VREGs!).
        out_i32 = out_ref.bitcast(jnp.int32)
        for r0 in range(0, br, sub_r_i32):
            for c0 in range(0, bc, sub_c):
                out_i32[pl.ds(r0, sub_r_i32), pl.ds(c0, sub_c)] = in_ref[
                    pl.ds(r0, sub_r_i32), pl.ds(c0, sub_c)
                ]

    tag = "_lt" if (use_large and block_rows is None and block_cols is None) else ""
    return pl.pallas_call(
        _body,
        out_shape=jax.ShapeDtypeStruct((r4 * 4, c), jnp.uint8),
        grid=(r4 // br, c // bc),
        in_specs=[pl.BlockSpec((br, bc), lambda ri, ci: (ri, ci))],
        out_specs=pl.BlockSpec((br * 4, bc), lambda ri, ci: (ri, ci)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        name=f"ergo_row_i32_to_u8_r{br}_c{bc}{tag}",
        interpret=interpret,
    )(x_i32)
