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
"""Pallas DMA page gather/scatter and MXFP4 quant/dequant kernels for host KV offload.

Provides the pure JAX/Pallas device-side page DMA helpers (``page_gather``,
``page_gather_u8``, ``page_scatter``), MXFP4 main-KV and GDN-state transforms,
and JAX kernel entry builders used by ``vllm_torchtpu.offload.fp4``.
"""

# No `from __future__ import annotations`: pallas.jax_op reads the kernels' argument
# types from their annotations.

import numpy as np

# Token row geometry of a main-KV page: 4 head slots x 256 lanes of FP8.
ROW_SLOTS, ROW_LANES = 4, 256
ROW_VALUES = ROW_SLOTS * ROW_LANES
GROUP = 32  # values per scale
PACKED_LANES = ROW_LANES // 2  # two e2m1 nibbles a byte
SCALES_PER_ROW = ROW_VALUES // GROUP  # 32
FP8_MAX = 448.0
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between grid values: a magnitude above threshold i has code > i. A tie
# rounds to the even mantissa (OCP MX round-to-nearest-even): up at 0.75, 1.75 and
# 3.5 (to 1, 2, 4), down at 0.25, 1.25, 2.5 and 5 (to 0, 1, 2, 4).
E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
E2M1_TIE_UP = (False, True, False, True, False, True, False)
SCALE_BIAS = 127

# -- GDN state pages (VLLM_TPU_OFFLOAD_FP4_GDN) -----------------------------------
# A GDN page is rows of 1,024 bytes holding FP32 words in the Mosaic typed view
# (one word a lane, its four bytes over the row's four sublanes):
# 256 FP32 values a row (the SSM state, then the conv state, then padding). MXFP4 of
# a row: 128 packed bytes + 8 scales = 136 B, 13.3% of the row.
GDN_ROW_VALUES = ROW_LANES  # FP32 words a row
GDN_ROW_FP4 = GDN_ROW_VALUES // 2 + GDN_ROW_VALUES // GROUP  # 136


def page_rows(page_bytes: int) -> int:
    if page_bytes % ROW_VALUES:
        raise ValueError(
            f"VLLM_TPU_OFFLOAD_FP4: a main-KV page of {page_bytes} B is not whole "
            f"{ROW_VALUES}-byte token rows"
        )
    rows = page_bytes // ROW_VALUES
    if rows % 32:
        raise ValueError(
            f"VLLM_TPU_OFFLOAD_FP4: {rows} rows a page is not a multiple of 32"
        )
    return rows


def packed_rows(rows: int) -> int:
    """1,024-byte rows the MXFP4 bytes of a ``rows``-row page fill (544 B/row)."""
    return rows * (ROW_VALUES // 2 + SCALES_PER_ROW) // ROW_VALUES


def stage_rows(rows: int) -> int:
    """Rows of one staging slot (the page writer DMAs whole slots: no tile padding)."""
    return packed_rows(rows)


def fp4_page_bytes(page_bytes: int) -> int:
    """Host bytes of one main-KV page in MXFP4 (values + scales)."""
    return stage_rows(page_rows(page_bytes)) * ROW_VALUES


def gdn_packed_rows(rows: int) -> int:
    """1,024-byte rows the MXFP4 bytes of a ``rows``-row GDN page fill."""
    if (rows * GDN_ROW_FP4) % ROW_VALUES:
        raise ValueError(
            f"VLLM_TPU_OFFLOAD_FP4_GDN: {rows} rows a page do not pack into whole rows"
        )
    return rows * GDN_ROW_FP4 // ROW_VALUES


def fp4_gdn_page_bytes(page_bytes: int) -> int:
    """Host bytes of one GDN state page in MXFP4."""
    return gdn_packed_rows(page_rows(page_bytes)) * ROW_VALUES


def page_gather_u8(source, ids, tile: int = 64):
    """``source[ids]`` (kernel pages ``[P, R, *row]`` of the FP8 carrier) as uint8 rows
    ``[n * R, 4, 256]``: each tile of ``tile`` rows lands by DMA in a VMEM block of the
    carrier dtype and is stored through a Mosaic vreg bitcast (``pltpu.bitcast``), as
    ``pd_staging.dma_row_gather`` does, so no XLA op ever holds the bytes as FP8 (an
    XLA FP8 -> integer bitcast canonicalised NaN encodings, which FP32 state words
    contain). One SMEM index a page."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows = int(source.shape[1])
    if rows % tile:
        raise ValueError(f"page_gather_u8: {rows} rows a page, not tiles of {tile}")
    steps = rows // tile
    stage = source.reshape(-1, ROW_SLOTS, ROW_LANES)

    def kernel(ids_ref, src_ref, out_ref, sem, scratch):
        i, c = pl.program_id(0), pl.program_id(1)
        pltpu.async_copy(
            src_ref.at[pl.ds(ids_ref[i] * rows + c * tile, tile)], scratch, sem
        ).wait()
        out_ref[...] = pltpu.bitcast(scratch[...], jnp.uint8)

    n = ids.shape[0]
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n, steps),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(
                (tile, ROW_SLOTS, ROW_LANES), lambda i, c, *_: (i * steps + c, 0, 0)
            ),
            scratch_shapes=[
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM((tile, ROW_SLOTS, ROW_LANES), stage.dtype),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((n * rows, ROW_SLOTS, ROW_LANES), jnp.uint8),
        name="tpu_offload_fp4_page_gather_u8",
    )(ids.astype(jnp.int32), stage)


def _words(rows_u8, jnp, lax):
    """``[..., 4, 256]`` uint8 rows -> ``[..., 256]`` FP32 (typed view)."""
    w = jnp.swapaxes(rows_u8, -1, -2)  # [..., 256, 4]: one word a lane
    return lax.bitcast_convert_type(
        lax.bitcast_convert_type(w, jnp.uint32), jnp.float32
    )


def _unwords(x, jnp, lax):
    """Inverse of ``_words``: ``[..., 256]`` FP32 -> ``[..., 4, 256]`` uint8."""
    u = lax.bitcast_convert_type(lax.bitcast_convert_type(x, jnp.uint32), jnp.uint8)
    return jnp.swapaxes(u, -1, -2)


def _pow2(e, jnp):
    """Exact ``2.0 ** e`` for integer ``e`` in [-126, 127], from the exponent bits
    (``exp2`` is not exact on every backend)."""
    from jax import lax

    bits = ((e.astype(jnp.int32) + SCALE_BIAS) << 23).astype(jnp.uint32)
    return lax.bitcast_convert_type(bits, jnp.float32)


def _mx_encode(g, jnp):
    """``[..., 32]`` float groups ->
    (nibbles ``[..., 32]`` uint8, exponents ``[..., 1]``)."""
    amax = jnp.max(jnp.abs(g), axis=-1, keepdims=True)
    mant, expo = jnp.frexp(amax / 6.0)
    e = expo - (mant == 0.5).astype(expo.dtype)
    e = jnp.where(amax > 0, e, 0)
    # Clip at SCALE_BIAS - 3 (124) so 6 * 2^e stays below float32 max (< 2^127)
    # and decoded FP32 words never carry 0x7F/0xFF top bytes (FP8 NaN bit pattern).
    e = jnp.clip(e, -SCALE_BIAS + 1, SCALE_BIAS - 3)
    y = jnp.abs(g) * _pow2(-e, jnp)
    code = jnp.zeros(y.shape, jnp.uint8)
    for t, up in zip(E2M1_THRESHOLDS, E2M1_TIE_UP):
        code = code + ((y >= t) if up else (y > t)).astype(jnp.uint8)
    return code | ((g < 0).astype(jnp.uint8) << 3), e


def _mx_decode(nib, scales_u8, jnp):
    # Compares and selects, not a table lookup: on the TPU ``grid[codes]`` is an XLA
    # gather per value (the main class's 16-page dequant spent 442 of 448 ms in it).
    code = nib & 7
    mag = jnp.zeros(code.shape, jnp.float32)
    for k, v in enumerate(E2M1_GRID):
        if v:
            mag = jnp.where(code == k, jnp.float32(v), mag)
    val = jnp.where((nib >> 3) == 1, -mag, mag)
    return val * _pow2(scales_u8.astype(jnp.int32) - SCALE_BIAS, jnp)


def quantize_gdn_pages(rows_u8, jnp, lax):
    """``[n, rows, 4, 256]`` uint8 GDN rows -> ``[n, gdn_packed_rows, 4, 256]`` uint8:
    per page the packed nibbles (``rows * 128`` B) then the scales (``rows * 8``)."""
    n, rows = rows_u8.shape[0], rows_u8.shape[1]
    g = _words(rows_u8, jnp, lax).reshape(n, rows, GDN_ROW_VALUES // GROUP, GROUP)
    nib, e = _mx_encode(g, jnp)
    nib = nib.reshape(n, rows, GDN_ROW_VALUES // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).reshape(n, -1)
    scales = (e + SCALE_BIAS).astype(jnp.uint8).reshape(n, -1)
    out = jnp.concatenate([packed, scales], axis=1)
    return out.reshape(n, gdn_packed_rows(rows), ROW_SLOTS, ROW_LANES)


def dequantize_gdn_pages(staged_u8, rows: int, jnp, lax):
    """Inverse of ``quantize_gdn_pages``: -> ``[n, rows, 4, 256]`` uint8 GDN rows."""
    n = staged_u8.shape[0]
    flat = staged_u8.reshape(n, -1)
    packed = flat[:, : rows * GDN_ROW_VALUES // 2].reshape(n, rows, GDN_ROW_VALUES // 2)
    scales = flat[:, rows * GDN_ROW_VALUES // 2 :].reshape(
        n, rows, GDN_ROW_VALUES // GROUP, 1
    )
    nib = jnp.stack([packed & 0xF, packed >> 4], axis=-1).reshape(
        n, rows, GDN_ROW_VALUES // GROUP, GROUP
    )
    x = _mx_decode(nib, scales, jnp).reshape(n, rows, GDN_ROW_VALUES)
    return _unwords(x, jnp, lax)


def gdn_rows_from_f32(values: np.ndarray) -> np.ndarray:
    """NumPy, tests and self-test: ``[..., rows, 256]`` FP32 -> ``[..., rows, 4, 256]``
    uint8 rows in the typed view (little-endian words over the sublanes)."""
    u = np.ascontiguousarray(values, dtype="<f4").view(np.uint8)
    u = u.reshape(*values.shape, 4)
    return np.ascontiguousarray(np.swapaxes(u, -1, -2))


def gdn_f32_from_rows(rows: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(np.swapaxes(rows, -1, -2))
    return w.view("<f4").reshape(rows.shape[:-2] + (rows.shape[-1],))


def page_scatter(target, values, dst):
    """``target[dst[i]] = values[i]`` in place: one HBM-to-HBM DMA per page, the
    target aliased to the output (donated by the caller). One SMEM index per page;
    the PD row writer's four per-row index vectors overflowed SMEM at 64 pages of
    3,200 rows (1.27M of 1.00M). Repeated destinations
    must carry identical bytes (a padded bucket repeats its last pair)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def kernel(dst_ref, src_ref, _old_ref, out_ref, sem):
        i = pl.program_id(0)
        pltpu.async_copy(src_ref.at[i], out_ref.at[dst_ref[i]], sem).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(values.shape[0],),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(target.shape, target.dtype),
        input_output_aliases={2: 0},
        name="tpu_offload_fp4_page_scatter",
    )(dst.astype(jnp.int32), values, target)


def page_gather(source, ids):
    """``source[ids]`` as one HBM-to-HBM DMA per page, bytes untouched. An XLA gather
    of the FP8 region widened the whole operand first (reserved 60 GiB, the 30 GiB FP8
    region as bf16)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def kernel(ids_ref, src_ref, out_ref, sem):
        i = pl.program_id(0)
        pltpu.async_copy(src_ref.at[ids_ref[i]], out_ref.at[i], sem).wait()

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(ids.shape[0],),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct((ids.shape[0], *source.shape[1:]), source.dtype),
        name="tpu_offload_fp4_page_gather",
    )(ids.astype(jnp.int32), source)


# -- the two transforms (JAX; traced inside pallas.jax_op) ---------------------


def quantize_pages(pages, jnp, lax):
    """``[n, rows, 4, 256]`` FP8 values (or their uint8 bytes) -> ``[n, rows*4 +
    rows//4, 128]`` uint8 MXFP4.

    The page-sized math runs in bfloat16: FP8 e4m3 values, their powers-of-two
    rescaling and the e2m1 thresholds are all exact in bf16, so the codes match the
    float32 formulation bit for bit while the page-sized temporaries are half the
    bytes. Only the per-group scale (1/32 of the page) is computed in float32."""
    n, rows = pages.shape[0], pages.shape[1]
    if pages.dtype == jnp.uint8:
        pages = lax.bitcast_convert_type(pages, jnp.float8_e4m3fn)
    x = pages.astype(jnp.bfloat16)
    g = x.reshape(n, rows, ROW_SLOTS, ROW_LANES // GROUP, GROUP)
    amax = jnp.max(jnp.abs(g), axis=-1, keepdims=True).astype(jnp.float32)
    # Smallest power of two s with amax / s <= 6: s = 2^ceil(log2(amax / 6)).
    mant, expo = jnp.frexp(amax / 6.0)  # amax/6 = mant * 2^expo, mant in [0.5, 1)
    e = expo - (mant == 0.5).astype(expo.dtype)
    e = jnp.where(amax > 0, e, 0)
    e = jnp.clip(e, -SCALE_BIAS + 1, SCALE_BIAS)
    y = jnp.abs(g) * jnp.exp2(-e.astype(jnp.float32)).astype(jnp.bfloat16)
    code = jnp.zeros(y.shape, jnp.uint8)
    for t, up in zip(E2M1_THRESHOLDS, E2M1_TIE_UP):
        code = code + ((y >= t) if up else (y > t)).astype(jnp.uint8)
    nib = code | ((g < 0).astype(jnp.uint8) << 3)
    nib = nib.reshape(n, rows, ROW_SLOTS, PACKED_LANES, 2)
    packed = nib[..., 0] | (nib[..., 1] << 4)  # [n, rows, 4, 128]
    scales = (
        (e + SCALE_BIAS).astype(jnp.uint8).reshape(n, rows * SCALES_PER_ROW // 128, 128)
    )
    return jnp.concatenate([packed.reshape(n, rows * ROW_SLOTS, 128), scales], axis=1)


def dequantize_pages(staged_u8, rows: int, jnp, lax, as_fp8: bool = False):
    """``[n, rows*4 + rows//4, 128]`` uint8 MXFP4 -> ``[n, rows, 4, 256]`` uint8 FP8
    bytes (``as_fp8``: the FP8 values themselves, with no FP8 -> integer bitcast).

    The e2m1 magnitude is decoded with compares and selects, not a table lookup (an
    XLA gather per value on the TPU), and the page-sized math runs in bfloat16:
    every e2m1 value times a power of two in FP8 range is exact in bf16, so the FP8
    bytes match the float32 formulation."""
    n = staged_u8.shape[0]
    packed = staged_u8[:, : rows * ROW_SLOTS].reshape(n, rows, ROW_SLOTS, PACKED_LANES)
    scales = staged_u8[:, rows * ROW_SLOTS :].reshape(
        n, rows, ROW_SLOTS, ROW_LANES // GROUP, 1
    )
    nib = jnp.stack([packed & 0xF, packed >> 4], axis=-1).reshape(
        n, rows, ROW_SLOTS, ROW_LANES // GROUP, GROUP
    )
    code = nib & 7
    mag = jnp.zeros(code.shape, jnp.bfloat16)
    for k, v in enumerate(E2M1_GRID):
        if v:
            mag = jnp.where(code == k, jnp.bfloat16(v), mag)
    val = jnp.where((nib >> 3) == 1, -mag, mag)
    # 2^(e - 127) is exact in bf16 (float32's exponent range), and so is its product
    # with an e2m1 value (at most 2 significant bits); above FP8_MAX the clip saturates.
    scale = jnp.exp2(scales.astype(jnp.float32) - SCALE_BIAS).astype(jnp.bfloat16)
    val = val * scale
    val = jnp.clip(val, -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    if as_fp8:
        return val.reshape(n, rows, ROW_SLOTS, ROW_LANES)
    return lax.bitcast_convert_type(val, jnp.uint8).reshape(
        n, rows, ROW_SLOTS, ROW_LANES
    )


def quantize_reference(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference for tests: float values ``[..., 32]`` -> (codes, exponents)."""
    amax = np.max(np.abs(values), axis=-1, keepdims=True)
    mant, expo = np.frexp(amax / 6.0)
    e = np.where(amax > 0, expo - (mant == 0.5), 0).clip(-SCALE_BIAS + 1, SCALE_BIAS)
    y = np.abs(values) * np.exp2(-e.astype(np.float64))
    code = sum(
        ((y >= t) if up else (y > t)).astype(np.uint8)
        for t, up in zip(E2M1_THRESHOLDS, E2M1_TIE_UP)
    )
    return (code | ((values < 0) << 3)).astype(np.uint8), e


def _kernel_pages(pool, blocks, rows: int, jnp):
    # Scheduler block b -> its kernel pages b*split .. b*split+split-1.
    split = rows // pool.shape[1]
    ids = blocks.astype(jnp.int32)
    if split == 1:
        return ids
    return (ids[:, None] * split + jnp.arange(split, dtype=jnp.int32)).reshape(-1)


def make_fp4_quant_fn(*, rows: int, srow: int, gdn: bool):
    """Build the pure JAX quantize kernel function for ``pallas.jax_op``."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    # pallas.jax_op reads the argument types from the annotations.
    def quant_fn(
        pool: jax.Array, staging: jax.Array, blocks: jax.Array, slots: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        n = blocks.shape[0]
        if gdn:
            # FP32 words: read as uint8 rows by DMA, never through an XLA
            # FP8 op (page_gather_u8).
            u8 = page_gather_u8(pool, _kernel_pages(pool, blocks, rows, jnp))
            q = quantize_gdn_pages(u8.reshape(n, rows, ROW_SLOTS, ROW_LANES), jnp, lax)
        else:
            pages = page_gather(pool, _kernel_pages(pool, blocks, rows, jnp)).reshape(
                n, rows, ROW_SLOTS, ROW_LANES
            )
            q = quantize_pages(pages, jnp, lax).reshape(n, srow, ROW_SLOTS, ROW_LANES)
        return page_scatter(staging, q, slots), slots[0]

    return quant_fn


def make_fp4_dequant_fn(*, rows: int, gdn: bool):
    """Build the pure JAX dequantize kernel function for ``pallas.jax_op``."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    def dequant_fn(
        pool: jax.Array, staging: jax.Array, slots: jax.Array, blocks: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        n = slots.shape[0]
        staged = staging[slots.astype(jnp.int32)]  # uint8: a plain gather is exact
        if gdn:
            u8 = dequantize_gdn_pages(staged, rows, jnp, lax)
            # uint8 -> carrier dtype, as the PD repack writes its rows.
            values = lax.bitcast_convert_type(u8, pool.dtype).reshape(
                -1, *pool.shape[1:]
            )
        else:
            staged = staged.reshape(
                n, rows * ROW_SLOTS + rows * SCALES_PER_ROW // 128, 128
            )
            vals = dequantize_pages(staged, rows, jnp, lax, as_fp8=True).astype(
                pool.dtype
            )
            values = vals.reshape(-1, *pool.shape[1:])
        return page_scatter(pool, values, _kernel_pages(pool, blocks, rows, jnp)), (
            blocks[0]
        )

    return dequant_fn
