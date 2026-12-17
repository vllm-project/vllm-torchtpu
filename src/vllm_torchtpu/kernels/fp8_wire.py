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
"""FP8 E4M3 scaling and casts for activations sent between chips.

The fused EP MoE kernel scales per row: the scale rides with the row inside the
kernel, and a row with no usable scale is zeroed whole (see `row_scale`).

hierrs_tc scales per chunk: each scale is its own remote DMA, and the minimum DMA
inner slice is 128 f32 lanes, so a scale per row would add one such transfer per
row. It sums partial results for the group, so like its BF16 wire it passes NaN
through and lets the output show it (see `chunk_scale`).

Wire formats (Ergo EP all-to-all and sequence-parallel all-gather)
-------------------------------------------------------------------
All packed wires are native int32, so XLA keeps its async collective paths.
Each int32 word holds four FP8 E4M3 bytes; byte ``k`` of word ``j`` in a
``(M, cols)`` row block is column ``k * (cols // 4) + j``.

* ``b32_pack_s32_2d``: ``(M, cols) -> (M, cols // 4 + 128) int32``. The first
  ``cols // 4`` words are payload; the last 128 words are 128 per-lane f32
  scales (bitcast to int32). Scale ``l`` covers every column ``c`` with
  ``c % 128 == l``, i.e. ``cols // 128`` strided elements, so packing and
  unpacking need no cross-lane reduction.
* ``b32_pack_s32_halves``: ``(M, cols) -> (M, 2, cols // 8 + 128) int32``, the
  2D format applied to each half of the row independently. For ``cols = 8192``
  each scale covers 32 elements (block-32) and a row is 9,216 B on the wire
  instead of 16,384 B in BF16.

A lane whose finite ``amax`` is at most ``FP8_WIRE_MIN_AMAX`` gets scale 0 and
encodes zeros, so all-zero (or denormal-only) lanes stay zero and
``448 / amax`` never overflows. Non-finite inputs do not affect the scale;
``inf`` saturates to the FP8 maximum and ``NaN`` passes through as FP8 NaN.
"""

import functools

import jax
import jax.numpy as jnp

from vllm_torchtpu import envs

FP8_E4M3_MAX = 448.0
FP8 = jnp.float8_e4m3fn
U8_ROW_ALIGN = 32
# Lanes with a smaller finite amax are encoded as zeros (see module docstring).
FP8_WIRE_MIN_AMAX = 2.0**-100


def quantize(x_f32, inv_scale):
    return jnp.clip(x_f32 * inv_scale, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(FP8)


def dequantize_to_bf16(x_fp8, scale):
    return (x_fp8.astype(jnp.float32) * scale).astype(jnp.bfloat16)


def chunk_scale(x_f32):
    """Returns (scale, 1 / scale), with x * (1 / scale) in the FP8 range.

    The scale ignores non-finite values so one cannot poison the chunk; the
    values themselves still propagate.
    """
    amax = jnp.max(jnp.abs(jnp.where(jnp.isfinite(x_f32), x_f32, 0.0)))
    scale = jnp.where(amax == 0.0, 1.0, amax / FP8_E4M3_MAX)
    return scale, 1.0 / scale


def row_scale(amax):
    """The row scale and its inverse, with the rows that have no usable one."""
    scale = amax.astype(jnp.float32) / FP8_E4M3_MAX
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    sinv = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
    return scale, sinv, usable


def quant_apply(x, sinv_native, usable):
    """Quantize a row, or zero it whole where its scale is unusable."""
    return jnp.where(usable, x * sinv_native, jnp.zeros_like(x)).astype(FP8)


def rowquant_fp8(x):
    """Per-row dynamic fp8 quant, reducing and applying in bf16."""
    amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scale, sinv, usable = row_scale(amax)
    return quant_apply(x, sinv.astype(x.dtype), usable), scale


def pack_fp8_quad_s32(q0_u8, q1_u8, q2_u8, q3_u8):
    """Pack four same-shape uint8 FP8 tensors into one int32 tensor, q0 lowest."""
    u32 = (
        q0_u8.astype(jnp.uint32)
        | (q1_u8.astype(jnp.uint32) << jnp.uint32(8))
        | (q2_u8.astype(jnp.uint32) << jnp.uint32(16))
        | (q3_u8.astype(jnp.uint32) << jnp.uint32(24))
    )
    return jax.lax.bitcast_convert_type(u32, jnp.int32)


def unpack_fp8_quad_s32(packed_s32):
    """Unpack one int32 tensor into four ``float8_e4m3fn`` tensors, q0 lowest."""
    p32 = jax.lax.bitcast_convert_type(packed_s32, jnp.uint32)
    q0 = jax.lax.bitcast_convert_type((p32 & jnp.uint32(0xFF)).astype(jnp.uint8), FP8)
    q1 = jax.lax.bitcast_convert_type(
        ((p32 >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.uint8), FP8
    )
    q2 = jax.lax.bitcast_convert_type(
        ((p32 >> jnp.uint32(16)) & jnp.uint32(0xFF)).astype(jnp.uint8), FP8
    )
    q3 = jax.lax.bitcast_convert_type((p32 >> jnp.uint32(24)).astype(jnp.uint8), FP8)
    return q0, q1, q2, q3


def b32_lane_scales(amax):
    """Per-lane ``(scale, 1 / scale)`` from a finite lane ``amax``.

    A lane is usable only when ``amax > FP8_WIRE_MIN_AMAX``, which keeps
    ``448 / amax`` finite; other lanes get ``(0, 0)`` and encode zeros.
    """
    usable = jnp.isfinite(amax) & (amax > FP8_WIRE_MIN_AMAX)
    scale = jnp.where(usable, amax / FP8_E4M3_MAX, 0.0)
    inv_s = jnp.where(usable, FP8_E4M3_MAX / jnp.where(usable, amax, 1.0), 0.0)
    return scale, inv_s


def _pallas_wire_enabled() -> bool:
    """Opt-in 2D Pallas pack/unpack for the int32 block-32 FP8 wire."""
    return bool(envs.VLLM_TPU_ERGO_FP8_WIRE_PALLAS)


def _select_pallas_block_m(m: int) -> int | None:
    """Row block for the Pallas wire kernels, or None to use the XLA path."""
    for bm in (64, U8_ROW_ALIGN):
        if m >= bm and m % bm == 0:
            return bm
    return None


def _pallas_interpret() -> bool:
    """Interpret mode off TPU (CPU tests); same detection as the EP kernels."""
    from jax.experimental.pallas import tpu as pltpu

    try:
        pltpu.get_tpu_info()
    except ValueError:
        return True
    return False


def _b32_pack_s32_2d_kernel(in_ref, out_ref, *, block_m: int, q: int) -> None:
    from jax.experimental import pallas as pl

    amax = jnp.zeros((block_m, 128), dtype=jnp.float32)
    for c in range(0, 4 * q, 128):
        xc = in_ref[:, pl.ds(c, 128)].astype(jnp.float32)
        amax = jnp.maximum(amax, jnp.where(jnp.isfinite(xc), jnp.abs(xc), 0.0))
    scale, inv_s = b32_lane_scales(amax)
    out_ref[:, pl.ds(q, 128)] = jax.lax.bitcast_convert_type(scale, jnp.int32)
    for c in range(0, q, 128):
        q0 = jax.lax.bitcast_convert_type(
            quantize(in_ref[:, pl.ds(0 * q + c, 128)].astype(jnp.float32), inv_s),
            jnp.uint8,
        )
        q1 = jax.lax.bitcast_convert_type(
            quantize(in_ref[:, pl.ds(1 * q + c, 128)].astype(jnp.float32), inv_s),
            jnp.uint8,
        )
        q2 = jax.lax.bitcast_convert_type(
            quantize(in_ref[:, pl.ds(2 * q + c, 128)].astype(jnp.float32), inv_s),
            jnp.uint8,
        )
        q3 = jax.lax.bitcast_convert_type(
            quantize(in_ref[:, pl.ds(3 * q + c, 128)].astype(jnp.float32), inv_s),
            jnp.uint8,
        )
        out_ref[:, pl.ds(c, 128)] = pack_fp8_quad_s32(q0, q1, q2, q3)


def _b32_unpack_s32_2d_kernel(in_ref, out_ref, *, q: int, out_dtype) -> None:
    from jax.experimental import pallas as pl

    s_f32 = jax.lax.bitcast_convert_type(in_ref[:, pl.ds(q, 128)], jnp.float32)
    for c in range(0, q, 128):
        p32 = jax.lax.bitcast_convert_type(in_ref[:, pl.ds(c, 128)], jnp.uint32)
        q0 = jax.lax.bitcast_convert_type(
            (p32 & jnp.uint32(0xFF)).astype(jnp.uint8), FP8
        )
        q1 = jax.lax.bitcast_convert_type(
            ((p32 >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.uint8), FP8
        )
        q2 = jax.lax.bitcast_convert_type(
            ((p32 >> jnp.uint32(16)) & jnp.uint32(0xFF)).astype(jnp.uint8), FP8
        )
        q3 = jax.lax.bitcast_convert_type(
            (p32 >> jnp.uint32(24)).astype(jnp.uint8), FP8
        )
        out_ref[:, pl.ds(0 * q + c, 128)] = (q0.astype(jnp.float32) * s_f32).astype(
            out_dtype
        )
        out_ref[:, pl.ds(1 * q + c, 128)] = (q1.astype(jnp.float32) * s_f32).astype(
            out_dtype
        )
        out_ref[:, pl.ds(2 * q + c, 128)] = (q2.astype(jnp.float32) * s_f32).astype(
            out_dtype
        )
        out_ref[:, pl.ds(3 * q + c, 128)] = (q3.astype(jnp.float32) * s_f32).astype(
            out_dtype
        )


def b32_pack_s32_2d(x, *, lane_align: int = 128):
    """Pack ``(M, cols)`` into ``(M, cols // 4 + lane_align) int32``.

    Lane ``l`` of the trailing ``lane_align`` words holds the f32 scale (bitcast
    to int32) of every column ``c`` with ``c % lane_align == l``: ``cols // 128``
    strided elements, i.e. block-32 for a 4096-column half and block-64 for an
    8192-column row. Scales need no cross-lane reduction and the wire stays
    native int32. See the module docstring for the byte layout.
    """
    m, cols = x.shape
    q = cols // 4
    if cols % (4 * lane_align) != 0:
        raise ValueError(f"cols={cols} must be divisible by {4 * lane_align}")
    if _pallas_wire_enabled() and lane_align == 128 and x.dtype == jnp.bfloat16:
        block_m = _select_pallas_block_m(int(m))
        if block_m is not None:
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu

            interpret = _pallas_interpret()
            return pl.pallas_call(
                functools.partial(_b32_pack_s32_2d_kernel, block_m=block_m, q=int(q)),
                out_shape=jax.ShapeDtypeStruct((int(m), int(q) + 128), jnp.int32),
                grid=(int(m) // block_m,),
                in_specs=[pl.BlockSpec((block_m, int(cols)), lambda i: (i, 0))],
                out_specs=pl.BlockSpec((block_m, int(q) + 128), lambda i: (i, 0)),
                compiler_params=None
                if interpret
                else pltpu.CompilerParams(dimension_semantics=("parallel",)),
                interpret=interpret,
            )(x)
    n_blocks = cols // lane_align
    n_q = q // lane_align
    x_f32 = x.astype(jnp.float32)
    x_3d = x_f32.reshape((m, n_blocks, lane_align))
    abs_3d = jnp.where(jnp.isfinite(x_3d), jnp.abs(x_3d), 0.0)
    amax_128 = jnp.max(abs_3d, axis=1)
    scale_128, inv_s_128 = b32_lane_scales(amax_128)
    inv_s_q = jnp.concatenate([inv_s_128] * n_q, axis=1) if n_q > 1 else inv_s_128
    q0 = jax.lax.bitcast_convert_type(
        quantize(x_f32[:, 0 * q : 1 * q], inv_s_q), jnp.uint8
    )
    q1 = jax.lax.bitcast_convert_type(
        quantize(x_f32[:, 1 * q : 2 * q], inv_s_q), jnp.uint8
    )
    q2 = jax.lax.bitcast_convert_type(
        quantize(x_f32[:, 2 * q : 3 * q], inv_s_q), jnp.uint8
    )
    q3 = jax.lax.bitcast_convert_type(
        quantize(x_f32[:, 3 * q : 4 * q], inv_s_q), jnp.uint8
    )
    packed = pack_fp8_quad_s32(q0, q1, q2, q3)
    scale_s32 = jax.lax.bitcast_convert_type(scale_128, jnp.int32)
    return jnp.concatenate([packed, scale_s32], axis=-1)


def b32_unpack_s32_2d(packed_s32, *, lane_align: int = 128, out_dtype=jnp.bfloat16):
    """Unpack ``(M, q + lane_align) int32`` (``b32_pack_s32_2d``) to ``(M, 4 * q)``."""
    m = packed_s32.shape[0]
    q = packed_s32.shape[-1] - lane_align
    if (
        _pallas_wire_enabled()
        and lane_align == 128
        and q % 128 == 0
        and packed_s32.dtype == jnp.int32
        and out_dtype in (jnp.bfloat16, jnp.float32)
    ):
        block_m = _select_pallas_block_m(int(m))
        if block_m is not None:
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu

            interpret = _pallas_interpret()
            return pl.pallas_call(
                functools.partial(
                    _b32_unpack_s32_2d_kernel, q=int(q), out_dtype=out_dtype
                ),
                out_shape=jax.ShapeDtypeStruct((int(m), 4 * int(q)), out_dtype),
                grid=(int(m) // block_m,),
                in_specs=[pl.BlockSpec((block_m, int(q) + 128), lambda i: (i, 0))],
                out_specs=pl.BlockSpec((block_m, 4 * int(q)), lambda i: (i, 0)),
                compiler_params=None
                if interpret
                else pltpu.CompilerParams(dimension_semantics=("parallel",)),
                interpret=interpret,
            )(packed_s32)
    n_q = q // lane_align
    payload = packed_s32[:, :q]
    scale_f32 = jax.lax.bitcast_convert_type(packed_s32[:, q:], jnp.float32)
    scale = jnp.concatenate([scale_f32] * n_q, axis=1) if n_q > 1 else scale_f32
    q0, q1, q2, q3 = unpack_fp8_quad_s32(payload)
    o0 = (q0.astype(jnp.float32) * scale).astype(out_dtype)
    o1 = (q1.astype(jnp.float32) * scale).astype(out_dtype)
    o2 = (q2.astype(jnp.float32) * scale).astype(out_dtype)
    o3 = (q3.astype(jnp.float32) * scale).astype(out_dtype)
    return jnp.concatenate([o0, o1, o2, o3], axis=-1)


def b32_pack_s32_halves(x, *, lane_align: int = 128):
    """Pack ``(M, cols)`` into ``(M, 2, cols // 8 + lane_align) int32``.

    ``b32_pack_s32_2d`` on each half of the row; block-32 for ``cols = 8192``.
    """
    half = x.shape[-1] // 2
    h0 = b32_pack_s32_2d(x[:, :half], lane_align=lane_align)
    h1 = b32_pack_s32_2d(x[:, half:], lane_align=lane_align)
    return jnp.stack([h0, h1], axis=1)


def b32_unpack_s32_halves(packed_3d, *, lane_align: int = 128, out_dtype=jnp.bfloat16):
    """Unpack ``(M, 2, q + lane_align) int32`` halves back to ``(M, 8 * q)``."""
    h0 = b32_unpack_s32_2d(
        packed_3d[:, 0, :], lane_align=lane_align, out_dtype=out_dtype
    )
    h1 = b32_unpack_s32_2d(
        packed_3d[:, 1, :], lane_align=lane_align, out_dtype=out_dtype
    )
    return jnp.concatenate([h0, h1], axis=-1)
