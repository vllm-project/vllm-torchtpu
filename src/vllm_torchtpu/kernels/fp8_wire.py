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
"""

import os
import jax
import jax.numpy as jnp

FP8_E4M3_MAX = 448.0
FP8 = jnp.float8_e4m3fn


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
    """The row scale and its inverse, with the rows that have no usable one.

    A row whose maximum is zero has nothing to scale by, and a row whose
    maximum is not finite has nothing USEFUL to scale by: the reciprocal of
    an infinite maximum is zero, so every finite value in that row would
    multiply to zero and only the infinity would survive, as a NaN. That
    leaves a plausible-looking mostly-zero row where the row's real content
    was, and sends an infinite scale over the wire for the combine at the
    destination shard to multiply back in. Both cases are answered the same
    way, by the caller zeroing the row whole against `usable`: an obviously
    empty row rather than a quietly wrong one.
    """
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


def e8m0_quantize_rows(x, *, lane_align: int = 128):
    """Per-row power-of-2 (E8M0) dynamic FP8 quantization for in-band ICI wires.

    Maps each row's finite maximum ``amax`` into ``[128.0, 256.0) < 448.0`` via
    exact IEEE-754 power-of-2 scaling ``scale = 2^(e_scale - 127)``,
    ``inv_scale = 2^((254 - e_scale) - 127)`` with ``e_scale in [1, 253]``.
    Eliminates static-scale clipping across ``~1e-36..1e+38`` without adding
    extra remote DMAs or semaphores: callers append the ``(rows, lane_align)``
    ``uint8`` exponent tile directly to the ``(rows, w)`` ``uint8`` FP8 payload.
    """
    x_f32 = x.astype(jnp.float32)
    abs_x = jnp.where(jnp.isfinite(x_f32), jnp.abs(x_f32), 0.0)
    amax = jnp.max(abs_x, axis=-1, keepdims=True)
    amax_u32 = jax.lax.bitcast_convert_type(amax, jnp.uint32)
    exp_amax = ((amax_u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(jnp.int32)
    e_scale = jnp.where(amax > 0.0, jnp.clip(exp_amax - 7, 1, 253), 127)
    inv_scale = jax.lax.bitcast_convert_type(
        ((254 - e_scale).astype(jnp.uint32)) << jnp.uint32(23), jnp.float32
    )
    q_fp8 = quantize(x_f32, inv_scale)
    q_u8 = jax.lax.bitcast_convert_type(q_fp8, jnp.uint8)
    # Broadcast in i32 FIRST before truncating to u8 (avoids sub-tile i8
    # vector<r_blk x 1 x i8> -> 128 layout failure on libtpu 0.0.50 Mosaic).
    e_u8 = jnp.broadcast_to(e_scale, (x_f32.shape[0], lane_align)).astype(jnp.uint8)
    return q_u8, e_u8


def e8m0_concat_dequant_enabled() -> bool:
    """Opt-in zero-XLU ``tpu.concatenate`` E8M0 scale broadcast.

    Because ``e8m0_quantize_rows`` broadcasts the per-row E8M0 exponent across
    all 128 lanes of ``e_u8``, concatenating ``(rows, 128)`` along ``axis=1``
    lowers in TPU7x Mosaic ``apply_vector_layout`` (``tpu_concatenate_rule``) to
    zero-instruction compile-time VREG aliasing (``out_vreg = v``), eliminating
    100% of dequant 128-lane XLU cross-lane ``vector.multi_reduction`` ops
    across ``cube3d_V1``, ``hier_3stage_zc``, ``fused_ar_residual_norm``, and
    ``hierrs_tc/kernel_stream_16`` with strictly 0-ULP bit-exact parity.
    Default OFF.
    """
    return os.environ.get(
        "ERGO_FP8_WIRE_CONCAT_DEQUANT", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")


def e8m0_dequantize_rows(q_u8, e_u8, *, out_dtype=jnp.bfloat16):
    """Dequantize in-band E8M0-scaled ``(q_u8, e_u8)`` rows back to ``out_dtype``.

    Uses full-128-lane ``u16 << 7 -> bitcast(bf16) -> f32 -> max(axis=-1)``
    (bit-exact ``2^(e_scale - 127)`` since all 128 lanes hold identical
    ``e_scale in [1, 253]``), matching ``gmm_v2``'s silicon-proven
    ``libtpu 0.0.50`` Mosaic lowering with zero non-128-aligned slices.
    When ``ERGO_FP8_WIRE_CONCAT_DEQUANT=1`` and ``e_u8`` has 128 lanes dividing
    ``q_u8.shape[1]``, replaces the redundant 128-lane XLU max-reduction with
    zero-instruction ``jnp.concatenate([scale_128] * n_chunks, axis=1)`` VREG
    aliasing (0-ULP identical).
    """
    e_u16 = e_u8.astype(jnp.uint16)
    scale_bf16 = jax.lax.bitcast_convert_type(
        jax.lax.shift_left(e_u16, jnp.uint16(7)), jnp.bfloat16
    )
    scale_f32 = scale_bf16.astype(jnp.float32)
    if (
        e8m0_concat_dequant_enabled()
        and scale_f32.ndim == 2
        and q_u8.ndim == 2
        and scale_f32.shape[1] == 128
        and q_u8.shape[1] % 128 == 0
    ):
        n_chunks = int(q_u8.shape[1]) // 128
        scale = (
            jnp.concatenate([scale_f32] * n_chunks, axis=1)
            if n_chunks > 1
            else scale_f32
        )
    else:
        scale = jnp.max(scale_f32, axis=-1, keepdims=True)
    q_fp8 = jax.lax.bitcast_convert_type(q_u8, FP8)
    res = q_fp8.astype(jnp.float32) * scale
    if out_dtype == jnp.float32:
        return res
    return res.astype(out_dtype)
