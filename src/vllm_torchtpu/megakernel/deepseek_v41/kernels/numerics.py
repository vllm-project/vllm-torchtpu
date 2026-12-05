# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Primitive operations of the stock TPU serving path's numerics, in plain JAX.

Every rounding is explicit (``bf16``, ``e4m3``, ``e2m1``): compiled XLA may
drop an ``f32 -> bf16 -> f32`` convert pair as excess precision. Division by
a constant is written as the reciprocal product that compiled XLA executes.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import Config, LayerSpec

FP8_MAX = 448.0
FP4_MAX = 6.0
INV_FP8_MAX = np.float32(1.0 / FP8_MAX)
# Amax floor of the record, index-key and index-query encoders.
MIN_AMAX = 1e-4
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
HIGHEST = jax.lax.Precision.HIGHEST


def bf16(x: jax.Array) -> jax.Array:
    """Round to BF16, nearest even."""
    if x.dtype == jnp.bfloat16:
        return x
    rounded = jax.lax.reduce_precision(
        x.astype(jnp.float32), exponent_bits=8, mantissa_bits=7
    )
    return rounded.astype(jnp.bfloat16)


def e4m3(x: jax.Array) -> jax.Array:
    """FP32 rounded to E4M3 values (nearest even, saturating at 448), as FP32.

    Normals round like an IEEE 5-bit-exponent, 3-bit-mantissa format; below
    2^-6 the subnormal step is 2^-9.
    """
    x = jnp.clip(x.astype(jnp.float32), -FP8_MAX, FP8_MAX)
    normal = jax.lax.reduce_precision(x, exponent_bits=5, mantissa_bits=3)
    return jnp.where(jnp.abs(x) < 2.0**-6, jnp.round(x * 512) / 512, normal)


def e2m1(x: jax.Array) -> jax.Array:
    """FP32 rounded to E2M1 values (nearest even, saturating at 6), as FP32."""
    magnitude = jnp.minimum(jnp.abs(x.astype(jnp.float32)), FP4_MAX)
    rounded = jnp.where(
        magnitude < 2,
        jnp.round(magnitude * 2) / 2,
        jnp.where(magnitude < 4, jnp.round(magnitude), jnp.round(magnitude / 2) * 2),
    )
    return jnp.where(x < 0, -rounded, rounded)


def e8m0(scale: jax.Array) -> jax.Array:
    """E8M0 exponent bytes (uint8) as FP32 powers of two; byte 0 gives 0."""
    return jax.lax.bitcast_convert_type(scale.astype(jnp.uint32) << 23, jnp.float32)


def dequant_fp8(weight: jax.Array, scale: jax.Array, block: int = 32) -> jax.Array:
    """Checkpoint E4M3 ``[..., N, K]`` with UE8M0 ``block x block`` -> FP32."""
    factors = e8m0(scale)
    factors = jnp.repeat(jnp.repeat(factors, block, axis=-2), block, axis=-1)
    n, k = weight.shape[-2:]
    return weight.astype(jnp.float32) * factors[..., :n, :k]


def dequant_fp8_rows(weight: jax.Array, scale: jax.Array, block: int = 32) -> jax.Array:
    """E4M3 ``[..., N, K]`` with E8M0 ``[..., N, K/block]`` -> BF16 (exact)."""
    factors = jnp.repeat(e8m0(scale), block, axis=-1)
    return bf16(weight.astype(jnp.float32) * factors)


def unpack_fp4(packed: jax.Array) -> jax.Array:
    """E2M1 pairs packed along K (element 2i in the low nibble) -> FP32."""
    codes = packed.astype(jnp.int32)
    nibbles = jnp.stack((codes & 15, (codes >> 4) & 15), axis=-1)
    magnitude = jnp.asarray(E2M1_VALUES, jnp.float32)[nibbles & 7]
    values = jnp.where(nibbles & 8, -magnitude, magnitude)
    return values.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def dequant_fp4(packed: jax.Array, scale: jax.Array, block: int = 32) -> jax.Array:
    """Checkpoint MXFP4 ``[..., N, K/2]`` with E8M0 ``[..., N, K/block]`` -> BF16."""
    factors = jnp.repeat(e8m0(scale), block, axis=-1)
    return bf16(unpack_fp4(packed) * factors)


def quantize_channels(weight: jax.Array) -> tuple[jax.Array, jax.Array]:
    """FP32 ``[N, K]`` -> E4M3 with one FP32 scale per output row ``[N]``.

    The stock load-time requantization: ``amax * (1/448)``, a true reciprocal
    (zero rows stay zero), clamp, nearest-even.
    """
    amax = jnp.max(jnp.abs(weight), -1, keepdims=True)
    scale = amax * INV_FP8_MAX
    inverse = jnp.where(scale == 0, 0.0, 1.0 / jnp.where(scale == 0, 1.0, scale))
    values = e4m3(jnp.clip(weight * inverse, -FP8_MAX, FP8_MAX))
    return values.astype(jnp.float8_e4m3fn), scale[..., 0]


def quantize_fp4_blocks(weight: jax.Array, block: int) -> tuple[jax.Array, jax.Array]:
    """K-major FP32 ``[..., K, N]`` -> E2M1 values and FP32 ``[..., K/block, 1, N]``.

    Four-Over-Six: per (block, column) the scale ``amax / 4`` replaces
    ``amax / 6`` when its squared reconstruction error is strictly lower.
    """
    *lead, k, n = weight.shape
    blocked = weight.astype(jnp.float32).reshape(*lead, k // block, block, n)
    amax = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True)

    def encode(scale):
        inverse = jnp.where(scale == 0, 0.0, 1.0 / jnp.where(scale == 0, 1.0, scale))
        return e2m1(jnp.clip(blocked * inverse, -FP4_MAX, FP4_MAX))

    def error(codes, scale):
        return jnp.sum(jnp.square(codes * scale - blocked), axis=-2, keepdims=True)

    scale6 = amax * np.float32(1.0 / 6.0)
    scale4 = amax * np.float32(0.25)
    codes6, codes4 = encode(scale6), encode(scale4)
    use4 = error(codes4, scale4) < error(codes6, scale6)
    codes = jnp.where(use4, codes4, codes6).reshape(weight.shape)
    return codes.astype(jnp.float4_e2m1fn), jnp.where(use4, scale4, scale6)


def linear(x: jax.Array, weight: jax.Array) -> jax.Array:
    """``x @ weight.T`` with BF16 operands and FP32 accumulation."""
    return jnp.einsum(
        "...k,nk->...n", bf16(x), bf16(weight), preferred_element_type=jnp.float32
    )


def quantize_activation_rows(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The dense-linear row quantization: ``amax / 448`` scale, FP32 divide."""
    values = x.astype(jnp.float32)
    scale = jnp.max(jnp.abs(values), -1, keepdims=True) * INV_FP8_MAX
    scale = jnp.where(scale == 0, 1.0, scale)
    return e4m3(jnp.clip(values / scale, -FP8_MAX, FP8_MAX)), scale


def fp8_linear(x: jax.Array, weight: jax.Array, scale: jax.Array) -> jax.Array:
    """Stock per-channel FP8 linear: ``[..., K]`` BF16 by ``[K, N]`` E4M3.

    ``bf16((dot(rowquant(x), W) * row_scale) * column_scale)``.
    """
    q, row_scale = quantize_activation_rows(x)
    product = jnp.einsum(
        "...k,kn->...n",
        q.astype(jnp.float8_e4m3fn),
        weight,
        preferred_element_type=jnp.float32,
    )
    return bf16((product * row_scale) * scale)


def fp8_linear_ranks(
    x: jax.Array, weight: jax.Array, scale: jax.Array, ranks: int
) -> jax.Array:
    """``fp8_linear`` with K split evenly over ``ranks``, each slice quantized
    with its own row maximum: FP32 partials ``[ranks, T, N]`` (before the wire)."""
    t, k = x.shape
    q, row_scale = quantize_activation_rows(x.reshape(t, ranks, k // ranks))
    product = jnp.einsum(
        "trk,rkn->rtn",
        q.astype(jnp.float8_e4m3fn),
        weight.reshape(ranks, k // ranks, -1),
        preferred_element_type=jnp.float32,
    )
    return (product * jnp.moveaxis(row_scale, 1, 0)) * scale


def all_reduce(partials: jax.Array) -> jax.Array:
    """Sum of per-rank partials over BF16 wires: FP32 sum in rank order, BF16."""
    total = bf16(partials[0]).astype(jnp.float32)
    for partial in partials[1:]:
        total = total + bf16(partial).astype(jnp.float32)
    return bf16(total)


def wo_a_linear(o: jax.Array, weight: jax.Array, scale: jax.Array) -> jax.Array:
    """Grouped output projection ``[T, G, D]`` by ``[D, G * R]`` -> ``[T, G * R]``.

    Each group row is quantized with a BF16 inverse scale ``448 / amax``
    applied as a BF16 product; the FP32 reciprocal of that inverse undoes it.
    """
    t, groups, d = o.shape
    rank = weight.shape[1] // groups
    amax = jnp.max(jnp.abs(o.astype(jnp.float32)), -1, keepdims=True)
    inverse = bf16(FP8_MAX / jnp.maximum(amax, 1e-30))
    q = e4m3(bf16(o.astype(jnp.float32) * inverse.astype(jnp.float32)))
    product = jnp.einsum(
        "tgd,dgr->tgr",
        q.astype(jnp.float8_e4m3fn),
        weight.reshape(d, groups, rank),
        preferred_element_type=jnp.float32,
    )
    product = product * (1.0 / inverse.astype(jnp.float32))
    return bf16(product * scale.reshape(groups, rank)).reshape(t, groups * rank)


def rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """FP32 statistics, the weight applied in FP32, one BF16 rounding."""
    values = x.astype(jnp.float32)
    values = values * jax.lax.rsqrt(jnp.mean(values * values, -1, keepdims=True) + eps)
    return bf16(values * weight.astype(jnp.float32))


def native_rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """vLLM's RMSNorm in plain JAX: the normalized value rounded to BF16, then
    the weight (in a kernel: ``xla_forms`` / ``attn_input.native_rms_norm``)."""
    values = x.astype(jnp.float32)
    values = values * jax.lax.rsqrt(jnp.mean(values * values, -1, keepdims=True) + eps)
    return bf16(bf16(values).astype(jnp.float32) * weight.astype(jnp.float32))


# The stock serving model's inverse frequencies (FP32 bits): vLLM's
# DeepseekV4ScalingRotaryEmbedding computes them on the TPU at model init, and
# its FP32 ``pow`` there is not correctly rounded (up to 8 ulp off the host
# formula below). Keyed by (rope_dim, theta, factor, original, beta_fast,
# beta_slow).
STOCK_INV_FREQ_BITS = {
    (64, 10000.0, 1.0, 1048576, 32, 1): (
        0x3F800000,
        0x3F3FF912,
        0x3F0FF59A,
        0x3ED7E89C,
        0x3EA1E89C,
        0x3E72D425,
        0x3E361888,
        0x3E088D77,
        0x3DCCCCCE,
        0x3D99940F,
        0x3D6655C5,
        0x3D2CBA18,
        0x3D0186E3,
        0x3CC2434F,
        0x3C91AD3A,
        0x3C5A7BF6,
        0x3C23D70C,
        0x3BF5B9AF,
        0x3BB8449E,
        0x3B8A2E7A,
        0x3B4F3E39,
        0x3B1B690C,
        0x3AE91530,
        0x3AAEC992,
        0x3A831270,
        0x3A44948D,
        0x3A136A15,
        0x39DD172B,
        0x39A5CB62,
        0x3978A815,
        0x393A775A,
        0x390BD475,
    ),
    (64, 160000.0, 16.0, 65536, 32, 1): (
        0x3F800000,
        0x3F300A3A,
        0x3EF21C20,
        0x3EA67D02,
        0x3E64F92F,
        0x3E1D7476,
        0x3DD88CB6,
        0x3D94E963,
        0x3D4CCCCE,
        0x3D0CD4FA,
        0x3CC1B01A,
        0x3C8530D0,
        0x3C372DC0,
        0x3BFBED88,
        0x3BAD3D5F,
        0x3B6E423C,
        0x3B147AE3,
        0x3AB714DF,
        0x3A5EBDB3,
        0x3A0530D1,
        0x399BB3B0,
        0x39305978,
        0x38BE9053,
        0x383E9B63,
        0x37A3D70A,
        0x36B443D0,
        0x3677EBA2,
        0x362A7BEC,
        0x35EA7801,
        0x35A13BDC,
        0x355DBF38,
        0x35187C4F,
    ),
}


def rope_inv_freq(cfg: Config, compressed: bool) -> np.ndarray:
    """vLLM's DeepSeek YaRN inverse frequencies in FP32 (mscale disabled).

    Compressed layers use ``compress_rope_theta`` with YaRN; SWA-only layers
    use ``rope_theta`` with factor 1, which is plain RoPE. The stock serving
    model's bits (:data:`STOCK_INV_FREQ_BITS`) where the config has them, else
    vLLM's formula with correctly rounded FP32 ``pow``.
    """
    key = (
        cfg.rope_dim,
        cfg.compress_rope_theta if compressed else cfg.rope_theta,
        cfg.rope_factor if compressed else 1.0,
        cfg.rope_original if compressed else cfg.max_position,
        cfg.beta_fast,
        cfg.beta_slow,
    )
    if key in STOCK_INV_FREQ_BITS:
        return np.array(STOCK_INV_FREQ_BITS[key], np.uint32).view(np.float32)
    return rope_inv_freq_formula(cfg, compressed)


def rope_inv_freq_formula(cfg: Config, compressed: bool) -> np.ndarray:
    """vLLM's ``_compute_inv_freq`` in host FP32 (correctly rounded ``pow``,
    as torch computes it on the CPU)."""
    dim = cfg.rope_dim
    base = cfg.compress_rope_theta if compressed else cfg.rope_theta
    factor = cfg.rope_factor if compressed else 1.0
    original = cfg.rope_original if compressed else cfg.max_position
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    # torch's FP32 pow is correctly rounded here; NumPy's FP32 pow is not.
    pos_freqs = np.power(np.float64(base), exponents.astype(np.float64))
    pos_freqs = pos_freqs.astype(np.float32)
    extrapolation = np.float32(1.0) / pos_freqs
    interpolation = np.float32(1.0) / (np.float32(factor) * pos_freqs)

    def correction_dim(rotations: float) -> float:
        return (dim * math.log(original / (rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low = max(math.floor(correction_dim(cfg.beta_fast)), 0)
    high = min(math.ceil(correction_dim(cfg.beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = (np.arange(dim // 2, dtype=np.float32) - np.float32(low)) / np.float32(
        high - low
    )
    mask = np.float32(1) - np.clip(ramp, 0, 1).astype(np.float32)
    return (interpolation * (np.float32(1) - mask) + extrapolation * mask).astype(
        np.float32
    )


def rope_table(cfg: Config, compressed: bool, length: int) -> np.ndarray:
    """``[length, rope_dim]`` rows of ``[cos | sin]`` of FP32 angles, built as
    the stock cache is: FP32 products and FP32 ``cos`` / ``sin`` on the default
    backend (on a TPU, the stock table bit for bit)."""
    inv_freq = jnp.asarray(rope_inv_freq(cfg, compressed))
    angles = jnp.arange(length, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    return np.asarray(jnp.concatenate((jnp.cos(angles), jnp.sin(angles)), -1))


class RopeTables(NamedTuple):
    """``[positions, rope_dim]`` ``[cos | sin]`` rows per layer kind."""

    swa: jax.Array
    compressed: jax.Array

    def rows(self, spec: LayerSpec, positions: jax.Array) -> jax.Array:
        return (self.compressed if spec.compressed_rope else self.swa)[positions]


def rope_tables(cfg: Config, length: int) -> RopeTables:
    return RopeTables(
        jnp.asarray(rope_table(cfg, False, length)),
        jnp.asarray(rope_table(cfg, True, length)),
    )


def rotate(x: jax.Array, rows: jax.Array, inverse: bool = False) -> jax.Array:
    """Interleaved-pair RoPE on the trailing ``rows.shape[-1]`` channels, FP32.

    ``rows`` is ``[..., rope_dim]`` of ``[cos | sin]``, broadcastable to ``x``
    without its channel axis.
    """
    rotary = rows.shape[-1]
    half = rotary // 2
    cos = jnp.repeat(rows[..., :half], 2, axis=-1)
    sin = jnp.repeat(rows[..., half:], 2, axis=-1)
    if inverse:
        sin = -sin
    values = x.astype(jnp.float32)
    tail = values[..., -rotary:]
    partner = jnp.stack((-tail[..., 1::2], tail[..., 0::2]), -1).reshape(tail.shape)
    tail = tail * cos + partner * sin
    return jnp.concatenate((values[..., :-rotary], tail), -1)


def quantize_pow2(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """E4M3 values (as FP32) and one power-of-two FP32 scale per last-axis row.

    The scale is ``2 ** ceil(log2(max(amax, 1e-4) / 448))``: the index key and
    index query quantizer.
    """
    values = x.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(values), -1, keepdims=True), MIN_AMAX)
    scale = jnp.exp2(jnp.ceil(jnp.log2(amax / FP8_MAX)))
    return e4m3(values / scale), scale[..., 0]


def rowquant_fp8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The fused-EP row quantization, applied in BF16; returns the FP8 values
    as FP32 (``experts.rowquant_fp8``: the kernels' form, FP8 codes).

    ``scale = amax / 448``; ``q = e4m3(bf16(x * bf16(1 / scale)))``; rows with
    a zero or non-finite scale become zero.
    """
    x = bf16(x)
    scale = jnp.max(jnp.abs(x.astype(jnp.float32)), -1, keepdims=True) * INV_FP8_MAX
    usable = jnp.isfinite(scale) & (scale > 0)
    scale = jnp.where(usable, scale, 0.0)
    inverse = jnp.where(usable, 1.0 / jnp.where(usable, scale, 1.0), 0.0)
    product = bf16(x.astype(jnp.float32) * bf16(inverse).astype(jnp.float32))
    return jnp.where(usable, e4m3(product), 0.0), scale


def swiglu(gate: jax.Array, up: jax.Array, limit: float) -> jax.Array:
    """``silu(min(gate, limit)) * clip(up, -limit, limit)`` in FP32."""
    gate = jnp.minimum(gate.astype(jnp.float32), limit)
    up = jnp.clip(up.astype(jnp.float32), -limit, limit)
    return jax.nn.silu(gate) * up


def swiglu_bf16(gate: jax.Array, up: jax.Array, limit: float) -> jax.Array:
    """vLLM's SiluAndMulWithClamp on BF16 ``gate`` and ``up``, torch op order."""
    gate = jnp.minimum(gate, jnp.bfloat16(limit))
    up = jnp.clip(up, jnp.bfloat16(-limit), jnp.bfloat16(limit))
    sigmoid = bf16(1.0 / (jnp.exp(-gate.astype(jnp.float32)) + 1.0))
    product = bf16(gate.astype(jnp.float32) * sigmoid.astype(jnp.float32))
    return bf16(product.astype(jnp.float32) * up.astype(jnp.float32))


def sqrt_softplus(x: jax.Array) -> jax.Array:
    """``sqrt(max(x, 0) + log1p(exp(-|x|)))``, the router's FP32 softplus."""
    x = x.astype(jnp.float32)
    return jnp.sqrt(jnp.maximum(x, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(x))))
