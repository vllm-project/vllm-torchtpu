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
"""F32 elementwise functions at the official GPU implementation's precision, for the prefill kernels.

The reference is the model's PyTorch CUDA eager code (torch.sigmoid, softmax, tensor division: CUDA expf, at most 2 ulp, and
IEEE division) where the model runs eager, and FLA's Triton kernels (ex2.approx and div.full) inside KDA. On TPU v7x with JAX
0.11 and libtpu 0.0.50 the default lowerings fall short of the eager class: in Pallas, ``jax.nn.sigmoid`` and ``jax.nn.silu``
lower to ``0.5 + vsigshft``, which loses all relative precision on the negative half axis; ``jnp.exp`` lowers to
``vexp2(RN(x * log2e))``, whose one rounding the exponent amplifies (about 16 ulp on [-20, 20], 64 ulp on [-104, 88]); ``a / b``
lowers to ``vrcp`` and ``vmul`` (at most 2.5 ulp, about 29% not correctly rounded). XLA's ``jax.nn.sigmoid`` expands to
``1 / (1 + exp(-x))`` with the same ``vexp2``. The TensorCore has no F32 FMA, so the functions here use F32 multiply-adds and
integer bit operations.

The correctly rounded division is stricter than needed. JAX treats TPU's ``a * vrcp(b)`` division as expected
(jax-ml/jax#35425); with it, :func:`sigmoid` would be at most 3.7754 ulp over all F32, and the logits move only as much as for
an F32 summation-order change. The correction is kept because it costs nothing measurable here: with plain division in its three
uses (the sigmoid's reciprocal, the router's renormalization and the mixtures' softmax), the nine README prefill shapes
summed to 1911.6 ms against 1911.9 ms, each within 0.6 ms, so these divisions are off the critical path. In an isolated Pallas
loop :func:`divide` costs about 7 times as much as ``a / b``: 13.6 ns per TC VREG, against 1.9 ns. Where a division is on a
VALU-bound critical path, plain division is acceptable, as :func:`situ_sigmoid` does.

Each function was verified on device by exhaustive sweeps (every F32 or every BF16 input pattern) against the official maxima
measured on an NVIDIA B300: torch.sigmoid at most 3.4326 ulp over all F32 (2.2263 over BF16 inputs), and the fused SituAndMul
at most 7.9854 ulp over all BF16 (gate, up) pairs:

- :func:`sigmoid`: ``1 / (1 + e^-x)`` with a Cody-Waite reduced ``e^-x`` and a correctly rounded reciprocal; at most 3.3291
  ulp over all F32, NaN gives NaN. For a standalone sigmoid (the MoE router's FP32 logits, the MLA output gate).
- :func:`situ_sigmoid`: BF16 inputs only (``x * L_HI`` is exact in F32 for 8 significant bits); at most 2.9260 ulp over BF16
  inputs, which is above torch.sigmoid's own 2.2263, so it is for SiTU only: the fused SiTU is at most 6.0583 ulp.
- :func:`fla_sigmoid`: FLA's ``tl.sigmoid``, ``1 / (1 + exp(-x))``, which Mosaic lowers to ``vexp2`` and ``vrcp``, the same
  class as ex2.approx and div.full; for KDA's convolution SiLU, gates and beta.
- :func:`exp` and :func:`divide`: CUDA expf's class (1.46 ulp measured) and IEEE correctly rounded division; for the residual
  mixtures' softmax and the router's top-16 renormalization.

Ported from vllm-plrm ``native_precision`` (e9df303), whose docstrings give the derivations and the device sweeps.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

# The rows one chunk computes: an F32 (8, 128) tile. A whole block's dozen same-shape intermediates spill to TC VMEM; an
# 8-row chunk's stay in TC VREGs.
ROWS = 8
LOG2E = 1.4426950216293335  # fl32(log2 e) = 0x3FB8AA3B, as Mosaic's exp lowering
# Cody-Waite ln2: LN2_HI = 0x3F317200 has 15 significant bits, so n * LN2_HI is exact for |n| <= 151.
LN2_HI = 0.693145751953125
LN2_LO = 1.428606765330187e-06
# SiTU's log2e split: L_HI = 0x3FB8AA00 (15 significant bits) times a BF16 value is exact in F32.
L_HI = 1.44268798828125
L_LO_LN2 = 4.888494913757313e-06  # RN(L_LO * ln2) = 0x36A407DA, L_LO = RN(log2e - L_HI)
SITU_CLAMP = 104.0
SIGMOID_LOW = -88.0
SIGMOID_HIGH = 104.0


def by_rows(function: Callable[..., jax.Array], *arrays: jax.Array) -> jax.Array:
    """``function`` of 2-D ``arrays`` computed in chunks of ROWS rows and concatenated (the same values as one call). For
    Pallas callers; XLA fuses the elementwise functions whole."""
    rows = arrays[0].shape[0]
    if arrays[0].ndim != 2 or rows <= ROWS:
        return function(*arrays)
    return jnp.concatenate([function(*(array[row:row + ROWS] for array in arrays)) for row in range(0, rows, ROWS)], axis=0)


def exp(x: jax.Array) -> jax.Array:
    """F32 ``e^x`` in CUDA expf's class (1.46 ulp): ``n = floor(x log2e + 0.5)``, ``r = (x - n LN2_HI) - n LN2_LO``,
    ``exp2(RN(r log2e)) 2^n``; x clipped to [-104, 88] (below, the official result is subnormal, 0 on the TC; above,
    ``1 + e^x`` stays finite)."""
    x = jnp.clip(x, -104.0, 88.0)
    n = jnp.floor(x * LOG2E + 0.5)
    r = (x - n * LN2_HI) - n * LN2_LO
    power = jax.lax.bitcast_convert_type(jnp.maximum(n.astype(jnp.int32) + 127, 0) << 23, jnp.float32)
    return jnp.exp2(r * LOG2E) * power


def _split(x: jax.Array) -> jax.Array:
    """The high part of ``x`` with its low 12 significand bits cleared: both parts have at most 12 significant bits."""
    return jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(x, jnp.uint32) & jnp.uint32(0xFFFFF000), jnp.float32)


def _remainder(a: jax.Array, b: jax.Array, q: jax.Array) -> jax.Array:
    """The exact ``a - q b`` (Dekker's TwoProduct without FMA) for ``q`` within a few ulp of ``a / b``."""
    q_high, b_high = _split(q), _split(b)
    q_low, b_low = q - q_high, b - b_high
    p = q * b
    e = (((q_high * b_high - p) + q_high * b_low) + q_low * b_high) + q_low * b_low
    return (a - p) - e


def _significand(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``x = m 2^(e - 127)`` for a normal positive ``x``: ``m`` in [1, 2) and the biased exponent ``e``."""
    bits = jax.lax.bitcast_convert_type(x, jnp.int32)
    return jax.lax.bitcast_convert_type((bits & 0x007FFFFF) | 0x3F800000, jnp.float32), bits >> 23


def divide(a: jax.Array, b: jax.Array) -> jax.Array:
    """IEEE correctly rounded F32 ``a / b`` of same-shape ``a >= 0`` and finite ``b > 0``: the significands' quotient from ``vrcp``, corrected
    once by the exact remainder, then the midpoint test against the neighbour in the remainder's direction; the exponents'
    difference scales it (0 in the subnormal range, as the TC flushes)."""
    a_significand, a_exponent = _significand(a)
    b_significand, b_exponent = _significand(b)
    reciprocal = 1 / b_significand
    q = a_significand * reciprocal
    q = q + _remainder(a_significand, b_significand, q) * reciprocal
    r = _remainder(a_significand, b_significand, q)
    step = (r > 0).astype(jnp.int32) - (r < 0).astype(jnp.int32)
    t = jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(q, jnp.int32) + step, jnp.float32)
    beyond = r - (t - q) * 0.5 * b_significand
    q = jnp.where(((beyond > 0).astype(jnp.int32) - (beyond < 0).astype(jnp.int32)) * step > 0, t, q)
    power = jax.lax.bitcast_convert_type(jnp.clip(a_exponent - b_exponent + 127, 0, 254) << 23, jnp.float32)
    return jnp.where(a > 0, q * power, 0.0)


def _reciprocal_u32(d: jax.Array) -> jax.Array:
    """Correctly rounded ``1 / d`` for ``d >= 1`` (NaN stays NaN): ``q = vrcp(d)`` is within 1 ulp for every significand
    (exhaustive on device); twice the exact remainder is a u32 product of the 24-bit significands mod 2^32, and it moves q
    by one ulp across a midpoint. ``d > 2^126`` gives 0 (subnormal), which vrcp already returns."""
    q = 1 / d
    q_bits = jax.lax.bitcast_convert_type(q, jnp.uint32)
    big_d = (jax.lax.bitcast_convert_type(d, jnp.uint32) & jnp.uint32(0x007FFFFF)) | jnp.uint32(0x00800000)
    big_q = (q_bits & jnp.uint32(0x007FFFFF)) | jnp.uint32(0x00800000)
    twice = jax.lax.bitcast_convert_type(big_q * (big_d * jnp.uint32(0xFFFFFFFE)), jnp.int32)
    big_d = jax.lax.bitcast_convert_type(big_d, jnp.int32)
    up = (big_d - twice) >> 31  # -1 where the condition holds, else 0; both terms are below 2^28
    down = (twice + big_d) >> 31
    corrected = jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(q_bits, jnp.int32) - up + down, jnp.float32)
    return jnp.where(d > 2.0**126, 0.0, corrected)


def pow2(k: jax.Array) -> jax.Array:
    """``2^k`` of an integer-valued F32 ``k`` from its exponent bits: 0 for ``k <= -127`` (subnormal, as the TC flushes),
    ``k <= 127``. Pallas's ``vexp2`` gives the same for an integer argument, but HLO has no exp2: XLA expands ``exp2(k)`` to
    ``exp(k ln2)``, whose rounding of ``k ln2`` grows with ``|k|``."""
    return jax.lax.bitcast_convert_type(jnp.clip(k.astype(jnp.int32) + 127, 0, 254) << 23, jnp.float32)


def _exp_negative(x: jax.Array) -> jax.Array:
    """``e^-x`` for x in [SIGMOID_LOW, SIGMOID_HIGH]: ``k = RN(-x log2e)``, ``r = (x + k LN2_HI) + k LN2_LO`` (the first step
    exact), ``exp2(-r log2e) 2^k`` (``|r log2e| <= 0.5``)."""
    k = jnp.round(x * -LOG2E)
    r = (x + k * LN2_HI) + k * LN2_LO
    return jnp.exp2(r * -LOG2E) * pow2(k)


def sigmoid(x: jax.Array) -> jax.Array:
    """F32 sigmoid in torch.sigmoid's class (3.3291 ulp over all F32; NaN gives NaN). 24 VALU and 3 EUP a TC VREG."""
    return _reciprocal_u32(1 + _exp_negative(jnp.clip(x, SIGMOID_LOW, SIGMOID_HIGH)))


def situ_sigmoid(x: jax.Array, xla: bool = False) -> jax.Array:
    """SiTU's sigmoid of a BF16-representable F32 ``x`` (fast_linear; 6 VALU and 2 EUP a TC VREG):
    ``vrcp(1 + (p + p (c (-L_LO ln2))))``, ``c = clip(x, -104, 104)``, ``p = vexp2(c (-L_HI))``: ``c L_HI`` is exact,
    ``e^(-c L_LO)`` a first-order correction. The clip is needed (x = +inf: p = 0 times -inf) and is one vclamps. ``xla``:
    for XLA, whose exp2 is ``exp(y ln2)``, ``p = exp2(f) 2^n`` with ``n = RN(y)`` and the exact ``f = y - n``."""
    clamped = jnp.clip(x, -SITU_CLAMP, SITU_CLAMP)
    if xla:
        y = clamped * -L_HI
        n = jnp.round(y)
        p = jnp.exp2(y - n) * pow2(n)
    else:
        p = jnp.exp2(clamped * -L_HI)
    return 1 / (1 + (p + p * (clamped * -L_LO_LN2)))



def situ_and_mul(gate: jax.Array, up: jax.Array, sigmoid_fn: Callable[[jax.Array], jax.Array] = situ_sigmoid) -> jax.Array:
    """The official SituAndMul on F32 values of BF16 gate and up: ``4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)``, the gate
    factor first, then the product (``SituAndMul`` in the model's eager code)."""
    return (4.0 * jnp.tanh(gate / 4.0) * sigmoid_fn(gate)) * (25.0 * jnp.tanh(up / 25.0))


def fla_sigmoid(x: jax.Array) -> jax.Array:
    """FLA's ``tl.sigmoid``: ``1 / (1 + exp(-x))`` (vexp2 and vrcp), the class of the Triton kernel's ex2.approx and div.full."""
    return 1.0 / (1.0 + jnp.exp(-x))
