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
"""Split-e4m3 activations x e4m3 weights for MiniMax-M3 decode linears
(TPU_MINIMAX_M3_FP8_SPLIT_MAX_ROWS)."""

from collections.abc import Callable

import jax
import jax.numpy as jnp

_E4M3_MAX = 448.0
# The low term is quantized at 1/16 of the row scale: the high term's rounding
# error is at most half an e4m3 ulp (<= 16 * s at the top binade), so the
# scaled residual stays inside e4m3's range.
_SPLIT_LO = 16.0


def _pow2_scale(amax: jax.Array) -> jax.Array:
    """The smallest power of two ``s`` with ``amax / 448 <= s``, exactly
    (``exp2`` of an integer is not exact on every backend: on CPU it returns
    2^k (1 + eps), and then ``x / s`` is not exact)."""
    mant, expo = jnp.frexp(amax / _E4M3_MAX)  # q = mant * 2^expo, mant in [0.5, 1)
    expo = jnp.where(mant == 0.5, expo - 1, expo)
    return jnp.ldexp(jnp.ones_like(amax), expo)


def _row_scale(x2: jax.Array) -> jax.Array:
    """Power-of-two row scales (f32 ``[R, 1]``) of f32 rows ``x2 [R, K]``:
    dividing by them is exact."""
    amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True)
    amax = jnp.where(amax > 0, amax, 1.0)
    return jnp.exp2(jnp.ceil(jnp.log2(amax / _E4M3_MAX)))


def split_e4m3_terms(
    x: jax.Array, *, bf16: bool = False
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The activation split of `split_e4m3_matmul`: ``x[..., K]`` -> rows
    ``x2 [R, K]``'s ``hi``, ``lo`` (e4m3 ``[R, K]``) and power-of-two row
    scales ``s`` (f32 ``[R, 1]``).

    `bf16` (TPU_MINIMAX_M3_FP8_SPLIT_BF16) computes it on bf16 ``x`` itself
    rather than an f32 copy, with an exact power-of-two ``s`` (`_pow2_scale`):
    the abs-max is exact in any dtype; ``x / s`` is exact; ``hi`` rounds the
    8-bit bf16 significand to e4m3's 4 bits, so ``x / s - hi`` is a multiple
    of ``x / s``'s ulp of at most half an e4m3 ulp, i.e. at most 4 significant
    bits, exact in bf16, and so is its x16. The terms are then bitwise those
    of the f32 split with that exact ``s``; against the default (``exp2``
    scale) they differ where ``exp2`` is inexact."""
    k = x.shape[-1]
    if bf16 and x.dtype == jnp.bfloat16:
        x2 = x.reshape(-1, k)
        amax = jnp.max(jnp.abs(x2), axis=-1, keepdims=True).astype(jnp.float32)
        amax = jnp.where(amax > 0, amax, 1.0)
        s = _pow2_scale(amax)
    else:
        x2 = x.reshape(-1, k).astype(jnp.float32)
        s = _row_scale(x2)
    xs = x2 / s.astype(x2.dtype)
    hi = xs.astype(jnp.float8_e4m3fn)
    lo = ((xs - hi.astype(x2.dtype)) * _SPLIT_LO).astype(jnp.float8_e4m3fn)
    return hi, lo, s


def split_e4m3_matmul(
    x: jax.Array, w: jax.Array, w_scale: jax.Array, *, bf16: bool = False
) -> jax.Array:
    """``x @ w * w_scale`` for bf16 ``x[..., K]`` and e4m3 ``w[K, N]`` with the
    activations split into two e4m3 terms and one fp8 x fp8 matmul.

    Per row, ``s`` is a power of two that puts the row's abs-max at or below
    448; ``hi = e4m3(x / s)``, ``lo = e4m3((x / s - hi) * 16)``. Both terms
    share the weight push: the matmul runs over ``[hi; lo]`` (2 x rows),
    ``(y_hi + y_lo / 16) * s`` is accumulated in f32, rounded to x's dtype and
    scaled by ``w_scale``, which must be a power of two (as
    ``requantize_mxfp8_per_channel`` builds it) for that scaling to be exact.
    `bf16`: the split in bf16 with an exact power-of-two ``s``
    (`split_e4m3_terms`)."""
    hi, lo, s = split_e4m3_terms(x, bf16=bf16)
    y = jnp.dot(
        jnp.concatenate([hi, lo], axis=0), w, preferred_element_type=jnp.float32
    )
    return _combine(x, y, s, w_scale)


def split_e4m3_dot_matmul(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    split_dot: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
) -> jax.Array:
    """`split_e4m3_matmul` (default f32 split) with ``split_dot`` forming the
    two terms from the rows ``[R, K]`` and their scales ``s [R, 1]`` and
    contracting them to the f32 ``[2R, N]`` result
    (TPU_MINIMAX_M3_FP8_SPLIT_QKV_VMEM: `kernels.e4m3_dot.split_dot`)."""
    rows_x = x.reshape(-1, x.shape[-1])
    s = _row_scale(rows_x.astype(jnp.float32))
    return _combine(x, split_dot(rows_x, s, w), s, w_scale)


def _combine(x: jax.Array, y: jax.Array, s: jax.Array, w_scale: jax.Array) -> jax.Array:
    """``(y_hi + y_lo / 16) * s * w_scale`` in x's dtype and leading shape."""
    rows = y.shape[0] // 2
    out = (y[:rows] + y[rows:] * (1.0 / _SPLIT_LO)) * s
    # w_scale is a power of two, so scaling after the rounding is exact; in
    # x's dtype it needs no per-step f32 convert of the scale.
    out = out.astype(x.dtype) * w_scale.astype(x.dtype)
    return out.reshape(*x.shape[:-1], y.shape[-1])
