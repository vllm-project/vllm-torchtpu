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
"""One pass per-row e4m3 quantization with power-of-two scales
(TPU_MINIMAX_M3_SP_QUANT_PALLAS), the Pallas form of
sp_o_proj._quantize_rows_pow2.

XLA splits the chain into an abs-max reduce, an f32 relayout and a divide +
convert (~94 us per bf16 [8192, 1024] on tpu7x, against ~10 us for one read
of x and one e4m3 write). Here one block of rows is read once.

Same bits as the XLA chain: the scale ``2 ** ceil(log2(max(amax, 1e-30) /
448))`` is built from amax's exponent and mantissa bits (448 = 1.75 * 2**8,
so the ceil steps up exactly when amax's mantissa exceeds 1.75; amax is a
bf16 value or 1e-30, never within an f32 ulp of a step), and ``x / scale``
is ``x * 2 ** -k``, exact for a power of two.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
MAX_BLOCK_ROWS = 512
# Mantissa bits of 1.75 (448 = 1.75 * 2**8).
_M175 = 0x600000


def _pow2_exponent(amax: jax.Array) -> jax.Array:
    """k = ceil(log2(max(amax, 1e-30) / 448)), int32, for amax >= 0."""
    a = jnp.maximum(amax, jnp.float32(1e-30))
    bits = jax.lax.bitcast_convert_type(a, jnp.int32)
    e = jnp.right_shift(bits, 23) - 127
    mant = jnp.bitwise_and(bits, 0x7FFFFF)
    return e - 8 + (mant > _M175).astype(jnp.int32)


def _pow2(k: jax.Array) -> jax.Array:
    """2 ** k as f32, for normal-range int32 k."""
    return jax.lax.bitcast_convert_type(jnp.left_shift(k + 127, 23), jnp.float32)


def _kernel(x_ref, q_ref, s_ref):
    xf = x_ref[...].astype(jnp.float32)
    amax = jnp.max(jnp.abs(xf), axis=-1, keepdims=True)
    k = _pow2_exponent(amax)
    q_ref[...] = (xf * _pow2(-k)).astype(FP8)
    s_ref[...] = _pow2(k)


def _kernel_heads(x_ref, q_ref, s_ref):
    """``x [tm, H, D]`` (token-major heads, read in their own layout) ->
    e4m3 rows ``[tm, H * D]``."""
    heads, d = x_ref.shape[1], x_ref.shape[2]
    amax = None
    for i in range(heads):
        m = jnp.max(jnp.abs(x_ref[:, i, :].astype(jnp.float32)), axis=-1, keepdims=True)
        amax = m if amax is None else jnp.maximum(amax, m)
    k = _pow2_exponent(amax)
    inv = _pow2(-k)
    for i in range(heads):
        q_ref[:, i * d : (i + 1) * d] = (x_ref[:, i, :].astype(jnp.float32) * inv).astype(FP8)
    s_ref[...] = _pow2(k)


def block_rows(rows: int) -> int | None:
    """Row block for ``rows``, or None if the kernel cannot tile them (the
    caller then keeps the XLA chain)."""
    if rows <= MAX_BLOCK_ROWS:
        return rows
    for tm in (512, 256, 128, 64, 32):
        if rows % tm == 0:
            return tm
    return None


@functools.partial(jax.jit, static_argnames=("interpret",))
def quantize_rows_pow2(x: jax.Array, *, interpret: bool = False) -> tuple[jax.Array, jax.Array]:
    """(e4m3 rows of bf16 x [T, K], their power-of-two f32 scales [T, 1]).
    A token-major ``x [T, H, D]`` is read in that layout (rows [T, H * D])."""
    rows, k = x.shape[0], math.prod(x.shape[1:])
    tm = block_rows(rows)
    assert tm is not None, rows
    row = pl.BlockSpec((tm, k), lambda i: (i, 0))
    col = pl.BlockSpec((tm, 1), lambda i: (i, 0))
    if x.ndim == 3:
        kernel = _kernel_heads
        in_spec = pl.BlockSpec((tm, *x.shape[1:]), lambda i: (i, 0, 0))
    else:
        kernel = _kernel
        in_spec = row
    return pl.pallas_call(
        kernel,
        grid=(rows // tm,),
        in_specs=[in_spec],
        out_specs=[row, col],
        out_shape=[
            jax.ShapeDtypeStruct((rows, k), FP8),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=32 << 20
        ),
        interpret=interpret,
    )(x)
