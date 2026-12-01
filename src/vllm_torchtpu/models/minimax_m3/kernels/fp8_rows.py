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
"""Few-row bf16 activations x e4m3 weights in one Pallas kernel
(TPU_MINIMAX_M3_DENSE_T8_MODE, decode token buckets).

At c4 decode (8 rows) the XLA split-e4m3 path (`fp8_split`) runs 3-4 small
programs per linear (abs-max, the e4m3 split, the dot, the epilogue). This
kernel streams the weight in column blocks and does the rest in VMEM:

- ``split``: the split-e4m3 terms of `fp8_split.split_e4m3_terms` (exact
  power-of-two row scale), one fp8 x fp8 MXU pass over ``[hi; lo]``.
- ``bf16``: ``x @ bf16(w)`` with the weight block upcast in VMEM (lossless,
  the same math as the unsplit bf16 path).

Both end with ``bf16(acc) * w_scale`` like the XLA paths (``w_scale`` is a
power of two, so that rounding happens once).
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_E4M3_MAX = 448.0
_SPLIT_LO = 16.0
MODES = ("split", "bf16")


def _pow2_ceil(q: jax.Array) -> jax.Array:
    """The smallest power of two >= ``q`` for positive normal f32 ``q``, from
    its bits (exact; the same value as `fp8_split._pow2_scale`)."""
    bits = jax.lax.bitcast_convert_type(q, jnp.int32)
    expo = jnp.right_shift(bits, 23)
    expo = jnp.where((bits & 0x7FFFFF) != 0, expo + 1, expo)
    return jax.lax.bitcast_convert_type(jnp.left_shift(expo, 23), jnp.float32)


def _kernel(x_ref, w_ref, ws_ref, o_ref, *, mode: str, rows: int, pad_rows: int):
    if mode == "bf16":
        acc = jnp.dot(
            x_ref[...], w_ref[...].astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    else:
        x = x_ref[...].astype(jnp.float32)
        amax = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
        amax = jnp.where(amax > 0, amax, 1.0)
        s = _pow2_ceil(amax * (1.0 / _E4M3_MAX))
        xs = x / s
        hi = xs.astype(jnp.float8_e4m3fn).astype(jnp.float32)
        lo = (xs - hi) * _SPLIT_LO
        parts = [hi, lo]
        if pad_rows > 2 * rows:
            parts.append(jnp.zeros((pad_rows - 2 * rows, x.shape[1]), jnp.float32))
        a = jnp.concatenate(parts, axis=0).astype(jnp.float8_e4m3fn)
        y = jnp.dot(a, w_ref[...], preferred_element_type=jnp.float32)
        acc = (y[:rows] + y[rows : 2 * rows] * (1.0 / _SPLIT_LO)) * s
    o_ref[...] = acc.astype(o_ref.dtype) * ws_ref[...].astype(o_ref.dtype)


def default_block_n(k: int, n: int, itemsize: int = 1) -> int:
    """Column block: ~1.5 MB of weight per step, at least 3 steps when the
    weight allows, a multiple of 128 dividing ``n`` (the best of 128..1536 at
    8 rows on tpu7x for qkv and o_proj; whole-N blocks measured slower)."""
    if n % 128:
        return n
    target = max(128, (1536 * 1024) // max(1, k * itemsize) // 128 * 128)
    bn = min(target, max(128, n // 3 // 128 * 128), n)
    while n % bn:
        bn -= 128
    return bn


@functools.partial(jax.jit, static_argnames=("mode", "block_n", "vmem", "interpret"))
def e4m3_rows_matmul(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    mode: str = "split",
    block_n: int | None = None,
    vmem: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """``bf16(x @ w) * w_scale`` for bf16 ``x[..., K]`` (few rows), e4m3
    ``w[K, N]`` and its power-of-two per-channel ``w_scale[N]``.

    `vmem`: no grid; every operand is a whole VMEM array, so XLA copies the
    weight in (and can prefetch it under earlier ops) instead of the kernel
    streaming it from HBM."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    lead = x.shape[:-1]
    k, n = w.shape
    x2 = x.reshape(-1, k)
    rows = x2.shape[0]
    bn = block_n or default_block_n(k, n)
    pad_rows = -(-2 * rows // 32) * 32
    kernel = functools.partial(_kernel, mode=mode, rows=rows, pad_rows=pad_rows)
    out_shape = jax.ShapeDtypeStruct((rows, n), x.dtype)
    if vmem:
        spec = pl.BlockSpec(memory_space=pltpu.VMEM)
        out = pl.pallas_call(
            kernel,
            in_specs=[spec, spec, spec],
            out_specs=spec,
            out_shape=out_shape,
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 << 20),
            interpret=interpret,
        )(x2, w, w_scale.reshape(1, n))
        return out.reshape(*lead, n)
    out = pl.pallas_call(
        kernel,
        grid=(n // bn,),
        in_specs=[
            pl.BlockSpec((rows, k), lambda j: (0, 0)),
            pl.BlockSpec((k, bn), lambda j: (0, j)),
            pl.BlockSpec((1, bn), lambda j: (0, j)),
        ],
        out_specs=pl.BlockSpec((rows, bn), lambda j: (0, j)),
        out_shape=out_shape,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=32 << 20
        ),
        interpret=interpret,
    )(x2, w, w_scale.reshape(1, n))
    return out.reshape(*lead, n)
