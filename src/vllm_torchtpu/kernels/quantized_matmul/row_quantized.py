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

"""Per-channel FP8 matmul whose activation quantization is one Pallas pass.

``xla_quantized_matmul`` quantizes its activations in two XLA passes over
them (a row abs-max reduce, then the scale and convert); here one kernel
reads each row block once and writes the FP8 rows and their scales, with
the arithmetic of ``shared_expert._quantize_rows``, and the dot and its
scale epilogue stay XLA's, op for op.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import get_tpu_version
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul

FP8_MAX = 448.0
# Rows per grid step: a power of two >= 128 (the 1-D scale block), or every
# row in one step. v7, 1024 x 5120: 256 and 512 measured alike.
BLOCK_ROWS = 256
# Widest rows measured; a block's VMEM grows with the width.
MAX_WIDTH = 5120
# Token counts between BLOCK_ROWS and this that are not a multiple of it run
# as one block, in FP8 row tiles (v7: 320 rows measured); fewer rows keep
# XLA's two small passes.
MAX_SINGLE_BLOCK_ROWS = 512
# A single block takes the default scoped VMEM; compiled up to this many
# elements (320 x 5120, 480 x 2304), wider blocks keep XLA's passes.
MAX_SINGLE_BLOCK_ELEMENTS = 320 * 5120
_FP8_ROW_TILE = 32


def block_rows(tokens: int, width: int) -> int | None:
    """Rows per grid step of ``quantize_rows``, or None outside its envelope."""
    if width % 128 or width > MAX_WIDTH or tokens <= 0:
        return None
    if tokens % BLOCK_ROWS == 0:
        return BLOCK_ROWS
    if (
        BLOCK_ROWS < tokens < MAX_SINGLE_BLOCK_ROWS
        and tokens % _FP8_ROW_TILE == 0
        and tokens * width <= MAX_SINGLE_BLOCK_ELEMENTS
    ):
        return tokens
    return None


def row_scale(maximum):
    """FP8 row scale of a row's abs max, as quantize_tensor's: XLA computes
    its ``abs_max / 448`` as this multiply by the reciprocal (pinned by the
    bitwise tests)."""
    s = maximum * jnp.float32(1.0 / FP8_MAX)
    return jnp.where(s == 0, 1.0, s)


def is_supported(x: jax.Array, w: jax.Array, scale: jax.Array) -> bool:
    """Whether the activation quantization runs as the Pallas pass."""
    return (
        x.ndim == 2
        and w.ndim == 2
        and block_rows(*x.shape) is not None
        and w.shape[0] == x.shape[1]
        and scale.shape == (w.shape[1],)
        and x.dtype == jnp.bfloat16
        and w.dtype == jnp.float8_e4m3fn
        and scale.dtype == jnp.float32
        and get_tpu_version() == 7
    )


def _quantize_kernel(x_ref, q_ref, s_ref):
    a = x_ref[...].astype(jnp.float32)
    s = row_scale(jnp.max(jnp.abs(a), axis=1, keepdims=True))
    q_ref[...] = jnp.clip(a / s, -FP8_MAX, FP8_MAX).astype(q_ref.dtype)
    # Lane-dense, as the dot's epilogue reads the scales: a [T, 1] output
    # cost a relayout before the dot.
    s_ref[...] = jnp.transpose(jnp.broadcast_to(s, (s.shape[0], 128)))[0]


def quantize_rows(x: jax.Array, dtype=jnp.float8_e4m3fn) -> tuple[jax.Array, jax.Array]:
    """(FP8 rows, f32 row scales [T]) of ``quantize_tensor(x, dtype)``."""
    t, k = x.shape
    rows = block_rows(t, k)
    if rows is None:
        raise ValueError(f"no row quantization for {x.shape}")
    return pl.pallas_call(
        _quantize_kernel,
        grid=(t // rows,),
        in_specs=[pl.BlockSpec((rows, k), lambda i: (i, 0))],
        out_specs=(
            pl.BlockSpec((rows, k), lambda i: (i, 0)),
            pl.BlockSpec((rows,), lambda i: (i,)),
        ),
        out_shape=(
            jax.ShapeDtypeStruct((t, k), dtype),
            jax.ShapeDtypeStruct((t,), jnp.float32),
        ),
        # The default VMEM limit: one sized to the block (two buffers in and
        # out and its f32 rows) measured 2.3 us slower at 1024 x 5120 (v7).
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="fp8_quantize_rows",
    )(x)


def row_quantized_matmul(x: jax.Array, w: jax.Array, scale: jax.Array) -> jax.Array:
    """``xla_quantized_matmul(x, w, scale)``, bit for bit; the activation
    quantization is one Pallas pass where ``is_supported``."""
    if not is_supported(x, w, scale):
        return xla_quantized_matmul(x, w, scale)
    q, x_scale = quantize_rows(x, w.dtype)
    out = jax.lax.dot_general(
        q, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    out *= x_scale[:, None]
    out *= scale[None, :]
    return out.astype(x.dtype)
