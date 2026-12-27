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
"""`quant._e4m3_rows_matmul` on e4m3 rows that come as int32 words.

An SP step can all-gather its e4m3 rows as int32 words ``[T / 4, K]`` (word
row i holds rows 4i..4i+3: `sp_norm.add_norm_quant`'s ``words``), the form a
SparseCore gather reads without a relayout. XLA cannot contract such words
as rows without relaying them out too; this kernel reads each block of words
as the e4m3 rows it holds (`pltpu.bitcast`, the same bytes) and runs the
same product: one full-K e4m3 x e4m3 dot per row block with f32
accumulation, then ``* row_scale * w_scale`` and one bf16 rounding.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
BLOCK_ROWS = 512
VMEM_LIMIT = 32 << 20


def _kernel(x_ref, s_ref, w_ref, ws_ref, o_ref):
    x = pltpu.bitcast(x_ref[...], FP8)
    acc = jnp.dot(x, w_ref[...], preferred_element_type=jnp.float32)
    o_ref[...] = (acc * s_ref[...] * ws_ref[...]).astype(o_ref.dtype)


def _vmem_bytes(tm: int, k: int, n: int) -> int:
    """Double-buffered blocks (the weight's too) and the f32 product."""
    return 2 * (k * n + tm * k + tm * 128 * 4 + n * 4 + tm * n * 2) + tm * n * 4


def supported(rows: int, k: int, n: int) -> bool:
    """Whether `words_rows_matmul` tiles ``rows`` rows of ``k`` against a
    ``[k, n]`` weight within its VMEM limit."""
    tm = min(BLOCK_ROWS, rows)
    return (
        rows % tm == 0
        and tm % 32 == 0
        and k % 128 == 0
        and n % 128 == 0
        and _vmem_bytes(tm, k, n) <= VMEM_LIMIT * 3 // 4
    )


@functools.partial(jax.jit, static_argnames=("block_rows", "interpret"))
def words_rows_matmul(
    words: jax.Array,
    row_scale: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    block_rows: int = BLOCK_ROWS,
    interpret: bool = False,
) -> jax.Array:
    """bf16 ``[T, N]`` = ``bf16(dot(rows, w) * row_scale * w_scale)`` for the
    e4m3 rows ``[T, K]`` that int32 ``words [T / 4, K]`` hold, their f32
    ``row_scale [T, 1]``, an e4m3 ``w [K, N]`` and ``w_scale [N]``."""
    rows, k = row_scale.shape[0], words.shape[1]
    n = w.shape[1]
    if words.dtype != jnp.int32 or words.shape[0] * 4 != rows or w.shape[0] != k:
        raise ValueError(f"words {words.shape} {words.dtype}, {rows} rows, w {w.shape}")
    if not supported(rows, k, n):
        raise ValueError(f"words_rows_matmul does not tile [{rows}, {k}] x [{k}, {n}]")
    tm = min(block_rows, rows)
    return pl.pallas_call(
        _kernel,
        grid=(rows // tm,),
        in_specs=[
            pl.BlockSpec((tm // 4, k), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            pl.BlockSpec((k, n), lambda i: (0, 0)),
            pl.BlockSpec((1, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, n), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, n), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=VMEM_LIMIT
        ),
        name=f"minimax_m3_e4m3_words_matmul-k_{k}-n_{n}",
        interpret=interpret,
    )(
        words,
        row_scale.astype(jnp.float32),
        w,
        w_scale.reshape(1, n).astype(jnp.float32),
    )
