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
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/shared_gate_up.py
# at f8e6231713 (D tree).
"""The shared expert's gate_up and SwiGLU-OAI of an SP step's gathered e4m3
rows, as one kernel.

``x`` are e4m3 rows ``[T, K]`` with f32 row scales ``[T, 1]``, or the same
rows as 32-bit words ``[T, K / 4]`` (`sp_norm.col_words`: byte j of word
(r, c) is column ``c + j * K / 4``), whose byte planes are the K blocks.
The weight is this rank's e4m3 ``[K, 2 * I]`` (``[gate | up]``) with
per-channel f32 scales. The
gate_up rounds to bf16 as `quant._e4m3_rows_matmul` does, then the
activation runs in f32 and rounds once.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP8 = jnp.float8_e4m3fn
BLOCK_ROWS = 512
VMEM_LIMIT = 32 << 20


def _kernel(x_ref, s_ref, w_ref, ws_ref, o_ref, *, limit, alpha, beta):
    x = x_ref[...]
    if x.dtype != FP8:
        # Byte plane j (truncating int32 -> int8 keeps the low byte).
        planes = [(x >> (8 * j)).astype(jnp.int8) for j in range(4)]
        x = pltpu.bitcast(jnp.concatenate(planes, axis=1), FP8)
    acc = jnp.dot(x, w_ref[...], preferred_element_type=jnp.float32)
    gate_up = (acc * s_ref[...] * ws_ref[...]).astype(jnp.bfloat16)
    half = o_ref.shape[-1]
    gate = jnp.minimum(gate_up[:, :half].astype(jnp.float32), limit)
    up = jnp.clip(gate_up[:, half:].astype(jnp.float32), -limit, limit)
    o_ref[...] = (gate * jax.nn.sigmoid(alpha * gate) * (up + beta)).astype(o_ref.dtype)


def vmem_bytes(tm: int, k: int, n: int) -> int:
    """VMEM of `gate_up_act`'s blocks, double-buffered (the weight's block
    too), and its f32 product."""
    return 2 * (k * n + tm * k + tm * 4 + n * 4 + tm * n) + tm * n * 4


def supported(num_rows: int, hidden: int, n: int) -> bool:
    """Whether `gate_up_act` tiles ``num_rows`` rows of ``hidden`` against a
    ``[hidden, n]`` weight within its VMEM limit."""
    tm = min(BLOCK_ROWS, num_rows)
    return (
        num_rows % tm == 0
        and tm % 32 == 0
        and hidden % 128 == 0
        and n % 256 == 0
        and vmem_bytes(tm, hidden, n) <= VMEM_LIMIT * 3 // 4
    )


@functools.partial(jax.jit, static_argnames=("limit", "alpha", "beta", "block_rows"))
def gate_up_act(
    x: jax.Array,
    row_scale: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
    *,
    limit: float,
    alpha: float,
    beta: float,
    block_rows: int = BLOCK_ROWS,
) -> jax.Array:
    """bf16 ``act(bf16(x * row_scale @ w * w_scale))`` ``[T, I]``: e4m3 rows
    ``x [T, K]`` (or their `sp_norm.col_words` ``[T, K / 4]``),
    ``row_scale [T, 1]``,
    e4m3 ``w [K, 2 * I]`` and ``w_scale [2 * I]``."""
    pack = 4 if x.dtype in (jnp.int32, jnp.uint32) else 1
    assert pack == 4 or x.dtype == FP8, x.dtype
    if x.dtype == jnp.uint32:
        x = jax.lax.bitcast_convert_type(x, jnp.int32)
    rows, k = row_scale.shape[0], x.shape[1] * pack
    n = w.shape[1]
    assert x.shape[0] == rows and w.shape[0] == k, (x.shape, w.shape)
    assert supported(rows, k, n), (rows, k, n)
    tm = min(block_rows, rows)
    return pl.pallas_call(
        functools.partial(_kernel, limit=limit, alpha=alpha, beta=beta),
        grid=(rows // tm,),
        in_specs=[
            pl.BlockSpec((tm, k // pack), lambda i: (i, 0)),
            pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            pl.BlockSpec((k, n), lambda i: (0, 0)),
            pl.BlockSpec((1, n), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, n // 2), lambda i: (i, 0)),
        # Its reader (the combine) runs after the routed gmm calls, which need
        # the VMEM: an XLA-placed VMEM result is evicted by a copy the
        # TensorCore waits on.
        out_shape=pltpu.HBM((rows, n // 2), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=VMEM_LIMIT
        ),
    )(x, row_scale.astype(jnp.float32), w, w_scale.reshape(1, n).astype(jnp.float32))
