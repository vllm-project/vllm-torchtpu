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
"""gmm_v2's lhs quantization, run ahead of the matmul.

`quantize_lhs_packed` quantizes rows per `LHS_QUANT_BLOCK_SIZE` columns with
`gmm_v2.quantize_lhs_block`, the function gmm_v2's kernel quantizes with, and
packs each row with its scales (`gmm_v2.PACKED_LHS_SCALE_COLS`), so
`gmm_v2(packed, ..., lhs_packed_dtype=x.dtype)` gives exactly `gmm_v2(x, ...)`.
A collective between the two moves about half the bytes of `x`.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    LHS_QUANT_BLOCK_SIZE,
    PACKED_LHS_SCALE_COLS,
    pack_lhs_scales,
    quantize_lhs_block,
)

# Rows per grid step: a sequence-parallel shard (<= 64 rows at TP 32) is one.
_BLOCK_ROWS = 128


def _quantize_lhs_packed_kernel(x_ref, out_ref, *, q_dtype: jnp.dtype):
    rows, k = x_ref.shape
    q_ref = out_ref.bitcast(q_dtype)
    scales = []
    for start in range(0, k, LHS_QUANT_BLOCK_SIZE):
        cols = pl.ds(start, LHS_QUANT_BLOCK_SIZE)
        block_q, block_scale = quantize_lhs_block(x_ref[:, cols], q_dtype)
        q_ref[:, cols] = block_q
        scales.append(block_scale)
    out_ref[:, pl.ds(k, PACKED_LHS_SCALE_COLS)] = pack_lhs_scales(
        jnp.concatenate(scales, axis=1)
    )


def quantize_lhs_packed(
    x: jax.Array, q_dtype: jnp.dtype = jnp.float8_e4m3fn
) -> jax.Array:
    """`[m, k]` -> int8 `[m, k + PACKED_LHS_SCALE_COLS]`: each row quantized
    to q_dtype as gmm_v2 quantizes its lhs, then its scales' bytes."""
    m, k = x.shape
    if k % LHS_QUANT_BLOCK_SIZE or k % PACKED_LHS_SCALE_COLS:
        raise ValueError(f"k={k} is not a multiple of {LHS_QUANT_BLOCK_SIZE}")
    block_rows = min(m, _BLOCK_ROWS)
    width = k + PACKED_LHS_SCALE_COLS
    return pl.pallas_call(
        functools.partial(_quantize_lhs_packed_kernel, q_dtype=jnp.dtype(q_dtype)),
        out_shape=jax.ShapeDtypeStruct((m, width), jnp.int8),
        grid=(pl.cdiv(m, block_rows),),  # rows are independent: an edge block is fine
        in_specs=[pl.BlockSpec((block_rows, k), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((block_rows, width), lambda i: (i, 0)),
        name=f"quantize_lhs_packed-m_{m}-k_{k}",
    )(x)
