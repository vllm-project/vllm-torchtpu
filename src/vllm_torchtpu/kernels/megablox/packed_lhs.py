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
"""Carry GMM's row-local FP8 blocks and BF16 scales through a single gather."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BLOCK = 512
HIDDEN = 6144
_PAYLOAD = HIDDEN // 2
_ROWS = 128


def packed_width() -> int:
    # Scales occupy just 12 lanes. Two extra vectors let SparseCore cover
    # 3328 words in two 1664-column DMAs instead of five 640-column DMAs.
    return _PAYLOAD + 2 * pltpu.get_tpu_info().num_lanes


def quantize_block(
    x: jax.Array, dtype: jnp.dtype, limit: float
) -> tuple[jax.Array, jax.Array]:
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True) / limit
    inv = jnp.where(scale == 0, 0, 1 / scale)
    return (x * inv).astype(dtype), scale


def pack(x: jax.Array) -> jax.Array:
    """Encode before all-gather. No floating point operations on packed words."""
    assert x.dtype == jnp.bfloat16 and x.shape == (1024, HIDDEN)
    width = packed_width()

    def kernel(src, dst):
        scales = jnp.zeros((_ROWS, width - _PAYLOAD), jnp.bfloat16)
        lane = jax.lax.broadcasted_iota(jnp.int32, scales.shape, 1)
        dtype = jnp.dtype(jnp.float8_e4m3fn)
        for start in range(0, HIDDEN, BLOCK):
            q, scale = quantize_block(
                src[:, start : start + BLOCK], dtype, float(jnp.finfo(dtype).max)
            )
            # bitcast packs the second-last dimension. Fold each row in two
            # first, so the permutation can gather any one row independently.
            dst[:, start // 2 : (start + BLOCK) // 2] = pltpu.bitcast(
                q.reshape(-1, BLOCK // 2), jnp.bfloat16
            )
            scales = jnp.where(lane == start // BLOCK, scale, scales)
        dst[:, _PAYLOAD:] = scales

    return pl.pallas_call(
        kernel,
        grid=(x.shape[0] // _ROWS,),
        in_specs=[pl.BlockSpec((_ROWS, HIDDEN), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((_ROWS, width), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((x.shape[0], width), x.dtype),
        name="pack_gmm_lhs",
    )(x)


def unpack_block(x: jax.Array, start: int) -> tuple[jax.Array, jax.Array]:
    words = x[:, start // 2 : (start + BLOCK) // 2]
    q = pltpu.bitcast(words, jnp.float8_e4m3fn).reshape(x.shape[0], BLOCK)
    scales = x[:, _PAYLOAD : _PAYLOAD + pltpu.get_tpu_info().num_lanes]
    lane = jax.lax.broadcasted_iota(jnp.int32, scales.shape, 1)
    scale = jnp.max(jnp.where(lane == start // BLOCK, scales, 0), axis=1, keepdims=True)
    return q, scale
