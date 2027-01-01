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
"""A layer's small parameters, read by a kernel out of every layer's stack.

A model may keep each small per-layer parameter (a norm weight, gate
biases) in one stack for all its layers: rows `[L, d]`, or columns `[k, L]`
for vectors shorter than 128 values (XLA lays out an `[L, k]` array of such
vectors column-major, which is the row-major layout of `[k, L]` that a
Pallas operand takes). A kernel takes the stack whole, with
the entry's index among its scalar-prefetch operands, so XLA doesn't copy
the entry out of the stack before each call:

- a row stack in VMEM through `row_spec`, which fetches the tile of rows
  that holds the entry, and `pick_row`, which takes the row out of it;
- a column stack whole in SMEM, read as `ref[j, index]`.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.cost_estimate import nbytes
from vllm_torchtpu.kernels.pow2_div import floor_div, floor_mod


def _block_rows(stack: jax.Array) -> int:
    """One tile of rows as XLA lays the stack out in HBM (the chip's sublane
    tiling for the stack's dtype), or all of a shorter stack."""
    tile = pltpu.get_tpu_info().get_sublane_tiling(stack.dtype)
    return min(stack.shape[0], tile)


def row_spec(stack: jax.Array, index: Callable[..., jax.Array]) -> pl.BlockSpec:
    """The block of a row stack `[L, d]` that holds row `index(*args)`, for
    the grid indices and scalar-prefetch refs `args` of an index map."""
    rows = _block_rows(stack)
    return pl.BlockSpec(
        (rows, stack.shape[1]), lambda *args: (floor_div(index(*args), rows), 0)
    )


def row_block_bytes(stack: jax.Array) -> int:
    """Bytes of the block `row_spec` fetches, for a kernel's cost estimate."""
    block = jax.ShapeDtypeStruct((_block_rows(stack), stack.shape[1]), stack.dtype)
    return nbytes(block)


def pick_row(block: jax.Array, index: jax.Array) -> jax.Array:
    """Row `index` of the stack, as f32 `[1, d]`, from the block `row_spec`
    fetched. Bit for bit: the other rows (padding past the stack's end, if
    the block runs over it) add zero bits. A masked sum over the tile,
    because Mosaic loads one row at a dynamic offset only for f32, not for
    packed dtypes such as bf16 and int8."""
    bits = lax.bitcast_convert_type(block.astype(jnp.float32), jnp.int32)
    at = lax.broadcasted_iota(jnp.int32, block.shape, 0) == floor_mod(
        index, block.shape[0]
    )
    # int32 also under jax_enable_x64, so the bitcast keeps the `[1, d]` shape.
    row = jnp.sum(jnp.where(at, bits, 0), axis=0, keepdims=True, dtype=jnp.int32)
    return lax.bitcast_convert_type(row, jnp.float32)
