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
for vectors shorter than 128 values (in the HLO of xprof traces on a v6e, XLA
laid out an `[L, k]` array column-major; a Pallas operand is row-major). In
those traces, XLA copied one layer's entry out of the stack before every
call of a kernel that took the entry as its own operand. A kernel instead
takes the stack whole, with the entry's index among its scalar-prefetch
operands:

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

# Bytes down one lane of a tile: 8 sublanes (`num_sublanes` of every chip in
# `pltpu.get_tpu_info`) of 32 bits.
_TILE_LANE_BYTES = 32


def _block_rows(stack: jax.Array) -> int:
    """One tile of rows (8 of 32-bit values, 16 of bf16), or all of a shorter
    stack."""
    return min(stack.shape[0], _TILE_LANE_BYTES // jnp.dtype(stack.dtype).itemsize)


def row_spec(stack: jax.Array, index: Callable[..., jax.Array]) -> pl.BlockSpec:
    """The block of a row stack `[L, d]` that holds row `index(*args)`, for
    the grid indices and scalar-prefetch refs `args` of an index map."""
    rows = _block_rows(stack)
    return pl.BlockSpec((rows, stack.shape[1]), lambda *args: (index(*args) // rows, 0))


def row_block_bytes(stack: jax.Array) -> int:
    """Bytes of the block `row_spec` fetches, for a kernel's cost estimate."""
    return _block_rows(stack) * stack.shape[1] * jnp.dtype(stack.dtype).itemsize


def pick_row(block: jax.Array, index: jax.Array) -> jax.Array:
    """Row `index` of the stack, as f32 `[1, d]`, from the block `row_spec`
    fetched. Bit for bit: the other rows (padding past the stack's end, if
    the block runs over it) add zero bits."""
    bits = lax.bitcast_convert_type(block.astype(jnp.float32), jnp.int32)
    at = lax.broadcasted_iota(jnp.int32, block.shape, 0) == index % block.shape[0]
    row = jnp.sum(jnp.where(at, bits, 0), axis=0, keepdims=True)
    return lax.bitcast_convert_type(row, jnp.float32)
