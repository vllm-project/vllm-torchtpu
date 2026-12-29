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
"""A kernel reads a layer's row out of a stack of every layer's rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.layer_stacks import pick_row, row_block_bytes, row_spec


def _read_row(stack, index):
    def kernel(idx_ref, block_ref, out_ref):
        row = pick_row(block_ref[...], idx_ref[0])
        out_ref[...] = jnp.broadcast_to(row, out_ref.shape)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[row_spec(stack, lambda i, idx: idx[0])],
            out_specs=pl.BlockSpec((8, stack.shape[1]), lambda i, idx: (0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((8, stack.shape[1]), jnp.float32),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(jnp.asarray([index], jnp.int32), stack)


@pytest.mark.parametrize(
    ("rows", "dtype"),
    [
        (42, jnp.bfloat16),  # tiles of 16 rows; the last one partial
        (41, jnp.float32),  # tiles of 8
        (5, jnp.bfloat16),  # shorter than a tile: the whole stack
        (1, jnp.float32),  # one layer
    ],
)
def test_reads_each_row_bit_for_bit(rows, dtype):
    stack = np.random.default_rng(rows).standard_normal((rows, 256)).astype(np.float32)
    # Values a masked sum of floats would change: -0.0 and NaN.
    stack[:, :4] = [-0.0, np.nan, np.inf, 0.0]
    stack = jnp.asarray(stack, dtype)
    for index in sorted({0, rows // 2, rows - 1}):
        got = np.asarray(jax.jit(_read_row)(stack, index))
        want = np.asarray(stack[index].astype(jnp.float32))
        np.testing.assert_array_equal(
            got.view(np.int32), np.broadcast_to(want.view(np.int32), got.shape)
        )


@pytest.mark.parametrize(
    ("rows", "dtype", "block_rows"),
    [(42, jnp.bfloat16, 16), (41, jnp.float32, 8), (5, jnp.bfloat16, 5)],
)
def test_row_block_bytes_count_the_block_row_spec_fetches(rows, dtype, block_rows):
    stack = jnp.zeros((rows, 256), dtype)
    assert row_spec(stack, lambda i: 0).block_shape == (block_rows, 256)
    assert row_block_bytes(stack) == block_rows * 256 * jnp.dtype(dtype).itemsize
