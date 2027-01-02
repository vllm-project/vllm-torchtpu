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

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from tests.utils.interpret import v6e_device, v6e_interpreter
from vllm_torchtpu.kernels.layer_stacks import pick_row, row_block_bytes, row_spec

# The CPU lane runs the kernel in the interpreter, sized for a v6e; the TPU
# lane compiles it through Mosaic.
_LANES = [
    pytest.param(v6e_interpreter, id="interpret"),
    pytest.param(contextlib.nullcontext, id="tpu", marks=pytest.mark.tpu_test),
]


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
    )(jnp.asarray([index], jnp.int32), stack)


def _check_rows(rows, dtype):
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


@pytest.mark.parametrize("lane", _LANES)
@pytest.mark.parametrize(
    ("rows", "dtype"),
    [
        (42, jnp.bfloat16),  # tiles of 8 rows on a v6e; the last one partial
        (41, jnp.float32),  # tiles of 8
        (5, jnp.bfloat16),  # shorter than a tile: the whole stack
        (1, jnp.float32),  # one layer
    ],
)
def test_reads_each_row_bit_for_bit(lane, rows, dtype):
    with lane():
        _check_rows(rows, dtype)


def test_reads_each_row_bit_for_bit_with_x64():
    """Under jax_enable_x64 the masked sum stays int32, so the row keeps its
    `[1, d]` shape."""
    with jax.enable_x64(True), v6e_interpreter():
        _check_rows(42, jnp.bfloat16)


@pytest.mark.parametrize(
    ("chip", "rows", "dtype", "block_rows"),
    [
        ("TPU v6e", 42, jnp.bfloat16, 8),
        ("TPU v6e", 41, jnp.float32, 8),
        ("TPU v6e", 70, jnp.int8, 32),
        ("TPU v6e", 5, jnp.bfloat16, 5),
        ("TPU v6e", 100, jnp.int4, 64),
        ("TPU7x", 42, jnp.bfloat16, 16),
    ],
)
def test_row_block_bytes_count_the_block_row_spec_fetches(
    chip, rows, dtype, block_rows
):
    """The block is one tile of the stack's HBM layout on the chip: a v7x
    tiles bf16 by 16 rows where a v6e tiles it by 8."""
    stack = jnp.zeros((rows, 256), dtype)
    mesh = AbstractMesh((), (), abstract_device=AbstractDevice(chip, 1, "tpu"))
    with use_abstract_mesh(mesh):
        assert row_spec(stack, lambda i: 0).block_shape == (block_rows, 256)
        bits = block_rows * 256 * jax.dtypes.itemsize_bits(dtype)
        assert row_block_bytes(stack) == bits // 8


def test_row_block_bytes_round_a_partial_byte_up():
    """A short int4 stack of 5 x 3 elements fills 60 bits: 8 bytes, as
    `cost_estimate.nbytes` counts it."""
    with v6e_device():
        assert row_block_bytes(jnp.zeros((5, 3), jnp.int4)) == 8
