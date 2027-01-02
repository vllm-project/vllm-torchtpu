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
"""ragged_gather_v2_even (TPU_SC_RAGGED_GATHER_EVEN_SPLIT): the r5c2 line's
case of tests/kernels/ragged_gather_v2_test.py (kernel_version 3)."""

import jax
import jax.numpy as jnp
import pytest
from absl.testing import parameterized
from jax._src import test_util as jtu

from vllm_torchtpu.models.minimax_m3.experimental.kernels.sparse_core.ragged_gather_v2_even import (  # noqa: E501
    ragged_gather_v2 as ragged_gather_v2_even,
)

pytestmark = pytest.mark.tpu_test

jax.config.parse_flags_with_absl()


@jtu.with_config(jax_numpy_dtype_promotion="standard")
class GatherEvenTest(jtu.JaxTestCase):
    @parameterized.product(
        in_out_size=[(512, 400), (512, 1024)],
        start_end=[(3, 338), (10, 422)],
        hidden_size=[128, 512, 8192],
        dtype=[jnp.int4, jnp.int8, jnp.bfloat16, jnp.float32],
    )
    def test_sc_gather_even(self, in_out_size, hidden_size, start_end, dtype):
        in_size, out_size = in_out_size
        start, end = start_end
        start = min(start, out_size)
        end = min(end, out_size)
        key = jax.random.key(0)
        x = jax.random.normal(key, (in_size, hidden_size), jnp.float32)
        x = x.astype(dtype)
        indices = jax.random.randint(key, (out_size,), 0, in_size, jnp.int32)

        start_arr = jnp.array([start], jnp.int32)
        end_arr = jnp.array([end], jnp.int32)

        actual = ragged_gather_v2_even(x, indices, start_arr, end_arr)
        actual.block_until_ready()

        self.assertArraysEqual(actual[start:end], x[indices][start:end])

    @parameterized.product(
        start_end=[(0, 8000), (5, 8192), (0, 0)],
        dtype=[jnp.int8, jnp.bfloat16],
    )
    def test_sc_gather_even_many_subchunks(self, start_end, dtype):
        """Up to 8192 rows (512 sub-chunks of 16): each subcore runs several
        sub-chunks, with a remainder; (0, 0) is an EP rank with no local
        routes."""
        in_size, out_size, hidden_size = 512, 8192, 512
        start, end = start_end
        key = jax.random.key(1)
        x = jax.random.normal(key, (in_size, hidden_size), jnp.float32)
        x = x.astype(dtype)
        indices = jax.random.randint(key, (out_size,), 0, in_size, jnp.int32)

        actual = ragged_gather_v2_even(
            x, indices, jnp.array([start], jnp.int32), jnp.array([end], jnp.int32)
        )
        actual.block_until_ready()

        self.assertEqual(actual.shape, (out_size, hidden_size))
        self.assertArraysEqual(actual[start:end], x[indices][start:end])
