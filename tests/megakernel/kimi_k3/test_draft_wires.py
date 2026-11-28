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
"""The DP2 draft's row-paired reduction wires carry the BF16 partials of
dspark.pack's lane wires: a round trip returns the BF16 values and eight
partials sum to the same FP32 bits (Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import dspark, dspark_dp2

pytestmark = pytest.mark.cpu_test

CHUNK = dspark.CHUNK


@pytest.mark.parametrize("rows", [8, 16, 48, 64])
def test_row_pair_wires_sum_the_lane_wires_bits(rows):
    pack_pairs, unpack_pairs = dspark_dp2._pack_row_pairs, dspark_dp2._unpack_row_pairs

    def kernel(partials_ref, pairs_ref, lanes_ref, round_ref, pair_wire, lane_wire):
        for k in range(8):
            pair_wire[k] = pack_pairs(partials_ref[k].astype(jnp.bfloat16))
            lane_wire[k] = dspark.pack(partials_ref[k].astype(jnp.bfloat16))
        round_ref[...] = unpack_pairs(pair_wire[0])
        pairs_ref[...] = sum(unpack_pairs(pair_wire[k]) for k in range(8))
        lanes_ref[...] = sum(dspark.unpack(lane_wire[k], rows, CHUNK) for k in range(8))

    key = jax.random.PRNGKey(rows)
    partials = jax.random.normal(key, (8, rows, CHUNK), jnp.float32) * 100
    pairs, lanes, round_trip = pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((rows, CHUNK), jnp.float32),) * 3,
        scratch_shapes=(
            pltpu.VMEM((8, rows // 2, CHUNK), jnp.float32),
            pltpu.VMEM((8, rows * CHUNK // 256, 128), jnp.float32),
        ),
        interpret=pltpu.InterpretParams(),
    )(partials)
    expected = partials[0].astype(jnp.bfloat16).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(round_trip), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(pairs), np.asarray(lanes))
