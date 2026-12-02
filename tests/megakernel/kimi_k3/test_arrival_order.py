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
"""The grouped routed tail's arrival-order loop runs each index once, the lowest
ready one first (Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "released_by, expected",
    [
        ((-1, -1, -1, -1), (0, 1, 2, 3)),  # all ready: index order
        # Each index is ready once the one it names has run.
        ((3, 0, -1, 2), (2, 3, 0, 1)),
        ((-1, 2, -1), (0, 2, 1)),
        ((1, -1), (1, 0)),
    ],
)
def test_in_arrival_order_runs_the_lowest_ready_index_first(released_by, expected):
    count = len(released_by)

    def kernel(released_by_ref, order_ref, ready_ref, runs_ref):
        for i in range(count):
            ready_ref[i] = (released_by_ref[i] < 0).astype(jnp.int32)
        runs_ref[0] = 0

        def body(i):
            order_ref[runs_ref[0]] = i
            runs_ref[0] += 1
            for j in range(count):
                ready_ref[j] = jnp.where(released_by_ref[j] == i, 1, ready_ref[j])

        decode_megakernel._in_arrival_order(count, lambda i: ready_ref[i] == 1, body)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    order = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((count,), jnp.int32),
        in_specs=[smem],
        out_specs=smem,
        scratch_shapes=[pltpu.SMEM((count,), jnp.int32), pltpu.SMEM((1,), jnp.int32)],
        interpret=True,
    )(jnp.asarray(released_by, jnp.int32))
    np.testing.assert_array_equal(np.asarray(order), expected)


def test_in_arrival_order_readiness_sees_the_done_bits():
    count = 3
    # Index 0 is ready once index 2 has run, 2 once 1 has, 1 at once.
    after = {0: 2, 1: None, 2: 1}

    def kernel(order_ref, runs_ref):
        runs_ref[0] = 0

        def ready(i, done):
            ready_now = jnp.bool_(False)
            for index, before in after.items():
                ok = True if before is None else ((done >> before) & 1) == 1
                ready_now = jnp.where(i == index, ok, ready_now)
            return ready_now

        def body(i):
            order_ref[runs_ref[0]] = i
            runs_ref[0] += 1

        decode_megakernel._in_arrival_order(count, ready, body, ready_sees_done=True)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    order = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((count,), jnp.int32),
        out_specs=smem,
        scratch_shapes=[pltpu.SMEM((1,), jnp.int32)],
        interpret=True,
    )()
    np.testing.assert_array_equal(np.asarray(order), (1, 2, 0))
