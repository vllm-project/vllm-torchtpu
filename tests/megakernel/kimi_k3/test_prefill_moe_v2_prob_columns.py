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
"""The v2 down combine's probability columns hold each visit row's probability,
bit for bit, in every lane (Pallas TPU interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe.v2 import loops

pytestmark = pytest.mark.cpu_test

ROUTES = 4096


@pytest.mark.parametrize("rows", [128, 192, 256])
def test_prob_columns_hold_each_rows_probability_in_every_lane(rows):
    probs = np.random.default_rng(rows).random(ROUTES).astype(np.float32)
    starts = np.array(
        [0, 1, 127, 128, 129, 1000, ROUTES - rows, ROUTES - rows + 5, ROUTES - 1],
        np.int32,
    )

    def kernel(start_ref, prob_rows_ref, out_ref):
        routes = loops.FlatRoutes(
            None, None, start_ref, None, 0, prob_rows=prob_rows_ref
        )
        for visit in range(len(starts)):
            for k, chunk in enumerate(routes.prob_columns(visit, rows)):
                count = min(128, rows - 128 * k)
                out_ref[visit, 128 * k : 128 * k + count, :] = chunk[:count]

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((len(starts), rows, 128), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        interpret=True,
    )(jnp.asarray(starts), jnp.asarray(probs.reshape(-1, 128)))
    out = np.asarray(out)
    for visit, start in enumerate(starts):
        listed = min(rows, ROUTES - start)  # rows past the list are padding: any value
        np.testing.assert_array_equal(
            out[visit, :listed],
            np.broadcast_to(probs[start : start + listed, None], (listed, 128)),
        )
