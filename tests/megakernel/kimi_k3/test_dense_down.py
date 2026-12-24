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
"""The stage dense FFN's down product (prefill_megakernel.dense_down, Pallas TPU
interpret mode on the CPU) matches XLA's F32 product bit for bit on operands
whose every sum is exact, over several row tiles and column blocks. The K order
itself is compared against XLA's in deviceless LLO dumps."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import prefill_megakernel as k

pytestmark = pytest.mark.cpu_test


def test_dense_down_matches_the_f32_product():
    rng = np.random.default_rng(0)
    rows, depth, width = 64, 512, 768
    middle = jnp.asarray(rng.integers(-8, 9, (rows, depth)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-8, 9, (depth, width)), jnp.bfloat16)
    want = jnp.dot(middle, w, preferred_element_type=jnp.float32)
    with pltpu.force_tpu_interpret_mode():
        got = k.dense_down(middle, w, tile_rows=16, block_cols=256)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
