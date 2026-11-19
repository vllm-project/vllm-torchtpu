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
"""The stage MoE's top-16 route selection (select_top16) in interpret mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels.prefill_moe import routing_topk_kernel

pytestmark = pytest.mark.cpu_test


def _inputs(data, seed, rows=256):
    """Sigmoid scores and a bias: random, coarsely rounded (ties), all equal
    or zero, and with a score that the bias sends to -inf."""
    rng = np.random.default_rng(seed)
    raw = 1 / (1 + np.exp(-3 * rng.standard_normal((rows, 896))))
    bias = 0.1 * rng.standard_normal((1, 896))
    if data == "ties":
        raw, bias = np.round(raw * 8) / 8, np.round(bias * 4) / 4
    if data == "equal":
        raw[: rows // 2], raw[rows // 2 :], bias[:] = 0.5, 0.0, 0.0
    if data == "inf":
        bias[0, ::5] = -np.inf
    return raw.astype(np.float32), bias.astype(np.float32)


@pytest.mark.parametrize("data", ["random", "ties", "equal", "inf"])
def test_select_top16_matches_sorted_scores(data):
    raw, bias = _inputs(data, seed=len(data))
    with pltpu.force_tpu_interpret_mode():
        ids, probs = jax.block_until_ready(
            routing_topk_kernel.select_top16(jnp.asarray(raw), jnp.asarray(bias))
        )
    experts = np.arange(896)
    # Highest score first, the lower expert on a tie.
    expected = np.stack([np.lexsort((experts, -s))[:16] for s in raw + bias])
    picked = np.take_along_axis(raw, expected, axis=1)
    total = np.maximum(picked.sum(axis=1, keepdims=True), 1e-30)
    np.testing.assert_array_equal(np.asarray(ids), expected)
    np.testing.assert_allclose(np.asarray(probs), picked / total, rtol=1e-6)
