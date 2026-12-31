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
"""The sigmoid routing kernel against the TPU `select_experts` math without
expert groups (CPU interpret or TPU)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_off_tpu
from vllm_torchtpu.kernels.sigmoid_topk_router import sigmoid_topk_router


@pytest.fixture(autouse=True)
def _v6e_off_tpu():
    """Off a TPU, the kernels' `row_spec` asks `pltpu.get_tpu_info()` for a
    v6e's tiling."""
    with v6e_off_tpu():
        yield


EXPERTS, TOPK, SCALE = 512, 16, 2.5
# The layer's bias in a stack of 21 layers' biases, in its partial last tile.
LAYERS, AT = 21, 18


def _interpret():
    """The Pallas interpreter off a TPU (called in tests, not at import)."""
    return jax.default_backend() != "tpu"


# Each value test runs on the CPU lane (the interpreter) and, marked, on the
# TPU lane (compiled).
LANES = pytest.mark.parametrize(
    "lane", ["any", pytest.param("tpu", marks=pytest.mark.tpu_test)]
)


def _reference(logits, bias, renormalize=True, scale=SCALE):
    """`select_experts`: sigmoid, top-k on the biased scores, the unbiased
    scores as weights, renormalized and scaled."""
    scores = torch.from_numpy(logits).sigmoid()
    _, ids = torch.topk(scores + torch.from_numpy(bias), TOPK, dim=-1)
    weights = scores.gather(-1, ids)
    if renormalize:
        weights = weights / torch.clamp(weights.sum(-1, keepdim=True), min=1e-20)
    return (weights * scale).numpy(), ids.numpy()


def _route(logits, bias, renormalize=True, scale=SCALE):
    """Route with `bias` as row `AT` of a stack of other layers' biases."""
    stack = np.random.default_rng(1).standard_normal((LAYERS, EXPERTS))
    stack = stack.astype(np.float32)
    stack[AT] = bias
    weights, ids = sigmoid_topk_router(
        jnp.asarray(logits),
        jnp.asarray(stack),
        jnp.asarray([AT], jnp.int32),
        topk=TOPK,
        renormalize=renormalize,
        scale=scale,
        interpret=_interpret(),
    )
    return np.asarray(weights), np.asarray(ids)


def _lane(lane):
    if lane == "tpu" and _interpret():
        pytest.skip("needs a TPU")


@pytest.mark.parametrize("rows", [16, 600])  # decode; a partial block
@pytest.mark.parametrize("renormalize, scale", [(True, SCALE), (False, 1.0)])
@LANES
def test_routing_matches_select_experts(rows, renormalize, scale, lane):
    _lane(lane)
    rng = np.random.default_rng(rows)
    logits = rng.standard_normal((rows, EXPERTS)).astype(np.float32)
    bias = (rng.standard_normal(EXPERTS) * 0.1).astype(np.float32)

    weights, ids = _route(logits, bias, renormalize, scale)

    want_weights, want_ids = _reference(logits, bias, renormalize, scale)
    np.testing.assert_array_equal(ids, want_ids)
    # The sigmoid's last ulp may differ.
    np.testing.assert_allclose(weights, want_weights, rtol=1e-6, atol=0)


@LANES
def test_ties_go_to_the_lowest_id_and_dead_rows_stay_nan(lane):
    _lane(lane)
    logits = np.zeros((8, EXPERTS), np.float32)
    logits[1] = np.nan
    weights, ids = _route(logits, np.zeros(EXPERTS, np.float32))

    np.testing.assert_array_equal(ids[0], np.arange(TOPK))
    np.testing.assert_allclose(weights[0], SCALE / TOPK, rtol=1e-6)
    assert np.isnan(weights[1]).all()


@pytest.mark.tpu_test
def test_router_estimates_its_selection_passes_and_reads_one_bias_tile():
    logits = jnp.zeros((16, EXPERTS), jnp.float32)
    stack = jnp.zeros((LAYERS, EXPERTS), jnp.float32)
    got = kernel_cost_estimates(
        lambda logits, stack, index: sigmoid_topk_router(
            logits, stack, index, topk=TOPK, renormalize=True, scale=SCALE
        ),
        logits,
        stack,
        jnp.asarray([AT], jnp.int32),
    )["sigmoid_topk_router"]
    assert got["flops"] == 16 * EXPERTS * (1 + 4 * TOPK)
    assert got["transcendentals"] == 16 * EXPERTS
    # The index, the logits, both outputs and the 8-row f32 tile of the bias.
    assert got["bytes_accessed"] == 4 + (16 * EXPERTS + 2 * 16 * TOPK + 8 * EXPERTS) * 4
