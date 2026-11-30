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
"""The decode router's top-16 pickers against its argmax tree, in interpret mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel

pytestmark = pytest.mark.cpu_test

TOP_K = 16


def _argmax_tree_picks(scores, probabilities):
    """_route_hidden_states's argmax path: each lane's best part, ties in
    PART_TIE_ORDER, then the first lane; the winner's score becomes -inf."""
    scores = scores.copy()
    ids = np.zeros((len(scores), TOP_K), np.int32)
    for row, row_scores in enumerate(scores):
        for pick in range(TOP_K):
            parts = row_scores.reshape(7, 128)
            order = decode_megakernel.PART_TIE_ORDER
            best_part = np.array(order)[np.argmax(parts[list(order)], axis=0)]
            lane = int(np.argmax(parts[best_part, np.arange(128)]))
            ids[row, pick] = best_part[lane] * 128 + lane
            row_scores[ids[row, pick]] = -np.inf
    return ids, np.take_along_axis(probabilities, ids, axis=1)


def _scores(data, rows):
    """Corrected router scores: random, coarsely rounded (ties within and
    across lanes), forced (+1e4 on 16 experts, as the bench replay), a lane
    holding a row's top-7 tied, signed zeros, and a lane whose parts 1-6 win
    while its part 0 is left last."""
    rng = np.random.default_rng(len(data))
    probabilities = 1 / (1 + np.exp(-3 * rng.standard_normal((rows, 896))))
    scores = probabilities + 0.05 * rng.standard_normal((1, 896))
    if data == "ties":
        scores = np.round(scores * 8) / 8
    if data == "forced":
        for row in scores:
            lane = rng.integers(128)
            forced = np.concatenate(
                [lane + 128 * np.arange(0, 7, 2), rng.choice(896, 12, replace=False)]
            )
            row[np.unique(forced)[:TOP_K]] += 1e4
    if data == "lane_ties":
        scores = np.round(scores * 4) / 4
        for row, row_scores in enumerate(scores):
            row_scores[row % 128 :: 128] = 50.0
    if data == "zeros":
        scores[:] = 0.0
        scores[:, ::3] = -0.0
    if data == "six_won":
        for row, row_scores in enumerate(scores):
            row_scores[row % 128 + 128 :: 128] = 50.0
            row_scores[row % 128] = -50.0
    return scores.astype(np.float32), probabilities.astype(np.float32)


def _picks(picker, scores, probabilities):
    rows = len(scores)

    def kernel(scores_ref, probabilities_ref, ids_ref, picked_ref, workspace):
        workspace[:, :896] = scores_ref[...]
        routes = picker(
            workspace, probabilities_ref[...], TOP_K, lambda selection: None
        )
        ids_ref[...] = jnp.stack([ids for ids, _ in routes], axis=1)
        picked_ref[...] = jnp.stack([picked for _, picked in routes], axis=1)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows, TOP_K), jnp.int32),
            jax.ShapeDtypeStruct((rows, TOP_K), jnp.float32),
        ),
        scratch_shapes=[pltpu.VMEM((rows, 1024), jnp.float32)],
        interpret=True,
    )(scores, probabilities)


@pytest.mark.parametrize("data", ["random", "ties", "forced", "lane_ties", "zeros"])
@pytest.mark.parametrize(
    "picker",
    [
        decode_megakernel._pick_routes_by_sorted_lanes,
        decode_megakernel._pick_routes_by_lane,
        decode_megakernel._pick_routes_by_lane_order,
    ],
)
def test_route_picks_match_the_argmax_tree(picker, data):
    """Same experts in the same order, same probability bits."""
    scores, probabilities = _scores(data, rows=24)
    want_ids, want_probabilities = _argmax_tree_picks(scores, probabilities)
    ids, picked = map(np.asarray, _picks(picker, scores, probabilities))
    np.testing.assert_array_equal(ids, want_ids)
    assert np.array_equal(picked.view(np.uint32), want_probabilities.view(np.uint32))


@pytest.mark.parametrize(
    "data", ["random", "ties", "forced", "lane_ties", "zeros", "six_won"]
)
def test_lane_order_masks_mark_exactly_the_picked_experts(data):
    scores, probabilities = _scores(data, rows=24)
    want_ids, _ = _argmax_tree_picks(scores, probabilities)
    rows = len(scores)

    def kernel(scores_ref, probabilities_ref, masks_ref, workspace):
        workspace[:, :896] = scores_ref[...]
        masks = []
        decode_megakernel._pick_routes_by_lane_order(
            workspace, probabilities_ref[...], TOP_K, lambda selection: None, masks
        )
        masks_ref[...] = jnp.concatenate(masks, axis=1).astype(jnp.int32)

    masks = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, 896), jnp.int32),
        scratch_shapes=[pltpu.VMEM((rows, 1024), jnp.float32)],
        interpret=True,
    )(scores, probabilities)
    want = np.zeros((rows, 896), bool)
    np.put_along_axis(want, want_ids, True, axis=1)
    np.testing.assert_array_equal(np.asarray(masks) != 0, want)
