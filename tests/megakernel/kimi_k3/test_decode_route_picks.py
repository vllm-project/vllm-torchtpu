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
    across lanes), forced (+1e4 on 16 experts), a lane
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


def _routes_as_lanes(scores_vmem, probabilities, top_k, after_selection):
    """_pick_routes_as_lanes's lane vectors as the other pickers' list of picks."""
    experts, picked = decode_megakernel._pick_routes_as_lanes(
        scores_vmem, probabilities, top_k, after_selection
    )
    return [(experts[:, j], picked[:, j]) for j in range(top_k)]


@pytest.mark.parametrize("data", ["random", "ties", "forced", "lane_ties", "zeros"])
@pytest.mark.parametrize(
    "picker",
    [
        decode_megakernel._pick_routes_by_sorted_lanes,
        decode_megakernel._pick_routes_by_lane,
        decode_megakernel._pick_routes_by_lane_order,
        _routes_as_lanes,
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


def _local_routes_loop(ids, probabilities, first_local, local_experts, live_rows):
    """_route_hidden_states's per-pick loop: local picks fill the first slots in pick
    order, the total adds every pick in order (FP32), null rows total 1."""
    rows = len(ids)
    selected = np.zeros((rows, TOP_K), np.int32)
    picked = np.zeros((rows, TOP_K), np.float32)
    counts = np.zeros(rows, np.int32)
    totals = np.zeros(rows, np.float32)
    for pick in range(TOP_K):
        local = ids[:, pick] - first_local
        owned = (local >= 0) & (local < local_experts) & live_rows
        for row in np.flatnonzero(owned):
            selected[row, counts[row]] = local[row]
            picked[row, counts[row]] = probabilities[row, pick]
        counts += owned
        totals = (totals + probabilities[:, pick]).astype(np.float32)
    return selected, picked, counts, np.where(live_rows, totals, np.float32(1.0))


@pytest.mark.parametrize("rows", [24, 136])
@pytest.mark.parametrize("first_local_expert", [0, 28, 868])
def test_local_routes_from_lanes_match_the_pick_loop(rows, first_local_expert):
    """Same slots, counts and probability bits, null rows included."""
    rng = np.random.default_rng(rows + first_local_expert)
    ids = np.stack([rng.choice(896, TOP_K, replace=False) for _ in range(rows)])
    ids = ids.astype(np.int32)
    ids[::5, : TOP_K // 2] = first_local_expert + np.arange(TOP_K // 2)  # many local
    probabilities = rng.random((rows, TOP_K), np.float32)
    live_rows = rng.random(rows) > 0.2

    def kernel(ids_ref, probabilities_ref, live_ref, *out_refs):
        selected_ref, picked_ref, counts_ref, totals_ref = out_refs
        lanes = (rows, 128)
        routes = decode_megakernel._local_routes_from_lanes(
            jnp.zeros(lanes, jnp.int32).at[:, :TOP_K].set(ids_ref[...]),
            jnp.zeros(lanes, jnp.float32).at[:, :TOP_K].set(probabilities_ref[...]),
            TOP_K,
            first_local_expert,
            28,
            live_ref[:, 0] != 0,
        )
        selected, picked, counts, totals = routes
        selected_ref[...], picked_ref[...] = selected, picked
        counts_ref[...], totals_ref[...] = counts[:, None], totals[:, None]

    got = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((rows, TOP_K), jnp.int32),
            jax.ShapeDtypeStruct((rows, TOP_K), jnp.float32),
            jax.ShapeDtypeStruct((rows, 1), jnp.int32),
            jax.ShapeDtypeStruct((rows, 1), jnp.float32),
        ),
        interpret=True,
    )(ids, probabilities, live_rows.astype(np.int32)[:, None])
    want = _local_routes_loop(ids, probabilities, first_local_expert, 28, live_rows)
    for got_value, want_value in zip(got, want, strict=True):
        got_value = np.asarray(got_value).reshape(want_value.shape)
        assert np.array_equal(got_value.view(np.uint32), want_value.view(np.uint32))
