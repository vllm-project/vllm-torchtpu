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
"""The score/top-k tile pipelines write every tile's selection once, in place."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import indexer

TILE, WIDTH, K = 4, 32, 3


def _problem(num_tiles):
    rng = np.random.default_rng(num_tiles)
    queries = jnp.asarray(rng.normal(size=(num_tiles * TILE, 8)), jnp.float32)
    keys = jnp.asarray(rng.normal(size=(WIDTH, 8)), jnp.float32)
    expected = jax.lax.top_k(queries @ keys.T, K)[1]
    return queries, keys, expected


def _callbacks(queries, keys, groups):
    def prepare(tile):
        return jax.lax.dynamic_slice_in_dim(queries, tile * TILE, TILE)

    def score(prepared, group=None):
        groups.append(("score", group))
        return prepared @ keys.T

    def select(tile, scores, group=None):
        groups.append(("select", group))
        return jax.lax.top_k(scores, K)[1]

    def write(tile, selected, output):
        return jax.lax.dynamic_update_slice_in_dim(output, selected, tile * TILE, 0)

    return prepare, score, select, write


@pytest.mark.parametrize("num_tiles", [1, 2, 3, 4, 5, 17])
@pytest.mark.parametrize(
    "pipeline",
    [indexer.pipeline_score_topk_unrolled, indexer.pipeline_score_topk_bounded],
)
def test_grouped_pipelines_match_direct_selection(pipeline, num_tiles):
    queries, keys, expected = _problem(num_tiles)
    groups = []
    prepare, score, select, write = _callbacks(queries, keys, groups)
    output = jnp.full(expected.shape, -1, jnp.int32)
    result = jax.jit(lambda o: pipeline(num_tiles, prepare, score, select, write, o))(
        output
    )
    np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))


@pytest.mark.parametrize("num_tiles", [1, 2, 3, 4, 7])
def test_fori_pipeline_matches_direct_selection(num_tiles):
    queries, keys, expected = _problem(num_tiles)
    prepare, score, select, write = _callbacks(queries, keys, [])
    output = jnp.full(expected.shape, -1, jnp.int32)
    result = jax.jit(
        lambda o: indexer.pipeline_score_topk(
            num_tiles,
            prepare,
            lambda p: score(p),
            lambda t, s: select(t, s),
            write,
            o,
        )
    )(output)
    np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))


def test_bounded_pipeline_groups_pairs_and_leaves_the_last_selection_ungrouped():
    queries, keys, _ = _problem(3)
    groups = []
    prepare, score, select, write = _callbacks(queries, keys, groups)
    output = jnp.zeros((3 * TILE, K), jnp.int32)
    jax.jit(
        lambda o: indexer.pipeline_score_topk_bounded(
            3, prepare, score, select, write, o
        )
    )(output)
    scores = [g for kind, g in groups if kind == "score"]
    selects = [g for kind, g in groups if kind == "select"]
    assert scores[0] is None and selects[-1] is None
    assert scores[1:] == selects[:-1]
    assert len(set(scores[1:])) == 2 and None not in scores[1:]


@pytest.mark.parametrize(
    "pipeline",
    [indexer.pipeline_score_topk_unrolled, indexer.pipeline_score_topk_bounded],
)
def test_pipelines_require_a_tile(pipeline):
    with pytest.raises(ValueError, match="at least one tile"):
        pipeline(0, None, None, None, None, None)


@pytest.mark.parametrize("num_tiles,falls_back", [(16, False), (17, True)])
def test_bounded_pipeline_falls_back_past_16_tiles(monkeypatch, num_tiles, falls_back):
    calls = []
    fori = indexer.pipeline_score_topk

    def counting(*args):
        calls.append(args[0])
        return fori(*args)

    monkeypatch.setattr(indexer, "pipeline_score_topk", counting)
    queries, keys, expected = _problem(num_tiles)
    prepare, score, select, write = _callbacks(queries, keys, [])
    output = jnp.full(expected.shape, -1, jnp.int32)
    result = indexer.pipeline_score_topk_bounded(
        num_tiles, prepare, score, select, write, output
    )
    np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
    assert calls == ([num_tiles] if falls_back else [])
