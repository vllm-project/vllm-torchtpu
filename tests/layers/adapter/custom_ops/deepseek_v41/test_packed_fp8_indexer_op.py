# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Unit tests for the DeepSeek-V4.1 packed FP8 indexer adapter and selection."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41 import (
    index_candidates,
    indexer_select,
    packed_fp8_indexer_op,
)
from vllm_torchtpu.runner.dsv41_indexer_schedule import long_first_swaps


def test_compact_selected_and_supports_topk_width():
    rows = jnp.array([[5, -1, 2, 9, -1], [-1, -1, 0, -1, 3]], dtype=jnp.int32)
    got = np.asarray(indexer_select._compact_selected(rows))
    expected = np.array([[2, 5, 9, -1, -1], [0, 3, -1, -1, -1]], dtype=np.int32)
    np.testing.assert_array_equal(got, expected)

    assert indexer_select.supports_topk_width(512)
    assert indexer_select.supports_topk_width(4096)
    assert not indexer_select.supports_topk_width(0)
    assert not indexer_select.supports_topk_width(17)
    assert not indexer_select.supports_topk_width(4224)


def test_select_indices_from_scores_publishes_ascending_and_filters_candidates():
    rng = np.random.default_rng(7)
    rows, width, topk, block_size, cand_count = 4, 64, 8, 8, 3
    scores = jnp.asarray(rng.normal(size=(rows, width)), jnp.float32)
    lengths = jnp.array([64, 40, 12, 5], dtype=jnp.int32)
    empty_cands = jnp.full((rows, cand_count), -1, dtype=jnp.int32)

    selected, published = indexer_select.select_indices_from_scores(
        scores,
        lengths,
        empty_cands,
        topk=topk,
        block_size=block_size,
        candidate_write=True,
        sparse_logits=False,
        unordered=False,
    )
    assert selected.shape == (rows, topk)
    assert published.shape == (rows, cand_count)
    for r, row in enumerate(np.asarray(published)):
        live = row[row >= 0]
        assert np.all(row[live.size :] == -1)
        assert np.all(np.diff(live) > 0)
        # Newest visible block must always be published when lengths[r] > 0.
        newest_block = (int(lengths[r]) - 1) // block_size
        assert newest_block in live

    # Consumer with sparse_logits=True selects only from published blocks
    # (for rows whose batch_max > topk).
    filtered, passthrough = indexer_select.select_indices_from_scores(
        scores,
        lengths,
        published,
        topk=topk,
        block_size=block_size,
        candidate_write=False,
        sparse_logits=True,
        unordered=False,
    )
    np.testing.assert_array_equal(np.asarray(passthrough), np.asarray(published))
    for r in range(rows):
        allowed_blocks = set(int(b) for b in np.asarray(published[r]) if b >= 0)
        for idx in np.asarray(filtered[r]):
            if idx >= 0:
                assert int(idx) // block_size in allowed_blocks


def test_sparse_mqa_indexer_caches_prepared_candidates_across_layers(monkeypatch):
    calls: list[str] = []

    def fake_prepare(*args):
        calls.append("prepare_candidates")
        return ("prepared_handle",)

    def fake_select_prepared(q, *_args):
        calls.append("select_prepared")
        return torch.full((q.shape[0], 8), 42, dtype=torch.int32)

    def fake_select(q, *_args):
        calls.append("select")
        return (
            torch.full((q.shape[0], 8), 7, dtype=torch.int32),
            torch.zeros((q.shape[0], 4), dtype=torch.int32),
        )

    monkeypatch.setattr(
        packed_fp8_indexer_op,
        "_ops",
        {
            "prepare_candidates": fake_prepare,
            "select_prepared": fake_select_prepared,
            "select": fake_select,
        },
    )

    k_cache = types.SimpleNamespace(prefix="layer_group_0")
    layout = PackedFP8Layout(pages=4, page_size=128)
    cache = packed_fp8_indexer_op.PackedFP8IndexCacheRows(
        banks=(torch.zeros((4 * 33, 128), dtype=torch.int32),),
        layout=layout,
    )
    q = torch.zeros((4, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((4, 32), dtype=torch.float32)
    page_table = torch.zeros((2, 4), dtype=torch.int32)
    lengths = torch.full((4,), 256, dtype=torch.int32)
    requests = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    candidates = torch.zeros((4, 4), dtype=torch.int32)
    batch_max = torch.tensor([256], dtype=torch.int32)

    # Consumer layers share prepared candidate keys via stage_cache.
    stage_cache: dict = {}
    consumer_a = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache,
        topk_tokens=8,
        candidate_blocks=candidates,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    consumer_b = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache,
        topk_tokens=8,
        candidate_blocks=candidates,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    sel_a, _ = consumer_a(
        q,
        weights,
        cache,
        page_table,
        lengths,
        requests,
        candidates=candidates,
        batch_max=batch_max,
        unordered=True,
        score_width=256,
        stage_cache=stage_cache,
    )
    sel_b, _ = consumer_b(
        q,
        weights,
        cache,
        page_table,
        lengths,
        requests,
        candidates=candidates,
        batch_max=batch_max,
        unordered=True,
        score_width=256,
        stage_cache=stage_cache,
    )
    assert sel_a.eq(42).all() and sel_b.eq(42).all()
    assert calls == ["prepare_candidates", "select_prepared", "select_prepared"]

    # Dense source layer dispatches to `select`.
    source = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache,
        topk_tokens=8,
        candidate_blocks=candidates,
        candidate_block_size=8,
        candidate_source_layer=None,
        candidate_write=True,
    )
    sel_s, _ = source(
        q,
        weights,
        cache,
        page_table,
        lengths,
        requests,
        candidates=candidates,
        batch_max=batch_max,
        unordered=True,
        score_width=256,
        stage_cache=stage_cache,
    )
    assert sel_s.eq(7).all()
    assert calls[-1] == "select"


def test_can_gather_candidate_keys_and_long_first_swaps():
    assert index_candidates.can_gather_candidate_keys(8, 2048, 32768)
    assert not index_candidates.can_gather_candidate_keys(8, 2048, 16384)
    assert not index_candidates.can_gather_candidate_keys(4, 16, 1024)

    # Requests sorted longest-first via index swaps.
    lengths = [10, 500, 100, 500]
    swaps = long_first_swaps(lengths)
    arr = list(lengths)
    for a, b in swaps:
        arr[a], arr[b] = arr[b], arr[a]
    assert arr == sorted(lengths, reverse=True)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "rows,width,count",
    [(288, 131072, 2048), (16, 131072, 2048), (2, 67584, 4224)],
)
def test_publication_ascends(rows, width, count):
    """Candidate metadata relies on ascending, -1-suffixed published rows."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore publication requires TPU")
    rng = np.random.default_rng(11)
    scores = jnp.asarray(rng.normal(size=(rows, width)), jnp.float32)
    lengths = jnp.asarray(rng.integers(0, width + 1, rows), jnp.int32)
    published = indexer_select.publish_candidate_blocks(scores, lengths, count, 8, True)
    for row in np.asarray(published):
        live = row[row >= 0]
        assert np.all(row[live.size :] == -1) and np.all(np.diff(live) > 0)
