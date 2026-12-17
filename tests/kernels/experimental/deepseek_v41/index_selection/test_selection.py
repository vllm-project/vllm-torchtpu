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
"""Score tile scheduling and dispatch, isolated from TPU implementations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection import selection
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.pipeline import (
    pipeline_score_topk,
)


@pytest.mark.parametrize(
    "tiles,bounded,serial",
    [
        (1, True, False),
        (3, False, True),
        (4, False, False),
        (5, True, False),
        (17, True, False),
        (18, True, False),
    ],
)
def test_permuted_pipeline(tiles, bounded, serial):
    order = jnp.roll(jnp.arange(tiles), 1)
    blank = jnp.full((3 * tiles,), -1, jnp.int32)

    def score(start, group):
        return start + jnp.arange(3)

    def select(tile, values, group):
        return values, jnp.full((3,), tile)

    rows, owners = pipeline_score_topk(
        tiles,
        3,
        score,
        select,
        (blank, blank),
        bounded=bounded,
        serial=serial,
        tile_order=order,
    )
    np.testing.assert_array_equal(rows, np.arange(3 * tiles))
    np.testing.assert_array_equal(owners, np.arange(3 * tiles) // 3)


@pytest.mark.parametrize("case", ["padded", "decode", "narrow", "wide", "short"])
def test_select_topk_tiles(monkeypatch, case):
    # Shrink the score budget so small arrays reach the same tile decisions.
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(selection, "_INDEX_UNTILED_SCORE_ELEMENTS", 6 * 256)
    monkeypatch.setattr(selection, "_INDEX_SHORT_PREFILL_MIN_TOKENS", 24)
    monkeypatch.setattr(selection, "paged_mqa_key_tile", lambda *args: 128)
    monkeypatch.setattr(selection, "indexer_query_rows", lambda *args: 6)
    monkeypatch.setattr(selection.streaming_topk, "is_supported", lambda *a, **kw: True)
    monkeypatch.setattr(selection.block_topk, "is_supported", lambda *a, **kw: True)
    starts = []

    def score(
        q,
        banks,
        weights,
        lengths,
        pages,
        *,
        query_start_loc,
        query_start,
        query_count,
        max_model_len,
        **kwargs,
    ):
        if case == "decode":
            starts.append(int(query_start))
        rows = jax.lax.dynamic_slice_in_dim(q[:, 0, 0], query_start, query_count)
        lens = jax.lax.dynamic_slice_in_dim(lengths, query_start, query_count)
        owner = (
            jnp.searchsorted(
                query_start_loc, query_start + jnp.arange(query_count), side="right"
            )
            - 1
        )
        return jnp.stack(
            [rows, lens, jnp.full_like(rows, max_model_len), pages[owner, 0]], axis=1
        ).astype(jnp.int32)

    def pick(scores, lengths, *, skip_short_rows, **kwargs):
        assert skip_short_rows
        return scores

    monkeypatch.setattr(selection, "fp8_paged_mqa_logits", score)
    monkeypatch.setattr(selection.block_topk, "block_topk", pick)

    def serial(scores, lengths, *, start):
        return scores, None

    tokens = 7 if case == "padded" else 12 if case == "decode" else 24
    split = 3 if case == "padded" else tokens // 2
    offsets = jnp.array([0, split, tokens], jnp.int32)
    requests = (jnp.arange(tokens) >= split).astype(jnp.int32)
    lengths = np.arange(tokens, dtype=np.int32) + 1
    if case == "wide":
        lengths[-1] = 200
    if case == "short":
        lengths[:] = 2
    if case == "padded":
        requests = requests.at[-1].set(-1)
    rows = jnp.arange(tokens)
    got = selection.select_topk_indices(
        jnp.broadcast_to(rows[:, None, None], (tokens, 32, 128)),
        (),
        jnp.array([[2, 0], [3, 1]], jnp.int32),
        jnp.ones((tokens, 32)),
        jnp.asarray(lengths),
        requests,
        jnp.array([lengths.max()]),
        offsets,
        PackedFP8Layout(4),
        4,
        case != "padded",
        256,
        from_scores=serial,
        narrow_prefill=case in ("narrow", "wide", "short"),
    )
    if case == "short":
        np.testing.assert_array_equal(got, np.tile([0, 1, -1, -1], (tokens, 1)))
        return
    if case == "decode":
        assert starts == [6, 0]
    if case == "padded":
        lengths[-1] = 0
    else:
        lengths[lengths <= 4] = 0
    expected = np.column_stack(
        (
            np.arange(tokens),
            lengths,
            np.full(tokens, 128 if case == "narrow" else 256),
            np.where(np.arange(tokens) < split, 2, 3),
        )
    )
    np.testing.assert_array_equal(got, expected)
