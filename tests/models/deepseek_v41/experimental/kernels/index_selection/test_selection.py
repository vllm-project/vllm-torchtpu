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

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection import (
    selection,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.cache import (  # noqa: E501
    PackedFP8Layout,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.pipeline import (  # noqa: E501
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


def test_pipeline_scheduling_group_slot():
    from vllm_torchtpu.kernels import scheduling_groups

    score_groups = []
    select_groups = []

    def score(start, group):
        score_groups.append(group)
        return start + jnp.arange(3)

    def select(tile, values, group):
        select_groups.append(group)
        return values

    pipeline_score_topk(
        4,
        3,
        score,
        select,
        jnp.full((12,), -1, jnp.int32),
        bounded=True,
        scheduling_group_slot=5,
    )
    base = scheduling_groups.slot_scheduling_group_ids(5, 3)
    assert score_groups == [None, base, base + 1, base + 2]
    assert select_groups == [base, base + 1, base + 2, None]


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
    monkeypatch.setattr(
        selection.fused_score_topk, "is_supported", lambda *a, **kw: False
    )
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

    def pick(scores, *, valid_lengths, k, **kwargs):
        return scores

    monkeypatch.setattr(selection, "fp8_paged_mqa_logits", score)
    monkeypatch.setattr(selection.streaming_topk, "streaming_topk", pick)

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
    expected = np.column_stack(
        (
            np.arange(tokens),
            lengths,
            np.full(tokens, 128 if case == "narrow" else 256),
            np.where(np.arange(tokens) < split, 2, 3),
        )
    )
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "mode",
    ["fused_no_blocks", "fused_skip_short", "fused_finalize", "streaming_blocks"],
)
def test_select_topk_blocks_publishing(monkeypatch, mode):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    # Large enough that rows == tokens == 12 on this decode batch, so only
    # `blocks is not None` forces the bounded pipeline on the streaming fallback.
    monkeypatch.setattr(selection, "_INDEX_UNTILED_SCORE_ELEMENTS", 12 * 256)
    monkeypatch.setattr(selection, "paged_mqa_key_tile", lambda *args: 128)
    monkeypatch.setattr(selection, "indexer_query_rows", lambda *args: 6)

    supported_widths = []

    def fake_streaming_supported(width, k, **kwargs):
        supported_widths.append((width, k))
        return True

    monkeypatch.setattr(
        selection.streaming_topk, "is_supported", fake_streaming_supported
    )
    use_fused = mode != "streaming_blocks"
    monkeypatch.setattr(
        selection.fused_score_topk,
        "is_supported",
        lambda *a, **kw: use_fused,
    )

    fused_calls = []

    def fake_fused(
        q,
        banks,
        pages,
        weights,
        lengths,
        query_start_loc,
        *,
        layout,
        topk,
        width,
        query_size,
        maxima_block,
        publish,
        skip_short_rows,
        scheduling_group_slot=None,
    ):
        fused_calls.append(
            dict(
                pages_cols=pages.shape[1],
                lengths=np.asarray(lengths),
                offsets=np.asarray(query_start_loc),
                topk=topk,
                width=width,
                query_size=query_size,
                maxima_block=maxima_block,
                publish=publish,
                skip_short_rows=skip_short_rows,
                scheduling_group_slot=scheduling_group_slot,
            )
        )
        rows = q[:, 0, 0].astype(jnp.int32)
        vals = jnp.stack(
            [rows, lengths, jnp.full_like(rows, width), rows + 100], axis=1
        ).astype(jnp.int32)
        pub = vals[:, :publish] + 500
        return (vals, pub) if publish else vals

    monkeypatch.setattr(
        selection.fused_score_topk, "fused_score_and_block_topk", fake_fused
    )

    score_calls = []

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
        score_calls.append(
            dict(
                query_start=int(query_start),
                query_count=query_count,
                max_model_len=max_model_len,
            )
        )
        rows = jax.lax.dynamic_slice_in_dim(q[:, 0, 0], query_start, query_count)
        lens = jax.lax.dynamic_slice_in_dim(lengths, query_start, query_count)
        return jnp.stack(
            [rows, lens, jnp.full_like(rows, max_model_len), rows + 100], axis=1
        ).astype(jnp.int32)

    monkeypatch.setattr(selection, "fp8_paged_mqa_logits", score)

    publish_calls = []
    streaming_calls = []

    def fake_streaming_topk(
        scores, *, valid_lengths, k, scheduling_group_id=None, **kw
    ):
        streaming_calls.append(scheduling_group_id)
        return scores

    def stub_publish(
        scores, row_lengths, count, block_size, unordered, *, scheduling_group_id=None
    ):
        publish_calls.append(
            dict(
                count=count,
                block_size=block_size,
                unordered=unordered,
                group=scheduling_group_id,
            )
        )
        return scores[:, :count] + 200

    monkeypatch.setattr(selection.streaming_topk, "streaming_topk", fake_streaming_topk)

    tokens, split = 12, 6
    offsets = jnp.array([0, split, tokens], jnp.int32)
    requests = (jnp.arange(tokens) >= split).astype(jnp.int32).at[-1].set(-1)
    lengths = np.arange(tokens, dtype=np.int32) + 10
    rows = jnp.arange(tokens)
    if mode == "fused_no_blocks":
        blocks = None
    elif mode == "streaming_blocks":
        blocks = selection.TileBlocks(count=2, block_size=2, publish=stub_publish)
    elif mode == "fused_skip_short":
        blocks = selection.TileBlocks(
            count=2,
            block_size=2,
            publish=lambda *a, **kw: pytest.fail("fused path publishes directly"),
        )
    else:
        # publish=1 < cdiv(topk=4, block_size=2)=2 -> skip_short_rows=False and
        # finalize() masks invalid rows in published output.
        blocks = selection.TileBlocks(
            count=1,
            block_size=2,
            publish=lambda *a, **kw: pytest.fail("fused path publishes directly"),
        )
    # Pass raw width=200 (not 128-aligned) to verify is_supported sees capacity=256.
    result = selection.select_topk_indices(
        jnp.broadcast_to(rows[:, None, None], (tokens, 32, 128)),
        (),
        jnp.array([[2, 0, 1], [3, 1, 0]], jnp.int32),
        jnp.ones((tokens, 32)),
        jnp.asarray(lengths),
        requests,
        jnp.array([lengths.max()]),
        offsets,
        PackedFP8Layout(4),
        4,
        True,
        200,
        from_scores=lambda *a, **kw: pytest.fail("should use stream_select"),
        blocks=blocks,
        scheduling_group_slot=7,
    )
    if blocks is None:
        assert isinstance(result, jax.Array)
        token_ids, published = result, None
    else:
        token_ids, published = result

    assert supported_widths == [(256, 4)]
    expected_lengths = lengths.copy()
    expected_lengths[-1] = 0

    if mode == "streaming_blocks":
        from vllm_torchtpu.kernels import scheduling_groups

        assert fused_calls == []
        assert len(score_calls) == 2
        assert len(publish_calls) == 2
        assert publish_calls[0]["group"] == scheduling_groups.slot_scheduling_group_ids(
            7, 1
        )
        assert streaming_calls[0] == publish_calls[0]["group"]
        assert publish_calls[1]["group"] is None
        for call in publish_calls:
            assert call["count"] == 2
            assert call["block_size"] == 2
            assert call["unordered"] is True
        expected_tokens = np.column_stack(
            (
                np.arange(tokens),
                expected_lengths,
                np.full(tokens, 256),
                np.arange(tokens) + 100,
            )
        )
        np.testing.assert_array_equal(token_ids, expected_tokens)
        expected_pub = expected_tokens[:, :2] + 200
        expected_pub[-1] = -1
        np.testing.assert_array_equal(published, expected_pub)
    else:
        assert score_calls == []
        assert len(fused_calls) == 1
        call = fused_calls[0]
        assert call["pages_cols"] == 2  # ceil(200 / 128)
        np.testing.assert_array_equal(call["lengths"], expected_lengths)
        np.testing.assert_array_equal(call["offsets"], [0, 6, 12])
        assert call["topk"] == 4
        assert call["width"] == 200
        assert call["query_size"] == 6
        assert call["scheduling_group_slot"] == 7
        expected_tokens = np.column_stack(
            (
                np.arange(tokens),
                expected_lengths,
                np.full(tokens, 200),
                np.arange(tokens) + 100,
            )
        )
        np.testing.assert_array_equal(token_ids, expected_tokens)
        if mode == "fused_no_blocks":
            assert call["maxima_block"] == 8
            assert call["publish"] == 0
            assert call["skip_short_rows"] is True
            assert published is None
        elif mode == "fused_skip_short":
            assert call["maxima_block"] == 2
            assert call["publish"] == 2
            assert call["skip_short_rows"] is True
            # When skip_short_rows is True, select_topk_indices returns the
            # fused output directly without running finalize().
            np.testing.assert_array_equal(published, expected_tokens[:, :2] + 500)
        else:
            assert call["maxima_block"] == 2
            assert call["publish"] == 1
            assert call["skip_short_rows"] is False
            expected_pub = expected_tokens[:, :1] + 500
            expected_pub[-1] = -1
            np.testing.assert_array_equal(published, expected_pub)


def test_select_topk_width_below_topk_uses_serial_path(monkeypatch):
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    monkeypatch.setattr(selection, "paged_mqa_key_tile", lambda *args: 128)
    monkeypatch.setattr(selection, "indexer_query_rows", lambda *args: 6)
    monkeypatch.setattr(
        selection.streaming_topk,
        "is_supported",
        lambda *a, **kw: pytest.fail("must not enable stream_select when width < topk"),
    )
    monkeypatch.setattr(
        selection.fused_score_topk,
        "is_supported",
        lambda *a, **kw: pytest.fail("must not route fused when width < topk"),
    )
    monkeypatch.setattr(
        selection,
        "fp8_paged_mqa_logits",
        lambda q, *a, query_count, max_model_len, **kw: jnp.zeros(
            (query_count, max_model_len), jnp.float32
        ),
    )

    tokens = 6
    got = selection.select_topk_indices(
        jnp.zeros((tokens, 32, 128), jnp.float8_e4m3fn),
        (),
        jnp.zeros((1, 1), jnp.int32),
        jnp.ones((tokens, 32), jnp.float32),
        jnp.full((tokens,), 2, jnp.int32),
        jnp.zeros((tokens,), jnp.int32),
        jnp.array([2], jnp.int32),
        jnp.array([0, tokens], jnp.int32),
        PackedFP8Layout(1),
        topk=4,
        unordered=True,
        score_width=2,
        from_scores=lambda scores, lengths, *, start: (
            jnp.broadcast_to(jnp.array([0, 1], jnp.int32), (scores.shape[0], 2)),
            None,
        ),
        narrow_prefill=False,
    )
    assert got.shape == (tokens, 2)
    np.testing.assert_array_equal(got, np.tile([0, 1], (tokens, 1)))
