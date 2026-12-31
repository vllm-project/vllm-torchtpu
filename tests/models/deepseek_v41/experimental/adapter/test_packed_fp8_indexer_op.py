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

import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from vllm_torchtpu.models.deepseek_v41.experimental.adapter import (
    index_candidates,
    indexer_select,
    packed_fp8_indexer_op,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8 import (
    candidates as fp8_candidates,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.cache import (  # noqa: E501
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from vllm_torchtpu.models.deepseek_v41.experimental.runner.dsv41_indexer_schedule import (  # noqa: E501
    long_first_swaps,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)


def _ref_publish_blocks(
    scores_np: np.ndarray, lengths_np: np.ndarray, count: int, block_size: int
) -> np.ndarray:
    """NumPy reference matching publish_candidate_blocks (ascending, -1 suffix)."""
    rows, width = scores_np.shape
    num_blocks = -(-width // block_size)
    out = np.full((rows, count), -1, dtype=np.int32)
    for r in range(rows):
        length = min(max(int(lengths_np[r]), 0), width)
        live_blocks = -(-length // block_size)
        if live_blocks == 0:
            continue
        row_scores = np.where(np.arange(width) < length, scores_np[r], -np.inf)
        pad = -width % block_size
        if pad:
            row_scores = np.pad(row_scores, (0, pad), constant_values=-np.inf)
        block_max = row_scores.reshape(num_blocks, block_size).max(axis=1)
        block_max[live_blocks:] = -np.inf
        block_max[live_blocks - 1] = np.inf
        k = min(count, live_blocks)
        order = sorted(
            range(live_blocks),
            key=lambda b: (-float(block_max[b]), b),
        )
        out[r, :k] = np.sort(np.asarray(order[:k], dtype=np.int32))
    return out


def _ref_select_tokens(
    scores_np: np.ndarray,
    lengths_np: np.ndarray,
    topk: int,
    *,
    candidates_np: np.ndarray | None = None,
    block_size: int = 8,
    batch_max: int | None = None,
) -> np.ndarray:
    """NumPy reference matching ordered select_indices_from_scores."""
    rows, width = scores_np.shape
    k = min(topk, width)
    clipped = np.clip(lengths_np, 0, width)
    eff_batch_max = int(clipped.max()) if batch_max is None else min(batch_max, width)
    out = np.full((rows, k), -1, dtype=np.int32)
    for r in range(rows):
        length = int(clipped[r])
        if length == 0:
            continue
        valid_mask = np.arange(width) < length
        if candidates_np is not None and eff_batch_max > topk:
            allowed_blocks = set(int(b) for b in candidates_np[r] if b >= 0)
            valid_mask &= np.isin(np.arange(width) // block_size, list(allowed_blocks))
        valid_ids = np.flatnonzero(valid_mask)
        if valid_ids.size == 0:
            continue
        take = min(k, valid_ids.size)
        order = sorted(
            valid_ids.tolist(),
            key=lambda idx: (-float(scores_np[r, idx]), idx),
        )
        out[r, :take] = np.sort(np.asarray(order[:take], dtype=np.int32))
    return out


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


@pytest.mark.parametrize("width", [1, 7, 128, 129, 257, 2048])
def test_prefix_count_matches_cumsum(width):
    rng = np.random.default_rng(13 + width)
    mask = rng.integers(0, 2, size=(18, width), dtype=np.int32).astype(bool)
    mask[0] = False
    mask[1] = True
    got = np.asarray(indexer_select._prefix_count(jnp.asarray(mask)))
    expected = np.cumsum(mask.astype(np.int32), axis=-1)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "rows,width,k,bound",
    [
        (16, 2048, 64, 2048),
        (20, 4096, 64, 1500),  # middle bucket (2048) via lax.switch -> _threshold_top_k
        (16, 4096, 512, 4096),  # top bucket (4096) via lax.switch -> _threshold_top_k
        (16, 4096, 64, 512),  # first bucket (1024) via lax.switch -> lax.top_k
    ],
)
def test_threshold_top_k_and_visible_bucket_switch(rows, width, k, bound):
    rng = np.random.default_rng(101 + rows + width + k + bound)
    scores_np = rng.normal(size=(rows, width)).astype(np.float32)
    # Row 0: heavy ties right at the k-th threshold.
    scores_np[0, :bound] = 0.0
    scores_np[0, 10 : 10 + k // 2] = 2.0
    scores_np[0, 100 : 100 + k] = 1.0
    # Row 1: signed zeros (+0.0 must rank above -0.0).
    scores_np[1, :bound] = np.float32(-0.0)
    scores_np[1, 5 : 5 + k // 2] = np.float32(+0.0)
    # Row 2: negative finite values with ties.
    scores_np[2, :bound] = -3.5
    scores_np[2, 20 : 20 + k // 2] = -1.25
    # Row 3: fewer than k finite entries, with -inf leading columns.
    scores_np[3, :] = -np.inf
    scores_np[3, 128 : 128 + k // 2] = rng.normal(size=k // 2).astype(np.float32)
    # Row 4: all -inf.
    scores_np[4, :] = -np.inf
    # Mask columns past bound so bound is a valid upper bound on visible columns.
    scores_np[:, bound:] = -np.inf

    scores = jnp.asarray(scores_np)
    # Direct _threshold_top_k parity against sorted jax.lax.top_k.
    got_thresh = np.asarray(indexer_select._threshold_top_k(scores, k))
    ref_thresh = np.asarray(jnp.sort(jax.lax.top_k(scores, k)[1], axis=-1))
    np.testing.assert_array_equal(got_thresh, ref_thresh)

    # Full _visible_top_k through lax.switch buckets (ordered & unordered on CPU).
    lengths = jnp.full((rows,), bound, dtype=jnp.int32)
    lengths = lengths.at[4].set(0)
    ref_vals, ref_ids = jax.lax.top_k(scores, k)
    ref_visible = np.asarray(
        indexer_select._compact_selected(jnp.where(ref_vals > -jnp.inf, ref_ids, -1))
    )
    for unordered in (False, True):
        got_visible = np.asarray(
            indexer_select._visible_top_k(
                scores, k, jnp.int32(bound), lengths, unordered=unordered
            )
        )
        np.testing.assert_array_equal(got_visible, ref_visible)


def test_visible_top_k_compacts_ordered_sparse_candidate_tail():
    """Ordered sparse selection keeps valid IDs at the prefix and -1 at the tail."""
    scores = jnp.arange(64, dtype=jnp.float32)[None, :]
    lengths = jnp.array([20], dtype=jnp.int32)
    batch_max = jnp.array([64], dtype=jnp.int32)
    candidates = jnp.array([[4, -1, -1]], dtype=jnp.int32)

    selected, _ = indexer_select.select_indices_from_scores(
        scores,
        lengths,
        candidates,
        topk=8,
        block_size=4,
        candidate_write=False,
        sparse_logits=True,
        unordered=False,
        batch_max=batch_max,
    )
    np.testing.assert_array_equal(
        np.asarray(selected), np.array([[16, 17, 18, 19, -1, -1, -1, -1]], np.int32)
    )


def test_sparsecore_dispatch_falls_back_without_sparsecore(monkeypatch):
    """CPU and non-SparseCore TPUs (v6e) must not enter _sparsecore_top_k."""
    rng = np.random.default_rng(19)
    scores_np = rng.normal(size=(4, 2048)).astype(np.float32)
    lengths_np = np.array([2048, 1024, 30, 0], dtype=np.int32)
    empty_cands = jnp.full((4, 32), -1, dtype=jnp.int32)

    def _forbid_sc(*_args, **_kwargs):
        raise AssertionError("_sparsecore_top_k must not run without SparseCore")

    monkeypatch.setattr(indexer_select, "_sparsecore_top_k", _forbid_sc)

    def _check_both():
        selected, _ = indexer_select.select_indices_from_scores(
            jnp.asarray(scores_np),
            jnp.asarray(lengths_np),
            empty_cands,
            topk=64,
            block_size=8,
            candidate_write=False,
            sparse_logits=False,
            unordered=True,
        )
        np.testing.assert_array_equal(
            np.asarray(selected),
            _ref_select_tokens(scores_np, lengths_np, 64),
        )

        # blocks = 16384 // 8 = 2048 triggers the SparseCore branch if ungated.
        pub_scores_np = rng.normal(size=(2, 16384)).astype(np.float32)
        pub_lengths_np = np.array([16384, 50], dtype=np.int32)
        published = indexer_select.publish_candidate_blocks(
            jnp.asarray(pub_scores_np),
            jnp.asarray(pub_lengths_np),
            count=64,
            block_size=8,
            unordered=True,
        )
        np.testing.assert_array_equal(
            np.asarray(published),
            _ref_publish_blocks(pub_scores_np, pub_lengths_np, 64, 8),
        )

    # 1. Native CPU backend (jax.default_backend() == "cpu").
    _check_both()

    # 2. TPU without SparseCore (e.g. TPU v6e where sparse_core is None).
    v6e_info = types.SimpleNamespace(sparse_core=None, num_lanes=128)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v6e_info)
    _check_both()


def test_sparsecore_top_k_handles_context_and_none_mesh(monkeypatch):
    """_sparsecore_top_k checks context, handles mesh=None, and propagates errors."""
    import vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk as sc_mod

    calls: list[int] = []

    def _fake_sc_topk(scores, *, k, row_lengths, scheduling_group_id=None):
        del row_lengths, scheduling_group_id
        calls.append(k)
        return jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32), (scores.shape[0], k))

    monkeypatch.setattr(sc_mod, "sparsecore_topk", _fake_sc_topk)
    scores = jnp.zeros((2, 32), dtype=jnp.float32)
    lengths = jnp.array([32, 16], dtype=jnp.int32)

    # Unset wrapper context -> direct unsharded call.
    out_unset = indexer_select._sparsecore_top_k(scores, 16, lengths)
    assert out_unset.shape == (2, 16)

    # Active wrapper context with mesh=None -> direct unsharded call.
    with set_vllm_model_wrapper_context(mesh=None):  # type: ignore[arg-type]
        out_none = indexer_select._sparsecore_top_k(scores, 16, lengths)
    assert out_none.shape == (2, 16)
    assert calls == [16, 16]

    # Unexpected errors must propagate instead of silently falling back.
    def _broken_sc_topk(*_args, **_kwargs):
        raise RuntimeError("injected sparsecore failure")

    monkeypatch.setattr(sc_mod, "sparsecore_topk", _broken_sc_topk)
    with pytest.raises(RuntimeError, match="injected sparsecore failure"):
        indexer_select._sparsecore_top_k(scores, 16, lengths)


def test_select_indices_from_scores_publishes_ascending_and_filters_candidates():
    rng = np.random.default_rng(7)
    rows, width, topk, block_size, cand_count = 5, 64, 8, 8, 3
    scores_np = rng.normal(size=(rows, width)).astype(np.float32)
    lengths_np = np.array([64, 40, 12, 5, 0], dtype=np.int32)
    scores = jnp.asarray(scores_np)
    lengths = jnp.asarray(lengths_np)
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
    expected_selected = _ref_select_tokens(scores_np, lengths_np, topk)
    expected_published = _ref_publish_blocks(
        scores_np, lengths_np, cand_count, block_size
    )
    np.testing.assert_array_equal(np.asarray(selected), expected_selected)
    np.testing.assert_array_equal(np.asarray(published), expected_published)

    # Consumer with sparse_logits=True selects only from published blocks.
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
    expected_filtered = _ref_select_tokens(
        scores_np,
        lengths_np,
        topk,
        candidates_np=expected_published,
        block_size=block_size,
    )
    np.testing.assert_array_equal(np.asarray(passthrough), expected_published)
    np.testing.assert_array_equal(np.asarray(filtered), expected_filtered)
    for r in range(rows):
        allowed_blocks = set(int(b) for b in expected_published[r] if b >= 0)
        allowed_visible = sum(
            1
            for idx in range(int(lengths_np[r]))
            if idx // block_size in allowed_blocks
        )
        live = np.asarray(filtered[r])[np.asarray(filtered[r]) >= 0]
        assert live.size == min(topk, allowed_visible)


def test_select_indices_from_scores_tiled_start_fills_out_of_range_rows():
    """Tiled sparse_logits slicing via start= fills out-of-range rows with -1."""
    width, topk, block_size = 32, 4, 4
    # 5 real queries across the batch; tile starts at offset=3 with count=4
    # so tile rows 2 and 3 exceed candidates.shape[0] (3 + 4 > 5).
    candidates = jnp.array(
        [
            [0, 3],
            [1, 4],
            [2, 6],
            [1, 5],  # tile row 0 -> tokens 4..7 and 20..23
            [2, -1],  # tile row 1 -> tokens 8..11
        ],
        dtype=jnp.int32,
    )
    # Non-candidate blocks carry higher scores (100.0) so any leak or
    # mode="clip" fallback on out-of-range rows would select wrong IDs.
    scores_np = np.full((4, width), 100.0, dtype=np.float32)
    scores_np[0, 4:8] = [1.0, 9.0, 7.0, 2.0]  # winners: 5 (9.0), 6 (7.0)
    scores_np[0, 20:24] = [8.0, 3.0, 6.0, 4.0]  # winners: 20 (8.0), 22 (6.0)
    scores_np[1, 8:12] = [5.0, 4.0, 9.0, 8.0]  # length=10 clips 10, 11 -> 8, 9
    scores = jnp.asarray(scores_np)
    # Out-of-range tile rows 2 and 3 deliberately have positive lengths and
    # finite scores to verify mode="fill", fill_value=-1 masks them to all -1.
    lengths = jnp.array([32, 10, 32, 16], dtype=jnp.int32)
    batch_max = jnp.array([32], dtype=jnp.int32)

    selected, passthrough = indexer_select.select_indices_from_scores(
        scores,
        lengths,
        candidates,
        topk=topk,
        block_size=block_size,
        candidate_write=False,
        sparse_logits=True,
        unordered=False,
        batch_max=batch_max,
        start=jnp.int32(3),
    )
    expected = np.array(
        [
            [5, 6, 20, 22],
            [8, 9, -1, -1],
            [-1, -1, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(np.asarray(selected), expected)
    np.testing.assert_array_equal(np.asarray(passthrough), np.asarray(candidates))

    # Traced dynamic start inside jax.jit matches eager execution.
    jitted = jax.jit(
        lambda s, n, c, bm, off: indexer_select.select_indices_from_scores(
            s,
            n,
            c,
            topk=topk,
            block_size=block_size,
            candidate_write=False,
            sparse_logits=True,
            unordered=False,
            batch_max=bm,
            start=off,
        )
    )
    jit_selected, jit_passthrough = jitted(
        scores, lengths, candidates, batch_max, jnp.int32(3)
    )
    np.testing.assert_array_equal(np.asarray(jit_selected), expected)
    np.testing.assert_array_equal(np.asarray(jit_passthrough), np.asarray(candidates))


def test_select_indices_and_blocks_unaligned_sparse_logits_fallback(monkeypatch):
    """Unaligned sparse_logits falls back to dense filtering with safe flags."""
    tokens, count, topk, block_size, width = 4, 4, 4, 8, 64
    layout = PackedFP8Layout(pages=4, page_size=128)
    layout_args = (
        layout.pages,
        layout.page_stride,
        layout.page_offset,
        layout.page_size,
    )
    assert not index_candidates.can_gather_candidate_keys(
        block_size,
        count,
        width,
        layout.page_size,
        (layout.pages * layout.page_stride,),
        tokens,
        tpu_info=pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )

    captured: list[dict] = []

    def _spy_select_topk_indices(
        q,
        banks,
        page_table,
        weights,
        lengths,
        requests,
        batch_max,
        query_start_loc,
        layout_arg,
        topk_arg,
        unordered_arg,
        score_width_arg,
        *,
        from_scores,
        blocks=None,
        narrow_prefill=True,
    ):
        del (
            q,
            banks,
            page_table,
            weights,
            requests,
            batch_max,
            query_start_loc,
            layout_arg,
        )
        captured.append(
            {
                "topk": topk_arg,
                "unordered": unordered_arg,
                "score_width": score_width_arg,
                "from_scores": from_scores,
                "blocks": blocks,
                "narrow_prefill": narrow_prefill,
            }
        )
        # Drive the captured from_scores partial with synthetic scores so the
        # sparse_logits=True filtering path executes end-to-end as well.
        scores = jnp.broadcast_to(
            jnp.arange(score_width_arg, dtype=jnp.float32)[None, :],
            (lengths.shape[0], score_width_arg),
        )
        selected, _ = from_scores(scores, lengths)
        return selected

    monkeypatch.setattr(
        index_candidates, "select_topk_indices", _spy_select_topk_indices
    )

    q = jnp.zeros((tokens, 32, 128), jnp.float8_e4m3fn)
    banks = (jnp.zeros((layout.pages * layout.page_stride, 128), jnp.int32),)
    page_table = jnp.zeros((2, 1), jnp.int32)
    weights = jnp.ones((tokens, 32), jnp.float32)
    lengths = jnp.array([64, 20, 64, 0], dtype=jnp.int32)
    candidates = jnp.array(
        [
            [1, -1, -1, -1],  # tokens 8..15 -> top-4: 12, 13, 14, 15
            [2, -1, -1, -1],  # tokens 16..23 clipped to <20 -> 16..19
            [0, 3, -1, -1],  # tokens 0..7, 24..31 -> top-4: 28, 29, 30, 31
            [1, -1, -1, -1],  # length 0 -> all -1
        ],
        dtype=jnp.int32,
    )
    requests = jnp.array([0, 0, 1, -1], dtype=jnp.int32)
    batch_max = jnp.array([64], dtype=jnp.int32)
    query_start_loc = jnp.array([0, 2, 3], dtype=jnp.int32)

    def _invoke_and_verify():
        captured.clear()
        selected, passthrough = index_candidates.select_indices_and_blocks(
            q,
            banks,
            page_table,
            weights,
            lengths,
            candidates,
            requests,
            batch_max,
            query_start_loc,
            layout_args,
            topk=topk,
            block_size=block_size,
            candidate_write=False,
            sparse_logits=True,
            unordered=True,
            score_width=width,
        )
        assert len(captured) == 1
        call = captured[0]
        assert call["unordered"] is False
        assert call["narrow_prefill"] is False
        assert call["blocks"] is None
        from_scores = call["from_scores"]
        assert isinstance(from_scores, functools.partial)
        assert from_scores.func is index_candidates.select_indices_from_scores
        assert from_scores.keywords["sparse_logits"] is True
        assert from_scores.keywords["candidate_write"] is False
        expected = np.array(
            [
                [12, 13, 14, 15],
                [16, 17, 18, 19],
                [28, 29, 30, 31],
                [-1, -1, -1, -1],
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(np.asarray(selected), expected)
        np.testing.assert_array_equal(np.asarray(passthrough), np.asarray(candidates))

    # 1. Native CPU backend (non-SparseCore) with unaligned candidate count.
    _invoke_and_verify()

    # 2. TPU v7x backend where only the non-128-aligned count disables gather.
    v7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x_info)
    _invoke_and_verify()

    # 3. TPU v7x backend where aligned geometry exceeds the gathered K HBM cap
    #    (8192 tokens x 2048 candidates x block 8 = 33 GiB) -> dense fallback.
    def _forbid_prepare(*_args, **_kwargs):
        raise AssertionError("prepare_candidate_keys must not run past HBM cap")

    def _spy_select_shape_only(
        q,
        banks,
        page_table,
        weights,
        lengths,
        requests,
        batch_max,
        query_start_loc,
        layout_arg,
        topk_arg,
        unordered_arg,
        score_width_arg,
        *,
        from_scores,
        blocks=None,
        narrow_prefill=True,
    ):
        del (
            q,
            banks,
            page_table,
            weights,
            requests,
            batch_max,
            query_start_loc,
            layout_arg,
        )
        captured.append(
            {
                "topk": topk_arg,
                "unordered": unordered_arg,
                "score_width": score_width_arg,
                "from_scores": from_scores,
                "blocks": blocks,
                "narrow_prefill": narrow_prefill,
            }
        )
        return jnp.zeros((lengths.shape[0], min(topk_arg, score_width_arg)), jnp.int32)

    monkeypatch.setattr(index_candidates, "prepare_candidate_keys", _forbid_prepare)
    monkeypatch.setattr(index_candidates, "select_topk_indices", _spy_select_shape_only)
    captured.clear()
    wide_layout = PackedFP8Layout(pages=4096, page_size=128)
    wide_layout_args = (
        wide_layout.pages,
        wide_layout.page_stride,
        wide_layout.page_offset,
        wide_layout.page_size,
    )
    large_out, large_cands_out = jax.eval_shape(
        lambda q_, b0_, b1_, pt_, w_, n_, c_, r_, bm_, qsl_: (
            index_candidates.select_indices_and_blocks(
                q_,
                (b0_, b1_),
                pt_,
                w_,
                n_,
                c_,
                r_,
                bm_,
                qsl_,
                wide_layout_args,
                topk=512,
                block_size=8,
                candidate_write=False,
                sparse_logits=True,
                unordered=True,
                score_width=524288,
            )
        ),
        jax.ShapeDtypeStruct((8192, 32, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((4096 * PAGE_ROWS, 128), jnp.int32),
        jax.ShapeDtypeStruct((4096 * PAGE_ROWS, 128), jnp.int32),
        jax.ShapeDtypeStruct((2, 4096), jnp.int32),
        jax.ShapeDtypeStruct((8192, 32), jnp.float32),
        jax.ShapeDtypeStruct((8192,), jnp.int32),
        jax.ShapeDtypeStruct((8192, 2048), jnp.int32),
        jax.ShapeDtypeStruct((8192,), jnp.int32),
        jax.ShapeDtypeStruct((1,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    )
    assert len(captured) == 1
    assert captured[0]["from_scores"].keywords["sparse_logits"] is True
    assert large_out.shape == (8192, 512)
    assert large_cands_out.shape == (8192, 2048)


def test_select_from_prepared_candidates_unifies_skip_and_candidate_token_branches(
    monkeypatch,
):
    """Prepared path uses the shared batch_max skip predicate and tie-breaks by ID."""

    # Stub the TPU Pallas scorer so jax.lax.cond can trace both branches on CPU.
    # Candidate blocks point to blocks 92..99 (tokens 736..799) so the scoring
    # branch produces distinct IDs from the 0..length-1 bypass branch.
    def _stub_gathered_scorer(
        q,
        keys,
        weights,
        windows,
        *,
        query_start_loc,
        output_width,
        query_start=0,
        query_count=None,
    ):
        del keys, weights, windows, query_start_loc, query_start
        rows = q.shape[0] if query_count is None else query_count
        return jnp.ones((rows, output_width), jnp.float32)

    monkeypatch.setattr(
        index_candidates,
        "fp8_gathered_mqa_logits",
        _stub_gathered_scorer,
    )

    tokens, count, topk, block_size, width = 4, 8, 16, 8, 12
    q = jnp.zeros((tokens, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, 32), jnp.float32)
    lengths = jnp.array([20, 8, 0, 50], dtype=jnp.int32)
    batch_max = jnp.array(
        [50], dtype=jnp.int32
    )  # min(50, 12) == 12 <= topk=16 -> bypass
    prepared = (
        jnp.zeros((tokens * PAGE_ROWS, 128), jnp.int32),
        jnp.broadcast_to(
            jnp.arange(92, 92 + count, dtype=jnp.int32)[None, :], (tokens, count)
        ),
        jnp.arange(tokens + 1, dtype=jnp.int32),
        jnp.array([True, True, True, False]),
        jnp.zeros((tokens, 2), jnp.int32),
    )
    selected = np.asarray(
        index_candidates.select_from_prepared_candidates(
            q, weights, lengths, batch_max, prepared, topk, block_size, False, width
        )
    )
    # Row 0 clipped to width=12; row 1 has 0..7 + -1s; row 2/3 (invalid) are all -1.
    expected = np.full((tokens, width), -1, dtype=np.int32)
    expected[0, :12] = np.arange(12)
    expected[1, :8] = np.arange(8)
    np.testing.assert_array_equal(selected, expected)

    # When min(batch_max, width) > topk, the scoring branch runs instead of bypass.
    selected_scored = np.asarray(
        index_candidates.select_from_prepared_candidates(
            q,
            weights,
            jnp.array([800, 800, 800, 800], dtype=jnp.int32),
            jnp.array([800], dtype=jnp.int32),
            prepared,
            topk=4,
            candidate_block_size=block_size,
            unordered=False,
            context_width=1024,
        )
    )
    np.testing.assert_array_equal(
        selected_scored[0], np.array([736, 737, 738, 739], np.int32)
    )

    # _select_candidate_tokens: two ascending block runs with tied scores break ties
    # by logical token ID (ordered) and exclude -inf (both ordered and unordered).
    # Run 1 has block 5 (tokens 20..23), Run 2 has block 1 (tokens 4..7).
    candidates = jnp.array([[5, 1]], dtype=jnp.int32)
    scores = jnp.array(
        [[1.0, 2.0, 1.0, -jnp.inf, 1.0, 2.0, -jnp.inf, -jnp.inf]], dtype=jnp.float32
    )
    valid_lengths = jnp.array([8], dtype=jnp.int32)
    ordered = np.asarray(
        index_candidates._select_candidate_tokens(
            scores,
            candidates,
            k=6,
            block_size=4,
            unordered=False,
            valid_lengths=valid_lengths,
        )
    )
    # Finite tokens: (2.0: 5, 21), (1.0: 4, 20, 22) -> 5 sorted + trailing -1.
    np.testing.assert_array_equal(ordered, np.array([[4, 5, 20, 21, 22, -1]], np.int32))
    # With k=3, tie at score 1.0 picks logical ID 4 (in second run) over 20 and 22.
    ordered_tie = np.asarray(
        index_candidates._select_candidate_tokens(
            scores,
            candidates,
            k=3,
            block_size=4,
            unordered=False,
            valid_lengths=valid_lengths,
        )
    )
    np.testing.assert_array_equal(ordered_tie, np.array([[4, 5, 21]], np.int32))

    # Unordered lax.top_k fallback (CPU -> streaming_topk.is_supported is False).
    unordered = np.asarray(
        index_candidates._select_candidate_tokens(
            scores,
            candidates,
            k=6,
            block_size=4,
            unordered=True,
            valid_lengths=valid_lengths,
        )
    )
    assert set(unordered[0][unordered[0] >= 0].tolist()) == {4, 5, 20, 21, 22}
    assert np.count_nonzero(unordered[0] == -1) == 1


def test_sparse_mqa_indexer_caches_prepared_candidates_and_invalidates(monkeypatch):
    v7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x_info)

    calls: list[tuple[str, tuple]] = []

    def fake_prepare(*args):
        calls.append(("prepare_candidates", args))
        return ("prepared_handle", len(calls))

    def fake_select_prepared(q, weights, lengths, batch_max, gathered, *_args):
        calls.append(("select_prepared", (batch_max.clone(), gathered)))
        return torch.full((q.shape[0], 8), 42, dtype=torch.int32)

    def fake_select(q, *args):
        calls.append(("select", args))
        return (
            torch.full((q.shape[0], 8), 7, dtype=torch.int32),
            torch.zeros((q.shape[0], args[4].shape[1]), dtype=torch.int32),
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

    k_cache_a = types.SimpleNamespace(prefix="layer_group_0")
    k_cache_b = types.SimpleNamespace(prefix="layer_group_1")
    layout = PackedFP8Layout(pages=16, page_size=128)
    cache = packed_fp8_indexer_op.PackedFP8IndexCacheRows(
        banks=(torch.zeros((16 * PAGE_ROWS, 128), dtype=torch.int32),),
        layout=layout,
    )
    q = torch.zeros((5, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((5, 32), dtype=torch.float32)
    page_table = torch.zeros((3, 16), dtype=torch.int32)
    lengths = torch.full((5,), 1024, dtype=torch.int32)
    requests = torch.tensor([0, 0, 1, -1, -1], dtype=torch.int32)
    # 128-aligned candidate count so can_gather_candidate_keys returns True on TPU v7x.
    candidates = torch.zeros((5, 128), dtype=torch.int32)
    batch_max = torch.tensor([1024], dtype=torch.int32)

    # Missing or empty prefix must fail fast.
    with pytest.raises(AttributeError):
        packed_fp8_indexer_op.SparseMQAIndexer(
            types.SimpleNamespace(),  # type: ignore[arg-type]
            topk_tokens=8,
            candidate_blocks=candidates,
            candidate_block_size=8,
            candidate_source_layer=0,
        )
    with pytest.raises(ValueError, match="prefix"):
        packed_fp8_indexer_op.SparseMQAIndexer(
            types.SimpleNamespace(prefix=""),
            topk_tokens=8,
            candidate_blocks=candidates,
            candidate_block_size=8,
            candidate_source_layer=0,
        )

    # Consumer layers sharing k_cache_a share prepared candidate keys via stage_cache.
    stage_cache: dict = {}
    consumer_a = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache_a,
        topk_tokens=8,
        candidate_blocks=candidates,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    consumer_a2 = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache_a,
        topk_tokens=8,
        candidate_blocks=candidates,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    consumer_b = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache_b,
        topk_tokens=8,
        candidate_blocks=candidates,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    kwargs = dict(
        candidates=candidates,
        batch_max=batch_max,
        unordered=True,
        score_width=2048,
        stage_cache=stage_cache,
    )
    sel_a, _ = consumer_a(q, weights, cache, page_table, lengths, requests, **kwargs)
    sel_a2, _ = consumer_a2(q, weights, cache, page_table, lengths, requests, **kwargs)
    assert sel_a.eq(42).all() and sel_a2.eq(42).all()
    assert [name for name, _ in calls] == [
        "prepare_candidates",
        "select_prepared",
        "select_prepared",
    ]
    assert calls[1][1][0].tolist() == [1024]
    assert calls[1][1][1] == calls[2][1][1]

    # Distinct k_cache prefix must NOT collide in stage_cache.
    consumer_b(q, weights, cache, page_table, lengths, requests, **kwargs)
    assert [name for name, _ in calls[-2:]] == ["prepare_candidates", "select_prepared"]

    # Bumping candidate_index_version invalidates the cached gather for k_cache_a.
    stage_cache[("candidate_index_version", k_cache_a.prefix)] = 1
    consumer_a(q, weights, cache, page_table, lengths, requests, **kwargs)
    assert [name for name, _ in calls[-2:]] == ["prepare_candidates", "select_prepared"]

    # Bumping candidate_publication invalidates the cached gather as well.
    stage_cache[("candidate_publication", 0)] = 1
    consumer_a(q, weights, cache, page_table, lengths, requests, **kwargs)
    assert [name for name, _ in calls[-2:]] == ["prepare_candidates", "select_prepared"]

    # Non-128-aligned candidates fall back to `select` with computed query_start_loc.
    unaligned_cands = torch.zeros((5, 4), dtype=torch.int32)
    consumer_unaligned = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache_a,
        topk_tokens=8,
        candidate_blocks=unaligned_cands,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    sel_fb, _ = consumer_unaligned(
        q,
        weights,
        cache,
        page_table,
        lengths,
        requests,
        candidates=unaligned_cands,
        batch_max=batch_max,
        unordered=True,
        score_width=2048,
        stage_cache=stage_cache,
        query_start_loc=None,
    )
    assert sel_fb.eq(7).all()
    assert calls[-1][0] == "select"
    # requests=[0, 0, 1, -1, -1] with 3 page_table rows -> owners=[0, 0, 1, 2, 2]
    # -> query_start_loc=[0, 2, 3, 5].
    computed_qsl = calls[-1][1][7]
    assert computed_qsl.tolist() == [0, 2, 3, 5]

    # Large-token HBM overflow (8192 tokens x 2048 candidates x block 8 = 33 GiB)
    # falls back cleanly to `select` even on TPU v7x with valid geometry.
    wide_layout = PackedFP8Layout(pages=4096, page_size=128)
    wide_cache = packed_fp8_indexer_op.PackedFP8IndexCacheRows(
        banks=(
            torch.empty((4096 * PAGE_ROWS, 128), dtype=torch.int32, device="meta"),
            torch.empty((4096 * PAGE_ROWS, 128), dtype=torch.int32, device="meta"),
        ),
        layout=wide_layout,
    )
    large_cands = torch.empty((8192, 2048), dtype=torch.int32, device="meta")
    consumer_large = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache_a,
        topk_tokens=8,
        candidate_blocks=large_cands,
        candidate_block_size=8,
        candidate_source_layer=0,
        candidate_write=False,
    )
    sel_large, _ = consumer_large(
        torch.empty((8192, 32, 128), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((8192, 32), dtype=torch.float32, device="meta"),
        wide_cache,
        torch.empty((2, 4096), dtype=torch.int32, device="meta"),
        torch.empty((8192,), dtype=torch.int32, device="meta"),
        torch.empty((8192,), dtype=torch.int32, device="meta"),
        candidates=large_cands,
        batch_max=batch_max,
        unordered=True,
        score_width=524288,
        stage_cache=stage_cache,
        query_start_loc=torch.empty((3,), dtype=torch.int32, device="meta"),
    )
    assert sel_large.eq(7).all()
    assert calls[-1][0] == "select"

    # Dense source layer dispatches to `select` and forwards explicit query_start_loc.
    explicit_qsl = torch.tensor([0, 2, 3, 3], dtype=torch.int32)
    source = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache_a,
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
        score_width=2048,
        stage_cache=stage_cache,
        query_start_loc=explicit_qsl,
    )
    assert sel_s.eq(7).all()
    assert calls[-1][0] == "select"
    assert calls[-1][1][7].tolist() == [0, 2, 3, 3]


def test_can_gather_candidate_keys_guards(monkeypatch):
    """Adapter reuses kernel-owned can_gather_candidate_keys and SparseCore probe."""
    assert (
        index_candidates.can_gather_candidate_keys
        is fp8_candidates.can_gather_candidate_keys
    )

    # On CPU, backend lookup returns None / False.
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert index_candidates.sparsecore_gather_tpu_info() is None
    assert not index_candidates.can_gather_candidate_keys(
        8, 128, 32768, 128, (33,), 288
    )

    # Explicit v7x tpu_info bypasses backend lookup (used inside SparseMQAIndexer).
    v7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    assert index_candidates.can_gather_candidate_keys(
        8, 128, 32768, 128, (33,), 288, tpu_info=v7x_info
    )
    assert not index_candidates.can_gather_candidate_keys(
        8, 4, 32768, 128, (33,), 288, tpu_info=v7x_info
    )

    # On TPU without SparseCore (e.g. v6e), always None / False.
    v6e_info = types.SimpleNamespace(sparse_core=None, num_lanes=128)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v6e_info)
    assert index_candidates.sparsecore_gather_tpu_info() is None
    assert not index_candidates.can_gather_candidate_keys(
        8, 128, 32768, 128, (33,), 288
    )

    # On TPU v7x (128 lanes, SparseCore present):
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x_info)
    assert index_candidates.sparsecore_gather_tpu_info() is v7x_info
    assert index_candidates.can_gather_candidate_keys(
        8, 2048, 32768, 128, (4096 * 33,), 288
    )
    assert index_candidates.can_gather_candidate_keys(
        8, 128, 32768, 256, (1024 * 66,), 288
    )
    # HBM output cap rejects 8192 tokens @ 2048 candidates x block 8 (33 GiB),
    # while explicit max_output_bytes overrides it.
    assert not index_candidates.can_gather_candidate_keys(
        8, 2048, 524288, 128, (4096 * 33, 4096 * 33), 8192
    )
    assert index_candidates.can_gather_candidate_keys(
        8,
        2048,
        524288,
        128,
        (4096 * 33, 4096 * 33),
        8192,
        max_output_bytes=33 << 30,
    )
    # Empty count, non-128-aligned count, width, block/page geometry guards.
    assert not index_candidates.can_gather_candidate_keys(16, 0, 1024, 128, (33,), 288)
    assert not index_candidates.can_gather_candidate_keys(8, 4, 256, 128, (33,), 288)
    assert not index_candidates.can_gather_candidate_keys(
        8, 130, 32768, 128, (33,), 288
    )
    assert not index_candidates.can_gather_candidate_keys(
        8, 2048, 16384, 128, (33,), 288
    )
    assert not index_candidates.can_gather_candidate_keys(
        4, 128, 32768, 128, (33,), 288
    )
    assert not index_candidates.can_gather_candidate_keys(
        128, 128, 32768, 64, (33,), 288
    )
    assert not index_candidates.can_gather_candidate_keys(8, 128, 32768, 24, (33,), 288)
    assert not index_candidates.can_gather_candidate_keys(8, 128, 32768, 20, (33,), 288)


@pytest.mark.parametrize(
    "lengths,expected_swaps",
    [
        ([], []),
        ([500], []),
        ([300, 400, 500], []),  # near-equal early return: 500 < 2 * 300
        ([251, 500], []),  # boundary: 500 < 2 * 251
        ([250, 500], [(0, 1)]),  # 500 == 2 * 250 triggers; 2 * 250 > 500 is False
        ([10, 250, 251, 500], [(0, 2), (1, 3)]),  # strict > cutoff; output is unsorted
        ([500, 10, 400, 20], [(1, 2)]),  # long request already in place at slot 0
        ([10, 100, 500, 500], [(0, 2), (1, 3)]),  # [500, 500, 10, 100], not desc sort
    ],
)
def test_long_first_swaps(lengths, expected_swaps):
    swaps = list(long_first_swaps(lengths))
    assert swaps == expected_swaps
    arr = list(lengths)
    for a, b in swaps:
        arr[a], arr[b] = arr[b], arr[a]
    if not lengths or max(lengths) < 2 * min(lengths):
        assert arr == list(lengths)
        return
    longest = max(lengths)
    long_flags = [2 * length > longest for length in arr]
    count = sum(long_flags)
    assert all(long_flags[:count])
    assert not any(long_flags[count:])


def test_write_read_index_k_cpu_and_after_barrier():
    """Verify _write_index_k / _read_index_k on CPU (1- and 2-bank) and HLO barrier."""
    rng = np.random.default_rng(29)
    layout = PackedFP8Layout(pages=4, page_size=128)
    layout_args = (
        layout.pages,
        layout.page_stride,
        layout.page_offset,
        layout.page_size,
    )
    keys = jnp.asarray(rng.normal(size=(6, PAGE_RECORDS)) * 0.5, jnp.bfloat16)
    records = jnp.array([0, 5, 127, 128, 256, 384], dtype=jnp.int32)
    after = jnp.array([1.0], dtype=jnp.float32)

    q_vals, scales, _ = quantize_index_rows(keys)
    expected = (q_vals.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)

    for num_banks in (1, 2):
        bank_rows = (layout.pages * layout.page_stride) // num_banks
        banks = tuple(
            jnp.zeros((bank_rows, PAGE_RECORDS), jnp.int32) for _ in range(num_banks)
        )
        updated = packed_fp8_indexer_op._write_index_k(
            banks, records, keys, after, layout_args
        )
        # 1-D records (including invalid -1 slot -> zeros).
        read_1d = packed_fp8_indexer_op._read_index_k(
            updated, jnp.array([0, 128, -1, 384], dtype=jnp.int32), layout_args
        )
        assert read_1d.shape == (4, PAGE_RECORDS)
        assert read_1d.dtype == jnp.bfloat16
        np.testing.assert_array_equal(np.asarray(read_1d[0]), np.asarray(expected[0]))
        np.testing.assert_array_equal(np.asarray(read_1d[1]), np.asarray(expected[3]))
        np.testing.assert_array_equal(np.asarray(read_1d[2]), np.zeros(PAGE_RECORDS))
        np.testing.assert_array_equal(np.asarray(read_1d[3]), np.asarray(expected[5]))

        # 2-D records preserve rank + trailing PAGE_RECORDS.
        read_2d = packed_fp8_indexer_op._read_index_k(
            updated, jnp.array([[0, 5], [127, 256]], dtype=jnp.int32), layout_args
        )
        assert read_2d.shape == (2, 2, PAGE_RECORDS)
        np.testing.assert_array_equal(
            np.asarray(read_2d[1, 1]), np.asarray(expected[4])
        )

        # 0-D scalar record returns 1-D (PAGE_RECORDS,).
        read_0d = packed_fp8_indexer_op._read_index_k(
            updated, jnp.int32(5), layout_args
        )
        assert read_0d.shape == (PAGE_RECORDS,)
        np.testing.assert_array_equal(np.asarray(read_0d), np.asarray(expected[1]))

    # Lowered StableHLO must retain optimization_barrier tying `after` to `banks`.
    one_bank = (
        jnp.zeros((layout.pages * layout.page_stride, PAGE_RECORDS), jnp.int32),
    )
    lowered = jax.jit(packed_fp8_indexer_op._write_index_k, static_argnums=(4,)).lower(
        one_bank, records, keys, after, layout_args
    )
    assert "stablehlo.optimization_barrier" in lowered.as_text()


def test_quantize_query_and_prepare_candidates_jax_wrappers(monkeypatch):
    import vllm_torchtpu.kernels.deepseek_v4.rope as rope_mod

    monkeypatch.setattr(rope_mod, "rope", lambda q, cos_sin: q * 2.0)
    rng = np.random.default_rng(31)
    q = jnp.asarray(rng.normal(size=(4, 32, 128)), jnp.bfloat16)
    cos_sin = jnp.zeros((4, 64), jnp.float32)
    weights = jnp.asarray(rng.uniform(0.5, 2.0, size=(4, 32)), jnp.bfloat16)
    out_q, out_w = packed_fp8_indexer_op._quantize_query(q, cos_sin, weights)
    ref_q, ref_scales, _ = quantize_index_rows(q * 2.0)
    assert out_q.dtype == jnp.float8_e4m3fn
    assert out_w.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(out_q), np.asarray(ref_q))
    np.testing.assert_allclose(
        np.asarray(out_w), np.asarray(weights.astype(jnp.float32) * ref_scales)
    )

    recorded_skips: list[bool] = []

    def _spy_prepare(*_args, skip):
        recorded_skips.append(bool(skip))
        return ("ok",)

    monkeypatch.setattr(packed_fp8_indexer_op, "prepare_candidate_keys", _spy_prepare)
    layout_args = (4, PAGE_ROWS, 0, PAGE_RECORDS)
    dummy = jnp.zeros((2,), jnp.int32)
    for bmax, width, topk, expected_skip in [
        (64, 2048, 512, True),
        (1024, 256, 512, True),
        (1024, 2048, 512, False),
    ]:
        packed_fp8_indexer_op._prepare_candidates(
            (dummy,),
            dummy,
            dummy,
            dummy,
            jnp.array([bmax], jnp.int32),
            layout_args,
            8,
            width,
            topk,
        )
        assert recorded_skips[-1] is expected_skip


def test_register_indexer_ops_fake_tensor_and_eager_compile(monkeypatch):
    """Register all 6 ops and verify FakeTensorMode + eager fullgraph torch.compile."""
    v7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x_info)

    packed_fp8_indexer_op.register_indexer_ops()
    ops = packed_fp8_indexer_op._ops
    expected_names = {
        "quantize_query",
        "write",
        "read",
        "select",
        "prepare_candidates",
        "select_prepared",
    }
    assert set(ops) == expected_names
    assert list(ops["write"]._init_fn.donate_argnums) == [0]
    for name in expected_names - {"write"}:
        assert list(ops[name]._init_fn.donate_argnums) == []

    layout = PackedFP8Layout(pages=8, page_size=128)
    k_cache = types.SimpleNamespace(prefix="layer_group_fake")
    tokens, count, block, width, topk = 6, 128, 8, 2048, 512
    # Construct modules outside torch.compile so hardware SparseCore probing
    # runs once in __init__, matching model construction before tracing.
    source = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache,
        topk_tokens=topk,
        candidate_blocks=torch.empty((tokens, count), dtype=torch.int32),
        candidate_block_size=block,
        candidate_source_layer=None,
        candidate_write=True,
    )
    consumer = packed_fp8_indexer_op.SparseMQAIndexer(
        k_cache,
        topk_tokens=topk,
        candidate_blocks=torch.empty((tokens, count), dtype=torch.int32),
        candidate_block_size=block,
        candidate_source_layer=0,
        candidate_write=False,
    )

    def _trace_all(
        q_bf16: torch.Tensor,
        cos_sin: torch.Tensor,
        weights: torch.Tensor,
        bank: torch.Tensor,
        write_records: torch.Tensor,
        keys: torch.Tensor,
        after: torch.Tensor,
        read_0d: torch.Tensor,
        read_1d: torch.Tensor,
        read_2d: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        requests: torch.Tensor,
        candidates: torch.Tensor,
        batch_max: torch.Tensor,
    ):
        q_fp8, q_w = packed_fp8_indexer_op.quantize_query(q_bf16, cos_sin, weights)
        cache = packed_fp8_indexer_op.PackedFP8IndexCacheRows((bank,), layout)
        cache.write(write_records, keys, after)
        r0 = cache.read(read_0d)
        r1 = cache.read(read_1d)
        r2 = cache.read(read_2d)

        stage_cache: dict = {}
        sel_src, pub = source(
            q_fp8,
            q_w,
            cache,
            page_table,
            lengths,
            requests,
            candidates=candidates,
            batch_max=batch_max,
            unordered=True,
            score_width=width,
            stage_cache=stage_cache,
        )
        sel_cons, _ = consumer(
            q_fp8,
            q_w,
            cache,
            page_table,
            lengths,
            requests,
            candidates=pub,
            batch_max=batch_max,
            unordered=True,
            score_width=width,
            stage_cache=stage_cache,
        )
        return q_fp8, q_w, r0, r1, r2, sel_src, pub, sel_cons

    torch.compiler.reset()
    counter = CompileCounterWithBackend("eager")
    compiled = torch.compile(_trace_all, backend=counter, fullgraph=True)

    with FakeTensorMode() as mode:
        inputs = (
            torch.empty((tokens, 32, 128), dtype=torch.bfloat16),
            torch.empty((tokens, 64), dtype=torch.float32),
            torch.empty((tokens, 32), dtype=torch.bfloat16),
            torch.empty((8 * PAGE_ROWS, PAGE_RECORDS), dtype=torch.int32),
            torch.empty((tokens,), dtype=torch.int32),
            torch.empty((tokens, PAGE_RECORDS), dtype=torch.bfloat16),
            torch.empty((1,), dtype=torch.float32),
            torch.empty((), dtype=torch.int32),
            torch.empty((4,), dtype=torch.int32),
            torch.empty((2, 3), dtype=torch.int32),
            torch.empty((2, 16), dtype=torch.int32),
            torch.empty((tokens,), dtype=torch.int32),
            torch.empty((tokens,), dtype=torch.int32),
            torch.empty((tokens, count), dtype=torch.int32),
            torch.empty((1,), dtype=torch.int32),
        )
        q_fp8, q_w, r0, r1, r2, sel_src, pub, sel_cons = compiled(*inputs)
        assert counter.frame_count == 1
        for tensor in (q_fp8, q_w, r0, r1, r2, sel_src, pub, sel_cons):
            assert isinstance(tensor, FakeTensor) and tensor.fake_mode is mode
        assert q_fp8.shape == (tokens, 32, 128) and q_fp8.dtype == torch.float8_e4m3fn
        assert q_w.shape == (tokens, 32) and q_w.dtype == torch.float32
        assert r0.shape == (PAGE_RECORDS,) and r0.dtype == torch.bfloat16
        assert r1.shape == (4, PAGE_RECORDS) and r1.dtype == torch.bfloat16
        assert r2.shape == (2, 3, PAGE_RECORDS) and r2.dtype == torch.bfloat16
        assert sel_src.shape == (tokens, topk) and sel_src.dtype == torch.int32
        assert pub.shape == (tokens, count) and pub.dtype == torch.int32
        assert sel_cons.shape == (tokens, topk) and sel_cons.dtype == torch.int32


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
    scores_np = rng.normal(size=(rows, width)).astype(np.float32)
    lengths_np = rng.integers(0, width + 1, rows, dtype=np.int32)
    lengths_np[0] = 0
    if rows > 1:
        lengths_np[1] = 5
    scores = jnp.asarray(scores_np)
    lengths = jnp.asarray(lengths_np)
    published = np.asarray(
        indexer_select.publish_candidate_blocks(scores, lengths, count, 8, True)
    )
    expected = _ref_publish_blocks(scores_np, lengths_np, count, 8)
    for r, row in enumerate(published):
        length = int(lengths_np[r])
        blocks = -(-length // 8)
        live = row[row >= 0]
        assert live.size == min(count, blocks)
        assert np.all(row[live.size :] == -1)
        assert np.all(np.diff(live) > 0)
        if length > 0:
            assert (length - 1) // 8 in live
    np.testing.assert_array_equal(published, expected)


@pytest.mark.tpu_test
def test_tpu_packed_fp8_cache_write_read_after_barrier_and_quantize_query():
    """Verify registered cache write/read (after= barrier) and quantize_query."""
    if jax.default_backend() != "tpu":
        pytest.skip("Registered TorchTPU packed FP8 ops require TPU")
    from vllm_torchtpu.kernels.deepseek_v4.rope import rope

    packed_fp8_indexer_op.register_indexer_ops()
    device = torch.device("tpu")
    layout = PackedFP8Layout(pages=4, page_size=PAGE_RECORDS)
    bank = torch.zeros(
        (layout.pages * layout.page_stride, PAGE_RECORDS),
        dtype=torch.int32,
        device=device,
    )
    cache = packed_fp8_indexer_op.PackedFP8IndexCacheRows((bank,), layout)

    gen = torch.Generator().manual_seed(47)
    old_keys_cpu = (torch.randn((4, PAGE_RECORDS), generator=gen) * 0.5).to(
        torch.bfloat16
    )
    new_keys_cpu = (torch.randn((4, PAGE_RECORDS), generator=gen) * 0.5).to(
        torch.bfloat16
    )
    records = torch.tensor([0, 7, 128, 255], dtype=torch.int32, device=device)
    old_keys = old_keys_cpu.to(device)
    new_keys = new_keys_cpu.to(device)

    cache.write(
        records, old_keys, torch.zeros((1,), dtype=torch.float32, device=device)
    )

    def _read_then_overwrite(
        recs: torch.Tensor, updates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prior = cache.read(recs.reshape(2, 2))
        cache.write(recs, updates, prior)
        after_read = cache.read(recs[1])
        return prior, after_read

    torch.compiler.reset()
    compiled = torch.compile(_read_then_overwrite, backend="tpu", fullgraph=True)
    prior, single_after = compiled(records, new_keys)
    torch.accelerator.synchronize()

    assert prior.shape == (2, 2, PAGE_RECORDS)
    assert single_after.shape == (PAGE_RECORDS,)
    old_q, old_s, _ = quantize_index_rows(
        jnp.asarray(old_keys_cpu.float().numpy(), jnp.bfloat16)
    )
    new_q, new_s, _ = quantize_index_rows(
        jnp.asarray(new_keys_cpu.float().numpy(), jnp.bfloat16)
    )
    ref_old = np.asarray(
        (old_q.astype(jnp.float32) * old_s[:, None]).astype(jnp.bfloat16)
    )
    ref_new = np.asarray(
        (new_q.astype(jnp.float32) * new_s[:, None]).astype(jnp.bfloat16)
    )
    np.testing.assert_array_equal(
        prior.cpu().float().numpy().reshape(4, PAGE_RECORDS), ref_old.astype(np.float32)
    )
    np.testing.assert_array_equal(
        single_after.cpu().float().numpy(), ref_new[1].astype(np.float32)
    )

    # Verify quantize_query matches kernels.deepseek_v4.rope + quantize_index_rows.
    q_cpu = (torch.randn((8, 32, 128), generator=gen) * 0.5).to(torch.bfloat16)
    angles = torch.randn((8, 32), generator=gen, dtype=torch.float32)
    cos_sin_cpu = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    weights_cpu = torch.rand((8, 32), generator=gen, dtype=torch.bfloat16)
    got_q, got_w = packed_fp8_indexer_op.quantize_query(
        q_cpu.to(device), cos_sin_cpu.to(device), weights_cpu.to(device)
    )
    torch.accelerator.synchronize()

    ref_rot = rope(
        jnp.asarray(q_cpu.float().numpy(), jnp.bfloat16),
        jnp.asarray(cos_sin_cpu.numpy(), jnp.float32),
    )
    ref_q_fp8, ref_q_scales, _ = quantize_index_rows(ref_rot)
    ref_w = np.asarray(
        jnp.asarray(weights_cpu.float().numpy(), jnp.float32) * ref_q_scales
    )
    np.testing.assert_array_equal(
        got_q.cpu().view(torch.uint8).numpy(),
        np.asarray(jax.lax.bitcast_convert_type(ref_q_fp8, jnp.uint8)),
    )
    np.testing.assert_allclose(got_w.cpu().numpy(), ref_w, rtol=1e-5, atol=1e-6)

    # Verify SparseMQAIndexer traces under torch.compile(backend="tpu", fullgraph=True)
    # without graph breaks (hardware SparseCore alignment resolved in __init__) and
    # dispatches consumers to prepare_candidates + select_prepared with cache reuse.
    if pltpu.get_tpu_info().generation == 7:
        rows, count, block, width, topk = 12, 128, 8, 4096, 512
        idx_layout = PackedFP8Layout(pages=16, page_size=256)
        idx_bank = torch.zeros(
            (idx_layout.pages * idx_layout.page_stride, PAGE_RECORDS),
            dtype=torch.int32,
            device=device,
        )
        idx_cache = packed_fp8_indexer_op.PackedFP8IndexCacheRows(
            (idx_bank,), idx_layout
        )
        k_cache = types.SimpleNamespace(prefix="tpu_fullgraph")
        cands = torch.full((rows, count), -1, dtype=torch.int32, device=device)
        source_mod = packed_fp8_indexer_op.SparseMQAIndexer(
            k_cache,
            topk_tokens=topk,
            candidate_blocks=cands,
            candidate_block_size=block,
            candidate_source_layer=None,
            candidate_write=True,
        )
        consumer_mod = packed_fp8_indexer_op.SparseMQAIndexer(
            k_cache,
            topk_tokens=topk,
            candidate_blocks=cands,
            candidate_block_size=block,
            candidate_source_layer=0,
            candidate_write=False,
        )
        consumer_mod_2 = packed_fp8_indexer_op.SparseMQAIndexer(
            k_cache,
            topk_tokens=topk,
            candidate_blocks=cands,
            candidate_block_size=block,
            candidate_source_layer=0,
            candidate_write=False,
        )
        assert consumer_mod._gather_tpu_info == pltpu.get_tpu_info()
        assert index_candidates.can_gather_candidate_keys(
            block,
            count,
            width,
            idx_layout.page_size,
            (idx_bank.shape[0],),
            rows,
            table_columns=width // 256,
            tpu_info=consumer_mod._gather_tpu_info,
        )

        def _compiled_step(q_in, w_in, pt, lens, reqs, cands_in, bmax):
            stage_cache: dict = {}
            s_src, pub = source_mod(
                q_in,
                w_in,
                idx_cache,
                pt,
                lens,
                reqs,
                candidates=cands_in,
                batch_max=bmax,
                unordered=True,
                score_width=width,
                stage_cache=stage_cache,
            )
            s_cons, _ = consumer_mod(
                q_in,
                w_in,
                idx_cache,
                pt,
                lens,
                reqs,
                candidates=pub,
                batch_max=bmax,
                unordered=True,
                score_width=width,
                stage_cache=stage_cache,
            )
            s_cons_2, _ = consumer_mod_2(
                q_in,
                w_in,
                idx_cache,
                pt,
                lens,
                reqs,
                candidates=pub,
                batch_max=bmax,
                unordered=True,
                score_width=width,
                stage_cache=stage_cache,
            )
            return s_src, pub, s_cons, s_cons_2

        compiled_graphs = []

        def _recording_tpu_backend(gm, example_inputs):
            compiled_graphs.append(gm)
            return torch._dynamo.lookup_backend("tpu")(gm, example_inputs)

        torch.compiler.reset()
        compiled_idx = torch.compile(
            _compiled_step, backend=_recording_tpu_backend, fullgraph=True
        )
        q_idx = torch.ones((rows, 32, 128), dtype=torch.float8_e4m3fn, device=device)
        w_idx = torch.ones((rows, 32), dtype=torch.float32, device=device)
        pt_idx = torch.zeros((2, width // 256), dtype=torch.int32, device=device)
        lens_idx = torch.full((rows,), 2048, dtype=torch.int32, device=device)
        reqs_idx = torch.tensor([0] * 6 + [1] * 6, dtype=torch.int32, device=device)
        bmax_idx = torch.tensor([2048], dtype=torch.int32, device=device)
        s_src, pub, s_cons, s_cons_2 = compiled_idx(
            q_idx, w_idx, pt_idx, lens_idx, reqs_idx, cands, bmax_idx
        )
        torch.accelerator.synchronize()
        assert len(compiled_graphs) == 1
        op_names = [
            getattr(node.target, "_name", str(node.target))
            for node in compiled_graphs[0].graph.nodes
            if node.op == "call_function"
        ]
        assert op_names.count("pallas::deepseek_v41_packed_fp8_select") == 1
        assert op_names.count("pallas::deepseek_v41_packed_fp8_prepare_candidates") == 1
        assert op_names.count("pallas::deepseek_v41_packed_fp8_select_prepared") == 2
        assert s_src.shape == (rows, topk)
        assert pub.shape == (rows, count)
        assert s_cons.shape == (rows, topk)
        assert s_cons_2.shape == (rows, topk)
        s_cons_np = s_cons.cpu().numpy()
        s_cons_2_np = s_cons_2.cpu().numpy()
        assert np.all((s_cons_np >= 0) & (s_cons_np < 2048))
        np.testing.assert_array_equal(s_cons_np, s_cons_2_np)
