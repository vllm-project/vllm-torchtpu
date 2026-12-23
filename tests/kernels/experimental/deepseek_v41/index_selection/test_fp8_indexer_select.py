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
"""Packed FP8 decode selection: ragged groups, padding rows, short batches."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8 import (
    candidates as _fp8_candidates,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8 import (
    dense_logits_v2 as _fp8_dense_logits_v2,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.cache import (
    PackedFP8Layout,
)
from vllm_torchtpu.kernels.experimental.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
    paged_mqa_key_tile,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v41.index_candidates import (
    select_from_prepared_candidates,
    select_indices_and_blocks,
)

from .fp8_test_utils import pack_fp8_keys

prepare_candidate_keys = _fp8_candidates.prepare_candidate_keys
fp8_paged_mqa_logits = _fp8_dense_logits_v2.fp8_paged_mqa_logits

pytestmark = pytest.mark.tpu_test

TOKENS, WIDTH, TOPK, PAGE = 288, 16384, 512, 256


def _pack(keys, layout):
    return jnp.asarray(pack_fp8_keys(keys, layout)[0])


def _select(rng, counts, padding, short):
    """Request-major rows, then `padding` rows of request -1; returns inputs too."""
    requests = np.concatenate(
        (np.repeat(np.arange(len(counts)), counts), [-1] * padding)
    )
    low, high = (0, TOPK) if short else (TOPK + 1, WIDTH)
    lengths = np.where(requests >= 0, rng.integers(low, high + 1, TOKENS), 0)
    lengths = jnp.asarray(lengths, jnp.int32)
    layout = PackedFP8Layout(512, page_size=PAGE)
    keys = jax.random.normal(
        jax.random.key(3), (layout.pages * PAGE, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    table = rng.integers(0, layout.pages, (len(counts), WIDTH // PAGE)).astype(np.int32)
    q = jnp.asarray(rng.normal(size=(TOKENS, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (TOKENS, 32)), jnp.float32)
    # As query_start_loc: trailing padding rows are uncounted.
    offsets = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), jnp.int32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    select = jax.jit(
        lambda q, w, n: select_indices_and_blocks(
            q,
            (pool,),
            jnp.asarray(table),
            w,
            n,
            jnp.empty((TOKENS, 0), jnp.int32),
            jnp.asarray(requests),
            n.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            8,
            False,
            False,
            True,
            WIDTH,
        )[0]
    )
    selected = np.asarray(select(q, weights, lengths))
    return selected, (q, pool, weights, lengths, jnp.asarray(table), offsets, layout)


# TODO: Remove xfail once fused_score_topk.py fixes the SparseCore VMEM->HBM
# push-stream wait race (_ScKernel.wait_prev_out/fill_iota) for width=16384,
# publish=0, skip_short_rows=True (corrupts cols 96:112).
@pytest.mark.xfail(
    strict=True,
    reason=(
        "fused_score_topk.py SparseCore VMEM->HBM push-stream wait race at "
        "width=16384, publish=0, skip_short_rows=True"
    ),
)
@pytest.mark.parametrize("short", [False, True], ids=["long", "short_batch"])
def test_ragged_requests_select_top_scores(short):
    """Requests that are not whole six-query groups, then padding rows."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 selection requires TPU v7")
    rng, padding = np.random.default_rng(11), 6
    counts = rng.integers(1, 10, 64)
    counts = counts[np.cumsum(counts) <= TOKENS - padding]
    counts[-1] += TOKENS - padding - counts.sum()
    selected, (q, pool, weights, lengths, table, offsets, layout) = _select(
        rng, counts, padding, short
    )
    real, lengths = int(counts.sum()), np.asarray(lengths)
    assert (selected[real:] == -1).all()
    if short:
        # Every visible key, as in the reference short-context bypass.
        for row in range(real):
            length = int(lengths[row])
            ids = np.sort(selected[row][selected[row] >= 0])
            np.testing.assert_array_equal(ids, np.arange(length))
            assert np.count_nonzero(selected[row] == -1) == TOPK - length
        return
    scores = np.asarray(
        fp8_paged_mqa_logits(
            q[:real],
            pool,
            weights[:real],
            jnp.asarray(lengths[:real]),
            table,
            query_start_loc=offsets,
            max_model_len=WIDTH,
            q_scale=jnp.ones_like(weights[:real]),
            query_size=6,
            cache_layout=layout,
        )
    )
    for row in range(real):
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == TOPK
        assert (ids < lengths[row]).all()
        # Split groups may round differently from the reference tiling.
        kth = np.sort(scores[row, : lengths[row]])[-TOPK]
        tolerance = 2e-2 * np.abs(scores[row, : lengths[row]]).max()
        assert scores[row, ids].min() >= kth - tolerance


@pytest.mark.parametrize(
    "requests,width,publish",
    [
        (48, 1 << 20, True),
        (32, 1 << 20, True),
        (48, 1 << 19, False),
        (64, 1 << 19, True),
        (48, 98816, True),
    ],
)
def test_decode_pipeline_with_serial_padding(requests, width, publish):
    """Speculative decode tiles (6 queries/request) use block top-k."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Folded block top-k decode selection requires TPU v7")
    queries, count, block = 6, 2048 if publish else 0, 8
    rows = requests * queries
    layout = PackedFP8Layout(2, page_size=PAGE)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    # Page 0: zeros (score 0); Page 1: ones (strictly positive score).
    keys = jnp.concatenate(
        (
            jnp.zeros((PAGE, 128), jnp.bfloat16),
            jnp.ones((PAGE, 128), jnp.bfloat16),
        )
    )
    pool = _pack(keys, layout)
    # Plant a hot page at page 2 (tokens 512..767) for every request so long rows
    # must rank page 2 above 0..511, and plant a second hot page past 98305 on
    # the last request so wave restoration is verified even when publish=False.
    last_hot_page = (width - 1) // PAGE
    table = np.zeros((requests, width // PAGE), np.int32)
    table[:, 2] = 1
    table[-1, last_hot_page] = 1
    table_j = jnp.asarray(table)
    q = jnp.ones((rows, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((rows, 32), jnp.float32)
    # Put the longest request in the last wave. The row-specific checks below
    # also exercise restoration of token IDs and published block IDs.
    lengths = jnp.tile(jnp.array([0, 1, 511, 512, 98304, 98305], jnp.int32), requests)
    lengths = lengths.at[-1].set(width - 1)
    request_ids = jnp.repeat(jnp.arange(requests, dtype=jnp.int32), queries)
    offsets = jnp.arange(requests + 1, dtype=jnp.int32) * queries
    candidate_ids = jnp.full((rows, count), -1, jnp.int32)
    select = jax.jit(
        partial(
            select_indices_and_blocks,
            layout_args=layout_args,
            topk=TOPK,
            block_size=block,
            candidate_write=publish,
            sparse_logits=False,
            unordered=True,
            score_width=width,
        )
    )
    args = (
        q,
        (pool,),
        table_j,
        weights,
        lengths,
        candidate_ids,
        request_ids,
        lengths.max().reshape(1),
        offsets,
    )
    lowered = select.lower(*args)
    assert 'kernel_name = "block_topk"' in lowered.as_text()
    selected, published = map(np.asarray, lowered.compile()(*args))
    hot_common = set(range(2 * PAGE, 3 * PAGE))
    hot_last = set(range(last_hot_page * PAGE, width - 1))
    hot_common_blocks = set(range(2 * PAGE // block, 3 * PAGE // block))
    hot_last_blocks = set(
        range(last_hot_page * PAGE // block, -(-(width - 1) // block))
    )
    lengths_list = lengths.tolist()
    for row_idx, (length, selected_row, published_row) in enumerate(
        zip(lengths_list, selected, published, strict=True)
    ):
        valid = selected_row[selected_row >= 0]
        assert valid.size == np.unique(valid).size == min(TOPK, length)
        assert np.all(valid < length)
        assert np.count_nonzero(selected_row == -1) == TOPK - valid.size
        if length >= 3 * PAGE:
            valid_set = set(valid.tolist())
            assert hot_common.issubset(valid_set)
            if row_idx == rows - 1:
                assert hot_last.issubset(valid_set)
            else:
                assert hot_last.isdisjoint(valid_set)
        if not publish:
            assert published_row.size == 0
            continue
        blocks = -(-length // block)
        live_pub = published_row[published_row >= 0]
        assert live_pub.size == min(count, blocks)
        assert np.all(published_row[live_pub.size :] == -1)
        assert np.all(np.diff(live_pub) > 0)
        if length > 0:
            assert live_pub[-1] == blocks - 1
        if length >= 3 * PAGE:
            pub_set = set(live_pub.tolist())
            assert hot_common_blocks.issubset(pub_set)
            if row_idx == rows - 1:
                assert hot_last_blocks.issubset(pub_set)


@pytest.mark.parametrize("width", [49416, 98832, 98816, 98304, 524288, 1048576])
@pytest.mark.parametrize("page_size", [128, 256])
def test_paged_mqa_key_tile_aligns_v7_fragment_groups(width, page_size):
    """TPU v7 key tiles stay 1024-aligned for dense_logits_v2 4-fragment groups."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed 4-fragment alignment check requires TPU v7")
    tile = paged_mqa_key_tile(width, page_size, PACKED_FP8_MQA_CONFIG.key_tile)
    assert tile > 0
    assert tile % (4 * pltpu.get_tpu_info().mxu_column_size) == 0
    assert tile % page_size == 0


@pytest.mark.parametrize("width", [49416, 524288])
def test_short_context_prefill_bypass_and_candidate_skip(width):
    """Short prefill batches (T >= 512, batch_max <= topk) skip scoring and gather."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 selection requires TPU v7")
    tokens, page_size, count, block = 512, 256, 2048, 8
    layout = PackedFP8Layout(8, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    pool = _pack(jnp.ones((layout.pages * page_size, 128), jnp.bfloat16), layout)
    table = jnp.zeros((8, -(-width // page_size)), jnp.int32)
    q = jnp.ones((tokens, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, 32), jnp.float32)
    # 7 active requests (448 rows, 64 rows each) + 64 trailing padding rows (-1).
    # Give padding rows non-zero lengths > TOPK so valid_queries masking is tested.
    requests = jnp.concatenate(
        (jnp.repeat(jnp.arange(7, dtype=jnp.int32), 64), jnp.full((64,), -1, jnp.int32))
    )
    row_lens = np.tile(np.arange(1, 65, dtype=np.int32), 7)
    lengths = jnp.asarray(
        np.concatenate((row_lens, np.full(64, TOPK + 17, dtype=np.int32)))
    )
    batch_max = jnp.array([int(row_lens.max())], dtype=jnp.int32)
    # Trailing duplicate 448 adds an empty 8th request to match the 8-row table.
    offsets = jnp.array([0, 64, 128, 192, 256, 320, 384, 448, 448], dtype=jnp.int32)
    empty_cands = jnp.empty((tokens, 0), jnp.int32)

    select_fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            empty_cands,
            requests,
            batch_max,
            offsets,
            layout_args,
            TOPK,
            block,
            False,
            False,
            True,
            width,
        )[0]
    )
    lowered_text = select_fn.lower().as_text()
    # Flat dispatch: 1 stablehlo.case on both 98K (cond) and 1M (3-way switch).
    assert lowered_text.count("stablehlo.case") == 1
    selected_np = np.asarray(select_fn())
    assert (selected_np[448:] == -1).all()
    for row in (0, 1, 63, 64, 447):
        length = int(row_lens[row])
        np.testing.assert_array_equal(selected_np[row, :length], np.arange(length))
        assert (selected_np[row, length:] == -1).all()

    # Candidate gather skip sets SparseCore live/active_steps to 0 while
    # preserving valid_queries for select_from_prepared_candidates.
    pub_cands = jnp.full((tokens, count), -1, jnp.int32)
    gathered = jax.jit(
        lambda: prepare_candidate_keys(
            (pool,),
            table,
            pub_cands,
            requests,
            layout_args,
            block,
            width,
            skip=jnp.bool_(True),
        )
    )()
    sel_prep = np.asarray(
        jax.jit(
            lambda: select_from_prepared_candidates(
                q, weights, lengths, batch_max, gathered, TOPK, block, True, width
            )
        )()
    )
    np.testing.assert_array_equal(sel_prep, selected_np)


def test_publish_prefill_uses_block_topk_without_conditional_barrier():
    """Candidate-publishing prefill layers use block top-k with no kConditional."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 selection requires TPU v7")
    rng = np.random.default_rng(17)
    tokens, width, page_size, count, block = 512, 524288, 256, 2048, 8
    long_len = 24576  # 3072 blocks > count=2048 -> exercises top-count block pruning
    num_pages = 128
    layout = PackedFP8Layout(num_pages, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    keys = jax.random.normal(
        jax.random.key(11), (num_pages * page_size, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    # Req 0 (256 rows): short prefill (<= TOPK); Req 1 (192 rows): long (24576);
    # trailing 64 rows: padding (-1).
    table = jnp.zeros((2, -(-width // page_size)), jnp.int32)
    table = table.at[1, : long_len // page_size].set(
        jnp.arange(long_len // page_size, dtype=jnp.int32)
    )
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    requests = jnp.concatenate(
        (
            jnp.zeros((256,), jnp.int32),
            jnp.ones((192,), jnp.int32),
            jnp.full((64,), -1, jnp.int32),
        )
    )
    lengths = jnp.concatenate(
        (
            jnp.arange(1, 257, dtype=jnp.int32),
            jnp.full((192,), long_len, dtype=jnp.int32),
            jnp.zeros((64,), jnp.int32),
        )
    )
    offsets = jnp.array([0, 256, 448], dtype=jnp.int32)
    cands = jnp.full((tokens, count), -1, jnp.int32)

    fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            cands,
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            block,
            True,
            False,
            True,
            width,
        )
    )
    lowered_text = fn.lower().as_text()
    assert 'kernel_name = "block_topk"' in lowered_text
    assert lowered_text.count("stablehlo.case") == 0
    selected, published = map(np.asarray, fn())

    ref_scores = np.asarray(
        fp8_paged_mqa_logits(
            q[:448],
            pool,
            weights[:448],
            lengths[:448],
            table[:, : long_len // page_size],
            query_start_loc=offsets,
            max_model_len=long_len,
            q_scale=jnp.ones_like(weights[:448]),
            query_size=6,
            cache_layout=layout,
        )
    )
    for row in (0, 7, 255):
        length = row + 1
        np.testing.assert_array_equal(selected[row, :length], np.arange(length))
        assert (selected[row, length:] == -1).all()
        nblk = (length + block - 1) // block
        np.testing.assert_array_equal(published[row, :nblk], np.arange(nblk))
        assert (published[row, nblk:] == -1).all()
    for row in (256, 350, 447):
        valid = selected[row][selected[row] >= 0]
        assert valid.size == np.unique(valid).size == TOPK
        assert (valid < long_len).all()
        row_scores = ref_scores[row, :long_len]
        kth = np.sort(row_scores)[-TOPK]
        tolerance = 2e-2 * np.abs(row_scores).max()
        assert row_scores[valid].min() >= kth - tolerance

        pvalid = published[row][published[row] >= 0]
        assert pvalid.size == count
        assert np.all(published[row][pvalid.size :] == -1)
        assert np.all(np.diff(pvalid) > 0)
        newest_block = (long_len - 1) // block
        assert pvalid[-1] == newest_block
        block_max = row_scores.reshape(-1, block).max(axis=1)
        block_kth = np.sort(block_max[:newest_block])[-(count - 1)]
        assert block_max[pvalid[:-1]].min() >= block_kth - tolerance
    assert (selected[448:] == -1).all()
    assert (published[448:] == -1).all()


@pytest.mark.parametrize(
    "rows,topk,unordered",
    [
        (12, 512, True),  # single-call gathered scorer + streaming_topk
        (96, 512, True),  # chunked (chunk < rows) gathered scorer + streaming_topk
        (12, 12, True),  # single-call gathered scorer + lax.top_k fallback
        (12, 512, False),  # ordered gathered scorer + logical-ID tie-break sort
    ],
)
def test_gathered_candidate_scoring_and_selection(rows, topk, unordered):
    """Exercise gathered scoring across streaming, lax.top_k, ordered, and chunks."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Gathered candidate scoring requires TPU v7")
    rng = np.random.default_rng(41 + rows + topk + int(unordered))
    width, page_size, count, block = 4096, 256, 128, 8
    num_pages = 64
    layout = PackedFP8Layout(num_pages, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    keys = jax.random.normal(
        jax.random.key(9), (num_pages * page_size, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)

    if rows == 12:
        # Mix an even request (paired), an odd request (unpaired), and padding.
        counts = np.array([6, 3], dtype=np.int32)
        padding = 3
    else:
        counts = np.full(15, 6, dtype=np.int32)
        padding = 6
    real = int(counts.sum())
    requests = jnp.asarray(
        np.concatenate((np.repeat(np.arange(len(counts)), counts), [-1] * padding)),
        dtype=jnp.int32,
    )
    offsets = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), dtype=jnp.int32)
    active_lens = rng.integers(topk + 256, width + 1, size=real, dtype=np.int32)
    lengths = jnp.asarray(
        np.concatenate((active_lens, np.full(padding, topk + 500, dtype=np.int32)))
    )
    batch_max = jnp.array([int(active_lens.max())], dtype=jnp.int32)
    table = jnp.asarray(
        rng.integers(
            0, num_pages, size=(len(counts), width // page_size), dtype=np.int32
        )
    )
    q = jnp.asarray(rng.normal(size=(rows, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, size=(rows, 32)), jnp.float32)

    # First publish real ascending candidate blocks via a dense source layer.
    _, published = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            jnp.full((rows, count), -1, jnp.int32),
            requests,
            batch_max,
            offsets,
            layout_args,
            topk,
            block,
            True,
            False,
            True,
            width,
        )
    )()

    # Baseline dense-only lowering to isolate the candidate branch inside direct_fn's
    # jax.lax.cond (dense() itself lowers streaming_topk when unordered and topk=512).
    dense_only_fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            published,
            requests,
            batch_max,
            offsets,
            layout_args,
            topk,
            block,
            False,
            False,
            unordered,
            width,
        )
    )
    dense_streaming_calls = (
        dense_only_fn.lower().as_text().count('kernel_name = "streaming_topk"')
    )

    # Consumer path 1: select_indices_and_blocks with sparse_logits=True.
    direct_fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            published,
            requests,
            batch_max,
            offsets,
            layout_args,
            topk,
            block,
            False,
            True,
            unordered,
            width,
        )
    )
    direct_lowered = direct_fn.lower().as_text()
    expect_streaming = unordered and topk == 512
    expected_scorer_calls = 2 if (unordered and rows == 96) else 1
    # streaming_topk keeps its @jax.jit wrapper so equal-sized chunks share one
    # lowered StableHLO callee (unlike unwrapped fp8_gathered_mqa_logits).
    expected_candidate_streaming = int(expect_streaming)
    assert (
        direct_lowered.count('kernel_name = "fp8_gathered_mqa_logits"')
        == expected_scorer_calls
    )
    assert (
        direct_lowered.count('kernel_name = "streaming_topk"')
        == dense_streaming_calls + expected_candidate_streaming
    )
    selected_direct, passthrough = map(np.asarray, direct_fn())
    np.testing.assert_array_equal(passthrough, np.asarray(published))

    # Consumer path 2: prepare_candidate_keys + select_from_prepared_candidates.
    prepared = jax.jit(
        lambda: prepare_candidate_keys(
            (pool,), table, published, requests, layout_args, block, width
        )
    )()
    prepared_fn = jax.jit(
        lambda: select_from_prepared_candidates(
            q, weights, lengths, batch_max, prepared, topk, block, unordered, width
        )
    )
    prepared_lowered = prepared_fn.lower().as_text()
    assert (
        prepared_lowered.count('kernel_name = "streaming_topk"')
        == expected_candidate_streaming
    )
    assert (
        prepared_lowered.count('kernel_name = "fp8_gathered_mqa_logits"')
        == expected_scorer_calls
    )
    selected_prepared = np.asarray(prepared_fn())

    assert (selected_direct[real:] == -1).all()
    assert (selected_prepared[real:] == -1).all()
    np.testing.assert_array_equal(
        np.sort(selected_direct, axis=1), np.sort(selected_prepared, axis=1)
    )
    if not unordered:
        np.testing.assert_array_equal(selected_direct, selected_prepared)

    # Reference: dense fp8_paged_mqa_logits masked to published candidate blocks.
    dense_scores = np.asarray(
        fp8_paged_mqa_logits(
            q[:real],
            pool,
            weights[:real],
            lengths[:real],
            table,
            query_start_loc=offsets,
            max_model_len=width,
            q_scale=jnp.ones_like(weights[:real]),
            query_size=6,
            cache_layout=layout,
        )
    )
    pub_np = np.asarray(published)
    for row in range(real):
        length = int(active_lens[row])
        allowed_blocks = set(int(b) for b in pub_np[row] if b >= 0)
        mask = (np.arange(width) < length) & np.isin(
            np.arange(width) // block, list(allowed_blocks)
        )
        allowed_count = int(mask.sum())
        expected_k = min(topk, allowed_count)
        masked_scores = np.where(mask, dense_scores[row], -np.inf)
        kth = np.sort(masked_scores)[-expected_k]
        tolerance = 2e-2 * np.abs(dense_scores[row, mask]).max()

        for selected in (selected_direct[row], selected_prepared[row]):
            valid = selected[selected >= 0]
            assert valid.size == np.unique(valid).size == expected_k
            assert np.count_nonzero(selected == -1) == topk - expected_k
            assert np.all(valid < length)
            assert set((valid // block).tolist()).issubset(allowed_blocks)
            assert masked_scores[valid].min() >= kth - tolerance
            if not unordered:
                assert np.all(np.diff(valid) > 0)
                assert np.all(selected[valid.size :] == -1)


@pytest.mark.parametrize(
    "tokens,score_width,max_len",
    [
        (2048, 49416, 4096),
        (2048, 524288, 4096),
        (192, 49416, 8192),
        (192, 524288, 8192),
    ],
)
def test_prefill_and_decode_dispatch_and_reference_parity(tokens, score_width, max_len):
    """Decode emits 0 kConditional barriers; prefill uses 1 flat dispatch."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("TPU v7 selection check requires TPU v7")
    rng = np.random.default_rng(23)
    page_size = 128
    num_pages = 128
    layout = PackedFP8Layout(num_pages, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    keys = jax.random.normal(
        jax.random.key(5), (num_pages * page_size, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    if tokens == 2048:
        num_reqs = 1
        requests = jnp.zeros((tokens,), jnp.int32)
        lengths = jnp.arange(max_len - tokens + 1, max_len + 1, dtype=jnp.int32)
        offsets = jnp.array([0, tokens], dtype=jnp.int32)
    else:
        num_reqs = tokens // 6
        requests = jnp.repeat(jnp.arange(num_reqs, dtype=jnp.int32), 6)
        bases = rng.integers(TOPK + 1, max_len - 6, size=num_reqs)
        lengths = jnp.asarray(
            np.concatenate([b + np.arange(6, dtype=np.int32) for b in bases])
        )
        offsets = jnp.arange(num_reqs + 1, dtype=jnp.int32) * 6
    pages_per_req = -(-score_width // page_size)
    table = jnp.asarray(
        rng.integers(0, num_pages, (num_reqs, pages_per_req), dtype=jnp.int32)
    )
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    select_fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            table,
            weights,
            lengths,
            jnp.empty((tokens, 0), jnp.int32),
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            8,
            False,
            False,
            True,
            score_width,
        )[0]
    )
    lowered_text = select_fn.lower().as_text()
    assert "fp8_paged_mqa_logits_dense_v2" in lowered_text
    if tokens == 192:
        assert lowered_text.count("stablehlo.case") == 0
    else:
        assert lowered_text.count("stablehlo.case") == 1
    assert 'kernel_name = "block_topk"' in lowered_text
    assert 'kernel_name = "streaming_topk"' not in lowered_text
    selected = np.asarray(select_fn())

    ref_width = max_len
    ref_table = table[:, : -(-ref_width // page_size)]
    scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            lengths,
            ref_table,
            query_start_loc=offsets,
            max_model_len=ref_width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
        )
    )
    # Sample rows across the batch to verify exact top-k quality.
    sample_rows = np.linspace(0, tokens - 1, min(tokens, 32), dtype=int)
    lengths_np = np.asarray(lengths)
    for row in sample_rows:
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == TOPK
        assert (ids < lengths_np[row]).all()
        kth = np.sort(scores[row, : lengths_np[row]])[-TOPK]
        tolerance = 2e-2 * np.abs(scores[row, : lengths_np[row]]).max()
        assert scores[row, ids].min() >= kth - tolerance


@pytest.mark.parametrize("tokens,actual_len", [(192, (1 << 20) - 1), (512, 800_000)])
def test_wide_dense_non_publishing_block_topk(tokens, actual_len):
    """1M non-publishing decode & prefill-chunked paths route through block_topk."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Wide v7 block_topk route check requires TPU v7")
    score_width, k, page_size = 1 << 20, 2048, 256
    layout = PackedFP8Layout(2, page_size=page_size)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, page_size)
    # Page 0: zeros (score 0); Page 1: ones (strictly positive score).
    keys = jnp.concatenate(
        (
            jnp.zeros((page_size, 128), jnp.bfloat16),
            jnp.ones((page_size, 128), jnp.bfloat16),
        )
    )
    pool = _pack(keys, layout)
    is_decode = tokens == 192
    num_reqs = tokens // 6 if is_decode else 1
    requests = (
        jnp.repeat(jnp.arange(num_reqs, dtype=jnp.int32), 6)
        if is_decode
        else jnp.zeros((tokens,), jnp.int32)
    )
    offsets = (
        jnp.arange(num_reqs + 1, dtype=jnp.int32) * 6
        if is_decode
        else jnp.array([0, tokens], dtype=jnp.int32)
    )
    lengths = (
        jnp.full((tokens,), actual_len, dtype=jnp.int32)
        if is_decode
        else jnp.arange(actual_len - tokens + 1, actual_len + 1, dtype=jnp.int32)
    )
    # Plant exactly k / page_size = 8 positive pages past 65,536 (wide branch).
    last_pg = int(lengths.min()) // page_size - 1
    hot = np.array(
        [1, 17, 260, 300, last_pg - 3, last_pg - 2, last_pg - 1, last_pg], np.int32
    )
    table = np.zeros((num_reqs, score_width // page_size), dtype=np.int32)
    table[:, hot] = 1
    q = jnp.ones((tokens, 32, 128), jnp.float8_e4m3fn)
    weights = jnp.ones((tokens, 32), jnp.float32)

    fn = jax.jit(
        lambda: select_indices_and_blocks(
            q,
            (pool,),
            jnp.asarray(table),
            weights,
            lengths,
            jnp.empty((tokens, 0), jnp.int32),
            requests,
            lengths.max().reshape(1),
            offsets,
            layout_args,
            k,
            8,
            False,
            False,
            True,
            score_width,
        )[0]
    )
    lowered_text = fn.lower().as_text()
    assert 'kernel_name = "block_topk"' in lowered_text
    assert 'kernel_name = "streaming_topk"' not in lowered_text
    selected = np.asarray(fn())
    expected = (
        hot[:, None] * page_size + np.arange(page_size, dtype=np.int32)
    ).reshape(-1)
    for row in (0, tokens // 2, tokens - 1):
        np.testing.assert_array_equal(np.sort(selected[row]), expected)
