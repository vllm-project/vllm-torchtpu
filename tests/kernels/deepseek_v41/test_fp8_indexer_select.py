# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed FP8 decode selection: ragged groups, padding rows, short batches."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)
from vllm_torchtpu.kernels.deepseek_v41.indexer import pipeline_score_topk
from vllm_torchtpu.models.vllm.deepseek_v41.v2.index_candidates import (
    select_indices_and_blocks,
)

TOKENS, WIDTH, TOPK, PAGE = 288, 16384, 512, 256


def _pack(keys, layout):
    """Feature-major pages: field f of record r at row-word f * page_size + r."""
    values, scales, _ = quantize_index_rows(keys)
    bits = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
    bits = bits.astype(np.uint32).reshape(-1, 32, 4)
    words = bits[..., 0] | bits[..., 1] << 8 | bits[..., 2] << 16 | bits[..., 3] << 24
    fields = np.concatenate(
        (words.view(np.int32), np.asarray(scales).view(np.int32)[:, None]), axis=1
    )
    records = np.arange(len(keys))
    words_at = (records // PAGE * layout.page_stride * 128)[:, None]
    words_at = words_at + np.arange(PAGE_ROWS)[None, :] * PAGE
    words_at = words_at + (records % PAGE)[:, None]
    pool = np.zeros(layout.pages * layout.page_stride * 128, np.int32)
    pool[words_at] = fields
    return jnp.asarray(pool.reshape(-1, 128))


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


@pytest.mark.parametrize("short", [False, True], ids=["long", "short_batch"])
def test_ragged_requests_select_top_scores(short):
    """Requests that are not whole six-query groups, then padding rows."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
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
            ids = np.sort(selected[row][selected[row] >= 0])
            np.testing.assert_array_equal(ids, np.arange(lengths[row]))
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
    """K5 decode tiles use block top-k for compressed and publishing layers."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("C48 folded block selection requires TPU v7")
    queries, count, block = 6, 2048 if publish else 0, 8
    rows = requests * queries
    layout = PackedFP8Layout(1, page_size=PAGE)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    pool = _pack(jnp.ones((PAGE, 128), jnp.bfloat16), layout)
    table = jnp.zeros((requests, width // PAGE), jnp.int32)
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
        table,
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
    for length, selected_row, published_row in zip(
        lengths.tolist(), selected, published
    ):
        valid = selected_row[selected_row >= 0]
        assert valid.size == np.unique(valid).size == min(TOPK, length)
        assert np.all(valid < length)
        if not publish:
            assert published_row.size == 0
            continue
        blocks = -(-length // block)
        winners = np.arange(min(count, blocks))
        if blocks > count:
            winners[-1] = blocks - 1
        np.testing.assert_array_equal(published_row[: winners.size], winners)
        assert np.all(published_row[winners.size :] == -1)


@pytest.mark.parametrize(
    "longest", [60000, 73728, 150000], ids=["one_tile", "rung", "wide"]
)
def test_prefill_live_width_selects_top_scores(longest):
    """Prefill chunks score only the live-key width and keep the true top-k."""
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Prefill resident-tile selection requires TPU v7")
    rng, width, requests, rows = np.random.default_rng(5), 1 << 19, 2, 256
    tokens = requests * rows
    layout = PackedFP8Layout(704, page_size=PAGE)
    keys = jax.random.normal(jax.random.key(7), (layout.pages * PAGE, 128))
    pool = _pack(keys.astype(jnp.bfloat16), layout)
    # Distinct pages per request, so each row sees its own keys.
    table = np.zeros((requests, width // PAGE), np.int32)
    for r in range(requests):
        table[r, : layout.pages // requests] = np.arange(layout.pages // requests)
        table[r] += r * (layout.pages // requests)
    table = jnp.asarray(np.minimum(table, layout.pages - 1))
    lengths = rng.integers(TOPK + 1, longest + 1, tokens).astype(np.int32)
    lengths[rows - 1] = longest
    lengths = jnp.asarray(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    request_ids = jnp.repeat(jnp.arange(requests, dtype=jnp.int32), rows)
    offsets = jnp.arange(requests + 1, dtype=jnp.int32) * rows
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    select = jax.jit(
        partial(
            select_indices_and_blocks,
            layout_args=layout_args,
            topk=TOPK,
            block_size=8,
            candidate_write=False,
            sparse_logits=False,
            unordered=True,
            score_width=width,
        )
    )
    args = (
        q,
        (pool,),
        table,
        weights,
        lengths,
        jnp.empty((tokens, 0), jnp.int32),
        request_ids,
        lengths.max().reshape(1),
        offsets,
    )
    lowered = select.lower(*args)
    assert 'kernel_name = "block_topk"' in lowered.as_text()
    selected = np.asarray(lowered.compile()(*args)[0])
    reference_width = -(-longest // 16384) * 16384
    scores = np.asarray(
        fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            lengths,
            table[:, : reference_width // PAGE],
            query_start_loc=offsets,
            max_model_len=reference_width,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
        )
    )
    lengths = np.asarray(lengths)
    for row in range(tokens):
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == TOPK
        assert (ids < lengths[row]).all()
        kth = np.sort(scores[row, : lengths[row]])[-TOPK]
        tolerance = 2e-2 * np.abs(scores[row, : lengths[row]]).max()
        assert scores[row, ids].min() >= kth - tolerance


@pytest.mark.parametrize("num_tiles", [1, 2, 5])
def test_pipeline_consumer_gets_each_tile_in_order(num_tiles):
    """A consumer gets every tile's selection once, in order, as written."""
    rows = 4
    scores = jnp.arange(num_tiles * rows * 3, dtype=jnp.int32).reshape(-1, 3)

    def score(start, group):
        return jax.lax.dynamic_slice_in_dim(scores, start, rows)

    def select(tile, tile_scores, group):
        return tile_scores * 2 + tile

    written = pipeline_score_topk(
        num_tiles, rows, score, select, jnp.zeros_like(scores), bounded=True
    )

    def consume(start, selected, state, following):
        return [*state, (start, selected)], following

    seen = pipeline_score_topk(
        num_tiles, rows, score, select, [], bounded=True, consume=consume
    )
    assert [start for start, _ in seen] == [t * rows for t in range(num_tiles)]
    assert all(isinstance(start, int) for start, _ in seen)
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(tile) for _, tile in seen]), written
    )
