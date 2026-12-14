# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP8 MQA logits across page sizes, padded widths and ragged lengths."""

from types import SimpleNamespace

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
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits_v2 import (
    fp8_paged_mqa_logits,
)


def _pack(keys, layout):
    """Feature-major pages: field f of record r at row-word f * page_size + r."""
    values, scales, _ = quantize_index_rows(keys)
    bits = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
    bits = bits.astype(np.uint32).reshape(-1, 32, 4)
    words = bits[..., 0] | bits[..., 1] << 8 | bits[..., 2] << 16 | bits[..., 3] << 24
    fields = np.concatenate(
        (words.view(np.int32), np.asarray(scales).view(np.int32)[:, None]), axis=1
    )
    size, records = layout.page_size, np.arange(len(keys))
    words_at = (records // size * layout.page_stride * 128)[:, None]
    words_at = (
        words_at + np.arange(PAGE_ROWS)[None, :] * size + (records % size)[:, None]
    )
    pool = np.zeros(layout.pages * layout.page_stride * 128, np.int32)
    pool[words_at] = fields
    dequantized = values.astype(jnp.float32) * scales[:, None]
    return pool.reshape(-1, 128), dequantized


def _require_tpu_v7():
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 7:
        pytest.skip("Packed FP8 scoring requires TPU v7")


@pytest.mark.parametrize("query_size", [6, 8])
def test_non_v7_raises_not_implemented(monkeypatch, query_size):
    """Non-v7 TPU targets fail fast with NotImplementedError."""
    v6e = SimpleNamespace(generation=6, mxu_column_size=256, num_sublanes=8)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v6e)
    max_model_len, page_size = 2048, 256
    layout = PackedFP8Layout(max_model_len // page_size, page_size=page_size)
    with pytest.raises(NotImplementedError, match="requires TPU v7"):
        fp8_paged_mqa_logits(
            jnp.zeros((query_size, 32, 128), jnp.float8_e4m3fn),
            jnp.zeros((layout.pages * layout.page_stride, 128), jnp.int32),
            jnp.ones((query_size, 32), jnp.float32),
            jnp.full((query_size,), 512, jnp.int32),
            jnp.zeros((1, max_model_len // page_size), jnp.int32),
            query_start_loc=jnp.array([0, query_size], jnp.int32),
            max_model_len=max_model_len,
            query_size=query_size,
            cache_layout=layout,
        )


@pytest.mark.parametrize(
    "page_size,max_model_len",
    [(128, 8192), (128, 50000), (128, 98816), (256, 8192), (256, 98816)],
)
def test_paged_mqa_logits_matches_reference(page_size, max_model_len):
    _require_tpu_v7()
    rng = np.random.default_rng(7)
    counts = np.array([6, 5, 6])  # A ragged request leaves a partial query tile.
    # Near-full, empty-to-short, and mid-width histories; one invalid page.
    bases = np.array([max_model_len - 5, 0, max_model_len // 2 - 3])
    lengths = np.concatenate([b + np.arange(c) for b, c in zip(bases, counts)])
    owners = np.repeat(np.arange(len(counts)), counts)
    per_request = -(-max_model_len // page_size)
    layout = PackedFP8Layout(len(counts) * per_request, page_size=page_size)
    table = rng.permutation(layout.pages).reshape(len(counts), per_request)
    table[2, 1] = -1
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, layout)
    split = int(layout.pages * 0.6) * layout.page_stride
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)

    result = fp8_paged_mqa_logits(
        q,
        (jnp.asarray(pool[:split]), jnp.asarray(pool[split:])),
        weights,
        jnp.asarray(lengths, jnp.int32),
        jnp.asarray(table, jnp.int32),
        query_start_loc=jnp.asarray(
            np.concatenate(([0], np.cumsum(counts))), jnp.int32
        ),
        max_model_len=max_model_len,
        q_scale=jnp.ones_like(weights),
        query_size=6,
        cache_layout=layout,
    )
    scores = np.asarray(result)

    position = np.arange(max_model_len)
    for request in range(len(counts)):
        rows = owners == request
        pages = table[request][position // page_size]
        logical = dequantized[np.maximum(pages, 0) * page_size + position % page_size]
        logits = jnp.einsum(
            "qhd,kd->qhk",
            q[rows].astype(jnp.float32),
            logical,
            precision=jax.lax.Precision.HIGHEST,
        )
        expected = np.asarray(
            (jnp.maximum(logits, 0) * weights[rows][..., None]).sum(1)
        )
        visible = (position[None] < lengths[rows][:, None]) & (pages >= 0)[None]
        actual = scores[rows]
        np.testing.assert_array_equal(np.isneginf(actual), ~visible)
        np.testing.assert_allclose(
            actual[visible], expected[visible], rtol=2e-2, atol=2e-2 * expected.max()
        )


def _calc_diff(x, y):
    """DeepGEMM's `calc_diff`: one minus the cosine-style similarity."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    return 1 - 2 * (x * y).sum() / (x * x + y * y).sum()


# Mirrors vLLM tests/kernels/attention/test_deepgemm_attention.py
# `test_deepgemm_fp8_fp4_paged_mqa_logits`: BF16 references (unquantized q and
# K, signed weights), causal speculative rows and calc_diff < 1e-3.
@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("batch_size,next_n", [(4, 1), (2, 2), (2, 4)])
def test_paged_mqa_logits_matches_vllm_reference(batch_size, next_n, page_size):
    _require_tpu_v7()
    rng = np.random.default_rng(0)
    max_model_len, avg_kv, heads = 4096, 2048, 32
    layout = PackedFP8Layout(max_model_len * 2 * 64 // page_size, page_size=page_size)
    q = rng.normal(size=(batch_size * next_n, heads, 128)).astype(np.float32)
    kv = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    weights = rng.normal(size=(batch_size * next_n, heads)).astype(np.float32)
    context_lens = rng.integers(int(0.8 * avg_kv), int(1.2 * avg_kv), batch_size)
    per_request = max_model_len // page_size
    table = np.zeros((batch_size, per_request), np.int32)
    pool_ids = iter(rng.permutation(layout.pages))
    for i, length in enumerate(context_lens):
        for j in range(-(-length // page_size)):
            table[i, j] = next(pool_ids)
    # Row j of a request sees context_len - next_n + j + 1 keys.
    lengths = (context_lens[:, None] - next_n + 1 + np.arange(next_n)).reshape(-1)
    pool, _ = _pack(kv, layout)

    logits = fp8_paged_mqa_logits(
        jnp.asarray(q, jnp.bfloat16).astype(jnp.float8_e4m3fn),
        jnp.asarray(pool),
        jnp.asarray(weights),
        jnp.asarray(lengths, jnp.int32),
        jnp.asarray(table),
        query_start_loc=jnp.arange(batch_size + 1, dtype=jnp.int32) * next_n,
        max_model_len=max_model_len,
        q_scale=jnp.ones_like(weights),
        query_size=next_n,
        cache_layout=layout,
    )

    position = np.arange(max_model_len)
    keys = np.asarray(kv, np.float32)
    ref = np.zeros((batch_size * next_n, max_model_len), np.float32)
    for i in range(batch_size):
        rows = slice(i * next_n, (i + 1) * next_n)
        k = keys[table[i][position // page_size] * page_size + position % page_size]
        score = np.einsum(
            "qhd,kd->qhk", np.asarray(jnp.asarray(q[rows], jnp.bfloat16), np.float32), k
        )
        ref[rows] = (np.maximum(score, 0) * weights[rows][..., None]).sum(1)
    visible = position[None] < lengths[:, None]
    logits = np.asarray(logits)
    np.testing.assert_array_equal(np.isneginf(logits), ~visible)
    diff = _calc_diff(np.where(visible, logits, 0), np.where(visible, ref, 0))
    assert diff < 1e-3, f"{diff=}"


@pytest.mark.parametrize("weight_sign", [1, -1])
@pytest.mark.parametrize(
    "page_size,max_model_len", [(256, 98816), (256, 262144), (128, 262144)]
)
def test_block_maxima_match_scores(weight_sign, page_size, max_model_len):
    _require_tpu_v7()
    rng = np.random.default_rng(7)
    block = 8
    # At width 262144 the K tile is 65536. Request 0 splits in tile 1
    # while prefetching another full tile from request 1. Request 2 splits
    # while prefetching the short tile from request 4 (two tiles ahead).
    # Request 5 has the same split shape but a hole before its clean window.
    # Width 98816 also checks the generic scorer with the same ragged batch.
    counts = np.array([6, 6, 6, 6, 4, 6])
    split_base = 49152 + 700
    bases = np.array([98300, max_model_len // 2 + 3, split_base, 1000, 0, split_base])
    lengths = np.concatenate([b + 5 * np.arange(c) for b, c in zip(bases, counts)])
    per_request = max_model_len // page_size
    layout = PackedFP8Layout(per_request + 1, page_size=page_size)
    table = np.stack([rng.permutation(per_request) for _ in counts])
    table[1, per_request // 2 - 1] = -1
    table[5, 32] = -1
    # Reserve a private page for request 2. Its tail spans three 256-key
    # fragments, so an unmasked NaN in the last can poison a visible partner.
    last = bases[2] + 5 * (counts[2] - 1)
    page = per_request
    table[2, last // page_size] = page
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, _ = _pack(keys, layout)
    key_fields = pool.reshape(layout.pages, PAGE_ROWS, page_size)[page, :-1]
    key_fields[:, last % page_size :] = 0x7F7F7F7F
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    # Negative weights give negative and signed-zero scores.
    weights = jnp.asarray(
        weight_sign * rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32
    )

    def run(block_maxima, *, visible_only):
        return fp8_paged_mqa_logits(
            q,
            jnp.asarray(pool),
            weights,
            jnp.asarray(lengths, jnp.int32),
            jnp.asarray(table, jnp.int32),
            query_start_loc=jnp.asarray(
                np.concatenate(([0], np.cumsum(counts))), jnp.int32
            ),
            max_model_len=max_model_len,
            q_scale=jnp.ones_like(weights),
            query_size=6,
            cache_layout=layout,
            block_maxima=block_maxima,
            visible_only=visible_only,
        )

    plain = np.asarray(run(0, visible_only=False))
    trimmed = np.asarray(run(0, visible_only=True))
    scores, maxima = (np.asarray(x) for x in run(block, visible_only=True))
    assert maxima.shape == (tokens, max_model_len // block)
    for row, length in enumerate(lengths):
        np.testing.assert_array_equal(trimmed[row, :length], plain[row, :length])
        blocks = -(-length // block)
        # Scores are unchanged; maxima cover every block a reader may load.
        np.testing.assert_array_equal(
            scores[row, : blocks * block], plain[row, : blocks * block]
        )
        expected = scores[row, : blocks * block].reshape(blocks, block).max(-1)
        np.testing.assert_array_equal(maxima[row, :blocks], expected)


@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("query_size", [6, 8])
def test_snap_tail_masked_windows_match_reference(page_size, query_size):
    """Exercise snapped and coarse+fine windows with holes, skew, and NaN tails."""
    _require_tpu_v7()
    rng = np.random.default_rng(13)
    max_model_len = 65536
    block = 8
    # Unaligned lengths hitting fine-only (4/16/32), snapped coarse (64/128/192/256),
    # all 6 coarse+fine pairs ({64,128,192} x {4,16}), a hole, a seam NaN, and skew.
    bases = [
        512,
        4000,
        8000,
        12000,
        16385,
        18000,
        24000,
        32769,
        35000,
        40000,
        49153,
        52000,
        65000,
        48000,
    ]
    counts = np.full(len(bases), query_size, dtype=np.int32)
    l_rows = []
    for idx, base in enumerate(bases):
        if idx == len(bases) - 1:
            # Skewed query tile: short + long rows together.
            row_l = [100, 1500, 8000, 16000, 32000, 48000, 49400, 65000][:query_size]
        else:
            row_l = [min(base + j * 3, max_model_len) for j in range(query_size)]
        l_rows.extend(row_l)
    lengths = np.asarray(l_rows, dtype=np.int32)
    per_request = max_model_len // page_size
    layout = PackedFP8Layout(per_request + 1, page_size=page_size)
    table = np.stack([rng.permutation(per_request) for _ in bases]).astype(np.int32)
    table[10, 20] = -1  # Hole in coarse 192 + fine 4 window.
    # Poison unused keys right after the coarse-128 -> fine-4 seam with FP8 NaN.
    live_seam = bases[7] + 3 * (query_size - 1)
    private_page = per_request
    table[7, live_seam // page_size] = private_page
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, layout)
    key_fields = pool.reshape(layout.pages, PAGE_ROWS, page_size)[private_page, :-1]
    key_fields[:, live_seam % page_size :] = 0x7F7F7F7F
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    qsl = jnp.asarray(np.concatenate(([0], np.cumsum(counts))), jnp.int32)

    plain = np.asarray(
        fp8_paged_mqa_logits(
            q,
            jnp.asarray(pool),
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=qsl,
            max_model_len=max_model_len,
            query_size=query_size,
            cache_layout=layout,
            block_maxima=0,
            visible_only=False,
        )
    )
    scores, maxima = (
        np.asarray(x)
        for x in fp8_paged_mqa_logits(
            q,
            jnp.asarray(pool),
            weights,
            jnp.asarray(lengths),
            jnp.asarray(table),
            query_start_loc=qsl,
            max_model_len=max_model_len,
            query_size=query_size,
            cache_layout=layout,
            block_maxima=block,
            visible_only=True,
        )
    )
    position = np.arange(max_model_len)
    for req in range(len(bases)):
        rows = slice(req * query_size, (req + 1) * query_size)
        pages = table[req][position // page_size]
        visible = (position[None] < lengths[rows][:, None]) & (pages >= 0)[None]
        np.testing.assert_array_equal(np.isneginf(plain[rows]), ~visible)
        assert not np.isnan(plain[rows][visible]).any()
        if req in (1, 4, 7, 8, 11):
            # Spot-check fine-16 (4K) and coarse+fine boundaries (64+4, 128+4 w/ NaN,
            # 128+16, 192+16) against the FP32 reference.
            end_k = int(lengths[rows].max())
            pos_k = np.arange(end_k)
            pg = table[req][pos_k // page_size]
            logical = dequantized[pg * page_size + pos_k % page_size]
            logits = jnp.einsum(
                "qhd,kd->qhk",
                q[rows].astype(jnp.float32),
                logical,
                precision=jax.lax.Precision.HIGHEST,
            )
            expected = np.asarray(
                (jnp.maximum(logits, 0) * weights[rows][..., None]).sum(1)
            )
            vis_k = pos_k[None] < lengths[rows][:, None]
            np.testing.assert_allclose(
                plain[rows, :end_k][vis_k],
                expected[vis_k],
                rtol=2e-2,
                atol=2e-2 * expected.max(),
            )
        for r in range(req * query_size, (req + 1) * query_size):
            lv = int(lengths[r])
            blocks = -(-lv // block)
            np.testing.assert_array_equal(
                scores[r, : blocks * block], plain[r, : blocks * block]
            )
            expected_max = scores[r, : blocks * block].reshape(blocks, block).max(-1)
            np.testing.assert_array_equal(maxima[r, :blocks], expected_max)


@pytest.mark.parametrize("query_size", [6, 8])
def test_resident_single_tile_key_reuse_matches_reference(query_size):
    """Auto-detected resident 1-tile key reuse handles causal & non-monotonic groups."""
    _require_tpu_v7()
    rng = np.random.default_rng(29)
    page_size, max_model_len, block = 256, 16384, 8
    per_request = max_model_len // page_size
    # 2 requests with 4 query groups each -> multi-group resident single-tile
    # key reuse exercising fine <-> coarse transitions without dummy prefetches.
    groups_per_req = 4
    counts = np.full(2, groups_per_req * query_size, dtype=np.int32)
    # Req 0: monotonic causal prefill crossing page & coarse thresholds;
    # Req 1: non-monotonic lengths + invalid page hole + partial-page NaN tail.
    req0_lens = np.concatenate(
        [
            300 + np.arange(query_size),
            600 + np.arange(query_size),
            12000 + np.arange(query_size),
            15000 + np.arange(query_size),
        ]
    )
    req1_lens = np.concatenate(
        [
            10000 + np.arange(query_size),
            300 + np.arange(query_size),
            4200 + np.arange(query_size),
            14000 + np.arange(query_size),
        ]
    )
    lengths = np.concatenate([req0_lens, req1_lens]).astype(np.int32)
    layout = PackedFP8Layout(per_request + 1, page_size=page_size)
    table = np.stack([rng.permutation(per_request) for _ in range(2)]).astype(np.int32)
    table[1, 5] = -1
    live_end = int(req1_lens.max())
    private_page = per_request
    table[1, live_end // page_size] = private_page
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, layout)
    key_fields = pool.reshape(layout.pages, PAGE_ROWS, page_size)[private_page, :-1]
    key_fields[:, live_end % page_size :] = 0x7F7F7F7F
    tokens = len(lengths)
    q = jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32)
    # Pad block_table to max_num_seqs=16 (> tokens // query_size) to verify
    # runtime multi-group resident detection under vLLM request-slot padding.
    padded_reqs = 16
    padded_table = np.pad(table, ((0, padded_reqs - len(table)), (0, 0)))
    padded_counts = np.pad(counts, (0, padded_reqs - len(counts)))
    qsl = jnp.asarray(np.concatenate(([0], np.cumsum(padded_counts))), jnp.int32)

    out = np.asarray(
        fp8_paged_mqa_logits(
            q,
            jnp.asarray(pool),
            weights,
            jnp.asarray(lengths),
            jnp.asarray(padded_table),
            query_start_loc=qsl,
            max_model_len=max_model_len,
            query_size=query_size,
            cache_layout=layout,
            block_maxima=0,
            visible_only=False,
        )
    )
    scores_bm, maxima_bm = (
        np.asarray(x)
        for x in fp8_paged_mqa_logits(
            q,
            jnp.asarray(pool),
            weights,
            jnp.asarray(lengths),
            jnp.asarray(padded_table),
            query_start_loc=qsl,
            max_model_len=max_model_len,
            query_size=query_size,
            cache_layout=layout,
            block_maxima=block,
            visible_only=True,
        )
    )
    position = np.arange(max_model_len)
    for req in range(2):
        rows = slice(req * counts[0], (req + 1) * counts[0])
        pages = table[req][position // page_size]
        visible = (position[None] < lengths[rows][:, None]) & (pages >= 0)[None]
        np.testing.assert_array_equal(np.isneginf(out[rows]), ~visible)
        assert not np.isnan(out[rows][visible]).any()
        logical = dequantized[np.maximum(pages, 0) * page_size + position % page_size]
        logits = jnp.einsum(
            "qhd,kd->qhk",
            q[rows].astype(jnp.float32),
            logical,
            precision=jax.lax.Precision.HIGHEST,
        )
        expected = np.asarray(
            (jnp.maximum(logits, 0) * weights[rows][..., None]).sum(1)
        )
        np.testing.assert_allclose(
            out[rows][visible],
            expected[visible],
            rtol=2e-2,
            atol=2e-2 * expected.max(),
        )
        for r in range(req * counts[0], (req + 1) * counts[0]):
            blocks = -(-int(lengths[r]) // block)
            np.testing.assert_array_equal(
                scores_bm[r, : blocks * block], out[r, : blocks * block]
            )
            expected_max = scores_bm[r, : blocks * block].reshape(blocks, block).max(-1)
            np.testing.assert_array_equal(maxima_bm[r, :blocks], expected_max)
