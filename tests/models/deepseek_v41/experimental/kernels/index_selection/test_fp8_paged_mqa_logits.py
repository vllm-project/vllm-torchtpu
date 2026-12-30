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
"""Paged FP8 MQA logits across page sizes, padded widths and ragged lengths."""

import inspect
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8 import (
    cache,
    candidates,
    dense_logits_v2,
    prepare,
    sparse_logits,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.cache import (  # noqa: E501
    PAGE_RECORDS,
    PAGE_ROWS,
    PackedFP8Layout,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.fp8.tuned import (  # noqa: E501
    indexer_query_rows,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.index_selection.selection import (  # noqa: E501
    even_untiled_rows,
)

from .fp8_test_utils import pack_fp8_keys as _pack

_detect_resident = dense_logits_v2._detect_resident
fp8_paged_mqa_logits = dense_logits_v2.fp8_paged_mqa_logits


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


def test_supports_sorted_fp8_rejects_non_v7_tpu(monkeypatch):
    """Sorted FP8 preparation is admitted only on measured TPU v7 buckets."""
    from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
        decode_preparation,
    )

    warnings: list[str] = []

    class _FakeLogger:
        def warning_once(self, msg, *args):
            warnings.append(msg % args)

    banks = (
        jnp.zeros((66, 128), jnp.int32),
        jnp.zeros((66, 128), jnp.int32),
    )
    records = jnp.arange(128, dtype=jnp.int32)
    keys = jnp.zeros((128, 128), jnp.bfloat16)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(decode_preparation, "logger", _FakeLogger())
    monkeypatch.setattr(decode_preparation, "get_tpu_version", lambda: 6)
    assert not cache.supports_sorted_fp8(banks, records, keys, 256)
    assert len(warnings) == 1
    assert "v7" in warnings[0]
    monkeypatch.setattr(decode_preparation, "get_tpu_version", lambda: 7)
    assert cache.supports_sorted_fp8(banks, records, keys, 256)


def test_prepare_sorted_fp8_gathers_only_packed_fields(monkeypatch):
    """prepare_sorted_fp8 takes (keys, order, scales) and returns only 33 fields."""
    assert list(inspect.signature(prepare.prepare_sorted_fp8).parameters) == [
        "keys",
        "order",
        "scales",
    ]
    # _tiled_gather permutes all 33 packed fields across multiple 128-lane tiles.
    rng = np.random.default_rng(41)
    packed = jnp.asarray(rng.integers(-1000, 1000, (PAGE_ROWS, 256)), jnp.int32)
    order = jnp.asarray(rng.permutation(256), jnp.int32)
    np.testing.assert_array_equal(
        prepare._tiled_gather(packed, order), packed[:, order]
    )

    # write_fp8_records passes (keys, order, scales) to prepare_sorted_fp8 and
    # forwards _plan_page_runs's sorted_columns to _write_sorted_packed_pages.
    layout = PackedFP8Layout(4, page_size=128)
    banks = (
        jnp.zeros((2 * PAGE_ROWS, 128), jnp.int32),
        jnp.zeros((2 * PAGE_ROWS, 128), jnp.int32),
    )
    records = jnp.asarray(rng.choice(4 * 128, 128, replace=False), jnp.int32)
    keys = jnp.asarray(rng.standard_normal((128, 128)), jnp.bfloat16)

    seen_prepare: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    seen_writer: list[tuple[np.ndarray, tuple[int, ...]]] = []

    def fake_prepare(k, ord_, sc):
        seen_prepare.append((k.shape, ord_.shape, sc.shape))
        return jnp.zeros((PAGE_ROWS, 128), jnp.int32)

    def fake_writer(b, base_ids, page_runs, run_starts, cols, vals, **kw):
        seen_writer.append((np.asarray(cols), vals.shape))
        return b

    monkeypatch.setattr(cache, "supports_sorted_fp8", lambda *a, **kw: True)
    monkeypatch.setattr(cache, "prepare_sorted_fp8", fake_prepare)
    monkeypatch.setattr(cache, "_write_sorted_packed_pages", fake_writer)

    out = cache.write_fp8_records(banks, records, keys, layout)
    assert out is banks
    assert seen_prepare == [((128, 128), (128,), (128,))]
    bases, columns, valid = cache._record_addresses(records, layout)
    _, _, _, _, expected_cols = cache._plan_page_runs(
        banks, jnp.where(valid, bases, -1), columns, layout.page_rows
    )
    assert len(seen_writer) == 1
    np.testing.assert_array_equal(seen_writer[0][0], np.asarray(expected_cols))
    assert seen_writer[0][1] == (PAGE_ROWS, 128)


@pytest.mark.parametrize("page_size", [128, 256])
def test_native_write_and_read_fp8_records_round_trip(page_size):
    """CPU write/read handles two banks, invalid slots, and 128/256 pages."""
    rng = np.random.default_rng(19 + page_size)
    pages = 6
    layout = PackedFP8Layout(pages, page_size=page_size)
    size = pages * page_size
    original = jnp.asarray(rng.standard_normal((size, 128)), jnp.bfloat16)
    pool, _ = _pack(original, layout)
    banks = tuple(jnp.split(jnp.asarray(pool), 2))
    valid_slots = rng.choice(size, size=10, replace=False).astype(np.int32)
    records = jnp.asarray(np.concatenate(([-1, size], valid_slots)), jnp.int32)
    keys = jnp.asarray(rng.standard_normal((records.size, 128)), jnp.bfloat16)
    actual = cache._write_fp8_records_native(banks, records, keys, layout)
    updated = original.at[records[2:]].set(keys[2:])
    expected, dequantized = _pack(updated, layout)
    np.testing.assert_array_equal(jnp.concatenate(actual), expected)
    read = cache.read_fp8_records(actual, records, layout)
    np.testing.assert_array_equal(read[:2], 0)
    np.testing.assert_array_equal(
        read[2:], dequantized[records[2:]].astype(jnp.bfloat16)
    )


def test_native_write_and_read_fp8_records_high_row_offset():
    """Global row base >= 2**24 avoids int32 base * PAGE_RECORDS overflow."""
    rng = np.random.default_rng(23)
    page_offset = 1 << 24
    layout = PackedFP8Layout(1, page_offset=page_offset, page_size=128)
    records = jnp.asarray([-1, 128, 0, 17, 127], jnp.int32)
    keys = jnp.asarray(rng.standard_normal((records.size, 128)), jnp.bfloat16)
    bank1_init = jnp.zeros((PAGE_ROWS, PAGE_RECORDS), jnp.int32)

    @jax.jit
    def run(bank1, recs, k):
        bank0 = jnp.broadcast_to(jnp.int32(0), (page_offset, PAGE_RECORDS))
        updated = cache._write_fp8_records_native((bank0, bank1), recs, k, layout)
        # Reuse the broadcast zero bank0 for read so XLA eliminates the 8 GiB
        # bank0 without materializing the dead scatter on bank0.
        decoded = cache.read_fp8_records((bank0, updated[1]), recs, layout)
        return updated[1], decoded

    actual_bank1, actual_read = run(bank1_init, records, keys)
    ref_layout = PackedFP8Layout(1, page_offset=0, page_size=128)
    (ref_bank,) = cache._write_fp8_records_native(
        (bank1_init,), records, keys, ref_layout
    )
    ref_read = cache.read_fp8_records((ref_bank,), records, ref_layout)
    np.testing.assert_array_equal(actual_bank1, ref_bank)
    np.testing.assert_array_equal(actual_read, ref_read)
    np.testing.assert_array_equal(actual_read[:2], 0)
    assert np.any(np.asarray(actual_read[2:], np.float32) != 0)


@pytest.mark.parametrize(
    "qsl,lengths,q_tile,expected",
    [
        ([0, 24, 48] + [48] * 14, [1024] * 48, 6, True),  # padded multi-group prefill
        ([0, 1, 2, 3, 4, 5, 48], [512] * 5 + [0] * 43, 6, False),  # trailing pad slot
        ([0, 1, 16], [512, 512] + [0] * 14, 6, False),  # decode req + trailing pad
        ([0, 32], [0] * 16 + [4096] * 8 + [0] * 8, 8, True),  # skip_short + pad
        ([0, 6, 12, 18, 24], [1024] * 24, 6, False),  # single-group decode
    ],
)
def test_detect_resident(qsl, lengths, q_tile, expected):
    got = _detect_resident(
        jnp.asarray(qsl, jnp.int32),
        jnp.asarray(lengths, jnp.int32),
        0,
        len(lengths),
        q_tile,
    )
    assert bool(got) is expected


def test_resident_detection_uses_only_the_requested_range():
    offsets = jnp.array([0, 12, 24], jnp.int32)
    lengths = jnp.ones(24, jnp.int32)
    assert not bool(_detect_resident(offsets, lengths, 6, 18, 6))
    assert bool(_detect_resident(offsets, lengths, 5, 18, 6))
    # num_reqs bounds the request scan, and min_active_len skips short rows.
    assert not bool(_detect_resident(offsets, lengths, 0, 24, 6, num_reqs=0))
    assert not bool(_detect_resident(offsets, lengths, 0, 24, 6, min_active_len=1))


def test_tiling_helpers(monkeypatch):
    for args, expected in (
        ((3072, 2675, 32), 1536),
        ((2048, 256, 32), 256),
        ((288, 256, 48), 144),
        ((96, 96, 96), None),
        ((100, 64, 32), None),
    ):
        assert even_untiled_rows(*args) == expected

    info = SimpleNamespace(sparse_core=SimpleNamespace(num_cores=2, num_subcores=16))
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    for tokens, expected in (
        (48, 24),
        (96, 48),
        (192, 96),
        (64, 32),
        (128, 64),
        (160, 32),
        (256, 64),
        (7, 7),
    ):
        assert indexer_query_rows(tokens, 6) == expected


@pytest.mark.parametrize(
    "page_size,max_model_len,query_size",
    [(128, 98816, 6), (256, 98816, 8)],
)
@pytest.mark.tpu_test
def test_paged_mqa_logits_matches_reference(page_size, max_model_len, query_size):
    _require_tpu_v7()
    rng = np.random.default_rng(7)
    # A ragged request leaves a partial query tile and unaligned subsequent starts.
    counts = np.array([query_size, query_size - 1, query_size])
    # Near-full, empty-to-short, and mid-width histories; one invalid page.
    bases = np.array([max_model_len - query_size + 1, 0, max_model_len // 2 - 3])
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

    def score(start, count):
        return fp8_paged_mqa_logits(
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
            query_size=query_size,
            cache_layout=layout,
            query_start=start,
            query_count=count,
        )

    scores = np.asarray(score(0, tokens))
    # Both ends are inside requests, with a full ragged request between.
    sub = np.asarray(score(jnp.int32(2), tokens - 4))
    np.testing.assert_allclose(sub, scores[2:-2], atol=2e-2, rtol=2e-2)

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
@pytest.mark.parametrize("batch_size,next_n,page_size", [(4, 1, 128), (2, 4, 256)])
@pytest.mark.tpu_test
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


@pytest.mark.parametrize(
    "weight_sign,page_size,max_model_len",
    [(-1, 128, 262144), (1, 256, 262144)],
)
@pytest.mark.tpu_test
def test_visible_only_matches_plain_scores(weight_sign, page_size, max_model_len):
    _require_tpu_v7()
    rng = np.random.default_rng(7)
    # At width 262144 the K tile is 65536. Request 0 splits in tile 1
    # while prefetching another full tile from request 1. Request 2 splits
    # while prefetching the short tile from request 4 (two tiles ahead).
    # Request 5 has the same split shape but a hole before its clean window.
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

    def run(*, visible_only):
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
            visible_only=visible_only,
        )

    plain = np.asarray(run(visible_only=False))
    trimmed = np.asarray(run(visible_only=True))
    starts = np.concatenate(([0], np.cumsum(counts)))
    position = np.arange(max_model_len)
    for req in range(len(counts)):
        pages = table[req][position // page_size]
        for row in range(int(starts[req]), int(starts[req + 1])):
            length = int(lengths[row])
            visible = (position < length) & (pages >= 0)
            assert not np.isnan(plain[row, visible]).any()
            np.testing.assert_array_equal(np.isneginf(plain[row]), ~visible)
            np.testing.assert_array_equal(trimmed[row, :length], plain[row, :length])


def _assert_scores_match_reference(
    q,
    pool,
    dequantized,
    weights,
    lengths,
    table,
    counts,
    layout,
    max_model_len,
    query_size,
    *,
    padded_reqs=0,
):
    pad_n = max(0, padded_reqs - len(table))
    call_table = np.pad(table, ((0, pad_n), (0, 0))) if pad_n else table
    call_counts = np.pad(counts, (0, pad_n)) if pad_n else counts
    qsl = jnp.asarray(np.concatenate(([0], np.cumsum(call_counts))), jnp.int32)
    args = (
        q,
        jnp.asarray(pool),
        weights,
        jnp.asarray(lengths),
        jnp.asarray(call_table),
    )
    kw = dict(
        query_start_loc=qsl,
        max_model_len=max_model_len,
        query_size=query_size,
        cache_layout=layout,
    )
    plain = np.asarray(fp8_paged_mqa_logits(*args, visible_only=False, **kw))
    trimmed = np.asarray(fp8_paged_mqa_logits(*args, visible_only=True, **kw))
    page_size = layout.page_size
    position = np.arange(max_model_len)
    starts = np.concatenate(([0], np.cumsum(counts)))
    for req in range(len(counts)):
        r0, r1 = int(starts[req]), int(starts[req + 1])
        rows = slice(r0, r1)
        pages = table[req][position // page_size]
        visible = (position[None] < lengths[rows][:, None]) & (pages >= 0)[None]
        np.testing.assert_array_equal(np.isneginf(plain[rows]), ~visible)
        assert not np.isnan(plain[rows][visible]).any()
        end_k = int(lengths[rows].max())
        pos_k = np.arange(end_k)
        pg = table[req][pos_k // page_size]
        logical = dequantized[np.maximum(pg, 0) * page_size + pos_k % page_size]
        logits = jnp.einsum(
            "qhd,kd->qhk",
            q[rows].astype(jnp.float32),
            logical,
            precision=jax.lax.Precision.HIGHEST,
        )
        expected = np.asarray(
            (jnp.maximum(logits, 0) * weights[rows][..., None]).sum(1)
        )
        vis_k = (pos_k[None] < lengths[rows][:, None]) & (pg >= 0)[None]
        np.testing.assert_allclose(
            plain[rows, :end_k][vis_k],
            expected[vis_k],
            rtol=2e-2,
            atol=2e-2 * expected.max(),
        )
        for r in range(r0, r1):
            length = int(lengths[r])
            np.testing.assert_array_equal(trimmed[r, :length], plain[r, :length])


@pytest.mark.parametrize("page_size,query_size", [(128, 6), (256, 8)])
@pytest.mark.tpu_test
def test_snap_tail_masked_windows_match_reference(page_size, query_size):
    """Exercise snapped and coarse+fine windows with holes, skew, and NaN tails."""
    _require_tpu_v7()
    rng, max_model_len = np.random.default_rng(13), 65536
    # Fine-only (4/16/32), snapped coarse (64/128/192/256), all 6 coarse+fine pairs,
    # a hole (req 10), a seam NaN (req 7), and a skewed tile (last req).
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
    skew = [100, 1500, 8000, 16000, 32000, 48000, 49400, 65000][:query_size]
    lengths = np.asarray(
        [
            x
            for idx, b in enumerate(bases)
            for x in (
                skew
                if idx == len(bases) - 1
                else [min(b + j * 3, max_model_len) for j in range(query_size)]
            )
        ],
        dtype=np.int32,
    )
    per_request = max_model_len // page_size
    layout = PackedFP8Layout(per_request + 1, page_size=page_size)
    table = np.stack([rng.permutation(per_request) for _ in bases]).astype(np.int32)
    table[10, 20] = -1
    live_seam = bases[7] + 3 * (query_size - 1)
    table[7, live_seam // page_size] = per_request
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, layout)
    pool.reshape(layout.pages, PAGE_ROWS, page_size)[
        per_request, :-1, live_seam % page_size :
    ] = 0x7F7F7F7F
    q = jnp.asarray(rng.normal(size=(len(lengths), 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (len(lengths), 32)), jnp.float32)
    _assert_scores_match_reference(
        q,
        pool,
        dequantized,
        weights,
        lengths,
        table,
        counts,
        layout,
        max_model_len,
        query_size,
    )


@pytest.mark.parametrize("query_size", [6, 8])
@pytest.mark.tpu_test
def test_resident_single_tile_key_reuse_matches_reference(query_size):
    """Auto-detected resident 1-tile key reuse handles causal & non-monotonic groups."""
    _require_tpu_v7()
    rng, page_size, max_model_len = np.random.default_rng(29), 256, 16384
    per_request = max_model_len // page_size
    counts = np.full(2, 4 * query_size, dtype=np.int32)
    # Req 0: causal prefill; Req 1: non-monotonic + hole + NaN tail.
    lengths = np.concatenate(
        [
            b + np.arange(query_size)
            for b in (300, 600, 12000, 15000, 10000, 300, 4200, 14000)
        ]
    ).astype(np.int32)
    layout = PackedFP8Layout(per_request + 1, page_size=page_size)
    table = np.stack([rng.permutation(per_request) for _ in range(2)]).astype(np.int32)
    table[1, 5] = -1
    live_end = int(lengths[4 * query_size :].max())
    table[1, live_end // page_size] = per_request
    keys = jnp.asarray(rng.normal(size=(layout.pages * page_size, 128)), jnp.bfloat16)
    pool, dequantized = _pack(keys, layout)
    pool.reshape(layout.pages, PAGE_ROWS, page_size)[
        per_request, :-1, live_end % page_size :
    ] = 0x7F7F7F7F
    q = jnp.asarray(rng.normal(size=(len(lengths), 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (len(lengths), 32)), jnp.float32)
    _assert_scores_match_reference(
        q,
        pool,
        dequantized,
        weights,
        lengths,
        table,
        counts,
        layout,
        max_model_len,
        query_size,
        padded_reqs=16,
    )


@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.tpu_test
def test_fp8_writer_matches_native_and_packed_reference(page_size):
    _require_tpu_v7()
    rng = np.random.default_rng(753)
    layout = PackedFP8Layout(8, page_size=page_size)
    size = layout.pages * page_size
    # Shuffled, unique slots in both banks, two rejected records and a padded tile.
    slots = rng.choice(size, 288, replace=False).astype(np.int32)
    slots[:2] = [-1, size]
    records = jnp.asarray(slots)
    keys = jnp.asarray(rng.standard_normal((288, 128)), jnp.bfloat16)
    original = jnp.asarray(rng.standard_normal((size, 128)), jnp.bfloat16)
    pool, _ = _pack(original, layout)
    banks = tuple(jnp.split(jnp.asarray(pool), 2))
    assert cache.supports_sorted_fp8(banks, records, keys, page_size)
    actual = cache.write_fp8_records(banks, records, keys, layout)
    native = cache._write_fp8_records_native(banks, records, keys, layout)
    updated = original.at[records[2:]].set(keys[2:])
    expected, dequantized = _pack(updated, layout)
    np.testing.assert_array_equal(jnp.concatenate(actual), jnp.concatenate(native))
    np.testing.assert_array_equal(jnp.concatenate(actual), expected)
    read = cache.read_fp8_records(actual, records, layout)
    np.testing.assert_array_equal(read[:2], 0)
    np.testing.assert_array_equal(
        read[2:], dequantized[records[2:]].astype(jnp.bfloat16)
    )


@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("block", [8, 16])
@pytest.mark.tpu_test
def test_gathered_pair_logits_across_banks(page_size, block):
    _require_tpu_v7()
    # A-only, shared, B-only. The second window starts 1 block off a page
    # boundary. Its wide output reaches past the end of the packed union.
    per_query = 16384 // block
    width = 2 * per_query * block
    layout = PackedFP8Layout(width // page_size, page_size=page_size)
    rng = np.random.default_rng(88)
    table = rng.permutation(layout.pages).astype(np.int32)
    values = jnp.asarray(rng.uniform(0.25, 2, (width, 128)), jnp.bfloat16)
    pool, decoded = _pack(values, layout)
    banks = tuple(jnp.split(jnp.asarray(pool), 2))
    start = per_query - 15
    ids = jnp.arange(per_query, dtype=jnp.int32)
    keys, logical, offsets, valid, spans = candidates.prepare_candidate_keys(
        banks,
        jnp.asarray(table[None]),
        jnp.stack((ids, ids + start)),
        jnp.zeros(2, jnp.int32),
        (layout.pages, layout.page_stride, 0, page_size),
        block,
        width,
    )
    np.testing.assert_array_equal(valid, [True, True])
    np.testing.assert_array_equal(offsets, [0, 2, 2])
    np.testing.assert_array_equal(spans, [[0, start], [start, 15]])
    np.testing.assert_array_equal(logical, jnp.stack((ids, ids + start)))
    end = (start + per_query) * block
    tokens = np.arange(end)
    physical = table[tokens // page_size] * page_size + tokens % page_size
    packed = keys[: width // PAGE_RECORDS * PAGE_ROWS].reshape(
        -1, PAGE_ROWS, PAGE_RECORDS
    )
    fields = packed.transpose(0, 2, 1).reshape(width, PAGE_ROWS)
    src = (
        pool.reshape(-1, PAGE_ROWS, page_size)
        .transpose(0, 2, 1)
        .reshape(width, PAGE_ROWS)
    )
    np.testing.assert_array_equal(fields[:end], src[physical])
    lengths = jnp.array([per_query * block - 3, end - 5], jnp.int32)
    windows = sparse_logits.candidate_windows(logical, spans, lengths, block)
    np.testing.assert_array_equal(
        windows,
        [
            [0, start * block, start * block, per_query * block - 3],
            [start * block, per_query * block, per_query * block, end - 5],
        ],
    )
    # A single active feature and head make each score the decoded K value.
    q = jnp.zeros((2, 32, 128), jnp.float8_e4m3fn).at[:, 0, 0].set(1)
    scores = sparse_logits.fp8_gathered_mqa_logits(
        q,
        keys,
        jnp.ones((2, 32), jnp.float32),
        windows,
        query_start_loc=offsets,
        output_width=width,
    )
    expected = np.full((2, width), -np.inf, np.float32)
    for row, begin in enumerate([0, start * block]):
        visible = physical[begin : int(lengths[row])]
        expected[row, : len(visible)] = np.asarray(decoded[visible, 0])
    np.testing.assert_array_equal(scores, expected)


@pytest.mark.tpu_test
def test_gather_candidate_keys_multi_pair_prefetch_wraparound():
    """Exercise gather prefetch and write(future - buffers, wait=True) slot reuse."""
    _require_tpu_v7()
    block, page_size, num_pairs = 8, 128, 4
    per_query = 16384 // block
    width = 2 * per_query * block
    layout = PackedFP8Layout(width // page_size, page_size=page_size)
    rng = np.random.default_rng(101)
    tables = np.stack(
        [rng.permutation(layout.pages).astype(np.int32) for _ in range(num_pairs)]
    )
    values = jnp.asarray(rng.uniform(0.25, 2, (width, 128)), jnp.bfloat16)
    pool, _ = _pack(values, layout)
    banks = tuple(jnp.split(jnp.asarray(pool), 2))
    ids = jnp.arange(per_query, dtype=jnp.int32)
    starts = [per_query - 15 - 3 * pair for pair in range(num_pairs)]
    pair_candidates = jnp.stack([row for start in starts for row in (ids, ids + start)])
    requests = jnp.repeat(jnp.arange(num_pairs, dtype=jnp.int32), 2)
    # 4 live pairs * 4096 blocks / (32 * 64) = 8 active_steps > buffers = 4.
    keys, logical, offsets, valid, spans = candidates.prepare_candidate_keys(
        banks,
        jnp.asarray(tables),
        pair_candidates,
        requests,
        (layout.pages, layout.page_stride, 0, page_size),
        block,
        width,
    )
    np.testing.assert_array_equal(valid, np.ones(2 * num_pairs, dtype=bool))
    np.testing.assert_array_equal(
        offsets,
        [*range(0, 2 * num_pairs + 1, 2), *([2 * num_pairs] * num_pairs)],
    )
    np.testing.assert_array_equal(logical, pair_candidates)
    expected_spans = [
        span for start in starts for span in ([0, start], [start, per_query - start])
    ]
    np.testing.assert_array_equal(spans, expected_spans)
    src = (
        pool.reshape(-1, PAGE_ROWS, page_size)
        .transpose(0, 2, 1)
        .reshape(width, PAGE_ROWS)
    )
    rows_per_group = width // PAGE_RECORDS * PAGE_ROWS
    for pair, start in enumerate(starts):
        end = (start + per_query) * block
        tokens = np.arange(end)
        physical = tables[pair, tokens // page_size] * page_size + tokens % page_size
        packed = keys[pair * rows_per_group : (pair + 1) * rows_per_group].reshape(
            -1, PAGE_ROWS, PAGE_RECORDS
        )
        fields = packed.transpose(0, 2, 1).reshape(width, PAGE_ROWS)
        np.testing.assert_array_equal(fields[:end], src[physical])


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.tpu_test
def test_gathered_logits_signed_heads_and_split_windows(monkeypatch, resident):
    _require_tpu_v7()
    rng = np.random.default_rng(173)
    block, capacity = 8, 4096
    num_groups, num_queries = 7, 13
    layout = PackedFP8Layout(capacity // 128)
    keys = jnp.asarray(rng.normal(size=(num_groups, capacity, 128)), jnp.bfloat16)
    pool, decoded = _pack(
        keys.reshape(-1, 128), PackedFP8Layout(num_groups * layout.pages)
    )
    # Six live pairs and a singleton (7 groups > 4 prologue-prefetched groups,
    # exercising loop key prefetch and key_buffers wraparound). Row zero has a
    # gap before its shared segment: exclusive blocks 20..36 precede 0..14.
    logical = np.full((num_queries, 256), -1, np.int32)
    logical[0, :32] = [*range(20, 37), *range(15)]
    # Early pairs extend beyond token 1280 so later MXU fragments and the
    # weighted head reduction contribute to visible scores.
    logical[1, :215] = [*range(15), *range(37, 237)]
    logical[2, :204] = np.arange(204)
    logical[3, :212] = np.arange(8, 220)
    logical[4, :96] = np.arange(96)
    logical[5, :112] = np.arange(16, 128)
    logical[6, :64] = np.arange(64)
    logical[7, :80] = np.arange(12, 92)
    logical[8, :140] = np.arange(140)
    logical[9, :160] = np.arange(20, 180)
    logical[10, :180] = np.arange(180)
    logical[11, :190] = np.arange(10, 200)
    logical[12, :12] = np.arange(12)
    spans = np.array(
        [
            [0, 17],
            [17, 15],
            [0, 8],
            [8, 196],
            [0, 16],
            [16, 80],
            [0, 12],
            [12, 52],
            [0, 20],
            [20, 120],
            [0, 10],
            [10, 170],
            [0, 12],
        ],
        np.int32,
    )
    lengths = np.array(
        [285, 1891, 1629, 1757, 763, 1019, 507, 731, 1115, 1435, 1437, 1595, 91],
        np.int32,
    )
    windows = sparse_logits.candidate_windows(
        jnp.asarray(logical), jnp.asarray(spans), jnp.asarray(lengths), block
    )
    np.testing.assert_array_equal(windows[0], [0, 136, 125, 256])
    q = jnp.asarray(rng.normal(size=(num_queries, 32, 128)), jnp.float8_e4m3fn)
    weights = rng.uniform(-0.15, 0.15, (num_queries, 32)).astype(np.float32)
    query_start_loc = jnp.array([0, 2, 4, 6, 8, 10, 12, 13], jnp.int32)
    # The query residency decision is made at trace time.
    if not resident:
        monkeypatch.setattr(sparse_logits, "_RESIDENT_QUERY_BYTES", 0)
    assert (q.nbytes <= sparse_logits._RESIDENT_QUERY_BYTES) == resident
    scorer = sparse_logits.fp8_gathered_mqa_logits
    scorer.clear_cache()
    try:
        got = np.asarray(
            scorer(
                q,
                jnp.asarray(pool),
                jnp.asarray(weights),
                windows,
                query_start_loc=query_start_loc,
                output_width=2048,
            )
        )
        # Non-zero query_start and partial query_count starting and ending
        # mid-pair exercise src_start/dst_start in finish.
        sub = np.asarray(
            scorer(
                q,
                jnp.asarray(pool),
                jnp.asarray(weights),
                windows,
                query_start_loc=query_start_loc,
                output_width=2048,
                query_start=jnp.int32(1),
                query_count=4,
            )
        )
    finally:
        scorer.clear_cache()
    expected = np.full((num_queries, 2048), -np.inf, np.float32)
    dequant = np.asarray(decoded).reshape(num_groups, capacity, 128)
    for row, group in enumerate((0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6)):
        cols = np.arange(2048)
        ids = logical[row, cols // block]
        live = (ids >= 0) & (ids * block + cols % block < lengths[row])
        k = dequant[group, spans[row, 0] * block + cols[live]]
        dots = np.asarray(q[row], np.float32) @ k.T
        expected[row, live] = weights[row] @ np.maximum(dots, 0)
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(expected))
    np.testing.assert_allclose(got, expected, atol=0.08, rtol=0.02)
    np.testing.assert_array_equal(np.isneginf(sub), np.isneginf(expected[1:5]))
    np.testing.assert_allclose(sub, expected[1:5], atol=0.08, rtol=0.02)
