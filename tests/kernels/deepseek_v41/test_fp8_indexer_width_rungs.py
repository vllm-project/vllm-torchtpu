# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunked prefill FP8 indexer: narrowed widths and per-tile scoring select the same records.

`TPU_DEEPSEEK_V41_INDEXER_WIDTH_RUNGS` lets a prefill chunk score only the
smallest listed number of key tiles that holds its longest context. Records past
a query's length score -inf either way, so the selected record set must not
change. The chunk below is one request of 1,024 queries whose compressed
contexts run from 150,000 to 150,511 records, against a full width of 524,288
records (1M tokens at compress ratio 2): with rungs "1,2,3,4,6,8" it scores
196,608 records (3 key tiles) instead of 524,288.

`TPU_DEEPSEEK_V41_INDEXER_TILE_SPLIT=1` scores such a multi-tile chunk one
65,536-record key tile per kernel call, each writing its columns of one score
buffer in place. Each call runs the same arithmetic on its tile, so the
selected records must not change either, at the full width (8 tiles) or at a
narrowed width (3 tiles).

FP8 scores tie often, and the SparseCore streaming top-k is unordered: when
several records share a row's k-th score, any of them is a valid pick, and
the streaming top-k over two widths may pick different ones. The tests
therefore replace the streaming top-k with jax.lax.top_k, whose tie order is
fixed (lowest index first), and require the selected ids to be identical.
Equal ids then show that the scores that reach the top-k are identical at
both widths, record for record.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.dense_logits import (
    fp8_paged_mqa_logits,
)
from vllm_torchtpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
    PACKED_FP8_MQA_CONFIG,
)
from vllm_torchtpu.models.vllm.deepseek_v41.v2.indexer_fp8 import (
    select_fp8_indexer_jax,
)

TOKENS, FULL_WIDTH, TOPK, PAGE, CONTEXT = 1024, 524288, 512, 256, 150000


def _pack(keys, layout):
    """Feature-major pages, as test_fp8_indexer_select._pack."""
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


def _inputs():
    rng = np.random.default_rng(5)
    layout = PackedFP8Layout(640, page_size=PAGE)
    keys = jax.random.normal(
        jax.random.key(7), (layout.pages * PAGE, 128), jnp.bfloat16
    )
    pool = _pack(keys, layout)
    table = rng.permutation(np.arange(FULL_WIDTH // PAGE) % layout.pages)[None, :]
    q = jnp.asarray(rng.normal(size=(TOKENS, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (TOKENS, 32)), jnp.float32)
    lengths = jnp.asarray(CONTEXT + np.arange(TOKENS) // 2, jnp.int32)
    return layout, pool, jnp.asarray(table.astype(np.int32)), q, weights, lengths


def _select(monkeypatch, rungs, tile_split=False):
    monkeypatch.setenv("TPU_DEEPSEEK_V41_INDEXER_WIDTH_RUNGS", rungs)
    monkeypatch.setenv("TPU_DEEPSEEK_V41_INDEXER_TILE_SPLIT", "1" if tile_split else "0")
    layout, pool, table, q, weights, lengths = _inputs()
    requests = jnp.zeros((TOKENS,), jnp.int32)
    offsets = jnp.asarray([0, TOKENS], jnp.int32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    select = jax.jit(
        lambda q, w, n: select_fp8_indexer_jax(
            q,
            (pool,),
            table,
            w,
            n,
            jnp.empty((TOKENS, 0), jnp.int32),
            requests,
            n.max().reshape(1),
            offsets,
            layout_args,
            TOPK,
            8,
            False,
            False,
            True,
            FULL_WIDTH,
        )[0]
    )
    return select(q, weights, lengths)


def _exact_topk(scores, *, valid_lengths=None, k=TOPK, **_):
    """jax.lax.top_k in place of the streaming top-k: same set, fixed tie order."""
    columns = jnp.arange(scores.shape[1])[None, :]
    scores = jnp.where(columns < valid_lengths[:, None], scores, -jnp.inf)
    values, ids = jax.lax.top_k(scores, k)
    return jnp.where(values > -jnp.inf, ids, -1).astype(jnp.int32)


def _assert_same_records(monkeypatch, *variants):
    """Each (rungs, tile_split) variant selects the full-width records exactly."""
    from vllm_torchtpu.models.vllm.deepseek_v41.v2 import indexer_fp8

    monkeypatch.setattr(indexer_fp8.streaming_topk, "streaming_topk", _exact_topk)
    full = np.asarray(_select(monkeypatch, ""))
    assert (full >= 0).sum(axis=1).min() == TOPK
    for rungs, tile_split in variants:
        other = np.asarray(_select(monkeypatch, rungs, tile_split=tile_split))
        np.testing.assert_array_equal(np.sort(other, axis=1), np.sort(full, axis=1))


def test_narrowed_width_selects_the_same_records(monkeypatch):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    _assert_same_records(monkeypatch, ("1,2,3,4,6,8", False))


@pytest.mark.parametrize("rungs", ["", "1,2,3,4,6,8"])
def test_per_tile_scoring_selects_the_same_records(monkeypatch, rungs):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    _assert_same_records(monkeypatch, (rungs, True))


def test_windowed_tile_calls_match_one_call():
    """Four one-tile calls that fill one buffer in place equal one 4-tile call.

    Each call scores one 65,536-record key tile with its lengths shifted to
    the tile's first record and writes its columns of a [TOKENS, 262,144]
    buffer through `out`; the result must equal the scores of a single call
    over the 262,144-record width, bit for bit, including the -inf columns
    past each query's length.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 scoring requires TPU")
    layout, pool, table, q, weights, lengths = _inputs()
    tile, width = 65536, 262144
    common = dict(
        query_start_loc=jnp.asarray([0, TOKENS], jnp.int32),
        q_scale=jnp.ones_like(weights),
        query_size=PACKED_FP8_MQA_CONFIG.query_tile,
        cache_layout=layout,
    )
    whole = fp8_paged_mqa_logits(
        q, pool, weights, lengths, table, max_model_len=width, **common
    )
    scores = None
    for t in range(width // tile):
        pages = table[:, t * tile // PAGE : (t + 1) * tile // PAGE]
        scores = fp8_paged_mqa_logits(
            q,
            pool,
            weights,
            jnp.clip(lengths - t * tile, 0, tile),
            pages,
            max_model_len=tile,
            reuse_keys=True,
            out=scores,
            out_width=width if scores is None else None,
            out_column=t * tile,
            **common,
        )
    np.testing.assert_array_equal(np.asarray(scores), np.asarray(whole))


# A CED decoder replay: 128 rows (one prompt's last sliding window) of one
# request at a 120,000-token context, against the decoder source layer's
# full width of 1,048,576 records (1M tokens at compress ratio 1).
DEC_ROWS, DEC_WIDTH, DEC_CONTEXT, DEC_CANDIDATES = 128, 1048576, 120000, 64


def _select_decoder(monkeypatch, small_batch_rungs, candidate_write):
    monkeypatch.setenv("TPU_DEEPSEEK_V41_INDEXER_WIDTH_RUNGS", "1,2,3,4,6,8")
    monkeypatch.setenv(
        "TPU_DEEPSEEK_V41_INDEXER_SMALL_BATCH_RUNGS", "1" if small_batch_rungs else "0"
    )
    rng = np.random.default_rng(11)
    layout = PackedFP8Layout(640, page_size=PAGE)
    keys = jax.random.normal(jax.random.key(3), (layout.pages * PAGE, 128), jnp.bfloat16)
    pool = _pack(keys, layout)
    table = jnp.asarray(
        rng.permutation(np.arange(DEC_WIDTH // PAGE) % layout.pages)[None, :].astype(
            np.int32
        )
    )
    q = jnp.asarray(rng.normal(size=(DEC_ROWS, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (DEC_ROWS, 32)), jnp.float32)
    lengths = jnp.asarray(DEC_CONTEXT - DEC_ROWS + 1 + np.arange(DEC_ROWS), jnp.int32)
    requests = jnp.zeros((DEC_ROWS,), jnp.int32)
    candidates = jnp.full(
        (DEC_ROWS, DEC_CANDIDATES if candidate_write else 0), -1, jnp.int32
    )
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    select = jax.jit(
        lambda q, w, n, c: select_fp8_indexer_jax(
            q,
            (pool,),
            table,
            w,
            n,
            c,
            requests,
            n.max().reshape(1),
            jnp.asarray([0, DEC_ROWS], jnp.int32),
            layout_args,
            TOPK,
            8,
            candidate_write,
            False,
            True,
            DEC_WIDTH,
        )
    )
    selected, published = select(q, weights, lengths, candidates)
    scores = fp8_paged_mqa_logits(
        q,
        pool,
        weights,
        lengths,
        table,
        query_start_loc=jnp.asarray([0, DEC_ROWS], jnp.int32),
        max_model_len=131072,
        q_scale=jnp.ones_like(weights),
        query_size=PACKED_FP8_MQA_CONFIG.query_tile,
        cache_layout=layout,
    )
    return np.asarray(selected), np.asarray(published), np.asarray(scores)


@pytest.mark.parametrize("candidate_write", [False, True])
def test_small_batch_narrowed_width_selects_records_of_equal_scores(
    monkeypatch, candidate_write
):
    """The decoder-replay batch selects records of the same scores at 131,072
    records (2 key tiles) as at the full 1,048,576, and publishes the same
    candidate blocks. Selected ids are compared through their scores, because
    tied scores make any of the tied records a valid pick."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    full_sel, full_pub, scores = _select_decoder(monkeypatch, False, candidate_write)
    narrow_sel, narrow_pub, _ = _select_decoder(monkeypatch, True, candidate_write)
    rows = np.arange(DEC_ROWS)[:, None]

    def picked(sel):
        assert (sel >= 0).all() and (sel < DEC_CONTEXT).all()
        return np.sort(scores[rows, sel], axis=1)

    np.testing.assert_array_equal(picked(narrow_sel), picked(full_sel))
    if candidate_write:
        np.testing.assert_array_equal(np.sort(narrow_pub, 1), np.sort(full_pub, 1))
