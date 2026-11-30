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
buffer in place. Each call
runs the same arithmetic on its tile, so the selected records must not change
either, at the full width (8 tiles) or at a narrowed width (3 tiles).

FP8 scores tie often, and the selection is unordered: when several records
share the k-th largest score, any of them is a valid pick, and two exact
selections over different widths may pick different ones. The tests therefore
compare the sorted selected scores of each row (taken from one full-width
scorer call), which are the same for every exact top-k, and require every
record scoring above a row's k-th score to be selected.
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


def _full_scores():
    """FP32 scores [TOKENS, FULL_WIDTH] of one full-width scorer call."""
    layout, pool, table, q, weights, lengths = _inputs()
    return fp8_paged_mqa_logits(
        q,
        pool,
        weights,
        lengths,
        table,
        query_start_loc=jnp.asarray([0, TOKENS], jnp.int32),
        max_model_len=FULL_WIDTH,
        q_scale=jnp.ones_like(weights),
        query_size=PACKED_FP8_MQA_CONFIG.query_tile,
        cache_layout=layout,
    ), lengths


def _assert_same_records(selections):
    """Every selection is an exact top-k of the full-width scores.

    Each selection must hold TOPK live records below the row's length, its
    sorted scores must equal those of the first selection, and every record
    that scores above the row's k-th score must be among its records.
    """
    scores, lengths = _full_scores()
    reference = None
    for ids in selections:
        live = ids >= 0
        assert bool(jnp.all(live.sum(axis=1) == TOPK))
        assert bool(jnp.all(jnp.where(live, ids < lengths[:, None], True)))
        picked = jnp.take_along_axis(scores, jnp.maximum(ids, 0), axis=1)
        picked = jnp.sort(picked, axis=1)
        if reference is None:
            reference = picked
        np.testing.assert_array_equal(np.asarray(picked), np.asarray(reference))
        kth = picked[:, :1]
        above = (scores > kth).sum(axis=1)
        chosen_above = (jnp.take_along_axis(scores, ids, axis=1) > kth).sum(axis=1)
        np.testing.assert_array_equal(np.asarray(above), np.asarray(chosen_above))


def test_narrowed_width_selects_the_same_records(monkeypatch):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    full = _select(monkeypatch, "")
    narrow = _select(monkeypatch, "1,2,3,4,6,8")
    _assert_same_records([full, narrow])


@pytest.mark.parametrize("rungs", ["", "1,2,3,4,6,8"])
def test_per_tile_scoring_selects_the_same_records(monkeypatch, rungs):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    full = _select(monkeypatch, "")
    split = _select(monkeypatch, rungs, tile_split=True)
    _assert_same_records([full, split])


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
