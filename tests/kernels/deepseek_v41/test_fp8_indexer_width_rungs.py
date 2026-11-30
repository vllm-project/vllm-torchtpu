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
65,536-record key tile per kernel call and concatenates the scores. Each call
runs the same arithmetic on its tile, so the selected records must not change
either, at the full width (8 tiles) or at a narrowed width (3 tiles).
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


def _select(monkeypatch, rungs, tile_split=False, tile_topk=False):
    monkeypatch.setenv("TPU_DEEPSEEK_V41_INDEXER_WIDTH_RUNGS", rungs)
    monkeypatch.setenv("TPU_DEEPSEEK_V41_INDEXER_TILE_SPLIT", "1" if tile_split else "0")
    monkeypatch.setenv("TPU_DEEPSEEK_V41_INDEXER_TILE_TOPK", "1" if tile_topk else "0")
    rng = np.random.default_rng(5)
    layout = PackedFP8Layout(640, page_size=PAGE)
    keys = jax.random.normal(jax.random.key(7), (layout.pages * PAGE, 128), jnp.bfloat16)
    pool = _pack(keys, layout)
    table = rng.permutation(np.arange(FULL_WIDTH // PAGE) % layout.pages)[None, :]
    q = jnp.asarray(rng.normal(size=(TOKENS, 32, 128)), jnp.float8_e4m3fn)
    weights = jnp.asarray(rng.uniform(0.01, 0.1, (TOKENS, 32)), jnp.float32)
    lengths = jnp.asarray(CONTEXT + np.arange(TOKENS) // 2, jnp.int32)
    requests = jnp.zeros((TOKENS,), jnp.int32)
    offsets = jnp.asarray([0, TOKENS], jnp.int32)
    layout_args = (layout.pages, layout.page_stride, layout.page_offset, PAGE)
    select = jax.jit(
        lambda q, w, n: select_fp8_indexer_jax(
            q,
            (pool,),
            jnp.asarray(table.astype(np.int32)),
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
    return np.asarray(select(q, weights, lengths)), np.asarray(lengths)


def _assert_same_records(full, other, lengths):
    for row in range(TOKENS):
        a = np.sort(full[row][full[row] >= 0])
        b = np.sort(other[row][other[row] >= 0])
        assert a.size == TOPK and (a < lengths[row]).all()
        np.testing.assert_array_equal(a, b)


def test_narrowed_width_selects_the_same_records(monkeypatch):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    full, lengths = _select(monkeypatch, "")
    narrow, _ = _select(monkeypatch, "1,2,3,4,6,8")
    _assert_same_records(full, narrow, lengths)


@pytest.mark.parametrize("rungs", ["", "1,2,3,4,6,8"])
def test_per_tile_scoring_selects_the_same_records(monkeypatch, rungs):
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    full, lengths = _select(monkeypatch, "")
    split, _ = _select(monkeypatch, rungs, tile_split=True)
    _assert_same_records(full, split, lengths)


def test_tile_topk_selects_the_same_records(monkeypatch):
    """Per-tile top-k plus an exact merge selects the full-width record set."""
    if jax.default_backend() != "tpu":
        pytest.skip("Packed FP8 selection requires TPU")
    full, lengths = _select(monkeypatch, "")
    merged, _ = _select(monkeypatch, "", tile_split=True, tile_topk=True)
    _assert_same_records(full, merged, lengths)
