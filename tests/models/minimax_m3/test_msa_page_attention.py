# Copyright 2026 Google LLC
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
"""Page-major MSA attention (`msa_page_attention`) against the dense reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from tests.models.minimax_m3 import test_msa_attention_lse as lse_test
from tests.models.minimax_m3.packing import CACHE_DTYPES
from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention_lse,
    msa_page_attention,
)


def _head_major(got):
    out, lse = got
    return out.transpose(1, 0, 2), lse.T


def _run(q, kv, keys, local_key, local_limit, table, scales=None, pair=False):
    q_hm = q.transpose(1, 0, 2)
    if pair:
        half = q_hm.shape[0] // 2
        q_hm = (q_hm[:half], q_hm[half:])
    kwargs = {} if scales is None else dict(scale_cache=jnp.asarray(scales))
    return _head_major(
        msa_page_attention.msa_page_attention_lse(
            q_hm,
            kv,
            jnp.asarray(keys),
            jnp.asarray(local_key),
            jnp.asarray(local_limit),
            jnp.asarray(table),
            sm_scale=lse_test.SCALE,
            interpret=True,
            **kwargs,
        )
    )


def _setup(monkeypatch, pages, topk, block_tokens):
    monkeypatch.setattr(lse_test, "Q_PER_KV", 16)
    monkeypatch.setattr(lse_test, "PAGES", pages)
    monkeypatch.setattr(lse_test, "TOPK", topk)
    monkeypatch.setattr(msa_page_attention, "BLOCK_TOKENS", block_tokens)


@pytest.mark.parametrize("dtype", CACHE_DTYPES)
@pytest.mark.parametrize(
    "num_tokens,num_real,pages,block_tokens,pair",
    [
        (64, 57, 12, 2048, False),  # padding tokens (no page)
        (96, 96, 3, 2048, True),  # pages of more than ITEM_TOKENS tokens; a query pair
        (96, 90, 12, 32, False),  # three grid steps (blocks)
        (80, 80, 12, 32, False),  # blocks padded to whole steps
        (288, 280, 12, 2048, True),  # queries past whole 256-token query blocks
    ],
)
def test_page_major_matches_dense_reference(
    num_tokens, num_real, pages, block_tokens, pair, dtype, monkeypatch
):
    _setup(monkeypatch, pages, min(4, pages), block_tokens)
    rng = np.random.default_rng(num_tokens + pages)
    q, kv_rows, kv, table, keys, local_key, local_limit = lse_test._inputs(
        rng, num_tokens, num_real, 1, dtype
    )
    got = _run(q, kv, keys[:, 0], local_key, local_limit, table, pair=pair)
    want = lse_test._reference(
        np.asarray(q.astype(jnp.float32)),
        kv_rows,
        keys[:, 0],
        local_key,
        local_limit,
        table,
        0,
    )
    lse_test._check(got, want)


def test_page_major_repeated_key_counts_once(monkeypatch):
    """A key twice in a token's row adds its page once, as the tile-major
    kernel's membership compares do."""
    _setup(monkeypatch, 12, 4, 2048)
    rng = np.random.default_rng(3)
    q, kv_rows, kv, table, keys, local_key, local_limit = lse_test._inputs(
        rng, 64, 64, 1, jnp.float8_e4m3fn
    )
    keys = keys[:, 0]
    want = lse_test._reference(
        np.asarray(q.astype(jnp.float32)),
        kv_rows,
        keys,
        local_key,
        local_limit,
        table,
        0,
    )
    repeated = keys.copy()
    has = repeated[:, 0] >= 0
    repeated[has, -1] = repeated[has, 0]  # the first key again in the last slot
    keep = (keys[:, -1] < 0) | ~has  # rows whose last slot held nothing lose no key
    got = _run(q, kv, repeated, local_key, local_limit, table)
    out, lse = got
    want_out, want_lse = want
    lse_test._check((out[keep], lse[keep]), (want_out[keep], want_lse[keep]))


@pytest.mark.parametrize("block_tokens", [2048, 32])
def test_page_major_fp4_matches_dense_reference(block_tokens, monkeypatch):
    """4-bit pages: K scales on the score columns, V scales on the value rows,
    the sums over the unscaled p."""
    _setup(monkeypatch, 12, 4, block_tokens)
    rng = np.random.default_rng(7)
    q, _, _, table, keys, local_key, local_limit = lse_test._inputs(
        rng, 96, 88, 1, jnp.bfloat16
    )
    kv, scales, rows = lse_test._fp4_cache(rng, 1)
    got = _run(q, kv, keys[:, 0], local_key, local_limit, table, scales)
    want = lse_test._reference(
        np.asarray(q.astype(jnp.float32)),
        rows,
        keys[:, 0],
        local_key,
        local_limit,
        table,
        0,
    )
    lse_test._check(got, want)


@pytest.mark.parametrize("mode", ["on", "auto"])
def test_dispatch_matches_dense_reference(mode, monkeypatch):
    """`msa_sparse_attention_lse` attending page by page ("on", or "auto" at a
    zero ratio threshold) gives the tile-major results."""
    _setup(monkeypatch, 12, 4, 2048)
    monkeypatch.setattr(msa_attention_lse, "PAGE_MAJOR", mode)
    monkeypatch.setattr(msa_attention_lse, "PAGE_MAJOR_MIN_TOKENS", 32)
    monkeypatch.setattr(msa_attention_lse, "_PAGE_MAJOR_MIN_RATIO", 0.0)
    rng = np.random.default_rng(11)
    q, kv_rows, kv, table, keys, local_key, local_limit = lse_test._inputs(
        rng, 64, 60, 1, jnp.float8_e4m3fn
    )
    out, lse = msa_attention_lse.msa_sparse_attention_lse(
        q.transpose(1, 0, 2),
        kv,
        jnp.asarray(keys[:, 0]),
        jnp.asarray(local_key),
        jnp.asarray(local_limit),
        jnp.asarray(table),
        sm_scale=lse_test.SCALE,
        block_q=32,
        pages_per_step=32,
        head_major=True,
        q_head_major=True,
        interpret=True,
    )
    want = lse_test._reference(
        np.asarray(q.astype(jnp.float32)),
        kv_rows,
        keys[:, 0],
        local_key,
        local_limit,
        table,
        0,
    )
    lse_test._check((out.transpose(1, 0, 2), lse.T), want)


@pytest.mark.parametrize(
    "num_tokens,num_heads,head_dim,page_size,want",
    [
        (2048, 16, 128, 128, True),  # the served calls
        (8192, 16, 128, 128, True),  # four 2,048-token blocks
        (2048, 16, 64, 128, False),  # rows are one 128-lane tile
        (2048, 16, 128, 64, False),  # sums per page slot are one 128-lane tile
        (4192, 8, 128, 128, True),  # 1,408-token blocks of 16-token output groups
        (2048, 4, 128, 128, False),  # output groups' rows not whole 128-row blocks
        (2048, 32, 128, 128, False),  # queries and accumulators past the VMEM limit
    ],
)
def test_fits_only_shapes_the_kernel_takes(
    num_tokens, num_heads, head_dim, page_size, want
):
    assert (
        msa_page_attention.fits(
            num_tokens, 49152, num_heads, head_dim, page_size, 32 * 1024
        )
        == want
    )


def test_fits_counts_the_page_ring():
    # 2,048 tokens of 16 heads fill the limit with 1 MiB pages in the ring.
    assert not msa_page_attention.fits(2048, 49152, 16, 128, 128, 1 << 20)


def _work_list(pairs, seen, num_tokens, page_size, key_bits):
    """`msa_page_attention._work_list` of row-major ``pairs`` / ``seen [N]``
    in a kernel (interpret mode): ``(words, items, partial, count)``."""
    rows = pairs.shape[0] // 128

    def kernel(p_ref, s_ref, w_ref, i_ref, c_ref):
        w, i, partial, count = msa_page_attention._work_list(
            p_ref[...],
            s_ref[...],
            num_tokens=num_tokens,
            page_size=page_size,
            key_bits=key_bits,
        )
        w_ref[...], i_ref[...] = w, i
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        c_ref[...] = jnp.where(lane == 0, partial, count)

    words, items, counts = pl.pallas_call(
        kernel,
        out_shape=[jax.ShapeDtypeStruct((rows, 128), jnp.int32)] * 2
        + [jax.ShapeDtypeStruct((8, 128), jnp.int32)],
        interpret=True,
    )(pairs.reshape(rows, 128), seen.reshape(rows, 128))
    return (
        np.asarray(words).reshape(-1),
        np.asarray(items).reshape(-1),
        int(counts[0, 0]),
        int(counts[0, 1]),
    )


def test_work_list_matches_reference():
    """The kernel-built work list against a NumPy reference, over a block
    with invalid (-1) keys, repeated keys, partly seen local pages and page
    runs longer than an item; every item's page key (the invalid pairs'
    included) indexes the page table, since the kernel's copies run past the
    valid pairs without bounds checks (interpret mode clamps, so only the
    work list shows it)."""
    rng = np.random.default_rng(0)
    num_tokens, topk, num_keys, page = 64, 16, 49152, 128
    keys = rng.integers(0, 40, (num_tokens, topk), dtype=np.int32) * 1000
    keys[:, topk // 2 :] = -1  # fewer pages than topk
    keys[::5] = -1  # padding tokens
    keys[1, 1] = keys[1, 0]  # a repeated key
    local_key = keys[:, 0]
    local_limit = (np.arange(num_tokens, dtype=np.int32) % page) + 1
    pairs, seen = msa_page_attention.sort_pairs(
        jnp.asarray(keys),
        jnp.asarray(local_key),
        jnp.asarray(local_limit),
        page,
        num_keys,
    )
    key_bits = msa_page_attention._bits(num_keys)
    words, items, partial, count = _work_list(pairs, seen, num_tokens, page, key_bits)

    p, sn = np.asarray(pairs), np.asarray(seen)
    valid = p != np.iinfo(np.int32).max
    used = valid & (p != np.concatenate([[-1], p[:-1]]))
    token = np.where(used, p & 2047, num_tokens)
    want_words = np.where(sn < page, token | (sn << 16), token)
    run = p >> 11
    length = np.array(
        [
            next(
                (k for k in range(1, 32) if i + k >= len(p) or run[i + k] != run[i]), 32
            )
            for i in range(len(p))
        ]
    )
    key = np.where(valid, run & ((1 << key_bits) - 1), 0)
    np.testing.assert_array_equal(words, want_words)
    np.testing.assert_array_equal(items, (key << 6) | length)
    assert count == int((keys >= 0).sum())
    assert partial == int(((keys >= 0) & (keys == local_key[:, None])).sum())
    page_keys = items >> msa_page_attention._LENGTH_BITS
    assert page_keys.min() >= 0 and page_keys.max() < num_keys


@pytest.mark.parametrize("page_major", [True, False])
def test_fp4_unwritten_slots_any_scale(page_major, monkeypatch):
    """Slots past a page's newest token may hold any scale bits: they meet
    p = 0, and the outputs stay finite and equal the reference (page-major and
    tile-major kernels)."""
    _setup(monkeypatch, 12, 4, 2048)
    rng = np.random.default_rng(13)
    q, _, _, table, keys, local_key, local_limit = lse_test._inputs(
        rng, 64, 64, 1, jnp.bfloat16
    )
    kv, scales, rows = lse_test._fp4_cache(rng, 1)
    newest, written = 5, 40  # the page being written: slots >= 40 unwritten
    keys = keys[:, 0]
    keys[keys == newest] = -1  # nobody sees it but as its local page
    half = np.arange(64) % 2 == 0
    local_key[half] = newest
    local_limit[half] = rng.integers(1, written + 1, half.sum())
    local_key[~half & (local_key == newest)] = -1
    for t in np.flatnonzero(half):
        if newest not in keys[t]:
            free = np.flatnonzero(keys[t] < 0)
            if len(free):
                keys[t, free[0]] = newest
    page = table[newest]
    scales[page, 0, written:] = 3e38  # K
    scales[page, 1, written:] = 3e38  # V: 7 * 3e38 overflows to inf
    want = lse_test._reference(
        np.asarray(q.astype(jnp.float32)), rows, keys, local_key, local_limit, table, 0
    )
    if page_major:
        got = _run(q, kv, keys, local_key, local_limit, table, scales)
    else:  # the tile-major kernel reads the same pages
        monkeypatch.setattr(msa_attention_lse, "PAGE_MAJOR", "off")
        out, lse = msa_attention_lse.msa_sparse_attention_lse(
            q.transpose(1, 0, 2),
            kv,
            jnp.asarray(keys),
            jnp.asarray(local_key),
            jnp.asarray(local_limit),
            jnp.asarray(table),
            sm_scale=lse_test.SCALE,
            block_q=32,
            pages_per_step=32,
            scale_cache=jnp.asarray(scales),
            head_major=True,
            q_head_major=True,
            interpret=True,
        )
        got = (out.transpose(1, 0, 2), lse.T)
    assert np.isfinite(np.asarray(got[0].astype(jnp.float32))).all()
    lse_test._check(got, want)
