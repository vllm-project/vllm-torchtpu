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
"""TPU_DRAFT_ATTEND_OPT: the sharded draft attention kernel's options give
bit-identical outputs to today's kernel (interpret mode), at the served
geometry (16 query heads per KV head, 7-token blocks, fp8 cache pages of one
or two blocks, head_ranks 2) and with ragged cached lengths."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from vllm_torchtpu.layers.adapter import cp_draft_attention as cda  # noqa: E402

D, HEADS, Q_BLOCK, PAGE = 128, 16, 7, 128


def _case(dcp, window, ctx, seed=0):
    """Random fp8 cache pages (finite garbage everywhere: unwritten slots
    are masked by position), random block tables, uniform 7-token blocks."""
    head_ranks = 2
    page_blocks = dcp // head_ranks
    reqs = len(ctx)
    rng = np.random.default_rng(seed)
    total = np.asarray(ctx, np.int32) + Q_BLOCK
    logical = -(-int(total.max()) // (PAGE * dcp)) + 2
    num_pages = reqs * logical + 3
    tables = jnp.asarray(rng.permutation(num_pages)[: reqs * logical], jnp.int32)
    # [pages, S, words, p, D] with p = 4 fp8 entries per word.
    shape = (num_pages, PAGE, page_blocks // min(2, page_blocks), 4, D)
    bits = rng.integers(0, 256, size=shape, dtype=np.uint8)
    bits = np.where((bits & 0x7F) == 0x7F, 0x3C, bits)  # no NaN codes
    t = reqs * Q_BLOCK + 9
    q = jnp.asarray(rng.standard_normal((t, HEADS, D)) * 0.5, jnp.bfloat16)
    cu_q = jnp.asarray(np.arange(reqs + 1) * Q_BLOCK, jnp.int32)
    return q, bits, jnp.asarray(total), tables, cu_q, head_ranks


def _nan_uncached_values(bits, ctx, tables, dcp, head_ranks, rank):
    """fp8 cache of `bits` with NaN in the V entry of every slot this rank
    reads at a position >= the request's cached length (the kernel's value
    mask must zero them; K stays finite, as the score bias needs)."""
    bits = bits.copy()
    _, S, words, packing, _ = bits.shape
    halves = (dcp // head_ranks) // words
    tables = np.asarray(tables).reshape(len(ctx), -1)
    holder = rank % head_ranks
    th = np.arange(S * words * halves)
    for r, cache_len in enumerate(ctx):
        for j, page in enumerate(tables[r]):
            pos = (j * dcp + holder + th // S * head_ranks) * S + th % S
            for t_ in th[pos >= cache_len]:
                row, half = divmod(int(t_), halves)
                bits[page, row // words, row % words, 2 * half + 1, :] = 0x7F
    return jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float8_e4m3fn)


@pytest.mark.parametrize("dcp", [2, 4])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("opt", ["pagemask", "pf3", "pagemask+pf3", "pagemask+pf4"])
@pytest.mark.parametrize("reqs", [1, 2, 3, 5, 8])
def test_opt_bitwise(dcp, raw, opt, reqs):
    window = 1024
    # Cached lengths: none, inside one page, inside the window, past it,
    # block-aligned edges.
    ctx = [1500, 0, 5, 127, 128 * dcp, 700, 128 * dcp * 3 + 1, 4100][:reqs]
    q, bits, seq_lens, tables, cu_q, head_ranks = _case(dcp, window, ctx)
    for rank in range(dcp):
        cache = _nan_uncached_values(bits, ctx, tables, dcp, head_ranks, rank)
        kw = dict(head_ranks=head_ranks, max_query_len=Q_BLOCK, sliding_window=window,
                  sm_scale=0.0883883, dcp=dcp, rank=jnp.int32(rank), interpret=True,
                  uniform_blocks=True, raw=raw, k_scale=0.75, v_scale=1.25)
        ref = cda.attend_cached(q, cache, seq_lens, tables, cu_q, **kw)
        got = cda.attend_cached(q, cache, seq_lens, tables, cu_q,
                                opt=frozenset(opt.split("+")), **kw)
        live = len(ctx) * Q_BLOCK
        for a, b in zip(ref, got):
            a, b = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
            if a.shape[0] == q.shape[0]:
                a, b = a[:live], b[:live]
            assert not np.isnan(a).any()
            # Bitwise, signed zeros included.
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("group", [2, 3])
@pytest.mark.parametrize("opt", ["", "pagemask+pf3", "pf4"])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("reqs", [1, 2, 3, 5, 8])
def test_group_bitwise(monkeypatch, group, opt, raw, ragged, reqs):
    """Several requests per grid step give the outputs of one per step, with
    padding rows, partial last steps and (``ragged``) short query blocks."""
    dcp, window = 4, 1024
    ctx = [1500, 0, 5, 127, 128 * dcp, 700, 128 * dcp * 3 + 1, 4100][:reqs]
    q, bits, seq_lens, tables, cu_q, head_ranks = _case(dcp, window, ctx)
    if ragged:
        q_lens = np.asarray([7, 3, 1, 7, 5, 7, 2, 6][:reqs], np.int32)
        cu_q = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32)
        seq_lens = jnp.asarray(np.asarray(ctx, np.int32) + q_lens)
    rank = 1
    cache = _nan_uncached_values(bits, ctx, tables, dcp, head_ranks, rank)
    kw = dict(head_ranks=head_ranks, max_query_len=Q_BLOCK, sliding_window=window,
              sm_scale=0.0883883, dcp=dcp, rank=jnp.int32(rank), interpret=True,
              uniform_blocks=not ragged, raw=raw, k_scale=0.75, v_scale=1.25,
              opt=frozenset(o for o in opt.split("+") if o))
    monkeypatch.setattr(cda, "_ATTEND_GROUP", 1)
    ref = cda.attend_cached(q, cache, seq_lens, tables, cu_q, **kw)
    monkeypatch.setattr(cda, "_ATTEND_GROUP", group)
    got = cda.attend_cached(q, cache, seq_lens, tables, cu_q, **kw)
    live = int(cu_q[-1])
    for a, b in zip(ref, got):
        a, b = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        if a.shape[0] == q.shape[0]:
            a, b = a[:live], b[:live]
        assert not np.isnan(a).any()
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


CACHE_LENS = (0, 1, 383, 384, 385, 1290, 1408, 4000, 9000, 20000)


def test_valid_rows_matches_positions():
    """The scalar count equals the count of rows whose `key_positions` is
    below the cached length, for every half, over a page's blocks and over
    a window's (consecutive pages' blocks)."""
    for page_blocks, halves in ((1, 1), (2, 2), (4, 2)):
        words = page_blocks // halves
        for num_pages in (1, 6):
            num_blocks = num_pages * page_blocks
            rows = np.arange(num_pages * PAGE * words)
            for head_ranks in (1, 2):
                for block in (0, 3, 10):
                    for cache_len in CACHE_LENS:
                        for half in range(halves):
                            th = rows * halves + half
                            pos = (block + th // PAGE * head_ranks) * PAGE + th % PAGE
                            want = int(np.sum(pos < cache_len))
                            assert np.all((pos < cache_len) == (rows < want))
                            got = cda._valid_rows(
                                jnp.int32(block),
                                jnp.int32(cache_len),
                                half,
                                page_size=PAGE,
                                num_blocks=num_blocks,
                                halves=halves,
                                head_ranks=head_ranks,
                            )
                            case = (page_blocks, num_pages, head_ranks, block)
                            assert int(got) == want, (case, cache_len, half)


@pytest.mark.parametrize("raw", [False, True])
def test_many_requests_bitwise(raw):
    """From `_ATTEND_GROUP3_MIN_REQS` requests on, pagemask's 3 requests per
    step give the outputs of today's kernel, with contexts both past and
    within a window."""
    dcp, window = 4, 1024
    ctx = [3000, 0, 5, 1500, 4100, 2049, 700, 1025, 9000] * 2
    ctx = ctx[: cda._ATTEND_GROUP3_MIN_REQS + 2]
    q, bits, seq_lens, tables, cu_q, head_ranks = _case(dcp, window, ctx)
    rank = 2
    cache = _nan_uncached_values(bits, ctx, tables, dcp, head_ranks, rank)
    kw = dict(
        head_ranks=head_ranks,
        max_query_len=Q_BLOCK,
        sliding_window=window,
        sm_scale=0.0883883,
        dcp=dcp,
        rank=jnp.int32(rank),
        interpret=True,
        uniform_blocks=True,
        raw=raw,
        k_scale=0.75,
        v_scale=1.25,
    )
    opt = frozenset({"pagemask", "pf3"})
    ref = cda.attend_cached(q, cache, seq_lens, tables, cu_q, **kw)
    got = cda.attend_cached(q, cache, seq_lens, tables, cu_q, opt=opt, **kw)
    live = len(ctx) * Q_BLOCK
    for a, b in zip(ref, got):
        a, b = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        if a.shape[0] == q.shape[0]:
            a, b = a[:live], b[:live]
        assert not np.isnan(a).any()
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("raw", [False, True])
def test_trimmed_block_bitwise(raw):
    """Requests past the window at dcp 2 skip their uncached last page
    (`trim_ok`), 3 per step in one block, with a short-context and an empty
    request between them: the outputs of today's kernel."""
    dcp, window = 2, 1024
    ctx = [3000, 4100, 2049, 9000, 1500, 5000, 0, 6001, 1100, 7777, 30, 2500]
    ctx = (ctx * 2)[: cda._ATTEND_GROUP3_MIN_REQS + 3]
    q, bits, seq_lens, tables, cu_q, head_ranks = _case(dcp, window, ctx)
    rank = 1
    cache = _nan_uncached_values(bits, ctx, tables, dcp, head_ranks, rank)
    kw = dict(
        head_ranks=head_ranks,
        max_query_len=Q_BLOCK,
        sliding_window=window,
        sm_scale=0.0883883,
        dcp=dcp,
        rank=jnp.int32(rank),
        interpret=True,
        uniform_blocks=True,
        raw=raw,
        k_scale=0.75,
        v_scale=1.25,
    )
    ref = cda.attend_cached(q, cache, seq_lens, tables, cu_q, **kw)
    got = cda.attend_cached(
        q, cache, seq_lens, tables, cu_q, opt=frozenset({"pagemask", "pf3"}), **kw
    )
    live = len(ctx) * Q_BLOCK
    for a, b in zip(ref, got):
        a, b = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        if a.shape[0] == q.shape[0]:
            a, b = a[:live], b[:live]
        assert not np.isnan(a).any()
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def test_trimmed_last_page_live_not_dropped():
    """When the last page holds live cached keys (cached_rows > kept), trim_ok
    must stay False and keep all num_cols pages bit-exact vs untrimmed."""
    dcp, head_ranks, window, num_cols = 2, 2, 1024, 5
    cache_len = 1150  # 5 pages hold [0..1280), kept=4 pages [0..1024) < 1150
    rng = np.random.default_rng(42)
    shape = (num_cols, PAGE, 1, 4, D)
    bits = rng.integers(0, 256, size=shape, dtype=np.uint8)
    bits = np.where((bits & 0x7F) == 0x7F, 0x3C, bits)
    cache = jax.lax.bitcast_convert_type(jnp.asarray(bits), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((Q_BLOCK, HEADS, D)) * 0.5, jnp.bfloat16)
    pages = jnp.arange(num_cols, dtype=jnp.int32)[None, :]
    blocks = jnp.asarray([[0, 2, 4, 6, 8]], dtype=jnp.int32)
    cache_lens = jnp.asarray([cache_len], dtype=jnp.int32)
    q_lens = jnp.asarray([Q_BLOCK], dtype=jnp.int32)
    q_starts = jnp.asarray([0], dtype=jnp.int32)
    kw = dict(
        max_query_len=Q_BLOCK,
        dcp=dcp,
        head_ranks=head_ranks,
        sliding_window=window,
        sm_scale=0.0883883,
        k_scale=0.75,
        v_scale=1.25,
        interpret=True,
    )
    ref = cda.attend_pages(q, cache, pages, blocks, cache_lens, q_lens, q_starts, **kw)
    got = cda.attend_pages(
        q,
        cache,
        pages,
        blocks,
        cache_lens,
        q_lens,
        q_starts,
        opt=frozenset({"pagemask", "pf3"}),
        **kw,
    )
    for a, b in zip(ref, got):
        a, b = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def test_attend_opt_env(monkeypatch):
    monkeypatch.setenv("TPU_DRAFT_ATTEND_OPT", "pagemask+bogus,pf3")
    assert cda.attend_opt() == frozenset({"pagemask", "pf3"})
    monkeypatch.setenv("TPU_DRAFT_ATTEND_OPT", "")
    assert cda.attend_opt() == frozenset()
