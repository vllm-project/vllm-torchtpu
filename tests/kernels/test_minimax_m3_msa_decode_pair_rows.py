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
"""TPU_MINIMAX_M3_MSA_DECODE_OPT=pair+rows (paired decode tiles with the page
table streamed into an SMEM row ring, `_pair_loop` ``rows``) gives the bits
of the served unpaired decode call, with the served 4-bit levers (max-free,
MXU mask, K1, K16 defaults), one call over both KV heads and the work-list
kernel, on tables large enough for the row windows and on small ones; from
`_PAIR_TABLE_MIN_TOKENS` tokens on the paired calls prefetch the whole table
instead."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4

TOPK = 16
D = 128
PAGE = 128


def _inputs(rng, heads, hg, reqs, pages_per_seq, pool):
    """8-row requests; each request's rows pick from a pool of `pool` of its
    `pages_per_seq` page keys (as served: a request's rows share most
    blocks). The table maps key -> page and is ``reqs * pages_per_seq``
    long (>= one 16-row window of 2048 words when pages_per_seq is big)."""
    tokens = reqs * 8
    keys = reqs * pages_per_seq
    pages = min(keys, reqs * pool + 8)
    # Keys a request may select map to distinct pages; the rest to page 0.
    table = np.zeros(keys, np.int32)
    seq = np.arange(tokens) // 8
    sel = np.full((tokens, heads, TOPK), -1, np.int32)
    perm = rng.permutation(pages)
    at = 0
    pools = []
    for r in range(reqs):
        p = np.sort(rng.choice(pages_per_seq, pool, replace=False))
        table[r * pages_per_seq + p] = perm[at : at + pool] % pages
        at += pool
        pools.append(r * pages_per_seq + p)
    for t in range(tokens):
        for h in range(heads):
            n = rng.integers(1, min(pool, TOPK) + 1)
            sel[t, h, :n] = rng.choice(pools[seq[t]], n, replace=False)
    local = np.array([pools[s][-1] for s in seq], np.int32)
    limit = rng.integers(1, PAGE + 1, tokens).astype(np.int32)
    q = rng.standard_normal((tokens, heads * hg, D)).astype(np.float32)
    nib = rng.integers(0, 16, (pages, PAGE, heads * 2 * D), dtype=np.uint8)
    kv = msa_fp4.pack_rows(jnp.asarray(np.where(nib == 8, 0, nib).astype(np.uint8)))
    sc = jnp.asarray(
        rng.uniform(0.01, 0.05, (pages, msa_fp4.scale_rows(heads), PAGE)), jnp.float32
    )
    return (
        jnp.asarray(q, jnp.bfloat16),
        kv,
        jnp.asarray(sel),
        jnp.asarray(local),
        jnp.asarray(limit),
        jnp.asarray(table),
        sc,
    )


@pytest.fixture
def served(monkeypatch):
    """The served c48 / c64 4-bit decode levers."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    for k, v in (
        (msa_attention_lse.K1_ENV, "split16+w56"),
        (msa_attention_lse.K16_ENV, "1"),
        (msa_attention_lse.ONE_CALL_ENV, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_ENV, "1"),
    ):
        monkeypatch.setenv(k, v)
    return monkeypatch


def _run(args, pps, monkeypatch, opt, step_widths=None):
    if opt:
        monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, opt)
    else:
        monkeypatch.delenv(msa_attention_lse.DECODE_OPT_ENV, raising=False)
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=pps,
        **({"step_widths": step_widths} if step_widths else {}),
    )  # fmt: skip


def _same(ref, got):
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(
    "heads,hg,reqs,pages_per_seq,pool,pps",
    [
        (2, 4, 8, 512, 12, 16),  # windows (table 4096 words), 2 x 4-tile steps
        (2, 4, 6, 8, 8, 16),  # table under one window: row copies only
        (2, 16, 4, 640, 40, 32),  # served geometry, wide pools: 2-group tiles
        (2, 4, 5, 300, 6, 32),  # odd tile count (singles path), pps 32
        (2, 4, 8, 512, 24, 16),  # mixed 1- and 2-group tiles: carried groups
        # run at the full width (`carry_full_width`, decode) in both calls
        (2, 4, 16, 512, 12, 16),  # 128 tokens: the whole table in SMEM, no rows
        (2, 4, 18, 300, 6, 32),  # 144 tokens: 18 tiles a step, 2 sets of 8 + 2
        (2, 4, 6, 512, 12, 16),  # 48 tokens (rows): 6 tiles, one set of 6
    ],
)
def test_pair_rows_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):
    args = _inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "")
    got = _run(args, pps, served, "pair+rows")
    _same(ref, got)


def test_decode_q_manual_same_bits(served):
    """128+-token paired calls copy their query blocks themselves
    (`_DECODE_Q_MANUAL`): the same bits as the pipeline's block copies."""
    args = _inputs(np.random.default_rng(7), 2, 4, 16, 512, 12)
    served.setattr(msa_attention_lse, "_DECODE_Q_MANUAL", False)
    ref = _run(args, 16, served, "pair+rows")
    served.setattr(msa_attention_lse, "_DECODE_Q_MANUAL", True)
    _same(ref, _run(args, 16, served, "pair+rows"))


@pytest.mark.parametrize("reqs", [2, 16, 24])
def test_decode_lse_heads_same_bits(served, reqs):
    """Paired one-call calls of 16-head KV groups write their lse head-major in
    the kernel (`_DECODE_LSE_HEADS`, one partial lane block at 16 tokens, whole
    ones at 128 and 192): the bits of the [G, tiles, Hg * Bq] rows relaid out."""
    args = _inputs(np.random.default_rng(reqs + 11), 2, 16, reqs, 640, 10)
    served.setattr(msa_attention_lse, "_DECODE_LSE_HEADS", False)
    ref = _run(args, 16, served, "pair+rows")
    stores = []
    orig = msa_attention_lse._store_lse_heads

    def spy(*a):
        stores.append(1)
        return orig(*a)

    served.setattr(msa_attention_lse, "_store_lse_heads", spy)
    served.setattr(msa_attention_lse, "_DECODE_LSE_HEADS", True)
    got = _run(args, 16, served, "pair+rows")
    assert stores, "the head-major lse store must be traced"
    _same(ref, got)


def test_pair_rows_mutation_detected(served):
    """A wrong page from the row ring changes the output: the paired calls
    really read their pages through `rows` (``row_page``)."""
    args = _inputs(np.random.default_rng(3), 2, 4, 8, 512, 12)
    ref = _run(args, 16, served, "")
    orig = msa_attention_lse._pair_loop

    def mutated(*a, rows=None, **k):
        assert rows is not None, "pair+rows must stream the table rows"
        copy_rows, wait_rows, row_page, window_ref, row_slots = rows

        def wrong(*x):
            return jnp.maximum(row_page(*x) - 1, 0)

        return orig(*a, rows=(copy_rows, wait_rows, wrong, window_ref, row_slots), **k)

    served.setattr(msa_attention_lse, "_pair_loop", mutated)
    got = _run(args, 16, served, "pair+rows")
    assert any(
        not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref, got)
    )


def test_pair_rows_parse(monkeypatch):
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+rows")
    assert msa_attention_lse.decode_pair() and msa_attention_lse.decode_pair_rows()
    assert msa_attention_lse.decode_opt() == {"pair": True, "rows": True}
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair")
    assert msa_attention_lse.decode_pair() and not msa_attention_lse.decode_pair_rows()
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "rows")
    assert not msa_attention_lse.decode_pair_rows()


def test_pair_rows_keeps_table_out_of_smem(served):
    """The paired call's scalar prefetch no longer holds the table (3
    scalar-prefetch operands, not 4)."""
    args = _inputs(np.random.default_rng(5), 2, 4, 8, 512, 12)
    seen = []
    orig = msa_attention_lse.pltpu.PrefetchScalarGridSpec

    def record(*a, **k):
        seen.append(k["num_scalar_prefetch"])
        return orig(*a, **k)

    served.setattr(msa_attention_lse.pltpu, "PrefetchScalarGridSpec", record)
    _run(args, 16, served, "pair")
    _run(args, 16, served, "pair+rows")
    assert seen == [4, 3], seen


@pytest.mark.parametrize(
    "reqs,pool,pps",
    [
        (8, 12, 16),  # 64 tokens: rows streamed
        (16, 12, 16),  # 128 tokens: whole table
        (24, 14, 16),  # 192 tokens: one 24-tile grid step a head
        (22, 10, 16),  # 176 tokens: 22-tile steps, 2 sets of 8 + 6
        (36, 12, 16),  # 288 tokens: one 36-tile grid step a head
        (48, 10, 16),  # 384 tokens: one 48-tile grid step a head
        (56, 8, 16),  # 448 tokens: one 56-tile grid step a head, 7 sets of 8
        (60, 8, 16),  # 480 tokens: one 60-tile grid step a head, 7 sets of 8 + 4
    ],
)
def test_pair_sorted_widths_same_bits(served, reqs, pool, pps):
    """Paired calls order a grid step's one-group tiles by page count
    (`_sorted_step_groups`) and run at the paired widths
    (`msa_dcp.DECODE_PAIR_STEP_WIDTHS`): the bits of the unpaired call at
    `msa_dcp.DECODE_STEP_WIDTHS`."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    args = _inputs(np.random.default_rng(reqs * 7 + pool), 2, 4, reqs, 512, pool)
    ref = _run(args, pps, served, "", msa_dcp.DECODE_STEP_WIDTHS)
    calls = []
    # v1 or v2 work lists (`_WORK_LIST_V2`): either sorts the sets.
    for name in ("_sorted_step_tiles", "_sorted_step_groups"):
        orig = getattr(msa_attention_lse, name)

        def spy(*a, _orig=orig, **k):
            calls.append(1)
            return _orig(*a, **k)

        served.setattr(msa_attention_lse, name, spy)
    got = _run(args, pps, served, "pair+rows", msa_dcp.DECODE_PAIR_STEP_WIDTHS)
    assert calls, "the paired work list must sort its sets"
    _same(ref, got)


@pytest.mark.parametrize("reqs,pool", [(2, 12), (8, 12), (12, 10), (16, 12)])
def test_pair_ids_lean_starts_same_bits(served, reqs, pool):
    """Paired calls whose work list carries the pages (`token_base`) copy them
    with `_DECODE_LEAN_STARTS` (union words read past a group's pages, only
    the copies predicated): the bits of the call without it and of the
    unpaired call (16 / 64 / 96 / 128 tokens; 96 closes its steps with a set
    of 4; the paired one-call lse comes without its unit axis)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    rows = 512
    args = _inputs(np.random.default_rng(reqs * 11 + pool), 2, 4, reqs, rows, pool)
    base = jnp.asarray((np.arange(reqs * 8) // 8) * rows, jnp.int32)
    ids, lse_ranks = [], []
    orig = msa_attention_lse._attention_call

    def spy(*a, **k):
        ids.append(k.get("pair_ids", False))
        res = orig(*a, **k)
        lse_ranks.append(res[1].ndim)
        return res

    served.setattr(msa_attention_lse, "_attention_call", spy)

    def run(opt, widths, lean):
        served.setattr(msa_attention_lse, "_DECODE_LEAN_STARTS", lean)
        if opt:
            served.setenv(msa_attention_lse.DECODE_OPT_ENV, opt)
        else:
            served.delenv(msa_attention_lse.DECODE_OPT_ENV, raising=False)
        jax.clear_caches()
        q, kv, sel, local, limit, table, sc = args
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
            scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
            step_widths=widths, token_base=base, row_words=rows,
        )  # fmt: skip

    ref = run("", msa_dcp.DECODE_STEP_WIDTHS, False)
    off = run("pair+rows", msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE, False)
    ids.clear()
    lse_ranks.clear()
    on = run("pair+rows", msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE, True)
    assert ids and all(ids), "the paired call must take the work list's pages"
    assert lse_ranks == [3], "the paired one-call lse has no unit axis"
    _same(ref, on)
    _same(off, on)


def _run_ids(args, reqs, rows, monkeypatch):
    """The served paired one-call call on a work list carrying its pages."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+rows")
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    base = jnp.asarray((np.arange(reqs * 8) // 8) * rows, jnp.int32)
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
        step_widths=msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE, token_base=base,
        row_words=rows,
    )  # fmt: skip


@pytest.mark.parametrize(
    "reqs,pool",
    [
        (16, 12),  # 128 tokens: 16-tile steps, 2 sets a step
        (20, 12),  # 160 tokens: 2 sets of 8 + a closing set of 4
        (24, 30),  # 192 tokens, wide pools: sets wider than the one before
    ],
)
def test_pair_ids_starts_in_body_same_bits(served, reqs, pool):
    """`_DECODE_STARTS_IN_BODY_MIN_TOKENS` (a set's copies start at the end
    of the width body two sets before, ring of 3 sets) and
    `_DECODE_SCALE_ROWS_MIN_TOKENS` (only a page's KV-head scale rows) keep
    the bits of the call without them; scale rows of the wrong KV head are
    caught."""
    rows = 512
    args = _inputs(np.random.default_rng(reqs * 13 + pool), 2, 4, reqs, rows, pool)
    seen = []
    orig = msa_attention_lse._pair_loop

    def spy(*a, **k):
        seen.append((k["starts_in_body"], k["scale_row0"] is not None))
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_pair_loop", spy)
    ref = _run_ids(args, reqs, rows, served)
    assert seen and not any(any(x) for x in seen), seen
    served.setattr(msa_attention_lse, "_DECODE_STARTS_IN_BODY_MIN_TOKENS", 64)
    served.setattr(msa_attention_lse, "_DECODE_SCALE_ROWS_MIN_TOKENS", 64)
    seen.clear()
    got = _run_ids(args, reqs, rows, served)
    assert seen and all(all(x) for x in seen), seen
    _same(ref, got)

    def wrong_head(*a, **k):
        row0 = k["scale_row0"]
        k["scale_row0"] = lambda h: (row0(h) + 2) % 4
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_pair_loop", wrong_head)
    bad = _run_ids(args, reqs, rows, served)
    assert not np.array_equal(np.asarray(ref[0]), np.asarray(bad[0]))


def test_pair_tail_unsorted_same_bits(served):
    """Without the work-list kernel (no sorted sets), a step's last 2 tiles
    store their rows as one set after the sets of 4 (18-tile steps)."""
    served.delenv(msa_attention_lse.WORK_LIST_KERNEL_ENV)
    args = _inputs(np.random.default_rng(18), 2, 4, 18, 300, 6)
    ref = _run(args, 32, served, "")
    got = _run(args, 32, served, "pair+rows")
    _same(ref, got)


def _run_one_call(served, args, reqs, rows, ids, **patch):
    for name, value in patch.items():
        served.setattr(msa_attention_lse, name, value)
    served.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+rows")
    jax.clear_caches()
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    q, kv, sel, local, limit, table, sc = args
    kw = {}
    if ids:
        kw = dict(
            token_base=jnp.asarray((np.arange(reqs * 8) // 8) * rows, jnp.int32),
            row_words=rows,
        )
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
        step_widths=msa_dcp.DECODE_PAIR_STEP_WIDTHS, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("reqs", [8, 12, 16, 22])
def test_qk_ahead_same_bits(served, reqs):
    """Lean paired sets from `_DECODE_QK_AHEAD_MIN_TOKENS` issue each tile's QK
    dot `_DECODE_QK_AHEAD` tiles ahead of its softmax and p @ v: the bits of
    one tile at a time (64 tokens: below the gate, off)."""
    rows = 512
    args = _inputs(np.random.default_rng(reqs * 17), 4, 16, reqs, rows, 12)
    seen = []
    orig = msa_attention_lse._pair_loop

    def spy(*a, **k):
        seen.append(k["qk_ahead"])
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_pair_loop", spy)
    ref = _run_one_call(served, args, reqs, rows, True, _DECODE_QK_AHEAD=0)
    on = reqs * 8 >= msa_attention_lse._DECODE_QK_AHEAD_MIN_TOKENS
    assert seen and all(x == on for x in seen), seen
    for ahead in (1, 3):
        _same(ref, _run_one_call(
            served, args, reqs, rows, True, _DECODE_QK_AHEAD=ahead
        ))  # fmt: skip


# 4-bit max-free decode calls run p @ v as a chain of per-page dots
# (`msa_attention_lse.DECODE_PRECISION`): every decode call takes the lever,
# paired and unpaired calls keep each other's bits, and the output stays
# within bf16 rounding of the call without it.
def _spy_precision(monkeypatch):
    seen = []
    orig = msa_attention_lse._attention_call

    def spy(*a, **k):
        seen.append(k.get("precision", frozenset()))
        return orig(*a, **k)

    monkeypatch.setattr(msa_attention_lse, "_attention_call", spy)
    return seen


@pytest.mark.parametrize("opt", ["", "pair+rows"])
def test_decode_calls_take_the_chain(served, opt):
    seen = _spy_precision(served)
    _run(_inputs(np.random.default_rng(1), 2, 4, 8, 512, 12), 16, served, opt)
    assert seen and all(msa_attention_lse.DECODE_PRECISION <= p for p in seen), seen


@pytest.mark.parametrize(
    "reqs,pool,pps", [(8, 12, 16), (16, 12, 16), (24, 14, 24), (4, 40, 32)]
)
def test_chain_paired_same_bits_close_to_unchained(served, reqs, pool, pps):
    args = _inputs(np.random.default_rng(reqs * 3 + pool), 2, 16, reqs, 640, pool)
    paired = _run(args, pps, served, "pair+rows")
    _same(_run(args, pps, served, ""), paired)
    served.setattr(msa_attention_lse, "DECODE_PRECISION", frozenset())
    unchained = _run(args, pps, served, "pair+rows")
    out, ref = (np.asarray(x[0], np.float32) for x in (paired, unchained))
    assert np.max(np.abs(out - ref)) <= 1e-2 * np.max(np.abs(ref))
    np.testing.assert_allclose(
        np.asarray(paired[1]), np.asarray(unchained[1]), rtol=1e-5, atol=1e-5
    )
    jax.clear_caches()


# TPU_MINIMAX_M3_MSA_DECODE_QK8_MIN_TOKENS: decode calls from that many tokens
# take fp8 queries and keys into the QK dot ("qk8"), smaller calls and the
# default (0) do not; the output stays close to the bf16-query call's.
@pytest.mark.parametrize(
    "min_tokens,reqs,qk8", [(0, 16, False), (128, 8, False), (128, 16, True)]
)
def test_decode_qk8_from_min_tokens(served, min_tokens, reqs, qk8):
    served.setenv(msa_attention_lse.DECODE_QK8_ENV, str(min_tokens))
    seen = _spy_precision(served)
    args = _inputs(np.random.default_rng(reqs), 2, 4, reqs, 512, 12)
    _run(args, 16, served, "pair+rows")
    assert seen and all(("qk8" in p) == qk8 for p in seen), seen
    assert msa_attention_lse.decode_fp8_queries() == (min_tokens > 0)


def test_decode_qk8_close_to_bf16_queries(served):
    args = _inputs(np.random.default_rng(24), 2, 16, 24, 640, 14)
    served.setenv(msa_attention_lse.DECODE_QK8_ENV, "128")
    fp8 = _run(args, 16, served, "pair+rows")
    served.delenv(msa_attention_lse.DECODE_QK8_ENV)
    bf16 = _run(args, 16, served, "pair+rows")
    out, ref = (np.asarray(x[0], np.float32) for x in (fp8, bf16))
    assert not np.array_equal(out, ref), "qk8 must reach the decode call"
    assert np.max(np.abs(out - ref)) <= 2e-2 * np.max(np.abs(ref))
    lse, lse_ref = (np.asarray(x[1], np.float32) for x in (fp8, bf16))
    live = np.isfinite(lse_ref)
    assert np.max(np.abs(lse - lse_ref)[live]) <= 1e-2
    jax.clear_caches()


@pytest.mark.parametrize(
    "reqs,starts_in_body",
    [
        (12, False),  # 96 tokens: 12 tiles a head, q blocks by the pipeline
        (16, False),  # 128 tokens: whole sets, q copied by the call
        (20, True),  # 160 tokens: q copied by the call, copies started in body
    ],
)
def test_head_pairs_same_bits(served, reqs, starts_in_body):
    """Lean one-call calls run several KV heads a grid step
    (`_DECODE_HEADS_PER_STEP`): the bits of one head a step (whose last set
    holds 4 tiles at 96 / 160 tokens)."""
    rows = 512
    args = _inputs(np.random.default_rng(reqs * 19), 4, 16, reqs, rows, 12)
    if starts_in_body:
        served.setattr(msa_attention_lse, "_DECODE_STARTS_IN_BODY_MIN_TOKENS", 64)
        served.setattr(msa_attention_lse, "_DECODE_SCALE_ROWS_MIN_TOKENS", 64)
    seen = []
    orig = msa_attention_lse._kernel

    def spy(*a, **k):
        seen.append(k["heads_per_step"])
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_kernel", spy)
    ref = _run_one_call(served, args, reqs, rows, True, _DECODE_HEADS_PER_STEP=1)
    assert seen and set(seen) == {1}, seen
    for heads in (2, 4):
        seen.clear()
        got = _run_one_call(
            served, args, reqs, rows, True, _DECODE_HEADS_PER_STEP=heads
        )
        assert seen and set(seen) == {heads}, seen
        _same(ref, got)


@pytest.mark.parametrize(
    "reqs,starts_in_body,live",
    [
        (8, False, 8),
        (12, True, 12),
        (8, False, 2),  # 6 requests with no page: a wide set of mostly empty tiles
    ],
)
def test_wide_sets_one_at_a_time_same_bits(served, reqs, starts_in_body, live):
    """Lean paired sets whose largest tile holds more pages than the 12-page
    width run their tiles one at a time at the full width (`_pair_loop`
    `cap`), beside sets at the narrower widths: the bits of the unpaired call
    (64 / 96 tokens; every other request's rows keep only 3 pages; requests
    with no page here write zeros and lse -inf, also inside a wide set)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    rows = 512
    q, kv, sel, local, limit, table, sc = _inputs(
        np.random.default_rng(reqs * 23), 4, 16, reqs, rows, 16
    )
    sel = np.asarray(sel).copy()
    for t in range(8, reqs * 8, 16):  # odd requests: every row the first's 3 pages
        sel[t : t + 8, :, :3] = sel[t, :, :3]
        sel[t : t + 8, :, 3:] = -1
    sel[16:24] = -1  # a request with no page here
    sel[live * 8 :] = -1
    unions = [
        len(set(sel[t : t + 8, h].ravel()) - {-1})
        for t in range(0, reqs * 8, 8)
        for h in range(4)
    ]
    assert max(unions) > 12 and min(unions) == 0, unions
    args = (q, kv, jnp.asarray(sel), local, limit, table)
    if starts_in_body:
        served.setattr(msa_attention_lse, "_DECODE_STARTS_IN_BODY_MIN_TOKENS", 64)
        served.setattr(msa_attention_lse, "_DECODE_SCALE_ROWS_MIN_TOKENS", 64)
    base = jnp.asarray((np.arange(reqs * 8) // 8) * rows, jnp.int32)

    def run(opt, widths):
        if opt:
            served.setenv(msa_attention_lse.DECODE_OPT_ENV, opt)
        else:
            served.delenv(msa_attention_lse.DECODE_OPT_ENV, raising=False)
        jax.clear_caches()
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            *args, sm_scale=D**-0.5, block_q=8, scale_cache=sc, interpret=True,
            head_major=True, pages_per_step=16, step_widths=widths,
            token_base=base, row_words=rows,
        )  # fmt: skip

    ref = run("", msa_dcp.DECODE_STEP_WIDTHS)
    _same(ref, run("pair+rows", msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE))
