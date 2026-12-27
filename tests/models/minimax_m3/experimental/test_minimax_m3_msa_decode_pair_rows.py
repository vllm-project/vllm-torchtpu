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
"""msa_decode_opt=pair+rows (paired decode tiles with the page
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

from tests.models.minimax_m3.experimental.d_tree import pin_d_tree
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse,
    msa_fp4,
)

TOPK = 16
D = 128
PAGE = 128


def _inputs(rng, heads, hg, reqs, pages_per_seq, pool, wide=()):
    """8-row requests; each request's rows pick from a pool of `pool` of its
    `pages_per_seq` page keys (as served: a request's rows share most
    blocks). The table maps key -> page and is ``reqs * pages_per_seq``
    long (>= one 16-row window of 2048 words when pages_per_seq is big).
    Requests in `wide` pick from 4x the pool, every row 16 keys (tiles of
    more than one 16-page group)."""
    tokens = reqs * 8
    keys = reqs * pages_per_seq
    pools_n = [4 * pool if r in wide else pool for r in range(reqs)]
    pages = min(keys, sum(pools_n) + 8)
    # Keys a request may select map to distinct pages; the rest to page 0.
    table = np.zeros(keys, np.int32)
    seq = np.arange(tokens) // 8
    sel = np.full((tokens, heads, TOPK), -1, np.int32)
    perm = rng.permutation(pages)
    at = 0
    pools = []
    for r in range(reqs):
        p = np.sort(rng.choice(pages_per_seq, pools_n[r], replace=False))
        table[r * pages_per_seq + p] = perm[at : at + pools_n[r]] % pages
        at += pools_n[r]
        pools.append(r * pages_per_seq + p)
    for t in range(tokens):
        for h in range(heads):
            n = TOPK if seq[t] in wide else rng.integers(1, min(pool, TOPK) + 1)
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


# Tests of D-only paths take only the "d" levers.
_D_ONLY = pytest.mark.parametrize("served", ["d"], indirect=True)


@pytest.fixture(params=["p", "d"])
def served(request, monkeypatch):
    """The served c48 / c64 4-bit decode levers ("d": plus the D decode
    tree's decode paths)."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    for k, v in (
        (msa_attention_lse.K1_SLOT, "split16+w56"),
        (msa_attention_lse.K16_SLOT, "1"),
        (msa_attention_lse.ONE_CALL_SLOT, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_SLOT, "1"),
    ):
        model_plan.pin_value(k, v, monkeypatch)
    if request.param == "d":
        pin_d_tree(monkeypatch)
    return monkeypatch


def _run(args, pps, monkeypatch, opt, step_widths=None):
    if opt:
        model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, opt, monkeypatch)
    else:
        model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, None, monkeypatch)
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


@_D_ONLY
def test_decode_q_manual_same_bits(served):
    """128+-token paired calls copy their query blocks themselves
    (`_DECODE_Q_MANUAL`): the same bits as the pipeline's block copies."""
    args = _inputs(np.random.default_rng(7), 2, 4, 16, 512, 12)
    served.setattr(msa_attention_lse, "_DECODE_Q_MANUAL", False)
    ref = _run(args, 16, served, "pair+rows")
    served.setattr(msa_attention_lse, "_DECODE_Q_MANUAL", True)
    _same(ref, _run(args, 16, served, "pair+rows"))


@_D_ONLY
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
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "pair+rows", monkeypatch)
    assert msa_attention_lse.decode_pair() and msa_attention_lse.decode_pair_rows()
    assert msa_attention_lse.decode_opt() == {"pair": True, "rows": True}
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "pair", monkeypatch)
    assert msa_attention_lse.decode_pair() and not msa_attention_lse.decode_pair_rows()
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "rows", monkeypatch)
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


@_D_ONLY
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
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

    args = _inputs(np.random.default_rng(reqs * 7 + pool), 2, 4, reqs, 512, pool)
    ref = _run(args, pps, served, "", msa_dcp.DECODE_STEP_WIDTHS)
    calls = []
    # v1 or v2 work lists (`_WORK_LIST_V2`): either sorts the sets.
    for name in ("_sorted_step_starts", "_sorted_step_groups"):
        orig = getattr(msa_attention_lse, name)

        def spy(*a, _orig=orig, **k):
            calls.append(1)
            return _orig(*a, **k)

        served.setattr(msa_attention_lse, name, spy)
    got = _run(args, pps, served, "pair+rows", msa_dcp.DECODE_PAIR_STEP_WIDTHS)
    assert calls, "the paired work list must sort its sets"
    _same(ref, got)


@_D_ONLY
@pytest.mark.parametrize(
    "reqs,wide",
    [
        (6, (2,)),  # 48 tokens: 4 KV heads' 24 tiles one step, 1 wide tile a head
        (8, (0, 5)),  # 64 tokens: 32 tiles one step, 2 wide tiles a head
        (16, (15,)),  # 128 tokens: a head's 16 tiles a step, the last one wide
    ],
)
def test_pair_sorted_mixed_steps_same_bits(served, reqs, wide):
    """A paired step with a tile of two groups runs its one-group tiles first, in
    sets (`_sorted_step_starts`, `_pair_loop`), and the wide tile's groups one by
    one: the bits of the unpaired call."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

    rows = 512
    args = _inputs(np.random.default_rng(reqs * 13), 4, 16, reqs, rows, 6, wide)
    base = jnp.asarray((np.arange(reqs * 8) // 8) * rows, jnp.int32)
    sel = np.asarray(args[2])
    for r in wide:  # the wide requests' tiles hold more than one 16-page group
        assert len(np.unique(sel[r * 8 : r * 8 + 8, 0])) > 16
    sets = []
    orig = msa_attention_lse._pair_loop

    def spy(*a, **k):
        sets.append(k.get("sorted_sets"))
        return orig(*a, **k)

    def run(opt, widths):
        if opt:
            model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, opt, served)
        else:
            model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, None, served)
        jax.clear_caches()
        q, kv, sel, local, limit, table, sc = args
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
            scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
            step_widths=widths, token_base=base, row_words=rows,
        )  # fmt: skip

    ref = run("", msa_dcp.DECODE_STEP_WIDTHS)
    served.setattr(msa_attention_lse, "_pair_loop", spy)
    got = run("pair+rows", msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE)
    assert sets == [True], "the paired call must run sorted sets"
    _same(ref, got)


@_D_ONLY
@pytest.mark.parametrize("reqs,pool", [(2, 12), (8, 12), (12, 10), (16, 12)])
def test_pair_ids_lean_starts_same_bits(served, reqs, pool):
    """Paired calls whose work list carries the pages (`token_base`) copy them
    with `_DECODE_LEAN_STARTS` (union words read past a group's pages, only
    the copies predicated): the bits of the call without it and of the
    unpaired call (16 / 64 / 96 / 128 tokens; 96 closes its steps with a set
    of 4; the paired one-call lse comes without its unit axis)."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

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
            model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, opt, served)
        else:
            model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, None, served)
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


@_D_ONLY
def test_pair_tail_unsorted_same_bits(served):
    """Without the work-list kernel (no sorted sets), a step's last 2 tiles
    store their rows as one set after the sets of 4 (18-tile steps)."""
    model_plan.pin_value(msa_attention_lse.WORK_LIST_KERNEL_SLOT, None, served)
    args = _inputs(np.random.default_rng(18), 2, 4, 18, 300, 6)
    ref = _run(args, 32, served, "")
    got = _run(args, 32, served, "pair+rows")
    _same(ref, got)


def test_decode_heads_per_step_policy():
    """Heads of up to 4 tiles keep one KV head a grid step; of 5-8 the most
    heads whose tiles fit `DECODE_TILES_PER_STEP`; larger heads the most
    whose tiles fill whole sets."""
    hps = msa_attention_lse.decode_heads_per_step
    assert [hps(t, 4) for t in (2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 64)] == [
        1, 1, 4, 4, 4, 4, 2, 2, 2, 2, 1, 1
    ]
    assert hps(6, 2) == 2


def _run_one_call(served, args, reqs, rows, ids, **patch):
    for name, value in patch.items():
        served.setattr(msa_attention_lse, name, value)
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "pair+rows", served)
    jax.clear_caches()
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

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


@_D_ONLY
@pytest.mark.parametrize("ids", [False, True])
@pytest.mark.parametrize("reqs", [6, 8, 12, 16])
def test_heads_per_step_same_bits(served, reqs, ids):
    """Paired one-call calls take several KV heads' tiles a grid step
    (`decode_heads_per_step`; 4 KV heads at 48 / 64 / 96 / 128 tokens, q
    copied by the call at 128): the bits of one head a step, with the table
    rows streamed or the pages from the work list."""
    rows = 512
    args = _inputs(np.random.default_rng(reqs * 13 + ids), 4, 16, reqs, rows, 10)
    steps = []
    orig = msa_attention_lse._attention_call

    def spy(*a, **k):
        steps.append(a[9][2])  # tiles per grid step
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_attention_call", spy)
    policy = msa_attention_lse.decode_heads_per_step
    ref = _run_one_call(
        served, args, reqs, rows, ids, decode_heads_per_step=lambda t, h, body: 1
    )
    got = _run_one_call(served, args, reqs, rows, ids, decode_heads_per_step=policy)
    assert steps == [reqs, reqs * policy(reqs, 4)]
    assert steps[1] > steps[0]
    _same(ref, got)


@_D_ONLY
def test_heads_per_step_needs_sorted_work_list(served):
    """Without the work-list kernel (unsorted sets) a paired one-call call
    keeps one KV head a grid step."""
    model_plan.pin_value(msa_attention_lse.WORK_LIST_KERNEL_SLOT, "0", served)
    args = _inputs(np.random.default_rng(4), 4, 16, 6, 512, 10)
    steps = []
    orig = msa_attention_lse._attention_call

    def spy(*a, **k):
        steps.append(a[9][2])
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_attention_call", spy)
    ref = _run(args, 16, served, "")
    got = _run_one_call(served, args, 6, 512, False)
    assert steps[-1] == 6, steps
    _same(ref, got)


@_D_ONLY
@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize("reqs", [6, 8, 12, 16])
def test_small_sets_same_bits(served, reqs, lean):
    """msa_decode_small_sets: paired one-call calls of 48 / 64 /
    96 / 128 tokens run 4-tile sets without lean sets on the narrow widths (2
    KV heads a grid step at 48; at 128 the whole table and several-set heads),
    or with lean sets (msa_decode_small_sets_lean): the bits of
    the default 8-tile lean call on the wide widths."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_dcp

    rows = 512
    tokens = reqs * 8
    args = _inputs(np.random.default_rng(reqs * 19), 4, 16, reqs, rows, 12)
    sets = []
    orig = msa_attention_lse._attention_call

    def spy(*a, **k):
        sets.append(k.get("pair"))
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_attention_call", spy)

    def run(small, widths):
        model_plan.pin_value(msa_attention_lse.DECODE_SMALL_SETS_SLOT, small, served)
        model_plan.pin_value(
            msa_attention_lse.DECODE_SMALL_SETS_LEAN_SLOT, small if lean else "", served
        )
        model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "pair+rows", served)
        jax.clear_caches()
        q, kv, sel, local, limit, table, sc = args
        return msa_attention_lse.msa_sparse_attention_lse_heads(
            q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
            scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
            step_widths=widths, token_base=jnp.asarray(
                (np.arange(tokens) // 8) * rows, jnp.int32
            ), row_words=rows,
        )  # fmt: skip

    ref = run("", msa_dcp.DECODE_PAIR_STEP_WIDTHS_LARGE)
    assert msa_attention_lse.decode_small_sets(tokens) is False
    got = run(f"{tokens}-{tokens}", msa_dcp.DECODE_PAIR_STEP_WIDTHS)
    assert msa_attention_lse.decode_small_sets(tokens)
    assert msa_attention_lse.decode_lean(tokens) is lean
    assert not msa_attention_lse.decode_wide_widths(tokens)
    assert sets == [8, 4], sets
    _same(ref, got)


def test_work_list_in_call_intervals(monkeypatch):
    """msa_decode_work_list_in_call names the token counts whose
    calls build their work list in the call."""
    slot = msa_attention_lse.WORK_LIST_IN_CALL_SLOT
    model_plan.pin_value(slot, "16-32;64-64;256-512", monkeypatch)
    in_call = msa_attention_lse.decode_work_list_in_call
    got = [in_call(t) for t in (16, 32, 48, 64, 96, 512)]
    assert got == [True, True, False, True, False, True]
    model_plan.pin_value(slot, "", monkeypatch)
    assert not msa_attention_lse.decode_work_list_in_call(16)
    for bad in ("64-32", "16-32;x"):
        model_plan.pin_value(slot, bad, monkeypatch)
        with pytest.raises(ValueError):
            msa_attention_lse.decode_work_list_in_call(16)


@_D_ONLY
@pytest.mark.parametrize(
    "reqs,wide", [(2, ()), (6, ()), (8, (0, 5)), (16, ()), (18, (3,)), (24, ())]
)
def test_work_list_in_call_same_bits(served, reqs, wide):
    """Paired one-call calls whose work list carries the pages build it in
    the attention call (`_DECODE_WORK_LIST_IN_CALL`), not in a kernel of its
    own: the same bits (16 .. 192 tokens, q copied by the call from 128, tiles
    of two groups, steps of several KV heads and of one)."""
    rows = 512
    rng = np.random.default_rng(reqs * 7 + len(wide))
    args = _inputs(rng, 4, 16, reqs, rows, 6, wide)
    kernels = []
    orig = msa_attention_lse._packed_work_kernel

    def spy(*a, **k):
        kernels.append(k.get("table_rows") is not None)
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_packed_work_kernel", spy)
    model_plan.pin_value(msa_attention_lse.WORK_LIST_IN_CALL_SLOT, "1-512", served)
    ref = _run_one_call(served, args, reqs, rows, True, _DECODE_WORK_LIST_IN_CALL=False)
    assert kernels == [True], kernels
    kernels.clear()
    got = _run_one_call(served, args, reqs, rows, True, _DECODE_WORK_LIST_IN_CALL=True)
    assert kernels == [], "the call builds its work list itself"
    _same(ref, got)


@_D_ONLY
@pytest.mark.parametrize("reqs", [6, 12, 16, 22])
def test_qk_ahead_same_bits(served, reqs):
    """Lean paired sets issue each tile's QK dot `_DECODE_QK_AHEAD` tiles ahead
    of its softmax and p @ v: the bits of one tile at a time."""
    rows = 512
    args = _inputs(np.random.default_rng(reqs * 17), 4, 16, reqs, rows, 12)
    ref = _run_one_call(served, args, reqs, rows, True, _DECODE_QK_AHEAD=0)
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


@_D_ONLY
@pytest.mark.parametrize("opt", ["", "pair+rows"])
def test_decode_calls_take_the_chain(served, opt):
    seen = _spy_precision(served)
    _run(_inputs(np.random.default_rng(1), 2, 4, 8, 512, 12), 16, served, opt)
    assert seen and all(msa_attention_lse.DECODE_PRECISION <= p for p in seen), seen


@_D_ONLY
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


# msa_decode_qk8_min_tokens: decode calls from that many tokens
# take fp8 queries and keys into the QK dot ("qk8"), smaller calls and the
# default (0) do not; the output stays close to the bf16-query call's.
@_D_ONLY
@pytest.mark.parametrize(
    "min_tokens,reqs,qk8", [(0, 16, False), (128, 8, False), (128, 16, True)]
)
def test_decode_qk8_from_min_tokens(served, min_tokens, reqs, qk8):
    model_plan.pin_value(msa_attention_lse.DECODE_QK8_SLOT, str(min_tokens), served)
    seen = _spy_precision(served)
    args = _inputs(np.random.default_rng(reqs), 2, 4, reqs, 512, 12)
    _run(args, 16, served, "pair+rows")
    assert seen and all(("qk8" in p) == qk8 for p in seen), seen
    assert msa_attention_lse.decode_fp8_queries() == (min_tokens > 0)


@_D_ONLY
def test_decode_qk8_close_to_bf16_queries(served):
    args = _inputs(np.random.default_rng(24), 2, 16, 24, 640, 14)
    model_plan.pin_value(msa_attention_lse.DECODE_QK8_SLOT, "128", served)
    fp8 = _run(args, 16, served, "pair+rows")
    model_plan.pin_value(msa_attention_lse.DECODE_QK8_SLOT, None, served)
    bf16 = _run(args, 16, served, "pair+rows")
    out, ref = (np.asarray(x[0], np.float32) for x in (fp8, bf16))
    assert not np.array_equal(out, ref), "qk8 must reach the decode call"
    assert np.max(np.abs(out - ref)) <= 2e-2 * np.max(np.abs(ref))
    lse, lse_ref = (np.asarray(x[1], np.float32) for x in (fp8, bf16))
    live = np.isfinite(lse_ref)
    assert np.max(np.abs(lse - lse_ref)[live]) <= 1e-2
    jax.clear_caches()


@_D_ONLY
@pytest.mark.parametrize(
    "heads,hg,reqs,pages_per_seq,pool,pps,opt",
    [
        (2, 4, 8, 512, 12, 16, "pair+tcopy"),  # table 4096 words, 2 x 4-tile steps
        (2, 16, 4, 640, 40, 32, "pair+tcopy"),  # served geometry: 2-group tiles
        (2, 4, 16, 512, 12, 16, "pair+rows+tcopy"),  # 128 tokens: past rows
        (2, 4, 18, 300, 6, 32, "pair+rows+tcopy"),  # 144 tokens, 2 sets of 8 + 2
    ],
)
def test_pair_tcopy_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps, opt):
    """``tcopy`` (the table's front copied into SMEM instead of the whole
    table scalar-prefetched) reads the same pages into the same slots: the
    served call's bits."""
    args = _inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "")
    orig = msa_attention_lse._pair_loop
    seen = []

    def checked(*a, rows=None, table_copy=None, **k):
        seen.append(table_copy is not None)
        assert rows is None and table_copy is not None, "tcopy must copy the table"
        return orig(*a, rows=rows, table_copy=table_copy, **k)

    served.setattr(msa_attention_lse, "_pair_loop", checked)
    _same(ref, _run(args, pps, served, opt))
    assert seen and all(seen)


@_D_ONLY
def test_pair_tcopy_mutation_detected(served):
    """A front copy one table row short misses the largest keys' pages."""
    import inspect
    import types

    args = _inputs(np.random.default_rng(1612), 2, 4, 16, 512, 12)
    ref = _run(args, 16, served, "")
    src = inspect.getsource(msa_attention_lse)
    old = "rows_n = (words + _TABLE_ROW - 1) // _TABLE_ROW"
    assert src.count(old) == 1
    mod = types.ModuleType(msa_attention_lse.__name__ + "_mutant")
    mod.__package__ = msa_attention_lse.__package__
    mod.__file__ = msa_attention_lse.__file__
    new = "rows_n = jnp.maximum((words - 1) // _TABLE_ROW, 0)"
    exec(compile(src.replace(old, new), mod.__file__, "exec"), mod.__dict__)
    mod.MAX_FREE, mod.MXU_MASK = True, True  # the `served` levers
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "pair+tcopy", served)
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    got = mod.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
    )  # fmt: skip
    assert any(
        not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref, got)
    )
    # The unmutated module under the same levers gives the served bits.
    _same(ref, _run(args, 16, served, "pair+tcopy"))


@_D_ONLY
def test_pair_tcopy_parse_and_off_paths(served):
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "pair+rows+tcopy", served)
    assert msa_attention_lse.decode_opt() == {"pair": True, "rows": True, "tcopy": True}
    assert msa_attention_lse.decode_table_copy()
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, "tcopy", served)
    assert not msa_attention_lse.decode_table_copy()
    # Below `_PAIR_TABLE_MIN_TOKENS` with ``rows`` the rows stream (no tcopy);
    # a work list that carries the pages (`token_base`) reads no table.
    args = _inputs(np.random.default_rng(7), 2, 4, 8, 512, 12)
    seen = []
    orig = msa_attention_lse._pair_loop

    def spy(*a, table_copy=None, **k):
        seen.append(table_copy is not None)
        return orig(*a, table_copy=table_copy, **k)

    served.setattr(msa_attention_lse, "_pair_loop", spy)
    _run(args, 16, served, "pair+rows+tcopy")
    q, kv, sel, local, limit, table, sc = args
    msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=16,
        token_base=jnp.asarray((np.arange(64) // 8) * 512, jnp.int32), row_words=512,
    )  # fmt: skip
    assert seen == [False, False], seen
