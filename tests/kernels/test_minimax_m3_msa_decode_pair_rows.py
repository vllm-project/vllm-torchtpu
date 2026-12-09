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
table streamed into an SMEM row ring, `_pair_loop` ``rows``), and its ``quad``
(four tiles at a time, rows or not), give the bits
of the served unpaired decode call, with the served 4-bit levers (max-free,
MXU mask, K1, K16 defaults), one call over both KV heads and the work-list
kernel, on tables large enough for the row windows and on small ones."""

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


def _run(args, pps, monkeypatch, opt):
    if opt:
        monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, opt)
    else:
        monkeypatch.delenv(msa_attention_lse.DECODE_OPT_ENV, raising=False)
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=pps,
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
    ],
)
def test_pair_rows_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):
    args = _inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "")
    for opt in ("pair+rows", "pair+quad+rows", "pair+quad"):
        _same(ref, _run(args, pps, served, opt))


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
    assert msa_attention_lse.decode_pair() and msa_attention_lse.decode_pair_rows(512)
    assert msa_attention_lse.decode_opt() == {"pair": True, "rows": True}
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair")
    assert msa_attention_lse.decode_pair() and not msa_attention_lse.decode_pair_rows(8)
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "rows")
    assert not msa_attention_lse.decode_pair_rows(8)


def test_pair_rows_limit_parse(monkeypatch):
    """``rows=<n>`` streams the table rows only up to n tokens; ``from=<n>``
    moves where widths / pps start (`msa_dcp.decode_opt_for`)."""
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    monkeypatch.setenv(
        msa_attention_lse.DECODE_OPT_ENV, "pair+rows=96+widths=4/8/16+from=65"
    )
    assert msa_attention_lse.decode_pair_rows(96)
    assert not msa_attention_lse.decode_pair_rows(128)
    assert msa_attention_lse.decode_opt() == {
        "pair": True, "rows": 96, "step_widths": (4, 8, 16), "min_tokens": 65,
    }  # fmt: skip
    assert not msa_attention_lse.decode_quad(512)
    assert msa_dcp.decode_opt_for(64) == {}
    assert msa_dcp.decode_opt_for(72)["step_widths"] == (4, 8, 16)
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+quad=128+widths=4/8/16")
    assert msa_attention_lse.decode_quad(128) and not msa_attention_lse.decode_quad(96)
    assert msa_dcp.decode_opt_for(128) == {}
    assert msa_dcp.decode_opt_for(136)["step_widths"] == (4, 8, 16)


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
    "heads,hg,reqs,pages_per_seq,pool,pps",
    [
        (2, 4, 8, 512, 12, 16),  # table 4096 words: 2 x 4-tile steps
        (2, 16, 4, 640, 40, 32),  # served geometry, wide pools: 2-group tiles
    ],
)
def test_pair_tcopy_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):
    """``tcopy`` (the table's front copied into SMEM instead of the whole
    table scalar-prefetched) and ``tiles`` (more tiles a grid step) read the
    same pages into the same slots: the served call's bits."""
    args = _inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "")
    orig = msa_attention_lse._pair_loop

    def checked(*a, rows=None, table_copy=None, **k):
        assert rows is None and table_copy is not None, "tcopy must copy the table"
        return orig(*a, rows=rows, table_copy=table_copy, **k)

    served.setattr(msa_attention_lse, "_pair_loop", checked)
    for opt in ("pair+quad+tcopy", "pair+quad+tcopy+tiles=32"):
        _same(ref, _run(args, pps, served, opt))
