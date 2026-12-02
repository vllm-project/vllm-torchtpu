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
"""TPU_MINIMAX_M3_MSA_DECODE_DIRECT_PAGES=1 (decode page ids resolved before
the kernel, `_kernel`'s `direct_pages`) and TPU_MINIMAX_M3_MSA_DECODE_ROW_SPAN=1 (a decode group's table-row window
copies only the rows its pages span, `_kernel`'s `row_span`) gives the bits
of the calls without them, unpaired, ``pair`` and ``pair+rows``, with the
served 4-bit decode levers; row-span window copies are smaller, and direct
pages scalar-prefetch the union's page ids instead of the table."""

import jax
import numpy as np
import pytest

from tests.kernels import test_minimax_m3_msa_decode_pair_rows as pr
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

served = pr.served


def _run(args, pps, monkeypatch, opt, span, direct=False):
    for env, on in (
        (msa_attention_lse.DECODE_ROW_SPAN_ENV, span),
        (msa_attention_lse.DECODE_DIRECT_PAGES_ENV, direct),
    ):
        if on:
            monkeypatch.setenv(env, on if isinstance(on, str) else "1")
        else:
            monkeypatch.delenv(env, raising=False)
    return pr._run(args, pps, monkeypatch, opt)


@pytest.mark.parametrize("span", ["1", "w2", "w4"])
@pytest.mark.parametrize("opt", ["", "pair+rows"])
@pytest.mark.parametrize(
    "heads,hg,reqs,pages_per_seq,pool,pps",
    [
        (2, 4, 8, 512, 12, 16),  # windows (table 4096 words), spans of 1-4 rows
        (2, 4, 6, 8, 8, 16),  # table under one window: row copies only
        (2, 16, 4, 640, 40, 32),  # served geometry, wide pools: 2-group tiles
        (2, 4, 5, 300, 6, 32),  # odd tile count (singles path), pps 32
        (2, 4, 8, 2048, 16, 32),  # served table rows (2048 a request): long spans
    ],
)
def test_row_span_same_bits(
    served, span, opt, heads, hg, reqs, pages_per_seq, pool, pps
):
    args = pr._inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, opt, False)
    got = _run(args, pps, served, opt, span)
    pr._same(ref, got)


def _row_copy_words(monkeypatch, args, pps, opt, span):
    """Sizes (words) of the table-row copies the traced call issues."""
    seen = []
    orig = msa_attention_lse.pltpu.make_async_copy

    def record(src, dst, sem):
        if len(dst.shape) == 1:  # SMEM row ring (page copies are 4D+)
            seen.append(int(dst.shape[0]))
        return orig(src, dst, sem)

    monkeypatch.setattr(msa_attention_lse.pltpu, "make_async_copy", record)
    try:
        _run(args, pps, monkeypatch, opt, span)
    finally:
        monkeypatch.setattr(msa_attention_lse.pltpu, "make_async_copy", orig)
    return seen


@pytest.mark.parametrize("opt", ["", "pair+rows"])
def test_row_span_copies_spanned_rows_only(served, opt):
    """Off: one copy of the whole `pps` x 128-word window; on: copies of
    1, 2, 4 .. `pps` rows (one per set bit), and no whole-window copy is
    left except the bit of a full span."""
    pps = 16
    args = pr._inputs(np.random.default_rng(1), 2, 4, 8, 512, 12)
    off = set(_row_copy_words(served, args, pps, opt, False))
    on = set(_row_copy_words(served, args, pps, opt, True))
    window = pps * msa_attention_lse._TABLE_ROW
    assert window in off, off
    bits = {n * msa_attention_lse._TABLE_ROW for n in (1, 2, 4, 8, 16)}
    assert bits <= on, on  # the per-bit window copies (and waits) are traced
    jax.clear_caches()


def test_row_span_flag(monkeypatch):
    monkeypatch.delenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, raising=False)
    assert not msa_attention_lse.decode_row_span()
    monkeypatch.setenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, "1")
    assert msa_attention_lse.decode_row_span()
    monkeypatch.setenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, "0")
    assert not msa_attention_lse.decode_row_span()
    monkeypatch.setenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, "w4")
    assert msa_attention_lse.decode_row_span() == 4
    monkeypatch.setenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, "w")
    with pytest.raises(ValueError):
        msa_attention_lse.decode_row_span()


def test_row_span_short_window_copies(served):
    """``w2``: two-row window copies (and the whole window for wider spans)."""
    pps = 16
    args = pr._inputs(np.random.default_rng(1), 2, 4, 8, 512, 12)
    on = set(_row_copy_words(served, args, pps, "pair+rows", "w2"))
    assert {2 * msa_attention_lse._TABLE_ROW, pps * msa_attention_lse._TABLE_ROW} <= on, on
    jax.clear_caches()


GEOMS = [
    (2, 4, 8, 512, 12, 16),
    (2, 4, 6, 8, 8, 16),  # table under one window (8-word rows)
    (2, 16, 4, 640, 40, 32),  # served geometry, wide pools: 2-group tiles
    (2, 4, 5, 300, 6, 32),  # odd tile count (singles path)
    (2, 4, 8, 2048, 16, 32),  # served table rows (2048 a request)
]


@pytest.mark.parametrize("opt", ["", "pair", "pair+rows"])
@pytest.mark.parametrize("heads,hg,reqs,pages_per_seq,pool,pps", GEOMS)
def test_direct_pages_same_bits(served, opt, heads, hg, reqs, pages_per_seq, pool, pps):
    args = pr._inputs(
        np.random.default_rng(reqs * 100 + pool + 1), heads, hg, reqs, pages_per_seq,
        pool,
    )  # fmt: skip
    ref = _run(args, pps, served, "pair+rows", False)  # the served call
    got = _run(args, pps, served, opt, False, direct=True)
    pr._same(ref, got)


def test_direct_pages_packed_table(served):
    """A packed (16-bit, two keys a word) table resolves the same pages."""
    from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

    q, kv, sel, local, limit, table, sc = pr._inputs(
        np.random.default_rng(9), 2, 4, 8, 512, 12
    )
    ref = _run((q, kv, sel, local, limit, table, sc), 16, served, "pair+rows", False)
    packed = page_table_lib.pack(table)
    got = _run((q, kv, sel, local, limit, packed, sc), 16, served, "pair", False, True)
    pr._same(ref, got)


def test_direct_pages_prefetch_union_not_table(served):
    """The paired call scalar-prefetches 4 operands, the 4th the union's
    page ids (int32, one a union slot), not the 4096-word table, and copies
    no table rows into SMEM."""
    args = pr._inputs(np.random.default_rng(5), 2, 4, 8, 512, 12)
    seen, rows = [], []
    orig_spec = msa_attention_lse.pltpu.PrefetchScalarGridSpec
    orig_copy = msa_attention_lse.pltpu.make_async_copy

    def record(*a, **k):
        seen.append(k["num_scalar_prefetch"])
        return orig_spec(*a, **k)

    def copy(src, dst, sem):
        if len(dst.shape) == 1:
            rows.append(dst.shape)
        return orig_copy(src, dst, sem)

    served.setattr(msa_attention_lse.pltpu, "PrefetchScalarGridSpec", record)
    served.setattr(msa_attention_lse.pltpu, "make_async_copy", copy)
    tables = []
    orig_call = msa_attention_lse.tight_vmem.pallas_call

    def call(kernel, **k):
        fn = orig_call(kernel, **k)

        def run(*ops):
            if k.get("name") == "minimax_m3_msa_sparse_attention_lse":
                tables.append(ops[1].shape)
            return fn(*ops)

        return run

    served.setattr(msa_attention_lse.tight_vmem, "pallas_call", call)
    _run(args, 16, served, "pair+rows", False, direct=True)
    assert seen == [4], seen
    assert not rows, rows
    assert tables and tables[0][0] != args[5].shape[0], tables
    jax.clear_caches()


def test_direct_pages_flag(monkeypatch):
    monkeypatch.delenv(msa_attention_lse.DECODE_DIRECT_PAGES_ENV, raising=False)
    assert not msa_attention_lse.decode_direct_pages()
    monkeypatch.setenv(msa_attention_lse.DECODE_DIRECT_PAGES_ENV, "1")
    assert msa_attention_lse.decode_direct_pages()


@pytest.mark.parametrize("ahead", ["4", "6"])
@pytest.mark.parametrize("heads,hg,reqs,pages_per_seq,pool,pps", GEOMS)
def test_rows_ahead_same_bits(served, ahead, heads, hg, reqs, pages_per_seq, pool, pps):
    """TPU_MINIMAX_M3_MSA_DECODE_ROWS_AHEAD: pair+rows row copies further
    ahead (a bigger row ring) give the same bits."""
    args = pr._inputs(
        np.random.default_rng(reqs * 100 + pool + 2), heads, hg, reqs, pages_per_seq,
        pool,
    )  # fmt: skip
    served.delenv(msa_attention_lse.DECODE_ROWS_AHEAD_ENV, raising=False)
    ref = _run(args, pps, served, "pair+rows", False)
    served.setenv(msa_attention_lse.DECODE_ROWS_AHEAD_ENV, ahead)
    got = _run(args, pps, served, "pair+rows", False)
    served.delenv(msa_attention_lse.DECODE_ROWS_AHEAD_ENV, raising=False)
    pr._same(ref, got)


@pytest.mark.parametrize("heads,hg,reqs,pages_per_seq,pool,pps", GEOMS)
def test_wait_loop_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):
    """TPU_MINIMAX_M3_MSA_DECODE_WAIT_LOOP: per-page waits give the same bits."""
    args = pr._inputs(
        np.random.default_rng(reqs * 100 + pool + 3), heads, hg, reqs, pages_per_seq,
        pool,
    )  # fmt: skip
    served.delenv(msa_attention_lse.DECODE_WAIT_LOOP_ENV, raising=False)
    ref = _run(args, pps, served, "pair+rows", False)
    served.setenv(msa_attention_lse.DECODE_WAIT_LOOP_ENV, "1")
    got = _run(args, pps, served, "pair+rows", False)
    served.delenv(msa_attention_lse.DECODE_WAIT_LOOP_ENV, raising=False)
    pr._same(ref, got)
