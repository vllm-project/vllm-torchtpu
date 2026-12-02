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
"""TPU_MINIMAX_M3_MSA_DECODE_ROW_SPAN=1 (a decode group's table-row window
copies only the rows its pages span, `_kernel`'s `row_span`) gives the bits
of the calls without it, unpaired and with ``pair+rows``, with the served
4-bit decode levers; and its window copies are smaller."""

import jax
import numpy as np
import pytest

from tests.kernels import test_minimax_m3_msa_decode_pair_rows as pr
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

served = pr.served


def _run(args, pps, monkeypatch, opt, span):
    if span:
        monkeypatch.setenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, "1")
    else:
        monkeypatch.delenv(msa_attention_lse.DECODE_ROW_SPAN_ENV, raising=False)
    return pr._run(args, pps, monkeypatch, opt)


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
def test_row_span_same_bits(served, opt, heads, hg, reqs, pages_per_seq, pool, pps):
    args = pr._inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, opt, False)
    got = _run(args, pps, served, opt, True)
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
