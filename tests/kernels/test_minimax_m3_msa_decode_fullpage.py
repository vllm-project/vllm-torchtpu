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
"""TPU_MINIMAX_M3_MSA_DECODE_OPT=pair+rows+fullpage (each page visit copies
the whole page of both KV heads in one DMA, `_FullPage`) gives the bits of
the served pair+rows decode call (and of the unpaired one)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse

from test_minimax_m3_msa_decode_pair_rows import _inputs, _run, _same, served  # noqa: F401

D = 128


@pytest.mark.parametrize(
    "heads,hg,reqs,pages_per_seq,pool,pps",
    [
        (2, 4, 8, 512, 12, 16),  # windows (table 4096 words), 2 x 4-tile steps
        (2, 4, 6, 8, 8, 16),  # table under one window
        (2, 16, 4, 640, 40, 32),  # served DCP 4 geometry, 2-group tiles
        (2, 4, 5, 300, 6, 32),  # odd tile count (singles path)
        (2, 4, 8, 512, 24, 16),  # mixed 1- and 2-group tiles
        (4, 4, 4, 64, 10, 16),  # 4 KV heads a page (head select over 4)
    ],
)
def test_fullpage_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):  # noqa: F811
    args = _inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "pair+rows")
    got = _run(args, pps, served, "pair+rows+fullpage")
    _same(ref, got)
    _same(_run(args, pps, served, ""), got)


def test_fullpage_copies_whole_pages(served):  # noqa: F811
    """The paired call's page slots are as wide as the cache rows (both
    heads), and its copies read whole pages."""
    args = _inputs(np.random.default_rng(3), 2, 4, 8, 512, 12)
    seen = []
    orig = msa_attention_lse._pair_loop

    def record(*a, full_page=False, **k):
        seen.append((full_page, a[10].shape[-1], a[9].shape[-1]))
        return orig(*a, full_page=full_page, **k)

    served.setattr(msa_attention_lse, "_pair_loop", record)
    _run(args, 16, served, "pair+rows")
    _run(args, 16, served, "pair+rows+fullpage")
    assert seen == [(False, 2 * D, 4 * D), (True, 4 * D, 4 * D)], seen


def test_fullpage_mutation_detected(served):  # noqa: F811
    """Reading the other head's rows of the whole page changes the output:
    the groups really select their head (`_FullPage.head`)."""
    args = _inputs(np.random.default_rng(3), 2, 4, 8, 512, 12)
    ref = _run(args, 16, served, "pair+rows")
    orig = msa_attention_lse._FullPage

    class Wrong(orig):
        def __new__(cls, ref_, head, heads):
            return super().__new__(cls, ref_, 1 - head, heads)

    served.setattr(msa_attention_lse, "_FullPage", Wrong)
    got = _run(args, 16, served, "pair+rows+fullpage")
    assert any(
        not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref, got)
    )


def test_fullpage_one_head_unarmed(served):  # noqa: F811
    """One KV head a page (DCP 2): the head slice is the page, no fullpage."""
    args = _inputs(np.random.default_rng(4), 1, 4, 8, 512, 12)
    seen = []
    orig = msa_attention_lse._pair_loop

    def record(*a, full_page=False, **k):
        seen.append(full_page)
        return orig(*a, full_page=full_page, **k)

    served.setattr(msa_attention_lse, "_pair_loop", record)
    _same(_run(args, 16, served, "pair+rows"), _run(args, 16, served, "pair+rows+fullpage"))
    assert seen == [False, False], seen


def test_fullpage_parse(monkeypatch):
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+rows+fullpage")
    assert msa_attention_lse.decode_full_page()
    assert msa_attention_lse.decode_opt() == {"pair": True, "rows": True, "fullpage": True}
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+fullpage")
    assert not msa_attention_lse.decode_full_page()
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+rows")
    assert not msa_attention_lse.decode_full_page()
