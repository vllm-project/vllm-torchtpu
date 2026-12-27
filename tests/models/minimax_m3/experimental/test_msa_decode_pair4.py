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
"""msa_decode_pair4 (r5 port): paired decode calls with four tiles a body,
24-tile grid steps, the whole table from 128 tokens and page-count sorted sets
at the paired widths give the bits of the served unpaired call (CPU
interpret, the served 4-bit levers of test_minimax_m3_msa_decode_pair_rows)."""

import numpy as np
import pytest

from tests.models.minimax_m3.experimental import (
    test_minimax_m3_msa_decode_pair_rows as pr,
)
from tests.models.minimax_m3.experimental.test_minimax_m3_msa_decode_pair_rows import (  # noqa: F401
    served,
)
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse,
    msa_dcp,
)


def _run(args, pps, mp, opt, pair4, step_widths=None):
    model_plan.pin_value("msa_decode_pair4", "1" if pair4 else "0", mp)
    if step_widths is None:
        return pr._run(args, pps, mp, opt)
    import jax

    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, opt or None, mp)
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=pr.D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=pps,
        step_widths=step_widths,
    )  # fmt: skip


@pytest.mark.parametrize(
    "heads,hg,reqs,pages_per_seq,pool,pps",
    [
        (2, 4, 8, 512, 12, 16),  # 64 tokens: rows streamed, sets of 4
        (2, 4, 16, 512, 12, 16),  # 128 tokens: the whole table, no rows
        (2, 4, 18, 300, 6, 32),  # 144 tokens: 18-tile steps, 4 sets of 4 + 2
        (2, 4, 6, 512, 12, 16),  # 48 tokens: 6 tiles, a set of 4 + 2
        (2, 4, 5, 300, 6, 32),  # odd tile count: singles
        (2, 16, 4, 640, 40, 32),  # served geometry, 2-group tiles
    ],
)
def test_pair4_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):  # noqa: F811
    args = pr._inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "", False)
    got = _run(args, pps, served, "pair+rows", True)
    pr._same(ref, got)


@pytest.mark.parametrize("reqs,pool,pps", [(8, 12, 16), (16, 12, 16), (24, 14, 16), (22, 10, 16)])
def test_pair4_sorted_widths_same_bits(served, reqs, pool, pps):  # noqa: F811
    """Sorted sets (`_sorted_step_groups`) at `msa_dcp.DECODE_PAIR_STEP_WIDTHS`
    = the unpaired call at the same widths."""
    args = pr._inputs(np.random.default_rng(reqs * 7 + pool), 2, 4, reqs, 512, pool)
    ref = _run(args, pps, served, "", False, msa_dcp.DECODE_PAIR_STEP_WIDTHS)
    calls = []
    orig = msa_attention_lse._sorted_step_groups

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    served.setattr(msa_attention_lse, "_sorted_step_groups", spy)
    got = _run(args, pps, served, "pair+rows", True, msa_dcp.DECODE_PAIR_STEP_WIDTHS)
    assert calls, "the paired work list must sort its sets"
    pr._same(ref, got)


def test_pair4_tail_unsorted_same_bits(served):  # noqa: F811
    """Without the work-list kernel (no sorted sets), an 18-tile step's last
    2 tiles store their rows as one set after the sets of 4."""
    model_plan.pin_value(msa_attention_lse.WORK_LIST_KERNEL_SLOT, None, served)
    args = pr._inputs(np.random.default_rng(18), 2, 4, 18, 300, 6)
    ref = _run(args, 32, served, "", False)
    got = _run(args, 32, served, "pair+rows", True)
    pr._same(ref, got)


def test_pair4_off_keeps_two_a_body(served):  # noqa: F811
    """Knob off: `pair` calls still run two tiles a body, 4-tile steps."""
    seen = []
    orig = msa_attention_lse._pair_loop

    def spy(*a, n_par=2, **k):
        seen.append(n_par)
        return orig(*a, n_par=n_par, **k)

    served.setattr(msa_attention_lse, "_pair_loop", spy)
    args = pr._inputs(np.random.default_rng(5), 2, 4, 8, 512, 12)
    _run(args, 16, served, "pair+rows", False)
    assert seen and set(seen) == {2}, seen
    seen.clear()
    _run(args, 16, served, "pair+rows", True)
    assert seen and set(seen) == {4}, seen


@pytest.mark.parametrize("reqs,pool", [(16, 12), (22, 10)])
def test_pair_widths_close(served, reqs, pool):  # noqa: F811
    """msa_decode_pair_widths: the narrower widths change only the summation
    split (last-bit differences)."""
    args = pr._inputs(np.random.default_rng(reqs * 7 + pool), 2, 4, reqs, 512, pool)
    ref = _run(args, 16, served, "", False, msa_dcp.DECODE_STEP_WIDTHS)
    got = _run(args, 16, served, "pair+rows", True, msa_dcp.DECODE_PAIR_STEP_WIDTHS)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)


def test_q_in_hbm_same_bits(served):  # noqa: F811
    """msa_decode_q_in_hbm (r5 f56084b4e4): a 128-token decode call reading q
    from HBM, the same bits."""
    args = pr._inputs(np.random.default_rng(16), 2, 4, 16, 512, 12)
    ref = _run(args, 16, served, "pair+rows", True)
    model_plan.pin_value("msa_decode_q_in_hbm", "1", served)
    got = _run(args, 16, served, "pair+rows", True)
    pr._same(ref, got)
