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
"""`wholecheck` bookkeeping on CPU: per-request agreement, the cut residual and the metadata of
the request that disagrees; the stock-vs-MK diff helper."""

import logging
from types import SimpleNamespace

import pytest
import torch

# TODO(DRZDONG): drop this guard once #2608, #2627 are on main. Until then the shared
# code this module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu.compilation.graph_fingerprint import (
        mark_rank_dependent,  # noqa: F401
    )
    from vllm_torchtpu.worker import cpu_pinning  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #2608, #2627 (not on main yet)",
        allow_module_level=True,
    )

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_driver as qd,
)


def _runner():
    return SimpleNamespace(model=SimpleNamespace(compute_logits=lambda h: h))


def test_per_request_log_names_the_request_that_disagrees(caplog):
    T, n, V = qd.T_VERIFY, 4, 16
    torch.manual_seed(0)
    stock = torch.randn(n * T, V)
    mk = stock.clone()
    mk[2 * T : 3 * T] = -mk[2 * T : 3 * T]  # request 2: every row's argmax flips
    pre = torch.randn(n * T, 32)
    seg = pre.clone()
    seg[2 * T : 3 * T] += 1.0
    kw = dict(
        context_lens=torch.tensor([100, 200, 300, 400]),
        query_start_loc=torch.tensor([0, 4, 8, 12, 16]),
        state_slots=torch.tensor([7, 8, 9, 10]),
    )
    positions = torch.arange(n * T)
    drv = object.__new__(qd.Qwen38SegmentDriver)
    with caplog.at_level(logging.INFO):
        drv._log_per_request(_runner(), mk, stock, pre, seg, kw, positions, n * T, n)
    line = caplog.records[-2].getMessage()
    assert "agree=[1.0, 1.0, 0.0, 1.0]" in line, line
    assert "bad=[2]" in line, line
    rel = eval(line.split("pre_last_rel_vs_seg=")[1].split(" bad=")[0])
    assert rel[2] > 0.5 and max(rel[0], rel[1], rel[3]) == 0.0, rel
    meta = caplog.records[-1].getMessage()
    assert "ctx=[100, 200, 300, 400] pos=[0, 4, 8, 12] slot=[7, 8, 9, 10]" in meta, meta
    own = eval(meta.split("pre_rel_own=")[1])
    assert own[2] > 0.5 and max(own[0], own[1], own[3]) == 0.0, own
    fin = eval(meta.split("fin_rel_own=")[1].split(" pre_rel_own=")[0])
    assert len(fin) == n, fin


def test_vs_stock_counts_top1_agreement():
    stock = torch.eye(8)
    mk = stock.clone()
    mk[0] = torch.roll(mk[0], 1)
    rel, max_abs, agree = qd.Qwen38SegmentDriver._vs_stock(_runner(), (mk,), (stock,))
    assert agree == 7 / 8 and max_abs == 1.0 and rel > 0


def test_margin_diag_reports_runner_up_flips_and_rel_by_context(caplog):
    T, n, V = qd.T_VERIFY, 2, 8
    ls = torch.zeros(n * T, V)
    ls[:, 0], ls[:, 1] = 2.0, 1.9  # stock top-1 token 0, runner-up 1, margin 0.1
    lm = ls.clone()
    lm[3, 1] = 2.5  # row 3: MK picks stock's runner-up
    h = torch.ones(n * T, 4)
    kw = dict(context_lens=torch.tensor([1000, 50000]))
    drv = object.__new__(qd.Qwen38SegmentDriver)
    with caplog.at_level(logging.INFO):
        for _ in range(50):
            drv._margin_diag(lm, ls, h * 1.1, h, kw, n)
    step = [
        r.getMessage() for r in caplog.records if "margin-diag rows" in r.getMessage()
    ][0]
    assert "(3, 0.1, 1, 0.0, 1000)" in step, step
    summary = [r.getMessage() for r in caplog.records if "SUMMARY" in r.getMessage()][
        -1
    ]
    assert (
        "flips=50" in summary and "mk_rank_in_stock[0,1,2,3+]=[0, 50, 0, 0]" in summary
    ), summary
    assert "flips_with_margin>dlogit=50" in summary, summary
    # Request 0 (ctx 1000) in the first bucket, request 1 (ctx 50000) in the third.
    assert "(0.1, 200), None, (0.1, 200)" in summary.replace("(None, 0)", "None"), (
        summary
    )
