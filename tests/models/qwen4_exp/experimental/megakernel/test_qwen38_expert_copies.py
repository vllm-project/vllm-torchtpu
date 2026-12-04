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
"""Whole-step expert copies (VLLM_TPU_MK_EXPERT_COPIES): each rank's copy operands hold
the experts `default_eplb_cores` places in its copy slots."""

from __future__ import annotations

import dataclasses
import sys
import types

import numpy as np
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

from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.models import qwen35, qwen38
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime import (
    qwen38_wholestep_weights as ww,
)


def test_expert_copy_operands_hold_the_placed_experts(monkeypatch):
    R, L, copies = 8, 3, 14
    gi = qwen38.FULL.inner(R, L)
    gi = dataclasses.replace(gi, H=128, I=32)  # small expert tensors
    ER = gi.E // R
    ex = ExecSpec(R=R, B=8, T=4, ctx=128)

    def expert_w(r, j, shape):  # globally unique values per (rank, layer, expert)
        e = torch.arange(ER, dtype=torch.float32).view(ER, 1, 1) + r * ER
        return (e * 1000 + j).expand(ER, *shape).clone()

    def mlps(r):
        return [
            types.SimpleNamespace(
                experts=types.SimpleNamespace(
                    w13_weight=expert_w(r, j, (gi.H, 2 * gi.I)),
                    w2_weight=expert_w(r, j, (gi.I, gi.H)),
                )
            )
            for j in range(L)
        ]

    def es(r):
        return [expert_w(r, j, (1, 2 * gi.I + gi.H)) for j in range(L)]

    # Fake TP group: the all-gather concatenates every rank's tensor at the same call.
    sends: dict[int, list[torch.Tensor]] = {}
    me = {"r": 0}

    def all_gather(t, dim=0):
        assert dim == 0
        sends.setdefault(me["r"], []).append(t)
        n = len(sends[me["r"]]) - 1
        return torch.cat([sends_all[q][n] for q in range(R)], dim=0)

    tp = types.SimpleNamespace(rank_in_group=0)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        types.SimpleNamespace(tensor_model_parallel_all_gather=all_gather),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.parallel_state",
        types.SimpleNamespace(get_tp_group=lambda: tp),
    )

    # Every rank's sends, computed first (the gather is collective).
    sends_all = {}
    for q in range(R):
        k = torch.arange(copies)
        sends_all[q] = [
            w[(j + k) % ER]
            for j in range(L)
            for w in (
                mlps(q)[j].experts.w13_weight,
                mlps(q)[j].experts.w2_weight,
                es(q)[j],
            )
        ]

    cores = qwen35.default_eplb_cores(dataclasses.replace(gi, e_slots=ER + copies), R)
    for r in range(R):
        tp.rank_in_group, me["r"] = r, r
        e13x, e2x, esx, ecopy = ww.expert_copy_operands(mlps(r), gi, ex, copies, es(r))
        assert len(e13x) == len(e2x) == L and esx.shape[0] == L * copies
        assert e13x[0].shape == (copies, gi.H, 2 * gi.I)
        assert e2x[0].shape == (copies, gi.I, gi.H)
        for j in range(L):
            for kk in range(copies):
                want = cores[j][r][ER + kk] * 1000 + j
                for t in (e13x[j][kk], e2x[j][kk], esx[j * copies + kk]):
                    assert float(t.flatten()[0]) == want, (r, j, kk)
        np.testing.assert_array_equal(
            ecopy.numpy(),
            np.asarray(
                qwen35.encode_eplb_ecopy(
                    dataclasses.replace(gi, e_slots=ER + copies), R
                )
            ),
        )
