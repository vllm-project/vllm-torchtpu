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
"""Tests for arming and dispatching the staged TP all-reduce.

The kernel runs in tests/kernels/collectives/test_staged_tp32.py.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.distributed import ep_mesh, hier_reduce_scatter
from vllm_torchtpu.distributed import staged_all_reduce as sar

RANKS = tuple(range(32))
HIDDEN = 8192


class _Op:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, rank, *operands):
        self.calls += 1
        return x


@pytest.fixture
def armed(monkeypatch):
    op = _Op()
    monkeypatch.setattr(
        sar,
        "_ARMED",
        sar._Armed(op=op, ranks=RANKS, rank=torch.zeros(1), mesh=None, table=None),
    )
    return op


def test_not_armed_declines(monkeypatch):
    monkeypatch.setattr(sar, "_ARMED", None)
    x = torch.zeros(64, HIDDEN, dtype=torch.bfloat16)
    assert sar.staged_all_reduce(RANKS, x) is None


def test_tail_max_tokens(armed, monkeypatch):
    """The most group-size multiples up to MAX_ROWS the tail kernel takes."""
    assert sar.tail_max_tokens(8192, 512) == sar.MAX_ROWS
    monkeypatch.setattr(sar, "_ARMED", None)
    assert sar.tail_max_tokens(8192, 512) == 0


def test_tail_needs_an_armed_epsilon(armed, monkeypatch):
    x = torch.zeros(64, HIDDEN, dtype=torch.bfloat16)
    args = (x, x, torch.zeros(HIDDEN), 1e-6, x, x, torch.zeros(64, dtype=torch.bool))
    with pytest.raises(RuntimeError):
        sar.staged_all_reduce_tail(RANKS, *args)
    tail_op = _Op()
    monkeypatch.setitem(sar._ARMED_TAILS, 1e-6, tail_op)
    assert sar.staged_all_reduce_tail(RANKS, *args) is x
    with pytest.raises(RuntimeError):
        sar.staged_all_reduce_tail(RANKS[1:], *args)
    assert tail_op.calls == 1


def test_armed_serves_its_group(armed):
    x = torch.zeros(64, HIDDEN, dtype=torch.bfloat16)
    assert sar.staged_all_reduce(RANKS, x) is x
    assert armed.calls == 1


@pytest.mark.parametrize(
    "ranks, x",
    [
        pytest.param(
            RANKS, torch.zeros(64, HIDDEN, dtype=torch.float32), id="not_bf16"
        ),
        pytest.param(
            RANKS, torch.zeros(64, 4, 2048, dtype=torch.bfloat16), id="not_2d"
        ),
        pytest.param(
            RANKS, torch.zeros(64, 7168, dtype=torch.bfloat16), id="hidden_not_split"
        ),
        pytest.param(
            tuple(range(8)),
            torch.zeros(64, HIDDEN, dtype=torch.bfloat16),
            id="other_group",
        ),
    ],
)
def test_ineligible_calls_decline(armed, ranks, x):
    assert sar.staged_all_reduce(ranks, x) is None
    assert armed.calls == 0


def _slice_devices():
    return [
        SimpleNamespace(
            id=i, coords=((i // 2) % 2, (i // 4) % 2, i // 8), core_on_chip=i % 2
        )
        for i in range(32)
    ]


def _arm(*, flag=True, world_reason=None, devices=None, hidden=HIDDEN, selftest=True):
    """prebuild_staged_all_reduce with the groups, the mesh and the op stubbed;
    returns (armed, ops built)."""
    built = []
    mesh = SimpleNamespace(size=32)
    tp = SimpleNamespace(ranks=list(RANKS))
    with (
        patch.object(sar, "_DONE", False),
        patch.object(sar, "_ARMED", None),
        patch.object(envs, "TPU_STAGED_TP32_COLLECTIVES", flag),
        patch.object(sar, "_unsupported_world_reason", return_value=world_reason),
        patch.object(hier_reduce_scatter, "_gather_reasons", side_effect=lambda r: [r]),
        patch.object(ep_mesh, "build_ep_mesh", return_value=mesh),
        patch.object(ep_mesh, "ep_mesh_index", return_value=3),
        patch.object(
            ep_mesh,
            "mesh_device_attributes",
            return_value=_slice_devices() if devices is None else devices,
        ),
        patch.object(sar, "_build_op", side_effect=lambda *a: built.append(a) or "op"),
        patch.object(sar, "_selftest", return_value=selftest),
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=tp),
    ):
        return sar.prebuild_staged_all_reduce(torch.device("cpu"), hidden), built


def test_arms_on_a_2x2x4_slice():
    armed, built = _arm()
    assert armed and len(built) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dict(flag=False), id="flag_off"),
        pytest.param(dict(world_reason="the EP ranks differ"), id="world"),
        pytest.param(dict(devices=_slice_devices()[:16]), id="not_2x2x4"),
        pytest.param(dict(hidden=7168), id="hidden"),
    ],
)
def test_declines(kwargs):
    armed, built = _arm(**kwargs)
    assert not armed and not built


def test_a_failed_selftest_raises():
    with pytest.raises(RuntimeError, match="self-test failed"):
        _arm(selftest=False)


def _fake_tail(rows, *, router_off=1.0):
    """A tail op computing the self-test's sums and the tail from them (as
    every rank's partials are known), router logits scaled by router_off."""

    def op(x, rank, residual, norm_weight, gate_weight, shared_gate_weight, padding):
        hidden = x.shape[1]
        cols = np.arange(hidden)[None, :] // 128
        total = (
            np.stack(
                [
                    ((d + 1) * 3 + np.arange(rows)[:, None] * 5 + cols * 7) % 11 - 5
                    for d in range(32)
                ]
            )
            .sum(0)
            .astype(np.float32)
        )
        normed = total / np.sqrt((total * total).mean(axis=1, keepdims=True) + 1e-6)
        logits = normed @ gate_weight.float().numpy() * router_off
        gate = 1 / (
            1 + np.exp(-(normed @ shared_gate_weight.float().numpy().reshape(-1, 1)))
        )
        return tuple(
            torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
            for a in (total, normed, logits, np.repeat(gate, 128, axis=1))
        )

    return op


@pytest.mark.parametrize("router_off, ok", [(1.0, True), (1.1, False)])
def test_arm_tail_checks_the_epilogue(armed, monkeypatch, router_off, ok):
    """The arming self-test passes the tail's outputs and refuses router
    logits 10% off."""
    from vllm_torchtpu.distributed import hier_reduce_scatter

    rows = 16
    monkeypatch.setattr(sar, "_ARMED_TAILS", {})
    monkeypatch.setattr(
        sar, "_build_tail_op", lambda *a: _fake_tail(rows, router_off=router_off)
    )
    monkeypatch.setattr(hier_reduce_scatter, "_gather_reasons", lambda r: [r])
    gen = torch.Generator().manual_seed(0)
    gate_w = (torch.randn(HIDDEN, 128, generator=gen) * 0.02).to(torch.bfloat16)
    sg_w = (torch.randn(1, HIDDEN, generator=gen) * 0.02).to(torch.bfloat16)
    if ok:
        sar.arm_tail(1e-6, rows, gate_w, sg_w)
        assert 1e-6 in sar._ARMED_TAILS
    else:
        with pytest.raises(RuntimeError, match="router logits"):
            sar.arm_tail(1e-6, rows, gate_w, sg_w)
