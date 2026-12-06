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
"""CPU tests for VLLM_TPU_HXS_LEAN_DRAFT: all-zero (pad) rows of the draft's
armed MoE layers route to no expert; live rows are unchanged."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.qwen4_exp.experimental import hxsmall
from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode as bridge
from vllm_torchtpu.models.qwen4_exp.experimental.inputs import Qwen4ExpAdapter

KEY = "VLLM_TPU_HXS_LEAN_DRAFT"


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.setattr(hxsmall, "_ENGAGED", set())


def _armed_method() -> SimpleNamespace:
    method = SimpleNamespace()
    setattr(method, bridge._OP_ATTR, object())
    return method


def test_zero_rows_routing_zeroes_only_all_zero_rows() -> None:
    x = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [-0.0, 0.0], [2.0, -3.0]], dtype=torch.bfloat16
    )
    w = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.9, 0.1], [0.3, 0.7]])
    got = bridge.zero_rows_routing(x, w)
    assert torch.equal(got[[1, 3]], w[[1, 3]])
    assert torch.equal(got[[0, 2]], torch.zeros(2, 2))


def _forward_weights(
    monkeypatch: pytest.MonkeyPatch, method: SimpleNamespace, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(routing weights, weights the armed op receives)."""
    weights = torch.full((x.shape[0], 2), 0.5)
    ids = torch.tensor([[1, 2]] * x.shape[0], dtype=torch.int32)
    seen = {}
    monkeypatch.setattr(bridge.moe_routing, "route", lambda *_a: (weights, ids))
    monkeypatch.setattr(
        bridge.token_padding,
        "zero_routing_weights_for_padding",
        lambda i, w, is_local_tensor: (i, w),
    )

    def run_armed(_m, _layer, x_, topk_weights, _ids):
        seen["w"] = topk_weights
        return x_

    monkeypatch.setattr(bridge, "_run_armed", run_armed)
    bridge.fused_moe_decode_forward(method, object(), x, x)
    return weights, seen["w"]


def test_unmarked_layer_keeps_its_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    weights, got = _forward_weights(monkeypatch, _armed_method(), x)
    assert got is weights


def test_marked_layer_zeroes_pad_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    method = _armed_method()
    setattr(method, bridge._LEAN_DRAFT_ATTR, True)
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    weights, got = _forward_weights(monkeypatch, method, x)
    assert torch.equal(got[1], weights[1])
    assert torch.equal(got[0], torch.zeros(2))


def test_mark_lean_draft_marks_armed_methods_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    shared = _armed_method()
    unarmed = SimpleNamespace()
    draft = torch.nn.Module()
    for name, method in (("a", shared), ("b", shared), ("c", unarmed)):
        child = torch.nn.Module()
        child.quant_method = method
        draft.add_module(name, child)
    draft.add_module("d", torch.nn.Linear(1, 1))
    logger = logging.getLogger("vllm.vllm_torchtpu.hxsmall")
    logger.propagate = True
    with caplog.at_level(logging.INFO, logger="vllm.vllm_torchtpu.hxsmall"):
        assert bridge.mark_lean_draft(draft) == 1
    assert getattr(shared, bridge._LEAN_DRAFT_ATTR) is True
    assert not hasattr(unarmed, bridge._LEAN_DRAFT_ATTR)
    assert [r.getMessage() for r in caplog.records] == [
        (
            "q38 HXSMALL VLLM_TPU_HXS_LEAN_DRAFT engaged: draft MoE: 1 armed layer(s) "
            "route all-zero (pad) rows nowhere"
        )
    ]


def test_mark_lean_draft_without_armed_layers_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="vllm.vllm_torchtpu.hxsmall"):
        assert bridge.mark_lean_draft(torch.nn.Linear(1, 1)) == 0
    assert not caplog.records


@pytest.mark.parametrize("value,marks", [(None, 0), ("0", 0), ("1", 1)])
def test_bind_draft_marks_only_with_the_key(
    monkeypatch: pytest.MonkeyPatch, value: str | None, marks: int
) -> None:
    if value is not None:
        monkeypatch.setenv(KEY, value)
    calls = []
    monkeypatch.setattr(bridge, "arm_model", lambda m, what: calls.append(what))
    monkeypatch.setattr(bridge, "mark_lean_draft", lambda m: calls.append("mark"))
    adapter = SimpleNamespace(pooled=False, cache=None)
    drafter = SimpleNamespace(draft_model=torch.nn.Linear(1, 1))
    Qwen4ExpAdapter.bind_draft(adapter, drafter)  # type: ignore[arg-type]
    assert calls == ["draft model"] + ["mark"] * marks
