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
"""The MoE runner and a model directory's MoE exchange
(`SharedFeatures.moe_exchange_module`): without one, every layer keeps
upstream's quant-method call and combine; with one, the runner binds itself
to it when built, and a layer whose owner combine it armed returns the routed
op's final sum and runs through its `apply_owner_combine`."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

from vllm_torchtpu.layers.adapter.custom_ops import moe_runner
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

# hidden_states, router_logits, shared_experts_input, input_ids,
# shared_experts_overlapping, hidden_states_scale
_APPLY_ARGS = ("hidden", "logits", "shared_input", "ids", False, "scale")


@pytest.fixture
def upstream(monkeypatch):
    """Upstream's runner: a stand-in ``__init__``, and its quant-method call
    and combine, which record their calls."""
    calls = []

    def base_init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.router = None
        self.moe_config = SimpleNamespace(pcp_size=1, skip_final_all_reduce=False)
        self.routed_experts = SimpleNamespace(
            _ensure_moe_quant_config_init=lambda: None,
            quant_method=SimpleNamespace(is_monolithic=True),
        )
        self._shared_experts = None

    def apply_quant_method(self, *args):
        calls.append(("upstream_apply", args))
        return "upstream_apply"

    def maybe_combine(self, shared_output, hidden_states):
        calls.append(("upstream_combine", shared_output, hidden_states))
        return "upstream_combine"

    monkeypatch.setattr(MoERunner, "__init__", base_init)
    monkeypatch.setattr(MoERunner, "_apply_quant_method", apply_quant_method)
    monkeypatch.setattr(MoERunner, "_maybe_combine", maybe_combine)
    # The runner binds the exchange module process-wide; restored after.
    monkeypatch.setattr(moe_runner, "_moe_exchange", moe_runner._moe_exchange)
    return calls


def _exchange_stub(monkeypatch, *, armed):
    """A model directory's MoE exchange that records what the runner hands it
    and arms the owner combine of every layer when ``armed``."""
    stub = types.ModuleType("_moe_runner_exchange_stub")
    calls = []

    def apply_owner_combine(runner, *args):
        calls.append(("apply_owner_combine", runner, args))
        return "owner_combine"

    stub.bind_runner = lambda runner: calls.append(("bind_runner", runner))
    stub.owner_combine_armed = lambda layer: armed
    stub.apply_owner_combine = apply_owner_combine
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    turn_on(monkeypatch, moe_exchange_module=stub.__name__)
    return stub, calls


def test_without_an_exchange_the_runner_keeps_upstream_paths(upstream):
    runner = VllmMoERunner()
    assert moe_runner._moe_exchange is None
    assert runner._owner_combine_armed() is False
    assert runner._apply_quant_method(*_APPLY_ARGS) == "upstream_apply"
    assert runner._maybe_combine("shared", "routed") == "upstream_combine"
    assert upstream == [
        ("upstream_apply", _APPLY_ARGS),
        ("upstream_combine", "shared", "routed"),
    ]


def test_the_runner_binds_itself_to_the_exchange_when_built(monkeypatch, upstream):
    stub, calls = _exchange_stub(monkeypatch, armed=False)
    runner = VllmMoERunner()
    assert moe_runner._moe_exchange is stub
    assert calls == [("bind_runner", runner)]


def test_a_layer_the_exchange_did_not_arm_keeps_upstream_paths(monkeypatch, upstream):
    _, calls = _exchange_stub(monkeypatch, armed=False)
    runner = VllmMoERunner()
    assert runner._owner_combine_armed() is False
    assert runner._apply_quant_method(*_APPLY_ARGS) == "upstream_apply"
    assert runner._maybe_combine("shared", "routed") == "upstream_combine"
    assert [call[0] for call in calls] == ["bind_runner"]
    assert [call[0] for call in upstream] == ["upstream_apply", "upstream_combine"]


@pytest.mark.parametrize("with_shared", [False, True])
def test_an_owner_combine_layer_runs_through_the_exchange(
    monkeypatch, upstream, with_shared
):
    """The routed op returns the final sum, shared expert included: no TP
    all-reduce, no separate shared output, and the exchange runs the
    quant method's step."""
    _, calls = _exchange_stub(monkeypatch, armed=True)
    runner = VllmMoERunner()
    if with_shared:
        runner._shared_experts = object()
    assert runner._owner_combine_armed() is True
    assert runner._fused_output_is_reduced is True
    assert runner._apply_quant_method(*_APPLY_ARGS) == "owner_combine"
    assert calls[-1] == ("apply_owner_combine", runner, _APPLY_ARGS)
    combined = runner._maybe_combine("shared", "routed")
    assert combined == ((None, "routed") if with_shared else "routed")
    assert upstream == []
