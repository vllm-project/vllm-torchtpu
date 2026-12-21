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
"""The unquantized MoE method and a model directory's MoE exchange
(`SharedFeatures.moe_exchange_module`): without one, every layer keeps the
main path; with one, the method offers each layer to it at weight load, arms
the layers it takes with the unscaled op, and leaves the padded-token
fallback warning to the layers it does not take."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.layers.adapter import moe_skip_policy
from vllm_torchtpu.layers.adapter.quantization import unquantized


def _exchange_stub(monkeypatch, calls, *, offered):
    """A model directory's MoE exchange that records what the method hands it
    in ``calls`` and takes every layer it is offered when ``offered``."""
    stub = types.ModuleType("_unquantized_moe_exchange_stub")

    def offers_unquantized(method):
        calls.append(("offers", method))
        return offered

    def offer_unquantized(layer, method):
        calls.append(("offer", layer, layer.w13_weight))
        return offered

    stub.offers_unquantized = offers_unquantized
    stub.offer_unquantized = offer_unquantized
    stub.prebuild = lambda layer, method, *, activation, scaled=True: calls.append(
        ("prebuild", activation, scaled)
    )

    def forward(layer, x, topk_weights, topk_ids, **kwargs):
        calls.append(("forward", layer, x, topk_weights, topk_ids, kwargs))
        return "exchange"

    stub.forward = forward
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    turn_on(monkeypatch, moe_exchange_module=stub.__name__)
    return stub


class _Experts(SimpleNamespace):
    pass


def _layer():
    return _Experts(
        w13_weight=torch.nn.Parameter(
            torch.zeros(2, 256, 128, dtype=torch.bfloat16), requires_grad=False
        ),
        w2_weight=torch.nn.Parameter(
            torch.zeros(2, 128, 128, dtype=torch.bfloat16), requires_grad=False
        ),
        moe_config=SimpleNamespace(
            experts_per_token=2,
            has_bias=False,
            moe_parallel_config=SimpleNamespace(use_ep=True),
        ),
    )


@pytest.fixture
def weight_load(monkeypatch):
    """The weight-load steps around the exchange hook, recorded."""
    calls = []
    monkeypatch.setattr(unquantized, "RoutedExperts", _Experts)
    monkeypatch.setattr(
        unquantized.moe_routing, "validate_linear_ep_placement", lambda *a, **k: None
    )
    monkeypatch.setattr(
        unquantized.moe_routing,
        "register_experts_start_buffer",
        lambda *a, **k: calls.append("experts_start"),
    )
    monkeypatch.setattr(unquantized, "prebuild_fused_moe_kernel", lambda **kw: None)
    monkeypatch.setattr(
        unquantized, "enable_pipelined_collective_and_compute", lambda: False
    )
    return calls


def _method(layer):
    method = object.__new__(unquantized.VllmUnquantizedFusedMoEMethod)
    method.moe = layer.moe_config
    method._skip_padded_tokens = False
    method._set_tpu_activation = lambda layer: "silu"
    return method


@pytest.mark.parametrize("case", ["no_exchange", "taken", "declined"])
def test_weight_load_offers_the_layer_to_the_exchange(monkeypatch, weight_load, case):
    """The exchange sees the checkpoint weights, and a layer it takes is armed
    with the unscaled op after its experts_start buffer exists; without an
    exchange, or for a layer it declines, the main path stays."""
    stub = None
    if case != "no_exchange":
        stub = _exchange_stub(monkeypatch, weight_load, offered=case == "taken")
    layer = _layer()
    checkpoint_w13 = layer.w13_weight
    method = _method(layer)
    method.process_weights_after_loading(layer)
    assert layer.w13_weight is not checkpoint_w13
    if stub is None:
        assert weight_load == ["experts_start"]
    elif case == "declined":
        assert weight_load == [("offer", layer, checkpoint_w13), "experts_start"]
    else:
        assert weight_load == [
            ("offer", layer, checkpoint_w13),
            "experts_start",
            ("prebuild", "silu", False),
        ]
        assert method._moe_exchange_forward is stub.forward
        assert method.supports_internal_mk is True
        return
    assert method._moe_exchange_forward is None
    assert method.supports_internal_mk is False


def test_an_armed_layer_runs_the_exchange_forward(monkeypatch):
    """An armed layer's routing goes to the exchange's forward with no
    scales; the GMM paths do not run."""
    calls = []
    stub = _exchange_stub(monkeypatch, calls, offered=True)
    layer = _layer()
    method = _method(layer)
    method._tpu_activation_str = "silu"
    method._tpu_topk_weights_float32 = False
    method._moe_exchange_forward = stub.forward
    x = torch.randn(4, 128)
    topk_weights = torch.full((4, 2), 0.5)
    topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
    monkeypatch.setattr(
        unquantized.moe_routing, "route", lambda *a, **k: (topk_weights, topk_ids)
    )
    for path in ("fused_moe_gmm", "pipelined_fused_moe_gmm"):
        monkeypatch.setattr(unquantized, path, lambda **kw: pytest.fail("GMM path"))

    assert method._forward_monolithic_tpu(layer, x, torch.randn(4, 2)) == "exchange"
    ((name, got_layer, got_x, got_weights, got_ids, kwargs),) = calls
    assert name == "forward" and got_layer is layer and got_x is x
    assert got_weights is topk_weights and got_ids is topk_ids
    assert kwargs == {"activation": "silu", "w1_scale": None, "w2_scale": None}


@pytest.mark.parametrize("case", ["no_exchange", "taken", "declined"])
def test_the_padded_tokens_fallback_warning_skips_layers_the_exchange_takes(
    monkeypatch, case
):
    """A layer the exchange takes leaves its padded tokens unrouted itself, so
    only the other layers log that the runner's padded-token skipping does
    not reach them."""
    calls = []
    if case != "no_exchange":
        _exchange_stub(monkeypatch, calls, offered=case == "taken")
    monkeypatch.setattr(
        unquantized.UnquantizedFusedMoEMethod,
        "__init__",
        lambda self, moe: setattr(self, "moe", moe),
    )
    warned = []
    monkeypatch.setattr(
        unquantized.logger,
        "warning_once",
        lambda msg, *args: warned.append(msg % args),
    )
    policy = moe_skip_policy.Bf16MoeSkipPolicy(
        enabled=False, fallback_reason="speculative decoding"
    )
    with moe_skip_policy.bf16_policy_scope(policy):
        method = unquantized.VllmUnquantizedFusedMoEMethod(_layer().moe_config)
    assert calls == ([] if case == "no_exchange" else [("offers", method)])
    if case == "taken":
        assert warned == []
    else:
        (line,) = warned
        assert "TPU_MOE_SKIP_PADDED_TOKENS is not applied" in line
        assert "speculative decoding" in line
