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
"""The FP8 MoE method and a model directory's MoE exchange
(`SharedFeatures.moe_exchange_module`): without one, every layer keeps the
main path; with one, the method offers each layer to it before requantizing
the checkpoint weights, arms the layers it takes with the scaled op after
their experts_start buffer exists, runs their routing through its forward,
and refuses an adaptive fused EP, fused EP or routing MoE op, or the FP8
all-gather, for such a layer."""

import sys
import types

import pytest
import torch
from model_features_test_utils import turn_on

from vllm_torchtpu.layers.adapter import fused_moe_ep, routing_moe, token_padding
from vllm_torchtpu.layers.adapter.quantization import fp4_moe_requant as fp4_mod
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config


def _exchange_stub(monkeypatch, calls, *, offered):
    """A model directory's MoE exchange that records what the method hands it
    in ``calls`` and takes every layer it is offered when ``offered``."""
    stub = types.ModuleType("_fp8_moe_exchange_stub")

    def offer_fp8(layer, method):
        calls.append(("offer", layer.w13_weight))
        return offered

    def forward(layer, x, topk_weights, topk_ids, **kwargs):
        calls.append(("forward", layer, x, topk_weights, topk_ids, kwargs))
        return "exchange"

    stub.offer_fp8 = offer_fp8
    stub.prebuild = lambda layer, method, *, activation, scaled=True: calls.append(
        ("prebuild", activation, scaled, layer.w13_weight.dtype)
    )
    stub.forward = forward
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    turn_on(monkeypatch, moe_exchange_module=stub.__name__)
    return stub


@pytest.fixture
def weight_load(monkeypatch):
    """The weight-load steps around the exchange hook, recorded; the
    requantization runs, with fp4 targets' TPU ops stood in for."""
    calls = []
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "128")
    monkeypatch.setattr(
        fp8_mod.moe_routing,
        "register_experts_start_buffer",
        lambda *a, **k: calls.append("experts_start"),
    )
    monkeypatch.setattr(fp8_mod, "prebuild_fused_moe_kernel", lambda **kw: None)

    def quantize_fp4(w, block):
        e, n, k = w.shape
        return (
            torch.zeros((e, k // 2, n), dtype=torch.uint8),
            torch.ones((e, k // block, 1, n), dtype=torch.float32),
        )

    def unpack_fp4(w_u8):
        e, half_k, n = w_u8.shape
        return torch.empty((e, 2 * half_k, n // 2), dtype=fp4_mod.FP4_TORCH_DTYPE)

    monkeypatch.setattr(
        fp4_mod, "quantize_nmajor_to_packed_fp4_kmajor_torch", quantize_fp4
    )
    monkeypatch.setattr(fp8_mod, "unpack_packed_fp4_kmajor_torch", unpack_fp4)
    return calls


def _checkpoint_layer(make_fp8_experts):
    """An FP8-serialized expert layer with [128, 128] block scales (2 experts,
    hidden 256, intermediate 256) and its checkpoint weights in place."""
    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]),
        256,
        tp_size=1,
        tp_rank=0,
    )
    for name in ("w13_weight", "w2_weight"):
        param = getattr(layer, name)
        param.data = torch.ones(param.shape).to(param.dtype)
    for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
        getattr(layer, name).data.fill_(1.0)
    return layer


@pytest.mark.parametrize(
    "case,target",
    [
        ("no_exchange", "fp8"),
        ("taken", "fp8"),
        ("taken", "fp4"),
        ("declined", "fp8"),
    ],
)
def test_weight_load_offers_the_layer_to_the_exchange(
    make_fp8_experts, monkeypatch, weight_load, case, target
):
    """The exchange sees the checkpoint weights, and a layer it takes is armed
    with the scaled op on its requantized weights after its experts_start
    buffer exists (fp4 requantization targets too); without an exchange, or
    for a layer it declines, the main path stays."""
    if target == "fp4":
        monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    stub = None
    if case != "no_exchange":
        stub = _exchange_stub(monkeypatch, weight_load, offered=case == "taken")
    layer = _checkpoint_layer(make_fp8_experts)
    method = layer.quant_method
    checkpoint_w13 = layer.w13_weight
    method.process_weights_after_loading(layer)
    assert layer.w13_weight is not checkpoint_w13
    runtime_dtype = fp4_mod.FP4_TORCH_DTYPE if target == "fp4" else torch.float8_e4m3fn
    assert layer.w13_weight.dtype == runtime_dtype
    if stub is None:
        assert weight_load == ["experts_start"]
    elif case == "declined":
        assert weight_load == [("offer", checkpoint_w13), "experts_start"]
    else:
        assert weight_load == [
            ("offer", checkpoint_w13),
            "experts_start",
            ("prebuild", "silu", True, runtime_dtype),
        ]
        assert method._moe_exchange_forward is stub.forward
        assert method.supports_internal_mk is True
        return
    assert method._moe_exchange_forward is None
    assert method.supports_internal_mk is False


@pytest.mark.parametrize("offered", [True, False])
@pytest.mark.parametrize(
    "op", ["adaptive", "fp8_all_gather", "fused_ep", "routing_moe"]
)
def test_weight_load_refuses_an_ep_op_for_a_layer_the_exchange_took(
    make_fp8_experts, monkeypatch, weight_load, op, offered
):
    """An adaptive fused EP, fused EP or routing MoE op, or the FP8 all-gather,
    for a layer the exchange took stops the weight load, as both would own the
    layer's EP exchange (the adaptive kernel and the FP8 all-gather before any
    weight install); a layer the exchange declined keeps it."""
    _exchange_stub(monkeypatch, weight_load, offered=offered)
    built = object()
    if op == "fp8_all_gather":
        monkeypatch.setenv("TPU_MOE_FP8_ALL_GATHER", "1")
    if op == "adaptive":
        monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "adaptive")
        monkeypatch.setattr(
            fp8_mod.adaptive_moe, "prebuild_adaptive_fused_moe", lambda *a, **k: built
        )
    monkeypatch.setattr(
        fused_moe_ep,
        "prebuild_fused_moe_ep",
        lambda *a, **k: built if op == "fused_ep" else None,
    )
    monkeypatch.setattr(
        routing_moe,
        "prebuild_routing_moe",
        lambda *a, **k: built if op == "routing_moe" else None,
    )
    layer = _checkpoint_layer(make_fp8_experts)
    method = layer.quant_method
    checkpoint_w13 = layer.w13_weight
    if offered:
        switch = {
            "adaptive": "MOE_FUSED_EP_KERNEL_IMPL=adaptive",
            "fp8_all_gather": "TPU_MOE_FP8_ALL_GATHER",
            "fused_ep": "USE_MOE_FUSED_EP_KERNEL",
            "routing_moe": "TPU_USE_ROUTING_MOE",
        }[op]
        with pytest.raises(NotImplementedError, match=f"moe_exchange_module.*{switch}"):
            method.process_weights_after_loading(layer)
        if op in ("adaptive", "fp8_all_gather"):
            assert weight_load == [("offer", checkpoint_w13)]
            assert layer.w13_weight is checkpoint_w13
        return
    method.process_weights_after_loading(layer)
    assert method._moe_exchange_forward is None
    if op == "fp8_all_gather":
        # The FP8 all-gather claims vLLM's collectives for the declined layer.
        assert method.supports_internal_mk is True
        return
    attr = {
        "adaptive": "_adaptive_fused_moe_op",
        "fused_ep": fused_moe_ep.FUSED_MOE_EP_OP_ATTR,
        "routing_moe": routing_moe.ROUTING_MOE_OP_ATTR,
    }[op]
    assert getattr(method, attr) is built


@pytest.mark.parametrize("skip_padded", [False, True])
def test_an_armed_layer_runs_the_exchange_forward(
    make_fp8_experts, monkeypatch, skip_padded
):
    """An armed layer's routing goes to the exchange's forward with the
    layer's runtime scales, as routed (the exchange leaves padded tokens
    unrouted itself); the GMM paths do not run."""
    monkeypatch.setenv("TPU_MOE_SKIP_PADDED_TOKENS", "1" if skip_padded else "0")
    calls = []
    stub = _exchange_stub(monkeypatch, calls, offered=True)
    layer = _checkpoint_layer(make_fp8_experts)
    layer.w13_weight_scale_inv = torch.nn.Parameter(
        torch.ones(2, 2, 1, 512), requires_grad=False
    )
    layer.w2_weight_scale_inv = torch.nn.Parameter(
        torch.ones(2, 2, 1, 256), requires_grad=False
    )
    method = layer.quant_method
    method._tpu_activation_str = "silu"
    method._moe_exchange_forward = stub.forward
    topk_weights = torch.ones(4, 1)
    topk_ids = torch.tensor([[0], [1], [1], [0]], dtype=torch.int32)
    monkeypatch.setattr(
        fp8_mod.moe_routing, "route", lambda *a, **k: (topk_weights, topk_ids)
    )
    for path in ("fused_moe_gmm", "pipelined_fused_moe_gmm"):
        monkeypatch.setattr(fp8_mod, path, lambda **kw: pytest.fail("GMM path"))
    monkeypatch.setattr(
        token_padding,
        "zero_routing_weights_for_padding",
        lambda *a, **k: pytest.fail("main path's padded routing"),
    )
    x = torch.randn(4, 256)

    assert method.apply_monolithic(layer, x, torch.randn(4, 2)) == "exchange"
    ((name, got_layer, got_x, got_weights, got_ids, kwargs),) = calls
    assert name == "forward" and got_layer is layer and got_x is x
    assert got_weights is topk_weights and got_ids is topk_ids
    assert sorted(kwargs) == ["activation", "w1_scale", "w2_scale"]
    assert kwargs["activation"] == "silu"
    assert kwargs["w1_scale"] is layer.w13_weight_scale_inv
    assert kwargs["w2_scale"] is layer.w2_weight_scale_inv
