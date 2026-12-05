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
"""Tests for non-gated padding and forward in VllmUnquantizedFusedMoEMethod."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.fused_moe import fused_moe_gmm
from vllm_torchtpu.layers.adapter.quantization import unquantized as module
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
)


def _make_method(is_act_and_mul: bool, has_bias: bool, activation_str: str):
    method = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
    method.moe = SimpleNamespace(is_act_and_mul=is_act_and_mul, has_bias=has_bias)
    method._skip_padded_tokens = False
    method._tpu_topk_weights_float32 = False
    method._set_tpu_activation = lambda layer: activation_str
    return method


def _make_layer(
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    is_act_and_mul: bool,
    has_bias: bool,
    device: str = "cpu",
    scale: float = 1.0,
):
    gen = torch.Generator().manual_seed(42 + inter_size + int(has_bias))
    w13_dim = 2 * inter_size if is_act_and_mul else inter_size

    def _param(*shape):
        t = (torch.randn(*shape, generator=gen) * scale).to(
            dtype=torch.bfloat16, device=device
        )
        return torch.nn.Parameter(t, requires_grad=False)

    w13, w2 = (
        _param(num_experts, w13_dim, hidden_size),
        _param(num_experts, hidden_size, inter_size),
    )
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(w13.data.clone(), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2.data.clone(), requires_grad=False),
        w13_bias=_param(num_experts, w13_dim) if has_bias else None,
        w2_bias=_param(num_experts, hidden_size) if has_bias else None,
        moe_config=SimpleNamespace(
            experts_per_token=2, moe_parallel_config=SimpleNamespace(use_ep=False)
        ),
    )
    return layer, w13.data, w2.data


def _stub_cpu_load(monkeypatch):
    monkeypatch.setattr(module, "RoutedExperts", SimpleNamespace)
    monkeypatch.setattr(module, "prebuild_fused_moe_kernel", lambda **kwargs: None)
    monkeypatch.setattr(
        module.moe_routing, "register_experts_start_buffer", lambda layer, device: None
    )


@pytest.mark.parametrize("inter_size", [96, 256, 464])
@pytest.mark.parametrize("has_bias", [False, True])
def test_non_gated_weight_padding_preserves_values(monkeypatch, inter_size, has_bias):
    _stub_cpu_load(monkeypatch)
    num_experts, hidden_size = 4, 128
    aligned_inter = (inter_size + 127) // 128 * 128
    layer, orig_w13, orig_w2 = _make_layer(
        num_experts, hidden_size, inter_size, False, has_bias
    )
    orig_w13_bias = layer.w13_bias.data.clone() if has_bias else None

    _make_method(False, has_bias, "relu2_no_mul").process_weights_after_loading(layer)

    assert tuple(layer.w13_weight.shape) == (num_experts, hidden_size, aligned_inter)
    assert tuple(layer.w2_weight.shape) == (num_experts, aligned_inter, hidden_size)
    torch.testing.assert_close(
        layer.w13_weight[..., :inter_size], orig_w13.transpose(1, 2)
    )
    torch.testing.assert_close(
        layer.w2_weight[:, :inter_size, :], orig_w2.transpose(1, 2)
    )
    if aligned_inter > inter_size:
        assert torch.all(layer.w13_weight[..., inter_size:] == 0)
        assert torch.all(layer.w2_weight[:, inter_size:, :] == 0)
    if has_bias:
        assert tuple(layer.w13_bias.shape) == (num_experts, 1, aligned_inter)
        torch.testing.assert_close(
            layer.w13_bias[:, 0, :inter_size], orig_w13_bias.to(torch.float32)
        )
        if aligned_inter > inter_size:
            assert torch.all(layer.w13_bias[:, 0, inter_size:] == 0)


def test_gated_weight_padding_splits_halves(monkeypatch):
    _stub_cpu_load(monkeypatch)
    num_experts, hidden_size, inter_size, aligned = 4, 128, 96, 128
    layer, orig_w13, _ = _make_layer(num_experts, hidden_size, inter_size, True, True)
    orig_w13_t = orig_w13.transpose(1, 2)
    orig_b = layer.w13_bias.data.clone()

    _make_method(True, True, "silu").process_weights_after_loading(layer)

    assert tuple(layer.w13_weight.shape) == (num_experts, hidden_size, 2 * aligned)
    assert tuple(layer.w2_weight.shape) == (num_experts, aligned, hidden_size)
    torch.testing.assert_close(
        layer.w13_weight[..., :inter_size], orig_w13_t[..., :inter_size]
    )
    assert torch.all(layer.w13_weight[..., inter_size:aligned] == 0)
    torch.testing.assert_close(
        layer.w13_weight[..., aligned : aligned + inter_size],
        orig_w13_t[..., inter_size:],
    )
    assert torch.all(layer.w13_weight[..., aligned + inter_size :] == 0)
    torch.testing.assert_close(
        layer.w13_bias[:, 0, :inter_size], orig_b[:, :inter_size].to(torch.float32)
    )
    assert torch.all(layer.w13_bias[:, 0, inter_size:aligned] == 0)
    torch.testing.assert_close(
        layer.w13_bias[:, 0, aligned : aligned + inter_size],
        orig_b[:, inter_size:].to(torch.float32),
    )
    assert torch.all(layer.w13_bias[:, 0, aligned + inter_size :] == 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize("has_bias", [False, True])
def test_non_gated_load_and_forward_matches_dense_ref(monkeypatch, has_bias):
    monkeypatch.setattr(module, "RoutedExperts", SimpleNamespace)
    monkeypatch.setattr(
        module.moe_routing,
        "register_experts_start_buffer",
        lambda layer, device: setattr(layer, "_experts_start", None),
    )
    num_experts, hidden_size, inter_size, num_tokens, topk = 8, 256, 464, 16, 2
    layer, orig_w13, orig_w2 = _make_layer(
        num_experts, hidden_size, inter_size, False, has_bias, device="tpu", scale=0.1
    )
    w13_cpu, w2_cpu = orig_w13.cpu().float(), orig_w2.cpu().float()
    b13_cpu = layer.w13_bias.data.cpu().float() if has_bias else None
    b2_cpu = layer.w2_bias.data.cpu().float() if has_bias else None

    _make_method(False, has_bias, "relu2_no_mul").process_weights_after_loading(layer)

    gen = torch.Generator().manual_seed(123)
    x_cpu = torch.randn(num_tokens, hidden_size, generator=gen).to(torch.bfloat16)
    logits = torch.randn(num_tokens, num_experts, generator=gen)
    topk_w, topk_ids = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    out_tpu = fused_moe_gmm(
        hidden_states=x_cpu.to("tpu"),
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        w1_scale=None,
        w2_scale=None,
        w1_bias=layer.w13_bias,
        w2_bias=layer.w2_bias,
        topk_weights=topk_w.to("tpu"),
        topk_ids=topk_ids.to("tpu"),
        experts_start=None,
        topk=topk,
        activation="relu2_no_mul",
        skip_padded_tokens=False,
    ).cpu()

    x_f32, ref = x_cpu.float(), torch.zeros(num_tokens, hidden_size)
    for t in range(num_tokens):
        for k in range(topk):
            e = int(topk_ids[t, k])
            h = x_f32[t] @ w13_cpu[e].T + (b13_cpu[e] if b13_cpu is not None else 0.0)
            y = torch.relu(h).square() @ w2_cpu[e].T + (
                b2_cpu[e] if b2_cpu is not None else 0.0
            )
            ref[t] += topk_w[t, k] * y

    torch.testing.assert_close(out_tpu.float(), ref, atol=5e-2, rtol=5e-2)
