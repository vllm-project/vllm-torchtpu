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
"""additional_config["tpu_moe_fp8_w8a16"] on the FP8 MoE method.

FP8 experts then run W8A16 (bf16 activations) on gmm_v2. The CPU tests stub
the weight requantization and the kernel builders, and check what the method
asks for at weight load. The numerical check is in
tests/layers/core/test_fused_moe_gmm.py.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter import fused_moe, fused_moe_ep, routing_moe
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8Config


@pytest.fixture
def w8a16_on(monkeypatch):
    monkeypatch.setattr(
        fused_moe,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(additional_config={"tpu_moe_fp8_w8a16": True}),
    )
    for env in (
        "MOE_REQUANTIZE_WEIGHT_DTYPE",
        "USE_MOE_FUSED_EP_KERNEL",
        "MOE_FUSED_EP_KERNEL_IMPL",
        "TPU_USE_ROUTING_MOE",
    ):
        monkeypatch.delenv(env, raising=False)


def _stub_requant(monkeypatch, calls):
    """Stands in for the BF16 -> FP8 expert requantization: records the call
    and returns per-channel FP8 weights of the runtime layout."""

    def requant(layer, activation):
        calls.append(activation)
        e, hidden, inter = 2, 256, 256
        return (
            torch.zeros((e, hidden, 2 * inter), dtype=torch.float8_e4m3fn),
            torch.ones((e, 1, 1, 2 * inter), dtype=torch.float32),
            torch.zeros((e, inter, hidden), dtype=torch.float8_e4m3fn),
            torch.ones((e, 1, 1, hidden), dtype=torch.float32),
            "float8_e4m3fn",
            None,
        )

    monkeypatch.setattr(fp8_mod, "_quantize_bf16_moe_weights", requant)


def _make_layer(make_fp8_experts):
    return make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=False), 256, tp_size=1, tp_rank=0
    )


@pytest.mark.cpu_test
def test_fp8_w8a16_prebuilds_gmm_without_lhs_quantization(
    make_fp8_experts, monkeypatch, w8a16_on
):
    calls, prebuilt = [], []
    _stub_requant(monkeypatch, calls)
    monkeypatch.setattr(
        fp8_mod.moe_routing, "register_experts_start_buffer", lambda *a, **k: None
    )
    monkeypatch.setattr(
        fp8_mod, "prebuild_fused_moe_kernel", lambda **kw: prebuilt.append(kw)
    )
    monkeypatch.setattr(fused_moe_ep, "prebuild_fused_moe_ep", lambda *a, **k: None)
    monkeypatch.setattr(routing_moe, "prebuild_routing_moe", lambda *a, **k: None)

    layer = _make_layer(make_fp8_experts)
    layer.quant_method.process_weights_after_loading(layer)

    assert calls == ["silu"]
    assert layer.quant_method._tpu_fp8_w8a16 is True
    assert len(prebuilt) == 1 and prebuilt[0]["quantize_lhs"] is False


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("env", "value", "match"),
    [
        ("USE_MOE_FUSED_EP_KERNEL", "1", "USE_MOE_FUSED_EP_KERNEL"),
        ("MOE_FUSED_EP_KERNEL_IMPL", "v2", "USE_MOE_FUSED_EP_KERNEL"),
        ("MOE_FUSED_EP_KERNEL_IMPL", "adaptive", "USE_MOE_FUSED_EP_KERNEL"),
        ("TPU_USE_ROUTING_MOE", "1", "TPU_USE_ROUTING_MOE"),
    ],
)
def test_fp8_w8a16_refuses_w8a8_only_kernels(
    make_fp8_experts, monkeypatch, w8a16_on, env, value, match
):
    """The fused EP and routing MoE kernels run FP8 experts W8A8 only and do
    not fall back to GMM: loading fails, before any requantization."""
    monkeypatch.setenv(env, value)
    calls = []
    _stub_requant(monkeypatch, calls)

    layer = _make_layer(make_fp8_experts)
    w13_before = layer.w13_weight
    with pytest.raises(ValueError, match=f"tpu_moe_fp8_w8a16.*{match}"):
        layer.quant_method.process_weights_after_loading(layer)
    assert calls == []
    assert layer.w13_weight is w13_before
