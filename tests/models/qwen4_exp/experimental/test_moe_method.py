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
"""The model-owned FP8 MoE method, on CPU."""

from types import SimpleNamespace as NS

import pytest
import torch

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.models.qwen4_exp.experimental import moe_method
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)


def _shared_method():
    return VllmFp8MoEMethodTPU.__new__(VllmFp8MoEMethodTPU)


@pytest.mark.parametrize("ag_lead", [False, True])
@pytest.mark.parametrize("sp", [False, True])
def test_own_moe_layer_swaps_only_the_shared_fp8_method(sp, ag_lead, monkeypatch):
    if ag_lead:
        set_features(monkeypatch, MOE_ADAPTIVE_AG_LEAD_AXIS=True)
    else:
        set_features(monkeypatch, MOE_ADAPTIVE_AG_LEAD_AXIS=False)
    layer = torch.nn.Module()
    layer.quant_method = method = _shared_method()
    assert moe_method.own_moe_layer(layer, sequence_parallel_variant=sp)
    assert layer.quant_method is method
    assert type(method) is moe_method.Qwen4ExpFp8MoEMethod
    assert getattr(layer, adaptive_moe.AG_LEAD_AXIS_ATTR) is ag_lead
    assert getattr(layer, adaptive_moe.SEQUENCE_PARALLEL_VARIANT_ATTR) is sp

    other = torch.nn.Module()
    other.quant_method = NS()
    assert not moe_method.own_moe_layer(other, sequence_parallel_variant=True)
    assert not hasattr(other, adaptive_moe.AG_LEAD_AXIS_ATTR)


def _owned(adaptive):
    method = _shared_method()
    method.__class__ = moe_method.Qwen4ExpFp8MoEMethod
    method._use_adaptive_fused_moe = adaptive
    return method


def test_apply_runs_the_fused_decode_first(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: "decoded", raising=False
    )
    assert _owned(True).apply_monolithic(NS(), None, None) == "decoded"


def test_apply_runs_the_model_adaptive_op_with_its_scales(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    seen = []
    monkeypatch.setattr(
        adaptive_moe,
        "run_adaptive_fused_moe",
        lambda owner, x, w1, w2, s1, s2, logits: seen.append((s1, s2)) or "out",
    )
    layer = torch.nn.Module()
    layer.w13_weight = layer.w2_weight = None
    layer.w13_weight_scale_inv = torch.ones(4, 1, 1, 8)
    layer.w2_weight_scale_inv = torch.ones(4, 1, 1, 6)
    assert _owned(True).apply_monolithic(layer, "x", "logits") == "out"
    ((s1, s2),) = seen
    assert s1.shape == (4, 1, 1, 8)
    assert s2.shape == (4, 1, 1, 6)


@pytest.mark.parametrize("skip_unrouted", [False, True])
@pytest.mark.parametrize("skip_padded", [False, True])
def test_apply_masks_padded_router_logits_for_the_adaptive_op(
    skip_unrouted, skip_padded, monkeypatch
):
    # The served reference's VllmFp8MoEMethodTPU.apply_monolithic: padded rows'
    # logits become NaN (routed nowhere) under both flags.
    from vllm_torchtpu.layers.adapter import token_padding
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    set_features(
        monkeypatch,
        MOE_ADAPTIVE_SKIP_UNROUTED=skip_unrouted,
        TPU_MOE_SKIP_PADDED_TOKENS=skip_padded,
    )
    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        token_padding, "mask_router_logits_for_padding", lambda t: ("masked", t)
    )
    seen = []
    monkeypatch.setattr(
        adaptive_moe,
        "run_adaptive_fused_moe",
        lambda owner, x, w1, w2, s1, s2, logits: seen.append(logits) or "out",
    )
    layer = torch.nn.Module()
    layer.w13_weight = layer.w2_weight = None
    layer.w13_weight_scale_inv = torch.ones(4, 1, 1, 8)
    layer.w2_weight_scale_inv = torch.ones(4, 1, 1, 6)
    assert _owned(True).apply_monolithic(layer, "x", "logits") == "out"
    want = ("masked", "logits") if skip_unrouted and skip_padded else "logits"
    assert seen == [want]


def test_apply_without_adaptive_keeps_the_shared_path(monkeypatch):
    from vllm_torchtpu.models.qwen4_exp.experimental import moe_decode

    monkeypatch.setattr(
        moe_decode, "fused_moe_decode_forward", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        VllmFp8MoEMethodTPU, "apply_monolithic", lambda self, *a: "shared"
    )
    assert _owned(False).apply_monolithic(NS(), "x", "logits") == "shared"
