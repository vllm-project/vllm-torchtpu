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
"""Tests for the TPU FusedMoEConfig is_act_and_mul=False patch and quant guards."""

import dataclasses
import hashlib
import inspect
from types import SimpleNamespace

import pytest
import torch
import vllm.model_executor.layers.fused_moe.config as fused_moe_config_mod
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.platforms import current_platform

from vllm_torchtpu import _patch_fused_moe_config_non_gated, patch_registry
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4 import (  # noqa: E501
    VllmCompressedTensorsW4ANMxfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
    VllmDeepseekV4Mxfp4MoEMethod,
    VllmMxfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod

# SHA-256 of upstream vLLM (v0.33.0) FusedMoEConfig.__post_init__ source.
_EXPECTED_POST_INIT_SHA256 = (
    "6d0ffa65096cf37afe4e2e628bd378c1cc0c9d68befdb70dff13e1f5258540e1"
)


def _make_cfg(
    activation: MoEActivation, *, intermediate_size: int = 256, tp_size: int = 1
) -> FusedMoEConfig:
    par = FusedMoEParallelConfig(
        tp_size=tp_size,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        pcp_size=1,
        pcp_rank=0,
        use_ep=False,
        all2all_backend="naive",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=16,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=intermediate_size,
        num_local_experts=16,
        num_logical_experts=16,
        device="cpu",
        routing_method=None,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
        activation=activation,
    )


@pytest.fixture
def patched_fused_moe_config():
    orig_post_init = FusedMoEConfig.__post_init__
    orig_mod_plat = fused_moe_config_mod.current_platform
    had_flag = hasattr(FusedMoEConfig, "_tpu_non_gated_patch")
    orig_flag = getattr(FusedMoEConfig, "_tpu_non_gated_patch", False)
    if had_flag:
        delattr(FusedMoEConfig, "_tpu_non_gated_patch")
    try:
        _patch_fused_moe_config_non_gated()
        yield
    finally:
        FusedMoEConfig.__post_init__ = orig_post_init
        fused_moe_config_mod.current_platform = orig_mod_plat
        if had_flag:
            FusedMoEConfig._tpu_non_gated_patch = orig_flag
        elif hasattr(FusedMoEConfig, "_tpu_non_gated_patch"):
            delattr(FusedMoEConfig, "_tpu_non_gated_patch")


def test_patch_registered_in_active_stages():
    targets = {p.target: p.stages for p in patch_registry.PATCHES}
    target = "vllm_torchtpu:_patch_fused_moe_config_non_gated"
    assert target in targets
    assert "platform_activation" in targets[target]
    assert "worker_init" in targets[target]


def test_upstream_post_init_source_fingerprint(patched_fused_moe_config):
    orig_fn = inspect.unwrap(FusedMoEConfig.__post_init__)
    digest = hashlib.sha256(inspect.getsource(orig_fn).encode("utf-8")).hexdigest()
    assert digest == _EXPECTED_POST_INIT_SHA256, (
        f"Upstream FusedMoEConfig.__post_init__ changed (got {digest}); "
        "re-audit _patch_fused_moe_config_non_gated."
    )


@pytest.mark.parametrize(
    ("is_tpu_val", "device_type"),
    [(False, "tpu"), (True, "tpu"), (True, "cpu")],
)
def test_tpu_non_gated_field_parity_with_cuda_alike(
    monkeypatch, patched_fused_moe_config, is_tpu_val, device_type
):
    monkeypatch.setattr(current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(current_platform, "device_type", "cuda")
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    cuda_cfg = _make_cfg(MoEActivation.RELU2_NO_MUL)

    monkeypatch.setattr(current_platform, "is_tpu", lambda: is_tpu_val)
    monkeypatch.setattr(current_platform, "device_type", device_type)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    tpu_cfg = _make_cfg(MoEActivation.RELU2_NO_MUL)

    assert current_platform.is_xpu() is False
    assert fused_moe_config_mod.current_platform.is_xpu() is False
    for f in dataclasses.fields(FusedMoEConfig):
        assert getattr(tpu_cfg, f.name) == getattr(cuda_cfg, f.name), f.name
    assert _make_cfg(MoEActivation.SILU).is_act_and_mul is True


def test_proxy_leaves_current_platform_untouched_on_success_and_failure(
    monkeypatch, patched_fused_moe_config
):
    monkeypatch.setattr(current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(current_platform, "device_type", "tpu")
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    assert "is_xpu" not in vars(current_platform)

    _make_cfg(MoEActivation.RELU2_NO_MUL)
    assert "is_xpu" not in vars(current_platform)
    assert fused_moe_config_mod.current_platform.is_xpu() is False

    with pytest.raises(AssertionError):
        _make_cfg(MoEActivation.RELU2_NO_MUL, intermediate_size=255, tp_size=2)
    assert "is_xpu" not in vars(current_platform)
    assert fused_moe_config_mod.current_platform.is_xpu() is False


def test_non_tpu_still_rejects_non_gated(monkeypatch, patched_fused_moe_config):
    monkeypatch.setattr(current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
        _make_cfg(MoEActivation.RELU2_NO_MUL)


def test_quantized_methods_reject_non_gated_before_weight_load():
    moe = SimpleNamespace(is_act_and_mul=False)
    for cls, args in [
        (VllmFp8MoEMethodTPU, (SimpleNamespace(weight_block_size=None), moe)),
        (VllmNvfp4MoEMethod, (SimpleNamespace(group_size=16), moe)),
        (VllmMxfp4MoEMethod, (moe,)),
        (VllmDeepseekV4Mxfp4MoEMethod, (moe,)),
    ]:
        with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
            cls(*args)

    layer = SimpleNamespace(moe_config=moe)
    for cls in (
        VllmCompressedTensorsW4A16MoEMethod,
        VllmCompressedTensorsW4ANMxfp4MoEMethod,
    ):
        method = cls.__new__(cls)
        method.moe = moe
        with pytest.raises(NotImplementedError, match="is_act_and_mul=False"):
            method.create_weights(layer, 4, 128, 256, torch.bfloat16)
