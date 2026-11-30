# Copyright 2025 Google LLC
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
"""Unit tests for QUANTIZE_ON_LOAD_PREFIXES and should_quantize_on_load."""

from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu.layers.adapter.quantization.configs import (
    VllmQuantConfig,
    should_quantize_on_load,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8LinearMethodTPU,
    VllmFp8MoEMethodTPU,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedFusedMoEMethod,
    VllmUnquantizedLinearMethod,
)


@pytest.fixture
def linear_layer():
    """A bare LinearBase instance for testing get_quant_method dispatch."""
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.output_size = 32
    layer.input_size = 64
    return layer


@pytest.fixture
def moe_layer():
    """A bare RoutedExperts instance for testing get_quant_method dispatch."""
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = MagicMock()
    layer.moe_config.moe_parallel_config.use_ep = False
    layer.moe_config.has_bias = False
    return layer


@pytest.fixture(autouse=True)
def mock_vllm_config(monkeypatch):
    """Ensure VllmQuantConfig.vllm_config is set for get_linear_config."""
    monkeypatch.setattr(VllmQuantConfig, "vllm_config", MagicMock())


class TestShouldQuantizeOnLoad:
    def test_empty_env_returns_false(self, monkeypatch):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "")
        assert not should_quantize_on_load("model.layers.0.self_attn.q_proj")

    def test_single_prefix_match(self, monkeypatch):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "self_attn")
        assert should_quantize_on_load("model.layers.0.self_attn.q_proj")
        assert should_quantize_on_load("model.layers.0.self_attn.attn")
        assert not should_quantize_on_load("model.layers.0.mlp.gate_proj")

    def test_dot_bounded_prevents_partial_substring_match(self, monkeypatch):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "attn")
        # "attn" should not match "self_attn" as a partial token
        assert not should_quantize_on_load("model.layers.0.self_attn.q_proj")
        # "attn" should match ".attn." as a dot-bounded token
        assert should_quantize_on_load("model.layers.0.self_attn.attn")

    def test_multiple_prefixes(self, monkeypatch):
        monkeypatch.setenv(
            "QUANTIZE_ON_LOAD_PREFIXES", "self_attn,shared_experts,layers.0.mlp"
        )
        assert should_quantize_on_load("model.layers.2.self_attn.o_proj")
        assert should_quantize_on_load("model.layers.5.shared_experts.down_proj")
        assert should_quantize_on_load("model.layers.0.mlp.gate_up_proj")
        assert not should_quantize_on_load("model.layers.1.mlp.gate_up_proj")


class TestUnquantizedConfigQuantizeOnLoadDispatch:
    def test_matching_linear_layer_uses_fp8_method(self, monkeypatch, linear_layer):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "self_attn")
        cfg = VllmUnquantizedConfig()
        method = cfg.get_quant_method(
            linear_layer, prefix="model.layers.0.self_attn.q_proj"
        )
        assert isinstance(method, VllmFp8LinearMethodTPU)

    def test_kv_b_proj_is_skipped_for_linear_method(self, monkeypatch, linear_layer):
        """kv_b_proj must remain unquantized here because MLAAttention slices
        W_UK_T/W_UV and quantizes them separately.
        """
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "self_attn")
        cfg = VllmUnquantizedConfig()
        method = cfg.get_quant_method(
            linear_layer, prefix="model.layers.0.self_attn.kv_b_proj"
        )
        assert isinstance(method, VllmUnquantizedLinearMethod)

    def test_non_matching_linear_layer_uses_unquantized_method(
        self, monkeypatch, linear_layer
    ):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "self_attn")
        cfg = VllmUnquantizedConfig()
        method = cfg.get_quant_method(
            linear_layer, prefix="model.layers.0.mlp.down_proj"
        )
        assert isinstance(method, VllmUnquantizedLinearMethod)

    def test_matching_moe_layer_uses_online_fp8_moe_method(
        self, monkeypatch, moe_layer
    ):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "experts")
        cfg = VllmUnquantizedConfig()
        method = cfg.get_quant_method(moe_layer, prefix="model.layers.0.mlp.experts")
        assert isinstance(method, VllmFp8MoEMethodTPU)
        assert not method.quant_config.is_checkpoint_fp8_serialized
        assert method.weight_block_size is None

    def test_matching_moe_layer_with_bias_raises(self, monkeypatch, moe_layer):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "experts")
        moe_layer.moe_config.has_bias = True
        cfg = VllmUnquantizedConfig()
        with pytest.raises(NotImplementedError, match="expert bias"):
            cfg.get_quant_method(moe_layer, prefix="model.layers.0.mlp.experts")

    def test_experts_prefix_leaves_shared_experts_and_attention_unquantized(
        self, monkeypatch, linear_layer
    ):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "experts")
        cfg = VllmUnquantizedConfig()
        for prefix in (
            "model.layers.0.mlp.shared_experts.down_proj",
            "model.layers.0.self_attn.qkv_proj",
        ):
            method = cfg.get_quant_method(linear_layer, prefix=prefix)
            assert isinstance(method, VllmUnquantizedLinearMethod)

    def test_non_matching_moe_layer_uses_unquantized_method(
        self, monkeypatch, moe_layer
    ):
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "self_attn")
        cfg = VllmUnquantizedConfig()
        # CPU CI does not register torch's TPU device type.
        with set_current_vllm_config(
            VllmConfig(device_config=DeviceConfig(device="cpu"))
        ):
            method = cfg.get_quant_method(
                moe_layer, prefix="model.layers.0.mlp.experts"
            )
        assert isinstance(method, VllmUnquantizedFusedMoEMethod)

    @pytest.mark.parametrize(
        "env, shared",
        [
            # Qwen3.5 / Qwen3-Next: Qwen3NextSparseMoeBlock names it shared_expert.
            ("experts,shared_expert", "shared_expert"),
            # DeepSeek-V2/V3, GLM: DeepseekV2MoE names it shared_experts.
            ("experts,shared_experts", "shared_experts"),
        ],
    )
    def test_experts_and_shared_expert_are_both_quantized(
        self, monkeypatch, linear_layer, moe_layer, env, shared
    ):
        """What FUSED_MOE_DECODE_KERNEL needs on a BF16 checkpoint: FP8 routed
        experts and an FP8 per-channel shared expert, while the shared-expert
        gate and attention stay BF16."""
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", env)
        cfg = VllmUnquantizedConfig()
        mlp = "model.language_model.layers.3.mlp"
        with set_current_vllm_config(
            VllmConfig(device_config=DeviceConfig(device="cpu"))
        ):
            moe_method = cfg.get_quant_method(moe_layer, prefix=f"{mlp}.experts")
        assert isinstance(moe_method, VllmFp8MoEMethodTPU)
        for proj in ("gate_up_proj", "down_proj"):
            method = cfg.get_quant_method(linear_layer, prefix=f"{mlp}.{shared}.{proj}")
            assert isinstance(method, VllmFp8LinearMethodTPU)
            assert not method.quant_config.is_checkpoint_fp8_serialized
        for prefix in (
            f"{mlp}.shared_expert_gate",
            "model.language_model.layers.3.self_attn.qkv_proj",
        ):
            method = cfg.get_quant_method(linear_layer, prefix=prefix)
            assert isinstance(method, VllmUnquantizedLinearMethod)

    def test_shared_experts_does_not_match_qwen_shared_expert(
        self, monkeypatch, linear_layer
    ):
        """Matching is exact per dotted component: the DeepSeek spelling leaves
        Qwen3.5's shared expert BF16, and the fused decode kernel then declines
        every layer."""
        monkeypatch.setenv("QUANTIZE_ON_LOAD_PREFIXES", "experts,shared_experts")
        cfg = VllmUnquantizedConfig()
        method = cfg.get_quant_method(
            linear_layer, prefix="model.layers.0.mlp.shared_expert.down_proj"
        )
        assert isinstance(method, VllmUnquantizedLinearMethod)
