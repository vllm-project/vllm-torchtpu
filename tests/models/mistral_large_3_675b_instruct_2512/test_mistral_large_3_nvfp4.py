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
"""Compressed-tensors NVFP4 linear and MoE methods: CT names -> TPU NVFP4."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import _to_kernel_scale
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    VllmCompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
    VllmCompressedTensorsW4A4Nvfp4LinearMethod,
)

NVFP4_MODULE = "vllm_torchtpu.layers.adapter.quantization.nvfp4"


class FakeActivation:
    def __init__(self, value: str):
        self.value = value


class FakeRoutedExperts(RoutedExperts):
    """RoutedExperts without the vLLM config a real one needs."""

    def __init__(self, num_experts: int = 2):
        torch.nn.Module.__init__(self)
        self.moe_config = MagicMock()
        self.moe_config.num_experts = num_experts
        self.moe_config.experts_per_token = 2
        self.moe_config.moe_parallel_config = MagicMock()
        self.moe_config.moe_parallel_config.use_ep = False
        self.global_num_experts = num_experts
        self.activation = FakeActivation("silu")
        self.use_grouped_topk = False
        self.capture_fn = None


def make_linear_layer(input_size: int, output_size: int) -> LinearBase:
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.input_size = input_size
    layer.output_size = output_size
    return layer


def e4m3(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.float8_e4m3fn)


class TestLinear:
    def test_create_weights_registers_compressed_tensors_names(
        self, tensor_parallel_group
    ):
        method = VllmCompressedTensorsW4A4Nvfp4LinearMethod(MagicMock(), MagicMock())
        layer = make_linear_layer(64, 48)
        method.create_weights(
            layer, 64, [32, 16], 64, 48, torch.bfloat16, weight_loader=MagicMock()
        )
        assert layer.weight_packed.shape == (48, 32)
        assert layer.weight_packed.dtype == torch.uint8
        assert layer.weight_scale.shape == (48, 4)
        assert layer.weight_scale.dtype == torch.float8_e4m3fn
        assert layer.weight_global_scale.shape == (2,)
        assert torch.isnan(layer.weight_global_scale).all()
        assert layer.input_global_scale.shape == (2,)
        assert layer.logical_widths == [32, 16]

    def test_unloaded_global_scale_is_refused(self, tensor_parallel_group):
        method = VllmCompressedTensorsW4A4Nvfp4LinearMethod(MagicMock(), MagicMock())
        layer = make_linear_layer(64, 32)
        method.create_weights(
            layer, 64, [32], 64, 32, torch.bfloat16, weight_loader=MagicMock()
        )
        with pytest.raises(ValueError, match="weight_scale_2 was not loaded"):
            method.process_weights_after_loading(layer)

    def test_scales_divide_by_each_shards_global_scale(self):
        K, widths, group = 64, [32, 16], 16
        N = sum(widths)
        layer = make_linear_layer(K, N)
        layer.logical_widths = widths
        packed = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
        layer.weight_packed = torch.nn.Parameter(packed, requires_grad=False)
        block = e4m3(torch.arange(1, N * K // group + 1).reshape(N, K // group) % 7 + 1)
        layer.weight_scale = torch.nn.Parameter(block, requires_grad=False)
        divisors = torch.tensor([4.0, 0.5])
        layer.weight_global_scale = torch.nn.Parameter(divisors, requires_grad=False)
        layer.input_global_scale = torch.nn.Parameter(
            torch.ones(2), requires_grad=False
        )
        method = VllmCompressedTensorsW4A4Nvfp4LinearMethod(MagicMock(), MagicMock())

        with patch(f"{NVFP4_MODULE}.load_kmajor_fp4") as load:
            load.side_effect = lambda t: t
            method.process_weights_after_loading(layer)

        load.assert_called_once()
        assert torch.equal(load.call_args.args[0], packed)
        row_divisor = divisors.repeat_interleave(torch.tensor(widths)).unsqueeze(1)
        expected = _to_kernel_scale(block.to(torch.float32) / row_divisor)
        assert torch.allclose(layer.weight_scale, expected.unsqueeze(0))
        for gone in (
            "weight_packed",
            "weight_global_scale",
            "weight_scale_2",
            "input_global_scale",
        ):
            assert not hasattr(layer, gone)


class TestMoE:
    def test_create_weights_registers_compressed_tensors_names(self):
        layer = FakeRoutedExperts(num_experts=2)
        method = VllmCompressedTensorsW4A4Nvfp4MoEMethod(
            MagicMock(), MagicMock(is_act_and_mul=True)
        )
        method.create_weights(layer, 2, 64, 32, torch.bfloat16)
        assert layer.w13_weight_packed.shape == (2, 64, 32)
        assert layer.w2_weight_packed.shape == (2, 64, 16)
        assert layer.w13_weight_scale.shape == (2, 64, 4)
        assert layer.w2_weight_scale.shape == (2, 64, 2)
        assert layer.w13_weight_global_scale.shape == (2, 2)
        assert layer.w2_weight_global_scale.shape == (2,)
        assert torch.isnan(layer.w13_weight_global_scale).all()
        assert torch.isnan(layer.w2_weight_global_scale).all()
        assert method.group_size == 16

    def test_unloaded_global_scale_is_refused(self):
        layer = FakeRoutedExperts(num_experts=2)
        method = VllmCompressedTensorsW4A4Nvfp4MoEMethod(
            MagicMock(), MagicMock(has_bias=False, is_act_and_mul=True)
        )
        method.create_weights(layer, 2, 64, 32, torch.bfloat16)
        layer.w13_weight_global_scale.data.fill_(1.0)
        with pytest.raises(ValueError, match="w2_weight_global_scale was not loaded"):
            method.process_weights_after_loading(layer)

    def test_scales_divide_by_each_projections_global_scale(self, monkeypatch):
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
        E, inter, H, group = 2, 16, 64, 16
        layer = FakeRoutedExperts(num_experts=E)

        def param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        layer.w13_weight_packed = param(
            torch.randint(0, 256, (E, 2 * inter, H // 2), dtype=torch.uint8)
        )
        layer.w2_weight_packed = param(
            torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8)
        )
        w13_block = e4m3(torch.full((E, 2 * inter, H // group), 2.0))
        w2_block = e4m3(torch.full((E, H, inter // group), 3.0))
        layer.w13_weight_scale = param(w13_block)
        layer.w2_weight_scale = param(w2_block)
        g13 = torch.tensor([[2.0, 4.0], [8.0, 0.5]])
        g2 = torch.tensor([4.0, 0.25])
        layer.w13_weight_global_scale = param(g13)
        layer.w2_weight_global_scale = param(g2)
        layer.w13_input_global_scale = param(torch.ones(E, 2))
        layer.w2_input_global_scale = param(torch.ones(E))
        method = VllmCompressedTensorsW4A4Nvfp4MoEMethod(
            MagicMock(), MagicMock(has_bias=False, is_act_and_mul=True)
        )

        with (
            patch(f"{NVFP4_MODULE}.load_kmajor_fp4", side_effect=lambda t: t),
            patch(f"{NVFP4_MODULE}.moe_routing.register_experts_start_buffer"),
            patch(f"{NVFP4_MODULE}.prebuild_fused_moe_kernel"),
        ):
            method.process_weights_after_loading(layer)

        gate = 2.0 / g13[:, 0].view(-1, 1, 1).expand(E, inter, H // group)
        up = 2.0 / g13[:, 1].view(-1, 1, 1).expand(E, inter, H // group)
        expected_w13 = _to_kernel_scale(torch.cat([gate, up], dim=1))
        expected_w2 = _to_kernel_scale(
            3.0 / g2.view(-1, 1, 1).expand(E, H, inter // group)
        )
        assert torch.allclose(layer.w13_weight_scale, expected_w13)
        assert torch.allclose(layer.w2_weight_scale, expected_w2)
        for gone in (
            "w13_weight_packed",
            "w2_weight_packed",
            "w13_weight_global_scale",
            "w2_weight_global_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
            "w13_input_global_scale",
            "w2_input_global_scale",
        ):
            assert not hasattr(layer, gone)
