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
"""Tests for NVFP4 (ModelOpt FP4) quantization support for TPU.

Verifies helper functions (fresh_buffer, _to_kernel_scale, _requant_moe_w4a8),
VllmNvfp4Config dispatch, VllmNvfp4LinearMethod (create_weights,
process_weights_after_loading, apply), and VllmNvfp4MoEMethod (create_weights,
process_weights_after_loading across W4A16 and W4A8 paths, apply_monolithic,
dummy-load expert initialization).
"""

import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoeWeightScaleSupported,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
)

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import expert_placement, routing_moe
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4LinearMethod,
    VllmNvfp4MoEMethod,
    _NullInputQuantKernel,
    _requant_moe_w4a8,
    _to_kernel_scale,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedFusedMoEMethod,
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.layers.core.quantization import unpack_uint8_to_fp4
from vllm_torchtpu.utils import fresh_buffer


class FakeActivation:
    """Mimics MoEActivation enum or object with a value attribute."""

    def __init__(self, value: str):
        self.value = value


class FakeRoutedExperts(RoutedExperts):
    """Subclass RoutedExperts for isolated unit tests without full vLLM setup."""

    def __init__(
        self,
        num_experts: int = 4,
        experts_per_token: int = 2,
        activation: str = "silu",
        use_ep: bool = False,
    ):
        torch.nn.Module.__init__(self)
        self.moe_config = MagicMock()
        self.moe_config.num_experts = num_experts
        self.moe_config.experts_per_token = experts_per_token
        self.moe_config.ep_size = 1
        self.moe_config.ep_rank = 0
        self.moe_config.pcp_size = 1
        self.moe_config.dp_size = 1
        self.moe_config.is_sequence_parallel = False
        self.moe_config.skip_final_all_reduce = False
        self.moe_config.swiglu_alpha = 1.702
        self.moe_config.swiglu_limit = 7.0
        self.moe_config.swiglu_beta = 1.0
        self.moe_config.moe_parallel_config = MagicMock()
        self.moe_config.moe_parallel_config.use_ep = use_ep
        self.global_num_experts = num_experts
        self.expert_placement_strategy = "linear"
        self.activation = FakeActivation(activation)
        self.use_grouped_topk = False
        # Set by VllmMoERunner; moe_routing.route reads them.
        self.capture_fn = None
        self._tpu_routing_counts = None


def make_linear_layer(input_size: int = 64, output_size: int = 32) -> LinearBase:
    """Create a bare LinearBase instance for testing without initializing TP groups."""
    layer = LinearBase.__new__(LinearBase)
    torch.nn.Module.__init__(layer)
    layer.input_size = input_size
    layer.output_size = output_size
    return layer


class TestNvfp4Helpers:
    """Tests for low-level memory and scale helper routines."""

    def test_fresh(self):
        t = torch.randn(4, 8, dtype=torch.float32)
        f = fresh_buffer(t)
        assert torch.equal(f, t)
        assert f.data_ptr() != t.data_ptr()
        assert f.dtype == t.dtype
        assert f.device == t.device

    def test_to_kernel_scale_2d(self):
        out_dim, num_blocks = 32, 4
        s = torch.randn(out_dim, num_blocks, dtype=torch.float32)
        k = _to_kernel_scale(s)
        # Expected shape: [num_blocks, 1, out_dim]
        assert k.shape == (num_blocks, 1, out_dim)
        assert torch.equal(k.squeeze(1), s.transpose(-1, -2))
        assert k.is_contiguous()

    def test_to_kernel_scale_3d(self):
        num_experts, out_dim, num_blocks = 2, 32, 4
        s = torch.randn(num_experts, out_dim, num_blocks, dtype=torch.float32)
        k = _to_kernel_scale(s)
        # Expected shape: [num_experts, num_blocks, 1, out_dim]
        assert k.shape == (num_experts, num_blocks, 1, out_dim)
        assert torch.equal(k.squeeze(2), s.transpose(-1, -2))
        assert k.is_contiguous()

    def test_requant_moe_w4a8_aligned(self):
        E, two_i, H, block = 2, 32, 32, 16
        inter = two_i // 2
        w13_u8 = torch.randint(0, 256, (E, two_i, H // 2), dtype=torch.uint8)
        w13_scale_f = torch.rand(E, two_i, H // 16, dtype=torch.float32) + 0.1
        w2_u8 = torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8)
        w2_scale_f = torch.rand(E, H, inter // 16, dtype=torch.float32) + 0.1

        w13_out, w13_s4, w2_out, w2_s4 = _requant_moe_w4a8(
            w13_u8, w13_scale_f, w2_u8, w2_scale_f, block
        )

        assert w13_out.shape == (E, two_i, H // 2)
        assert w13_s4.shape == (E, H // block, 1, two_i)
        assert w2_out.shape == (E, H, inter // 2)
        assert w2_s4.shape == (E, inter // block, 1, H)

    def test_requant_moe_w4a8_padded(self):
        # When inter is not a multiple of block (e.g., inter=16, block=32)
        E, two_i, H, block = 2, 32, 32, 32
        inter = two_i // 2  # 16
        # align_to(16, 32) -> 32, inter_pad = 16, 2 * I_pad = 64
        w13_u8 = torch.randint(0, 256, (E, two_i, H // 2), dtype=torch.uint8)
        w13_scale_f = torch.rand(E, two_i, H // 16, dtype=torch.float32) + 0.1
        w2_u8 = torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8)
        w2_scale_f = torch.rand(E, H, inter // 16, dtype=torch.float32) + 0.1

        w13_out, w13_s4, w2_out, w2_s4 = _requant_moe_w4a8(
            w13_u8, w13_scale_f, w2_u8, w2_scale_f, block
        )

        assert w13_out.shape == (E, 64, H // 2)
        assert w13_s4.shape == (E, H // block, 1, 64)
        assert w2_out.shape == (E, H, 32 // 2)
        assert w2_s4.shape == (E, 32 // block, 1, H)

    def test_requant_moe_w4a8_unaligned_hidden_raises(self):
        # Contracting dim H must be divisible by block
        E, two_i, H_unaligned, block = 2, 32, 30, 16
        w13_u8 = torch.randint(0, 256, (E, two_i, H_unaligned // 2), dtype=torch.uint8)
        w13_scale_f = torch.rand(E, two_i, 2, dtype=torch.float32)
        w2_u8 = torch.randint(0, 256, (E, H_unaligned, 8), dtype=torch.uint8)
        w2_scale_f = torch.rand(E, H_unaligned, 1, dtype=torch.float32)

        with pytest.raises(AssertionError, match="divisible by block"):
            _requant_moe_w4a8(w13_u8, w13_scale_f, w2_u8, w2_scale_f, block)


@pytest.mark.tpu_test
class TestNvfp4Config:
    """Tests for VllmNvfp4Config get_name and get_quant_method dispatch."""

    def test_get_name(self):
        assert VllmNvfp4Config.get_name() == "modelopt_fp4"

    def test_get_quant_method_linear_quantized(self):
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        cfg.vllm_config = MagicMock()
        layer = make_linear_layer(64, 32)
        method = cfg.get_quant_method(layer, "model.layers.0.self_attn.q_proj")
        assert isinstance(method, VllmNvfp4LinearMethod)
        assert method.quant_config is cfg

    def test_get_quant_method_linear_excluded(self):
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        cfg.exclude_modules = ["model.layers.0.skip"]
        layer = make_linear_layer(64, 32)
        method = cfg.get_quant_method(layer, "model.layers.0.skip")
        assert isinstance(method, VllmUnquantizedLinearMethod)

    def test_get_quant_method_moe_quantized(self):
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        cfg.vllm_config = MagicMock()
        cfg.vllm_config.parallel_config.enable_expert_parallel = False
        layer = FakeRoutedExperts()
        method = cfg.get_quant_method(layer, "model.layers.0.block")
        assert isinstance(method, VllmNvfp4MoEMethod)
        assert method.quant_config is cfg

    def test_get_quant_method_moe_excluded(self, vllm_config_context):
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        cfg.vllm_config = MagicMock()
        cfg.vllm_config.parallel_config.enable_expert_parallel = False
        cfg.exclude_modules = ["model.layers.0.skip_moe"]
        layer = FakeRoutedExperts()
        method = cfg.get_quant_method(layer, "model.layers.0.skip_moe")
        assert isinstance(method, VllmUnquantizedFusedMoEMethod)

    def test_get_quant_method_attention_returns_none(self):
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        layer = Attention.__new__(Attention)
        torch.nn.Module.__init__(layer)
        assert cfg.get_quant_method(layer, "model.layers.0.self_attn") is None

    def test_get_quant_method_other_layer_returns_none(self):
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4"})
        layer = torch.nn.Linear(16, 16)
        assert cfg.get_quant_method(layer, "model.norm") is None


class TestNvfp4ModulesToNotConvert:
    """Checkpoints exported through transformers list their unquantized
    modules in modules_to_not_convert; from_config adds them to the
    exclusions."""

    def test_adds_listed_modules_after_existing_exclusions(self):
        cfg = VllmNvfp4Config.from_config(
            {
                "quant_algo": "NVFP4",
                "ignore": ["lm_head", "model.layers.0.self_attn.o_proj"],
                "modules_to_not_convert": [
                    "model.layers.0.self_attn.o_proj",
                    "model.layers.0.mlp.gate",
                ],
            }
        )
        assert cfg.exclude_modules == [
            "lm_head",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate",
        ]

    @pytest.mark.parametrize("not_converted", [{}, {"modules_to_not_convert": None}])
    def test_missing_field_keeps_exclusions(self, not_converted):
        cfg = VllmNvfp4Config.from_config(
            {"quant_algo": "NVFP4", "ignore": ["lm_head"], **not_converted}
        )
        assert cfg.exclude_modules == ["lm_head"]

    def test_listed_linear_dispatches_unquantized(self):
        cfg = VllmNvfp4Config.from_config(
            {
                "quant_algo": "NVFP4",
                "modules_to_not_convert": ["model.layers.0.mlp.pre_expert_proj"],
            }
        )
        layer = make_linear_layer(64, 32)
        method = cfg.get_quant_method(layer, "model.layers.0.mlp.pre_expert_proj")
        assert isinstance(method, VllmUnquantizedLinearMethod)
        assert not cfg.is_layer_excluded("model.layers.0.mlp.post_expert_proj")


class TestNvfp4LinearMethod:
    """Tests for VllmNvfp4LinearMethod weight creation, processing, and apply."""

    def test_null_input_quant_kernel(self):
        kernel = _NullInputQuantKernel()
        assert kernel.input_quant_key() is None

    def test_create_weights_marks_weight_scale_2_unloaded(self):
        quant_config = MagicMock(group_size=16)
        linear_config = MagicMock()
        method = VllmNvfp4LinearMethod(quant_config, linear_config)
        assert method.ctx.group_size == 16
        assert method.akey is None
        assert method.spec is not None
        layer = make_linear_layer(64, 32)
        upstream_loader = MagicMock()

        def mock_base_create_weights(self, lyr, *args, **kwargs):
            lyr.input_scale = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            lyr.input_scale.weight_loader = upstream_loader
            lyr.weight_scale_2 = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            lyr.weight_scale_2.weight_loader = upstream_loader

        with patch(
            "vllm.model_executor.layers.quantization.modelopt.ModelOptLinearMethod.create_weights",
            mock_base_create_weights,
        ):
            method.create_weights(
                layer,
                64,
                [32],
                64,
                32,
                torch.bfloat16,
                weight_loader=upstream_loader,
            )

        # Upstream PerTensorScaleParameter weight_loader is preserved intact.
        assert layer.input_scale.weight_loader is upstream_loader
        assert layer.weight_scale_2.weight_loader is upstream_loader
        # An unloaded global scale is marked with NaN.
        assert torch.isnan(layer.weight_scale_2).all()

    def test_process_weights_after_loading(self):
        K, N, group_size = 64, 32, 16
        global_scale = 2.5
        layer = make_linear_layer(K, N)
        layer.logical_widths = [N]
        layer.weight = torch.nn.Parameter(
            torch.randint(0, 256, (N, K // 2), dtype=torch.uint8), requires_grad=False
        )
        block_scale = torch.arange(
            1, N * (K // group_size) + 1, dtype=torch.float32
        ).reshape(N, K // group_size)
        layer.weight_scale = torch.nn.Parameter(
            block_scale.clone(), requires_grad=False
        )
        layer.weight_scale_2 = torch.nn.Parameter(
            torch.tensor([global_scale], dtype=torch.float32), requires_grad=False
        )
        layer.input_scale = torch.nn.Parameter(
            torch.ones(1, dtype=torch.float32), requires_grad=False
        )
        method = VllmNvfp4LinearMethod(MagicMock(group_size=group_size), MagicMock())

        with patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
        ) as mock_load:
            mock_load.side_effect = lambda t: torch.zeros(K, N, dtype=torch.uint8)
            method.process_weights_after_loading(layer)

        assert layer.weight.shape == (K, N)
        assert layer.weight_scale.shape == (1, K // group_size, 1, N)
        expected_scale = _to_kernel_scale(block_scale * global_scale).unsqueeze(0)
        assert torch.allclose(layer.weight_scale, expected_scale)
        assert not hasattr(layer, "weight_scale_2")
        assert not hasattr(layer, "input_scale")

    @pytest.mark.parametrize(
        ("make_layer", "shard_specs"),
        [
            pytest.param(
                lambda K, cfg: MergedColumnParallelLinear(
                    input_size=K,
                    output_sizes=[16, 8],
                    bias=False,
                    quant_config=cfg,
                    params_dtype=torch.bfloat16,
                ),
                [(0, 16, 0.03), (1, 8, 0.05)],
                id="MergedColumnParallelLinear",
            ),
            pytest.param(
                lambda K, cfg: QKVParallelLinear(
                    hidden_size=K,
                    head_size=8,
                    total_num_heads=4,
                    total_num_kv_heads=2,
                    bias=False,
                    quant_config=cfg,
                    params_dtype=torch.bfloat16,
                ),
                [("q", 32, 0.02), ("k", 16, 0.05), ("v", 16, 0.08)],
                id="QKVParallelLinear",
            ),
        ],
    )
    def test_real_fused_layers_per_shard_global_scale(
        self, tensor_parallel_group, make_layer, shard_specs
    ):
        """Real vLLM fused linears load distinct per-shard global scales via
        upstream PerTensorScaleParameter + weight_loader_v2."""
        del tensor_parallel_group
        K, group_size = 64, 16
        num_blocks = K // group_size
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4", "group_size": 16})
        layer = make_layer(K, cfg)
        N = sum(rows for _, rows, _ in shard_specs)

        expected_blocks = []
        for idx, (shard_id, rows, global_scale) in enumerate(shard_specs):
            # Distinct E4M3 block scales per shard and block so dropping
            # block scales or mis-ordering shards fails the check.
            raw_scale = (
                torch.linspace(0.5 + idx * 0.25, 2.0 + idx * 0.25, rows * num_blocks)
                .reshape(rows, num_blocks)
                .to(torch.float8_e4m3fn)
            )
            layer.weight_scale.weight_loader(layer.weight_scale, raw_scale, shard_id)
            layer.weight_scale_2.weight_loader(
                layer.weight_scale_2, torch.tensor(global_scale), shard_id
            )
            expected_blocks.append(raw_scale.to(torch.float32) * global_scale)

        with patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
        ) as mock_load:
            mock_load.side_effect = lambda t: torch.zeros(K, N, dtype=torch.uint8)
            layer.quant_method.process_weights_after_loading(layer)

        expected_scale = _to_kernel_scale(torch.cat(expected_blocks, dim=0)).unsqueeze(
            0
        )
        assert torch.allclose(layer.weight_scale, expected_scale)

    def test_process_weights_unloaded_global_scale_raises(self, tensor_parallel_group):
        # The checkpoint supplied a global scale for shard 0 only.
        del tensor_parallel_group
        cfg = VllmNvfp4Config.from_config({"quant_algo": "NVFP4", "group_size": 16})
        layer = MergedColumnParallelLinear(
            input_size=64,
            output_sizes=[16, 16],
            bias=False,
            quant_config=cfg,
            params_dtype=torch.bfloat16,
        )
        layer.weight_scale_2.weight_loader(layer.weight_scale_2, torch.tensor(1.0), 0)

        with pytest.raises(ValueError, match="was not loaded for every shard"):
            layer.quant_method.process_weights_after_loading(layer)

    @pytest.mark.parametrize(
        ("logical_widths", "match"),
        [([32], "global scales for 1 output partitions"), ([16, 8], "do not cover")],
    )
    def test_process_weights_mismatched_logical_widths_raises(
        self, logical_widths, match
    ):
        layer = make_linear_layer(64, 32)
        layer.logical_widths = logical_widths
        layer.weight_scale = torch.nn.Parameter(
            torch.ones(32, 4, dtype=torch.float32), requires_grad=False
        )
        layer.weight_scale_2 = torch.nn.Parameter(
            torch.tensor([1.0, 2.0]), requires_grad=False
        )
        method = VllmNvfp4LinearMethod(MagicMock(group_size=16), MagicMock())

        with pytest.raises(AssertionError, match=match):
            method.process_weights_after_loading(layer)

    def test_apply_without_bias(self):
        layer = make_linear_layer(64, 32)
        layer.weight = torch.nn.Parameter(torch.empty(64, 32), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(
            torch.empty(1, 4, 1, 32), requires_grad=False
        )
        x = torch.randn(4, 64)
        method = VllmNvfp4LinearMethod(MagicMock(group_size=16), MagicMock())

        with patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.quantized_matmul_fp4"
        ) as mock_matmul:
            mock_matmul.return_value = torch.ones(4, 32)
            out = method.apply(layer, x)
            assert torch.equal(out, torch.ones(4, 32))
            mock_matmul.assert_called_once_with(x, layer.weight, layer.weight_scale)

    def test_apply_with_bias(self):
        layer = make_linear_layer(64, 32)
        layer.weight = torch.nn.Parameter(torch.empty(64, 32), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(
            torch.empty(1, 4, 1, 32), requires_grad=False
        )
        x = torch.randn(4, 64)
        bias = torch.full((32,), 3.0)
        method = VllmNvfp4LinearMethod(MagicMock(group_size=16), MagicMock())

        with patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.quantized_matmul_fp4",
            return_value=torch.ones(4, 32),
        ):
            out = method.apply(layer, x, bias=bias)
            assert torch.equal(out, torch.full((4, 32), 4.0))


class TestNvfp4MoEMethod:
    """Tests for VllmNvfp4MoEMethod weight creation, processing, and
    forward execution.
    """

    def test_moe_properties(self):
        moe_cfg = MagicMock(has_bias=False, is_act_and_mul=True)
        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), moe_cfg)
        assert method.is_monolithic is True
        assert method.group_size == 16
        assert method.use_global_sf is False
        assert method.get_fused_moe_quant_config(None) is None

        with patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
            return_value=True,
        ):
            assert method.supports_internal_mk is True

        with patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
            return_value=False,
        ):
            assert method.supports_internal_mk is False

    def test_moe_create_weights_sets_quant_method_attrs(self):
        layer = FakeRoutedExperts()
        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)

        def mock_moe_create_weights(self, lyr, *args, **kwargs):
            lyr.w13_weight_scale = torch.nn.Parameter(
                torch.empty(0), requires_grad=False
            )
            lyr.w2_weight_scale = torch.nn.Parameter(
                torch.empty(0), requires_grad=False
            )
            lyr.w13_weight_scale_2 = torch.nn.Parameter(
                torch.empty(0), requires_grad=False
            )
            lyr.w2_weight_scale_2 = torch.nn.Parameter(
                torch.empty(0), requires_grad=False
            )

        with patch(
            "vllm.model_executor.layers.quantization.modelopt.ModelOptNvFp4FusedMoE.create_weights",
            mock_moe_create_weights,
        ):
            method.create_weights(layer, 4, 128, 64, torch.bfloat16)

        assert (
            layer.w13_weight_scale.quant_method
            == FusedMoeWeightScaleSupported.BLOCK.value
        )
        assert (
            layer.w2_weight_scale.quant_method
            == FusedMoeWeightScaleSupported.BLOCK.value
        )
        assert (
            layer.w13_weight_scale_2.quant_method
            == FusedMoeWeightScaleSupported.TENSOR.value
        )
        assert (
            layer.w2_weight_scale_2.quant_method
            == FusedMoeWeightScaleSupported.TENSOR.value
        )

    def test_process_weights_validation_guards(self):
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16), MagicMock(has_bias=False, is_act_and_mul=True)
        )

        # 1. Non-RoutedExperts layer
        with pytest.raises(AssertionError):
            method.process_weights_after_loading(torch.nn.Module())

        # 2. Layer with bias
        layer = FakeRoutedExperts()
        method_bias = VllmNvfp4MoEMethod(
            MagicMock(group_size=16), MagicMock(has_bias=True, is_act_and_mul=True)
        )
        with pytest.raises(AssertionError, match="does not support bias"):
            method_bias.process_weights_after_loading(layer)

        # 3. Non act_and_mul activation
        method_non_gated = VllmNvfp4MoEMethod(
            MagicMock(group_size=16), MagicMock(has_bias=False, is_act_and_mul=False)
        )
        with pytest.raises(AssertionError, match="expects gated"):
            method_non_gated.process_weights_after_loading(layer)

        # 4. swigluoai activation unsupported
        layer_swiglu = FakeRoutedExperts(activation="swigluoai")
        with pytest.raises(NotImplementedError, match="swigluoai"):
            method.process_weights_after_loading(layer_swiglu)

    def test_process_weights_w4a16_default(self, monkeypatch):
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
        E, two_i, H, group_size = 2, 32, 64, 16
        inter = two_i // 2
        layer = FakeRoutedExperts(num_experts=E, activation="silu", use_ep=False)

        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, (E, two_i, H // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(E, two_i, H // group_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones(E, H, inter // group_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32),
            requires_grad=False,
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            torch.tensor([2.0, 4.0], dtype=torch.float32), requires_grad=False
        )
        layer.w13_input_scale = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=False
        )
        layer.w2_input_scale = torch.nn.Parameter(
            torch.tensor([1.0]), requires_grad=False
        )

        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
            ) as mock_load,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer"
            ) as mock_reg,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ) as mock_prebuild,
        ):
            # Load unpacks [E, N, K/2] -> [E, K, N]
            mock_load.side_effect = lambda t: torch.zeros(
                t.shape[0], t.shape[-1] * 2, t.shape[1], dtype=torch.uint8
            )
            method.process_weights_after_loading(layer)

            assert mock_load.call_count == 2
            mock_reg.assert_called_once_with(layer, device=layer.w13_weight.device)
            mock_prebuild.assert_called_once_with(
                topk_weights_float32=False,
                topk=2,
                activation="silu",
                use_ep=False,
                has_global_scale=False,
            )

        assert layer.w13_weight.shape == (E, H, two_i)
        assert layer.w2_weight.shape == (E, inter, H)
        assert layer.w13_weight_scale.shape == (E, H // group_size, 1, two_i)
        assert layer.w2_weight_scale.shape == (E, inter // group_size, 1, H)
        assert not hasattr(layer, "w13_weight_scale_2")
        assert not hasattr(layer, "w2_weight_scale_2")
        assert not hasattr(layer, "w13_input_scale")
        assert not hasattr(layer, "w2_input_scale")

    def test_process_weights_w4a8_jax_requant(self, monkeypatch):
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", 32)
        E, two_i, H, group_size = 2, 64, 64, 16
        inter = two_i // 2  # 32; both H=64 and inter=32 are divisible by 32
        layer = FakeRoutedExperts(num_experts=E, activation="silu", use_ep=False)

        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, (E, two_i, H // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(E, two_i, H // group_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones(E, H, inter // group_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.ones(E, 2, dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            torch.ones(E, dtype=torch.float32), requires_grad=False
        )

        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.requant_load_kmajor_fp4"
            ) as mock_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
        ):
            mock_requant.return_value = (
                torch.zeros(E, 64, 64, dtype=torch.uint8),
                torch.zeros(E, 2, 1, 64),
            )
            method.process_weights_after_loading(layer)
            assert mock_requant.call_count == 2

    def test_process_weights_w4a8_torch_requant_with_padding(self, monkeypatch):
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", 32)
        E, two_i, H, group_size = 2, 32, 64, 16
        inter = two_i // 2  # 16; H=64 divisible by 32, but inter=16 is NOT
        layer = FakeRoutedExperts(num_experts=E, activation="silu", use_ep=False)

        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, (E, two_i, H // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, (E, H, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(E, two_i, H // group_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones(E, H, inter // group_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.ones(E, 2, dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            torch.ones(E, dtype=torch.float32), requires_grad=False
        )

        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4._requant_moe_w4a8"
            ) as mock_torch_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
            ) as mock_load,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
        ):
            mock_torch_requant.return_value = (
                torch.zeros(E, 64, 32, dtype=torch.uint8),
                torch.zeros(E, 2, 1, 64),
                torch.zeros(E, 64, 16, dtype=torch.uint8),
                torch.zeros(E, 1, 1, 64),
            )
            mock_load.side_effect = lambda t: t
            method.process_weights_after_loading(layer)
            mock_torch_requant.assert_called_once()
            assert mock_load.call_count == 2

    def test_process_weights_with_expert_parallel(self):
        layer = FakeRoutedExperts(use_ep=True)
        E, two_i, H, group_size = 2, 32, 64, 16
        inter = two_i // 2
        layer.w13_weight = torch.nn.Parameter(
            torch.empty(E, two_i, H // 2, dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.empty(E, H, inter // 2, dtype=torch.uint8), requires_grad=False
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(E, two_i, H // group_size), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones(E, H, inter // group_size), requires_grad=False
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.ones(E, 2), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(torch.ones(E), requires_grad=False)

        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4",
                side_effect=lambda t: t,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.validate_linear_ep_placement"
            ) as mock_ep,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
        ):
            method.process_weights_after_loading(layer)
            mock_ep.assert_called_once_with(layer)
            assert method._tpu_activation_str == "silu"
            assert not hasattr(layer, "_tpu_activation_str")

    def test_apply_monolithic_standard(self):
        layer = FakeRoutedExperts()
        layer._experts_start = torch.zeros(4)
        layer.w13_weight = torch.empty(0)
        layer.w2_weight = torch.empty(0)
        layer.w13_weight_scale = torch.empty(0)
        layer.w2_weight_scale = torch.empty(0)

        x = torch.randn(4, 64)
        router_logits = torch.randn(4, 4)
        topk_weights = torch.full((4, 2), 0.5)
        topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32)

        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        method._tpu_activation_str = "silu"

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm"
            ) as mock_gmm,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
                return_value=False,
            ),
        ):
            mock_gmm.return_value = torch.ones(4, 64)
            out = method.apply_monolithic(layer, x, router_logits)
            assert torch.equal(out, torch.ones(4, 64))
            mock_gmm.assert_called_once()
            kwargs = mock_gmm.call_args.kwargs
            assert kwargs["activation"] == "silu"
            assert kwargs["topk"] == 2

    def test_apply_monolithic_pipelined(self):
        layer = FakeRoutedExperts()
        layer._experts_start = torch.zeros(4)
        layer.w13_weight = torch.empty(0)
        layer.w2_weight = torch.empty(0)
        layer.w13_weight_scale = torch.empty(0)
        layer.w2_weight_scale = torch.empty(0)

        x = torch.randn(4, 64)
        router_logits = torch.randn(4, 4)

        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        method._tpu_activation_str = "silu"

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(
                    torch.full((4, 2), 0.5),
                    torch.zeros((4, 2), dtype=torch.int32),
                ),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.pipelined_fused_moe_gmm"
            ) as mock_pipe,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
                return_value=True,
            ),
        ):
            mock_pipe.return_value = torch.ones(4, 64)
            out = method.apply_monolithic(layer, x, router_logits)
            assert torch.equal(out, torch.ones(4, 64))
            mock_pipe.assert_called_once()

    @pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e4m3fn])
    def test_process_weights_compact_u8_opt_in_and_swigluoai_uninterleave(
        self, monkeypatch, scale_dtype
    ):
        """Opt-in compact uint8 E4M3 scales + FP32 global scales hand off to apply."""
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
        torch.manual_seed(11)

        class _CompactNvfp4MoEMethod(VllmNvfp4MoEMethod):
            allow_fused_ep: bool = False
            _use_compact_u8_scales: bool = True

        e_cnt, two_i, h_dim, group_size = 2, 32, 64, 16
        inter = two_i // 2
        layer = FakeRoutedExperts(
            num_experts=e_cnt, activation="swigluoai_uninterleave", use_ep=True
        )
        # Non-uniform E4M3 values catch both `.to(uint8)` truncation and bad transpose.
        raw_w13_fp8 = (torch.rand(e_cnt, two_i, h_dim // group_size) * 3.0 + 0.25).to(
            torch.float8_e4m3fn
        )
        raw_w2_fp8 = (torch.rand(e_cnt, h_dim, inter // group_size) * 3.0 + 0.25).to(
            torch.float8_e4m3fn
        )
        raw_g13 = torch.tensor([[0.5, 0.25], [0.125, 2.0]], dtype=torch.float32)
        raw_g2 = torch.tensor([0.5, 0.25], dtype=torch.float32)

        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, (e_cnt, two_i, h_dim // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, (e_cnt, h_dim, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        w13_scale_param = (
            raw_w13_fp8.view(torch.uint8).clone()
            if scale_dtype == torch.uint8
            else raw_w13_fp8.clone()
        )
        w2_scale_param = (
            raw_w2_fp8.view(torch.uint8).clone()
            if scale_dtype == torch.uint8
            else raw_w2_fp8.clone()
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            w13_scale_param, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale_param, requires_grad=False)
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            raw_g13.clone(), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            raw_g2.clone(), requires_grad=False
        )

        method = _CompactNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
            ) as mock_load,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4._to_kernel_scale"
            ) as mock_4d_scale,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer",
                side_effect=lambda lyr, device=None: lyr.register_buffer(
                    "_experts_start", torch.tensor(0, dtype=torch.int32)
                ),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ) as mock_prebuild,
        ):
            mock_load.side_effect = lambda t: torch.zeros(
                t.shape[0], t.shape[-1] * 2, t.shape[1], dtype=torch.uint8
            )
            method.process_weights_after_loading(layer)

            mock_4d_scale.assert_not_called()
            mock_prebuild.assert_called_once_with(
                topk_weights_float32=False,
                topk=2,
                activation="swigluoai",
                use_ep=True,
                has_global_scale=True,
            )

        assert method._compact_u8_active is True
        assert layer.w13_weight_scale.dtype == torch.uint8
        assert layer.w13_weight_scale.shape == (e_cnt, h_dim // group_size, two_i)
        assert layer.w2_weight_scale.dtype == torch.uint8
        assert layer.w2_weight_scale.shape == (e_cnt, inter // group_size, h_dim)
        assert layer.w13_global_scale.dtype == torch.float32
        assert layer.w13_global_scale.shape == (e_cnt, 1, two_i)
        assert layer.w2_global_scale.dtype == torch.float32
        assert layer.w2_global_scale.shape == (e_cnt, 1, h_dim)

        eff_w13 = (
            layer.w13_weight_scale.view(torch.float8_e4m3fn).to(torch.float32)
            * layer.w13_global_scale
        )
        exp_g13 = torch.cat(
            [
                raw_g13[:, 0:1].unsqueeze(-1).expand(-1, 1, inter),
                raw_g13[:, 1:2].unsqueeze(-1).expand(-1, 1, inter),
            ],
            dim=-1,
        )
        exp_w13 = raw_w13_fp8.to(torch.float32).transpose(-1, -2) * exp_g13
        torch.testing.assert_close(eff_w13, exp_w13, rtol=0.0, atol=0.0)

        eff_w2 = (
            layer.w2_weight_scale.view(torch.float8_e4m3fn).to(torch.float32)
            * layer.w2_global_scale
        )
        exp_w2 = raw_w2_fp8.to(torch.float32).transpose(-1, -2) * raw_g2.view(-1, 1, 1)
        torch.testing.assert_close(eff_w2, exp_w2, rtol=0.0, atol=0.0)

        # Verify load -> apply handoff forwards the installed global scales.
        layer.moe_config.is_sequence_parallel = False
        x = torch.randn(4, h_dim, dtype=torch.bfloat16)
        router_logits = torch.randn(4, e_cnt, dtype=torch.bfloat16)
        expected_out = torch.ones(4, h_dim, dtype=torch.bfloat16)
        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(
                    torch.full((4, 2), 0.5),
                    torch.zeros((4, 2), dtype=torch.int32),
                ),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
                return_value=False,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm",
                return_value=expected_out,
            ) as mock_gmm,
        ):
            out = method.apply_monolithic(layer, x, router_logits)
        assert torch.equal(out, expected_out)
        mock_gmm.assert_called_once()
        assert mock_gmm.call_args.kwargs["w1_global_scale"] is layer.w13_global_scale
        assert mock_gmm.call_args.kwargs["w2_global_scale"] is layer.w2_global_scale

    @pytest.mark.parametrize("mode", ["requant_block", "fused_ep_op"])
    def test_compact_u8_opt_in_falls_back_when_requantized_or_fused_ep(
        self, monkeypatch, mode
    ):
        """Compact u8 opt-in must fall back to 4D FP32 when requant or fused EP runs."""
        monkeypatch.setattr(
            envs,
            "MOE_REQUANTIZE_BLOCK_SIZE",
            32 if mode == "requant_block" else None,
        )

        class _CompactNvfp4MoEMethod(VllmNvfp4MoEMethod):
            allow_fused_ep: bool = mode == "fused_ep_op"
            _use_compact_u8_scales: bool = True

        e_cnt, two_i, h_dim, group_size = 2, 64, 64, 16
        inter = two_i // 2
        layer = FakeRoutedExperts(num_experts=e_cnt, activation="silu", use_ep=False)
        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, (e_cnt, two_i, h_dim // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, (e_cnt, h_dim, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.full(
                (e_cnt, two_i, h_dim // group_size), 1.5, dtype=torch.float8_e4m3fn
            )
            .view(torch.uint8)
            .clone(),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.full(
                (e_cnt, h_dim, inter // group_size), 0.75, dtype=torch.float8_e4m3fn
            )
            .view(torch.uint8)
            .clone(),
            requires_grad=False,
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.ones(e_cnt, 2, dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            torch.ones(e_cnt, dtype=torch.float32), requires_grad=False
        )

        method = _CompactNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )
        mock_ep_op = MagicMock(name="fused_ep_op")

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4._prebuild_w4a8",
                return_value=(mock_ep_op, 32),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.fused_moe_ep.fused_moe_ep_unsupported_reason",
                return_value=None,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.requant_load_kmajor_fp4",
                return_value=(
                    torch.zeros(e_cnt, 64, 64, dtype=torch.uint8),
                    torch.zeros(e_cnt, 2, 1, 64, dtype=torch.float32),
                ),
            ) as mock_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ) as mock_prebuild,
        ):
            method.process_weights_after_loading(layer)

        assert method._compact_u8_active is False
        assert mock_requant.call_count == 2
        assert layer.w13_weight_scale.ndim == 4
        assert layer.w13_weight_scale.dtype == torch.float32
        assert layer.w2_weight_scale.ndim == 4
        assert layer.w2_weight_scale.dtype == torch.float32
        assert not hasattr(layer, "w13_global_scale")
        assert not hasattr(layer, "w2_global_scale")
        mock_prebuild.assert_called_once_with(
            topk_weights_float32=False,
            topk=2,
            activation="silu",
            use_ep=False,
            has_global_scale=False,
        )

    @pytest.mark.parametrize("pipelined", [False, True])
    def test_apply_monolithic_forwards_global_scales(self, pipelined):
        layer = FakeRoutedExperts()
        layer.moe_config.is_sequence_parallel = False
        layer._experts_start = torch.zeros(4)
        layer.w13_weight = torch.empty(0)
        layer.w2_weight = torch.empty(0)
        layer.w13_weight_scale = torch.empty(0, dtype=torch.uint8)
        layer.w2_weight_scale = torch.empty(0, dtype=torch.uint8)
        layer.w13_global_scale = torch.ones(4, 1, 32, dtype=torch.float32)
        layer.w2_global_scale = torch.ones(4, 1, 64, dtype=torch.float32)

        x = torch.randn(4, 64)
        router_logits = torch.randn(4, 4)
        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        method._tpu_activation_str = "swigluoai"
        method._compact_u8_active = True

        target = (
            "vllm_torchtpu.layers.adapter.quantization.nvfp4.pipelined_fused_moe_gmm"
            if pipelined
            else "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm"
        )
        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(
                    torch.full((4, 2), 0.5),
                    torch.zeros((4, 2), dtype=torch.int32),
                ),
            ),
            patch(target, return_value=torch.ones(4, 64)) as mock_call,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
                return_value=pipelined,
            ),
        ):
            out = method.apply_monolithic(layer, x, router_logits)
            assert torch.equal(out, torch.ones(4, 64))
            mock_call.assert_called_once()
            kwargs = mock_call.call_args.kwargs
            assert kwargs["w1_global_scale"] is layer.w13_global_scale
            assert kwargs["w2_global_scale"] is layer.w2_global_scale

    def test_apply_monolithic_default_does_not_probe_layer_for_global_scales(self):
        """Non-compact methods must not probe layer attributes for global scales."""
        layer = MagicMock()
        layer.moe_config.experts_per_token = 2
        layer.moe_config.is_sequence_parallel = False
        x = torch.randn(4, 64)
        router_logits = torch.randn(4, 4)
        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        method._tpu_activation_str = "silu"
        assert method._compact_u8_active is False

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(
                    torch.full((4, 2), 0.5),
                    torch.zeros((4, 2), dtype=torch.int32),
                ),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm",
                return_value=torch.ones(4, 64),
            ) as mock_call,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.enable_pipelined_collective_and_compute",
                return_value=False,
            ),
        ):
            method.apply_monolithic(layer, x, router_logits)
            mock_call.assert_called_once()
            assert "w1_global_scale" not in mock_call.call_args.kwargs
            assert "w2_global_scale" not in mock_call.call_args.kwargs

    def test_process_weights_uint8_scales_fallback_views_as_e4m3fn(self, monkeypatch):
        """Fallback FP32 path bitcasts uint8 E4M3 scales instead of casting ints."""
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
        e_cnt, two_i, h_dim, group_size = 2, 32, 64, 16
        inter = two_i // 2
        layer = FakeRoutedExperts(num_experts=e_cnt, activation="silu", use_ep=False)
        raw_w13_fp8 = torch.full(
            (e_cnt, two_i, h_dim // group_size), 1.5, dtype=torch.float8_e4m3fn
        )
        raw_w2_fp8 = torch.full(
            (e_cnt, h_dim, inter // group_size), 0.75, dtype=torch.float8_e4m3fn
        )
        raw_g13 = torch.tensor([[0.5, 0.25], [0.125, 2.0]], dtype=torch.float32)
        raw_g2 = torch.tensor([0.5, 0.25], dtype=torch.float32)
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros((e_cnt, two_i, h_dim // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros((e_cnt, h_dim, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            raw_w13_fp8.view(torch.uint8).clone(), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            raw_w2_fp8.view(torch.uint8).clone(), requires_grad=False
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            raw_g13.clone(), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            raw_g2.clone(), requires_grad=False
        )

        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )
        method.allow_fused_ep = False
        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4",
                side_effect=lambda t: torch.zeros(
                    t.shape[0], t.shape[-1] * 2, t.shape[1], dtype=torch.uint8
                ),
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer"
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
        ):
            method.process_weights_after_loading(layer)

        assert method._compact_u8_active is False
        assert layer.w13_weight_scale.dtype == torch.float32
        # 1.5 * 0.5 == 0.75 (not 60.0 * 0.5 from raw uint8 byte value).
        torch.testing.assert_close(
            layer.w13_weight_scale[0, 0, 0, 0], torch.tensor(0.75)
        )
        torch.testing.assert_close(
            layer.w2_weight_scale[0, 0, 0, 0], torch.tensor(0.375)
        )

    @pytest.mark.parametrize(
        ("alpha", "limit", "beta"),
        [
            (1.5, 7.0, 1.0),
            (1.702, 5.0, 1.0),
            (1.702, 7.0, 0.0),
            (None, None, None),
            (None, 7.0, None),
        ],
    )
    def test_swigluoai_uninterleave_rejects_mismatched_constants(
        self, alpha, limit, beta
    ):
        layer = FakeRoutedExperts(activation="swigluoai_uninterleave")
        layer.moe_config.swiglu_alpha = alpha
        layer.moe_config.swiglu_limit = limit
        layer.moe_config.swiglu_beta = beta
        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        with pytest.raises(NotImplementedError, match="swigluoai_uninterleave"):
            method._resolve_tpu_activation(layer)

    @pytest.mark.parametrize("bad_target", ["w13", "w2"])
    def test_process_weights_compact_u8_rejects_unsupported_scale_dtype(
        self, monkeypatch, bad_target
    ):
        """Compact u8 path accepts only uint8 or float8_e4m3fn block scales."""
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)

        class _CompactNvfp4MoEMethod(VllmNvfp4MoEMethod):
            allow_fused_ep: bool = False
            _use_compact_u8_scales: bool = True

        e_cnt, two_i, h_dim, group_size = 2, 32, 64, 16
        inter = two_i // 2
        layer = FakeRoutedExperts(num_experts=e_cnt, activation="silu", use_ep=False)
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros((e_cnt, two_i, h_dim // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros((e_cnt, h_dim, inter // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        w13_s = torch.ones((e_cnt, two_i, h_dim // group_size), dtype=torch.float32)
        w2_s = torch.ones((e_cnt, h_dim, inter // group_size), dtype=torch.float32)
        layer.w13_weight_scale = torch.nn.Parameter(
            w13_s if bad_target == "w13" else w13_s.to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            w2_s if bad_target == "w2" else w2_s.to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.ones((e_cnt, 2), dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            torch.ones((e_cnt,), dtype=torch.float32), requires_grad=False
        )

        method = _CompactNvfp4MoEMethod(
            MagicMock(group_size=group_size),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )
        with pytest.raises(ValueError, match=f"{bad_target}_weight_scale"):
            method.process_weights_after_loading(layer)

    @staticmethod
    def _make_nvfp4_moe_layer(
        *,
        num_experts: int = 2,
        hidden_size: int = 512,
        inter_size: int = 256,
        group_size: int = 16,
        use_ep: bool = True,
    ) -> FakeRoutedExperts:
        layer = FakeRoutedExperts(
            num_experts=num_experts, activation="silu", use_ep=use_ep
        )
        two_inter = 2 * inter_size
        layer.w13_weight = torch.nn.Parameter(
            torch.randint(
                0, 256, (num_experts, two_inter, hidden_size // 2), dtype=torch.uint8
            ),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(
                0, 256, (num_experts, hidden_size, inter_size // 2), dtype=torch.uint8
            ),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts, two_inter, hidden_size // group_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts, hidden_size, inter_size // group_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            torch.ones(num_experts, 2, dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_scale_2 = torch.nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32), requires_grad=False
        )
        return layer

    @staticmethod
    def _configure_routing_moe_envs(monkeypatch, configured_block: int | None = None):
        monkeypatch.setattr(envs, "TPU_USE_ROUTING_MOE", True)
        monkeypatch.setattr(envs, "USE_MOE_FUSED_EP_KERNEL", False)
        monkeypatch.setattr(envs, "MOE_FUSED_EP_KERNEL_IMPL", None)
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", configured_block)
        monkeypatch.setattr(routing_moe, "get_tpu_type", lambda: "tpu7x-8")

    @staticmethod
    def _fake_requant(weight, _scale, block_size):
        num_experts = weight.shape[0]
        num_k = weight.shape[-1] * 2
        num_n = weight.shape[1]
        return (
            torch.zeros(num_experts, num_k, num_n, dtype=torch.uint8),
            torch.ones(num_experts, num_k // block_size, 1, num_n),
        )

    @pytest.mark.parametrize(
        ("hidden_size", "configured_block", "expected_block", "inter_size"),
        [
            pytest.param(512, None, 256, 256, id="auto_default_256"),
            pytest.param(512, 256, 256, 256, id="explicit_256"),
            pytest.param(512, 512, 512, 512, id="explicit_512"),
            pytest.param(512, 512, 512, 1024, id="inter_differs_from_block"),
        ],
    )
    def test_process_weights_routing_moe_resolves_w4a8_block_size(
        self, monkeypatch, hidden_size, configured_block, expected_block, inter_size
    ):
        self._configure_routing_moe_envs(monkeypatch, configured_block)
        layer = self._make_nvfp4_moe_layer(
            num_experts=2, hidden_size=hidden_size, inter_size=inter_size
        )
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )
        sentinel_op = object()

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.requant_load_kmajor_fp4",
                side_effect=self._fake_requant,
            ) as mock_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.validate_linear_ep_placement"
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
            patch.object(
                routing_moe,
                "prebuild_routing_moe",
                return_value=sentinel_op,
            ) as mock_prebuild_routing,
        ):
            method.process_weights_after_loading(layer)

        assert mock_requant.call_count == 2
        assert all(
            call.args[2] == expected_block for call in mock_requant.call_args_list
        )
        mock_prebuild_routing.assert_called_once_with(layer, activation="silu")
        assert getattr(method, routing_moe.ROUTING_MOE_OP_ATTR) is sentinel_op
        assert method.supports_internal_mk is True

    def test_process_weights_routing_moe_checks_w13_hidden_size_not_inter(
        self, monkeypatch
    ):
        """hidden_size validation checks w13's contracting dim, not w2's."""
        self._configure_routing_moe_envs(monkeypatch, configured_block=512)
        layer = self._make_nvfp4_moe_layer(hidden_size=256, inter_size=512)
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch.object(routing_moe, "prebuild_routing_moe") as mock_prebuild_routing,
            pytest.raises(ValueError, match=r"hidden_size \(256\) must be divisible"),
        ):
            method.process_weights_after_loading(layer)

        mock_prebuild_routing.assert_not_called()

    def test_process_weights_routing_moe_disables_compact_u8_scales(self, monkeypatch):
        """Compact u8 stays inactive when routing_moe requantizes for W4A8."""
        self._configure_routing_moe_envs(monkeypatch)

        class _CompactRoutingNvfp4MoEMethod(VllmNvfp4MoEMethod):
            _use_compact_u8_scales: bool = True

        layer = self._make_nvfp4_moe_layer(
            num_experts=2, hidden_size=512, inter_size=256
        )
        method = _CompactRoutingNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )
        sentinel_op = object()

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.requant_load_kmajor_fp4",
                side_effect=self._fake_requant,
            ) as mock_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.validate_linear_ep_placement"
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
            patch.object(
                routing_moe,
                "prebuild_routing_moe",
                return_value=sentinel_op,
            ),
        ):
            method.process_weights_after_loading(layer)

        assert method._compact_u8_active is False
        assert mock_requant.call_count == 2
        assert not hasattr(layer, "w13_global_scale")
        assert not hasattr(layer, "w2_global_scale")
        assert getattr(method, routing_moe.ROUTING_MOE_OP_ATTR) is sentinel_op

    def test_process_weights_routing_moe_rejects_invalid_block_size(self, monkeypatch):
        self._configure_routing_moe_envs(monkeypatch, configured_block=128)
        layer = self._make_nvfp4_moe_layer(hidden_size=512, inter_size=256)
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch.object(routing_moe, "prebuild_routing_moe") as mock_prebuild_routing,
            pytest.raises(ValueError, match=">= 256"),
        ):
            method.process_weights_after_loading(layer)

        mock_prebuild_routing.assert_not_called()

    def test_process_weights_routing_moe_prebuild_refusal_keeps_checkpoint_weights(
        self, monkeypatch
    ):
        """A prebuild refusal fails before requantizing or deleting scales."""
        self._configure_routing_moe_envs(monkeypatch)
        layer = self._make_nvfp4_moe_layer(hidden_size=512, inter_size=256)
        orig_w13 = layer.w13_weight
        orig_w2 = layer.w2_weight
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.requant_load_kmajor_fp4"
            ) as mock_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4._requant_moe_w4a8"
            ) as mock_torch_requant,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
            ) as mock_load,
            patch.object(
                routing_moe,
                "prebuild_routing_moe",
                side_effect=ValueError("routing_moe can't run: there is no EP group"),
            ),
            pytest.raises(ValueError, match="no EP group"),
        ):
            method.process_weights_after_loading(layer)

        mock_requant.assert_not_called()
        mock_torch_requant.assert_not_called()
        mock_load.assert_not_called()
        assert layer.w13_weight is orig_w13
        assert layer.w2_weight is orig_w2
        assert hasattr(layer, "w13_weight_scale_2")
        assert hasattr(layer, "w2_weight_scale_2")

    def test_process_weights_routing_moe_refuses_allow_fused_ep_false(
        self, monkeypatch
    ):
        """TPU_USE_ROUTING_MOE fails fast when a model calls gmm_v2 directly."""
        self._configure_routing_moe_envs(monkeypatch)
        layer = self._make_nvfp4_moe_layer(hidden_size=512, inter_size=256)
        orig_w13 = layer.w13_weight
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )
        method.allow_fused_ep = False

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4"
            ) as mock_load,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.requant_load_kmajor_fp4"
            ) as mock_requant,
            patch.object(routing_moe, "prebuild_routing_moe") as mock_prebuild_routing,
            pytest.raises(ValueError, match="allow_fused_ep=False"),
        ):
            method.process_weights_after_loading(layer)

        mock_load.assert_not_called()
        mock_requant.assert_not_called()
        mock_prebuild_routing.assert_not_called()
        assert layer.w13_weight is orig_w13
        assert hasattr(layer, "w13_weight_scale_2")
        assert getattr(method, routing_moe.ROUTING_MOE_OP_ATTR, None) is None
        assert method.supports_internal_mk is False

    def test_process_weights_routing_moe_refuses_non_ep_layer(self, monkeypatch):
        self._configure_routing_moe_envs(monkeypatch)
        layer = self._make_nvfp4_moe_layer(hidden_size=64, inter_size=32, use_ep=False)
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True),
        )

        with pytest.raises(ValueError, match="expert-parallel"):
            method.process_weights_after_loading(layer)

    def test_apply_monolithic_routing_moe(self):
        layer = FakeRoutedExperts(use_ep=True)
        layer.w13_weight = torch.empty(0)
        layer.w2_weight = torch.empty(0)
        layer.w13_weight_scale = torch.empty(0)
        layer.w2_weight_scale = torch.empty(0)

        hidden_states = torch.randn(4, 64)
        router_logits = torch.randn(4, 4)
        input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        topk_weights = torch.full((4, 2), 0.5)
        topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32)

        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        method._tpu_activation_str = "silu"
        setattr(method, routing_moe.ROUTING_MOE_OP_ATTR, object())

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.route",
                return_value=(topk_weights, topk_ids),
            ) as mock_route,
            patch.object(
                routing_moe,
                "routing_moe",
                return_value=torch.ones(4, 64),
            ) as mock_routing_moe,
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.fused_moe_gmm"
            ) as mock_gmm,
        ):
            output = method.apply_monolithic(
                layer, hidden_states, router_logits, input_ids=input_ids
            )

        assert torch.equal(output, torch.ones(4, 64))
        mock_route.assert_called_once_with(
            layer,
            hidden_states,
            router_logits,
            input_ids,
            topk_weights_float32=False,
        )
        mock_routing_moe.assert_called_once_with(
            method,
            layer,
            hidden_states,
            topk_weights,
            topk_ids,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
        )
        mock_gmm.assert_not_called()


@pytest.mark.tpu_test
@pytest.mark.parametrize("fuse_act", [None, "swigluoai"])
def test_nvfp4_compact_u8_gmm_matches_fp32_scale_on_tpu(fuse_act):
    """Verify TPU gmm_v2 compact 3D uint8 E4M3 + rhs_global_scale vs 4D FP32 scale."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.core.fused_moe_gmm import gmm_wrapper

    if jax.default_backend() != "tpu":
        pytest.skip("requires physical TPU backend")

    rng = np.random.default_rng(7)
    e_cnt, m_dim, k_dim, n_dim, g_sz = 4, 32, 256, 256, 16
    lhs = jnp.asarray(rng.standard_normal((m_dim, k_dim)) * 0.2, dtype=jnp.bfloat16)
    w_fp4 = jnp.asarray(
        rng.standard_normal((e_cnt, k_dim, n_dim)) * 0.5, dtype=jnp.float32
    ).astype(jnp.float4_e2m1fn)
    s_fp8 = jnp.asarray(
        rng.uniform(0.25, 2.0, (e_cnt, k_dim // g_sz, n_dim)), dtype=jnp.float8_e4m3fn
    )
    s_u8 = jax.lax.bitcast_convert_type(s_fp8, jnp.uint8)
    # Use distinct per-expert gate and up global scales to exercise the
    # post-reduction global_scale * pre-activation ordering under fuse_act.
    half_n = n_dim // 2
    g_gate = np.broadcast_to(rng.uniform(0.25, 1.5, (e_cnt, 1, 1)), (e_cnt, 1, half_n))
    g_up = np.broadcast_to(rng.uniform(1.5, 3.0, (e_cnt, 1, 1)), (e_cnt, 1, half_n))
    g_scale = jnp.asarray(np.concatenate([g_gate, g_up], axis=-1), dtype=jnp.float32)
    s_4d_fp32 = (s_fp8.astype(jnp.float32) * g_scale)[:, :, None, :]
    group_sizes = jnp.array([8, 8, 8, 8], dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)

    out_compact = jax.jit(
        lambda a, b, s, gs, g, go: gmm_wrapper(
            lhs=a,
            rhs=b,
            rhs_scale=s,
            rhs_bias=None,
            group_sizes=g,
            group_offset=go,
            fuse_act=fuse_act,
            rhs_global_scale=gs,
        )
    )(lhs, w_fp4, s_u8, g_scale, group_sizes, group_offset)
    out_fp32 = jax.jit(
        lambda a, b, s, g, go: gmm_wrapper(
            lhs=a,
            rhs=b,
            rhs_scale=s,
            rhs_bias=None,
            group_sizes=g,
            group_offset=go,
            fuse_act=fuse_act,
            rhs_global_scale=None,
        )
    )(lhs, w_fp4, s_4d_fp32, group_sizes, group_offset)
    jax.block_until_ready(out_compact)
    jax.block_until_ready(out_fp32)

    c_np = np.asarray(out_compact, dtype=np.float32)
    f_np = np.asarray(out_fp32, dtype=np.float32)
    assert np.all(np.isfinite(c_np))
    cos = float(
        np.dot(c_np.ravel(), f_np.ravel())
        / (np.linalg.norm(c_np.ravel()) * np.linalg.norm(f_np.ravel()) + 1e-12)
    )
    assert cos > 0.9999, f"compact-u8 vs FP32 gmm_v2 cosine too low: {cos}"
    np.testing.assert_allclose(c_np, f_np, rtol=2e-2, atol=0.1)


@pytest.mark.tpu_test
def test_fused_moe_func_compact_u8_matches_fp32_on_tpu():
    """Verify full fused_moe_func -> moe_gmm W1+W2 path with compact uint8 scales."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.core.fused_moe_gmm import fused_moe_func

    if jax.default_backend() != "tpu":
        pytest.skip("requires physical TPU backend")

    rng = np.random.default_rng(19)
    e_cnt, num_tokens, hidden, inter, g_sz, topk = 4, 16, 256, 128, 16, 2
    x = jnp.asarray(rng.standard_normal((num_tokens, hidden)) * 0.1, dtype=jnp.bfloat16)
    w1_fp4 = jnp.asarray(
        rng.standard_normal((e_cnt, hidden, 2 * inter)) * 0.25, dtype=jnp.float32
    ).astype(jnp.float4_e2m1fn)
    w2_fp4 = jnp.asarray(
        rng.standard_normal((e_cnt, inter, hidden)) * 0.25, dtype=jnp.float32
    ).astype(jnp.float4_e2m1fn)

    s1_fp8 = jnp.asarray(
        rng.uniform(0.25, 1.25, (e_cnt, hidden // g_sz, 2 * inter)),
        dtype=jnp.float8_e4m3fn,
    )
    s2_fp8 = jnp.asarray(
        rng.uniform(0.25, 1.25, (e_cnt, inter // g_sz, hidden)),
        dtype=jnp.float8_e4m3fn,
    )
    s1_u8 = jax.lax.bitcast_convert_type(s1_fp8, jnp.uint8)
    s2_u8 = jax.lax.bitcast_convert_type(s2_fp8, jnp.uint8)

    g1_gate = np.broadcast_to(rng.uniform(0.4, 0.9, (e_cnt, 1, 1)), (e_cnt, 1, inter))
    g1_up = np.broadcast_to(rng.uniform(1.2, 2.0, (e_cnt, 1, 1)), (e_cnt, 1, inter))
    g1 = jnp.asarray(np.concatenate([g1_gate, g1_up], axis=-1), dtype=jnp.float32)
    g2 = jnp.asarray(
        np.broadcast_to(rng.uniform(0.5, 1.5, (e_cnt, 1, 1)), (e_cnt, 1, hidden)),
        dtype=jnp.float32,
    )

    s1_4d = (s1_fp8.astype(jnp.float32) * g1)[:, :, None, :]
    s2_4d = (s2_fp8.astype(jnp.float32) * g2)[:, :, None, :]

    topk_ids = jnp.asarray(
        rng.integers(0, e_cnt, size=(num_tokens, topk)), dtype=jnp.int32
    )
    topk_w = jnp.full((num_tokens, topk), 0.5, dtype=jnp.bfloat16)

    out_compact = fused_moe_func(
        x,
        w1_fp4,
        w2_fp4,
        s1_u8,
        s2_u8,
        None,
        None,
        topk_w,
        topk_ids,
        None,
        topk=topk,
        activation="swigluoai",
        use_ep=False,
        use_sparse_core=False,
        w1_global_scale=g1,
        w2_global_scale=g2,
    )
    out_fp32 = fused_moe_func(
        x,
        w1_fp4,
        w2_fp4,
        s1_4d,
        s2_4d,
        None,
        None,
        topk_w,
        topk_ids,
        None,
        topk=topk,
        activation="swigluoai",
        use_ep=False,
        use_sparse_core=False,
    )
    jax.block_until_ready(out_compact)
    jax.block_until_ready(out_fp32)

    c_np = np.asarray(out_compact, dtype=np.float32)
    f_np = np.asarray(out_fp32, dtype=np.float32)
    assert np.all(np.isfinite(c_np))
    cos = float(
        np.dot(c_np.ravel(), f_np.ravel())
        / (np.linalg.norm(c_np.ravel()) * np.linalg.norm(f_np.ravel()) + 1e-12)
    )
    assert cos > 0.9999, f"compact-u8 vs FP32 fused_moe_func cosine too low: {cos}"
    np.testing.assert_allclose(c_np, f_np, rtol=2e-2, atol=0.1)


@pytest.mark.tpu_test
def test_nvfp4_compact_u8_apply_monolithic_matches_default_on_tpu(monkeypatch):
    """Verify full PyTorch process_weights_after_loading -> apply_monolithic on TPU."""
    import jax

    if jax.default_backend() != "tpu":
        pytest.skip("requires physical TPU backend")

    monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
    monkeypatch.setattr(envs, "TPU_MOE_COLLECTION_CHUNK_SIZE", 0)

    class _CompactNvfp4MoEMethod(VllmNvfp4MoEMethod):
        allow_fused_ep: bool = False
        _use_compact_u8_scales: bool = True

    class _DefaultNvfp4MoEMethod(VllmNvfp4MoEMethod):
        allow_fused_ep: bool = False

    dev = torch.device("tpu")
    gen = torch.Generator().manual_seed(23)
    e_cnt, num_tokens, hidden, inter, group_size, topk = 4, 16, 256, 128, 16, 2
    two_i = 2 * inter

    raw_w13 = torch.randint(
        0, 256, (e_cnt, two_i, hidden // 2), dtype=torch.uint8, generator=gen
    )
    raw_w2 = torch.randint(
        0, 256, (e_cnt, hidden, inter // 2), dtype=torch.uint8, generator=gen
    )
    raw_s13 = (
        torch.rand((e_cnt, two_i, hidden // group_size), generator=gen) * 0.75 + 0.25
    ).to(torch.float8_e4m3fn)
    raw_s2 = (
        torch.rand((e_cnt, hidden, inter // group_size), generator=gen) * 0.75 + 0.25
    ).to(torch.float8_e4m3fn)
    raw_g13 = torch.cat(
        [
            torch.rand((e_cnt, 1), generator=gen) * 0.1 + 0.08,
            torch.rand((e_cnt, 1), generator=gen) * 0.16 + 0.24,
        ],
        dim=1,
    ).to(torch.float32)
    raw_g2 = (torch.rand((e_cnt,), generator=gen) * 0.1 + 0.05).to(torch.float32)

    def _make_layer() -> FakeRoutedExperts:
        lyr = FakeRoutedExperts(
            num_experts=e_cnt,
            experts_per_token=topk,
            activation="swigluoai_uninterleave",
            use_ep=False,
        )
        lyr.moe_config.has_bias = False
        lyr.moe_config.is_act_and_mul = True
        lyr.moe_config.is_sequence_parallel = False
        lyr.custom_routing_function = None
        lyr.renormalize = True
        lyr.scoring_func = "softmax"
        lyr.e_score_correction_bias = None
        lyr.routed_scaling_factor = 1.0
        lyr.hash_indices_table = None
        lyr.w13_weight = torch.nn.Parameter(raw_w13.to(dev), requires_grad=False)
        lyr.w2_weight = torch.nn.Parameter(raw_w2.to(dev), requires_grad=False)
        lyr.w13_weight_scale = torch.nn.Parameter(raw_s13.to(dev), requires_grad=False)
        lyr.w2_weight_scale = torch.nn.Parameter(raw_s2.to(dev), requires_grad=False)
        lyr.w13_weight_scale_2 = torch.nn.Parameter(
            raw_g13.to(dev), requires_grad=False
        )
        lyr.w2_weight_scale_2 = torch.nn.Parameter(raw_g2.to(dev), requires_grad=False)
        return lyr

    compact_layer = _make_layer()
    default_layer = _make_layer()
    compact_method = _CompactNvfp4MoEMethod(
        MagicMock(group_size=group_size), compact_layer.moe_config
    )
    default_method = _DefaultNvfp4MoEMethod(
        MagicMock(group_size=group_size), default_layer.moe_config
    )
    compact_method.process_weights_after_loading(compact_layer)
    default_method.process_weights_after_loading(default_layer)

    assert compact_method._compact_u8_active is True
    assert default_method._compact_u8_active is False
    assert compact_layer.w13_weight_scale.dtype == torch.uint8
    assert default_layer.w13_weight_scale.dtype == torch.float32

    x = (torch.randn((num_tokens, hidden), generator=gen) * 0.05).to(
        dtype=torch.bfloat16, device=dev
    )
    router_logits = torch.randn((num_tokens, e_cnt), generator=gen).to(
        dtype=torch.bfloat16, device=dev
    )

    out_compact = compact_method.apply_monolithic(compact_layer, x, router_logits).cpu()
    out_default = default_method.apply_monolithic(default_layer, x, router_logits).cpu()

    c_f32 = out_compact.float()
    d_f32 = out_default.float()
    assert torch.isfinite(c_f32).all()
    assert torch.isfinite(d_f32).all()
    cos = float(
        torch.dot(c_f32.reshape(-1), d_f32.reshape(-1))
        / (c_f32.norm() * d_f32.norm() + 1e-12)
    )
    assert cos > 0.9999, f"compact-u8 vs default apply_monolithic cosine too low: {cos}"
    torch.testing.assert_close(c_f32, d_f32, rtol=2e-2, atol=0.1)


class TestNvfp4DummyInitialization:
    """Under --load-format dummy the NVFP4 experts get random signed FP4
    weights with fan-in scales, the same per checkpoint expert under any EP
    size or expert placement."""

    @staticmethod
    def make_layer(
        layer_name="model.layers.0.mlp.experts",
        num_experts=2,
        ep_size=1,
        ep_rank=0,
        tp_size=1,
        tp_rank=0,
        order=None,
    ):
        layer = FakeRoutedExperts(num_experts=num_experts, use_ep=ep_size > 1)
        layer.layer_name = layer_name
        layer.moe_config.ep_size = ep_size
        layer.moe_config.ep_rank = ep_rank
        layer.moe_config.tp_size = tp_size
        layer.moe_config.tp_rank = tp_rank
        if order is not None:
            setattr(layer, expert_placement.EXPERT_ORDER_ATTR, order)
        local = num_experts // ep_size
        for name, shape in (("w13", (local, 128, 64)), ("w2", (local, 128, 32))):
            for suffix, tensor in (
                ("weight", torch.zeros(shape, dtype=torch.uint8)),
                (
                    "weight_scale",
                    torch.zeros(*shape[:-1], shape[-1] // 8, dtype=torch.float8_e4m3fn),
                ),
                (
                    "weight_scale_2",
                    torch.zeros((local, 2) if name == "w13" else (local,)),
                ),
            ):
                layer.register_parameter(
                    f"{name}_{suffix}", torch.nn.Parameter(tensor, requires_grad=False)
                )
        return layer

    @staticmethod
    def current_config(load_format, seed=42):
        if load_format is None:
            config = None
        else:
            config = SimpleNamespace(
                load_config=SimpleNamespace(load_format=load_format),
                model_config=SimpleNamespace(seed=seed),
            )
        return patch(
            "vllm_torchtpu.layers.adapter.quantization.nvfp4."
            "get_current_vllm_config_or_none",
            return_value=config,
        )

    def initialize(self, load_format="dummy", seed=42, **layer_kwargs):
        layer = self.make_layer(**layer_kwargs)
        method = VllmNvfp4MoEMethod(MagicMock(group_size=16), layer.moe_config)
        with self.current_config(load_format, seed):
            method._initialize_dummy_quantized_weights(layer)
        return layer

    @pytest.mark.parametrize("tp_size", [1, 2])
    def test_nonzero_finite_fan_in_scaled_weights(self, tp_size):
        layer = self.initialize(tp_size=tp_size)
        for name in ("w13", "w2"):
            packed = getattr(layer, f"{name}_weight")
            nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
            assert set(nibbles.unique().tolist()) == {1, 9}
            assert 0.48 < (nibbles == 1).float().mean().item() < 0.52
            block_scale = getattr(layer, f"{name}_weight_scale").float()
            global_scale = getattr(layer, f"{name}_weight_scale_2")
            assert torch.all(block_scale == 1)
            assert torch.isfinite(global_scale).all() and (global_scale > 0).all()
            fan_in = packed.shape[-1] * 2 * (tp_size if name == "w2" else 1)
            # Both signs have the same E2M1 magnitude, so effective RMS is exact.
            torch.testing.assert_close(
                global_scale * 0.5, torch.full_like(global_scale, fan_in**-0.5)
            )

    def test_requantization_preserves_nonzero_weights(self):
        layer = self.initialize()
        s13 = (
            layer.w13_weight_scale.float() * layer.w13_weight_scale_2[:, 0, None, None]
        )
        s2 = layer.w2_weight_scale.float() * layer.w2_weight_scale_2[:, None, None]
        w13, scale13, w2, scale2 = _requant_moe_w4a8(
            layer.w13_weight, s13, layer.w2_weight, s2, block=64
        )
        for packed, scale, fan_in in ((w13, scale13, 128), (w2, scale2, 64)):
            values = unpack_uint8_to_fp4(packed)
            assert torch.count_nonzero(values) == values.numel()
            assert torch.isfinite(scale).all() and (scale > 0).all()
            # Requantization changes codes, but preserves their effective magnitude.
            expected = torch.full_like(scale, fan_in**-0.5)
            torch.testing.assert_close(values.abs().max() * scale, expected)

    def test_reproducible_but_distinct_layers_and_experts(self):
        first = self.initialize()
        same = self.initialize()
        other_layer = self.initialize(layer_name="model.layers.1.mlp.experts")
        other_tp_rank = self.initialize(tp_size=2, tp_rank=1)
        other_seed = self.initialize(seed=7)
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(first, name)
            assert torch.equal(weight, getattr(same, name))
            for other in (other_layer, other_tp_rank, other_seed):
                assert not torch.equal(weight, getattr(other, name))
            assert not torch.equal(weight[0], weight[1])

    def test_each_expert_draws_from_its_own_generator(self):
        """Expert e draws from crc32(layer) + model seed + TP rank + 104729 * e,
        w13 before w2."""
        layer = self.initialize(
            num_experts=4, ep_size=2, ep_rank=1, tp_size=2, tp_rank=1
        )
        seed = zlib.crc32(layer.layer_name.encode()) + 42 + 1
        generators = [torch.Generator().manual_seed(seed + e * 104729) for e in (2, 3)]
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, name)
            values = torch.stack(
                [
                    torch.randint(
                        0, 256, weight.shape[1:], dtype=torch.uint8, generator=g
                    )
                    for g in generators
                ]
            )
            assert torch.equal(weight, values.bitwise_and_(0x88).bitwise_or_(0x11))

    @pytest.mark.parametrize(
        "ep_size, ep_rank, order",
        [
            (2, 1, None),
            (2, 0, (3, 0, 2, 1)),
            (2, 1, (3, 0, 2, 1)),
            (4, 3, (3, 0, 2, 1)),
        ],
    )
    def test_same_expert_same_weights_under_ep_and_placement(
        self, ep_size, ep_rank, order
    ):
        full = self.initialize(num_experts=4)
        shard = self.initialize(
            num_experts=4, ep_size=ep_size, ep_rank=ep_rank, order=order
        )
        local = 4 // ep_size
        slots = range(ep_rank * local, (ep_rank + 1) * local)
        experts = list(slots) if order is None else [order[s] for s in slots]
        for name in ("w13_weight", "w2_weight"):
            assert torch.equal(getattr(shard, name), getattr(full, name)[experts])

    @pytest.mark.parametrize("load_format", ["auto", "safetensors", None])
    def test_real_loading_untouched(self, load_format):
        layer = self.initialize(load_format=load_format)
        assert all(torch.count_nonzero(p.float()) == 0 for p in layer.parameters())

    def test_process_weights_initializes_dummy_experts(self, monkeypatch):
        """process_weights_after_loading prepares the dummy weights, not the
        buffers the loader left."""
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
        layer = self.make_layer()
        layer.w13_weight.data.fill_(0x77)
        layer.w2_weight.data.fill_(0x77)
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True, tp_rank=0, tp_size=1),
        )
        loaded = []

        def load(packed):
            loaded.append(packed.clone())
            return packed

        with (
            self.current_config("dummy"),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.load_kmajor_fp4",
                side_effect=load,
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.moe_routing.register_experts_start_buffer"
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
        ):
            method.process_weights_after_loading(layer)
        assert len(loaded) == 2
        for packed in loaded:
            nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
            assert set(nibbles.unique().tolist()) == {1, 9}
        for scale, fan_in in (
            (layer.w13_weight_scale, 128),
            (layer.w2_weight_scale, 64),
        ):
            torch.testing.assert_close(scale, torch.full_like(scale, 2.0 / fan_in**0.5))

    @pytest.mark.tpu_test
    def test_process_weights_on_tpu(self, monkeypatch):
        """The dummy experts written into TPU parameters reach the real K-major
        load unchanged."""
        monkeypatch.setattr(envs, "MOE_REQUANTIZE_BLOCK_SIZE", None)
        reference = self.initialize()
        layer = self.make_layer()
        for name, parameter in list(layer.named_parameters()):
            setattr(
                layer,
                name,
                torch.nn.Parameter(parameter.data.to("tpu"), requires_grad=False),
            )
        method = VllmNvfp4MoEMethod(
            MagicMock(group_size=16),
            MagicMock(has_bias=False, is_act_and_mul=True, tp_rank=0, tp_size=1),
        )
        with (
            self.current_config("dummy"),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.nvfp4.prebuild_fused_moe_kernel"
            ),
        ):
            method.process_weights_after_loading(layer)
        for name, fan_in in (("w13", 128), ("w2", 64)):
            weight = getattr(layer, f"{name}_weight")
            assert weight.device.type == "tpu"
            assert weight.dtype == torch.float4_e2m1fn_x2
            # [E, N, K/2] checkpoint bytes -> [E, K, N] values.
            expected = unpack_uint8_to_fp4(getattr(reference, f"{name}_weight"))
            torch.testing.assert_close(
                unpack_uint8_to_fp4(weight.cpu().view(torch.uint8)),
                expected.transpose(-1, -2),
                rtol=0,
                atol=0,
            )
            scale = getattr(layer, f"{name}_weight_scale").cpu()
            torch.testing.assert_close(scale, torch.full_like(scale, 2.0 / fan_in**0.5))
