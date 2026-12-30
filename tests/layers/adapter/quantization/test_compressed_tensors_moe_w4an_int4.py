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
"""Tests for Compressed Tensors quantization integration on TPU."""

import ctypes
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4 import (  # noqa: E501
    VllmCompressedTensorsW4ANInt4MoEMethod,
)


def _reference_moe(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    top_k: int,
    renormalize: bool,
    activation: str,
    scoring_func: str = "softmax",
) -> torch.Tensor:
    """Reference implementation of MoE forward pass in Torch."""
    match scoring_func:
        case "softmax":
            expert_weights = F.softmax(router_logits, dim=-1)
        case "sigmoid":
            expert_weights = F.sigmoid(router_logits)
        case _:
            raise NotImplementedError(
                f"No reference implementation for {scoring_func} scoring"
            )

    expert_weights, expert_indices = torch.topk(expert_weights, top_k, dim=-1)
    if renormalize:
        expert_weights /= expert_weights.sum(dim=-1, keepdim=True)

    x_expanded = torch.einsum("ti,eoi->teo", x, w1)
    if w1_bias is not None:
        x_expanded += w1_bias.unsqueeze(0)

    match activation:
        case "silu":
            x1, x3 = x_expanded.chunk(chunks=2, dim=-1)
            x_expanded = F.silu(x1) * x3
        case "swigluoai":
            x1, x3 = x_expanded[..., ::2], x_expanded[..., 1::2]
            x1 = x1.clamp(min=None, max=7.0)
            x3 = x3.clamp(min=-7.0, max=7.0)
            gated_activation = x1 * torch.sigmoid(x1 * 1.702)
            x_expanded = gated_activation * (x3 + 1)
        case _:
            raise NotImplementedError(
                f"No reference implementation for {activation} activation"
            )

    x_expanded = torch.einsum("teo,eio->tei", x_expanded, w2)
    if w2_bias is not None:
        x_expanded += w2_bias.unsqueeze(0)

    seq_indexes = torch.arange(x_expanded.shape[0]).unsqueeze(1)
    x_expanded = x_expanded[seq_indexes, expert_indices]

    return torch.einsum("tai,ta->ti", x_expanded, expert_weights)


def quantize_and_pack_shard_w4(weight_bf16: torch.Tensor, group_size: int):
    # weight_bf16 shape: [out_dim, in_dim]
    out_dim, in_dim = weight_bf16.shape

    # Group along the input dimension (in_dim, dim=1)
    w_grouped = weight_bf16.reshape(out_dim, in_dim // group_size, group_size)
    scales = w_grouped.abs().max(dim=-1, keepdim=True).values / 7.0
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)

    w_quant = torch.round(w_grouped / scales).clamp(-8, 7).to(torch.int8)
    w_dequant = (w_quant.to(torch.float32) * scales.to(torch.float32)).reshape(
        out_dim, in_dim
    )

    w_u4 = (w_quant + 8) & 0xF
    w_to_pack = w_u4.reshape(out_dim, in_dim // group_size, group_size // 8, 8)

    packed = torch.zeros(
        out_dim, in_dim // group_size, group_size // 8, dtype=torch.int32
    )
    for i in range(8):
        packed |= w_to_pack[..., i].to(torch.int32) << (i * 4)

    packed = packed.reshape(out_dim, in_dim // 8)
    scales = scales.squeeze(-1)  # [out_dim, in_dim // group_size]

    return packed, scales, w_dequant


class FakeQuantArgs:
    """Mock for QuantizationArgs from compressed-tensors."""

    def __init__(
        self,
        num_bits=4,
        strategy="group",
        group_size=16,
        symmetric=True,
        dynamic=False,
        quant_type="int",
        actorder="none",
    ):
        self.num_bits = num_bits
        self.strategy = strategy
        self.group_size = group_size
        self.symmetric = symmetric
        self.dynamic = dynamic
        self.type = quant_type
        self.actorder = actorder


class FakeActivation:
    """Mimics MoEActivation enum."""

    def __init__(self, value):
        self.value = value


class FakeRoutedExperts(RoutedExperts):
    """Subclass RoutedExperts to pass isinstance check without triggering full vLLM
    config requirements.
    """

    def __init__(self, experts_per_token=2):
        # Call Module.__init__ to initialize parameters dictionary, bypassing
        # RoutedExperts.__init__
        torch.nn.Module.__init__(self)
        self.moe_config = MagicMock()
        self.moe_config.experts_per_token = experts_per_token
        self.moe_config.moe_parallel_config = MagicMock()
        self.moe_config.moe_parallel_config.use_ep = False
        self.moe_config.activation = FakeActivation("silu")
        self.use_grouped_topk = False
        self.custom_routing_function = None
        self.scoring_func = "softmax"
        self.e_score_correction_bias = None
        self.routed_scaling_factor = 1.0
        # Set by VllmMoERunner; moe_routing.route reads them.
        self.capture_fn = None
        self._tpu_routing_counts = None


class TestW4MoEUpstreamHooks:
    """Inherited hooks must not read state the skipped __init__ never set.

    Regression for Kimi-K2.x (compressed-tensors W4A16 MoE) on vLLM 0.29:
        AttributeError: 'VllmCompressedTensorsW4ANInt4MoEMethod' object has no
        attribute 'wna16_backend'
    """

    @staticmethod
    def _make():
        layer = FakeRoutedExperts(experts_per_token=2)
        layer.quant_method = VllmCompressedTensorsW4ANInt4MoEMethod(
            FakeQuantArgs(), None, layer.moe_config
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(2, 1, 4), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.ones(2, 1, 4), requires_grad=False
        )
        return layer, layer.quant_method

    def test_eplb_hook_does_not_need_upstream_backend(self):
        # RoutedExperts.__init__ reads supports_eplb when EPLB is enabled.
        _, method = self._make()
        assert method.supports_eplb is False

    def test_quant_config_hook_does_not_need_upstream_backend(self):
        # MoERunner._forward_impl -> RoutedExperts._ensure_moe_quant_config_init
        # -> quant_method.get_fused_moe_quant_config on the first forward.
        # Call the *upstream* RoutedExperts method unbound so the test does not
        # depend on VllmMoERunner's per-instance override being installed.
        layer, method = self._make()
        assert method.get_fused_moe_quant_config(layer) is None
        RoutedExperts._ensure_moe_quant_config_init(layer)
        assert method.moe_quant_config is None

    def test_upstream_backend_state_is_defined(self):
        # Anything else inherited from CompressedTensorsWNA16MoEMethod that
        # keys on the backend must see an explicit "no upstream backend"
        # rather than an AttributeError.
        _, method = self._make()
        assert method.wna16_backend is None
        assert method.experts_cls is None
        assert method.is_marlin is False
        assert method.moe_kernel is None
        assert method.is_monolithic is True


class TestW4MoEWeightPreprocessing:
    """Verify CPU weight packing and sign-extension logic."""

    def test_xor_sign_conversion(self):
        """Symmetric unsigned INT4 [0, 15] should be converted
        to signed [-8, 7] via XOR.
        """
        layer = FakeRoutedExperts(experts_per_token=2)
        layer.activation = FakeActivation("silu")

        # Packed INT32 carrier can fit 8 values. Let's write one carrier.
        # Original signed INT4: [-8, -7, -1, 0, 1, 7, -8, 7]
        # In two's complement hex (4-bit):
        # -8 = 0x8, -7 = 0x9, -1 = 0xF, 0 = 0x0, 1 = 0x1, 7 = 0x7, -8 = 0x8, 7 = 0x7
        # Packed LSB-first into 32-bit INT32: 0x78710F98
        initial_carrier = 0x78710F98

        num_experts = 2

        # 1. Setup parameters using create_weights
        weight_quant = FakeQuantArgs(num_bits=4, strategy="group", group_size=8)
        method = VllmCompressedTensorsW4ANInt4MoEMethod(
            weight_quant, None, layer.moe_config
        )

        # Mock TPU runner config for method
        method.moe = MagicMock()
        method.moe.tp_size = 1
        method.moe.tp_rank = 0

        # Mock map_global_expert_id_to_local_expert_id
        layer._map_global_expert_id_to_local_expert_id = MagicMock(
            side_effect=lambda x: x
        )

        extra_weight_attrs = {
            "weight_loader": MagicMock(),
            "intermediate_size_full": 8,
        }

        with (
            patch.object(
                VllmCompressedTensorsW4ANInt4MoEMethod, "_validate_w4a16_scheme"
            ),
            patch.object(
                VllmCompressedTensorsW4ANInt4MoEMethod,
                "_validate_int32_weight_carriers",
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.prebuild_fused_moe_kernel"
            ),
        ):
            method.create_weights(
                layer, num_experts, 8, 8, torch.float32, **extra_weight_attrs
            )

            loader_hook = layer.w13_weight_packed.weight_loader
            assert loader_hook is not None

            # Zero-initialize TPU param to ensure we verify the copy
            layer.w13_weight_packed.data.zero_()
            layer.w2_weight_packed.data.zero_()

            # 2. Simulate loading shards using the hook
            # w13_weight_packed has shape [2, 1, 16]
            # (num_experts, in_dim, out_dim_packed)
            # Shards from loader: [weight_shard_size, ...]
            # We load shape [8, 1] filled with initial_carrier
            shard_w1_e0 = torch.tensor([[initial_carrier]] * 8, dtype=torch.int32)
            shard_w3_e0 = torch.tensor([[initial_carrier]] * 8, dtype=torch.int32)
            shard_w1_e1 = torch.tensor([[initial_carrier]] * 8, dtype=torch.int32)
            shard_w3_e1 = torch.tensor([[initial_carrier]] * 8, dtype=torch.int32)

            # Load all shards for w13 to trigger copy
            loader_hook(
                layer.w13_weight_packed, shard_w1_e0, "w13_weight_packed", "w1", 0
            )
            loader_hook(
                layer.w13_weight_packed, shard_w3_e0, "w13_weight_packed", "w3", 0
            )
            loader_hook(
                layer.w13_weight_packed, shard_w1_e1, "w13_weight_packed", "w1", 1
            )
            loader_hook(
                layer.w13_weight_packed, shard_w3_e1, "w13_weight_packed", "w3", 1
            )

            # Call process_weights_after_loading to perform the H2D copy and
            # cleanup scratchpad
            method.process_weights_after_loading(layer)

            # Expected output after XORing with 0x88888888: 0xF0F98710
            # signed int32 equivalent: -252082416
            expected_carrier = ctypes.c_int32(0xF0F98710).value

            # Verify TPU param content
            assert layer.w13_weight_packed[0, 0, 0].item() == expected_carrier
            assert layer.w13_weight_packed[1, 0, 0].item() == expected_carrier


@pytest.mark.tpu_test
class TestW4MoECorrectness:
    """Verify computation correctness of W4 MoE."""

    def test_custom_routing_called(self, device):
        """W4 MoE apply_monolithic should use custom_routing_function when present."""
        layer = MagicMock()
        layer.moe_config.experts_per_token = 2
        layer.moe_config.moe_parallel_config.use_ep = False
        layer.renormalize = True
        layer.experts_start = None
        # Not counted (moe_routing_counts).
        layer._tpu_routing_counts = None

        mock_routing = MagicMock(
            return_value=(torch.ones(4, 2), torch.zeros(4, 2, dtype=torch.int32))
        )
        layer.custom_routing_function = mock_routing

        layer.activation = "silu"
        method = MagicMock(spec=VllmCompressedTensorsW4ANInt4MoEMethod)
        method._use_routing_moe_layout = False
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        router_logits = torch.randn(4, 8, dtype=torch.bfloat16)

        # Call the real apply_monolithic
        with patch(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.fused_moe_gmm",
            return_value=x,
        ):
            VllmCompressedTensorsW4ANInt4MoEMethod.apply_monolithic(
                method, layer, x, router_logits
            )

        mock_routing.assert_called_once()

    def test_fused_moe_w4a16_correctness(self, device):
        """Verify mathematical correctness of W4A16 MoE on TPU against CPU reference."""
        if device.type != "tpu":
            pytest.skip("Pallas W4A16 MoE kernel execution requires TPU device.")

        # Test parameters
        num_experts = 4
        topk = 2
        hidden_size = 128
        intermediate_size = 256
        group_size = 16
        num_tokens = 8

        # 1. Setup Layer Mock
        layer = FakeRoutedExperts(experts_per_token=topk)
        layer.activation = FakeActivation("silu")
        layer.renormalize = True
        layer.experts_start = None

        # 2. Setup Quant Config
        weight_quant = FakeQuantArgs(
            num_bits=4, strategy="group", group_size=group_size
        )
        method = VllmCompressedTensorsW4ANInt4MoEMethod(
            weight_quant, None, layer.moe_config
        )

        method.moe = MagicMock()
        method.moe.tp_size = 1
        method.moe.tp_rank = 0

        layer._map_global_expert_id_to_local_expert_id = MagicMock(
            side_effect=lambda x: x
        )

        # 3. Create Weights on TPU (and cpu scratchpads) directly
        extra_weight_attrs = {
            "weight_loader": MagicMock(),
            "intermediate_size_full": intermediate_size,
        }
        with torch.device(device):
            method.create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size,
                torch.float32,
                **extra_weight_attrs,
            )

        loader_hook = layer.w13_weight_packed.weight_loader

        # 4. Generate random weights & pack them on CPU, then load them
        torch.manual_seed(42)

        # Lists for CPU reference
        w1_dequants = []
        w3_dequants = []
        w2_dequants = []

        for e in range(num_experts):
            w1_bf16 = (
                torch.rand(intermediate_size, hidden_size, dtype=torch.bfloat16) - 0.5
            ) / 10
            w3_bf16 = (
                torch.rand(intermediate_size, hidden_size, dtype=torch.bfloat16) - 0.5
            ) / 10
            w2_bf16 = (
                torch.rand(hidden_size, intermediate_size, dtype=torch.bfloat16) - 0.5
            ) / 10

            # Pack
            packed_w1, scale_w1, dequant_w1 = quantize_and_pack_shard_w4(
                w1_bf16, group_size
            )
            packed_w3, scale_w3, dequant_w3 = quantize_and_pack_shard_w4(
                w3_bf16, group_size
            )
            packed_w2, scale_w2, dequant_w2 = quantize_and_pack_shard_w4(
                w2_bf16, group_size
            )

            # Save dequants for ref model
            w1_dequants.append(dequant_w1)
            w3_dequants.append(dequant_w3)
            w2_dequants.append(dequant_w2)

            # Load shards
            loader_hook(
                layer.w13_weight_packed, packed_w1, "w13_weight_packed", "w1", e
            )
            loader_hook(
                layer.w13_weight_packed, packed_w3, "w13_weight_packed", "w3", e
            )
            loader_hook(layer.w2_weight_packed, packed_w2, "w2_weight_packed", "w2", e)

            loader_hook(layer.w13_weight_scale, scale_w1, "w13_weight_scale", "w1", e)
            loader_hook(layer.w13_weight_scale, scale_w3, "w13_weight_scale", "w3", e)
            loader_hook(layer.w2_weight_scale, scale_w2, "w2_weight_scale", "w2", e)

        # Apply CPU-side transposition, XOR sign flip and move to TPU device
        method.process_weights_after_loading(layer)

        # 5. Build CPU reference tensors
        w1_ref = torch.stack(
            [
                torch.cat([w1_dequants[e], w3_dequants[e]], dim=0)
                for e in range(num_experts)
            ],
            dim=0,
        )
        w2_ref = torch.stack(w2_dequants, dim=0)

        # 6. Generate Inputs
        x = torch.rand(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        router_logits = (
            torch.rand(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
            - 0.5
        ) * 5

        # 7. Execute TPU forward pass
        result_tpu = method.apply_monolithic(layer, x, router_logits)
        result_cpu = result_tpu.cpu().to(torch.float32)

        # 8. Execute CPU reference
        expected_cpu = _reference_moe(
            x.cpu().to(torch.float32),
            router_logits.cpu().to(torch.float32),
            w1_ref.to(torch.float32),
            w2_ref.to(torch.float32),
            w1_bias=None,
            w2_bias=None,
            top_k=topk,
            renormalize=True,
            activation="silu",
        )

        # 9. Verify close match (allowing small tolerances since dynamic TPU compiles
        # kernel optimizations)
        torch.testing.assert_close(result_cpu, expected_cpu, rtol=0.03, atol=0.03)

    def test_fused_moe_fp4_requant_correctness(self, device):
        """Verify execution of FP4 requantized MoE on TPU."""
        if device.type != "tpu":
            pytest.skip("Pallas W4A16 MoE kernel execution requires TPU device.")

        # Test parameters
        num_experts = 4
        topk = 2
        hidden_size = 256
        intermediate_size = 256
        group_size = 16
        requant_block_size = 64
        num_tokens = 8

        layer = FakeRoutedExperts(experts_per_token=topk)
        layer.activation = FakeActivation("silu")
        layer.renormalize = True
        layer.experts_start = None

        weight_quant = FakeQuantArgs(
            num_bits=4, strategy="group", group_size=group_size
        )
        method = VllmCompressedTensorsW4ANInt4MoEMethod(
            weight_quant, None, layer.moe_config
        )
        method.moe = MagicMock()
        method.moe.tp_size = 1
        method.moe.tp_rank = 0
        layer._map_global_expert_id_to_local_expert_id = MagicMock(
            side_effect=lambda x: x
        )

        extra_weight_attrs = {
            "weight_loader": MagicMock(),
            "intermediate_size_full": intermediate_size,
        }
        with torch.device(device):
            method.create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size,
                torch.float32,
                **extra_weight_attrs,
            )

        loader_hook = layer.w13_weight_packed.weight_loader
        torch.manual_seed(42)

        for e in range(num_experts):
            w1_bf16 = (
                torch.rand(intermediate_size, hidden_size, dtype=torch.bfloat16) - 0.5
            ) / 10
            w3_bf16 = (
                torch.rand(intermediate_size, hidden_size, dtype=torch.bfloat16) - 0.5
            ) / 10
            w2_bf16 = (
                torch.rand(hidden_size, intermediate_size, dtype=torch.bfloat16) - 0.5
            ) / 10

            packed_w1, scale_w1, _ = quantize_and_pack_shard_w4(w1_bf16, group_size)
            packed_w3, scale_w3, _ = quantize_and_pack_shard_w4(w3_bf16, group_size)
            packed_w2, scale_w2, _ = quantize_and_pack_shard_w4(w2_bf16, group_size)

            loader_hook(
                layer.w13_weight_packed, packed_w1, "w13_weight_packed", "w1", e
            )
            loader_hook(
                layer.w13_weight_packed, packed_w3, "w13_weight_packed", "w3", e
            )
            loader_hook(layer.w2_weight_packed, packed_w2, "w2_weight_packed", "w2", e)

            loader_hook(layer.w13_weight_scale, scale_w1, "w13_weight_scale", "w1", e)
            loader_hook(layer.w13_weight_scale, scale_w3, "w13_weight_scale", "w3", e)
            loader_hook(layer.w2_weight_scale, scale_w2, "w2_weight_scale", "w2", e)

        with (
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.envs.MOE_REQUANTIZE_WEIGHT_DTYPE",
                "float4_e2m1fn",
            ),
            patch(
                "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.envs.MOE_REQUANTIZE_BLOCK_SIZE",
                str(requant_block_size),
            ),
        ):
            method.process_weights_after_loading(layer)

        x = torch.rand(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        router_logits = (
            torch.rand(num_tokens, num_experts, dtype=torch.bfloat16, device=device)
            - 0.5
        ) * 5

        result_tpu = method.apply_monolithic(layer, x, router_logits)
        assert result_tpu.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result_tpu.cpu()).any()


def test_w4a16_requantize_block():
    """Verify that INT4 MoE weights are correctly requantized when
    MOE_REQUANTIZE_BLOCK_SIZE is set.
    """
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
        requantize_and_transpose_int4_weights,
    )

    num_experts = 4
    hidden_size = 128
    intermediate_size_per_partition = 64
    in_group_size = 16
    requant_block_size = 64

    layer = FakeRoutedExperts(experts_per_token=2)
    layer.activation = FakeActivation("silu")
    layer._map_global_expert_id_to_local_expert_id = lambda x: x

    weight_quant = FakeQuantArgs(num_bits=4, strategy="group", group_size=in_group_size)
    method = VllmCompressedTensorsW4ANInt4MoEMethod(
        weight_quant, None, layer.moe_config
    )
    method.moe = MagicMock()
    method.moe.tp_size = 1
    method.moe.tp_rank = 0

    extra_weight_attrs = {
        "weight_loader": MagicMock(),
        "intermediate_size_full": intermediate_size_per_partition,
    }

    with (
        patch.object(VllmCompressedTensorsW4ANInt4MoEMethod, "_validate_w4a16_scheme"),
        patch.object(
            VllmCompressedTensorsW4ANInt4MoEMethod, "_validate_int32_weight_carriers"
        ),
    ):
        method.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=torch.float32,
            **extra_weight_attrs,
        )

    weight_loader = layer.w13_weight_packed.weight_loader

    # w13: in_dim = hidden_size (128), out_dim = 64
    # w13 packed carrier per shard: [64, 128 // 8] = [64, 16]
    # w13 scale per shard: [64, 128 // 16] = [64, 8]
    w13_packed_val = torch.randint(-2147483648, 2147483647, (64, 16), dtype=torch.int32)
    w13_scale_val = torch.rand(64, 8, dtype=torch.float32) + 0.1

    # w2: in_dim = intermediate_size (64), out_dim = hidden_size (128)
    # w2 packed carrier: [128, 64 // 8] = [128, 8]
    # w2 scale: [128, 64 // 16] = [128, 4]
    w2_packed_val = torch.randint(-2147483648, 2147483647, (128, 8), dtype=torch.int32)
    w2_scale_val = torch.rand(128, 4, dtype=torch.float32) + 0.1

    for expert_id in range(num_experts):
        weight_loader(
            layer.w13_weight_packed,
            w13_packed_val,
            "w13_weight_packed",
            "w1",
            expert_id,
        )
        weight_loader(
            layer.w13_weight_packed,
            w13_packed_val,
            "w13_weight_packed",
            "w3",
            expert_id,
        )
        weight_loader(
            layer.w13_weight_scale, w13_scale_val, "w13_weight_scale", "w1", expert_id
        )
        weight_loader(
            layer.w13_weight_scale, w13_scale_val, "w13_weight_scale", "w3", expert_id
        )
        weight_loader(
            layer.w2_weight_packed, w2_packed_val, "w2_weight_packed", "w2", expert_id
        )
        weight_loader(
            layer.w2_weight_scale, w2_scale_val, "w2_weight_scale", "w2", expert_id
        )

    # Save original CPU scratch data (prior to XOR and requant)
    w13_packed_orig = layer.w13_weight_packed._cpu_scratch.data.clone()
    w13_scale_orig = layer.w13_weight_scale._cpu_scratch.data.clone()

    with (
        patch(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.envs.MOE_REQUANTIZE_BLOCK_SIZE",
            str(requant_block_size),
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.prebuild_fused_moe_kernel"
        ),
    ):
        method.process_weights_after_loading(layer)

    # Verify shapes:
    # w13_weight_packed: [E, K//8, 2N] = [4, 16, 128]
    # w13_weight_scale:  [E, K//block, 2N] = [4, 2, 128]
    # w2_weight_packed:  [E, N//8, K] = [4, 8, 128]
    # w2_weight_scale:   [E, N//block, K] = [4, 1, 128]
    assert layer.w13_weight_packed.shape == (4, 16, 128)
    assert layer.w13_weight_scale.shape == (4, 2, 128)
    assert layer.w2_weight_packed.shape == (4, 8, 128)
    assert layer.w2_weight_scale.shape == (4, 1, 128)

    # Reference calculation on w13:
    # requantize and transpose directly
    w13_req_packed_expected_kmajor, w13_scale_expected_transposed = (
        requantize_and_transpose_int4_weights(
            w13_packed_orig,
            w13_scale_orig,
            requant_block_size,
            ctypes.c_int32(0x88888888).value,
            in_group_size=in_group_size,
        )
    )

    torch.testing.assert_close(
        layer.w13_weight_packed.cpu(), w13_req_packed_expected_kmajor.cpu()
    )
    torch.testing.assert_close(
        layer.w13_weight_scale.cpu(), w13_scale_expected_transposed.cpu()
    )


def test_w4a16_requantize_to_fp4():
    """Verify that INT4 MoE weights are correctly requantized to FP4
    (torch.float8_e4m3fn) when MOE_REQUANTIZE_WEIGHT_DTYPE is set.
    """
    import jax.numpy as jnp

    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
        requantize_and_transpose_int4_to_fp4_weights,
    )

    num_experts = 4
    hidden_size = 128
    intermediate_size_per_partition = 64
    in_group_size = 16
    requant_block_size = 64

    layer = FakeRoutedExperts(experts_per_token=2)
    layer.activation = FakeActivation("silu")
    layer._map_global_expert_id_to_local_expert_id = lambda x: x

    weight_quant = FakeQuantArgs(num_bits=4, strategy="group", group_size=in_group_size)
    method = VllmCompressedTensorsW4ANInt4MoEMethod(
        weight_quant, None, layer.moe_config
    )
    method.moe = MagicMock()
    method.moe.tp_size = 1
    method.moe.tp_rank = 0

    extra_weight_attrs = {
        "weight_loader": MagicMock(),
        "intermediate_size_full": intermediate_size_per_partition,
    }

    with (
        patch.object(VllmCompressedTensorsW4ANInt4MoEMethod, "_validate_w4a16_scheme"),
        patch.object(
            VllmCompressedTensorsW4ANInt4MoEMethod, "_validate_int32_weight_carriers"
        ),
    ):
        method.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=torch.float32,
            **extra_weight_attrs,
        )

    weight_loader = layer.w13_weight_packed.weight_loader

    w13_packed_val = torch.randint(-2147483648, 2147483647, (64, 16), dtype=torch.int32)
    w13_scale_val = torch.rand(64, 8, dtype=torch.float32) + 0.1

    w2_packed_val = torch.randint(-2147483648, 2147483647, (128, 8), dtype=torch.int32)
    w2_scale_val = torch.rand(128, 4, dtype=torch.float32) + 0.1

    for expert_id in range(num_experts):
        weight_loader(
            layer.w13_weight_packed,
            w13_packed_val,
            "w13_weight_packed",
            "w1",
            expert_id,
        )
        weight_loader(
            layer.w13_weight_packed,
            w13_packed_val,
            "w13_weight_packed",
            "w3",
            expert_id,
        )
        weight_loader(
            layer.w13_weight_scale, w13_scale_val, "w13_weight_scale", "w1", expert_id
        )
        weight_loader(
            layer.w13_weight_scale, w13_scale_val, "w13_weight_scale", "w3", expert_id
        )
        weight_loader(
            layer.w2_weight_packed, w2_packed_val, "w2_weight_packed", "w2", expert_id
        )
        weight_loader(
            layer.w2_weight_scale, w2_scale_val, "w2_weight_scale", "w2", expert_id
        )

    w13_packed_orig = layer.w13_weight_packed._cpu_scratch.data.clone()
    w13_scale_orig = layer.w13_weight_scale._cpu_scratch.data.clone()

    with (
        patch(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.envs.MOE_REQUANTIZE_WEIGHT_DTYPE",
            "float4_e2m1fn",
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.envs.MOE_REQUANTIZE_BLOCK_SIZE",
            str(requant_block_size),
        ),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_int4.prebuild_fused_moe_kernel"
        ),
    ):
        method.process_weights_after_loading(layer)

    # Verify shapes and types:
    # w13_weight_packed: [E, K//2, 2N] = [4, 64, 128]
    # w13_weight_scale:  [E, K//block, 2N] = [4, 2, 128]
    # w2_weight_packed:  [E, N//2, K] = [4, 32, 128]
    # w2_weight_scale:   [E, N//block, K] = [4, 1, 128]
    assert layer.w13_weight_packed.shape == (4, 64, 128)
    assert layer.w13_weight_scale.shape == (4, 2, 128)
    assert layer.w2_weight_packed.shape == (4, 32, 128)
    assert layer.w2_weight_scale.shape == (4, 1, 128)

    assert layer.w13_weight_packed.dtype == torch.float8_e4m3fn
    assert layer.w2_weight_packed.dtype == torch.float8_e4m3fn
    assert layer._rhs_quant_dtype == jnp.float4_e2m1fn

    # Reference calculation on w13:
    w13_req_packed_expected_kmajor, w13_scale_expected_transposed = (
        requantize_and_transpose_int4_to_fp4_weights(
            w13_packed_orig,
            w13_scale_orig,
            requant_block_size,
            in_group_size=in_group_size,
        )
    )

    torch.testing.assert_close(
        layer.w13_weight_packed.cpu().view(torch.uint8),
        w13_req_packed_expected_kmajor.cpu().view(torch.uint8),
    )
    torch.testing.assert_close(
        layer.w13_weight_scale.cpu(), w13_scale_expected_transposed.cpu()
    )


def _pack_signed_int4_carrier(q_kmajor: torch.Tensor) -> torch.Tensor:
    u8 = q_kmajor.to(torch.uint8)
    low = u8[..., 0::2] & 0x0F
    high = (u8[..., 1::2] & 0x0F) << 4
    return (low | high).contiguous().view(torch.float4_e2m1fn_x2)


def _setup_routing_moe_w4_layer(
    *,
    num_experts: int,
    hidden_size: int,
    inter_local: int,
    group_size: int,
    tp_size: int = 1,
    tp_rank: int = 0,
    use_ep: bool = False,
):
    moe_config = MagicMock()
    moe_config.tp_size = tp_size
    moe_config.tp_rank = tp_rank
    moe_config.experts_per_token = 2
    moe_config.activation = FakeActivation("silu")
    moe_config.moe_parallel_config = MagicMock(use_ep=use_ep)
    moe_config.is_act_and_mul = True

    layer = FakeRoutedExperts()
    layer.activation = FakeActivation("silu")
    layer.moe_config = moe_config
    layer.renormalize = True
    layer.expert_placement_strategy = "linear"
    layer._map_global_expert_id_to_local_expert_id = lambda e: e

    weight_quant = FakeQuantArgs(num_bits=4, strategy="group", group_size=group_size)
    method = VllmCompressedTensorsW4ANInt4MoEMethod(weight_quant, None, moe_config)
    method.create_weights(
        layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=inter_local,
        params_dtype=torch.bfloat16,
    )
    return method, layer


def _load_routing_moe_w4_weights(layer, *, num_experts: int, size: int) -> None:
    """Stages square INT4 experts with float32 scales through the loader hook."""
    loader = layer.w13_weight_packed.weight_loader
    for e in range(num_experts):
        p1, s1, _ = quantize_and_pack_shard_w4(torch.randn(size, size), group_size=128)
        p3, s3, _ = quantize_and_pack_shard_w4(torch.randn(size, size), group_size=128)
        p2, s2, _ = quantize_and_pack_shard_w4(torch.randn(size, size), group_size=128)
        loader(layer.w13_weight_packed, p1, "w13_weight_packed", "w1", e)
        loader(layer.w13_weight_packed, p3, "w13_weight_packed", "w3", e)
        loader(layer.w13_weight_scale, s1.float(), "w13_weight_scale", "w1", e)
        loader(layer.w13_weight_scale, s3.float(), "w13_weight_scale", "w3", e)
        loader(layer.w2_weight_packed, p2, "w2_weight_packed", "w2", e)
        loader(layer.w2_weight_scale, s2.float(), "w2_weight_scale", "w2", e)


def test_routing_moe_int4_zero_requant():
    """Verify zero-requant INT4 packing into Tokamax routing_moe carrier layout."""
    torch.manual_seed(42)
    num_experts, hidden_size, group_size = 4, 256, 128
    inter_global, tp_size, tp_rank = 512, 2, 1
    inter_local = inter_global // tp_size

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_local=inter_local,
        group_size=group_size,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )
    assert method.routing_moe_scale_ndim == 4
    assert method.routing_moe_weight_quant_dtype is None
    assert method.routing_moe_acc_dtype is None
    method.enable_routing_moe_weight_carrier()
    assert method.routing_moe_weight_quant_dtype == "int4"
    assert method.routing_moe_acc_dtype == "float32"

    loader = layer.w13_weight_packed.weight_loader
    ref_w13_q, ref_w13_s, ref_w2_q, ref_w2_s = [], [], [], []
    n0, n1 = tp_rank * inter_local, (tp_rank + 1) * inter_local
    g0, g1 = n0 // group_size, n1 // group_size

    for e in range(num_experts):
        w1_f = torch.randn(inter_global, hidden_size)
        w3_f = torch.randn(inter_global, hidden_size)
        w2_f = torch.randn(hidden_size, inter_global)

        p1, s1, _ = quantize_and_pack_shard_w4(w1_f, group_size=group_size)
        p3, s3, _ = quantize_and_pack_shard_w4(w3_f, group_size=group_size)
        p2, s2, _ = quantize_and_pack_shard_w4(w2_f, group_size=group_size)
        s1, s3, s2 = s1.float(), s3.float(), s2.float()

        loader(layer.w13_weight_packed, p1, "w13_weight_packed", "w1", e)
        loader(layer.w13_weight_packed, p3, "w13_weight_packed", "w3", e)
        loader(layer.w13_weight_scale, s1, "w13_weight_scale", "w1", e)
        loader(layer.w13_weight_scale, s3, "w13_weight_scale", "w3", e)
        loader(layer.w2_weight_packed, p2, "w2_weight_packed", "w2", e)
        loader(layer.w2_weight_scale, s2, "w2_weight_scale", "w2", e)

        q1 = (
            torch.round(
                w1_f[n0:n1].reshape(inter_local, -1, group_size)
                / s1[n0:n1].unsqueeze(-1)
            )
            .clamp(-8, 7)
            .reshape(inter_local, hidden_size)
            .to(torch.int8)
        )
        q3 = (
            torch.round(
                w3_f[n0:n1].reshape(inter_local, -1, group_size)
                / s3[n0:n1].unsqueeze(-1)
            )
            .clamp(-8, 7)
            .reshape(inter_local, hidden_size)
            .to(torch.int8)
        )
        ref_w13_q.append(torch.cat([q1, q3], dim=0))
        ref_w13_s.append(torch.cat([s1[n0:n1], s3[n0:n1]], dim=0))

        q2 = (
            torch.round(
                w2_f[:, n0:n1].reshape(hidden_size, -1, group_size)
                / s2[:, g0:g1].unsqueeze(-1)
            )
            .clamp(-8, 7)
            .reshape(hidden_size, inter_local)
            .to(torch.int8)
        )
        ref_w2_q.append(q2)
        ref_w2_s.append(s2[:, g0:g1])

    method.process_weights_after_loading(layer)

    assert not hasattr(layer, "w13_weight_packed")
    assert not hasattr(layer, "w2_weight_packed")
    assert layer.w13_weight.dtype == torch.float4_e2m1fn_x2
    assert layer.w2_weight.dtype == torch.float4_e2m1fn_x2
    assert layer.w13_weight.shape == (num_experts, hidden_size, inter_local)
    assert layer.w2_weight.shape == (num_experts, inter_local, hidden_size // 2)
    assert layer.w13_weight_scale_inv.dtype == torch.float32
    assert layer.w2_weight_scale_inv.dtype == torch.float32
    assert layer.w13_weight_scale_inv.shape == (
        num_experts,
        hidden_size // group_size,
        1,
        2 * inter_local,
    )
    assert layer.w2_weight_scale_inv.shape == (
        num_experts,
        inter_local // group_size,
        1,
        hidden_size,
    )

    ref_w13_carrier = _pack_signed_int4_carrier(
        torch.stack(ref_w13_q, dim=0).transpose(1, 2).contiguous()
    )
    ref_w13_scale = (
        torch.stack(ref_w13_s, dim=0).transpose(1, 2).contiguous().unsqueeze(2)
    )
    ref_w2_carrier = _pack_signed_int4_carrier(
        torch.stack(ref_w2_q, dim=0).transpose(1, 2).contiguous()
    )
    ref_w2_scale = (
        torch.stack(ref_w2_s, dim=0).transpose(1, 2).contiguous().unsqueeze(2)
    )
    assert torch.equal(
        layer.w13_weight.view(torch.uint8), ref_w13_carrier.view(torch.uint8)
    )
    assert torch.equal(
        layer.w2_weight.view(torch.uint8), ref_w2_carrier.view(torch.uint8)
    )
    torch.testing.assert_close(
        layer.w13_weight_scale_inv, ref_w13_scale, atol=0, rtol=0
    )
    torch.testing.assert_close(layer.w2_weight_scale_inv, ref_w2_scale, atol=0, rtol=0)

    with pytest.raises(RuntimeError, match="external routing_moe"):
        method.apply_monolithic(
            layer,
            torch.zeros(2, hidden_size, dtype=torch.bfloat16),
            torch.zeros(2, num_experts),
        )


def test_tpu_use_routing_moe_arms_and_runs_routing_moe():
    """TPU_USE_ROUTING_MOE=1 runs W4A8 INT4 through routing_moe instead of gmm_v2."""
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4an_int4 as int4_mod,
    )

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=2,
        hidden_size=256,
        inter_local=256,
        group_size=128,
        use_ep=True,
    )
    loader = layer.w13_weight_packed.weight_loader
    for e in range(2):
        p1, s1, _ = quantize_and_pack_shard_w4(torch.randn(256, 256), group_size=128)
        p3, s3, _ = quantize_and_pack_shard_w4(torch.randn(256, 256), group_size=128)
        p2, s2, _ = quantize_and_pack_shard_w4(torch.randn(256, 256), group_size=128)
        loader(layer.w13_weight_packed, p1, "w13_weight_packed", "w1", e)
        loader(layer.w13_weight_packed, p3, "w13_weight_packed", "w3", e)
        loader(layer.w13_weight_scale, s1.float(), "w13_weight_scale", "w1", e)
        loader(layer.w13_weight_scale, s3.float(), "w13_weight_scale", "w3", e)
        loader(layer.w2_weight_packed, p2, "w2_weight_packed", "w2", e)
        loader(layer.w2_weight_scale, s2.float(), "w2_weight_scale", "w2", e)

    prebuild_calls = []
    forward_calls = []

    def _fake_prebuild(lyr, *, activation, weight_quant_dtype=None, acc_dtype=None):
        prebuild_calls.append((lyr, activation, weight_quant_dtype, acc_dtype))
        return "armed_op"

    def _fake_routing_moe(owner, lyr, x, topk_w, topk_ids):
        forward_calls.append((owner, lyr, x.shape, topk_w.shape, topk_ids.clone()))
        return x

    with (
        patch.object(int4_mod.envs, "TPU_USE_ROUTING_MOE", True),
        patch.object(
            int4_mod,
            "check_routing_moe_supported",
            wraps=int4_mod.check_routing_moe_supported,
        ) as check_spy,
        patch.object(int4_mod, "prebuild_routing_moe", side_effect=_fake_prebuild),
        patch.object(int4_mod, "routing_moe", side_effect=_fake_routing_moe),
        patch.object(
            int4_mod,
            "fused_moe_gmm",
            side_effect=AssertionError("gmm_v2 should not run"),
        ),
    ):
        layer.moe_config.pcp_size = 1
        layer.moe_config.skip_final_all_reduce = False
        method.process_weights_after_loading(layer)
        check_spy.assert_called_once_with(layer)
        assert method.supports_internal_mk is True
        assert prebuild_calls == [(layer, "silu", "int4", "float32")]

        layer.hash_indices_table = torch.tensor([[1, 0], [0, 1], [1, 1]])
        x = torch.zeros(3, 256, dtype=torch.bfloat16)
        out = method.apply_monolithic(
            layer, x, torch.zeros(3, 2), input_ids=torch.tensor([2, 0, 1])
        )
        assert out is x
        assert len(forward_calls) == 1
        assert forward_calls[0][4].tolist() == [[1, 1], [1, 0], [0, 1]]


def test_tpu_use_routing_moe_rejects_nonlinear_ep_placement():
    """TPU_USE_ROUTING_MOE=1 refuses non-linear EP placement before packing."""
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4an_int4 as int4_mod,
    )

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=2,
        hidden_size=256,
        inter_local=256,
        group_size=128,
        use_ep=True,
    )
    layer.moe_config.pcp_size = 1
    layer.moe_config.skip_final_all_reduce = False
    layer.expert_placement_strategy = "round_robin"

    with (
        patch.object(int4_mod.envs, "TPU_USE_ROUTING_MOE", True),
        pytest.raises(NotImplementedError, match="linear EP placement"),
    ):
        method.process_weights_after_loading(layer)
    assert hasattr(layer, "w13_weight_packed")


def test_tpu_use_routing_moe_rejects_fp4_requant():
    """TPU_USE_ROUTING_MOE=1 refuses MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 like FP8."""
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4an_int4 as int4_mod,
    )

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=2,
        hidden_size=256,
        inter_local=256,
        group_size=128,
        use_ep=True,
    )
    layer.moe_config.pcp_size = 1
    layer.moe_config.skip_final_all_reduce = False
    with (
        patch.object(int4_mod.envs, "TPU_USE_ROUTING_MOE", True),
        patch.object(int4_mod.envs, "MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4"),
        pytest.raises(
            ValueError,
            match="TPU_USE_ROUTING_MOE does not support MOE_REQUANTIZE_WEIGHT_DTYPE",
        ),
    ):
        method.process_weights_after_loading(layer)
    assert hasattr(layer, "w13_weight_packed")


@pytest.mark.parametrize("env_on", [False, True], ids=["env_unset", "env_set"])
def test_model_selected_routing_moe_layout_rejects_fp4_requant(env_on):
    """A layout a model selects refuses FP4 requant without naming the env
    knob, also when the knob is set: unsetting it would not change the layout."""
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4an_int4 as int4_mod,
    )

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=2, hidden_size=256, inter_local=256, group_size=128
    )
    method.enable_routing_moe_weight_carrier()
    with (
        patch.object(int4_mod.envs, "TPU_USE_ROUTING_MOE", env_on),
        patch.object(int4_mod.envs, "MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4"),
        pytest.raises(
            ValueError, match="routing_moe does not support MOE_REQUANTIZE_WEIGHT_DTYPE"
        ) as excinfo,
    ):
        method.process_weights_after_loading(layer)
    assert "TPU_USE_ROUTING_MOE" not in str(excinfo.value)
    assert hasattr(layer, "w13_weight_packed")


@pytest.mark.parametrize(
    "model_selected, env_on, subject",
    [
        (True, False, "routing_moe"),
        (True, True, "routing_moe"),
        (False, True, "TPU_USE_ROUTING_MOE"),
    ],
    ids=["model", "model_with_env_set", "env"],
)
def test_routing_moe_layout_warns_on_ignored_requant_block_size(
    model_selected, env_on, subject
):
    """The routing_moe layout warns that MOE_REQUANTIZE_BLOCK_SIZE is ignored,
    and names TPU_USE_ROUTING_MOE only when the knob picked the layout."""
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_w4an_int4 as int4_mod,
    )

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=2, hidden_size=256, inter_local=256, group_size=128, use_ep=True
    )
    layer.moe_config.pcp_size = 1
    layer.moe_config.skip_final_all_reduce = False
    _load_routing_moe_w4_weights(layer, num_experts=2, size=256)
    if model_selected:
        method.enable_routing_moe_weight_carrier()
    with (
        patch.object(int4_mod.envs, "TPU_USE_ROUTING_MOE", env_on),
        patch.object(int4_mod.envs, "MOE_REQUANTIZE_BLOCK_SIZE", 64),
        patch.object(int4_mod, "prebuild_routing_moe", return_value="op") as prebuild,
        patch.object(int4_mod.logger, "warning_once") as warn,
    ):
        method.process_weights_after_loading(layer)
    # Only the env knob's path builds the generic routing_moe op.
    assert prebuild.called is not model_selected
    warn.assert_called_once()
    msg, *args = warn.call_args.args
    assert msg % tuple(args) == (
        f"{subject} ignores MOE_REQUANTIZE_BLOCK_SIZE=64 for pre-quantized "
        "compressed-tensors INT4 weights."
    )
    assert layer.w13_weight.dtype == torch.float4_e2m1fn_x2


def test_gmm_layout_stores_scales_in_the_parameter_dtype():
    """The gmm_v2 layout casts checkpoint-dtype scales to the parameter dtype."""
    import jax.numpy as jnp

    method, layer = _setup_routing_moe_w4_layer(
        num_experts=2, hidden_size=256, inter_local=256, group_size=128
    )
    _load_routing_moe_w4_weights(layer, num_experts=2, size=256)
    loaded = layer.w13_weight_scale._cpu_scratch.data.clone()
    assert loaded.dtype == torch.float32

    method._process_single_weight_pair(
        layer.w13_weight_packed, layer.w13_weight_scale, None, 128, jnp.int4
    )

    assert layer.w13_weight_scale.dtype == torch.bfloat16
    torch.testing.assert_close(
        layer.w13_weight_scale.data,
        loaded.to(torch.bfloat16).transpose(-2, -1),
        atol=0,
        rtol=0,
    )
