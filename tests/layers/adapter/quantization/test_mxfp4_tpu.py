from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEFactory

from vllm_torchtpu.layers.adapter.quantization.mxfp4 import VllmDeepseekV4Mxfp4MoEMethod


def _build_layer_and_method(device):
    num_experts = 8
    top_k = 2
    hidden_size = 512
    intermediate_size = 2048

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    moe_parallel_config = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
        pcp_size=1,
        pcp_rank=0,
    )
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        intermediate_size_per_partition=intermediate_size,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=moe_parallel_config,
        in_dtype=torch.bfloat16,
        has_bias=True,
    )

    dummy_vllm_config = SimpleNamespace(
        model_config=None,
        kernel_config=SimpleNamespace(moe_backend="auto"),
        lora_config=None,
        device_config=SimpleNamespace(device=device),
        parallel_config=SimpleNamespace(
            enable_dbo=False,
            enable_expert_parallel=False,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
            expert_placement_strategy="linear",
            elastic_ep_max_dp_size=None,
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            static_all_moe_layers=[],
            custom_ops=["all"],
            enabled_custom_ops=set(),
            disabled_custom_ops=set(),
            max_cudagraph_capture_size=0,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=2048,
        ),
    )

    from vllm.config.vllm import set_current_vllm_config

    with set_current_vllm_config(dummy_vllm_config):
        layer = FusedMoEFactory(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            params_dtype=torch.bfloat16,
            renormalize=True,
            use_grouped_topk=True,
            num_expert_group=4,
            topk_group=2,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            activation="silu",
            has_bias=True,
        )
        if hasattr(layer, "routed_experts"):
            layer = layer.routed_experts

        layer.layer_idx = 3
        layer.renormalize = True
        layer.device = device

        # Bypass compile wiring; use dummy top-k router for unit test.
        def _dummy_routing_fn(hidden_states, gating_output, topk, renormalize):
            topk_weights, topk_ids = torch.topk(gating_output, topk, dim=-1)
            topk_weights = torch.softmax(topk_weights.float(), dim=-1)
            return topk_weights.to(hidden_states.dtype), topk_ids.to(torch.int32)

        layer.custom_routing_function = _dummy_routing_fn

        method = VllmDeepseekV4Mxfp4MoEMethod(moe_config)
        if "quant_method" in layer._modules:
            del layer._modules["quant_method"]
        layer.quant_method = method
        method.create_weights(
            layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader,
        )

        # Reassign CPU-created Parameters onto target TPU device.
        layer.w13_weight = torch.nn.Parameter(
            torch.randint(0, 256, layer.w13_weight.shape, dtype=torch.uint8).to(device),
            requires_grad=False,
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.randint(0, 256, layer.w2_weight.shape, dtype=torch.uint8).to(device),
            requires_grad=False,
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.randint(120, 135, layer.w13_weight_scale.shape, dtype=torch.uint8).to(
                device
            ),
            requires_grad=False,
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.randint(120, 135, layer.w2_weight_scale.shape, dtype=torch.uint8).to(
                device
            ),
            requires_grad=False,
        )
        layer.w13_bias = torch.nn.Parameter(
            torch.randn(layer.w13_bias.shape, dtype=torch.bfloat16).to(device),
            requires_grad=False,
        )
        layer.w2_bias = torch.nn.Parameter(
            torch.randn(layer.w2_bias.shape, dtype=torch.bfloat16).to(device),
            requires_grad=False,
        )

        return layer, method


class TestMxfp4MoETPU:
    def _run_and_check_forward(
        self, layer, method, device, hidden_size=128, num_experts=8, num_tokens=16
    ):
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        router_logits = torch.randn(
            num_tokens, num_experts, dtype=torch.bfloat16, device=device
        )
        out = method.apply_monolithic(layer, x, router_logits)
        assert out.shape == (num_tokens, hidden_size)
        assert out.dtype == torch.bfloat16
        assert not torch.isnan(out).any().item(), "Output contains NaNs!"
        assert not torch.isinf(out).any().item(), "Output contains Infs!"

    def test_mxfp4_moe_forward_tpu(self, device):
        """Test direct in-memory weight processing and forward execution."""
        layer, method = _build_layer_and_method(device)
        method.process_weights_after_loading(layer)

        # Pins VllmDeepseekV4Mxfp4MoEMethod._resolve_tpu_activation, which
        # documents why this is stored rather than recomputed at apply time.
        assert method._tpu_activation_str == "silu_and_mul_with_clamp"
        assert not hasattr(layer, "_tpu_activation_str")

        assert layer.w13_weight.dtype == torch.uint8
        assert layer.w2_weight.dtype == torch.uint8
        assert layer.w13_weight_scale.dtype in (torch.float32, torch.bfloat16)
        assert layer.w2_weight_scale.dtype in (torch.float32, torch.bfloat16)

        self._run_and_check_forward(layer, method, device)

    def test_mxfp4_dequantize_and_pad(self, device):
        """Verify _dequantize_and_pad properly fuses w13 and pads dimensions."""
        layer, method = _build_layer_and_method(device)
        (
            w13_weight_padded,
            w2_weight_padded,
            w13_bias_padded,
            w2_bias_padded,
            orig_intermediate,
        ) = method._dequantize_and_pad(layer)

        assert w13_weight_padded.ndim == 3
        assert w2_weight_padded.ndim == 3
        assert orig_intermediate == layer.moe_config.intermediate_size_per_partition
        # Check alignment to 128 boundary
        assert w13_weight_padded.shape[1] % 128 == 0
        assert w2_weight_padded.shape[2] % 128 == 0

    def test_mxfp4_requantize_native_fp4(self, device):
        """Verify _requantize_native_fp4 produces packed FP4 and scale tensors."""
        layer, method = _build_layer_and_method(device)
        (w13_weight_padded, w2_weight_padded, _, _, orig_intermediate) = (
            method._dequantize_and_pad(layer)
        )
        (
            w13_weight_processed,
            w2_weight_processed,
            w13_weight_scale,
            w2_weight_scale,
        ) = method._requantize_native_fp4(
            w13_weight_padded, w2_weight_padded, orig_intermediate, device
        )

        assert w13_weight_processed.dtype == torch.uint8
        assert w2_weight_processed.dtype == torch.uint8
        assert w13_weight_scale.shape[0] == w13_weight_processed.shape[0]
        assert w2_weight_scale.shape[0] == w2_weight_processed.shape[0]


def test_device_dequant_matches_cpu_reference_bit_for_bit(device):
    # The select-based decode must reproduce the LUT reference exactly for
    # every packed byte (all 16 x 16 nibble pairs), in fp32 and bf16.
    from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
        _dequantize_mxfp4_packed_on_device,
    )
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed

    gen = torch.Generator().manual_seed(0)
    # [E=2, out=8, in/2=64]: in=128, four 32-wide scale blocks per row.
    packed = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(2, 2, 64)
    packed = packed.repeat(1, 4, 1)
    scale = torch.randint(110, 145, (2, 8, 4), dtype=torch.uint8, generator=gen)

    for out_dtype in (torch.float32, torch.bfloat16):
        expected = dequantize_mxfp4_packed(packed, scale, -1, out_dtype)
        actual = _dequantize_mxfp4_packed_on_device(
            packed.to(device), scale.to(device), -1, out_dtype
        ).cpu()
        assert actual.dtype == expected.dtype
        assert torch.equal(actual, expected)


def test_trim_fp4_intermediate_keeps_the_live_values(device):
    """Trimming requantized fused-EP weights keeps each live gate/up column
    and down row bit for bit, at the trimmed shapes."""
    if device.type != "tpu":
        pytest.skip("native fp4 weights need the TPU bridge")
    import jax
    import jax.numpy as jnp
    from torch_tpu._internal import pallas

    from vllm_torchtpu.layers.adapter.fused_moe import (
        quantize_native_fp4_kmajor,
        trim_fp4_intermediate,
    )

    experts, hidden, inter, logical = 2, 512, 512, 256
    gen = torch.Generator().manual_seed(0)
    w13 = torch.randn(experts, hidden, 2 * inter, generator=gen)
    w13[..., logical:inter] = 0
    w13[..., inter + logical :] = 0
    w2 = torch.randn(experts, inter, hidden, generator=gen)
    w2[:, logical:] = 0
    q13, _ = quantize_native_fp4_kmajor(w13.bfloat16().to(device), 512, pack=False)
    q2, _ = quantize_native_fp4_kmajor(w2.bfloat16().to(device), 512, pack=False)

    t13, t2 = trim_fp4_intermediate(q13, q2, logical)

    assert t13.dtype == t2.dtype == torch.float4_e2m1fn_x2
    assert tuple(t13.shape) == (experts, hidden, logical)
    assert tuple(t2.shape) == (experts, logical, hidden // 2)

    def to_f32(a: jax.Array) -> jax.Array:
        return a.astype(jnp.float32)

    widen = pallas.jax_op("test::fp4_widen_f32", to_f32)
    f13, f2 = widen(q13).cpu(), widen(q2).cpu()
    live13 = torch.cat([f13[..., :logical], f13[..., inter : inter + logical]], -1)
    assert torch.count_nonzero(live13) > 0
    assert torch.equal(widen(t13).cpu(), live13)
    assert torch.equal(widen(t2).cpu(), f2[:, :logical])
