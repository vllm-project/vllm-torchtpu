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
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEFactory

from vllm_torchtpu.layers.adapter.quantization.mxfp4 import VllmDeepseekV4Mxfp4MoEMethod


def _build_layer_and_method(
    device, intermediate_size=2048, hidden_size=512, num_experts=8
):
    top_k = 2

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

    class _OpenNamespace(SimpleNamespace):
        def __getattr__(self, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return None

    dummy_parallel_config = _OpenNamespace(
        tp_size=1,
        dp_size=1,
        ep_size=1,
        sp_size=1,
        pcp_size=1,
        tensor_parallel_size=1,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        cp_kv_cache_interleave_size=1,
        enable_dbo=False,
        enable_expert_parallel=False,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
        expert_placement_strategy="linear",
        use_ubatching=False,
    )
    dummy_vllm_config = _OpenNamespace(
        model_config=None,
        kernel_config=_OpenNamespace(moe_backend="auto"),
        lora_config=None,
        device_config=_OpenNamespace(device=device),
        parallel_config=dummy_parallel_config,
        compilation_config=_OpenNamespace(
            static_forward_context={},
            static_all_moe_layers=[],
            custom_ops=["all"],
            enabled_custom_ops=set(),
            disabled_custom_ops=set(),
            max_cudagraph_capture_size=0,
        ),
        scheduler_config=_OpenNamespace(
            max_num_batched_tokens=2048,
        ),
        attention_config=_OpenNamespace(hisparse_config=None),
        speculative_config=None,
        kv_transfer_config=None,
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


@pytest.mark.parametrize("device_dequant", ["1", "0"])
@pytest.mark.parametrize("hidden_size", [512, 384])
@pytest.mark.parametrize("fused", [False, True])
def test_chunked_mxfp4_matches_full_shard(
    monkeypatch, fused, hidden_size, device_dequant
):
    """Run the JAX quantizers on CPU in place of the TPU bridge."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.layers.adapter import fused_moe_ep
    from vllm_torchtpu.layers.adapter.quantization import fp8, mxfp4
    from vllm_torchtpu.layers.core.fused_moe_gmm import (
        quantize_to_native_fp4_kmajor,
        unpack_packed_fp4_kmajor,
    )

    layer, method = _build_layer_and_method(
        torch.device("cpu"), intermediate_size=512, hidden_size=hidden_size
    )
    monkeypatch.setenv("VLLM_TPU_MXFP4_DEVICE_DEQUANT", device_dequant)
    monkeypatch.setenv("USE_MOE_FUSED_EP_KERNEL", "1")
    monkeypatch.setenv("MOE_FUSED_EP_ENABLE_W4A8", "1")
    monkeypatch.setattr(
        layer,
        "moe_config",
        SimpleNamespace(
            moe_parallel_config=SimpleNamespace(use_ep=fused), experts_per_token=2
        ),
    )
    admitted = []
    calls = []
    unpacked = 0

    def prebuild(layer, *, weights, **kwargs):
        admitted.append([tuple(w.shape) for w in weights])
        return prebuild

    def to_cpu_tensor(arr):
        return torch.from_numpy(np.asarray(arr).copy())

    def quantize(w, block, pack):
        calls.append((w.shape[0], pack))
        q, s = quantize_to_native_fp4_kmajor(
            jnp.asarray(w.float().numpy()), block, pack
        )
        return to_cpu_tensor(q if pack else q.astype(jnp.float32)), to_cpu_tensor(s)

    def unpack(w):
        nonlocal unpacked
        unpacked += 1
        fp4 = unpack_packed_fp4_kmajor(jnp.asarray(w.numpy()))
        return to_cpu_tensor(fp4.astype(jnp.float32))

    monkeypatch.setattr(fused_moe_ep, "prebuild_fused_moe_ep", prebuild)
    monkeypatch.setattr(mxfp4, "quantize_native_fp4_kmajor", quantize)
    monkeypatch.setattr(fp8, "unpack_packed_fp4_kmajor_torch", unpack)
    monkeypatch.delenv("TPU_MOE_REQUANT_CHUNK_BYTES", raising=False)
    reference, ref_b13, ref_b2, _ = method._prepare_weights(layer, "silu")
    assert calls == [(8, True), (8, True)]
    assert unpacked == (2 if fused else 0)
    calls.clear()
    admitted.clear()
    unpacked = 0

    per_expert = 2 * 512 * hidden_size * torch.float32.itemsize
    monkeypatch.setenv("TPU_MOE_REQUANT_CHUNK_BYTES", str(3 * per_expert))
    actual, b13, b2, op = method._prepare_weights(layer, "silu")
    # w2 is half the size of w13, so the same byte budget fits 6 experts of w2.
    assert calls == [(3, True), (3, True), (2, True), (6, True), (2, True)]
    assert unpacked == (2 if fused else 0)
    assert admitted == (
        [[(8, 512, 512), (8, 512, 256), (8, 1, 1, 1024), (8, 1, 1, 512)]]
        if fused
        else []
    )
    assert (op is not None) == fused
    assert actual[0].shape == (8, 512 if fused else 256, 1024)
    assert actual[1].shape == (8, 512 if fused else 256, 512)
    assert actual[2].shape == (8, 1, 1, 1024)
    assert actual[3].shape == (8, 1, 1, 512)
    assert b13 is not None and b13.shape == (8, 1, 1024)
    assert b2 is not None and b2.shape == (8, 1, 512)
    for got, expected in zip(
        (*actual, b13, b2), (*reference, ref_b13, ref_b2), strict=True
    ):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.tpu_test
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

    @pytest.mark.parametrize("chunked", [False, True])
    def test_mxfp4_moe_forward_tpu(self, device, monkeypatch, chunked):
        """Test direct in-memory weight processing and forward execution."""
        if chunked:
            monkeypatch.setenv("TPU_MOE_REQUANT_CHUNK_BYTES", "1")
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

    def test_chunked_prepare_weights_matches_and_lowers_peak_memory_tpu(
        self, device, monkeypatch
    ):
        """Verify chunked _prepare_weights matches full output with lower peak HBM."""
        import gc

        from vllm_torchtpu.utils import synchronize_tensors

        # 16 x 2048 x 1024: w13 is 256 MiB in float32, above allocator noise.
        layer, method = _build_layer_and_method(
            device, intermediate_size=1024, hidden_size=2048, num_experts=16
        )
        monkeypatch.setenv("VLLM_TPU_MXFP4_DEVICE_DEQUANT", "1")
        monkeypatch.delenv("USE_MOE_FUSED_EP_KERNEL", raising=False)

        def _run(chunk_bytes):
            if chunk_bytes is None:
                monkeypatch.delenv("TPU_MOE_REQUANT_CHUNK_BYTES", raising=False)
            else:
                monkeypatch.setenv("TPU_MOE_REQUANT_CHUNK_BYTES", str(chunk_bytes))
            gc.collect()
            torch.accelerator.synchronize()
            before = torch.accelerator.memory_allocated(device)
            torch.accelerator.reset_peak_memory_stats(device)
            weights, b13, b2, op = method._prepare_weights(layer, "silu")
            assert op is None and b13 is not None and b2 is not None
            synchronize_tensors([*weights, b13, b2])
            torch.accelerator.synchronize()
            peak = torch.accelerator.max_memory_allocated(device) - before
            host = tuple(t.cpu() for t in (*weights, b13, b2))
            del weights, b13, b2
            gc.collect()
            torch.accelerator.synchronize()
            return host, peak

        # Warm up both shapes so one-time compilation does not skew peak stats.
        _run(None)
        _run("1")
        chunked, chunked_peak = _run("1")
        whole, whole_peak = _run(None)

        for got, expected in zip(chunked, whole, strict=True):
            assert torch.equal(got, expected)
        assert chunked_peak < whole_peak, (chunked_peak, whole_peak)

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


@pytest.mark.tpu_test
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
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "experts,w13_blocks,w2_blocks,second_minor",
    [
        (24, 14, 6, True),  # DeepSeek-V4: 7168 / 512 and 3072 / 512
        (16, 32, 8, False),  # Qwen3.8: 8192 / 256 and 2048 / 256
        (12, 14, 8, False),  # 12 experts pad less than 14 blocks
    ],
)
def test_staged_scale_layout_is_the_one_prebuild_reads(
    device, experts, w13_blocks, w2_blocks, second_minor
):
    """The op reads each scale table in the layout torch_tpu stages it in."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep

    layer = torch.nn.Module()
    for name, blocks in (
        ("w13_weight_scale", w13_blocks),
        ("w2_weight_scale", w2_blocks),
    ):
        scale = torch.ones(experts, blocks, 1, 256, device=device)
        setattr(layer, name, torch.nn.Parameter(scale, requires_grad=False))
    predicted = [
        fused_moe_ep._scales_expert_second_minor(layer.w13_weight_scale),
        fused_moe_ep._scales_expert_second_minor(layer.w2_weight_scale),
    ]
    fused_moe_ep.register_fused_scale_buffers(layer)
    staged = [
        fused_moe_ep._staged_scale_layout(layer._tpu_fused_w13_scale),
        fused_moe_ep._staged_scale_layout(layer._tpu_fused_w2_scale),
    ]
    assert predicted == [second_minor] * 2
    assert staged == [[2, 0, 1] if second_minor else [2, 1, 0]] * 2
