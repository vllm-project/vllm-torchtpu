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
"""`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4` on the FP8 / on-load MoE method.

Routed experts are requantized at load to native FP4 (E2M1) with fp32
per-channel or K-block scales and run by gmm_v2 as W4A16. The CPU tests stub
the JAX quantizer (a TPU custom op) and check the layout handed to it and the
runtime parameters installed on the layer; the TPU test runs the real
quantizer and GMM kernel.
"""

import pytest
import torch

from vllm_torchtpu.layers.adapter.quantization import fp4_moe_requant as fp4_mod
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8Config,
    _get_moe_quant_config,
    _process_fp8_moe_weights,
)

FP4 = fp4_mod.FP4_TORCH_DTYPE


def _fake_fp4_quantizer(calls):
    """Stands in for `quantize_nmajor_to_packed_fp4_kmajor_torch`: records its
    input and returns tensors of the layout the real op produces."""

    def quantize(w, block):
        calls.append((tuple(w.shape), w.dtype, block, w.is_contiguous()))
        e, n, k = w.shape
        weight = torch.zeros((e, k // 2, n), dtype=torch.uint8)
        scale = torch.ones((e, k // block, 1, n), dtype=torch.float32)
        return weight, scale

    return quantize


def _fake_unpack(unpacked):
    """Stands in for `unpack_packed_fp4_kmajor_torch` (a TPU op): records its
    input and returns the `float4_e2m1fn_x2` layout the real op produces."""

    def unpack(w_u8):
        unpacked.append((tuple(w_u8.shape), w_u8.dtype))
        e, half_k, n = w_u8.shape
        return torch.empty((e, 2 * half_k, n // 2), dtype=FP4)

    return unpack


def _stub_fp4_ops(monkeypatch, calls=None, unpacked=None):
    monkeypatch.setattr(
        fp4_mod,
        "quantize_nmajor_to_packed_fp4_kmajor_torch",
        _fake_fp4_quantizer([] if calls is None else calls),
    )
    monkeypatch.setattr(
        fp8_mod,
        "unpack_packed_fp4_kmajor_torch",
        _fake_unpack([] if unpacked is None else unpacked),
    )


def _stub_moe_kernel_setup(monkeypatch):
    """Stub routing/kernel setup; fail if the fused EP kernel is armed."""
    from vllm_torchtpu.layers.adapter import fused_moe_ep

    def no_fused_ep(*args, **kwargs):
        raise AssertionError("FP4 layers on this path must not arm fused EP")

    monkeypatch.setattr(
        fp8_mod.moe_routing, "register_experts_start_buffer", lambda *a, **k: None
    )
    monkeypatch.setattr(fp8_mod, "prebuild_fused_moe_kernel", lambda **kwargs: None)
    monkeypatch.setattr(fused_moe_ep, "prebuild_fused_moe_ep", no_fused_ep)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "value", ["fp4", "float4_e2m1fn", "FP4", "float4", "mxfp4", "nvfp4"]
)
@pytest.mark.parametrize("block", [None, 256])
def test_moe_requant_config_accepts_fp4(monkeypatch, value, block):
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", value)
    if block is None:
        monkeypatch.delenv("MOE_REQUANTIZE_BLOCK_SIZE", raising=False)
    else:
        monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", str(block))

    assert _get_moe_quant_config("[test]") == ("float4_e2m1fn", FP4, block)


@pytest.mark.cpu_test
def test_moe_requant_config_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "FLOAT8_E4M3FN")
    monkeypatch.delenv("MOE_REQUANTIZE_BLOCK_SIZE", raising=False)

    assert _get_moe_quant_config("[test]") == (
        "float8_e4m3fn",
        torch.float8_e4m3fn,
        None,
    )


@pytest.mark.cpu_test
def test_moe_requant_config_rejects_unknown_dtype(monkeypatch):
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "int4")
    with pytest.raises(ValueError, match="Supported values: .*fp4"):
        _get_moe_quant_config("[test]")


@pytest.mark.cpu_test
@pytest.mark.parametrize("block", [None, 128])
def test_fp4_online_experts_kmajor_layout(make_fp8_experts, monkeypatch, block):
    """BF16 experts quantized on load land as native fp4 K-major + fp32 scales."""
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    if block is None:
        monkeypatch.delenv("MOE_REQUANTIZE_BLOCK_SIZE", raising=False)
    else:
        monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", str(block))
    calls, unpacked = [], []
    _stub_fp4_ops(monkeypatch, calls, unpacked)
    _stub_moe_kernel_setup(monkeypatch)

    # 2 experts, hidden 256, intermediate 256 (tp_size=1).
    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=False), 256, tp_size=1, tp_rank=0
    )
    layer.quant_method.process_weights_after_loading(layer)

    e, hidden, inter = 2, 256, 256
    k13, k2 = hidden, inter
    b13 = k13 if block is None else block
    b2 = k2 if block is None else block
    # The quantizer is handed the padded float32 weight as is ([E, N, K], no
    # K-major copy) and returns it packed K-major; one chunk is still unpacked
    # once.
    assert calls == [
        ((e, 2 * inter, k13), torch.float32, b13, True),
        ((e, hidden, k2), torch.float32, b2, True),
    ]
    assert unpacked == [
        ((e, k13 // 2, 2 * inter), torch.uint8),
        ((e, k2 // 2, hidden), torch.uint8),
    ]
    assert layer.w13_weight.dtype == FP4 and layer.w2_weight.dtype == FP4
    # float4_e2m1fn_x2 halves the last (N) axis; K stays logical for gmm_v2.
    assert tuple(layer.w13_weight.shape) == (e, k13, inter)
    assert tuple(layer.w2_weight.shape) == (e, k2, hidden // 2)
    assert tuple(layer.w13_weight_scale_inv.shape) == (e, k13 // b13, 1, 2 * inter)
    assert tuple(layer.w2_weight_scale_inv.shape) == (e, k2 // b2, 1, hidden)
    assert layer.w13_weight_scale_inv.dtype == torch.float32
    assert not layer.quant_method._use_adaptive_fused_moe


@pytest.mark.cpu_test
def test_fp4_online_experts_refuse_adaptive_fused_moe(make_fp8_experts, monkeypatch):
    """The adaptive fused MoE kernel never falls back to GMM and does not serve
    FP4 on this path, so loading fails instead of silently running GMM, and
    before any expert is requantized."""
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "adaptive")
    calls = []
    _stub_fp4_ops(monkeypatch, calls)
    _stub_moe_kernel_setup(monkeypatch)

    def no_adaptive(*args, **kwargs):
        raise AssertionError("FP4 layers on this path must not arm adaptive MoE")

    monkeypatch.setattr(
        fp8_mod.adaptive_moe, "prebuild_adaptive_fused_moe", no_adaptive
    )

    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=False), 256, tp_size=1, tp_rank=0
    )
    w13_before = layer.w13_weight
    with pytest.raises(ValueError, match="MOE_FUSED_EP_KERNEL_IMPL=adaptive"):
        layer.quant_method.process_weights_after_loading(layer)
    # Refused before requantization and weight install.
    assert calls == []
    assert layer.w13_weight is w13_before and layer.w13_weight.dtype != FP4


@pytest.mark.cpu_test
def test_fp4_online_experts_arm_routing_moe(make_fp8_experts, monkeypatch):
    """TPU_USE_ROUTING_MOE serves FP4 experts: they are requantized to the
    GMM layout as usual, and routing_moe is prebuilt on exactly those
    parameters (no copy or relayout, so Raiden's bound buffers stay put)."""
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", "128")
    monkeypatch.setenv("TPU_USE_ROUTING_MOE", "1")
    monkeypatch.delenv("MOE_FUSED_EP_KERNEL_IMPL", raising=False)
    monkeypatch.delenv("USE_MOE_FUSED_EP_KERNEL", raising=False)
    calls = []
    _stub_fp4_ops(monkeypatch, calls)
    _stub_moe_kernel_setup(monkeypatch)
    from vllm_torchtpu.layers.adapter import routing_moe

    seen = []

    def fake_prebuild(layer, activation):
        seen.append(
            (
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight_scale_inv,
                activation,
            )
        )
        return "op"

    monkeypatch.setattr(routing_moe, "prebuild_routing_moe", fake_prebuild)

    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=False), 256, tp_size=1, tp_rank=0
    )
    layer.quant_method.process_weights_after_loading(layer)
    assert len(calls) == 2  # w13 and w2 requantized to FP4
    assert layer.w13_weight.dtype == FP4 and layer.w2_weight.dtype == FP4
    (got,) = seen
    assert got[0] is layer.w13_weight and got[1] is layer.w2_weight
    assert got[2] is layer.w13_weight_scale_inv
    assert got[3] is layer.w2_weight_scale_inv
    assert getattr(layer.quant_method, routing_moe.ROUTING_MOE_OP_ATTR) == "op"
    assert routing_moe.routing_moe_supported(layer.quant_method)


@pytest.mark.cpu_test
def test_fp4_online_experts_stay_on_gmm_without_routing_moe(
    make_fp8_experts, monkeypatch
):
    """Without TPU_USE_ROUTING_MOE, FP4 layers are not armed for routing_moe."""
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    monkeypatch.delenv("TPU_USE_ROUTING_MOE", raising=False)
    monkeypatch.delenv("MOE_FUSED_EP_KERNEL_IMPL", raising=False)
    _stub_fp4_ops(monkeypatch)
    _stub_moe_kernel_setup(monkeypatch)
    from vllm_torchtpu.layers.adapter import routing_moe

    def no_routing_moe(*args, **kwargs):
        raise AssertionError("routing_moe must not be prebuilt when unset")

    monkeypatch.setattr(routing_moe, "prebuild_routing_moe", no_routing_moe)
    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=False), 256, tp_size=1, tp_rank=0
    )
    layer.quant_method.process_weights_after_loading(layer)
    assert not routing_moe.routing_moe_supported(layer.quant_method)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("env", "value"),
    [("USE_MOE_FUSED_EP_KERNEL", "1"), ("MOE_FUSED_EP_KERNEL_IMPL", "v2")],
)
def test_fp4_online_experts_refuse_fused_ep(make_fp8_experts, monkeypatch, env, value):
    """The fused EP kernel does not serve FP4 layers on this path: loading
    fails instead of silently running GMM, and before any requant."""
    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    monkeypatch.delenv("USE_MOE_FUSED_EP_KERNEL", raising=False)
    monkeypatch.delenv("MOE_FUSED_EP_KERNEL_IMPL", raising=False)
    monkeypatch.delenv("TPU_USE_ROUTING_MOE", raising=False)
    monkeypatch.setenv(env, value)
    calls = []
    _stub_fp4_ops(monkeypatch, calls)
    _stub_moe_kernel_setup(monkeypatch)

    layer = make_fp8_experts(
        VllmFp8Config(is_checkpoint_fp8_serialized=False), 256, tp_size=1, tp_rank=0
    )
    w13_before = layer.w13_weight
    with pytest.raises(ValueError, match="unset USE_MOE_FUSED_EP_KERNEL"):
        layer.quant_method.process_weights_after_loading(layer)
    assert calls == []
    assert layer.w13_weight is w13_before and layer.w13_weight.dtype != FP4


class _FakeMoEConfig:
    """The `moe_config` attributes `_process_fp8_moe_weights` reads."""

    def __init__(self, intermediate):
        self.intermediate_size_per_partition = intermediate
        self.intermediate_size_per_partition_unpadded = intermediate
        self.has_bias = False


@pytest.mark.cpu_test
def test_fp8_checkpoint_requantizes_to_fp4(monkeypatch):
    """Block-FP8 checkpoint experts dequantize, then requantize to fp4."""
    from types import SimpleNamespace

    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    monkeypatch.delenv("MOE_REQUANTIZE_BLOCK_SIZE", raising=False)
    calls = []
    _stub_fp4_ops(monkeypatch, calls)

    e, inter, hidden, b = 2, 128, 384, 128
    gen = torch.Generator().manual_seed(0)

    def param(t):
        return torch.nn.Parameter(t, requires_grad=False)

    layer = SimpleNamespace(
        w13_weight=param(
            torch.randn(e, 2 * inter, hidden, generator=gen).to(torch.float8_e4m3fn)
        ),
        w2_weight=param(
            torch.randn(e, hidden, inter, generator=gen).to(torch.float8_e4m3fn)
        ),
        w13_weight_scale_inv=param(
            torch.rand(e, 2 * inter // b, hidden // b, generator=gen) + 0.5
        ),
        w2_weight_scale_inv=param(
            torch.rand(e, hidden // b, inter // b, generator=gen) + 0.5
        ),
        moe_config=_FakeMoEConfig(inter),
    )

    w13, w13_s, w2, w2_s, name, block = _process_fp8_moe_weights(
        layer, weight_block_size=(b, b), activation="silu"
    )

    assert (name, block) == ("float4_e2m1fn", None)
    assert calls == [
        ((e, 2 * inter, hidden), torch.float32, hidden, True),
        ((e, hidden, inter), torch.float32, inter, True),
    ]
    assert w13.dtype == FP4 and w2.dtype == FP4
    assert tuple(w13.shape) == (e, hidden, inter)
    assert tuple(w2.shape) == (e, inter, hidden // 2)
    assert tuple(w13_s.shape) == (e, 1, 1, 2 * inter)
    assert tuple(w2_s.shape) == (e, 1, 1, hidden)


@pytest.mark.cpu_test
@pytest.mark.parametrize("chunked", [False, True])
def test_fp4_requant_joins_packed_chunks(monkeypatch, chunked):
    """Every chunk is quantized packed and the joined uint8 weight is unpacked
    once, with one chunk or several: torch_tpu has no concatenation for
    `float4_e2m1fn_x2`, and one program builds the runtime weight either way."""
    from types import SimpleNamespace

    monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
    monkeypatch.delenv("MOE_REQUANTIZE_BLOCK_SIZE", raising=False)
    calls, unpacked = [], []
    _stub_fp4_ops(monkeypatch, calls, unpacked)
    e, inter, hidden = 6, 128, 256
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(
            torch.zeros(e, 2 * inter, hidden, dtype=torch.bfloat16),
            requires_grad=False,
        ),
        w2_weight=torch.nn.Parameter(
            torch.zeros(e, hidden, inter, dtype=torch.bfloat16), requires_grad=False
        ),
    )
    if chunked:
        # Two experts of w13 per chunk: 3 chunks for w13 and 2 for w2.
        monkeypatch.setenv(
            "TPU_MOE_REQUANT_CHUNK_BYTES", str(2 * 2 * inter * hidden * 4)
        )
    else:
        monkeypatch.delenv("TPU_MOE_REQUANT_CHUNK_BYTES", raising=False)

    w13, w13_s, w2, w2_s, name, _ = fp8_mod._quantize_bf16_moe_weights(
        layer, activation="silu"
    )

    assert name == "float4_e2m1fn"
    assert all(contiguous for *_, contiguous in calls)
    assert len(calls) == (5 if chunked else 2)
    assert unpacked == [
        ((e, hidden // 2, 2 * inter), torch.uint8),
        ((e, inter // 2, hidden), torch.uint8),
    ]
    assert w13.dtype == FP4 and tuple(w13.shape) == (e, hidden, inter)
    assert w2.dtype == FP4 and tuple(w2.shape) == (e, inter, hidden // 2)
    assert tuple(w13_s.shape) == (e, 1, 1, 2 * inter)
    assert tuple(w2_s.shape) == (e, 1, 1, hidden)


@pytest.mark.cpu_test
def test_fp4_requant_rejects_indivisible_block(monkeypatch):
    _stub_fp4_ops(monkeypatch)
    w = torch.zeros(1, 256, 384)
    with pytest.raises(ValueError, match="not divisible by block_size=256"):
        fp8_mod._quantize_and_format_single_moe_weight(
            w, name="w2", quant_dtype=FP4, block_size=256
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("name", "shape"),
    [
        # w13 [E, 2I, H]: an odd hidden size is the contracting dim.
        ("w13", (1, 256, 383)),
        # w2 [E, H, I]: an odd hidden size is the output dim.
        ("w2", (1, 383, 256)),
    ],
)
def test_fp4_requant_rejects_odd_dims(monkeypatch, name, shape):
    """Two fp4 values share a byte, so per-channel FP4 needs even dims."""
    _stub_fp4_ops(monkeypatch)
    with pytest.raises(ValueError, match="needs even"):
        fp8_mod._quantize_and_format_single_moe_weight(
            torch.zeros(shape), name=name, quant_dtype=FP4, block_size=None
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("block", "scales"), [(None, "per-channel"), (256, "block-256")]
)
def test_fp4_gmm_log_names_scales(monkeypatch, block, scales):
    from unittest.mock import MagicMock

    logger = MagicMock()
    monkeypatch.setattr(fp4_mod, "logger", logger)

    fp4_mod.log_fp4_gmm(block)

    assert logger.info_once.call_args.args[1] == scales


@pytest.mark.tpu_test
@pytest.mark.parametrize("block", [None, 128, 256])
@pytest.mark.parametrize("chunked", [False, True])
def test_fp4_requant_gmm_matches_dequantized_reference(
    device, monkeypatch, block, chunked
):
    """Real quantizer + gmm_v2 W4A16 against bf16 GMM on dequantized weights.

    `chunked` goes through the load path (`_quantize_bf16_moe_weights` ->
    `_requantize_expert_chunks`) with `TPU_MOE_REQUANT_CHUNK_BYTES` below one
    expert, so every expert is its own chunk and the packed chunks are joined
    and unpacked on the device.
    """
    from types import SimpleNamespace

    from vllm_torchtpu.layers.adapter.fused_moe import (
        fused_moe_gmm,
        unpack_packed_fp4_kmajor_torch,
    )
    from vllm_torchtpu.layers.core.quantization import (
        fp4_indices_to_float,
        quantize_tensor_to_fp4,
    )

    e, inter, hidden, tokens, topk = 4, 256, 512, 16, 2
    gen = torch.Generator().manual_seed(0)
    # float32 weights on both paths: the load path only upcasts them, and
    # random float32 values keep exact rounding ties (which the CPU reference
    # and the TPU cast may break differently) out of the comparison.
    w13 = torch.randn(e, 2 * inter, hidden, generator=gen) / hidden**0.5
    w2 = torch.randn(e, hidden, inter, generator=gen) / inter**0.5
    x = torch.randn(tokens, hidden, generator=gen).to(torch.bfloat16)
    topk_ids = torch.randint(0, e, (tokens, topk), generator=gen, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1)

    def reference_kmajor(w):
        # Same absmax/6 recipe on CPU, round-to-nearest onto the E2M1 grid.
        k = w.shape[-1]
        idx, scale = quantize_tensor_to_fp4(w, axis=-1, block_size=block or k)
        deq = fp4_indices_to_float(idx).reshape(*w.shape[:-1], -1, block or k)
        deq = (deq * scale.unsqueeze(-1)).reshape(w.shape)
        return deq.transpose(1, 2).contiguous().to(torch.bfloat16)

    if chunked:
        monkeypatch.setenv("MOE_REQUANTIZE_WEIGHT_DTYPE", "fp4")
        if block is None:
            monkeypatch.delenv("MOE_REQUANTIZE_BLOCK_SIZE", raising=False)
        else:
            monkeypatch.setenv("MOE_REQUANTIZE_BLOCK_SIZE", str(block))
        monkeypatch.setenv("TPU_MOE_REQUANT_CHUNK_BYTES", "1")
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13.to(device), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2.to(device), requires_grad=False),
        )
        w13_q, w13_s, w2_q, w2_s, name, _ = fp8_mod._quantize_bf16_moe_weights(
            layer, activation="silu"
        )
        assert name == "float4_e2m1fn"
    else:
        # The formatter returns packed uint8; the load path unpacks it once.
        w13_q, w13_s = fp8_mod._quantize_and_format_single_moe_weight(
            w13.to(device), name="w13", quant_dtype=FP4, block_size=block
        )
        w2_q, w2_s = fp8_mod._quantize_and_format_single_moe_weight(
            w2.to(device), name="w2", quant_dtype=FP4, block_size=block
        )
        assert w13_q.dtype == torch.uint8 and w2_q.dtype == torch.uint8
        w13_q = unpack_packed_fp4_kmajor_torch(w13_q)
        w2_q = unpack_packed_fp4_kmajor_torch(w2_q)
    assert w13_q.dtype == FP4 and w2_q.dtype == FP4

    common = dict(
        hidden_states=x.to(device),
        w1_bias=None,
        w2_bias=None,
        topk_weights=topk_weights.to(device),
        topk_ids=topk_ids.to(device),
        experts_start=None,
        topk=topk,
        activation="silu",
    )
    actual = fused_moe_gmm(
        w1=w13_q, w2=w2_q, w1_scale=w13_s, w2_scale=w2_s, **common
    ).cpu()
    expected = fused_moe_gmm(
        w1=reference_kmajor(w13).to(device),
        w2=reference_kmajor(w2).to(device),
        w1_scale=None,
        w2_scale=None,
        **common,
    ).cpu()

    torch.testing.assert_close(actual.float(), expected.float(), atol=3e-2, rtol=3e-2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("block", [None, 32, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp4_nmajor_quantize_matches_kmajor_bytes(device, block, dtype):
    """Quantizing N-major and transposing the packed bytes gives the bytes and
    scales of transposing the float weight and quantizing K-major."""
    from vllm_torchtpu.layers.adapter.fused_moe import (
        quantize_native_fp4_kmajor,
        quantize_nmajor_to_packed_fp4_kmajor_torch,
    )

    e, n, k = 3, 384, 512
    gen = torch.Generator().manual_seed(1)
    w = torch.randn(e, n, k, generator=gen) * torch.rand(e, n, 1, generator=gen)
    w[0, 5] = 0.0  # an all-zero output channel (zero scale)
    w[1, 7, :64] = 3.0  # repeated values and exact ties after scaling
    w = w.to(dtype).to(device)
    b = k if block is None else block

    q_ref, s_ref = quantize_native_fp4_kmajor(
        w.transpose(1, 2).contiguous(), block=b, pack=True
    )
    q_new, s_new = quantize_nmajor_to_packed_fp4_kmajor_torch(w, block=b)

    assert q_new.dtype == torch.uint8 and tuple(q_new.shape) == (e, k // 2, n)
    assert tuple(s_new.shape) == (e, k // b, 1, n) and s_new.dtype == torch.float32
    assert torch.equal(q_new.cpu(), q_ref.cpu())
    assert torch.equal(s_new.cpu().view(torch.int32), s_ref.cpu().view(torch.int32))
