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
"""Unit tests for the TPU Inkling model on CPU: registration, the config
hook, checkpoint layout and loading, the NVFP4 / bf16 expert loaders, the
router, and the decoder against transformers' reference (hf_reference.pt)."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.models.inkling.configs import InklingMMConfig
from vllm.platforms import current_platform
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_torchtpu.models.inkling.conv_state as conv_state_mod
import vllm_torchtpu.models.inkling.model as model_mod
from tests.models.inkling import reference_checkpoint as ref
from vllm_torchtpu.layers.adapter.quantization.nvfp4 import (
    VllmNvfp4Config,
    VllmNvfp4MoEMethod,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
    VllmUnquantizedFusedMoEMethod,
)
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.inkling import quant as quant_mod
from vllm_torchtpu.models.inkling.config import TPUInklingConfig

BF16, FP32 = torch.bfloat16, torch.float32
HERE = Path(__file__).parent
RELEASED_CONFIG = json.loads((HERE / "released_config.json").read_text())
RELEASED_TEXT = RELEASED_CONFIG["text_config"]
RELEASED_BF16_EXPERT_LAYERS = (2,)


def test_inkling_is_registered():
    """The checkpoint's arch resolves to the text model with its config hook;
    `model_type: inkling_mm_model` keeps vLLM's config class."""
    register_model_directories()
    entry = ModelRegistry.models["InklingForConditionalGeneration"]
    assert entry.load_model_cls() is model_mod.InklingForConditionalGeneration
    assert MODELS_CONFIG_MAP["InklingForConditionalGeneration"] is TPUInklingConfig
    assert _CONFIG_REGISTRY["inkling_mm_model"] is InklingMMConfig


def test_released_config_parses():
    text = InklingMMConfig(**RELEASED_CONFIG).get_text_config()
    assert (text.vocab_size, text.padded_vocab_size) == (200058, 201024)
    assert (text.intermediate_size, text.dense_intermediate_size) == (3072, 24576)
    assert text.dense_mlp_idx == 2
    assert sorted(set(range(66)) - set(text.local_layer_ids)) == list(range(5, 66, 6))
    assert text.logits_mup_width_multiplier == 24.0


def test_generation_stops_on_the_checkpoint_eos():
    """The checkpoint has no generation_config.json and its tokenizer no EOS:
    vLLM falls back to the config's top-level eos_token_id (a stop token)."""
    from transformers import GenerationConfig

    config = InklingMMConfig(**RELEASED_CONFIG)
    assert GenerationConfig.from_model_config(config).eos_token_id == 200006
    assert getattr(config.get_text_config(), "eos_token_id", None) is None


# --- Config hook -------------------------------------------------------------


def _hook_config(*, tp=16, quantization="modelopt_fp4", **overrides):
    hf_config = InklingMMConfig(**RELEASED_CONFIG)
    values = dict(
        model_config=SimpleNamespace(
            dtype=BF16,
            enable_prompt_embeds=False,
            architecture="InklingForConditionalGeneration",
            quantization=quantization,
            hf_config=hf_config,
            hf_text_config=hf_config.get_text_config(),
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=True, sliding_window=512),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_hook_sets_layer_types_and_turns_off_prefix_caching():
    vllm_config = _hook_config()
    TPUInklingConfig.verify_and_update_config(vllm_config)
    layer_types = vllm_config.model_config.hf_text_config.layer_types
    assert [i for i, t in enumerate(layer_types) if t == "full_attention"] == list(
        range(5, 66, 6)
    )
    assert layer_types.count("sliding_attention") == 55
    assert vllm_config.cache_config.enable_prefix_caching is False
    assert vllm_config.cache_config.sliding_window is None


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"tp": 128}, "tensor_parallel_size"),
        ({"tp": 3}, "tensor_parallel_size"),
        ({"quantization": "fp8"}, "quantization"),
        ({"speculative_config": object()}, "speculative"),
        ({"lora_config": object()}, "LoRA"),
    ],
)
def test_hook_rejects_unsupported_configs(overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        TPUInklingConfig.verify_and_update_config(_hook_config(**overrides))


def test_hook_accepts_tp8():
    """2 sliding KV heads per rank; the global layers repeat their one."""
    TPUInklingConfig.verify_and_update_config(_hook_config(tp=8))


def test_conv_state_shape_at_tp16():
    """One KV head per rank on both kinds: 3 rows of [k 128 | v 128 | attn
    6144 | mlp 6144]."""
    shape = model_mod.InklingForConditionalGeneration.get_mamba_state_shape_from_config(
        _hook_config()
    )
    assert shape == ((3, 2 * 128 + 2 * 6144),)


# --- Checkpoint layout and loading ----------------------------------------------

_SAFETENSORS_DTYPES = {
    BF16: "BF16",
    FP32: "F32",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.int64: "I64",
}


def test_reference_layout_is_the_released_checkpoint():
    """`checkpoint_layout` names exactly the released model.llm.* tensors, with
    their dtypes and shapes, and `hf_quant_config` its model.llm.* exclusions.
    The digests are of the released shard headers and hf_quant_config.json,
    so the loading tests below cover the real checkpoint."""
    layout = ref.checkpoint_layout(RELEASED_TEXT, RELEASED_BF16_EXPERT_LAYERS)
    names = sorted(name for name, *_ in layout)
    lines = sorted(
        f"{name} {_SAFETENSORS_DTYPES[dtype]} {list(shape)}"
        for name, shape, dtype, _ in layout
    )
    assert len(names) == 1886
    assert (
        hashlib.sha256("\n".join(names).encode()).hexdigest()
        == "414d9cfae341af8b3dc7540b1c360eadf94e47d0e09557025cf7f67c8fa3770b"
    )
    assert (
        hashlib.sha256("\n".join(lines).encode()).hexdigest()
        == "5c5e4a458aefe5534e7e62c21f90c9a1aeefb1f127427987e595c7198e63666c"
    )
    exclude = ref.hf_quant_config(RELEASED_TEXT, RELEASED_BF16_EXPERT_LAYERS)
    excluded = sorted(exclude["quantization"]["exclude_modules"])
    assert len(excluded) == 469
    assert (
        hashlib.sha256("\n".join(excluded).encode()).hexdigest()
        == "af05baab80769ef32d8df24e6c9aa53c940c30e88e2283e48bcc767ff9b9a749"
    )


class _KVCacheOwner(nn.Module):
    """Stands in for vLLM's Attention, which needs an attention backend."""

    def __init__(self, *args, prefix: str, **kwargs) -> None:
        super().__init__()
        self.layer_name = prefix
        self.sliding_window = kwargs.get("per_layer_sliding_window")
        self.num_kv_heads = kwargs.get("num_kv_heads")
        self.kv_cache = torch.empty(0)


@pytest.fixture
def build_inkling(monkeypatch, request):
    """Builds InklingForConditionalGeneration on the host (TP 1)."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(model_mod, "Attention", _KVCacheOwner)

    def build(text_config: dict, bf16_expert_layers, *, device="cpu"):
        hf_config = InklingMMConfig(
            architectures=["InklingForConditionalGeneration"],
            text_config=text_config,
        )
        vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vllm_config.model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config.get_text_config(),
            max_model_len=4096,
            dtype=BF16,
            head_dtype=None,
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        quant_config = VllmNvfp4Config.from_config(
            ref.hf_quant_config(text_config, bf16_expert_layers)
        )
        vllm_config.quant_config = quant_config
        for cls in (VllmNvfp4Config, VllmUnquantizedConfig):
            monkeypatch.setattr(cls, "vllm_config", vllm_config, raising=False)
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(BF16),
            torch.device(device),
        ):
            return model_mod.InklingForConditionalGeneration(vllm_config=vllm_config)

    return build


def test_released_checkpoint_loads_into_every_parameter(build_inkling):
    """Every released text tensor loads into the full-size (meta) model, and
    fills it; vision, audio and MTP tensors are skipped."""
    model = build_inkling(RELEASED_TEXT, RELEASED_BF16_EXPERT_LAYERS, device="meta")
    layout = ref.checkpoint_layout(RELEASED_TEXT, RELEASED_BF16_EXPERT_LAYERS)
    tensors = [
        (name, torch.empty(shape, dtype=dtype, device="meta"))
        for name, shape, dtype, _ in layout
    ]
    tensors += [
        ("model.visual.layers.linear_0.weight", torch.empty(1)),
        ("model.audio.encoder.weight", torch.empty(1)),
        ("model.mtp.layers.0.attn.wq_du.weight", torch.empty(1)),
    ]
    loaded = model.load_weights(tensors)
    assert loaded == dict(model.named_parameters()).keys()
    for i, layer in enumerate(model.model.layers):
        is_local = i in RELEASED_TEXT["local_layer_ids"]
        assert layer.attn.attn.sliding_window == (512 if is_local else None)
        # TP 1: the 8 global KV heads repeat to the sliding layers' 16.
        assert layer.attn.attn.num_kv_heads == 16
        assert layer.attn.rel_proj.shape == (16, 512 if is_local else 1024)
        if i < 2:
            assert isinstance(layer.mlp, model_mod.InklingDenseMLP)
            continue
        experts = layer.mlp.experts.routed_experts
        expected = VllmUnquantizedFusedMoEMethod if i == 2 else VllmNvfp4MoEMethod
        assert type(experts.quant_method) is expected
    conv_state = model.model.layers[0].conv_state
    assert conv_state.mamba_type.name == "LINEAR"
    assert conv_state.get_state_shape() == ((3, 2 * 16 * 128 + 2 * 6144),)  # TP 1
    assert conv_state.get_state_dtype() == (BF16,)


def test_unknown_checkpoint_tensor_is_rejected(build_inkling):
    model = build_inkling(ref.TINY_TEXT_CONFIG, ref.BF16_EXPERT_LAYERS, device="meta")
    with pytest.raises(ValueError, match="Unexpected"):
        model.load_weights([("model.llm.layers.0.attn.wx.weight", torch.empty(1))])


@pytest.mark.parametrize(("rank", "first_head"), [(0, 0), (1, 0), (5, 2), (15, 7)])
def test_kv_heads_replicate_past_tp(monkeypatch, rank, first_head):
    """At TP16 each of the 8 global KV heads serves two consecutive ranks."""
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_world_size", lambda: 16)
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_rank", lambda: rank)
    full = torch.arange(8 * 4 * 3, dtype=FP32).reshape(8 * 4, 3)
    param = torch.empty(4, 3)
    model_mod.head_shard_loader(8)(param, full)
    torch.testing.assert_close(param, full[first_head * 4 : (first_head + 1) * 4])
    # 16 sliding KV heads: one per rank.
    full = torch.arange(16 * 4, dtype=FP32).reshape(16 * 4, 1)
    param = torch.empty(4, 1)
    model_mod.head_shard_loader(16)(param, full)
    torch.testing.assert_close(param, full[rank * 4 : rank * 4 + 4])


def test_conv_taps_are_indexed_by_lag():
    """Conv1d's last tap weights the current token; taps[0] must."""
    weight = torch.arange(2 * 4, dtype=BF16).reshape(2, 1, 4)
    taps = torch.empty(4, 2)
    model_mod._load_conv_taps(taps, weight)
    torch.testing.assert_close(taps[0], weight[:, 0, 3].float())
    torch.testing.assert_close(taps[3], weight[:, 0, 0].float())


# --- Router ------------------------------------------------------------------


def test_route_matches_transformers_formula():
    """top-k by sigmoid + bias; softmax of logsigmoid over the k routed and S
    shared logits, times the scale; the bias only chooses."""
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 10, generator=gen) * 3
    bias = torch.randn(8, generator=gen) * 0.5
    weights, ids, shared = model_mod.inkling_route(logits, bias, 2, 8.0 * 0.75, FP32)
    choice = torch.sigmoid(logits[:, :8]) + bias
    expected_ids = choice.topk(2, -1).indices
    torch.testing.assert_close(ids.long(), expected_ids)
    sig = torch.sigmoid(
        torch.cat([logits[:, :8].gather(1, expected_ids), logits[:, 8:]], 1)
    )
    expected = sig / sig.sum(-1, keepdim=True) * 6.0
    torch.testing.assert_close(weights, expected[:, :2])
    torch.testing.assert_close(shared, expected[:, 2:])
    assert ids.dtype == torch.int32


@pytest.mark.parametrize("rank", [0, 7, 8, 15])
def test_shared_expert_columns_at_tp16(monkeypatch, rank):
    """Each rank's slice of the stacked shared intermediate belongs to one
    expert at TP16 (2 x 3072 over 16 ranks)."""
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_rank", lambda: rank)
    local = 2 * 3072 // 16
    cols = torch.arange(rank * local, (rank + 1) * local) // 3072
    assert set(cols.tolist()) == {0 if rank < 8 else 1}


# --- Expert loaders ------------------------------------------------------------


def _expert_layer(*, experts, inter, hidden, ep_rank=0, ep_size=1, tp=(0, 1)):
    """A RoutedExperts stand-in with what the loaders and methods read."""
    layer = RoutedExperts.__new__(RoutedExperts)
    nn.Module.__init__(layer)
    parallel = SimpleNamespace(
        use_ep=ep_size > 1, tp_rank=tp[0], tp_size=tp[1], ep_rank=ep_rank
    )
    layer.moe_config = SimpleNamespace(
        num_local_experts=experts // ep_size,
        intermediate_size_per_partition=inter // tp[1],
        intermediate_size_per_partition_unpadded=inter // tp[1],
        hidden_dim=hidden,
        hidden_dim_unpadded=hidden,
        moe_parallel_config=parallel,
        ep_size=ep_size,
        ep_rank=ep_rank,
        experts_per_token=2,
        has_bias=False,
        is_act_and_mul=True,
    )
    layer.global_num_experts = experts
    layer.activation = "silu"
    return layer


def _create(layer, hidden, nvfp4: bool):
    if nvfp4:
        quant_config = VllmNvfp4Config.from_config(ref.hf_quant_config())
        method = VllmNvfp4MoEMethod(quant_config, layer.moe_config)
    else:
        method = VllmUnquantizedFusedMoEMethod.__new__(VllmUnquantizedFusedMoEMethod)
        method.moe = layer.moe_config
    method.create_weights(
        layer,
        layer.moe_config.num_local_experts,
        hidden,
        layer.moe_config.intermediate_size_per_partition,
        BF16,
    )
    return method


def _load_experts(layer, tensors, prefix):
    loaded = set()
    for name, tensor in tensors.items():
        if name.startswith(prefix):
            key = name[len(prefix) :]
            loaded |= set(quant_mod.load_routed_expert_tensor(layer, key, tensor))
    return loaded


def _decode(layer, w):
    """float64 ``[E, N, K]`` of a loaded expert projection."""
    weight = getattr(layer, f"{w}_weight")
    if weight.dtype != torch.uint8:
        return weight.double()
    scale2 = getattr(layer, f"{w}_weight_scale_2")
    if w == "w13":
        assert torch.equal(scale2[:, 0], scale2[:, 1])
        scale2 = scale2[:, 0]
    return ref.decode_nvfp4(weight, getattr(layer, f"{w}_weight_scale"), scale2)


@pytest.mark.parametrize("nvfp4", [True, False], ids=["nvfp4", "bf16"])
@pytest.mark.parametrize(
    "ep_rank,ep_size,tp", [(0, 1, (0, 1)), (3, 4, (0, 1)), (0, 1, (1, 2))]
)
def test_expert_loaders_keep_this_ranks_experts_as_gate_then_up(
    nvfp4, ep_rank, ep_size, tp
):
    """The rank's experts (EP) and intermediate shard (TP) of the stacked
    tensors, with w13 de-interleaved, against the float64 decode."""
    experts, hidden, inter = 8, 128, 256
    config = {**ref.TINY_TEXT_CONFIG, "intermediate_size": inter}
    tensors = ref.make_checkpoint(config, () if nvfp4 else (2,))
    prefix = "model.llm.layers.2.mlp.experts."
    layer = _expert_layer(
        experts=experts, inter=inter, hidden=hidden, ep_rank=ep_rank,
        ep_size=ep_size, tp=tp,
    )  # fmt: skip
    _create(layer, hidden, nvfp4)
    loaded = _load_experts(layer, tensors, prefix)
    assert loaded == dict(layer.named_parameters()).keys()

    full = ref.dequantized_experts(tensors)
    local = slice(ep_rank * experts // ep_size, (ep_rank + 1) * experts // ep_size)
    shard = slice(tp[0] * inter // tp[1], (tp[0] + 1) * inter // tp[1])
    w13 = full[f"{prefix}w13_weight"].double()[local]
    expected_w13 = torch.cat([w13[:, 0::2][:, shard], w13[:, 1::2][:, shard]], 1)
    expected_w2 = full[f"{prefix}w2_weight"].double()[local][:, :, shard]
    torch.testing.assert_close(_decode(layer, "w13"), expected_w13, rtol=0, atol=0)
    torch.testing.assert_close(_decode(layer, "w2"), expected_w2, rtol=0, atol=0)
    if nvfp4:
        expected_scale = 3.5 / (448.0 * 6.0)
        assert torch.allclose(layer.w13_input_scale, torch.tensor(expected_scale))


def test_bf16_layer_refuses_nvfp4_scales():
    layer = _expert_layer(experts=8, inter=128, hidden=128)
    _create(layer, 128, nvfp4=False)
    with pytest.raises(ValueError, match="bf16"):
        quant_mod.load_routed_expert_tensor(
            layer, "w13_weight.scale", torch.empty(8, 256, 8)
        )


def test_original_shape_is_checked():
    layer = _expert_layer(experts=8, inter=128, hidden=128)
    _create(layer, 128, nvfp4=True)
    assert not quant_mod.load_routed_expert_tensor(
        layer, "w2_weight.original_shape", torch.tensor([8, 128, 128])
    )
    with pytest.raises(ValueError, match="original_shape"):
        quant_mod.load_routed_expert_tensor(
            layer, "w13_weight.original_shape", torch.tensor([8, 128, 128])
        )


def test_experts_excluded_matches_both_name_forms():
    assert quant_mod.experts_excluded(["model.llm.layers.2.mlp.experts"], 2)
    assert quant_mod.experts_excluded(["model.layers.2.mlp.experts"], 2)
    assert not quant_mod.experts_excluded(["model.llm.layers.2.mlp.experts"], 12)
    assert not quant_mod.experts_excluded(["model.llm.layers.12.mlp.experts"], 2)


def _kmajor_dequant(weight_kn: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Kernel layout ``[E, K, N]`` values with ``[E, K/b, 1, N]`` scales ->
    float64 ``[E, N, K]``."""
    block = weight_kn.shape[1] // scale.shape[1]
    values = weight_kn.double() * scale[:, :, 0].double().repeat_interleave(block, 1)
    return values.transpose(1, 2)


def test_nvfp4_experts_reach_the_kernel_scales():
    """vllm_torchtpu's NVFP4 method fuses scale * scale2 into the kernel's
    block scale: with the e2m1 codes it gives the checkpoint's values."""
    hidden, inter = 128, 128
    layer = _expert_layer(experts=8, inter=inter, hidden=hidden)
    method = _create(layer, hidden, nvfp4=True)
    tensors = ref.make_checkpoint()
    prefix = "model.llm.layers.2.mlp.experts."
    _load_experts(layer, tensors, prefix)
    full = ref.dequantized_experts(tensors)
    w13 = full[f"{prefix}w13_weight"].double()
    expected = {
        "w13": torch.cat([w13[:, 0::2], w13[:, 1::2]], 1),
        "w2": full[f"{prefix}w2_weight"].double(),
    }
    codes = {"w13": layer.w13_weight.data.clone(), "w2": layer.w2_weight.data.clone()}
    nvfp4 = "vllm_torchtpu.layers.adapter.quantization.nvfp4"
    with (
        patch(f"{nvfp4}.load_kmajor_fp4", side_effect=lambda t: t),
        patch(f"{nvfp4}.moe_routing.register_experts_start_buffer"),
        patch(f"{nvfp4}.prebuild_fused_moe_kernel") as prebuild,
    ):
        method.process_weights_after_loading(layer)
    assert prebuild.call_args.kwargs["activation"] == "silu"
    lut = torch.tensor(ref.E2M1_VALUES, dtype=torch.float64)
    for name in ("w13", "w2"):
        c = codes[name].long()
        values = torch.stack((lut[c & 0xF], lut[c >> 4]), -1).flatten(-2)  # [E, N, K]
        scale = getattr(layer, f"{name}_weight_scale")  # [E, K/16, 1, N]
        decoded = _kmajor_dequant(values.transpose(1, 2), scale)
        torch.testing.assert_close(decoded, expected[name], rtol=0, atol=0)


# --- Decoder parity against transformers ------------------------------------------


def _dense_attend(self, q, k, v, rel):
    """One causal prompt at positions 0..T-1, as transformers' eager path,
    bf16 roundings included, so the comparison isolates the wiring (the op's
    fp32 numerics are checked in test_ops.py)."""
    num_tokens = q.shape[0]
    group = self.num_heads // k.shape[1]
    k = k.repeat_interleave(group, 1)
    v = v.repeat_interleave(group, 1)
    positions = torch.arange(num_tokens)
    tau = torch.ones(num_tokens)
    if self.log_scaling is not None:
        n_floor, alpha = self.log_scaling
        tau = 1 + alpha * torch.log(((positions + 1) / n_floor).clamp(min=1.0))
    q = (q.float() * tau[:, None, None]).to(q.dtype)
    scores = torch.einsum("thd,shd->hts", q, k) * self.scale
    dist = positions[:, None] - positions[None, :]
    extent = self.rel_proj.shape[1]
    rel_logits = (rel @ self.rel_proj).float()  # bf16 matmul, as transformers
    bias = rel_logits.permute(1, 0, 2).gather(
        -1, dist.clamp(0, extent - 1).expand(self.num_heads, -1, -1)
    )
    bias = (bias.masked_fill((dist < 0) | (dist >= extent), 0.0) * tau[:, None]).to(
        BF16
    )
    allowed = dist >= 0
    if self.window is not None:
        allowed &= dist < self.window
    logits = (scores + bias).masked_fill(~allowed, -torch.inf)
    probs = logits.float().softmax(-1).to(q.dtype)
    return torch.einsum("hts,shd->thd", probs, v)


def _dense_conv(self, x, taps, stream):
    """``x + conv(x)`` of one prompt with no history, in fp32."""
    xf, num_tokens = x.float(), x.shape[0]
    out = xf.clone()
    for lag in range(taps.shape[0]):
        out = out + taps[lag].float() * F.pad(xf, (0, 0, lag, 0))[:num_tokens]
    return out.to(x.dtype)


class _DenseRoutedExperts(nn.Module):
    """The routed experts of a loaded layer, decoded, with the layer's own
    routing function."""

    def __init__(self, layer: RoutedExperts, route) -> None:
        super().__init__()
        self.w13 = _decode(layer, "w13").to(BF16)  # [E, 2I, H], [gate; up]
        self.w2 = _decode(layer, "w2").to(BF16)
        self.route = route

    def forward(self, hidden_states, router_logits):
        x = hidden_states
        weights, ids = self.route(x, router_logits, 2, False)
        out = torch.zeros_like(x, dtype=FP32)
        for slot in range(ids.shape[1]):
            for e in range(self.w13.shape[0]):
                rows = ids[:, slot] == e
                if rows.any():
                    gate, up = (x[rows] @ self.w13[e].t()).chunk(2, -1)
                    y = (F.silu(gate) * up) @ self.w2[e].t()
                    out[rows] += (y * weights[rows, slot, None]).float()
        return out.to(BF16)


class _ForcedRoutes:
    """Wraps ``inkling_route``: records the experts it picks, then weighs the
    ones transformers picked instead. bf16 noise can flip a near-tie, which
    the test checks apart from the wiring. Each MoE layer routes twice (its
    shared weights, then the routed experts)."""

    def __init__(self, route, forced: torch.Tensor) -> None:
        self.route, self.forced, self.calls, self.picked = route, forced, 0, []

    def __call__(self, logits, bias, top_k, scale, out_dtype=BF16):
        _, own_ids, _ = self.route(logits, bias, top_k, scale, out_dtype)
        if self.calls % 2 == 0:
            self.picked.append(own_ids.long().sort(-1).values)
        ids = self.forced[self.calls // 2]
        self.calls += 1
        num_routed = bias.shape[0]
        chosen = torch.cat(
            [logits[:, :num_routed].gather(1, ids), logits[:, num_routed:]], -1
        )
        weights = (torch.softmax(F.logsigmoid(chosen), -1) * scale).to(out_dtype)
        return weights[:, :top_k], ids.to(torch.int32), weights[:, top_k:]


def test_decoder_matches_transformers(build_inkling, monkeypatch):
    """The tiny checkpoint loaded through load_weights reproduces
    transformers' final hidden states and logits (hf_reference.pt, from
    make_hf_reference.py), with dense stand-ins for the TPU attention, conv
    and routed-expert kernels; the router, shared experts, dense MLP, norms
    and head are the served code."""
    reference = torch.load(HERE / "hf_reference.pt")
    tensors = ref.make_checkpoint()
    assert ref.digest(tensors) == reference["checkpoint_digest"]

    model = build_inkling(ref.TINY_TEXT_CONFIG, ref.BF16_EXPERT_LAYERS)
    model.load_weights(tensors.items())
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
    moes = [m for m in model.modules() if isinstance(m, model_mod.InklingMoE)]
    assert len(moes) == 3
    for moe in moes:
        moe.experts = _DenseRoutedExperts(moe.experts.routed_experts, moe._route)
    monkeypatch.setattr(model_mod.InklingAttention, "_attend", _dense_attend)
    monkeypatch.setattr(conv_state_mod.InklingConvState, "conv", _dense_conv)
    routes = _ForcedRoutes(model_mod.inkling_route, reference["routes"])
    monkeypatch.setattr(model_mod, "inkling_route", routes)

    input_ids = reference["input_ids"]
    positions = torch.arange(len(input_ids))
    with torch.no_grad():
        forward = getattr(model.model.forward, "__wrapped__", None)
        hidden = (
            forward(model.model, input_ids, positions)
            if forward is not None
            else model(input_ids, positions)
        )
        logits = model.compute_logits(hidden)
    picked = torch.stack(routes.picked)
    decisive = reference["route_margins"] > 1e-2
    assert decisive.float().mean() > 0.8
    assert torch.equal(picked[decisive], reference["routes"][decisive])
    cos = F.cosine_similarity(hidden.float(), reference["hidden_states"].float(), -1)
    assert cos.min() > 0.9999, cos
    assert logits.shape == reference["logits"].shape
    assert logits.dtype == FP32
    expected_logits = reference["logits"].float()
    assert F.cosine_similarity(logits, expected_logits, dim=-1).min() > 0.9999
    # The head alone: norm(h) / 24 through the bf16 unembedding, padded vocab
    # dropped; transformers rounds its logits to bf16, TPU keeps fp32.
    head_logits = model.compute_logits(reference["hidden_states"])
    torch.testing.assert_close(head_logits, expected_logits, rtol=2**-8, atol=1e-4)
