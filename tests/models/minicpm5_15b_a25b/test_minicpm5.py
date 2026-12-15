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
"""CPU tests for the TPU MiniCPM5 MoE model (models/minicpm5_15b_a25b).

Covers registration, the config and its checks, checkpoint loading and TP
sharding, and the attention and router numerics against float64 references
written from transformers' modular_minicpm5_moe.py (v5.25.0).
"""

import hashlib
from types import SimpleNamespace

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
from vllm.distributed import parallel_state
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_torchtpu.models.minicpm5_15b_a25b.model as mc5_model
from vllm_torchtpu.layers.adapter.moe_routing import select_experts
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.minicpm5_15b_a25b.config import (
    ARCHITECTURES,
    TPUMiniCPM5Config,
)
from vllm_torchtpu.models.minicpm5_15b_a25b.hf_config import (
    MiniCPM5MoeConfig,
    register_minicpm5_config,
)

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64

# config.json of openbmb/MiniCPM5-15B-A2.5B (rev 7fb38b9e).
RELEASED_CONFIG = {
    "architectures": ["MiniCPM5MoEForCausalLM"],
    "bos_token_id": 0,
    "eos_token_id": [1, 130073],
    "pad_token_id": 1,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "max_position_embeddings": 524288,
    "model_type": "minicpm5_moe",
    "num_attention_heads": 32,
    "num_hidden_layers": 28,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 5000000,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 130560,
    "head_dim": 128,
    "moe_intermediate_size": 512,
    "n_routed_experts": 160,
    "n_shared_experts": 1,
    "num_experts_per_tok": 16,
    "first_k_dense_replace": 1,
    "routed_scaling_factor": 3.66,
    "use_gated_attention": True,
}
# Two layers (one dense, one MoE), small enough to build and load on the host.
TINY_CONFIG = dict(
    vocab_size=256, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
    num_hidden_layers=2, num_attention_heads=16, num_key_value_heads=2, head_dim=16,
    n_routed_experts=16, num_experts_per_tok=4, max_position_embeddings=4096,
)  # fmt: skip


def _released() -> MiniCPM5MoeConfig:
    return MiniCPM5MoeConfig(**RELEASED_CONFIG)


def test_minicpm5_resolves_to_this_package():
    register_model_directories()
    for architecture in ARCHITECTURES:
        model_cls = ModelRegistry.models[architecture].load_model_cls()
        assert model_cls is mc5_model.MiniCPM5MoEForCausalLM
        assert MODELS_CONFIG_MAP[architecture] is TPUMiniCPM5Config


def test_released_config_reads_reference_semantics():
    from transformers import AutoConfig

    from vllm_torchtpu.models.vllm import register_models

    register_models()
    assert register_minicpm5_config()
    config = AutoConfig.for_model(**RELEASED_CONFIG)
    assert isinstance(config, MiniCPM5MoeConfig)
    # transformers' defaults for the fields the release leaves out.
    assert (config.n_group, config.topk_group, config.norm_topk_prob) == (1, 1, True)
    assert config.attention_bias is False
    assert config.rope_parameters["rope_type"] == "default"
    assert config.rope_parameters["rope_theta"] == 5000000


def _config_for_checks(**overrides):
    parallel = dict(tensor_parallel_size=8, pipeline_parallel_size=1, enable_eplb=False)
    parallel.update({k: overrides.pop(k) for k in list(overrides) if k in parallel})
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=MiniCPM5MoeConfig(**{**RELEASED_CONFIG, **overrides})
        ),
        parallel_config=SimpleNamespace(**parallel),
    )


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_config_accepts_released_model(tp):
    TPUMiniCPM5Config.verify_and_update_config(
        _config_for_checks(tensor_parallel_size=tp)
    )


REJECTED_CONFIGS = {  # id: (overrides, error match)
    "ungated": ({"use_gated_attention": False}, "use_gated_attention=True"),
    "gelu": ({"hidden_act": "gelu"}, "hidden_act='silu'"),
    "groups": ({"n_group": 8, "topk_group": 4}, "one expert group"),
    "tied": ({"tie_word_embeddings": True}, "tie_word_embeddings=False"),
    "unshared": ({"n_shared_experts": 0}, "n_shared_experts=0"),
    "pp": ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size 1"),
    "eplb": ({"enable_eplb": True}, "--enable-eplb"),
    "tp3": ({"tensor_parallel_size": 3}, "got 3"),
    "tp64": ({"tensor_parallel_size": 64}, "got 64"),
}


@pytest.mark.parametrize(
    "overrides,match", REJECTED_CONFIGS.values(), ids=REJECTED_CONFIGS.keys()
)
def test_config_rejects_unsupported(overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        TPUMiniCPM5Config.verify_and_update_config(_config_for_checks(**overrides))


def _checkpoint_tensors(config: MiniCPM5MoeConfig):
    """Yields (name, shape, dtype) of every tensor of a MiniCPM5 MoE checkpoint."""
    hidden, head_dim = config.hidden_size, config.head_dim
    q_size = config.num_attention_heads * head_dim
    kv_size = config.num_key_value_heads * head_dim

    def mlp(prefix, size):
        yield f"{prefix}.gate_proj.weight", (size, hidden), BF16
        yield f"{prefix}.up_proj.weight", (size, hidden), BF16
        yield f"{prefix}.down_proj.weight", (hidden, size), BF16

    yield "model.embed_tokens.weight", (config.vocab_size, hidden), BF16
    yield "model.norm.weight", (hidden,), BF16
    yield "lm_head.weight", (config.vocab_size, hidden), BF16
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        yield f"{prefix}.input_layernorm.weight", (hidden,), BF16
        yield f"{prefix}.post_attention_layernorm.weight", (hidden,), BF16
        yield f"{prefix}.self_attn.q_proj.weight", (2 * q_size, hidden), BF16
        yield f"{prefix}.self_attn.k_proj.weight", (kv_size, hidden), BF16
        yield f"{prefix}.self_attn.v_proj.weight", (kv_size, hidden), BF16
        yield f"{prefix}.self_attn.o_proj.weight", (hidden, q_size), BF16
        if layer < config.first_k_dense_replace:
            yield from mlp(f"{prefix}.mlp", config.intermediate_size)
            continue
        experts = config.n_routed_experts
        yield f"{prefix}.mlp.gate.weight", (experts, hidden), BF16
        yield f"{prefix}.mlp.gate.e_score_correction_bias", (experts,), FP32
        yield from mlp(f"{prefix}.mlp.shared_experts", config.moe_intermediate_size)
        for expert in range(experts):
            yield from mlp(
                f"{prefix}.mlp.experts.{expert}", config.moe_intermediate_size
            )


def test_checkpoint_tensors_match_released_index():
    """The digest is sha256 of the sorted weight_map keys of the release's
    model.safetensors.index.json (rev 7fb38b9e)."""
    names = sorted(name for name, _, _ in _checkpoint_tensors(_released()))
    assert len(names) == 13269
    assert (
        hashlib.sha256("\n".join(names).encode()).hexdigest()
        == "f769ebdee1f9992935efc1ce5a746dac4df3bf02bbf26e743ac44e6e2d501c4e"
    )


class _StubAttention(nn.Module):
    """Causal GQA over one prefill sequence, in place of the paged backend."""

    def __init__(self, num_heads, head_dim, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.scale, self.num_kv_heads = scale, num_kv_heads

    def forward(self, q, k, v):
        tokens = q.shape[0]
        q = q.view(tokens, self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(tokens, self.num_kv_heads, self.head_dim).transpose(0, 1)
        v = v.view(tokens, self.num_kv_heads, self.head_dim).transpose(0, 1)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, scale=self.scale, enable_gqa=True
        )
        return out.transpose(0, 1).reshape(tokens, -1)


@pytest.fixture
def build(monkeypatch, request):
    """Builds a model piece on the host at TP rank/size `tp`."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")

    def build(factory, config, *, dtype=BF16, device="cpu", tp=(0, 1)):
        rank, size = tp
        monkeypatch.setattr(
            parallel_state, "_TP", SimpleNamespace(rank_in_group=rank, world_size=size)
        )
        vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        vllm_config.model_config = SimpleNamespace(
            hf_config=config, max_model_len=4096, dtype=dtype, head_dtype=None
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(dtype),
            torch.device(device),
        ):
            return factory(vllm_config), vllm_config

    return build


def test_released_checkpoint_loads_into_every_parameter(build, monkeypatch):
    monkeypatch.setattr(mc5_model, "Attention", lambda *a, **k: nn.Identity())
    config = _released()
    model, vllm_config = build(
        lambda c: mc5_model.MiniCPM5MoEForCausalLM(vllm_config=c), config, device="meta"
    )
    tensors = (
        (name, torch.zeros(shape, dtype=dtype, device="meta"))
        for name, shape, dtype in _checkpoint_tensors(config)
    )
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(tensors)
    assert loaded == {name for name, _ in model.named_parameters()}
    gates = [m.gate for m in model.modules() if isinstance(m, mc5_model.MiniCPM5MoE)]
    assert len(gates) == config.num_hidden_layers - config.first_k_dense_replace
    for gate in gates:
        assert isinstance(gate, GateLinear)
        assert gate.weight.dtype == FP32
        assert gate.e_score_correction_bias.dtype == FP32


def _rope_ref(x, positions, theta):
    """HF rotate_half RoPE over the full head_dim, float64."""
    dim = x.shape[-1]
    inv_freq = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=FP64) / dim)
    freqs = positions.to(FP64)[:, None] * inv_freq[None]
    emb = torch.cat([freqs, freqs], -1)[:, None]
    half = dim // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * emb.cos() + rotated * emb.sin()


def _attention_ref(x, q_gate_w, k_w, v_w, o_w, positions, config):
    """MiniCPM5MoeAttention.forward of transformers, float64, one sequence."""
    tokens, heads, kv_heads = (
        x.shape[0],
        config.num_attention_heads,
        config.num_key_value_heads,
    )
    head_dim = config.head_dim
    q, gate = (x @ q_gate_w.T).view(tokens, heads, 2 * head_dim).chunk(2, -1)
    k = (x @ k_w.T).view(tokens, kv_heads, head_dim)
    v = (x @ v_w.T).view(tokens, kv_heads, head_dim)
    theta = config.rope_parameters["rope_theta"]
    q, k = _rope_ref(q, positions, theta), _rope_ref(k, positions, theta)
    k = k.repeat_interleave(heads // kv_heads, 1)
    v = v.repeat_interleave(heads // kv_heads, 1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * head_dim**-0.5
    mask = torch.ones(tokens, tokens, dtype=torch.bool).tril()
    probs = scores.masked_fill(~mask, float("-inf")).softmax(-1)
    out = torch.einsum("hqk,khd->qhd", probs, v).reshape(tokens, -1)
    return (out * gate.reshape(tokens, -1).sigmoid()) @ o_w.T


@torch.no_grad()
@pytest.mark.parametrize("tp_size", [1, 8])
def test_attention_matches_reference(build, monkeypatch, tp_size):
    """Each TP shard's attention sums to the float64 reference.

    At TP 8 the 2 KV heads are replicated and every rank holds 2 of 16 (query,
    gate) pairs, so a wrong interleave split or KV replica map fails here.
    """
    monkeypatch.setattr(mc5_model, "Attention", _StubAttention)
    config = MiniCPM5MoeConfig(**{**RELEASED_CONFIG, **TINY_CONFIG})
    generator = torch.Generator().manual_seed(0)
    tokens, hidden = 11, config.hidden_size
    q_size = config.num_attention_heads * config.head_dim
    kv_size = config.num_key_value_heads * config.head_dim
    weights = {
        "q_proj": torch.randn(2 * q_size, hidden, generator=generator) * hidden**-0.5,
        "k_proj": torch.randn(kv_size, hidden, generator=generator) * hidden**-0.5,
        "v_proj": torch.randn(kv_size, hidden, generator=generator) * hidden**-0.5,
        "o_proj": torch.randn(hidden, q_size, generator=generator) * q_size**-0.5,
    }
    x = torch.randn(tokens, hidden, generator=generator)
    positions = torch.arange(tokens) + 1000
    names = ("q_proj", "k_proj", "v_proj", "o_proj")
    expected = _attention_ref(
        x.double(), *(weights[n].double() for n in names), positions, config
    )
    total = torch.zeros(tokens, hidden, dtype=FP64)
    for rank in range(tp_size):
        attn, _ = build(
            lambda c: mc5_model.MiniCPM5Attention(c, "model.layers.0.self_attn"),
            config,
            dtype=FP32,
            tp=(rank, tp_size),
        )
        for shard in ("q", "k", "v"):
            param = attn.qkv_proj.weight
            param.weight_loader(param, weights[f"{shard}_proj"], shard)
        attn.o_proj.weight_loader(attn.o_proj.weight, weights["o_proj"])
        # RowParallelLinear skips its all-reduce in this single-process world.
        monkeypatch.setattr(attn.o_proj, "reduce_results", False)
        total += attn(positions, x).double()
    torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-4)


def _router_ref(logits, bias, config):
    """MiniCPM5MoeTopkRouter.forward of transformers (n_group = 1), float64."""
    scores = logits.double().sigmoid()
    topk_ids = torch.topk(scores + bias.double(), config.num_experts_per_tok, -1)[1]
    weights = scores.gather(1, topk_ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * config.routed_scaling_factor, topk_ids


def test_router_matches_reference():
    config = _released()
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(64, config.n_routed_experts, generator=generator) * 3
    bias = torch.randn(config.n_routed_experts, generator=generator) * 0.1
    layer = SimpleNamespace(
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        e_score_correction_bias=bias,
        routed_scaling_factor=config.routed_scaling_factor,
    )
    weights, ids = select_experts(
        torch.zeros(64, 8, dtype=BF16),
        logits,
        topk=config.num_experts_per_tok,
        renormalize=config.norm_topk_prob,
        scoring_fn="sigmoid",
        layer=layer,
        topk_weights_float32=True,
    )
    ref_weights, ref_ids = _router_ref(logits, bias, config)
    order, ref_order = ids.long().sort(-1), ref_ids.sort(-1)
    torch.testing.assert_close(order.values, ref_order.values)
    torch.testing.assert_close(
        weights.double().gather(1, order.indices),
        ref_weights.gather(1, ref_order.indices),
        rtol=1e-6,
        atol=1e-6,
    )
