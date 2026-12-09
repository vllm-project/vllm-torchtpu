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
"""Unit tests for the TPU K2-Horizon model: registration, the config checks,
checkpoint loading and the grouped RMSNorm, on CPU."""

from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models import ModelRegistry, llama
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.k2_horizon.config import TPUK2HorizonConfig
from vllm_torchtpu.models.k2_horizon.model import GroupedRMSNorm, K2HorizonForCausalLM
from vllm_torchtpu.models.k2_horizon.plans import PLANS

BF16 = torch.bfloat16

# The fields of the released config.json files that the model reads.
RELEASED_CONFIGS = {
    "IFM/K2-Horizon-7B": dict(
        architectures=["K2HorizonForCausalLM"],
        model_type="k2_horizon",
        vocab_size=250624,
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=524288,
        rms_norm_eps=1e-06,
        layernorm_num_groups=4,
        tie_word_embeddings=False,
        attention_bias=False,
        rope_parameters={"rope_theta": 10000000.0, "rope_type": "default"},
        rope_head_dim=128,
        query_key_norm=False,
        attention_gate_func=None,
        use_sliding_window=False,
        sliding_window=None,
        num_experts=0,
        mlp_only_layers=list(range(36)),
        decoder_sparse_step=1,
        mova_num_experts=0,
    ),
    "IFM/K2-Horizon-32B": dict(
        architectures=["K2HorizonForCausalLM"],
        model_type="k2_horizon",
        vocab_size=250624,
        hidden_size=5120,
        intermediate_size=26624,
        num_hidden_layers=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=524288,
        rms_norm_eps=1e-06,
        layernorm_num_groups=4,
        tie_word_embeddings=False,
        attention_bias=False,
        rope_parameters={"rope_theta": 10000000.0, "rope_type": "default"},
        rope_head_dim=128,
        query_key_norm=False,
        attention_gate_func=None,
        use_sliding_window=False,
        sliding_window=None,
        num_experts=0,
        mlp_only_layers=list(range(64)),
        decoder_sparse_step=1,
        mova_num_experts=0,
    ),
}
RELEASED_CONFIG = RELEASED_CONFIGS["IFM/K2-Horizon-7B"]
TINY = dict(
    vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    mlp_only_layers=[0, 1], max_position_embeddings=256,
)  # fmt: skip
EPS = 1e-6


def _cpu_config() -> VllmConfig:
    return VllmConfig(device_config=DeviceConfig(device="cpu"))


def _hf_config(**overrides) -> PretrainedConfig:
    return PretrainedConfig(**{**RELEASED_CONFIG, **overrides})


def test_k2_horizon_resolves_to_this_package():
    register_model_directories()
    model_cls = ModelRegistry.models["K2HorizonForCausalLM"].load_model_cls()
    assert model_cls is K2HorizonForCausalLM
    assert MODELS_CONFIG_MAP["K2HorizonForCausalLM"] is TPUK2HorizonConfig


def _check(hf_config: PretrainedConfig) -> None:
    TPUK2HorizonConfig.verify_and_update_config(
        SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))
    )


@pytest.mark.parametrize("model_id", RELEASED_CONFIGS)
def test_config_accepts_released_model(model_id):
    _check(PretrainedConfig(**RELEASED_CONFIGS[model_id]))


@pytest.mark.parametrize("plan", PLANS.values(), ids=PLANS.keys())
@pytest.mark.parametrize("model_id", RELEASED_CONFIGS)
def test_plans_shard_every_released_model(model_id, plan):
    config = RELEASED_CONFIGS[model_id]
    assert config["num_attention_heads"] % plan["tp"] == 0
    assert config["num_key_value_heads"] % plan["tp"] == 0


REJECTED = {  # id: (overrides, error match)
    "moe": ({"num_experts": 8, "mlp_only_layers": [0]}, "MoE layers"),
    "qk_norm": ({"query_key_norm": True}, "query_key_norm"),
    "gate": ({"attention_gate_func": "silu"}, "attention_gate_func"),
    "partial_rope": ({"rope_head_dim": 64}, "partial RoPE"),
    "sliding": ({"use_sliding_window": True}, "use_sliding_window"),
}


@pytest.mark.parametrize("overrides,match", REJECTED.values(), ids=REJECTED.keys())
def test_config_rejects_unsupported(overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        _check(_hf_config(**overrides))


def test_config_accepts_moe_config_with_every_layer_dense():
    _check(_hf_config(num_experts=8, mlp_only_layers=list(range(36))))


def _reference_norm(x: torch.Tensor, weight: torch.Tensor, groups: int) -> torch.Tensor:
    """The checkpoint's K2HorizonRMSNorm, in float64."""
    x = x.double().reshape(*x.shape[:-1], groups, -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return weight.double() * x.reshape(*x.shape[:-2], -1)


def _norm_inputs(hidden: int = 256, tokens: int = 7):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(tokens, hidden, generator=gen).to(BF16)
    # Groups at different scales, so a norm over the whole row is visibly wrong.
    x = x * torch.tensor([0.1, 1.0, 10.0, 3.0]).repeat_interleave(hidden // 4).to(BF16)
    residual = torch.randn(tokens, hidden, generator=gen).to(BF16)
    weight = (1 + 0.1 * torch.randn(hidden, generator=gen)).to(BF16)
    return x, residual, weight


def _grouped_norm(weight: torch.Tensor, groups: int) -> GroupedRMSNorm:
    with set_current_vllm_config(_cpu_config()):
        norm = GroupedRMSNorm(weight.numel(), groups, EPS)
    norm.weight.data.copy_(weight)
    return norm


@pytest.mark.parametrize("groups", [1, 4])
def test_grouped_rms_norm_matches_reference(groups):
    x, _, weight = _norm_inputs()
    out = _grouped_norm(weight, groups).forward_native(x)
    assert out.dtype == BF16
    torch.testing.assert_close(
        out.double(), _reference_norm(x, weight, groups), rtol=1e-2, atol=1e-2
    )


def test_grouped_rms_norm_adds_residual_in_activation_dtype():
    x, residual, weight = _norm_inputs()
    with set_current_vllm_config(_cpu_config()):
        out, new_residual = _grouped_norm(weight, 4)(x, residual)
    expected_residual = x + residual  # bf16, as the checkpoint's decoder layer
    torch.testing.assert_close(new_residual, expected_residual, rtol=0, atol=0)
    torch.testing.assert_close(
        out.double(),
        _reference_norm(expected_residual, weight, 4),
        rtol=1e-2,
        atol=1e-2,
    )


def test_grouped_rms_norm_differs_from_full_row_norm():
    x, _, weight = _norm_inputs()
    grouped = _grouped_norm(weight, 4).forward_native(x)
    full = _grouped_norm(weight, 1).forward_native(x)
    assert (grouped.double() - full.double()).abs().max() > 1.0


def _checkpoint_names(num_layers: int) -> list[str]:
    """The tensor names of the released checkpoint's index."""
    per_layer = [
        "input_layernorm", "post_attention_layernorm",
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]  # fmt: skip
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(num_layers):
        names += [f"model.layers.{i}.{p}.weight" for p in per_layer]
    return names


def _checkpoint_shape(name: str, config: PretrainedConfig) -> tuple[int, ...]:
    h, i = config.hidden_size, config.intermediate_size
    q, kv = (config.num_attention_heads * config.head_dim,
             config.num_key_value_heads * config.head_dim)  # fmt: skip
    shapes = {
        "embed_tokens": (config.vocab_size, h), "lm_head": (config.vocab_size, h),
        "q_proj": (q, h), "k_proj": (kv, h), "v_proj": (kv, h), "o_proj": (h, q),
        "gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i),
    }  # fmt: skip
    return next((s for key, s in shapes.items() if f"{key}." in name), (h,))


# The counts are the tensors in each checkpoint's model.safetensors.index.json.
@pytest.mark.parametrize(
    "model_id,count", [("IFM/K2-Horizon-7B", 327), ("IFM/K2-Horizon-32B", 579)]
)
def test_released_checkpoint_tensor_count(model_id, count):
    layers = RELEASED_CONFIGS[model_id]["num_hidden_layers"]
    assert len(_checkpoint_names(layers)) == count


def test_checkpoint_loads_into_every_parameter(monkeypatch, request):
    """Every checkpoint tensor loads, every norm is grouped, and its weight lands."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(llama, "Attention", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    config = _hf_config(**TINY)
    vllm_config = _cpu_config()
    vllm_config.model_config = SimpleNamespace(
        hf_config=config, max_model_len=256, dtype=BF16, head_dtype=None
    )
    vllm_config.compilation_config.mode = CompilationMode.NONE
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(BF16):
        model = K2HorizonForCausalLM(vllm_config=vllm_config)
    gen = torch.Generator().manual_seed(0)
    tensors = {
        name: torch.randn(_checkpoint_shape(name, config), generator=gen).to(BF16)
        for name in _checkpoint_names(config.num_hidden_layers)
    }
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(tensors.items())

    assert loaded == {name for name, _ in model.named_parameters()}
    norms = [m for m in model.modules() if isinstance(m, RMSNorm | GroupedRMSNorm)]
    assert len(norms) == 2 * config.num_hidden_layers + 1
    assert all(isinstance(m, GroupedRMSNorm) and m.group_size == 16 for m in norms)
    torch.testing.assert_close(
        model.model.layers[1].post_attention_layernorm.weight.data,
        tensors["model.layers.1.post_attention_layernorm.weight"],
    )
    torch.testing.assert_close(
        model.model.norm.weight.data, tensors["model.norm.weight"]
    )
