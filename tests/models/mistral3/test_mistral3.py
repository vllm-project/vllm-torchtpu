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
"""Mistral 3 checkpoints are served by vLLM's own classes: for
Mistral-Medium-3.5-128B (Hugging Face format) the registration, the released
checkpoint's tensor names (FP8 scales included), YaRN RoPE and the TP8 plan; for
Ministral-3-14B-Instruct-2512 (Mistral format) the Llama 4 attention scaling and
its plan, on CPU."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Ministral3Config, Mistral3Config
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers import rotary_embedding
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
    YaRNScalingRotaryEmbedding,
)
from vllm.model_executor.models import ModelRegistry, llama, mistral, mistral3
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import adapt_config_dict
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.models import register_model_directories

# A module import, not the class: see the note in models/mistral3/model.py.
from vllm_torchtpu.models.mistral3 import model as model_module
from vllm_torchtpu.models.mistral3 import plans as plans_module
from vllm_torchtpu.models.mistral3.plans import PLANS
from vllm_torchtpu.models.vllm import register_models

BF16 = torch.bfloat16

# text_config of mistralai/Mistral-Medium-3.5-128B's config.json (revision ff62230e).
RELEASED_TEXT_CONFIG = dict(
    vocab_size=131072,
    hidden_size=12288,
    intermediate_size=28672,
    num_hidden_layers=88,
    num_attention_heads=96,
    num_key_value_heads=8,
    head_dim=128,
    hidden_act="silu",
    max_position_embeddings=262144,
    rms_norm_eps=1e-05,
    rope_parameters={
        "beta_fast": 4.0, "beta_slow": 1.0, "factor": 64.0, "llama_4_scaling_beta": 0,
        "mscale": 1.0, "mscale_all_dim": 0.0, "original_max_position_embeddings": 4096,
        "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn",
    },
    sliding_window=None,
    tie_word_embeddings=False,
)  # fmt: skip
TINY = dict(
    vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256,
)  # fmt: skip
TINY_ROPE = {
    **RELEASED_TEXT_CONFIG["rope_parameters"],
    "original_max_position_embeddings": 64,
}
LINEARS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)  # fmt: skip
FP8_SUFFIXES = ("weight", "weight_scale_inv", "activation_scale")


def _text_config(**overrides) -> Ministral3Config:
    return Ministral3Config(**{**RELEASED_TEXT_CONFIG, **overrides})


def test_architecture_resolves_to_vllm_mistral3():
    """No vllm-torchtpu registration replaces vLLM's class for this checkpoint."""
    register_models()  # plugin load order
    register_model_directories()
    arch = "Mistral3ForConditionalGeneration"
    model_cls = ModelRegistry.models[arch].load_model_cls()
    assert model_cls is mistral3.Mistral3ForConditionalGeneration
    assert model_cls is model_module.Mistral3ForConditionalGeneration


def test_released_config_parses_as_ministral3_text():
    config = Mistral3Config(
        text_config={"model_type": "ministral3", **RELEASED_TEXT_CONFIG}
    )
    assert isinstance(config.text_config, Ministral3Config)
    assert config.text_config.rope_parameters["rope_type"] == "yarn"


@pytest.mark.parametrize("field", ["num_attention_heads", "num_key_value_heads",
                                   "intermediate_size", "vocab_size"])  # fmt: skip
def test_tp8_plan_divides_released_shapes(field):
    assert RELEASED_TEXT_CONFIG[field] % PLANS["tp8"]["tp"] == 0


SNAPSHOTS = Path(plans_module.__file__).parent / "validation/plan_snapshots"


def test_every_plan_has_a_snapshot():
    assert {p.stem for p in SNAPSHOTS.glob("*.json")} == set(PLANS)


@pytest.mark.parametrize("name", sorted(PLANS))
def test_plan_matches_its_snapshot(name):
    snapshot = json.loads((SNAPSHOTS / f"{name}.json").read_text())
    assert snapshot == {"plan": name, **PLANS[name]}


def _checkpoint_text_names(num_layers: int) -> list[str]:
    """The text tensors of the released HF checkpoint, transcribed from its
    model.safetensors.index.json: per FP8 linear the e4m3 `weight`, its scalar
    `weight_scale_inv` and the static `activation_scale`; bf16 norms,
    embedding and lm_head. 2027 of the index's 2465 tensors at 88 layers; the
    other 438 are the vision tower's and the projector's."""
    lm = "model.language_model."
    names = [f"{lm}embed_tokens.weight", f"{lm}norm.weight", "lm_head.weight"]
    for i in range(num_layers):
        prefix = f"{lm}layers.{i}."
        names += [
            f"{prefix}{n}.weight"
            for n in ("input_layernorm", "post_attention_layernorm")
        ]
        for linear in LINEARS:
            names += [f"{prefix}{linear}.{suffix}" for suffix in FP8_SUFFIXES]
    return names


def test_fp8_scale_names_map_to_vllm_fp8_parameters():
    """The checkpoint's FP8 scale names reach the parameters vLLM's fp8 linear
    method registers (`weight_scale`, `input_scale`) on the text model."""
    mapper = mistral3.Mistral3ForConditionalGeneration.hf_to_vllm_mapper
    prefix = "model.language_model.layers.7.self_attn.q_proj."
    mapped = mapper.apply_list(
        [prefix + s for s in ("weight", "weight_scale_inv", "activation_scale")]
    )
    target = "language_model.model.layers.7.self_attn.q_proj."
    assert mapped == [target + s for s in ("weight", "weight_scale", "input_scale")]
    assert mapper.apply_list(["lm_head.weight"]) == ["language_model.lm_head.weight"]


def test_released_yarn_rope(monkeypatch):
    """The released rope_parameters build vLLM's YaRN rotary embedding with
    attention factor 0.1 * ln(64) + 1 on cos and sin (mscale_all_dim 0)."""
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        rope = get_rope(
            128,
            262144,
            rope_parameters=RELEASED_TEXT_CONFIG["rope_parameters"],
            dtype=torch.float32,
        )
    assert isinstance(rope, YaRNScalingRotaryEmbedding)
    assert rope.is_neox_style and rope.base == 1e6 and rope.scaling_factor == 64.0
    assert rope.mscale == pytest.approx(0.1 * math.log(64.0) + 1.0)
    cos, sin = rope.cos_sin_cache[:1].float().chunk(2, dim=-1)
    torch.testing.assert_close(cos, torch.full_like(cos, rope.mscale))
    torch.testing.assert_close(sin, torch.zeros_like(sin))


def _build_text_model(monkeypatch, request, config):
    """vLLM's MistralForCausalLM for `config`, built on CPU without quantization."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(llama, "Attention", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(
        hf_config=config, hf_text_config=config, max_model_len=256, dtype=BF16,
        head_dtype=None,
    )  # fmt: skip
    vllm_config.compilation_config.mode = CompilationMode.NONE
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(BF16):
        model = mistral.MistralForCausalLM(vllm_config=vllm_config)
    return model, config, vllm_config


@pytest.fixture
def tiny_text_model(monkeypatch, request):
    """vLLM's text model for the checkpoint (MistralForCausalLM) at TINY shapes
    with the released YaRN parameters."""
    config = _text_config(**TINY, rope_parameters=TINY_ROPE)
    return _build_text_model(monkeypatch, request, config)


def test_text_checkpoint_names_load_into_every_parameter(tiny_text_model):
    """Every released text tensor name (FP8 scales aside, which need the fp8
    method's parameters) maps through Mistral3's mapper onto the text model."""
    model, config, vllm_config = tiny_text_model
    mapper = mistral3.Mistral3ForConditionalGeneration.hf_to_vllm_mapper
    h, i = config.hidden_size, config.intermediate_size
    q, kv = (
        config.num_attention_heads * config.head_dim,
        config.num_key_value_heads * config.head_dim,
    )
    shapes = {"embed_tokens": (config.vocab_size, h), "lm_head": (config.vocab_size, h),
              "q_proj": (q, h), "k_proj": (kv, h), "v_proj": (kv, h), "o_proj": (h, q),
              "gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i)}  # fmt: skip
    gen = torch.Generator().manual_seed(0)
    tensors = {}
    for name in _checkpoint_text_names(config.num_hidden_layers):
        if not name.endswith(".weight"):
            continue
        shape = next((s for key, s in shapes.items() if f"{key}." in name), (h,))
        mapped = mapper.apply_list([name])[0]
        assert mapped.startswith("language_model.")
        tensors[mapped.removeprefix("language_model.")] = torch.randn(
            shape, generator=gen
        ).to(BF16)
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(tensors.items())

    assert loaded == {name for name, _ in model.named_parameters()}
    torch.testing.assert_close(model.lm_head.weight.data, tensors["lm_head.weight"])


def test_text_model_uses_released_yarn_and_no_llama4_scaling(tiny_text_model):
    model, _, _ = tiny_text_model
    attn = model.model.layers[0].self_attn
    assert isinstance(attn.rotary_emb, YaRNScalingRotaryEmbedding)
    assert attn.rotary_emb.mscale == pytest.approx(0.1 * math.log(64.0) + 1.0)
    assert not attn.do_llama_4_scaling


# The text fields of mistralai/Ministral-3-14B-Instruct-2512's params.json; its
# config.json keeps the same Llama 4 scaling as rope_parameters.llama_4_scaling_beta.
# adapt_config_dict pops the nested yarn dict, so every call takes a deep copy.
MINISTRAL_14B_PARAMS = dict(
    dim=5120, n_layers=40, head_dim=128, hidden_dim=16384, n_heads=32, n_kv_heads=8,
    rope_theta=1000000000.0, norm_eps=1e-05, vocab_size=131072, tied_embeddings=False,
    max_position_embeddings=262144,
    llama_4_scaling={"original_max_position_embeddings": 16384, "beta": 0.1},
    yarn={"original_max_position_embeddings": 16384, "factor": 16, "apply_scale": False,
          "beta": 32, "alpha": 1},
)  # fmt: skip


@pytest.mark.parametrize("field", ["n_heads", "n_kv_heads", "hidden_dim", "vocab_size"])
def test_ministral_14b_plan_divides_released_shapes(field):
    assert MINISTRAL_14B_PARAMS[field] % PLANS["tp8_kv_fp8"]["tp"] == 0


def test_llama4_scaling_needs_the_mistral_format():
    """Only vLLM's params.json parser sets the `llama_4_scaling` attribute that
    MistralAttention reads; the Hugging Face config keeps it in rope_parameters.
    If this starts failing after a vLLM or transformers bump, revisit the
    Mistral-format requirement (README, variant, benchmark config) rather than
    deleting the test."""
    config = adapt_config_dict(copy.deepcopy(MINISTRAL_14B_PARAMS), defaults={})
    assert config.llama_4_scaling == {
        "original_max_position_embeddings": 16384,
        "beta": 0.1,
    }
    hf = _text_config(
        rope_parameters={
            **RELEASED_TEXT_CONFIG["rope_parameters"],
            "llama_4_scaling_beta": 0.1,
        }
    )
    assert getattr(hf, "llama_4_scaling", None) is None


def test_mistral_format_text_model_applies_llama4_scaling(monkeypatch, request):
    tiny = dict(dim=64, n_layers=2, head_dim=16, hidden_dim=96, n_heads=4, n_kv_heads=2,
                vocab_size=64)  # fmt: skip
    config = adapt_config_dict(
        {**copy.deepcopy(MINISTRAL_14B_PARAMS), **tiny}, defaults={}
    )
    model, _, _ = _build_text_model(monkeypatch, request, config)
    attn = model.model.layers[0].self_attn
    assert attn.do_llama_4_scaling
    scale = attn._get_llama_4_attn_scale(torch.tensor([0.0, 16383.0, 16384.0, 49152.0]))
    expected = [1.0, 1.0, 1.0 + 0.1 * math.log(2.0), 1.0 + 0.1 * math.log(4.0)]
    torch.testing.assert_close(scale.squeeze(-1), torch.tensor(expected))
