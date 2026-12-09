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
"""Nanbeige4.3-33B is served by vLLM's LlamaForCausalLM: registration, the
released checkpoint's tensor names, RoPE base and TP8 plan, on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.models import ModelRegistry, llama
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.nanbeige43_33b import plans as plans_module
from vllm_torchtpu.models.nanbeige43_33b.model import LlamaForCausalLM
from vllm_torchtpu.models.nanbeige43_33b.plans import PLANS
from vllm_torchtpu.models.vllm import register_models

BF16 = torch.bfloat16

# The fields of Nanbeige/Nanbeige4.3-33B's config.json (revision df919e1e) that
# vLLM's Llama reads.
RELEASED_CONFIG = dict(
    architectures=["LlamaForCausalLM"],
    vocab_size=166912,
    hidden_size=7168,
    intermediate_size=22016,
    num_hidden_layers=52,
    num_attention_heads=56,
    num_key_value_heads=8,
    head_dim=128,
    hidden_act="silu",
    max_position_embeddings=524288,
    rms_norm_eps=1e-05,
    rope_theta=120000000,
    rope_scaling=None,
    attention_bias=False,
    mlp_bias=False,
    tie_word_embeddings=False,
)
TINY = dict(
    vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256,
)  # fmt: skip


def _hf_config(**overrides) -> LlamaConfig:
    return LlamaConfig(**{**RELEASED_CONFIG, **overrides})


def test_architecture_resolves_to_vllm_llama():
    """No vllm-torchtpu registration replaces vLLM's Llama for this checkpoint."""
    register_models()  # plugin load order
    register_model_directories()
    model_cls = ModelRegistry.models["LlamaForCausalLM"].load_model_cls()
    assert model_cls is llama.LlamaForCausalLM is LlamaForCausalLM


@pytest.mark.parametrize("field", ["num_attention_heads", "num_key_value_heads",
                                   "intermediate_size", "vocab_size"])  # fmt: skip
def test_tp8_plan_divides_released_shapes(field):
    assert RELEASED_CONFIG[field] % PLANS["tp8"]["tp"] == 0


def test_tp8_plan_matches_its_snapshot():
    snapshot = Path(plans_module.__file__).parent / "validation/plan_snapshots/tp8.json"
    assert json.loads(snapshot.read_text()) == {"plan": "tp8", **PLANS["tp8"]}


def _checkpoint_names(num_layers: int) -> list[str]:
    """The tensor names of the released checkpoint, transcribed from its
    model.safetensors.index.json (471 tensors: no biases, no rotary buffers)."""
    per_layer = [
        "input_layernorm", "post_attention_layernorm",
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]  # fmt: skip
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(num_layers):
        names += [f"model.layers.{i}.{p}.weight" for p in per_layer]
    return names


def _checkpoint_shape(name: str, config: LlamaConfig) -> tuple[int, ...]:
    h, i = config.hidden_size, config.intermediate_size
    q, kv = (config.num_attention_heads * config.head_dim,
             config.num_key_value_heads * config.head_dim)  # fmt: skip
    shapes = {
        "embed_tokens": (config.vocab_size, h), "lm_head": (config.vocab_size, h),
        "q_proj": (q, h), "k_proj": (kv, h), "v_proj": (kv, h), "o_proj": (h, q),
        "gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i),
    }  # fmt: skip
    return next((s for key, s in shapes.items() if f"{key}." in name), (h,))


def test_released_checkpoint_has_471_tensors():
    assert len(_checkpoint_names(RELEASED_CONFIG["num_hidden_layers"])) == 471


@pytest.fixture
def tiny_model(monkeypatch, request):
    """vLLM's Llama at TINY shapes with the released RoPE base, built on CPU."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")
    monkeypatch.setattr(llama, "Attention", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    config = _hf_config(**TINY)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(
        hf_config=config, max_model_len=256, dtype=BF16, head_dtype=None
    )
    vllm_config.compilation_config.mode = CompilationMode.NONE
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(BF16):
        model = LlamaForCausalLM(vllm_config=vllm_config)
    return model, config, vllm_config


def test_checkpoint_loads_into_every_parameter(tiny_model):
    model, config, vllm_config = tiny_model
    gen = torch.Generator().manual_seed(0)
    tensors = {
        name: torch.randn(_checkpoint_shape(name, config), generator=gen).to(BF16)
        for name in _checkpoint_names(config.num_hidden_layers)
    }
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(tensors.items())

    assert loaded == {name for name, _ in model.named_parameters()}
    torch.testing.assert_close(model.lm_head.weight.data, tensors["lm_head.weight"])
    assert not torch.equal(
        model.lm_head.weight.data, model.model.embed_tokens.weight.data
    )


def test_released_rope_base_reaches_rotary_embedding(tiny_model):
    model, _, _ = tiny_model
    rotary = model.model.layers[0].self_attn.rotary_emb
    assert rotary.base == RELEASED_CONFIG["rope_theta"]
    assert rotary.is_neox_style
