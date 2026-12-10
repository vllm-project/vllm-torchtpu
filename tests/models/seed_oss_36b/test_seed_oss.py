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
"""CPU tests for the Seed-OSS model directory: registration and weight loading."""

import json
from importlib.resources import files
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import SeedOssConfig
from vllm.config import (
    CompilationMode,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models import llama as vllm_llama
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.seed_oss_36b.model import SeedOssForCausalLM
from vllm_torchtpu.models.seed_oss_36b.plans import PLANS

# The fields of the released Seed-OSS-36B-Instruct config.json.
RELEASED_CONFIG = dict(
    attention_bias=True, attention_dropout=0.1, attention_out_bias=False,
    bos_token_id=0, pad_token_id=1, eos_token_id=2, head_dim=128,
    hidden_act="silu", hidden_size=5120, intermediate_size=27648,
    max_position_embeddings=524288, mlp_bias=False, num_attention_heads=80,
    num_hidden_layers=64, num_key_value_heads=8, residual_dropout=0.1,
    rms_norm_eps=1e-06, rope_scaling={"rope_type": "default"},
    rope_theta=10000000.0, tie_word_embeddings=False, vocab_size=155136,
)  # fmt: skip


def _checkpoint_shapes(config: SeedOssConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor of the released checkpoint (model.safetensors.index.json)."""
    h, d, i = config.hidden_size, config.head_dim, config.intermediate_size
    q, kv = config.num_attention_heads * d, config.num_key_value_heads * d
    shapes = {
        "model.embed_tokens.weight": (config.vocab_size, h),
        "model.norm.weight": (h,),
        "lm_head.weight": (config.vocab_size, h),
    }
    for n in range(config.num_hidden_layers):
        p = f"model.layers.{n}"
        shapes |= {
            f"{p}.input_layernorm.weight": (h,),
            f"{p}.post_attention_layernorm.weight": (h,),
            f"{p}.self_attn.q_proj.weight": (q, h),
            f"{p}.self_attn.q_proj.bias": (q,),
            f"{p}.self_attn.k_proj.weight": (kv, h),
            f"{p}.self_attn.k_proj.bias": (kv,),
            f"{p}.self_attn.v_proj.weight": (kv, h),
            f"{p}.self_attn.v_proj.bias": (kv,),
            f"{p}.self_attn.o_proj.weight": (h, q),
            f"{p}.mlp.gate_proj.weight": (i, h),
            f"{p}.mlp.up_proj.weight": (i, h),
            f"{p}.mlp.down_proj.weight": (h, i),
        }
    return shapes


def test_seed_oss_resolves_to_this_package():
    """SeedOssForCausalLM resolves here, over upstream's Transformers backend."""
    register_model_directories()
    model_cls = ModelRegistry.models["SeedOssForCausalLM"].load_model_cls()
    assert model_cls is SeedOssForCausalLM


@pytest.fixture
def meta_model(monkeypatch, request):
    """The full-size model on the meta device, at TP 1, without attention backends."""
    monkeypatch.setattr(current_platform, "device_name", "cpu")
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    request.getfixturevalue("dist_ctx")  # A CPU (gloo) group, after the patch.
    monkeypatch.setattr(vllm_llama, "Attention", lambda *a, **k: nn.Identity())
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    config = SeedOssConfig(**RELEASED_CONFIG)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    vllm_config.model_config = SimpleNamespace(
        hf_config=config, max_model_len=4096, dtype=torch.bfloat16, head_dtype=None
    )
    vllm_config.compilation_config.mode = CompilationMode.NONE
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("meta"),
    ):
        model = SeedOssForCausalLM(vllm_config=vllm_config)
    return config, vllm_config, model


def test_released_checkpoint_loads_into_every_parameter(meta_model):
    """Every released tensor loads, and they fill every parameter: q/k/v have a
    bias and o_proj has none, as the checkpoint ships them."""
    config, vllm_config, model = meta_model
    tensors = (
        (name, torch.empty(shape, dtype=torch.bfloat16, device="meta"))
        for name, shape in _checkpoint_shapes(config).items()
    )
    with set_current_vllm_config(vllm_config):
        loaded = model.load_weights(tensors)
    assert loaded == {name for name, _ in model.named_parameters()}
    attn = model.model.layers[0].self_attn
    assert attn.qkv_proj.bias is not None
    assert attn.o_proj.bias is None
    assert attn.head_dim == config.head_dim


def test_plans_match_their_snapshots():
    """Every plan has a reviewed snapshot, and every snapshot a plan."""
    root = files("vllm_torchtpu.models.seed_oss_36b") / "validation" / "plan_snapshots"
    found = {
        p.name.removesuffix(".json"): json.loads(p.read_text())
        for p in root.iterdir()
        if p.name.endswith(".json")
    }
    assert found.keys() == PLANS.keys()
    for name, plan in PLANS.items():
        assert found[name] == {"plan": name, **plan}
