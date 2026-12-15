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
"""Unit tests for the TPU OLMo 3 model: registration, config checks, plan
snapshots and the TP-sharded full-width Q/K RMSNorm, on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Olmo3Config
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP

import vllm_torchtpu.models.olmo_31_32b_think.model as olmo3_model
from vllm_torchtpu.models import register_model_directories
from vllm_torchtpu.models.olmo_31_32b_think import plans
from vllm_torchtpu.models.olmo_31_32b_think.config import TPUOlmo3Config
from vllm_torchtpu.models.olmo_31_32b_think.model import (
    Olmo3ForCausalLM,
    tp_qk_rms_norm,
)

# The fields of the released Olmo-3.1-32B-Think config.json.
RELEASED_CONFIG = dict(
    vocab_size=100278,
    hidden_size=5120,
    intermediate_size=27648,
    num_hidden_layers=64,
    num_attention_heads=40,
    num_key_value_heads=8,
    hidden_act="silu",
    max_position_embeddings=65536,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    rope_theta=500000,
    rope_scaling={
        "attention_factor": 1.2079441541679836,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 8.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "yarn",
    },
    sliding_window=4096,
    layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 16,
)


def test_olmo3_resolves_to_this_package():
    """Olmo3ForCausalLM resolves here, over upstream's Transformers backend."""
    register_model_directories()
    model_cls = ModelRegistry.models["Olmo3ForCausalLM"].load_model_cls()
    assert model_cls is Olmo3ForCausalLM
    assert MODELS_CONFIG_MAP["Olmo3ForCausalLM"] is TPUOlmo3Config


def _config_for_checks(tensor_parallel_size=8, pipeline_parallel_size=1, **hf):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=Olmo3Config(**{**RELEASED_CONFIG, **hf})
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
        ),
    )


def test_released_config_rope_per_layer_type():
    """transformers keys RoPE by layer type: YaRN on full, unscaled on sliding."""
    rope = _config_for_checks().model_config.hf_config.rope_parameters
    assert rope["full_attention"]["rope_type"] == "yarn"
    assert rope["full_attention"]["factor"] == 8.0
    assert rope["sliding_attention"]["rope_type"] == "default"
    assert rope["sliding_attention"]["rope_theta"] == 500000


def test_config_accepts_released_model():
    TPUOlmo3Config.verify_and_update_config(_config_for_checks())


REJECTED_CONFIGS = {  # id: (overrides, error match)
    "pp": ({"pipeline_parallel_size": 2}, "--pipeline-parallel-size 1"),
    # Divides the 40 Q heads but not the 8 KV heads.
    "tp": ({"tensor_parallel_size": 5}, r"use one of \[1, 2, 4, 8\], got 5"),
    "hidden_act": ({"hidden_act": "gelu"}, "hidden_act='silu'"),
    "tied_embeddings": ({"tie_word_embeddings": True}, "tie_word_embeddings=False"),
}


@pytest.mark.parametrize(
    "overrides,match", REJECTED_CONFIGS.values(), ids=REJECTED_CONFIGS.keys()
)
def test_config_rejects_unsupported(overrides, match):
    with pytest.raises(NotImplementedError, match=match):
        TPUOlmo3Config.verify_and_update_config(_config_for_checks(**overrides))


@pytest.mark.parametrize("tp_size", [1, 2, 8])
def test_tp_qk_rms_norm_matches_full_width_norm(monkeypatch, tp_size):
    """Each rank's shard equals the same slice of HF's unsharded Q/K norm."""
    torch.manual_seed(0)
    tokens, q_size, k_size, eps = 5, 40 * 16, 8 * 16, 1e-6
    q = torch.randn(tokens, q_size, dtype=torch.bfloat16) * 3
    k = torch.randn(tokens, k_size, dtype=torch.bfloat16) * 3
    q_norm = Olmo3RMSNorm(q_size, eps=eps).to(torch.bfloat16)
    k_norm = Olmo3RMSNorm(k_size, eps=eps).to(torch.bfloat16)
    with torch.no_grad():
        q_norm.weight.copy_(torch.rand(q_size) + 0.5)
        k_norm.weight.copy_(torch.rand(k_size) + 0.5)
    want_q, want_k = q_norm(q), k_norm(k)

    q_shards, k_shards = q.chunk(tp_size, -1), k.chunk(tp_size, -1)
    total = sum(
        torch.stack((qs.float().square().sum(-1), ks.float().square().sum(-1)), -1)
        for qs, ks in zip(q_shards, k_shards)
    )
    monkeypatch.setattr(
        olmo3_model, "tensor_model_parallel_all_reduce", lambda local: total
    )
    for rank in range(tp_size):
        got_q, got_k = tp_qk_rms_norm(
            q_shards[rank],
            k_shards[rank],
            q_norm.weight.chunk(tp_size)[rank],
            k_norm.weight.chunk(tp_size)[rank],
            q_size=q_size,
            k_size=k_size,
            eps=eps,
            tp_size=tp_size,
        )
        # The cross-rank sum is reassociated, so allow one bf16 ulp.
        torch.testing.assert_close(
            got_q, want_q.chunk(tp_size, -1)[rank], rtol=8e-3, atol=0
        )
        torch.testing.assert_close(
            got_k, want_k.chunk(tp_size, -1)[rank], rtol=8e-3, atol=0
        )


def test_plans_match_their_snapshots():
    """A change to a served layout must come with its reviewed snapshot."""
    snapshots = Path(plans.__file__).parent / "validation" / "plan_snapshots"
    on_disk = {
        path.stem: json.loads(path.read_text()) for path in snapshots.glob("*.json")
    }
    assert set(on_disk) == set(plans.PLANS)
    for name, plan in plans.PLANS.items():
        assert on_disk[name] == {"plan": name, **plan}
