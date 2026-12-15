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
"""Ministral 3's config hook gives upstream MistralAttention its llama-4 scaling."""

from types import SimpleNamespace

from transformers import Mistral3Config
from vllm.model_executor.models import config as model_configs

from vllm_torchtpu.models.mistral3 import register
from vllm_torchtpu.models.mistral3.config import TPUMistral3Config

# rope_parameters of mistralai/Ministral-3-8B-Instruct-2512's config.json.
_ROPE = {
    "rope_type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16384,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
}


def _model_config(text_config):
    return SimpleNamespace(hf_text_config=text_config)


def _ministral3_text_config(**rope_overrides):
    config = Mistral3Config(
        text_config={
            "model_type": "ministral3",
            "num_hidden_layers": 2,
            "max_position_embeddings": 262144,
            "rope_parameters": {**_ROPE, **rope_overrides},
        }
    )
    return config.text_config


def test_register_maps_both_architectures(monkeypatch):
    monkeypatch.setattr(
        model_configs, "MODELS_CONFIG_MAP", dict(model_configs.MODELS_CONFIG_MAP)
    )
    register()
    for architecture in ("Mistral3ForConditionalGeneration", "Ministral3ForCausalLM"):
        assert model_configs.MODELS_CONFIG_MAP[architecture] is TPUMistral3Config


def test_hook_copies_llama_4_scaling_from_rope_parameters():
    text_config = _ministral3_text_config()
    assert getattr(text_config, "llama_4_scaling", None) is None

    TPUMistral3Config.verify_and_update_model_config(_model_config(text_config))

    assert text_config.llama_4_scaling == {
        "original_max_position_embeddings": 16384,
        "beta": 0.1,
    }


def test_hook_keeps_an_existing_llama_4_scaling():
    mistral_format = {"original_max_position_embeddings": 8192, "beta": 0.2}
    text_config = SimpleNamespace(
        llama_4_scaling=mistral_format, rope_parameters=dict(_ROPE)
    )

    TPUMistral3Config.verify_and_update_model_config(_model_config(text_config))

    assert text_config.llama_4_scaling is mistral_format


def test_hook_leaves_a_config_without_llama_4_scaling():
    rope = {k: v for k, v in _ROPE.items() if k != "llama_4_scaling_beta"}
    text_config = SimpleNamespace(rope_parameters=rope)

    TPUMistral3Config.verify_and_update_model_config(_model_config(text_config))

    assert getattr(text_config, "llama_4_scaling", None) is None


def test_hook_leaves_a_zero_beta_alone():
    # Mistral-Medium-3.5's config.json carries llama_4_scaling_beta = 0.
    text_config = _ministral3_text_config(llama_4_scaling_beta=0)

    TPUMistral3Config.verify_and_update_model_config(_model_config(text_config))

    assert getattr(text_config, "llama_4_scaling", None) is None
