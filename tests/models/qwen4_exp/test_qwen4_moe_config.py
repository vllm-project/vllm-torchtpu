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
"""vLLM parses Qwen4-MoE checkpoint configs with the Qwen4Exp config fields."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import vllm.model_executor.models.config as models_config_mod
from transformers import (
    PretrainedConfig,
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.model_executor.models import ModelRegistry
from vllm.transformers_utils import config as vllm_hf_config
from vllm.transformers_utils.config import get_config, get_hf_text_config

from vllm_torchtpu.layers import register_layers
from vllm_torchtpu.models.qwen4_exp.config import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
    register_qwen4_moe_hf_config,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# A shrunken Qwen4-MoE config.json: the checkpoint's keys and spellings
# (full_attention layers, *_moe model types) with small sizes.
_LAYER_TYPES = ["linear_attention", "linear_attention", "full_attention"]
_QWEN4_MOE_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen4_moe_text",
        "vocab_size": 64,
        "hidden_size": 32,
        "hc_count": 4,
        "hc_lowrank": 8,
        "num_hidden_layers": len(_LAYER_TYPES),
        "layer_types": _LAYER_TYPES,
        "full_attention_interval": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "ple_layer_ids": [2],
        "eos_token_id": 63,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    },
    "vision_config": {
        "model_type": "qwen4_moe_vision",
        "depth": 2,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "out_hidden_size": 32,
    },
}


@pytest.fixture(autouse=True)
def _restore_registries() -> Iterator[None]:
    """Undo the process-wide registrations each test makes."""
    registries: list[dict] = [
        ModelRegistry.models,
        models_config_mod.MODELS_CONFIG_MAP,
        vllm_hf_config._CONFIG_REGISTRY,
        CONFIG_MAPPING._extra_content,
    ]
    # dict.copy keeps the raw values; LazyConfigDict.__getitem__ would import.
    saved = [dict.copy(registry) for registry in registries]
    try:
        yield
    finally:
        for registry, snapshot in zip(registries, saved, strict=True):
            registry.clear()
            dict.update(registry, snapshot)


def test_vllm_parses_qwen4_moe_config_as_qwen4_exp(tmp_path: Path) -> None:
    register_layers()
    (tmp_path / "config.json").write_text(json.dumps(_QWEN4_MOE_CONFIG))

    config = get_config(tmp_path, trust_remote_code=False)

    assert type(config) is Qwen4MoeConfig
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert isinstance(config.vision_config, Qwen4MoeVisionConfig)
    text_config = get_hf_text_config(config)
    assert type(text_config) is Qwen4MoeTextConfig
    assert isinstance(text_config, Qwen4ExpTextConfig)
    # Parsed with the Qwen4Exp fields, which relabel the full_attention layers.
    assert text_config.layer_types == [
        "linear_attention",
        "linear_attention",
        "indexed_attention",
    ]
    assert text_config.hidden_size == 32
    assert text_config.hc_count == 4
    assert text_config.ple_layer_ids == [2]
    # vLLM's config registry sets model_type on the class it registers when
    # parsing; verify the Qwen4Exp base classes keep their own model types.
    assert Qwen4ExpConfig.model_type == "qwen4_exp"
    assert Qwen4ExpTextConfig.model_type == "qwen4_exp_text"
    assert Qwen4ExpVisionConfig.model_type == "qwen4_exp_vision"
    assert Qwen4MoeConfig.model_type == "qwen4_moe"
    assert Qwen4MoeTextConfig.model_type == "qwen4_moe_text"


def test_vllm_parses_text_only_qwen4_moe_config(tmp_path: Path) -> None:
    # A Qwen4MoeForCausalLM checkpoint declares the text model type at the top.
    register_layers()
    text_only = {
        **_QWEN4_MOE_CONFIG["text_config"],
        "architectures": ["Qwen4MoeForCausalLM"],
    }
    (tmp_path / "config.json").write_text(json.dumps(text_only))

    config = get_config(tmp_path, trust_remote_code=False)

    assert type(config) is Qwen4MoeTextConfig
    assert config.architectures == ["Qwen4MoeForCausalLM"]
    assert get_hf_text_config(config) is config
    assert config.layer_types == [
        "linear_attention",
        "linear_attention",
        "indexed_attention",
    ]
    assert config.ple_layer_ids == [2]
    assert Qwen4ExpTextConfig.model_type == "qwen4_exp_text"
    assert Qwen4MoeTextConfig.model_type == "qwen4_moe_text"


def test_qwen4_moe_registration_keeps_vllm_configs() -> None:
    # A later vLLM that parses qwen4_moe itself keeps its own config.
    class UpstreamQwen4MoeConfig(PretrainedConfig):
        model_type = "qwen4_moe"

    vllm_hf_config._CONFIG_REGISTRY["qwen4_moe"] = UpstreamQwen4MoeConfig
    vllm_hf_config._CONFIG_REGISTRY.pop("qwen4_moe_text", None)

    register_qwen4_moe_hf_config()

    assert vllm_hf_config._CONFIG_REGISTRY["qwen4_moe"] is UpstreamQwen4MoeConfig
    assert vllm_hf_config._CONFIG_REGISTRY["qwen4_moe_text"] is Qwen4MoeTextConfig
