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
"""The Ergo checkpoint's config class and quant method on vLLM v0.34.0."""

import json
from types import SimpleNamespace

import pytest
from vllm.model_executor.layers import quantization as vllm_quantization
from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config

from tests.models.ergo import ergo_test_utils as U
from vllm_torchtpu.layers.adapter import quantization as tpu_quantization
from vllm_torchtpu.models.ergo.hf_config import ErgoConfig
from vllm_torchtpu.models.ergo.quantization import ErgoMxfp8Config
from vllm_torchtpu.models.vllm import register_models


def test_formats_registered_at_plugin_load():
    register_models()
    assert _CONFIG_REGISTRY["ergo"] is ErgoConfig
    assert tpu_quantization._MODEL_QUANT_CONFIGS["mxfp8"] is ErgoMxfp8Config


def test_released_config_parses_as_ergo_config(tmp_path):
    register_models()
    (tmp_path / "config.json").write_text(json.dumps(U.RELEASED_CONFIG))
    config = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(config, ErgoConfig)
    assert config.is_local_layer(2) and not config.is_local_layer(3)
    assert not config.is_moe_layer(0) and config.is_moe_layer(1)
    # Upstream's FP32 logits.
    assert config.head_dtype == "float32"
    assert vllm_quantization.get_quantization_config("tpu-mxfp8") is ErgoMxfp8Config


def test_quant_config_serves_ergo_only():
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["ErgoForCausalLM"])
    )
    ErgoMxfp8Config.set_configs(vllm_config)
    try:
        assert isinstance(
            ErgoMxfp8Config.from_config(U.RELEASED_CONFIG["quantization_config"]),
            ErgoMxfp8Config,
        )
        vllm_config.model_config.architectures = ["MiniMaxM3ForCausalLM"]
        with pytest.raises(NotImplementedError, match="only for ErgoForCausalLM"):
            ErgoMxfp8Config.from_config(U.RELEASED_CONFIG["quantization_config"])
    finally:
        ErgoMxfp8Config.set_configs(None)
