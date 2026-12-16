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
"""The Gemma 4 config hook that vLLM runs while it builds `VllmConfig`."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import vllm.model_executor.models.config as models_config_mod
from vllm.config import VllmConfig

import vllm_torchtpu.models.vllm as tpu_models


@pytest.mark.parametrize(
    "requested,expected,warned",
    [("data", "weights", True), ("weights", "weights", False)],
)
def test_gemma4_encoder_runs_with_weights_tp_mode(
    monkeypatch, requested, expected, warned
):
    monkeypatch.setattr(
        models_config_mod,
        "MODELS_CONFIG_MAP",
        dict(models_config_mod.MODELS_CONFIG_MAP),
    )
    tpu_models.register_models()
    multimodal_config = SimpleNamespace(mm_encoder_tp_mode=requested)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Gemma4ForConditionalGeneration",
            config_updated=False,
            is_hybrid=False,
            convert_type="none",
            multimodal_config=multimodal_config,
            # No layers, so the upstream hook keeps the attention backend.
            model_arch_config=SimpleNamespace(total_num_hidden_layers=0),
            hf_text_config=SimpleNamespace(),
        )
    )

    with patch.object(tpu_models.logger, "warning_once") as warning_once:
        VllmConfig.try_verify_and_update_config(vllm_config)

    assert multimodal_config.mm_encoder_tp_mode == expected
    assert warning_once.called is warned
