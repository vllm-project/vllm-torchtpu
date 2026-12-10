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
"""MiMo-V2 (MiMoV2ForCausalLM): the MiMo-V2.x Flash and Pro text backbone."""

_MODEL = "vllm_torchtpu.models.mimo_v2.model:MiMoV2ForCausalLM"


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.mimo_v2.config import TPUMiMoV2Config

    # vLLM renames MiMoV2ForCausalLM to MiMoV2OmniForCausalLM when the config
    # has a vision_config (MimoV2ModelArchConfigConvertor); serve the omni
    # checkpoints' text backbone under both names.
    for architecture in ("MiMoV2ForCausalLM", "MiMoV2OmniForCausalLM"):
        ModelRegistry.register_model(architecture, _MODEL)
        MODELS_CONFIG_MAP[architecture] = TPUMiMoV2Config
