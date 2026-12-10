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
"""Qwen3.5 MoE on TPU.

Kept import-free: ``register()`` runs at plugin load in every process. The
model itself is still registered from ``models/vllm``; this directory adds
only its config hooks.
"""


def register() -> None:
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.qwen3_5 import config

    MODELS_CONFIG_MAP["Qwen3_5MoeForConditionalGeneration"] = (
        config.TPUQwen3_5MoeForConditionalGenerationConfig
    )
    MODELS_CONFIG_MAP["Qwen3_5MoeForCausalLM"] = config.TPUQwen3_5MoeForCausalLMConfig
