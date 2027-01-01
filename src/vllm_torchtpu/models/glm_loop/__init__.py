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
"""GLM-Loop inference on TPU.

Kept import-free: ``register()`` runs at plugin load in every process, and the
registry imports model modules lazily by their module paths.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.glm_loop.entry import TPUGlmLoopConfig

    ModelRegistry.register_model(
        "GlmLoopForCausalLM",
        "vllm_torchtpu.models.glm_loop.model:GlmLoopForCausalLM",
    )
    ModelRegistry.register_model(
        "GlmLoopForConditionalGeneration",
        "vllm_torchtpu.models.glm_loop.model:GlmLoopForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "GlmLoopMTPModel",
        "vllm_torchtpu.models.glm_loop.mtp:GlmLoopMTP",
    )
    for architecture in ("GlmLoopForCausalLM", "GlmLoopForConditionalGeneration"):
        MODELS_CONFIG_MAP[architecture] = TPUGlmLoopConfig
