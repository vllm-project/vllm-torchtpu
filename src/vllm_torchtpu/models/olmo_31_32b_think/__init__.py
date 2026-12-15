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
"""OLMo 3 text models (`Olmo3ForCausalLM`) on TPU.

Kept import-free: ``register()`` runs at plugin load in every process, and the
registry imports ``model`` lazily by its module path.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.olmo_31_32b_think.config import TPUOlmo3Config

    # Over upstream's Transformers-backend mapping for this architecture.
    ModelRegistry.register_model(
        "Olmo3ForCausalLM",
        "vllm_torchtpu.models.olmo_31_32b_think.model:Olmo3ForCausalLM",
    )
    MODELS_CONFIG_MAP["Olmo3ForCausalLM"] = TPUOlmo3Config
