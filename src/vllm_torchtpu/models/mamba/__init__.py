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
"""Mamba-2 and Mamba-3 (SISO and MIMO) on TPU.

Kept import-free: ``register()`` runs at plugin load in every process, and the
registry imports ``mamba3`` lazily by its module path.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.mamba.entry import TPUMamba3Config

    ModelRegistry.register_model(
        "Mamba3ForCausalLM", "vllm_torchtpu.models.mamba.mamba3:Mamba3ForCausalLM"
    )
    MODELS_CONFIG_MAP["Mamba3ForCausalLM"] = TPUMamba3Config
