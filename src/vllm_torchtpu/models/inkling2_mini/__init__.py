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
"""thinkingmachines/Inkling-2-Mini: the supported model package (see README.md).

Kept import-free: ``register()`` runs at plugin load in every process. The HF
config classes and the ``inkling2_loop`` quant config import transformers and
JAX, so ``models/vllm.register_models()`` registers them.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.inkling2_mini.config import TPUInkling2LoopConfig

    # The checkpoint declares the vision-language architecture; the text-only
    # model serves it and skips the vision tower's and MTP weights.
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_torchtpu.models.inkling2_mini.model:Inkling2LoopForConditionalGeneration",
    )
    MODELS_CONFIG_MAP["Inkling2LoopForConditionalGeneration"] = TPUInkling2LoopConfig
