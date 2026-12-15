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
"""MiniCPM5 MoE (openbmb/MiniCPM5-15B-A2.5B) on TPU; see README.md.

Kept import-free: `register()` runs at plugin load in every process, and the
registry imports `model` lazily by its module path. The HF config class is
registered by `models/vllm.register_models()`, which may import transformers.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.minicpm5_15b_a25b.config import (
        ARCHITECTURES,
        TPUMiniCPM5Config,
    )

    for architecture in ARCHITECTURES:
        ModelRegistry.register_model(
            architecture,
            "vllm_torchtpu.models.minicpm5_15b_a25b.model:MiniCPM5MoEForCausalLM",
        )
        MODELS_CONFIG_MAP[architecture] = TPUMiniCPM5Config
