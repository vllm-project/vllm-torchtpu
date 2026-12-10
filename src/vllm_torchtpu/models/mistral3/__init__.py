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
"""Mistral 3 checkpoints (`Mistral3ForConditionalGeneration`) on TPU (see README.md).

vLLM registers the architecture itself; `register()` adds only the config hook
in `config.py`, imported inside the function so plugin load stays import-free.
"""

# Ministral 3's Hugging Face config.json, as the multimodal wrapper and as a
# text-only checkpoint.
_ARCHITECTURES = ("Mistral3ForConditionalGeneration", "Ministral3ForCausalLM")


def register() -> None:
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.mistral3.config import TPUMistral3Config

    for architecture in _ARCHITECTURES:
        MODELS_CONFIG_MAP[architecture] = TPUMistral3Config
