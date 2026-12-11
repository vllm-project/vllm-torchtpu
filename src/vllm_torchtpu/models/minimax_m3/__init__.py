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
"""MiniMax-M3.1-Flash TPU model directory.

Kept import-free: `register()` imports only vLLM's registries and lightweight
config checks, referencing model classes lazily by `"module:Class"` paths.
"""

from __future__ import annotations

_CAUSAL_LM = "vllm_torchtpu.models.minimax_m3.model:MiniMaxM3SparseForCausalLM"
_COND_GEN = (
    "vllm_torchtpu.models.minimax_m3.model:MiniMaxM3SparseForConditionalGeneration"
)


def register() -> None:
    """Register MiniMax-M3.1 architectures and config hooks with vLLM."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.minimax_m3.config import TPUMiniMaxM3Config

    ModelRegistry.register_model("MiniMaxM3SparseForCausalLM", _CAUSAL_LM)
    ModelRegistry.register_model("MiniMaxM3SparseForConditionalGeneration", _COND_GEN)

    MODELS_CONFIG_MAP["MiniMaxM3SparseForCausalLM"] = TPUMiniMaxM3Config
    MODELS_CONFIG_MAP["MiniMaxM3SparseForConditionalGeneration"] = TPUMiniMaxM3Config
