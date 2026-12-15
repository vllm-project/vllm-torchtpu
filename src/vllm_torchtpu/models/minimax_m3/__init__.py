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
"""MiniMax M3 model directory (see README.md).

Import-free, so that `models.register_model_directories()` can call
`register` at plugin load in every process, before vLLM selects a model.
"""

ARCHITECTURES = (
    "MiniMaxM3SparseForCausalLM",
    # The released checkpoint declares the vision-language architecture; the
    # text-only model serves it.
    "MiniMaxM3SparseForConditionalGeneration",
)
_MODEL = "vllm_torchtpu.models.minimax_m3.model:MiniMaxM3SparseForCausalLM"
_SWIGLUOAI_PATCH_TARGET = (
    "vllm_torchtpu.models.minimax_m3.patch:maybe_patch_swigluoai_uninterleave"
)


def register() -> None:
    """Register the MiniMax M3 architectures, their config hook and patch."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.models.minimax_m3.config import TPUMiniMaxM3Config

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
        MODELS_CONFIG_MAP[arch] = TPUMiniMaxM3Config

    if not any(p.target == _SWIGLUOAI_PATCH_TARGET for p in patch_registry.PATCHES):
        patch = patch_registry.Patch(
            _SWIGLUOAI_PATCH_TARGET,
            ("platform_activation", "model_load"),
            model_config=True,
        )
        # `apply()` reads the module's PATCHES on every call. The shared
        # literal is inferred as a fixed-length tuple, hence the ignore.
        patches = (*patch_registry.PATCHES, patch)
        patch_registry.PATCHES = patches  # pyrefly: ignore[bad-assignment]
