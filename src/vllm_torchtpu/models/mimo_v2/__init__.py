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
# vLLM renames MiMoV2ForCausalLM to MiMoV2OmniForCausalLM when the config
# has a vision_config (MimoV2ModelArchConfigConvertor); serve the omni
# checkpoints' text backbone under both names.
ARCHITECTURES = ("MiMoV2ForCausalLM", "MiMoV2OmniForCausalLM")
# `patch.py`'s fp8 store_dtype=mxfp4 support, declared here so the directory
# owns its registration.
_PATCH_TARGET = "vllm_torchtpu.models.mimo_v2.patch:maybe_patch_mimo_v2"


def register() -> None:
    """Register the model, and add `patch.py`'s callback to the TPU patch
    registry once per process.

    It runs at plugin load, before the `platform_activation` and `model_load`
    stages that apply the callback; `patch_registry` imports only the standard
    library.
    """
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu import patch_registry

    for architecture in ARCHITECTURES:
        ModelRegistry.register_model(architecture, _MODEL)

    if any(p.target == _PATCH_TARGET for p in patch_registry.PATCHES):
        return
    patch = patch_registry.Patch(
        _PATCH_TARGET, ("platform_activation", "model_load"), model_config=True
    )
    # `apply()` reads the module's PATCHES on every call. The shared literal is
    # inferred as a fixed-length tuple, hence the ignore.
    patches = (*patch_registry.PATCHES, patch)
    patch_registry.PATCHES = patches  # pyrefly: ignore[bad-assignment]
