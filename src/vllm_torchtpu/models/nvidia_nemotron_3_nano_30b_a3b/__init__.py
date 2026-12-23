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
"""NVIDIA Nemotron-3-Nano-30B-A3B (NemotronH: Mamba-2, MoE and attention layers).

See README.md for what is supported and how to serve it.
"""

_MODEL = (
    "vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.model:NemotronHForCausalLM"
)
# The model's patches (non-gated MoE, RPA decode block), declared here so the
# directory owns its registration.
_PATCH_TARGET = (
    "vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b.patch:maybe_patch_nemotron_h"
)


def register() -> None:
    """Route NemotronH here, register its config hook (`config.py`) and add
    `patch.py`'s callback to the TPU patch registry, once per process.

    It runs at plugin load, before the `platform_activation` and `model_load`
    stages that apply it; `patch_registry` imports only the standard library.
    """
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.nvidia_nemotron_3_nano_30b_a3b import config

    ModelRegistry.register_model("NemotronHForCausalLM", _MODEL)
    MODELS_CONFIG_MAP["NemotronHForCausalLM"] = config.TPUNemotronHForCausalLMConfig

    from vllm_torchtpu import patch_registry

    if any(p.target == _PATCH_TARGET for p in patch_registry.PATCHES):
        return
    patch = patch_registry.Patch(
        _PATCH_TARGET, ("platform_activation", "model_load"), model_config=True
    )
    # `apply()` reads the module's PATCHES on every call. The shared literal is
    # inferred as a fixed-length tuple, hence the ignore.
    patches = (*patch_registry.PATCHES, patch)
    patch_registry.PATCHES = patches  # pyrefly: ignore[bad-assignment]
