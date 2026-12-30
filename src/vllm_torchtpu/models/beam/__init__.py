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
"""Reflection Beam on TPU.

Kept import-free: ``register()`` runs at plugin load in every process, and the
registry imports ``model`` lazily by its module path.
"""


def register() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.beam.config import TPUBeamConfig

    # Over upstream's BeamForCausalLM, which runs CUDA-only kernels.
    ModelRegistry.register_model(
        "BeamForCausalLM", "vllm_torchtpu.models.beam.model:BeamForCausalLM"
    )
    MODELS_CONFIG_MAP["BeamForCausalLM"] = TPUBeamConfig
    # Over upstream's CUDA-only entry for the Beam DFlash2 drafter.
    ModelRegistry.register_model(
        "DFlash2BeamDraftModel",
        "vllm_torchtpu.models.beam.dflash2:DFlash2BeamForCausalLM",
    )
