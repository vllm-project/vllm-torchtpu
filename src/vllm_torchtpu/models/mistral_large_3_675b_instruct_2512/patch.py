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
"""Serve Mistral Large 3's compressed-tensors NVFP4 layers (`adapter/quantization/`).

The shared compressed-tensors config refuses NVFP4 linears and has no NVFP4
MoE method. When this architecture loads, its linear and MoE method selection
is wrapped (`adapter/quantization/selection.py`) so NVFP4 layers get the
model-owned methods; every other scheme keeps the shared path.
"""

from typing import TYPE_CHECKING

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# Set on VllmCompressedTensorsConfig once both wrappers are installed.
_INSTALLED = "_mistral_large_3_nvfp4_installed"


def _is_mistral_large_3(model_config: "ModelConfig") -> bool:
    from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.model import (
        ARCHITECTURE,
    )

    # A checkpoint with a vision encoder resolves to vLLM's Pixtral wrapper,
    # whose text config keeps MistralLarge3ForCausalLM.
    text_config = getattr(model_config, "hf_text_config", None)
    text_architectures = getattr(text_config, "architectures", None) or ()
    return ARCHITECTURE in (model_config.architecture, *text_architectures)


def maybe_patch_mistral_large_3(
    model_config: "ModelConfig | None" = None,
) -> bool | None:
    if model_config is None or not _is_mistral_large_3(model_config):
        return False

    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        VllmCompressedTensorsConfig,
    )
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa: E501
        VllmCompressedTensorsMoEMethod,
    )
    from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization import (  # noqa: E501
        selection,
    )

    if getattr(VllmCompressedTensorsConfig, _INSTALLED, False):
        return None
    VllmCompressedTensorsConfig.get_quant_method = selection.wrap_get_quant_method(
        VllmCompressedTensorsConfig.get_quant_method
    )
    VllmCompressedTensorsMoEMethod.get_moe_method = staticmethod(
        selection.wrap_get_moe_method(VllmCompressedTensorsMoEMethod.get_moe_method)
    )
    setattr(VllmCompressedTensorsConfig, _INSTALLED, True)
    logger.info(
        "Applied TPU patch: Mistral Large 3 compressed-tensors NVFP4 linear and "
        "MoE methods."
    )
    return None
