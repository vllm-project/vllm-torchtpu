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
"""NVFP4 method selection wrapped around the shared compressed-tensors one.

Each wrapper returns this directory's NVFP4 method for an NVFP4 layer and
calls the shared selection for every other layer; `patch.py` installs them.
"""

from collections.abc import Callable
from typing import Any

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    VllmCompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
    VllmCompressedTensorsW4A4Nvfp4LinearMethod,
)


def wrap_get_quant_method(get_quant_method: Callable[..., Any]) -> Callable[..., Any]:
    """`VllmCompressedTensorsConfig.get_quant_method` with NVFP4 linears."""

    def nvfp4_get_quant_method(self, layer, prefix):
        # Ignored layers have no scheme dict. NVFP4 and FP8 weights are
        # disjoint, so the shared FP8 branch never sees these layers.
        if isinstance(layer, LinearBase):
            scheme_dict = self.get_scheme_dict(layer, prefix)
            if scheme_dict and self._is_nvfp4_format(scheme_dict.get("weights")):
                return VllmCompressedTensorsW4A4Nvfp4LinearMethod(
                    self, self.get_linear_config(layer)
                )
        return get_quant_method(self, layer, prefix)

    return nvfp4_get_quant_method


def wrap_get_moe_method(get_moe_method: Callable[..., Any]) -> Callable[..., Any]:
    """`VllmCompressedTensorsMoEMethod.get_moe_method` with NVFP4 MoE."""

    def nvfp4_get_moe_method(quant_config, layer, layer_name):
        # Same lookup as the shared method: down_proj's scheme decides, and
        # mixed gate/up/down schemes fall through to its ValueError.
        if isinstance(layer, RoutedExperts):
            quant_config._add_fused_moe_to_target_scheme_map()
            *others, scheme_dict = [
                quant_config.get_scheme_dict(layer, f"{layer_name}.0.{proj}")
                for proj in ("gate_proj", "up_proj", "down_proj")
            ]
            if (
                scheme_dict
                and all(other == scheme_dict for other in others)
                and quant_config._is_nvfp4_format(scheme_dict.get("weights"))
            ):
                return VllmCompressedTensorsW4A4Nvfp4MoEMethod(
                    quant_config, quant_config.get_moe_config(layer)
                )
        return get_moe_method(quant_config, layer, layer_name)

    return nvfp4_get_moe_method
