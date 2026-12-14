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
"""Compressed-tensors NVFP4 MoE on TPU; see ``compressed_tensors_w4a4_nvfp4``."""

from types import SimpleNamespace
from typing import Any

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)

from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod
from vllm_torchtpu.models.mistral_large_3_675b_instruct_2512.adapter.quantization.compressed_tensors_w4a4_nvfp4 import (  # noqa: E501
    NVFP4_GROUP_SIZE,
    drop_parameters,
    global_scale_to_multiplier,
    mark_unloaded,
    rename_parameter,
    require_loaded,
)


class VllmCompressedTensorsW4A4Nvfp4MoEMethod(VllmNvfp4MoEMethod):
    """Compressed-tensors NVFP4 MoE on TPU (W4A16 GMM, or opt-in W4A8 fused EP)."""

    def __init__(self, quant_config: Any, moe_config):
        # The parent reads only the group size from its ModelOpt config.
        modelopt_view = SimpleNamespace(group_size=NVFP4_GROUP_SIZE)
        # pyrefly: ignore[bad-argument-type]
        super().__init__(modelopt_view, moe_config)
        self.quant_config = quant_config

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        CompressedTensorsW4A4Nvfp4MoEMethod.create_weights(
            self,  # pyrefly: ignore[bad-argument-type]
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        for name in ("w13_weight_global_scale", "w2_weight_global_scale"):
            mark_unloaded(layer, name)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for name in ("w13_weight_global_scale", "w2_weight_global_scale"):
            require_loaded(layer, name)
        rename_parameter(layer, "w13_weight_packed", "w13_weight")
        rename_parameter(layer, "w2_weight_packed", "w2_weight")
        # w13 keeps separate w1/w3 global scales ([E, 2]); the TPU path scales
        # each half by its own.
        global_scale_to_multiplier(
            layer, "w13_weight_global_scale", "w13_weight_scale_2"
        )
        global_scale_to_multiplier(layer, "w2_weight_global_scale", "w2_weight_scale_2")
        drop_parameters(layer, "w13_input_global_scale", "w2_input_global_scale")
        super().process_weights_after_loading(layer)
