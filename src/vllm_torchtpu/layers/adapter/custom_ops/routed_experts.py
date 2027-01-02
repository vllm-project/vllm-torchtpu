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
"""Out-of-tree (OOT) RoutedExperts: a placed layer's slot count before its
weights are allocated."""

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_torchtpu.layers.adapter import expert_placement


@RoutedExperts.register_oot
class VllmRoutedExperts(RoutedExperts):
    """vLLM builds every MoE layer's experts as ``RoutedExperts(...)`` unless a
    model passes its own ``routed_experts_cls`` (the swap is keyed by class
    name, as for ``VllmMoERunner``). Under a ``TPU_EXPERT_PLACEMENT`` table
    with copy slots, a placed layer holds its primaries and then its copies:
    the count is set here, before ``create_weights`` allocates them, and
    ``expert_placement.apply`` builds the layer's expert map."""

    def __init__(
        self,
        layer_name: str,
        params_dtype: torch.dtype,
        moe_config: FusedMoEConfig,
        quant_config: QuantizationConfig | None,
        expert_map_manager: ExpertMapManager,
        **kwargs: Any,
    ):
        slots = expert_placement.copy_slots(layer_name)
        if slots is not None:
            moe_config.num_local_experts = slots
            expert_map_manager._local_num_experts = slots
        super().__init__(
            layer_name,
            params_dtype,
            moe_config,
            quant_config,
            expert_map_manager,
            **kwargs,
        )
