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
"""Step-3.5-Flash for TPU: vLLM's `Step3p5ForCausalLM` with its routed-expert
SwiGLU clamp handed to the TPU MoE kernel.

vLLM's model selects the clamped activation for the routed experts of the
layers whose `swiglu_limits` entry is set (layers 43 and 44 of the
checkpoint) by name only, `activation="swiglustep"`, without the limit. The
TPU MoE kernel takes the limit from `FusedMoEConfig.swiglu_limit` when the
weights load (`layers/adapter/fused_moe.py`), so the model sets it from the
config before then. Every other block is the shared one.
"""

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.step3p5 import FusedMoEBlock
from vllm.model_executor.models.step3p5 import (
    Step3p5ForCausalLM as _Step3p5ForCausalLM,
)


class Step3p5ForCausalLM(_Step3p5ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        set_routed_swiglu_limits(self, vllm_config.model_config.hf_config.swiglu_limits)


def set_routed_swiglu_limits(
    model: torch.nn.Module, limits: list[float] | None
) -> None:
    """Give each clamped MoE layer's experts its limit from `swiglu_limits`."""
    for module in model.modules():
        if not isinstance(module, FusedMoEBlock):
            continue
        idx = module.layer_idx
        limit = limits[idx] if limits and idx < len(limits) else None
        if not limit:
            continue
        runner = module.experts
        # One FusedMoEConfig object is shared by the runner and its routed experts. The
        # kernel reads it in process_weights_after_loading; a later config swap
        # (RoutedExperts._set_moe_config, elastic EP) would not carry the limit.
        runner.moe_config.swiglu_limit = float(limit)
        runner.routed_experts.swiglu_limit = float(limit)
