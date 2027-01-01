# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""GLM-Loop MTP drafter decoupling physical MTP layer from logical loop slots.

Adapted from upstream vLLM PR #77220; changes for TPU:
* Sets deterministic ``self.prefix`` before ``super().__init__`` for persistent
  compile caching and to avoid ``static_forward_context`` layer-name collisions
  with the expanded target backbone.
* Collapses 2D text-only MRoPE ``positions`` to 1D and filters visual/gate keys.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import torch
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.models.deepseek_mtp import DeepSeekMTP

from vllm_torchtpu.models.glm_loop.layers import normalize_positions
from vllm_torchtpu.models.glm_loop.layout import normalize_glm_loop_weight_name
from vllm_torchtpu.models.glm_loop.weights import filter_glm_loop_mtp_weights


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "hidden_states": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class GlmLoopMTP(DeepSeekMTP):
    """GLM-Loop MTP drafter reusing ``DeepSeekMTP``.

    ``SpeculativeConfig.hf_config_override`` restores ``num_hidden_layers`` on
    ``draft_model_config.hf_config`` to the physical decoder layer count, so
    ``mtp_start_layer_idx`` equals that physical count and loads the physical
    MTP layer weights while consuming hidden states from the target's final
    effective slot.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        resolved_prefix = prefix or "mtp"
        # Set self.prefix before super().__init__ so both DeepSeekMTP's and
        # GlmLoopMTP's @support_torch_compile wrappers receive a deterministic
        # compile_prefix for persistent on-disk caching and peer replay.
        object.__setattr__(self, "prefix", resolved_prefix)
        # Target model_config has expanded 106 layers (logical slots 0..105);
        # physical MTP layer 78 would collide with target logical slot 78 in
        # vLLM's shared static_forward_context if prefix="" is used. Namespace
        # the draft attention/indexer registrations under "mtp" (while keeping
        # nn.Module weight names under model.layers.78.* for load_weights).
        super().__init__(
            vllm_config=replace(vllm_config, model_config=draft_model_config),
            prefix=resolved_prefix,
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        positions_1d = normalize_positions(positions)
        return super().forward(
            input_ids=input_ids,
            positions=positions_1d,
            hidden_states=hidden_states,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            spec_step_idx=spec_step_idx,
        )

    @staticmethod
    def _normalize_weight_name(name: str) -> str:
        return normalize_glm_loop_weight_name(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(filter_glm_loop_mtp_weights(weights))
