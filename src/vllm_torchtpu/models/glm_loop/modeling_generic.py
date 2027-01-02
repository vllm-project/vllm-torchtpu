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
"""Generic linear GLM-Loop decoder backbone for TPU bring-up.

Adapted from upstream vLLM PR #77220; changes for TPU:
* Sets deterministic ``self.prefix`` for persistent TPU compile caching and
  peer-replayed precompile.
* Collapses text-only 2D MRoPE ``positions`` to 1D via ``normalize_positions``
  and delegates region transitions to ``layers.enter_loop_region``.
* Uses ``layers.GlmLoopSlotBuilder`` with per-anchor Cycle-0 Top-K buffers and
  model-owned ``GlmLoopDualBankMLAAttention`` for later cycles.

Executes the expanded ``P + K*L + C`` effective slot schedule sequentially with
Cycle 1+ weight sharing, region-boundary residual materialization, and learned
``loop_damp_gates``. Kept free of specialized prefill/decode execution branches
so future TPU-tuned backbones (e.g., Folded PP4 prefill or DCP decode under
``models/glm_loop/experimental/``) can sit alongside it cleanly behind
``models/glm_loop/model.py``.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model
from vllm.model_executor.models.utils import PPMissingLayer, make_layers
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.models.glm_loop.layers import (
    GlmLoopCycleState,
    GlmLoopSlotBuilder,
    enter_loop_region,
    normalize_positions,
)
from vllm_torchtpu.models.glm_loop.layout import expand_glm_loop_config


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class GlmLoopModel(DeepseekV2Model):
    """Linear expanded GLM-Loop decoder backbone with region damp gates."""

    loop_damp_gates: nn.ModuleList

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.prefix = prefix or "model"
        config = vllm_config.model_config.hf_text_config
        layout = expand_glm_loop_config(config)
        self.config = config
        self.loop_layout = layout
        self.quant_config = vllm_config.quant_config
        self.device = current_platform.device_type
        self.vocab_size = config.vocab_size
        self.use_mha = False
        self.is_v32 = True

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=f"{self.prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        builder = GlmLoopSlotBuilder(
            vllm_config=vllm_config,
            text_config=config,
            layout=layout,
            shared_buffer=self.topk_indices_buffer,
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            layout.effective_layers,
            builder.build,
            prefix=f"{self.prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.fused_shared_expert_layers: frozenset[int] = frozenset()

        # Replicated BF16 damp gates with bias, one per loop cycle.
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, bias=True) for _ in range(layout.cycles)
        )

    def _enter_region(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        state: GlmLoopCycleState,
    ) -> tuple[torch.Tensor, None]:
        return enter_loop_region(
            self.loop_layout,
            self.loop_damp_gates,
            slot,
            hidden_states,
            residual,
            state,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        positions_1d = normalize_positions(positions)
        hidden_states: torch.Tensor
        residual: torch.Tensor | None
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors.tensors["hidden_states"]
            residual = intermediate_tensors.tensors["residual"]

        layout = self.loop_layout
        state = GlmLoopCycleState()
        aux_hidden_states: list[torch.Tensor] = []

        for slot in range(self.start_layer, self.end_layer):
            if slot in self.aux_hidden_state_layers:
                aux_hidden_states.append(
                    hidden_states + residual if residual is not None else hidden_states
                )
            if slot in layout.region_boundaries:
                hidden_states, residual = self._enter_region(
                    slot, hidden_states, residual, state
                )
            layer = self.layers[slot]
            hidden_states, residual = layer(positions_1d, hidden_states, residual)

        if layout.coda_layers == 0 and state.cycle_input is not None:
            hidden_states, residual = self._enter_region(
                layout.first_coda_slot, hidden_states, residual, state
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": (
                        residual
                        if residual is not None
                        else torch.zeros_like(hidden_states)
                    ),
                }
            )

        if residual is None:
            hidden_states = cast(torch.Tensor, self.norm(hidden_states))
        else:
            hidden_states, _ = cast(
                tuple[torch.Tensor, torch.Tensor], self.norm(hidden_states, residual)
            )

        if aux_hidden_states:
            return hidden_states, aux_hidden_states  # type: ignore[return-value]
        return hidden_states


GlmLoopGenericModel = GlmLoopModel
