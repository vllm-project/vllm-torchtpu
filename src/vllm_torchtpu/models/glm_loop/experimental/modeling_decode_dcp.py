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
"""Dedicated TP2/DCP2 x DP16/EP32 (and PP1) Decode backbone for GLM-Loop.

Runs prelude, looped Cycle-0/Cycle-1, and coda decoder layers for PP1 Decode.
Cycle-0 layers export ephemeral gathered-KV tensors (``EphemeralGkv``) directly
into a local SSA map consumed by their Cycle-1 twins when the compiled token
bucket satisfies ``T <= plan.decode_gkv_max_tokens``.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model
from vllm.model_executor.models.utils import make_layers
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

import vllm_torchtpu.envs as envs  # experimental-env-read: GKV sharing toggle
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMLAAttention,
    VllmTPUMultiHeadLatentAttentionWrapper,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.decode_dcp_mla import (
    DecodeDCPCycle0MLAAttention,
    DecodeDCPCycle1MLAAttention,
    DecodeDCPStandardMLAAttention,
    forward_decode_cycle0_mla_wrapper,
    forward_decode_cycle1_mla_wrapper,
    forward_decode_standard_mla_wrapper,
)
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import EphemeralGkv
from vllm_torchtpu.models.glm_loop.experimental.plan import (
    GlmLoopPlan,
    resolve_glm_loop_plan,
)
from vllm_torchtpu.models.glm_loop.layers import (
    GlmLoopCycleState,
    GlmLoopSlotBuilder,
    enter_loop_region,
    normalize_positions,
)
from vllm_torchtpu.models.glm_loop.layout import expand_glm_loop_config


def _mla_wrapper_of(layer: nn.Module) -> Any:
    self_attn = getattr(layer, "self_attn", None)
    return getattr(self_attn, "mla_attn", None)


def _mla_core_of(layer: nn.Module) -> Any:
    wrapper = _mla_wrapper_of(layer)
    return getattr(wrapper, "mla_attn", None)


def _forward_decode_standard_layer(
    layer: nn.Module,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a Prelude, Coda, or non-exporting Cycle-0 Decode slot."""
    core = _mla_core_of(layer)
    if not isinstance(core, DecodeDCPStandardMLAAttention):
        return layer(positions, hidden_states, residual)
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states = forward_decode_standard_mla_wrapper(
        layer.self_attn.mla_attn, positions, hidden_states
    )
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    hidden_states = layer.mlp(hidden_states)
    return hidden_states, residual


def _forward_decode_cycle0_layer(
    layer: nn.Module,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, EphemeralGkv | None]:
    """Run a Cycle-0 decoder slot, exporting SSA ``EphemeralGkv``."""
    core = _mla_core_of(layer)
    if not isinstance(core, DecodeDCPCycle0MLAAttention):
        hidden_states, residual = layer(positions, hidden_states, residual)
        return hidden_states, residual, None
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states, ephemeral_gkv = forward_decode_cycle0_mla_wrapper(
        layer.self_attn.mla_attn, positions, hidden_states
    )
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    hidden_states = layer.mlp(hidden_states)
    return hidden_states, residual, ephemeral_gkv


def _forward_decode_cycle1_layer(
    layer: nn.Module,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    prefix_gkv: EphemeralGkv | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a Cycle-1 decoder slot, passing SSA ``prefix_gkv`` explicitly."""
    core = _mla_core_of(layer)
    if not isinstance(core, DecodeDCPCycle1MLAAttention):
        return layer(positions, hidden_states, residual)
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states = forward_decode_cycle1_mla_wrapper(
        layer.self_attn.mla_attn,
        positions,
        hidden_states,
        prefix_gkv=prefix_gkv,
    )
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    hidden_states = layer.mlp(hidden_states)
    return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class GlmLoopDecodeDCPModel(DeepseekV2Model):
    """Dedicated PP1 Decode backbone (TP2/DCP2 x DP16/EP32 + MTP5 and DCP=1)."""

    loop_damp_gates: nn.ModuleList

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        plan: GlmLoopPlan | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.prefix = prefix or "model"
        self.plan = plan or resolve_glm_loop_plan(vllm_config)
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
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=f"{self.prefix}.embed_tokens",
        )

        fused_dual_bank = self.plan.fused_decode_dual_bank
        dcp_window_split = self.plan.dcp_window_split

        def _bind_decode_cycle1(
            dst_mla: VllmTPUMLAAttention,
            *,
            source_mla: VllmTPUMLAAttention,
            window_size: int,
            swa_kv_cache: bool,
            dcp_sharded: bool,
        ) -> DecodeDCPCycle1MLAAttention:
            return DecodeDCPCycle1MLAAttention.bind(
                dst_mla,
                source_mla=source_mla,
                window_size=window_size,
                swa_kv_cache=swa_kv_cache,
                dcp_sharded=dcp_sharded,
                fused_dual_bank=fused_dual_bank,
                dcp_window_split=dcp_window_split,
            )

        slot_builder = GlmLoopSlotBuilder(
            vllm_config=vllm_config,
            text_config=config,
            layout=layout,
            shared_buffer=self.topk_indices_buffer,
            bind_later_cycle_mla=_bind_decode_cycle1,
        )

        def _build_decode_slot(prefix: str) -> nn.Module:
            slot = int(prefix.rsplit(".", 1)[-1])
            layer = slot_builder.build(prefix)
            wrapper = _mla_wrapper_of(layer)
            core = _mla_core_of(layer)
            if isinstance(core, VllmTPUMLAAttention) and not isinstance(
                core, DecodeDCPCycle1MLAAttention
            ):
                if isinstance(wrapper, VllmTPUMultiHeadLatentAttentionWrapper):
                    is_shared_indexer = bool(
                        wrapper.is_sparse
                        and (wrapper.indexer is None or wrapper.skip_topk)
                        and not wrapper.gate_is_fused
                        and wrapper.kimi_preprocess is None
                    )
                    fused_qkv_a_proj = wrapper.fused_qkv_a_proj
                    q_lora_rank = wrapper.q_lora_rank
                else:
                    is_shared_indexer = False
                    fused_qkv_a_proj = None
                    q_lora_rank = None
                if layout.is_cycle0_slot(slot):
                    DecodeDCPCycle0MLAAttention.bind(
                        core,
                        fused_qkv_a_proj=fused_qkv_a_proj,
                        q_lora_rank=q_lora_rank,
                        is_shared_indexer=is_shared_indexer,
                    )
                else:
                    DecodeDCPStandardMLAAttention.bind(
                        core,
                        fused_qkv_a_proj=fused_qkv_a_proj,
                        q_lora_rank=q_lora_rank,
                        is_shared_indexer=is_shared_indexer,
                    )
            return layer

        self.start_layer, self.end_layer, self.layers = make_layers(
            layout.effective_layers,
            _build_decode_slot,
            prefix=f"{self.prefix}.layers",
        )
        self.alias_sources: dict[int, int] = dict(layout.alias_pairs)
        self._share_gather_kv: bool = self.plan.share_gather_kv
        self._decode_gkv_max_tokens: int = self.plan.decode_gkv_max_tokens

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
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
    ) -> torch.Tensor:
        del intermediate_tensors
        positions_1d = normalize_positions(positions)
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.embed_input_ids(input_ids)
        residual: torch.Tensor | None = None

        layout = self.loop_layout
        state = GlmLoopCycleState()
        aux_hidden_states: list[torch.Tensor] = []
        cycle0_gkv: dict[int, EphemeralGkv] = {}
        # Static per compiled token bucket T (e.g. T <= 160 -> branch-free HLO).
        export_gkv = (
            self._share_gather_kv
            and bool(
                envs.TPU_GLM_LOOP_SHARE_GATHER_KV  # experimental-env-read: GKV toggle
            )
            and positions_1d.shape[0] <= self._decode_gkv_max_tokens
        )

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
            if export_gkv and layout.is_cycle0_slot(slot):
                hidden_states, residual, gkv = _forward_decode_cycle0_layer(
                    layer, positions_1d, hidden_states, residual
                )
                if gkv is not None:
                    cycle0_gkv[slot] = gkv
            elif (src_slot := self.alias_sources.get(slot)) is not None:
                hidden_states, residual = _forward_decode_cycle1_layer(
                    layer,
                    positions_1d,
                    hidden_states,
                    residual,
                    prefix_gkv=cycle0_gkv.get(src_slot),
                )
            else:
                hidden_states, residual = _forward_decode_standard_layer(
                    layer, positions_1d, hidden_states, residual
                )

        if layout.coda_layers == 0 and state.cycle_input is not None:
            hidden_states, residual = self._enter_region(
                layout.first_coda_slot, hidden_states, residual, state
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
