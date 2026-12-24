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
"""GLM-5.4 Loop Transformer text-only model on vLLM TorchTPU (Route A).

Reuses GLM-5.2 / DeepseekV2 building blocks (``DeepseekV2DecoderLayer``,
``DeepseekV2MLAAttention``, ``DeepseekV2MoE``, ``DeepseekV2MLP``,
``VllmTPUMultiHeadLatentAttentionWrapper``, ``VllmTPUMLAAttention``) while
adding:

* Expanded 78 -> 106 slot schedule with Cycle 1 weight sharing and independent
  Cycle 1 KV cache instances.
* Dedicated ``topk_indices_buffer`` per Cycle 0 full-indexer anchor slot so
  Cycle 1 slots reuse Cycle 0's Top-K indices without clobbering.
* Region-boundary residual materialization and learned ``loop_damp_gates``.
* Physical-to-logical weight remapping with text-only ``model.visual.*`` skip.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2ForCausalLM,
    DeepseekV2MLAAttention,
    DeepseekV2Model,
    DeepseekV2MoE,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
    run_shared_expert_overlap_decoder_layer,
)
from vllm_torchtpu.models.vllm.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.vllm.glm_loop.layout import (
    GlmLoopLayout,
    GlmLoopPPPlan,
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    remap_glm_loop_weight_name,
    resolve_glm_loop_pp_plan,
)

# IntermediateTensors key carrying the cycle-entry residual stream across loop
# stages (e.g. PP1 -> PP2 on the final loop cycle so PP2 applies the final damp
# gate before handing off to PP3).
CYCLE_INPUT_KEY = "glm_loop_cycle_input"


def _normalize_positions(positions: torch.Tensor) -> torch.Tensor:
    """Text-only MRoPE collapses identical [3, T] axes to [T]."""
    return positions[0] if positions.ndim == 2 else positions


class GlmLoopLaterCycleMLAAttention(nn.Module):
    """Later-cycle MLA attention sharing projection weights with Cycle 0.

    Owns an independent ``VllmTPUMLAAttention`` (and therefore KV cache and
    ``layer_name``) configured for Dual-Bank Attention:
    - Bank A reads Cycle 0's Full KV Cache using Cycle 0's Top-K indices.
    - Bank B writes/reads Cycle 1's causal SWA-128 KV Cache.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        source: DeepseekV2MLAAttention,
        prefix: str,
        topk_indices_buffer: torch.Tensor,
        window: int,
    ) -> None:
        super().__init__()
        self.hidden_size = source.hidden_size
        self.qk_nope_head_dim = source.qk_nope_head_dim
        self.qk_rope_head_dim = source.qk_rope_head_dim
        self.qk_head_dim = source.qk_head_dim
        self.v_head_dim = source.v_head_dim
        self.q_lora_rank = source.q_lora_rank
        self.kv_lora_rank = source.kv_lora_rank
        self.num_heads = source.num_heads
        self.num_local_heads = source.num_local_heads
        self.scaling = source.scaling
        self.max_position_embeddings = source.max_position_embeddings
        self.is_v32 = source.is_v32

        # Share every weight-holding projection module from the Cycle 0 pair.
        if self.q_lora_rank is not None:
            self.fused_qkv_a_proj = source.fused_qkv_a_proj
            self.q_a_layernorm = source.q_a_layernorm
            self.q_b_proj = source.q_b_proj
            self.kv_a_proj_with_mqa = None
            self.q_proj = None
        else:
            self.kv_a_proj_with_mqa = source.kv_a_proj_with_mqa
            self.q_proj = source.q_proj
            self.fused_qkv_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
        self.kv_a_layernorm = source.kv_a_layernorm
        self.kv_b_proj = source.kv_b_proj
        self.o_proj = source.o_proj
        self.rotary_emb = source.rotary_emb
        self.indexer = None
        self.indexer_rope_emb = None

        mla_modules = MLAModules(
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=self.rotary_emb,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa,
            q_a_layernorm=self.q_a_layernorm,
            q_b_proj=self.q_b_proj,
            q_proj=self.q_proj,
            indexer=None,
            indexer_rotary_emb=None,
            is_sparse=True,
            topk_indices_buffer=topk_indices_buffer,
        )

        # Build independent TPU wrapper + independent VllmTPUMLAAttention.
        self.mla_attn = MultiHeadLatentAttentionWrapper(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            mla_modules,
            vllm_config.cache_config,
            vllm_config.quant_config,
            prefix,
            skip_topk=True,
        )

        # Configure Dual-Bank links and KV cache group attributes on our own
        # VllmTPUMLAAttention instance.
        src_mla = source.mla_attn.mla_attn
        dst_mla = self.mla_attn.mla_attn
        dst_mla.loop_source_layer_name = src_mla.layer_name
        # Non-submodule reference so Cycle 0 owns W_UK_T/W_UV extraction first
        # and Cycle 1 aliases the processed weights without re-reading kv_b_proj.
        dst_mla.__dict__["loop_source_mla_attn"] = src_mla
        dst_mla.loop_swa_window = window

        kv_options = GlmLoopKVCacheOptions.from_vllm_config(vllm_config)
        dst_mla.sliding_window = window if kv_options.swa else None
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        # Keep later-cycle window KV replicated under DCP so SlidingWindowManager
        # works natively and Bank B merges on DCP rank 0 before dcp_combine.
        dst_mla.dcp_sharded = dcp_size <= 1

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states, llama_4_scaling)


class GlmLoopLaterCycleDecoderLayer(nn.Module):
    """Decoder slot for loop cycles >= 1.

    Shares ``input_layernorm``, ``post_attention_layernorm``, ``mlp``, and MLA
    projection weights with its paired Cycle 0 ``DeepseekV2DecoderLayer``, and
    owns an independent ``GlmLoopLaterCycleMLAAttention`` (and KV cache).
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        source: DeepseekV2DecoderLayer,
        topk_indices_buffer: torch.Tensor,
        window: int,
    ) -> None:
        super().__init__()
        self.hidden_size = source.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.use_mha = False
        self.use_sequence_parallel_moe = False
        self.routed_scaling_factor = source.routed_scaling_factor

        assert isinstance(source.self_attn, DeepseekV2MLAAttention)
        self.self_attn = GlmLoopLaterCycleMLAAttention(
            vllm_config=vllm_config,
            source=source.self_attn,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            window=window,
        )
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        self.mlp = source.mlp

    def _forward_impl(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions, hidden_states, llama_4_scaling)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return run_shared_expert_overlap_decoder_layer(
            self,
            self._forward_impl,
            positions,
            hidden_states,
            residual,
            llama_4_scaling,
        )


@dataclass
class _GlmLoopState:
    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


class _GlmLoopSlotBuilder:
    """Constructs effective slots with per-anchor Top-K buffers.

    Under Looping PP (``pp_plan.is_looping_pp``), only this stage's owned slots
    are built, with every Cycle 0 anchor (and any incoming shared-indexer
    prefix on a loop stage) given a dedicated local buffer reused by later
    cycles on the same stage.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        text_config: Any,
        layout: GlmLoopLayout,
        shared_buffer: torch.Tensor,
        pp_plan: GlmLoopPPPlan | None = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.text_config = text_config
        self.layout = layout
        self.pp_plan = pp_plan
        self.pattern: str = text_config.index_topk_pattern
        self.window: int = text_config.loop_swa_window
        self.shared_buffer = shared_buffer
        self.alias_sources = dict(layout.alias_pairs)
        self.sources: dict[int, DeepseekV2DecoderLayer] = {}
        self.slot_buffers: dict[int, torch.Tensor] = {}
        self.incoming_cycle0_buffer: torch.Tensor | None = None
        if (
            pp_plan is not None
            and pp_plan.is_loop_stage
            and (in_hop := pp_plan.incoming_hop(0)) is not None
            and in_hop.carries_topk
        ):
            # Dedicated buffer for leading 'S' slots on a loop stage (e.g.
            # L40..41 on PP2 inheriting L38's Top-K from PP1). Keeping it
            # distinct from shared_buffer ensures Cycle 1 on this stage reuses
            # the exact saved Cycle 0 Top-K without re-transferring from PP1.
            self.incoming_cycle0_buffer = torch.full_like(shared_buffer, -1)
            self.current_buffer = self.incoming_cycle0_buffer
        else:
            self.current_buffer = shared_buffer

    def build(self, prefix: str) -> nn.Module:
        slot = int(prefix.rsplit(".", 1)[-1])
        layout = self.layout

        if slot in self.alias_sources:
            src_slot = self.alias_sources[slot]
            return GlmLoopLaterCycleDecoderLayer(
                vllm_config=self.vllm_config,
                prefix=prefix,
                source=self.sources[src_slot],
                topk_indices_buffer=self.slot_buffers[src_slot],
                window=self.window,
            )

        if (
            slot == layout.first_coda_slot
            and (layout.first_loop_end - 1) in self.slot_buffers
        ):
            self.current_buffer = self.slot_buffers[layout.first_loop_end - 1]

        buffer = self.current_buffer
        if self.pattern[slot] == "F":
            # Every Cycle 0 full-indexer anchor owns a dedicated buffer so
            # subsequent anchors do not overwrite its Top-K before Cycle 1 runs.
            buffer = (
                torch.full_like(self.shared_buffer, -1)
                if layout.is_cycle0_slot(slot)
                else self.shared_buffer
            )
            self.current_buffer = buffer

        layer = DeepseekV2DecoderLayer(
            vllm_config=self.vllm_config,
            prefix=prefix,
            config=self.text_config,
            topk_indices_buffer=buffer,
        )
        if layout.is_cycle0_slot(slot):
            self.sources[slot] = layer
            self.slot_buffers[slot] = buffer
        return layer


class _GlmLoopStagePassBase(nn.Module):
    """Shared base for compiled cycle passes on multi-pass looping PP stages.

    Holds non-owning references (via ``__dict__``) to the parent model's layer
    and damp-gate modules so ``named_parameters()`` and ``AutoWeightsLoader``
    only see the canonical ``model.layers.*`` and ``model.loop_damp_gates.*``
    names without duplicate prefixes.

    Each cycle pass uses a distinct concrete subclass with its own ``forward``
    method so vLLM's AOT compile cache (keyed by ``_model_hash_key(forward)``)
    keeps Cycle 0 and Cycle 1 artifacts strictly separate.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str,
        parent: GlmLoopModel,
        pass_idx: int,
        start_slot: int,
        end_slot: int,
    ) -> None:
        # Set self.prefix before nn.Module/TorchCompileWithNoGuardsWrapper init
        # so compile_prefix isolation uses this deterministic pass prefix.
        object.__setattr__(self, "prefix", prefix)
        super().__init__()
        self.__dict__["_parent"] = parent
        self.pass_idx = pass_idx
        self.start_slot = start_slot
        self.end_slot = end_slot
        self.is_first_loop_stage = parent.pp_loop_plan.is_first_loop_stage
        self.is_last_loop_stage = parent.pp_loop_plan.is_last_loop_stage
        self.is_final_cycle = pass_idx == parent.loop_layout.cycles - 1


@support_torch_compile(
    dynamic_arg_dims={
        "positions": 0,
        "intermediate_tensors": 0,
    }
)
class _GlmLoopCycle0StagePass(_GlmLoopStagePassBase):
    """Compiled Cycle-0 pass of a multi-pass looping PP stage (PP1 or PP2)."""

    def forward(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        parent: GlmLoopModel = self.__dict__["_parent"]
        positions_1d = _normalize_positions(positions)
        hidden_states = intermediate_tensors["hidden_states"]
        residual: torch.Tensor | None = intermediate_tensors["residual"]

        cycle_input_out: torch.Tensor | None = None
        if self.is_first_loop_stage:
            if residual is not None:
                hidden_states = hidden_states + residual
            cycle_input_out = hidden_states
            hidden_states = hidden_states.clone()
            residual = None

        for slot in range(self.start_slot, self.end_slot):
            layer = parent.layers[slot]
            hidden_states, residual = layer(positions_1d, hidden_states, residual)

        out: dict[str, torch.Tensor] = {
            "hidden_states": hidden_states,
            "residual": residual
            if residual is not None
            else torch.zeros_like(hidden_states),
        }
        if cycle_input_out is not None:
            out[CYCLE_INPUT_KEY] = cycle_input_out
        return IntermediateTensors(out)


@support_torch_compile(
    dynamic_arg_dims={
        "positions": 0,
        "intermediate_tensors": 0,
    }
)
class _GlmLoopCycle1StagePass(_GlmLoopStagePassBase):
    """Compiled Cycle-1 pass of a multi-pass looping PP stage (PP1 or PP2)."""

    def forward(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        parent: GlmLoopModel = self.__dict__["_parent"]
        positions_1d = _normalize_positions(positions)
        hidden_states = intermediate_tensors["hidden_states"]
        residual: torch.Tensor | None = intermediate_tensors["residual"]

        cycle_input_out: torch.Tensor | None = None
        if self.is_first_loop_stage:
            if residual is not None:
                hidden_states = hidden_states + residual
            prev_cycle_input = intermediate_tensors[CYCLE_INPUT_KEY]
            beta_prev = compute_glm_loop_damp_beta(
                parent.loop_damp_gates[self.pass_idx - 1], prev_cycle_input
            )
            hidden_states = prev_cycle_input + beta_prev * (
                hidden_states - prev_cycle_input
            )
            cycle_input_out = hidden_states
            hidden_states = hidden_states.clone()
            residual = None

        for slot in range(self.start_slot, self.end_slot):
            layer = parent.layers[slot]
            hidden_states, residual = layer(positions_1d, hidden_states, residual)

        if self.is_last_loop_stage and self.is_final_cycle:
            if residual is not None:
                hidden_states = hidden_states + residual
            cycle_input = intermediate_tensors[CYCLE_INPUT_KEY]
            beta = compute_glm_loop_damp_beta(
                parent.loop_damp_gates[self.pass_idx], cycle_input
            )
            hidden_states = cycle_input + beta * (hidden_states - cycle_input)
            return IntermediateTensors({"hidden_states": hidden_states})

        out: dict[str, torch.Tensor] = {
            "hidden_states": hidden_states,
            "residual": residual
            if residual is not None
            else torch.zeros_like(hidden_states),
        }
        if cycle_input_out is not None:
            out[CYCLE_INPUT_KEY] = cycle_input_out
        return IntermediateTensors(out)


_STAGE_PASS_CLASSES: tuple[type[_GlmLoopStagePassBase], ...] = (
    _GlmLoopCycle0StagePass,
    _GlmLoopCycle1StagePass,
)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class GlmLoopModel(DeepseekV2Model):
    """Expanded GLM-5.4 decoder backbone with region damp gates."""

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

        pp_group = get_pp_group()
        pp_size = int(pp_group.world_size)
        pp_rank = int(pp_group.rank_in_group)
        self.pp_loop_plan = resolve_glm_loop_pp_plan(
            layout,
            pp_size=pp_size,
            pp_rank=pp_rank,
            index_topk_pattern=config.index_topk_pattern,
        )

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )

        if pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        slot_builder = _GlmLoopSlotBuilder(
            vllm_config=vllm_config,
            text_config=config,
            layout=layout,
            shared_buffer=self.topk_indices_buffer,
            pp_plan=self.pp_loop_plan,
        )
        if self.pp_loop_plan.is_looping_pp:
            owned = set(self.pp_loop_plan.owned_slots)
            layer_list: list[nn.Module] = []
            for slot in range(layout.effective_layers):
                if slot in owned:
                    layer_list.append(slot_builder.build(f"{prefix}.layers.{slot}"))
                else:
                    layer_list.append(PPMissingLayer())
            self.layers = nn.ModuleList(layer_list)
            self.start_layer, self.end_layer = self.pp_loop_plan.stage_passes[0]
        else:
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers, slot_builder.build, prefix=f"{prefix}.layers"
            )
        # Keep non-parameter references to per-anchor buffers alive (deterministic
        # order matching Cycle 0 slot traversal).
        self._cycle0_topk_buffers = list(
            {id(b): b for b in slot_builder.slot_buffers.values()}.values()
        )
        self.pp_cycle0_topk_buffers: tuple[torch.Tensor, ...] = tuple(
            self._cycle0_topk_buffers
        )

        # Explicit per-stage Top-K hand-off buffers for Looping PP.
        self.pp_incoming_topk_buffer: torch.Tensor | None = None
        self.pp_outgoing_topk_buffers: dict[int, torch.Tensor] = {}
        if self.pp_loop_plan.is_looping_pp:
            in_hop0 = self.pp_loop_plan.incoming_hop(0)
            if in_hop0 is not None and in_hop0.carries_topk:
                self.pp_incoming_topk_buffer = (
                    slot_builder.incoming_cycle0_buffer
                    if self.pp_loop_plan.is_loop_stage
                    else self.topk_indices_buffer
                )
            for pass_idx in range(self.pp_loop_plan.num_passes):
                out_hop = self.pp_loop_plan.outgoing_hop(pass_idx)
                if out_hop is None or not out_hop.carries_topk:
                    continue
                if self.pp_loop_plan.is_loop_stage:
                    c0_end = self.pp_loop_plan.stage_passes[0][1]
                    self.pp_outgoing_topk_buffers[pass_idx] = slot_builder.slot_buffers[
                        c0_end - 1
                    ]
                else:
                    self.pp_outgoing_topk_buffers[pass_idx] = self.topk_indices_buffer

        if pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.fused_shared_expert_layers: set[int] = set()

        # Replicated BF16 damp gates with bias, one per loop cycle.
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1, bias=True) for _ in range(layout.cycles)
        )

        # Per-pass compiled entrypoints for multi-pass loop stages (PP1, PP2).
        # Registered as nn.ModuleList so shape_variants / wrapper reset find
        # them via model.modules(); each pass holds only a non-submodule
        # reference to `self`, so named_parameters() / load_weights() are
        # unaffected. Untouched on PP=1, PP0, and PP3.
        if self.pp_loop_plan.is_loop_stage:
            assert len(self.pp_loop_plan.stage_passes) <= len(_STAGE_PASS_CLASSES), (
                f"Looping PP supports at most {len(_STAGE_PASS_CLASSES)} loop cycles, "
                f"got {len(self.pp_loop_plan.stage_passes)}."
            )
            self._stage_pass_modules: nn.ModuleList | None = nn.ModuleList(
                _STAGE_PASS_CLASSES[pass_idx](
                    vllm_config=vllm_config,
                    prefix=f"{self.prefix}.pp{pp_rank}.cycle{pass_idx}",
                    parent=self,
                    pass_idx=pass_idx,
                    start_slot=start_slot,
                    end_slot=end_slot,
                )
                for pass_idx, (start_slot, end_slot) in enumerate(
                    self.pp_loop_plan.stage_passes
                )
            )
        else:
            self._stage_pass_modules = None

    def forward_pass(
        self,
        pass_idx: int,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Execute one compiled cycle pass on a looping PP stage (PP1/PP2)."""
        assert self._stage_pass_modules is not None, (
            "forward_pass() is only valid on multi-pass loop stages (PP1/PP2)."
        )
        out = self._stage_pass_modules[pass_idx](
            positions=positions,
            intermediate_tensors=intermediate_tensors,
        )
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        return cast(IntermediateTensors, out)

    def _enter_region(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        state: _GlmLoopState,
    ) -> tuple[torch.Tensor, None]:
        """Materialize residual stream, commit ending cycle, and start next region."""
        if residual is not None:
            hidden_states = hidden_states + residual

        layout = self.loop_layout
        ends_cycle = slot >= layout.first_coda_slot or layout.cycle_index(slot) > 0
        if ends_cycle and state.cycle_input is not None:
            beta = cast(torch.Tensor, state.beta)
            hidden_states = state.cycle_input + beta * (
                hidden_states - state.cycle_input
            )
            state.cycle_input = None
            state.beta = None

        if slot >= layout.first_coda_slot:
            return hidden_states, None

        cycle = layout.cycle_index(slot)
        state.beta = compute_glm_loop_damp_beta(
            self.loop_damp_gates[cycle], hidden_states
        )
        state.cycle_input = hidden_states
        # Next layer may mutate residual in place; clone to protect cycle_input.
        return hidden_states.clone(), None

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        positions_1d = _normalize_positions(positions)
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            residual: torch.Tensor | None = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        layout = self.loop_layout
        state = _GlmLoopState()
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
                {"hidden_states": hidden_states, "residual": residual}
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


class GlmLoopForCausalLM(DeepseekV2ForCausalLM):
    """Text-only GLM-5.4 CausalLM with physical->logical weight remapping."""

    model_cls = GlmLoopModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        expand_glm_loop_config(config)
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.use_mha = False
        self.fuse_qkv_a_proj = config.q_lora_rank is not None
        self.packed_modules_mapping = {
            "gate_up_proj": ["gate_proj", "up_proj"],
        }
        if self.fuse_qkv_a_proj:
            self.packed_modules_mapping["fused_qkv_a_proj"] = [
                "q_a_proj",
                "kv_a_proj_with_mqa",
            ]

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def forward_pass(
        self,
        pass_idx: int,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        return cast(GlmLoopModel, self.model).forward_pass(
            pass_idx=pass_idx,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
        )

    def set_moe_parameters(self) -> None:
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        # Later-cycle slots share Cycle 0's MoE modules; count each once.
        unique_moe = {
            id(layer.mlp): layer.mlp
            for layer in self.model.layers
            if isinstance(getattr(layer, "mlp", None), DeepseekV2MoE)
        }
        self.moe_mlp_layers = list(unique_moe.values())
        self.moe_layers = [mlp.experts for mlp in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)
        if self.moe_mlp_layers:
            self.extract_moe_parameters(self.moe_mlp_layers[-1])

    def _remap_checkpoint_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        layout = cast(GlmLoopModel, self.model).loop_layout
        for name, tensor in weights:
            if name.startswith("model.visual.") or name.startswith("visual."):
                continue
            if name.startswith("model.language_model."):
                name = "model." + name[len("model.language_model.") :]
            if ".self_attn.indexers_proj." in name:
                name = name.replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                )
            remapped = remap_glm_loop_weight_name(name, layout)
            if remapped is None:
                continue
            yield remapped, tensor

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(self._remap_checkpoint_weights(weights))
        prev = self.__dict__.get("_glm_loop_loaded")
        if prev is None:
            self.__dict__["_glm_loop_loaded"] = set(loaded)
        else:
            prev.update(loaded)
        return loaded

    def process_weights_after_loading(self) -> None:
        loaded = self.__dict__.pop("_glm_loop_loaded", None)
        if loaded is not None:
            layout = cast(GlmLoopModel, self.model).loop_layout
            check_glm_loop_gate_weights(layout, loaded)


class GlmLoopForConditionalGeneration(GlmLoopForCausalLM):
    """Day-0 text-only entrypoint for ``GlmLoopForConditionalGeneration`` checkpoints.

    Ignores ``model.visual.*`` weights and serves the full language backbone
    with ``--language-model-only`` or plain text prompts.
    """
