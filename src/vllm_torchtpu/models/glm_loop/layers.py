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
"""Shared GLM-Loop layer building blocks, region transitions, and KV grouping.

Adapted from upstream vLLM PR #77220; changes for TPU:
* Uses TPU-owned ``GlmLoopDualBankMLAAttention`` for later-cycle dual-bank
  attention instead of CUDA kernels, raising ``TypeError`` if bound to a
  non-``VllmTPUMLAAttention`` core.
* Allocates dedicated per-anchor Cycle-0 Top-K buffers in ``GlmLoopSlotBuilder``
  so later-cycle slots reuse Cycle 0's indices without clobbering.
* Adds ``get_glm_loop_kv_cache_groups`` to pair Full MLA and Indexer layers and
  isolate later-cycle ``SlidingWindowMLASpec`` layers under BLNHC.
* Adds ``normalize_positions`` for collapsing text-only 2D MRoPE positions.

Provides reusable components shared across the generic bring-up backbone and
future specialized backbones:
* ``normalize_positions`` for collapsing text-only 2D MRoPE positions.
* ``GlmLoopCycleState`` and ``enter_loop_region`` for cycle-boundary residual
  materialization and learned damp-gate interpolation.
* ``GlmLoopLaterCycleMLAAttention`` and ``GlmLoopLaterCycleDecoderLayer`` for
  Cycle 1+ weight sharing paired with model-owned ``GlmLoopDualBankMLAAttention``.
* ``GlmLoopSlotBuilder`` for constructing all ``P + K*L + C`` effective slots
  with dedicated per-anchor Cycle-0 Top-K buffers.
* ``get_glm_loop_kv_cache_groups`` for pairing Full MLA + Indexer layers and
  isolating later-cycle ``SlidingWindowMLASpec`` layers under BLNHC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2DecoderLayer,
    DeepseekV2MLAAttention,
)
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    KVCacheSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import VllmTPUMLAAttention
from vllm_torchtpu.models.glm_loop.adapter.dual_bank_mla import (
    GlmLoopDualBankMLAAttention,
)
from vllm_torchtpu.models.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.glm_loop.layout import (
    GlmLoopLayout,
    compute_glm_loop_damp_beta,
)


def normalize_positions(positions: torch.Tensor) -> torch.Tensor:
    """Text-only MRoPE collapses identical [3, T] axes to [T]."""
    return positions[0] if positions.ndim == 2 else positions


@dataclass
class GlmLoopCycleState:
    """Mutable loop-region state threaded across region boundaries in forward."""

    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


def enter_loop_region(
    layout: GlmLoopLayout,
    damp_gates: nn.ModuleList,
    slot: int,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    state: GlmLoopCycleState,
) -> tuple[torch.Tensor, None]:
    """Materialize residual stream, commit ending cycle, and start next region."""
    if residual is not None:
        hidden_states = hidden_states + residual

    ends_cycle = slot >= layout.first_coda_slot or layout.cycle_index(slot) > 0
    if ends_cycle and state.cycle_input is not None:
        beta = cast(torch.Tensor, state.beta)
        hidden_states = state.cycle_input + beta * (hidden_states - state.cycle_input)
        state.cycle_input = None
        state.beta = None

    if slot >= layout.first_coda_slot:
        return hidden_states, None

    cycle = layout.cycle_index(slot)
    state.beta = compute_glm_loop_damp_beta(damp_gates[cycle], hidden_states)
    state.cycle_input = hidden_states
    # Next layer may mutate residual in place; clone to protect cycle_input.
    return hidden_states.clone(), None


class GlmLoopLaterCycleMLAAttention(nn.Module):
    """Later-cycle MLA attention sharing projection weights with Cycle 0.

    Owns an independent ``GlmLoopDualBankMLAAttention`` (and therefore KV cache
    and ``layer_name``) configured for Dual-Bank Attention:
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
        self.indexer_rotary_emb = None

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

        kv_options = GlmLoopKVCacheOptions.from_vllm_config(vllm_config)
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        src_mla = source.mla_attn.mla_attn
        dst_mla = self.mla_attn.mla_attn
        if not (
            isinstance(src_mla, VllmTPUMLAAttention)
            and isinstance(dst_mla, VllmTPUMLAAttention)
        ):
            raise TypeError(
                "GlmLoopLaterCycleMLAAttention requires VllmTPUMLAAttention cores "
                f"for dual-bank binding; got source={type(src_mla).__name__} and "
                f"target={type(dst_mla).__name__}."
            )
        # Keep later-cycle window KV replicated under DCP so
        # SlidingWindowManager works natively and Bank B merges on DCP
        # rank 0 before dcp_combine.
        GlmLoopDualBankMLAAttention.bind(
            dst_mla,
            source_mla=src_mla,
            window_size=window,
            swa_kv_cache=kv_options.swa,
            dcp_sharded=dcp_size <= 1,
        )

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

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class GlmLoopSlotBuilder:
    """Constructs all ``P + K*L + C`` effective slots with per-anchor Top-K buffers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        text_config: Any,
        layout: GlmLoopLayout,
        shared_buffer: torch.Tensor,
    ) -> None:
        self.vllm_config = vllm_config
        self.text_config = text_config
        self.layout = layout
        self.pattern: str = text_config.index_topk_pattern
        self.window: int = text_config.loop_swa_window
        self.shared_buffer = shared_buffer
        self.alias_sources = dict(layout.alias_pairs)
        self.sources: dict[int, DeepseekV2DecoderLayer] = {}
        self.slot_buffers: dict[int, torch.Tensor] = {}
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
                torch.empty_like(self.shared_buffer)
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


def get_glm_loop_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec]:
    """Keep Full MLA and Full Indexer paired in one group; isolate SWA.

    Under a block-outermost layout (BLNHC/BLHNC), Full MLA and smaller-page
    DSA Indexer layers share identical block lifetime and stay in one
    ``UniformTypeKVCacheSpecs`` group, ordered by descending page size so
    Full MLA offsets come first. Later-cycle ``SlidingWindowMLASpec`` layers
    form their own window group whose per-block offsets overlay only Full
    MLA geometries (never Indexer offsets), avoiding cross-stage padding
    inflation while preserving 128-token sliding-window block reclamation.
    """
    from vllm.v1.core.kv_cache_planning import (
        create_kv_cache_group_specs,
        get_kv_cache_groups,
        is_kv_cache_spec_uniform,
        unify_hybrid_kv_cache_specs,
    )

    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        unify_hybrid_kv_cache_specs(kv_cache_spec)
        return get_kv_cache_groups(vllm_config, kv_cache_spec)

    swa_specs: dict[str, KVCacheSpec] = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if isinstance(spec, SlidingWindowMLASpec)
    }
    full_specs = {
        name: spec for name, spec in kv_cache_spec.items() if name not in swa_specs
    }
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not swa_specs or not full_specs or not layout.is_block_outermost:
        return get_kv_cache_groups(vllm_config, kv_cache_spec)

    # Stable descending sort puts Full MLA layers before smaller Indexer
    # layers so SWA offsets align strictly with Full MLA tensors.
    ordered_full = dict(
        sorted(full_specs.items(), key=lambda item: -item[1].page_size_bytes)
    )
    if is_kv_cache_spec_uniform(ordered_full):
        full_groups = create_kv_cache_group_specs(ordered_full, [list(ordered_full)])
    else:
        uniform_full = UniformTypeKVCacheSpecs.from_specs(ordered_full)
        if uniform_full is None:
            return get_kv_cache_groups(vllm_config, kv_cache_spec)
        full_groups = [KVCacheGroupSpec(list(ordered_full), uniform_full)]

    if is_kv_cache_spec_uniform(swa_specs):
        swa_groups = create_kv_cache_group_specs(swa_specs, [list(swa_specs)])
    else:
        uniform_swa = UniformTypeKVCacheSpecs.from_specs(swa_specs)
        if uniform_swa is None:
            return get_kv_cache_groups(vllm_config, kv_cache_spec)
        swa_groups = [KVCacheGroupSpec(list(swa_specs), uniform_swa)]

    return full_groups + swa_groups
