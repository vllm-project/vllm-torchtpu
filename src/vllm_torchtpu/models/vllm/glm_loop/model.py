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

from collections.abc import Callable, Iterable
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
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    KVCacheSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.mla.kv_cache_utils import KVCacheType
from vllm_torchtpu.layers.adapter.cp_mla_attention import prebuild_dcp_mla_ops
from vllm_torchtpu.layers.adapter.dp_vocab_parallel import configure_glm_loop_top_tokens
from vllm_torchtpu.layers.adapter.ir_ops import precast_rms_norm_weights_to_fp32
from vllm_torchtpu.models.vllm.glm_loop.kv_config import GlmLoopKVCacheOptions
from vllm_torchtpu.models.vllm.glm_loop.layout import (
    GlmLoopLayout,
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    expand_glm_loop_config,
    glm_loop_pp4_partition,
    glm_loop_pp4_phases,
    remap_glm_loop_weight_name,
)
from vllm_torchtpu.utils import fresh_buffer

# At 100K average KV, 16-chip DP16/DCP2 fits about 23 sequences per DP rank.
# With MTP=5, 23 * 6 = 138 tokens round up to T=160. Across 28 loop layers,
# 160 * 2048 * 640 B (including RoPE padding) * 28 is 5.47 GiB/core, within
# the 9.47 GiB headroom at 90% utilization. Re-gather at larger PP=1 buckets
# (e.g. 512/1024). Folded PP=4 stages have a separate HBM budget.
_PP1_SHARE_GATHER_KV_MAX_TOKENS = 160
_LOOP_GKV_PREFIX = "_loop_gkv_"
_LOOP_GKV_SLOTS = 8


def _loop_gkv_keys(index: int) -> tuple[str, ...]:
    base = f"{_LOOP_GKV_PREFIX}{index}_"
    return (
        *(f"{base}n{i}" for i in range(_LOOP_GKV_SLOTS)),
        *(f"{base}r{i}" for i in range(_LOOP_GKV_SLOTS)),
        f"{base}lens",
    )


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
        src_mla.is_loop_source_mla_attn = True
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

    def forward(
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


@dataclass
class _GlmLoopState:
    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


class _GlmLoopSlotBuilder:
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

    def build_pp4(self, rank: int, prefix: str) -> tuple[int, int, nn.ModuleList]:
        """Map vLLM's contiguous local allocation to real, noncontiguous slots."""
        phases = glm_loop_pp4_phases(rank, self.layout.effective_layers)
        slots = tuple(i for phase in phases for i in phase)
        offset = sum(glm_loop_pp4_partition(self.layout.effective_layers)[:rank])

        def build_local(prefix: str) -> nn.Module:
            base, index = prefix.rsplit(".", 1)
            slot = slots[int(index) - offset]
            return self.build(f"{base}.{slot}")

        start, end, layers = make_layers(
            self.layout.effective_layers, build_local, prefix=prefix
        )
        if (start, end) != (offset, offset + len(slots)):
            raise ValueError("Inconsistent GLM Loop PP4 layer partition")
        # Keep both named_parameters() and PP missing-weight detection in the
        # checkpoint's effective-slot namespace, including the gaps.
        local = {slot: layers[start + i] for i, slot in enumerate(slots)}
        return (
            start,
            end,
            nn.ModuleList(
                local[i] if i in local else PPMissingLayer()
                for i in range(self.layout.effective_layers)
            ),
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
        )
        self.pp4_phases: tuple[tuple[int, ...], ...] = ()
        self.pp4_boundary_topk: torch.Tensor | None = None
        self.pp4_cycle0_anchor_buffers: tuple[torch.Tensor, ...] = ()
        pp = get_pp_group()
        if pp.world_size == 4:
            rank = pp.rank_in_group
            self.pp4_phases = glm_loop_pp4_phases(rank, layout.effective_layers)
            self.start_layer, self.end_layer, self.layers = slot_builder.build_pp4(
                rank, f"{prefix}.layers"
            )
            # Stage 2 starts on shared indexers and consumes the incoming
            # table via topk_indices_buffer. Only stage 1 has the producer.
            if rank == 1:
                # The final slot aliases the most recent full indexer on this visit.
                self.pp4_boundary_topk = slot_builder.slot_buffers[
                    self.pp4_phases[0][-1]
                ]
            if len(self.pp4_phases) == 2:
                self.prefix = f"{self.prefix}.pp{rank}_cycle0"
                anchors: list[torch.Tensor] = []
                seen_anchors: set[int] = set()
                for slot in self.pp4_phases[0]:
                    if config.index_topk_pattern[slot] == "F":
                        buf = slot_builder.slot_buffers[slot]
                        if id(buf) not in seen_anchors:
                            seen_anchors.add(id(buf))
                            anchors.append(buf)
                self.pp4_cycle0_anchor_buffers = tuple(anchors)
        else:
            self.start_layer, self.end_layer, self.layers = make_layers(
                config.num_hidden_layers, slot_builder.build, prefix=f"{prefix}.layers"
            )
        # Keep non-parameter references to per-anchor buffers alive.
        self._cycle0_topk_buffers = list(
            {id(b): b for b in slot_builder.slot_buffers.values()}.values()
        )
        if len(self.pp4_phases) == 2:
            candidate_cycle0_slots: Iterable[int] = self.pp4_phases[0]
        elif len(self.pp4_phases) == 0:
            candidate_cycle0_slots = range(
                layout.first_cycle_start, layout.first_loop_end
            )
        else:
            candidate_cycle0_slots = ()
        source_mlas: list[Any] = []
        for slot in candidate_cycle0_slots:
            if not (0 <= slot < len(self.layers)):
                continue
            layer = self.layers[slot]
            if isinstance(layer, PPMissingLayer):
                continue
            self_attn = getattr(layer, "self_attn", None)
            wrapper = getattr(self_attn, "mla_attn", None)
            mla = getattr(wrapper, "mla_attn", None)
            if mla is not None and getattr(mla, "is_loop_source_mla_attn", False):
                source_mlas.append(mla)
        self._local_loop_source_mlas: tuple[Any, ...] = tuple(source_mlas)
        source_idx_by_id = {
            id(mla): idx for idx, mla in enumerate(self._local_loop_source_mlas)
        }
        target_mlas: list[tuple[int, Any]] = []
        if len(self.pp4_phases) == 2 and source_idx_by_id:
            for slot in self.pp4_phases[1]:
                if not (0 <= slot < len(self.layers)):
                    continue
                layer = self.layers[slot]
                if isinstance(layer, PPMissingLayer):
                    continue
                self_attn = getattr(layer, "self_attn", None)
                wrapper = getattr(self_attn, "mla_attn", None)
                mla = getattr(wrapper, "mla_attn", None)
                src = None if mla is None else mla.__dict__.get("loop_source_mla_attn")
                if mla is not None and id(src) in source_idx_by_id:
                    target_mlas.append((source_idx_by_id[id(src)], mla))
        self._local_loop_target_mlas: tuple[tuple[int, Any], ...] = tuple(target_mlas)
        self._pp4_gkv_ops_spec: tuple[int, int] | None = None
        self._pp4_gkv_slots: tuple[tuple[torch.Tensor, ...], ...] = ()
        self._pp4_gkv_num_chunk_slots: int = 0
        self._pp4_gkv_chunk_cap: int = 0
        self._pp4_gkv_max_tokens: int = 0

        if get_pp_group().is_last_rank:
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

    def _clear_ephemeral_gathered_kv(self) -> None:
        for mla in self._local_loop_source_mlas:
            mla.__dict__.pop("_capture_loop_gathered_kv", None)
            mla.__dict__.pop("_captured_loop_gathered_kv", None)
            mla.__dict__.pop("_loop_gkv_slot_ctx", None)

    def _pp4_gkv_geometry(
        self, max_tokens: int
    ) -> tuple[int, int, int, int, torch.dtype] | None:
        """Return (num_layers, num_chunk_slots, chunk_cap, topk, cache_dtype)
        for persistent PP4 gathered-KV slots, or None if ineligible."""
        if not (
            len(self.pp4_phases) == 2
            and self._local_loop_source_mlas
            and envs.TPU_GLM_LOOP_SHARE_GATHER_KV
        ):
            return None
        topk = int(self.config.index_topk)
        if max_tokens <= 0 or topk % (_LOOP_GKV_SLOTS * 4) != 0:
            return None
        cache_dtype: torch.dtype | None = None
        for mla in self._local_loop_source_mlas:
            specs = getattr(mla, "mla_kv_spec", None)
            if (
                not specs
                or len(specs) != 1
                or specs[0].cache_type is not KVCacheType.UNIFIED
            ):
                return None
            if cache_dtype is None:
                cache_dtype = specs[0].torch_dtype
            elif specs[0].torch_dtype != cache_dtype:
                return None
        assert cache_dtype is not None
        if max_tokens >= 128 and max_tokens % _LOOP_GKV_SLOTS == 0:
            num_chunk_slots = _LOOP_GKV_SLOTS
            chunk_cap = max_tokens // _LOOP_GKV_SLOTS
        else:
            num_chunk_slots = 1
            chunk_cap = max_tokens
        return (
            len(self._local_loop_source_mlas),
            num_chunk_slots,
            chunk_cap,
            topk,
            cache_dtype,
        )

    def _ensure_pp4_gkv_slot_ops(self, num_chunk_slots: int, chunk_cap: int) -> None:
        """Pre-build persistent-slot Pallas custom ops outside torch.compile.

        TorchDynamo cannot trace ``pallas.jax_op`` registration inside
        ``aot_compile``, so each Cycle-0 export and Cycle-1 prefix-read slot
        op is attached onto its ``VllmTPUMLAAttention`` layer eagerly before
        backbone warmup begins. Every token bucket shares the exact same slot
        arity (``num_chunk_slots``) so TorchDynamo compiles a single FX graph
        across all compile sizes without shape specialization.
        """
        spec = (num_chunk_slots, chunk_cap)
        if self._pp4_gkv_ops_spec == spec:
            return
        for idx, mla in enumerate(self._local_loop_source_mlas):
            impl = getattr(mla, "impl", None)
            builder = getattr(
                impl, "_build_sparse_mla_export_gathered_into_slot_op", None
            )
            if builder is None:
                continue
            setattr(
                mla,
                f"sparse_mla_export_slot_op_{num_chunk_slots}",
                builder(
                    mla,
                    num_slot_chunks=num_chunk_slots,
                    layer_idx=idx,
                    chunk_cap=chunk_cap,
                ),
            )
        for idx, mla in self._local_loop_target_mlas:
            impl = getattr(mla, "impl", None)
            builder = getattr(
                impl, "_build_sparse_mla_gathered_slot_prefix_lse_op", None
            )
            if builder is None:
                continue
            setattr(
                mla,
                f"sparse_mla_gathered_slot_prefix_lse_op_{num_chunk_slots}",
                builder(
                    mla,
                    num_slot_chunks=num_chunk_slots,
                    layer_idx=idx,
                    chunk_cap=chunk_cap,
                ),
            )
        self._pp4_gkv_ops_spec = spec

    def _allocate_one_pp4_gkv_slot(
        self, max_tokens: int, device: torch.device
    ) -> tuple[tuple[torch.Tensor, ...], int, int] | None:
        geom = self._pp4_gkv_geometry(max_tokens)
        if geom is None:
            return None
        num_layers, num_chunk_slots, chunk_cap, topk, cache_dtype = geom
        self._ensure_pp4_gkv_slot_ops(num_chunk_slots, chunk_cap)
        rows = num_layers * chunk_cap
        nope_bufs = tuple(
            torch.empty((rows, topk, 128), dtype=cache_dtype, device=device)
            for _ in range(num_chunk_slots)
        )
        rope_bufs = tuple(
            torch.empty((rows, topk // 4, 128), dtype=cache_dtype, device=device)
            for _ in range(num_chunk_slots)
        )
        lens_buf = torch.empty(
            (num_layers, max_tokens), dtype=torch.int32, device=device
        )
        return (*nope_bufs, *rope_bufs, lens_buf), num_chunk_slots, chunk_cap

    def allocate_pp4_gathered_kv_slots(
        self, max_tokens: int, num_slots: int, device: torch.device
    ) -> int:
        """Allocate persistent ping-pong gathered-KV HBM slots on PP1/PP2.

        Called after ``determine_available_memory()`` and ``initialize_kv_cache()``
        so these buffers consume the exact HBM already reserved by
        ``pp_handoff_hbm_reserve_bytes()`` without reducing KV cache blocks.
        """
        if num_slots <= 0:
            self.release_pp4_gathered_kv_slots()
            return 0
        if (
            self._pp4_gkv_slots
            and len(self._pp4_gkv_slots) == num_slots
            and self._pp4_gkv_max_tokens == max_tokens
        ):
            return sum(
                t.numel() * t.element_size()
                for slot in self._pp4_gkv_slots
                for t in slot
            )
        slots: list[tuple[torch.Tensor, ...]] = []
        num_chunk_slots = 0
        chunk_cap = 0
        for _ in range(num_slots):
            alloc = self._allocate_one_pp4_gkv_slot(max_tokens, device)
            if alloc is None:
                self.release_pp4_gathered_kv_slots()
                return 0
            slot, num_chunk_slots, chunk_cap = alloc
            slots.append(slot)
        self._pp4_gkv_slots = tuple(slots)
        self._pp4_gkv_num_chunk_slots = num_chunk_slots
        self._pp4_gkv_chunk_cap = chunk_cap
        self._pp4_gkv_max_tokens = max_tokens
        return sum(
            t.numel() * t.element_size() for slot in self._pp4_gkv_slots for t in slot
        )

    def get_pp4_gathered_kv_slot(
        self, slot_idx: int | None
    ) -> tuple[torch.Tensor, ...] | None:
        if slot_idx is None or not self._pp4_gkv_slots:
            return None
        return self._pp4_gkv_slots[slot_idx % len(self._pp4_gkv_slots)]

    def release_pp4_gathered_kv_slots(self) -> None:
        self._pp4_gkv_slots = ()
        self._pp4_gkv_num_chunk_slots = 0
        self._pp4_gkv_chunk_cap = 0
        self._pp4_gkv_max_tokens = 0

    def pop_pp4_gathered_kv(
        self, tensors: IntermediateTensors
    ) -> dict[str, torch.Tensor]:
        """Extract local Phase-0 gathered-KV buffers from ``IntermediateTensors``."""
        keys = [k for k in tensors.tensors if k.startswith(_LOOP_GKV_PREFIX)]
        return {k: tensors.tensors.pop(k) for k in keys}

    def pp4_dummy_gathered_kv_inputs(
        self, rows: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Build zero gathered-KV tensors matching Phase-1's real input schema."""
        if not (self._local_loop_source_mlas and envs.TPU_GLM_LOOP_SHARE_GATHER_KV):
            return {}
        topk = int(self.config.index_topk)
        if rows % _LOOP_GKV_SLOTS != 0 or topk % (_LOOP_GKV_SLOTS * 4) != 0:
            return {}
        dummy: dict[str, torch.Tensor] = {}
        for idx, mla in enumerate(self._local_loop_source_mlas):
            specs = getattr(mla, "mla_kv_spec", None)
            if (
                not specs
                or len(specs) != 1
                or specs[0].cache_type is not KVCacheType.UNIFIED
            ):
                return {}
            cache_dtype = specs[0].torch_dtype
            keys = _loop_gkv_keys(idx)
            for k in keys[:_LOOP_GKV_SLOTS]:
                dummy[k] = torch.zeros(
                    (rows, topk // _LOOP_GKV_SLOTS, 128),
                    dtype=cache_dtype,
                    device=device,
                )
            for k in keys[_LOOP_GKV_SLOTS : 2 * _LOOP_GKV_SLOTS]:
                dummy[k] = torch.zeros(
                    (rows, (topk // 4) // _LOOP_GKV_SLOTS, 128),
                    dtype=cache_dtype,
                    device=device,
                )
            dummy[keys[-1]] = torch.ones((rows,), dtype=torch.int32, device=device)
        return dummy

    def _run_pp4_phase(
        self,
        positions: torch.Tensor,
        inputs: IntermediateTensors,
        phase: int,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> IntermediateTensors:
        """One local visit. The same stage opens both gates, but only closes gate 0."""
        hidden = inputs["hidden_states"]
        residual = inputs["residual"]
        state = (
            _GlmLoopState(inputs["cycle_input"], inputs["beta"].reshape(-1, 1))
            if phase == 1
            else _GlmLoopState()
        )
        slots = self.pp4_phases[phase]
        if slots[0] in self.loop_layout.cycle_starts:
            hidden, residual = self._enter_region(slots[0], hidden, residual, state)
        positions = _normalize_positions(positions)
        topk = int(self.config.index_topk)
        use_slot_gkv = (
            gathered_kv_slot is not None
            and bool(self._local_loop_source_mlas)
            and envs.TPU_GLM_LOOP_SHARE_GATHER_KV
            and positions.shape[0] % _LOOP_GKV_SLOTS == 0
            and topk % (_LOOP_GKV_SLOTS * 4) == 0
        )
        share_gkv = (
            not use_slot_gkv
            and bool(self._local_loop_source_mlas)
            and envs.TPU_GLM_LOOP_SHARE_GATHER_KV
            and positions.shape[0] % _LOOP_GKV_SLOTS == 0
            and topk % (_LOOP_GKV_SLOTS * 4) == 0
        )
        if use_slot_gkv:
            assert gathered_kv_slot is not None
            num_chunk_slots = (len(gathered_kv_slot) - 1) // 2
            slot_nope = gathered_kv_slot[:num_chunk_slots]
            slot_rope = gathered_kv_slot[num_chunk_slots : 2 * num_chunk_slots]
            slot_lens = gathered_kv_slot[-1]
            chunk_cap = slot_nope[0].shape[0] // len(self._local_loop_source_mlas)
            for idx, mla in enumerate(self._local_loop_source_mlas):
                mla.__dict__["_loop_gkv_slot_ctx"] = (
                    slot_nope,
                    slot_rope,
                    slot_lens,
                    idx,
                    chunk_cap,
                )
        elif phase == 0 and share_gkv:
            for mla in self._local_loop_source_mlas:
                mla.__dict__["_capture_loop_gathered_kv"] = True
        elif phase == 1 and share_gkv:
            for idx, mla in enumerate(self._local_loop_source_mlas):
                keys = _loop_gkv_keys(idx)
                if keys[0] in inputs.tensors:
                    mla.__dict__["_captured_loop_gathered_kv"] = tuple(
                        inputs[k] for k in keys
                    )
        captured_tensors: dict[str, torch.Tensor] = {}
        try:
            for slot in slots:
                hidden, residual = self.layers[slot](positions, hidden, residual)
            if phase == 0 and share_gkv:
                for idx, mla in enumerate(self._local_loop_source_mlas):
                    captured = mla.__dict__.get("_captured_loop_gathered_kv")
                    if captured is not None:
                        for k, val in zip(_loop_gkv_keys(idx), captured, strict=True):
                            captured_tensors[k] = val
        finally:
            self._clear_ephemeral_gathered_kv()

        if slots[-1] + 1 == self.loop_layout.first_coda_slot:
            hidden, _ = self._enter_region(slots[-1] + 1, hidden, residual, state)
            residual = torch.zeros_like(hidden)
        assert residual is not None
        result = {"hidden_states": hidden, "residual": residual, **captured_tensors}
        if state.cycle_input is not None:
            assert state.beta is not None
            result.update(cycle_input=state.cycle_input, beta=state.beta)
        return IntermediateTensors(result)

    def snapshot_pp4_topk(self, rows: int) -> tuple[torch.Tensor, ...]:
        """Copy local Cycle-0 anchor Top-K rows into independent buffers."""
        return tuple(fresh_buffer(buf[:rows]) for buf in self.pp4_cycle0_anchor_buffers)

    def restore_pp4_topk(
        self,
        saved: tuple[torch.Tensor, ...],
        rows: int,
        *,
        boundary_topk: torch.Tensor | None = None,
    ) -> None:
        """Restore saved Top-K tables before Phase 1 of that microbatch."""
        if boundary_topk is not None:
            if rows == self.topk_indices_buffer.shape[0]:
                self.topk_indices_buffer.copy_(boundary_topk)
            else:
                self.topk_indices_buffer[:rows].copy_(boundary_topk)
        for buf, snap in zip(self.pp4_cycle0_anchor_buffers, saved, strict=True):
            if rows == buf.shape[0]:
                buf.copy_(snap)
            else:
                buf[:rows].copy_(snap)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if len(self.pp4_phases) == 2:
            assert intermediate_tensors is not None
            return self._run_pp4_phase(
                positions,
                intermediate_tensors,
                0,
                gathered_kv_slot=gathered_kv_slot,
            )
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
        share_gkv = (
            bool(self._local_loop_source_mlas)
            and envs.TPU_GLM_LOOP_SHARE_GATHER_KV
            and positions_1d.shape[0] <= _PP1_SHARE_GATHER_KV_MAX_TOKENS
        )
        if share_gkv:
            for mla in self._local_loop_source_mlas:
                mla.__dict__["_capture_loop_gathered_kv"] = True

        try:
            for slot in range(self.start_layer, self.end_layer):
                if slot in self.aux_hidden_state_layers:
                    aux_hidden_states.append(
                        hidden_states + residual
                        if residual is not None
                        else hidden_states
                    )
                if slot in layout.region_boundaries:
                    hidden_states, residual = self._enter_region(
                        slot, hidden_states, residual, state
                    )
                layer = self.layers[slot]
                hidden_states, residual = layer(positions_1d, hidden_states, residual)
        finally:
            if share_gkv:
                self._clear_ephemeral_gathered_kv()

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


@support_torch_compile(dynamic_arg_dims={"positions": 0, "intermediate_tensors": 0})
class _GlmLoopSecondPhase(nn.Module):
    """A distinct compile wrapper: the first trace fixes the slot sequence."""

    backbone: GlmLoopModel

    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str, backbone: GlmLoopModel
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Keep one owner for weight loading and module traversal.
        self.__dict__["backbone"] = backbone

    def forward(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> IntermediateTensors:
        return self.backbone._run_pp4_phase(
            positions,
            intermediate_tensors,
            1,
            gathered_kv_slot=gathered_kv_slot,
        )


class GlmLoopForCausalLM(DeepseekV2ForCausalLM, SupportsKVCacheGrouping):
    """Text-only GLM-5.4 CausalLM with physical->logical weight remapping."""

    model_cls = GlmLoopModel

    @classmethod
    def get_kv_cache_groups(
        cls,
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

        swa_specs = {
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
            full_groups = create_kv_cache_group_specs(
                ordered_full, [list(ordered_full)]
            )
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
        self.second_phase = None
        if len(self.model.pp4_phases) == 2:
            rank = get_pp_group().rank_in_group
            self.second_phase = _GlmLoopSecondPhase(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, f"model.pp{rank}_cycle1"),
                backbone=self.model,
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
        configure_glm_loop_top_tokens(self.logits_processor, vllm_config, draft=False)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def forward_pp4_phase0(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
        inputs_embeds: torch.Tensor | None = None,
        *,
        snapshot_topk: bool = True,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[IntermediateTensors, tuple[torch.Tensor, ...]]:
        """Run Cycle-0 visit on a folded PP4 middle stage and snapshot Top-K."""
        assert self.second_phase is not None
        first = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            gathered_kv_slot=gathered_kv_slot,
        )
        assert isinstance(first, IntermediateTensors)
        rows = first["hidden_states"].shape[0]
        saved_topk = self.model.snapshot_pp4_topk(rows) if snapshot_topk else ()
        table = self.model.pp4_boundary_topk
        if table is not None and snapshot_topk:
            # Keep outgoing hop-1 storage disjoint from saved_topk so an
            # in-flight async send never aliases a restored working buffer.
            first["boundary_topk"] = fresh_buffer(table[:rows])
        return first, saved_topk

    def forward_pp4_phase1(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors,
        *,
        gathered_kv_slot: tuple[torch.Tensor, ...] | None = None,
    ) -> IntermediateTensors:
        """Run Cycle-1 visit on a folded PP4 middle stage."""
        assert self.second_phase is not None
        return self.second_phase(
            positions,
            intermediate_tensors,
            gathered_kv_slot=gathered_kv_slot,
        )

    def make_dummy_pp4_phase1_inputs(
        self, hidden: torch.Tensor, *, use_gkv_slot: bool = False
    ) -> IntermediateTensors:
        """Build zero return-trip tensors matching the real Phase-1 signature."""
        rows = hidden.shape[0]
        beta_shape = (rows, 1) if self.model.pp4_boundary_topk is not None else (rows,)
        tensors: dict[str, torch.Tensor] = {
            "hidden_states": hidden,
            "residual": torch.zeros_like(hidden),
            "cycle_input": torch.zeros_like(hidden),
            "beta": hidden.new_zeros(beta_shape),
            **(
                {}
                if use_gkv_slot
                else self.model.pp4_dummy_gathered_kv_inputs(rows, hidden.device)
            ),
        }
        return IntermediateTensors(tensors)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        *,
        loop_exchange: Callable[[IntermediateTensors], IntermediateTensors]
        | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if self.second_phase is None:
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

        gkv_slot = self.model.get_pp4_gathered_kv_slot(0)

        first = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            gathered_kv_slot=gkv_slot,
        )
        assert isinstance(first, IntermediateTensors)
        saved_gathered_kv = self.model.pop_pp4_gathered_kv(first)
        table = self.model.pp4_boundary_topk
        if table is not None:
            # Own the outgoing rows independently of the next indexer's donation.
            first["boundary_topk"] = fresh_buffer(
                table[: first["hidden_states"].shape[0]]
            )
        if loop_exchange is not None:
            second = loop_exchange(first)
        else:
            # Local profiling and warmup have no peer. Exercise both graphs
            # with the same argument structure as the real return trip.
            hidden = first["hidden_states"] + first["residual"]
            second = IntermediateTensors(
                {
                    "hidden_states": hidden,
                    "residual": torch.zeros_like(hidden),
                    "cycle_input": first["cycle_input"]
                    if table is not None
                    else torch.zeros_like(hidden),
                    "beta": first["beta"]
                    if table is not None
                    else hidden.new_zeros((hidden.shape[0],)),
                }
            )
        second.tensors.update(saved_gathered_kv)
        return self.second_phase(positions, second, gathered_kv_slot=gkv_slot)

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
        # Skip fp32 RMSNorm weight precast under PP > 1 prefill so PP4 keeps
        # its bf16 norm fusion and throughput; PP == 1 decode eliminates
        # per-layer runtime weight casts.
        post_load_decode_optimizations(
            self,
            self.config,
            precast_rms_norm=get_pp_group().world_size == 1,
        )


def post_load_decode_optimizations(
    module: nn.Module,
    config: Any,
    *,
    precast_rms_norm: bool,
) -> None:
    """Install post-load TPU decode optimizations shared by backbone and MTP."""
    if precast_rms_norm:
        precast_rms_norm_weights_to_fp32(module)
    kv_lora_rank = getattr(config, "kv_lora_rank", 512)
    if kv_lora_rank is not None:
        prebuild_dcp_mla_ops(int(kv_lora_rank))


class GlmLoopForConditionalGeneration(GlmLoopForCausalLM):
    """Day-0 text-only entrypoint for ``GlmLoopForConditionalGeneration`` checkpoints.

    Ignores ``model.visual.*`` weights and serves the full language backbone
    with ``--language-model-only`` or plain text prompts.
    """
