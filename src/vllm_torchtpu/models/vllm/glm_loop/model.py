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
from vllm.distributed import get_pp_group, tensor_model_parallel_all_reduce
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
    DeepseekV2MLP,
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

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import (
    run_shared_expert_overlap_decoder_layer,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.logger import init_logger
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

logger = init_logger(__name__)

# IntermediateTensors key carrying the cycle-entry residual stream across loop
# stages (e.g. PP1 -> PP2 on the final loop cycle so PP2 applies the final damp
# gate before handing off to PP3).
CYCLE_INPUT_KEY = "glm_loop_cycle_input"


def _normalize_positions(positions: torch.Tensor) -> torch.Tensor:
    """Text-only MRoPE collapses identical [3, T] axes to [T]."""
    return positions[0] if positions.ndim == 2 else positions


def _is_per_channel_fp8_linear(linear: Any) -> bool:
    """True when `linear` is a TPU per-channel `(k, n)` FP8 linear without bias."""
    if linear is None:
        return False
    qm = getattr(linear, "quant_method", None)
    if not isinstance(qm, VllmFp8LinearMethodTPU):
        return False
    if not getattr(linear, WEIGHT_FLIPPED_ATTR, False):
        return False
    if getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False):
        return False
    if getattr(linear, "bias", None) is not None:
        return False
    weight = getattr(linear, "weight", None)
    scale = getattr(linear, "weight_scale", None)
    if (
        weight is None
        or scale is None
        or not isinstance(weight, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
    ):
        return False
    return (
        weight.ndim == 2
        and weight.dtype == torch.float8_e4m3fn
        and weight.device.type == "tpu"
        and scale.ndim == 1
        and scale.shape[0] == weight.shape[1]
    )


def _find_shared_experts_mlp(moe: DeepseekV2MoE) -> nn.Module | None:
    """Locate the underlying `DeepseekV2MLP` for MoE `shared_experts`."""
    shared = getattr(moe, "shared_experts", None)
    if shared is not None and hasattr(shared, "gate_up_proj"):
        return cast(nn.Module, shared)
    experts = getattr(moe, "experts", None)
    wrapped = getattr(experts, "_shared_experts", None) if experts is not None else None
    inner = getattr(wrapped, "_layer", None) if wrapped is not None else None
    if inner is not None and hasattr(inner, "gate_up_proj"):
        return cast(nn.Module, inner)
    return None


def _is_eligible_fused_gated_mlp(mlp: Any) -> bool:
    if mlp is None:
        return False
    gate_up = getattr(mlp, "gate_up_proj", None)
    down = getattr(mlp, "down_proj", None)
    act_fn = getattr(mlp, "act_fn", None)
    if not (_is_per_channel_fp8_linear(gate_up) and _is_per_channel_fp8_linear(down)):
        return False
    assert gate_up is not None and down is not None
    if type(act_fn).__name__ != "SiluAndMul":
        return False
    return gate_up.weight.shape[1] == 2 * down.weight.shape[0]


# Traced-safe transient handoff from `post_attention_layernorm` to MoE
# `shared_experts` inside `@support_torch_compile` (avoids mutating nn.Module
# attributes during TorchDynamo tracing). Stores `(shared_mlp, shape, x_q, x_s)`
# so `DeepseekV2MoE.forward`'s `.view(-1, hidden_dim)` wrapper still hits the
# pre-quantized buffers without re-quantizing `normed_bf16`.
_shared_prequant: tuple[nn.Module, torch.Size, torch.Tensor, torch.Tensor] | None = None


def _effective_glm_loop_w8a16_max_rows(linear: Any) -> int:
    base = int(getattr(getattr(linear, "quant_method", None), "w8a16_max_rows", 0))
    return max(base, envs.TPU_GLM_LOOP_W8A16_MAX_ROWS)


class _FusedGlmLoopSharedMLP(DeepseekV2MLP):
    """In-place retyped `DeepseekV2MLP` running fused `gate_up + SiluAndMul + down`."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global _shared_prequant
        gate_up = self.gate_up_proj
        down = self.down_proj
        w8a16_max_rows = int(
            getattr(
                self,
                "_tpu_w8a16_max_rows",
                _effective_glm_loop_w8a16_max_rows(gate_up),
            )
        )
        ctx = _shared_prequant
        if ctx is not None and ctx[0] is self and x.shape == ctx[1]:
            _shared_prequant = None
            out = fp8_linear_op.fused_prequantized_fp8_gated_mlp(
                x,
                ctx[2],
                ctx[3],
                gate_up.weight,
                gate_up.weight_scale,
                down.weight,
                down.weight_scale,
                w8a16_max_rows,
            )
        else:
            out = fp8_linear_op.fused_fp8_gated_mlp(
                x,
                gate_up.weight,
                gate_up.weight_scale,
                down.weight,
                down.weight_scale,
                w8a16_max_rows,
            )
        if (
            getattr(down, "reduce_results", False)
            and int(getattr(down, "tp_size", 1)) > 1
        ):
            out = tensor_model_parallel_all_reduce(out)
        return out


def _forward_glm_loop_decoder_layer(
    layer: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    llama_4_scaling: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared decoder-layer forward for Cycle 0 and Cycle 1 with fused norm+quant."""
    fused_attn_in = getattr(layer, "_tpu_fused_attn_in", None)
    if fused_attn_in is not None:
        mla_wrapper = layer.self_attn.mla_attn
        qkv_proj = mla_wrapper.fused_qkv_a_proj
        ln = layer.input_layernorm
        eps = float(ln.variance_epsilon)
        w8a16 = int(fused_attn_in["w8a16_max_rows"])
        mode = fused_attn_in["mode"]
        indexer_kw: torch.Tensor | None = None
        mla_input = residual
        if mode == "bf16_indexer":
            if residual is None:
                residual = hidden_states
                normed_bf16, x_q, x_s = fp8_linear_op.fused_rmsnorm_bf16_and_fp8_quant(
                    hidden_states, ln.weight, eps, w8a16
                )
            else:
                normed_bf16, x_q, x_s, residual = (
                    fp8_linear_op.fused_add_rmsnorm_bf16_and_fp8_quant(
                        hidden_states, residual, ln.weight, eps, w8a16
                    )
                )
            qkv_lora = fp8_linear_op.prequantized_or_w8a16_fp8_matmul(
                normed_bf16,
                x_q,
                x_s,
                qkv_proj.weight,
                qkv_proj.weight_scale,
                w8a16,
            )
            mla_input = normed_bf16
        elif residual is None:
            residual = hidden_states
            mla_input = residual
            if mode == "dual_indexer":
                idx_wk = mla_wrapper.indexer.wk_weights_proj
                qkv_lora, indexer_kw = fp8_linear_op.fused_rmsnorm_fp8_dual_linear(
                    hidden_states,
                    ln.weight,
                    qkv_proj.weight,
                    qkv_proj.weight_scale,
                    idx_wk.weight,
                    idx_wk.weight_scale,
                    eps,
                    w8a16,
                )
            else:
                qkv_lora = fp8_linear_op.fused_rmsnorm_fp8_linear(
                    hidden_states,
                    ln.weight,
                    qkv_proj.weight,
                    qkv_proj.weight_scale,
                    eps,
                    w8a16,
                )
        else:
            if mode == "dual_indexer":
                idx_wk = mla_wrapper.indexer.wk_weights_proj
                (
                    qkv_lora,
                    indexer_kw,
                    residual,
                ) = fp8_linear_op.fused_add_rmsnorm_fp8_dual_linear(
                    hidden_states,
                    residual,
                    ln.weight,
                    qkv_proj.weight,
                    qkv_proj.weight_scale,
                    idx_wk.weight,
                    idx_wk.weight_scale,
                    eps,
                    w8a16,
                )
            else:
                qkv_lora, residual = fp8_linear_op.fused_add_rmsnorm_fp8_linear(
                    hidden_states,
                    residual,
                    ln.weight,
                    qkv_proj.weight,
                    qkv_proj.weight_scale,
                    eps,
                    w8a16,
                )
            mla_input = residual
        assert mla_input is not None
        hidden_states = mla_wrapper(
            positions,
            mla_input,
            llama_4_scaling,
            qkv_lora_override=qkv_lora,
            indexer_kw_override=indexer_kw,
        )
    else:
        if residual is None:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)
        hidden_states = layer.self_attn(positions, hidden_states, llama_4_scaling)

    fused_mlp_mode = getattr(layer, "_tpu_fused_mlp_mode", None)
    if fused_mlp_mode == "dense":
        mlp = layer.mlp
        ln = layer.post_attention_layernorm
        w8a16 = int(
            getattr(
                layer,
                "_tpu_dense_mlp_w8a16_max_rows",
                _effective_glm_loop_w8a16_max_rows(mlp.gate_up_proj),
            )
        )
        hidden_states, residual = fp8_linear_op.fused_add_rmsnorm_fp8_gated_mlp(
            hidden_states,
            residual,
            ln.weight,
            mlp.gate_up_proj.weight,
            mlp.gate_up_proj.weight_scale,
            mlp.down_proj.weight,
            mlp.down_proj.weight_scale,
            float(ln.variance_epsilon),
            w8a16,
        )
        if (
            getattr(mlp.down_proj, "reduce_results", False)
            and int(getattr(mlp.down_proj, "tp_size", 1)) > 1
        ):
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states, residual

    if fused_mlp_mode == "moe_shared":
        global _shared_prequant
        shared_mlp = layer._tpu_shared_experts_mlp
        ln = layer.post_attention_layernorm
        w8a16 = int(
            getattr(
                shared_mlp,
                "_tpu_w8a16_max_rows",
                _effective_glm_loop_w8a16_max_rows(shared_mlp.gate_up_proj),
            )
        )
        normed_bf16, x_q, x_s, residual = (
            fp8_linear_op.fused_add_rmsnorm_bf16_and_fp8_quant(
                hidden_states,
                residual,
                ln.weight,
                float(ln.variance_epsilon),
                w8a16,
            )
        )
        prev_prequant = _shared_prequant
        _shared_prequant = (shared_mlp, normed_bf16.shape, x_q, x_s)
        try:
            hidden_states = layer.mlp(normed_bf16)
        finally:
            _shared_prequant = prev_prequant
        return hidden_states, residual

    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    hidden_states = layer.mlp(hidden_states)
    return hidden_states, residual


class GlmLoopCycle0DecoderLayer(DeepseekV2DecoderLayer):
    """Cycle 0 / prelude / coda decoder layer sharing fused norm+quant execution."""

    def _forward_fused(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _forward_glm_loop_decoder_layer(
            self, positions, hidden_states, residual, llama_4_scaling
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            getattr(self, "_tpu_fused_attn_in", None) is not None
            or getattr(self, "_tpu_fused_mlp_mode", None) is not None
        ):
            return run_shared_expert_overlap_decoder_layer(
                self,
                self._forward_fused,
                positions,
                hidden_states,
                residual,
                llama_4_scaling,
            )
        return super().forward(positions, hidden_states, residual, llama_4_scaling)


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
        return _forward_glm_loop_decoder_layer(
            self, positions, hidden_states, residual, llama_4_scaling
        )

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

        layer = GlmLoopCycle0DecoderLayer(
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


def arm_glm_loop_fusions(model: nn.Module) -> int:
    """Arm fused norm/FP8-quant/MLA/shared-expert ops on a loaded GLM-5.4 model.

    Runs once after `process_weights_after_loading` has materialized TPU
    per-channel FP8 `(k, n)` weights and `W_UK_T`/`W_UV`, before `torch.compile`.
    Returns the number of decoder layers armed.
    """
    if not envs.TPU_GLM_LOOP_FUSED_NORM_QUANT:
        return 0
    if not isinstance(model, GlmLoopForCausalLM):
        return 0
    backbone = cast(GlmLoopModel, model.model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        return 0

    # Ensure all custom-op bridges are built outside torch.compile tracing.
    fp8_linear_op.register_fp8_linear_ops()

    counts = {
        "layers": 0,
        "attn_in": 0,
        "attn_in_bf16_idx": 0,
        "qa_qb": 0,
        "fused_q": 0,
        "w_uv_o": 0,
        "dense_mlp": 0,
        "moe_shared": 0,
    }
    armed_shared_mlps: set[int] = set()

    for layer in layers:
        if not isinstance(
            layer, (GlmLoopCycle0DecoderLayer, GlmLoopLaterCycleDecoderLayer)
        ):
            continue
        if getattr(layer, "use_sequence_parallel_moe", False):
            continue

        layer_armed = False
        self_attn = getattr(layer, "self_attn", None)
        mla = getattr(self_attn, "mla_attn", None)
        if mla is not None:
            has_active_indexer = (
                bool(getattr(mla, "is_sparse", False))
                and getattr(mla, "indexer", None) is not None
                and not bool(getattr(mla, "skip_topk", False))
            )
            in_ln = getattr(layer, "input_layernorm", None)
            qkv_a = getattr(mla, "fused_qkv_a_proj", None)
            if (
                in_ln is not None
                and getattr(in_ln, "variance_size_override", None) is None
                and getattr(mla, "kimi_preprocess", None) is None
                and getattr(mla, "g_proj", None) is None
                and getattr(mla, "q_lora_rank", None) is not None
                and _is_per_channel_fp8_linear(qkv_a)
            ):
                assert qkv_a is not None
                qkv_w8a16 = _effective_glm_loop_w8a16_max_rows(qkv_a)
                if has_active_indexer:
                    idx_wk = getattr(mla.indexer, "wk_weights_proj", None)
                    if _is_per_channel_fp8_linear(idx_wk):
                        layer._tpu_fused_attn_in = {
                            "mode": "dual_indexer",
                            "w8a16_max_rows": qkv_w8a16,
                        }
                        counts["attn_in"] += 1
                        layer_armed = True
                    else:
                        layer._tpu_fused_attn_in = {
                            "mode": "bf16_indexer",
                            "w8a16_max_rows": qkv_w8a16,
                        }
                        counts["attn_in"] += 1
                        counts["attn_in_bf16_idx"] += 1
                        layer_armed = True
                else:
                    layer._tpu_fused_attn_in = {
                        "mode": "single",
                        "w8a16_max_rows": qkv_w8a16,
                    }
                    counts["attn_in"] += 1
                    layer_armed = True

            qa_ln = getattr(mla, "q_a_layernorm", None)
            q_b = getattr(mla, "q_b_proj", None)
            if (
                qa_ln is not None
                and getattr(qa_ln, "variance_size_override", None) is None
                and _is_per_channel_fp8_linear(q_b)
            ):
                assert q_b is not None
                qb_w8a16 = _effective_glm_loop_w8a16_max_rows(q_b)
                if has_active_indexer:
                    idx_wq = getattr(mla.indexer, "wq_b", None)
                    if _is_per_channel_fp8_linear(idx_wq):
                        mla._tpu_fused_qa_qb = {
                            "dual_indexer": True,
                            "w8a16_max_rows": qb_w8a16,
                        }
                        counts["qa_qb"] += 1
                        layer_armed = True
                else:
                    mla._tpu_fused_qa_qb = {
                        "dual_indexer": False,
                        "w8a16_max_rows": qb_w8a16,
                    }
                    counts["qa_qb"] += 1
                    layer_armed = True

            if (
                envs.TPU_GLM_LOOP_FUSED_SPARSE_Q
                and bool(getattr(mla, "is_sparse", False))
                and not bool(getattr(mla, "dcp_q_replicate", False))
                and getattr(mla, "rotary_emb", None) is not None
                and not getattr(mla.rotary_emb, "is_neox_style", True)
                and int(getattr(mla, "qk_nope_head_dim", 0))
                + int(getattr(mla, "qk_rope_head_dim", 0))
                == 256
                and int(getattr(mla, "kv_lora_rank", 0)) == 512
                and int(getattr(mla, "qk_rope_head_dim", 0)) == 64
            ):
                mla._tpu_fused_sparse_q = True
                counts["fused_q"] += 1
                layer_armed = True

            o_proj = getattr(mla, "o_proj", None)
            if (
                not bool(getattr(mla, "gate_is_fused", False))
                and getattr(mla, "g_proj", None) is None
                and _is_per_channel_fp8_linear(o_proj)
            ):
                assert o_proj is not None
                mla._tpu_fused_w_uv_o_proj = True
                o_proj._tpu_w8a16_max_rows = _effective_glm_loop_w8a16_max_rows(o_proj)
                counts["w_uv_o"] += 1
                layer_armed = True

        post_ln = getattr(layer, "post_attention_layernorm", None)
        mlp = getattr(layer, "mlp", None)
        if (
            post_ln is not None
            and getattr(post_ln, "variance_size_override", None) is None
        ):
            if isinstance(mlp, DeepseekV2MLP) and _is_eligible_fused_gated_mlp(mlp):
                assert mlp is not None
                layer._tpu_fused_mlp_mode = "dense"
                layer._tpu_dense_mlp_w8a16_max_rows = (
                    _effective_glm_loop_w8a16_max_rows(mlp.gate_up_proj)
                )
                counts["dense_mlp"] += 1
                layer_armed = True
            elif isinstance(mlp, DeepseekV2MoE):
                shared_mlp = _find_shared_experts_mlp(mlp)
                if isinstance(
                    shared_mlp, DeepseekV2MLP
                ) and _is_eligible_fused_gated_mlp(shared_mlp):
                    assert shared_mlp is not None
                    if id(shared_mlp) not in armed_shared_mlps:
                        shared_mlp.__class__ = _FusedGlmLoopSharedMLP
                        shared_mlp._tpu_w8a16_max_rows = (
                            _effective_glm_loop_w8a16_max_rows(shared_mlp.gate_up_proj)
                        )
                        armed_shared_mlps.add(id(shared_mlp))
                    layer.__dict__["_tpu_shared_experts_mlp"] = shared_mlp
                    layer.__dict__["_tpu_fused_mlp_mode"] = "moe_shared"
                    counts["moe_shared"] += 1
                    layer_armed = True

        if layer_armed:
            counts["layers"] += 1

    if counts["layers"]:
        logger.info(
            "Armed GLM-5.4 P1-5/OPT-D5 fusions on %d layers "
            "(attn_in=%d [bf16_idx=%d], qa_qb=%d, fused_q=%d, w_uv_o=%d, "
            "dense_mlp=%d, moe_shared=%d, w8a16_max_rows=%d).",
            counts["layers"],
            counts["attn_in"],
            counts["attn_in_bf16_idx"],
            counts["qa_qb"],
            counts["fused_q"],
            counts["w_uv_o"],
            counts["dense_mlp"],
            counts["moe_shared"],
            envs.TPU_GLM_LOOP_W8A16_MAX_ROWS,
        )
    return counts["layers"]
