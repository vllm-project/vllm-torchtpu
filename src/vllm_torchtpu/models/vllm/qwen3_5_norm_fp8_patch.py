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
"""Qwen3.5: the input norm quantizes for the mixer's input projection.

Under TPU_ADD_RMSNORM_FP8_MAX_ROWS the decoder layer asks its input norm for
the residual add + RMSNorm and in_proj_qkvz's (GDN) or qkv_proj's (attention)
per-row FP8 activation in one op (`TpuGemmaRMSNorm.forward_fused`), and hands
the projection the pre-quantized activation. This is the producer/consumer
contract of vLLM's QuantizedActivation, the forward vLLM's own fused-norm
Qwen3.5 decoder runs; vLLM's portable Qwen3Next decoder layer, which TPU
serves, has no hook for it, so the forward is replaced here. The post-attention
norm and the MLP run as upstream.

Under TPU_QK_NORM_ROPE_MAX_ROWS a full-attention layer runs its per-head q/k
RMSNorm, in-graph RoPE and gate split as one op (`_attention_forward`,
kernels/qk_norm_rope.py) between qkv_proj and the attention; it needs
in-graph RoPE (`tpu_rope_in_graph`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

from vllm_torchtpu import envs, rope_in_graph
from vllm_torchtpu.kernels import qk_norm_rope
from vllm_torchtpu.layers.adapter.layernorm import TpuGemmaRMSNorm
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_QWEN3_5_TEXT_MODEL_TYPES = ("qwen3_5_text", "qwen3_5_moe_text")
_UPSTREAM_FORWARD = Qwen3_5DecoderLayer.forward
_UPSTREAM_INIT = Qwen3_5DecoderLayer.__init__


def _build_qk_norm_rope_op(attn: Any) -> Any:
    """The fused q/k norm + RoPE + gate op of a Qwen3NextAttention; raises
    when the layer cannot take it."""
    rope = attn.rotary_emb
    norms = (attn.q_norm, attn.k_norm)
    reasons = [
        why
        for bad, why in (
            (not attn.attn_output_gate, "an output gate"),
            (attn.use_fused_output_gate, "the unfused output gate"),
            (getattr(rope, "_in_graph_spec", None) is None, "in-graph RoPE"),
            (not rope.is_neox_style, "NeoX RoPE"),
            (not all(isinstance(n, TpuGemmaRMSNorm) for n in norms), "Gemma q/k norms"),
            (norms[0].variance_epsilon != norms[1].variance_epsilon, "one norm eps"),
            (
                not qk_norm_rope.supports_heads(attn.head_dim, rope.rotary_dim),
                "a 128-multiple head_dim and rotary_dim <= 128",
            ),
        )
        if bad
    ]
    if reasons:
        raise ValueError(f"TPU_QK_NORM_ROPE_MAX_ROWS requires {', '.join(reasons)}")
    # Deferred: the custom_ops package imports the layer modules.
    from vllm_torchtpu.layers.adapter.custom_ops import qk_norm_rope_op

    return qk_norm_rope_op.build_qk_norm_rope_op(
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        rope.rotary_dim,
        norms[0].variance_epsilon,
        envs.TPU_QK_NORM_ROPE_MAX_ROWS,
    )


def _patched_init(self: Qwen3_5DecoderLayer, *args: Any, **kwargs: Any) -> None:
    _UPSTREAM_INIT(self, *args, **kwargs)
    self.qk_norm_rope_op = (
        _build_qk_norm_rope_op(self.self_attn)
        if envs.TPU_QK_NORM_ROPE_MAX_ROWS and self.layer_type == "full_attention"
        else None
    )


# Mirrors vLLM 0.34.0's Qwen3NextAttention.forward with `_project_qkv_gate`'s
# split, q/k norms and rotary embedding as one op; keep in step.
def _attention_forward(
    attn: Any, op: Any, positions: torch.Tensor, hidden_states: Any
) -> torch.Tensor:
    qkv, _ = attn.qkv_proj(hidden_states)
    v = qkv[..., 2 * attn.q_size + attn.kv_size :]
    cos_sin = rope_in_graph.in_graph_cos_sin(attn.rotary_emb, positions, qkv.dtype)
    q, k, gate = op(
        qkv, attn.q_norm._get_f32_weight(), attn.k_norm._get_f32_weight(), cos_sin
    )
    attn_output = attn.attn(q, k, v)
    output, _ = attn.o_proj(attn_output * torch.sigmoid(gate))
    return output


def _apply_layer_scale(hidden_states: torch.Tensor, scale: Any) -> torch.Tensor:
    if hidden_states.dim() == 2:
        return hidden_states * (scale.to(hidden_states.dtype)[0] + 1)
    return hidden_states * (scale.to(hidden_states.dtype) + 1)


# Mirrors vLLM 0.34.0's Qwen3NextDecoderLayer.forward without its
# sequence-parallel branches (which fall back to it below); keep in step.
def _norm_fp8_forward(
    self: Qwen3_5DecoderLayer,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    positions: torch.Tensor,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    if self.use_attn_reduce_scatter_for_moe:
        # Sequence-parallel MoE all-gathers the normed rows first.
        return _UPSTREAM_FORWARD(self, hidden_states, residual, positions, **kwargs)

    is_gdn = self.layer_type == "linear_attention"
    in_proj = (
        getattr(self.linear_attn, "in_proj_qkvz", None)
        if is_gdn
        else self.self_attn.qkv_proj
    )
    # GDN's in_proj_ba reads the unquantized normed activation.
    in_proj_input, hidden_states, residual = self.input_layernorm.forward_fused(
        hidden_states, residual, in_proj, write_y=is_gdn
    )
    if is_gdn:
        hidden_states = self.linear_attn(
            hidden_states=hidden_states, qkvz_input=in_proj_input
        )
    elif self.layer_type == "full_attention":
        attn_input = hidden_states if in_proj_input is None else in_proj_input
        if self.qk_norm_rope_op is not None:
            hidden_states = _attention_forward(
                self.self_attn, self.qk_norm_rope_op, positions, attn_input
            )
        else:
            hidden_states = self.self_attn(
                hidden_states=attn_input, positions=positions
            )
    else:
        raise ValueError("Invalid layer_type")
    if self.layer_scale:
        hidden_states = _apply_layer_scale(hidden_states, self.attn_layer_scale)

    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    hidden_states = self.mlp(hidden_states)
    if self.layer_scale:
        hidden_states = _apply_layer_scale(hidden_states, self.ffn_layer_scale)
    return hidden_states, residual


def maybe_patch_qwen3_5_norm_fp8(model_config: ModelConfig | None) -> bool | None:
    """Returns False until a Qwen3.5 model config is available."""
    if not (envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS or envs.TPU_QK_NORM_ROPE_MAX_ROWS):
        return None
    if (
        model_config is None
        or model_config.hf_text_config.model_type not in _QWEN3_5_TEXT_MODEL_TYPES
    ):
        return False
    # Both replace the same decoder forward.
    if envs.TPU_ATTN_MOE_OVERLAP:
        raise ValueError(
            "The fused Qwen3.5 decoder norms require TPU_ATTN_MOE_OVERLAP=False"
        )
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise ValueError(
            "The fused Qwen3.5 decoder norms require TPU_MOE_SEQUENCE_PARALLEL=False"
        )
    Qwen3_5DecoderLayer.__init__ = _patched_init
    Qwen3_5DecoderLayer.forward = _norm_fp8_forward
    logger.info(
        "Applied TPU patch: Qwen3.5 fused decoder norms "
        "(TPU_ADD_RMSNORM_FP8_MAX_ROWS=%d, TPU_QK_NORM_ROPE_MAX_ROWS=%d).",
        envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS,
        envs.TPU_QK_NORM_ROPE_MAX_ROWS,
    )
    return None
