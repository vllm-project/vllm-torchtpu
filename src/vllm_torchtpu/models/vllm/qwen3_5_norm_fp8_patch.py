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
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig

logger = init_logger(__name__)

_QWEN3_5_TEXT_MODEL_TYPES = ("qwen3_5_text", "qwen3_5_moe_text")
_UPSTREAM_FORWARD = Qwen3_5DecoderLayer.forward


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
        hidden_states = self.self_attn(
            hidden_states=hidden_states if in_proj_input is None else in_proj_input,
            positions=positions,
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
    if not envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS:
        return None
    if (
        model_config is None
        or model_config.hf_text_config.model_type not in _QWEN3_5_TEXT_MODEL_TYPES
    ):
        return False
    # Both replace the same decoder forward.
    if envs.TPU_ATTN_MOE_OVERLAP:
        raise ValueError(
            "TPU_ADD_RMSNORM_FP8_MAX_ROWS requires TPU_ATTN_MOE_OVERLAP=False"
        )
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise ValueError(
            "TPU_ADD_RMSNORM_FP8_MAX_ROWS requires TPU_MOE_SEQUENCE_PARALLEL=False"
        )
    Qwen3_5DecoderLayer.forward = _norm_fp8_forward
    logger.info(
        "Applied TPU patch: Qwen3.5 input norm quantizes for the mixer "
        "projection (TPU_ADD_RMSNORM_FP8_MAX_ROWS=%d).",
        envs.TPU_ADD_RMSNORM_FP8_MAX_ROWS,
    )
    return None
