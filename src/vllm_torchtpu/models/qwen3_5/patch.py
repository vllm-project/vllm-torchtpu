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
"""Opt-in TPU patch to de-interleave Qwen3NextAttention qkv_proj [q, gate] rows."""

from typing import TYPE_CHECKING, Any

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.models import qwen3_next
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig

logger = init_logger(__name__)

_QWEN3_NEXT_ARCHITECTURES = frozenset(
    {
        "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
    }
)
_DEINTERLEAVE_QGATE_APPLIED_ATTR = "_tpu_deinterleave_qgate_applied"
_PROCESS_WEIGHTS_ATTR = "process_weights_after_loading"

# Pinned to vLLM v0.34.0 in tests/models/qwen3_5/test_patch.py.
UPSTREAM_PROJECT_QKV_GATE = qwen3_next.Qwen3NextAttention._project_qkv_gate
UPSTREAM_PROCESS_WEIGHTS = getattr(
    qwen3_next.Qwen3NextAttention, _PROCESS_WEIGHTS_ATTR, None
)


def _deinterleave_1d(
    tensor: torch.Tensor, num_heads: int, head_dim: int
) -> torch.Tensor:
    n_out = tensor.shape[0]
    qg_size = 2 * num_heads * head_dim
    qg = tensor[:qg_size].view(num_heads, 2, head_dim).transpose(0, 1).reshape(qg_size)
    return torch.cat([qg, tensor[qg_size:]], dim=0) if n_out > qg_size else qg


def _deinterleave_qgate_tensors(
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_heads: int,
    head_dim: int,
    *,
    flipped: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Reorder [num_heads, 2, head_dim] -> [2, num_heads, head_dim] on output dim."""
    qg_size = 2 * num_heads * head_dim
    if flipped:
        n_in, n_out = weight.shape
        w_qg = (
            weight[:, :qg_size]
            .view(n_in, num_heads, 2, head_dim)
            .transpose(1, 2)
            .reshape(n_in, qg_size)
        )
        w_new = (
            torch.cat([w_qg, weight[:, qg_size:]], dim=1) if n_out > qg_size else w_qg
        )
    else:
        n_out, n_in = weight.shape
        w_qg = (
            weight[:qg_size, :]
            .view(num_heads, 2, head_dim, n_in)
            .transpose(0, 1)
            .reshape(qg_size, n_in)
        )
        w_new = (
            torch.cat([w_qg, weight[qg_size:, :]], dim=0) if n_out > qg_size else w_qg
        )
    s_new = (
        _deinterleave_1d(weight_scale, num_heads, head_dim)
        if weight_scale is not None
        else None
    )
    b_new = _deinterleave_1d(bias, num_heads, head_dim) if bias is not None else None
    return w_new, s_new, b_new


def _patched_process_weights_after_loading(self: Any) -> None:
    if UPSTREAM_PROCESS_WEIGHTS is not None:
        UPSTREAM_PROCESS_WEIGHTS(self)
    if (
        not self.attn_output_gate
        or getattr(self, "use_fused_qk_norm_rope_gate", False)
        or not hasattr(self, "qkv_proj")
    ):
        return
    qkv_proj = self.qkv_proj
    if getattr(qkv_proj, _DEINTERLEAVE_QGATE_APPLIED_ATTR, False):
        return
    vllm_config = get_current_vllm_config_or_none()
    if (vllm_config is not None and vllm_config.lora_config is not None) or hasattr(
        qkv_proj, "base_layer"
    ):
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: LoRA is enabled."
        )
        return
    if vllm_config is not None and vllm_config.weight_transfer_config is not None:
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: "
            "RL weight transfer is enabled."
        )
        return
    raw_weight = getattr(qkv_proj, "weight", None)
    if raw_weight is None or raw_weight.ndim != 2:
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: "
            "qkv_proj has no 2-D weight."
        )
        return
    if getattr(qkv_proj, "weight_scale_inv", None) is not None:
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: "
            "qkv_proj retains weight_scale_inv."
        )
        return

    flipped = bool(getattr(qkv_proj, WEIGHT_FLIPPED_ATTR, False))
    n_out = raw_weight.shape[1] if flipped else raw_weight.shape[0]
    qg_size = 2 * self.num_heads * self.head_dim
    if n_out < qg_size:
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: "
            "n_out=%d is smaller than 2*num_heads*head_dim=%d.",
            n_out,
            qg_size,
        )
        return

    raw_scale = getattr(qkv_proj, "weight_scale", None)
    if raw_scale is not None and (raw_scale.ndim != 1 or raw_scale.shape[0] != n_out):
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: "
            "expected 1-D per-channel weight_scale of length %d, got shape %s.",
            n_out,
            tuple(raw_scale.shape),
        )
        return

    raw_bias = getattr(qkv_proj, "bias", None)
    if raw_bias is not None and (raw_bias.ndim != 1 or raw_bias.shape[0] != n_out):
        logger.info_once(
            "Skipping load-time qkv_proj [q, gate] de-interleave: "
            "bias shape %s does not match n_out=%d.",
            tuple(raw_bias.shape),
            n_out,
        )
        return

    w_new, s_new, b_new = _deinterleave_qgate_tensors(
        raw_weight.data,
        raw_scale.data if raw_scale is not None else None,
        raw_bias.data if raw_bias is not None else None,
        self.num_heads,
        self.head_dim,
        flipped=flipped,
    )
    qkv_proj.weight.data = fresh_buffer(w_new)
    tensors_to_sync: list[torch.Tensor] = [qkv_proj.weight]
    if s_new is not None:
        qkv_proj.weight_scale.data = fresh_buffer(s_new)
        tensors_to_sync.append(qkv_proj.weight_scale)
    if b_new is not None:
        replace_parameter(
            qkv_proj,
            "bias",
            torch.nn.Parameter(fresh_buffer(b_new), requires_grad=False),
        )
        tensors_to_sync.append(qkv_proj.bias)
    if qkv_proj.weight.device.type == "tpu":
        synchronize_tensors(tensors_to_sync)
    setattr(qkv_proj, _DEINTERLEAVE_QGATE_APPLIED_ATTR, True)


def _patched_project_qkv_gate(
    self: Any,
    qkv: torch.Tensor,
    positions: torch.Tensor,
):
    # Tracks upstream vLLM v0.34.0 Qwen3NextAttention._project_qkv_gate eager
    # gated branch, replacing per-head view+chunk with contiguous split.
    if (
        self.attn_output_gate
        and not getattr(self, "use_fused_qk_norm_rope_gate", False)
        and getattr(self.qkv_proj, _DEINTERLEAVE_QGATE_APPLIED_ATTR, False)
    ):
        q, gate, k, v = qkv.split(
            [self.q_size, self.q_size, self.kv_size, self.kv_size],
            dim=-1,
        )
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
            -1, self.num_heads * self.head_dim
        )
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
            -1, self.num_kv_heads * self.head_dim
        )
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate
    return UPSTREAM_PROJECT_QKV_GATE(self, qkv, positions)


# TODO(https://github.com/vllm-project/vllm/issues/74757): Remove this patch
# once upstream vLLM supports a contiguous [q, gate] qkv_proj layout for
# Qwen3NextAttention.
def maybe_patch_qwen3_next_deinterleave_qgate(
    model_config: "ModelConfig | None" = None,
    vllm_config: "VllmConfig | None" = None,
) -> bool | None:
    """Install Qwen3NextAttention qkv_proj [q, gate] de-interleave when opted in."""
    if vllm_config is None:
        vllm_config = get_current_vllm_config_or_none()
    if not additional_config_flags.additional_config_bool(
        vllm_config, additional_config_flags.QWEN3_NEXT_DEINTERLEAVE_QGATE_KEY
    ):
        return False
    if (
        model_config is None
        or model_config.architecture not in _QWEN3_NEXT_ARCHITECTURES
    ):
        if model_config is not None:
            logger.warning_once(
                "tpu_qwen3_next_deinterleave_qgate has no effect on architecture %s.",
                model_config.architecture,
            )
        return False
    if vllm_config is not None and vllm_config.lora_config is not None:
        logger.info_once(
            "Skipping Qwen3NextAttention qkv_proj de-interleave patch: LoRA is enabled."
        )
        return False
    if vllm_config is not None and vllm_config.weight_transfer_config is not None:
        logger.info_once(
            "Skipping Qwen3NextAttention qkv_proj de-interleave patch: "
            "RL weight transfer is enabled."
        )
        return False
    attn_cls = qwen3_next.Qwen3NextAttention
    if attn_cls._project_qkv_gate is not UPSTREAM_PROJECT_QKV_GATE:
        return None
    setattr(attn_cls, _PROCESS_WEIGHTS_ATTR, _patched_process_weights_after_loading)
    attn_cls._project_qkv_gate = _patched_project_qkv_gate
    logger.info(
        "Applied TPU patch: Qwen3NextAttention load-time qkv_proj [q, gate] "
        "de-interleave."
    )
    return None
