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
"""Qwen3-Next / Qwen3.5 gated attention: q/k norm, RoPE and gate split fused.

`Qwen3NextAttention._project_qkv_gate` splits the QKV projection into q, the
output gate, k and v, applies the per-head GemmaRMSNorms and the partial NeoX
RoPE. Upstream fuses that only on CUDA/XPU (`use_fused_qk_norm_rope_gate`); on
TPU it defaults to unfused XLA ops when `TPU_FUSED_QK_NORM_ROPE` is off. This
patch runs it as one Pallas call (`layers/adapter/qk_norm_rope.py`) when the
layer's numerics match the kernel's: the `tpu` RMSNorm provider and a NeoX
RoPE that rotates in f32 with per-token [cos | sin] rows, from the in-graph
spec (`rope_in_graph.in_graph_cos_sin`, including mRoPE) or the precomputed
table (`rotary_embedding.table_cos_sin`); the kernel takes the same rows. Any
other layer (including table-mode mRoPE) keeps the upstream method. With an
fp8 KV cache on the Pallas backend the kernel also casts k and v to it, as the
backend's quantize_kv would, and the backend takes k and v already in its cache
dtype as they are.

Off by default pending TPU prefill, decode, and mixed A/B benchmarks and xprof
trace verification across admitted Hq (2, 4, 6, 8).

A patch because the dispatch lives in the model's own method: no vLLM hook
reaches the norm and RoPE of this layer before its attention backend.
"""

from typing import Any

import torch
from jax.experimental.pallas import tpu as pltpu
from vllm import ir
from vllm.model_executor.models import qwen3_next

from vllm_torchtpu import envs, rope_in_graph, tpu_info
from vllm_torchtpu.kernels.fused_attn_proj.gqa import qk_norm_rope as kernel
from vllm_torchtpu.layers.adapter import attention, ir_ops, rotary_embedding
from vllm_torchtpu.layers.adapter.qk_norm_rope import build_qk_norm_rope_op
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

UPSTREAM_INIT = qwen3_next.Qwen3NextAttention.__init__
UPSTREAM_PROJECT_QKV_GATE = qwen3_next.Qwen3NextAttention._project_qkv_gate


def _rotary_dim(rope: Any) -> int | None:
    """The rotary dims of a RoPE whose rows the kernel can take, else None."""
    spec = getattr(rope, "_in_graph_spec", None)
    if spec is not None:
        return spec.rotary_dim if spec.is_neox_style else None
    if rotary_embedding.rotates_with_full_table(rope):
        return rope.rotary_dim
    return None


def fused_qk_norm_rope_blocker(attn: Any) -> str | None:
    """Why the fused kernel would not compute exactly what the upstream method
    does for this layer (given bf16 activations), or None when it would."""
    rotary_dim = _rotary_dim(attn.rotary_emb)
    # The chip's lane count without initializing a TPU client at model build.
    lanes = pltpu.get_tpu_info_for_chip(tpu_info.get_chip_version(), 1).num_lanes
    if rotary_dim is None:
        return f"{type(attn.rotary_emb).__name__} is not an f32 NeoX row RoPE"
    if not attn.attn_output_gate or attn.use_fused_qk_norm_rope_gate:
        return "no output gate, or upstream's own fused path"
    if attn.dual_chunk_attention_config is not None:
        return "dual chunk attention"
    if not kernel.supports(attn.num_heads, attn.head_dim, rotary_dim, lanes):
        return (
            f"{attn.num_heads} q heads of {attn.head_dim}, {rotary_dim} rotary "
            "dims: see qk_norm_rope.supports"
        )
    if attn.q_norm.variance_epsilon != attn.k_norm.variance_epsilon:
        return "q and k norms with different eps"
    priority = ir.ops.rms_norm.get_priority()
    if priority[:1] != [ir_ops.TPU_IR_PROVIDER]:
        return f"rms_norm IR priority {priority}"
    return None


def _init(self: qwen3_next.Qwen3NextAttention, *args: Any, **kwargs: Any) -> None:
    """Upstream's __init__, then the fused op when it applies (built here,
    before torch.compile traces the forward)."""
    UPSTREAM_INIT(self, *args, **kwargs)
    self_any: Any = self
    self_any.tpu_qk_norm_rope = None
    self_any.tpu_qk_kv_dtype = None
    blocker = fused_qk_norm_rope_blocker(self)
    if blocker is not None:
        logger.info_once(
            "Qwen3-Next attention keeps the unfused q/k norm + RoPE: %s.", blocker
        )
        return
    # With a quantized KV cache the kernel quantizes k and v as the Pallas
    # backend would, and the backend takes them as they are.
    impl = self.attn.impl
    kv_dtype: torch.dtype | None = (
        impl.kv_cache_quantized_dtype
        if isinstance(impl, attention.PallasAttentionBackendImpl)
        else None
    )
    self_any.tpu_qk_kv_dtype = kv_dtype
    self_any.tpu_qk_norm_rope = build_qk_norm_rope_op(
        self.num_heads,
        self.num_kv_heads,
        self.head_dim,
        self.q_norm.variance_epsilon,
        kv_dtype,
    )
    logger.info_once(
        "Qwen3-Next attention runs q/k norm + RoPE + gate split as one Pallas "
        "kernel (%s RoPE rows).",
        "table"
        if rotary_embedding.rotates_with_full_table(self.rotary_emb)
        else "in-graph",
    )


def _project_qkv_gate(
    self: qwen3_next.Qwen3NextAttention,
    qkv: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The upstream method's (q, k, v, gate), from one kernel when it applies."""
    # A subclass may skip Qwen3NextAttention.__init__ and so never build the op.
    op = getattr(self, "tpu_qk_norm_rope", None)
    if op is None or qkv.dtype != torch.bfloat16:
        return UPSTREAM_PROJECT_QKV_GATE(self, qkv, positions)
    # The rows the layer's RoPE rotates with; the post-load in-graph sweep may
    # have replaced a table after __init__.
    spec = getattr(self.rotary_emb, "_in_graph_spec", None)
    if spec is not None:
        cos_sin, _ = rope_in_graph.in_graph_cos_sin(spec, positions, qkv.dtype)
    else:
        cos_sin = rotary_embedding.table_cos_sin(self.rotary_emb, positions, qkv)
    # GemmaRMSNorm.forward_native's f32 weight, (1 + w).
    q_norm_w = (self.q_norm.weight.float() + 1.0).view(1, -1)
    k_norm_w = (self.k_norm.weight.float() + 1.0).view(1, -1)
    if getattr(self, "tpu_qk_kv_dtype", None) is None:
        q, k, gate = op(qkv, q_norm_w, k_norm_w, cos_sin)
        v = qkv[:, -self.kv_size :]
    else:
        # The scales the backend's quantize_kv reads, constants at trace time.
        scales = (self.attn._k_scale_float, self.attn._v_scale_float)
        if 0.0 in scales:
            raise ValueError("k_scale_float and v_scale_float must be non-zero")
        kv_scales = qkv.new_tensor(scales, dtype=torch.float32)
        q, k, v, gate = op(qkv, q_norm_w, k_norm_w, cos_sin, kv_scales)
    return q.view(-1, self.q_size), k, v, gate


_QWEN3_NEXT_MODEL_TYPES = frozenset(
    {
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    }
)


def maybe_patch_qwen3_next_qk_norm_rope(
    model_config: Any = None,
) -> bool | None:
    """Install the fused q/k norm + RoPE dispatch when TPU_FUSED_QK_NORM_ROPE=1."""
    if not envs.TPU_FUSED_QK_NORM_ROPE:
        return None
    text_config = getattr(model_config, "hf_text_config", None)
    if getattr(text_config, "model_type", None) not in _QWEN3_NEXT_MODEL_TYPES:
        return False
    qwen3_next.Qwen3NextAttention.__init__ = _init
    qwen3_next.Qwen3NextAttention._project_qkv_gate = _project_qkv_gate
    logger.info("Applied TPU patch: Qwen3-Next fused q/k norm + RoPE + gate split.")
    return None
