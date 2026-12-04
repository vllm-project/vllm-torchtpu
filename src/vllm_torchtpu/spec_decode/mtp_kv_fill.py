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
"""KV-only non-tip fill and tip-only step-0 helpers for single-layer Qwen3.5 MTP."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_torchtpu.layers.adapter.kv_cache_update import (
    attention_skip_kv_update_for_layer,
    init_kv_update_op,
    pallas_kv_cache_update_for_layer,
    supports_s2b_kv_update,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    quantized_matmul,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)


def is_qwen35_single_layer_mtp_eligible(draft_model: Any) -> bool:
    """Return True when `draft_model` is a 1-layer non-SP Qwen3.5/3.6 MTP draft."""
    predictor = getattr(draft_model, "model", None)
    if predictor is None:
        return False
    if getattr(predictor, "num_mtp_layers", 0) != 1:
        return False
    layers = getattr(predictor, "layers", None)
    if layers is None or len(layers) != 1:
        return False
    mtp_layer = layers[0]
    if getattr(mtp_layer, "layer_type", None) != "full_attention":
        return False
    if getattr(mtp_layer, "use_attn_reduce_scatter_for_moe", False):
        return False
    if getattr(mtp_layer, "layer_scale", False):
        return False
    self_attn = getattr(mtp_layer, "self_attn", None)
    if self_attn is None or not callable(getattr(self_attn, "_project_qkv_gate", None)):
        return False
    attn = getattr(self_attn, "attn", None)
    return attn is not None and supports_s2b_kv_update(attn)


def project_kv_only(qkv_proj: Any, x: torch.Tensor, attn: Any) -> torch.Tensor:
    """Compute only the K+V slices `[kv_offset : kv_offset + 2 * kv_size]`."""
    kv_offset = (2 if getattr(attn, "attn_output_gate", True) else 1) * attn.q_size
    kv_end = kv_offset + 2 * attn.kv_size
    quant_method = getattr(qkv_proj, "quant_method", None)
    if isinstance(quant_method, VllmFp8LinearMethodTPU) and not getattr(
        qkv_proj, "skip_bias_add", False
    ):
        weight = qkv_proj.weight
        if getattr(qkv_proj, KEEP_VLLM_LAYOUT_ATTR, False):
            weight_kv = weight[kv_offset:kv_end, :].transpose(0, 1)
        else:
            weight_kv = weight[:, kv_offset:kv_end]
        w_s = qkv_proj.weight_scale
        scale_kv = (
            w_s[kv_offset:kv_end] if w_s.ndim == 1 else w_s[..., kv_offset:kv_end]
        )
        if not torch.compiler.is_compiling():
            weight_kv = weight_kv.contiguous()
            scale_kv = scale_kv.contiguous()
        kv = quantized_matmul(
            x,
            weight_kv,
            scale_kv,
            w8a16_max_rows=quant_method.w8a16_max_rows,
        )
        bias = getattr(qkv_proj, "bias", None)
        if bias is not None:
            kv = kv + bias[kv_offset:kv_end]
        return kv
    if isinstance(quant_method, UnquantizedLinearMethod) and not getattr(
        qkv_proj, "skip_bias_add", False
    ):
        bias = getattr(qkv_proj, "bias", None)
        bias_kv = None if bias is None else bias[kv_offset:kv_end]
        keep_layout = bool(getattr(qkv_proj, KEEP_VLLM_LAYOUT_ATTR, False))
        is_flipped = (
            isinstance(quant_method, VllmUnquantizedLinearMethod)
            or bool(getattr(qkv_proj, WEIGHT_FLIPPED_ATTR, False))
        ) and not keep_layout
        if is_flipped:
            weight_kv = qkv_proj.weight[:, kv_offset:kv_end]
            if not torch.compiler.is_compiling():
                weight_kv = weight_kv.contiguous()
            if bias_kv is None:
                return torch.matmul(x, weight_kv)
            orig_out_shape = (*x.shape[:-1], weight_kv.shape[-1])
            x_2d = x.reshape(-1, x.shape[-1])
            return torch.addmm(bias_kv, x_2d, weight_kv).reshape(orig_out_shape)
        weight_kv = qkv_proj.weight[kv_offset:kv_end, :]
        if not torch.compiler.is_compiling():
            weight_kv = weight_kv.contiguous()
        return F.linear(x, weight_kv, bias_kv)
    qkv, _ = qkv_proj(x)
    return qkv[..., kv_offset:kv_end]


def mtp_kv_fill_step0(
    mtp: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Run step-0 `fc`, K/V projection + norm + RoPE + in-place KV scatter.

    Skips Q projection, Q norm/RoPE, RPAv3 attention, sigmoid gate, o_proj,
    post_attention_layernorm, MLP, final norm, and both TP AllReduces across
    all `M` tokens. Returns pre-layer `h_fc` (`[M, hidden_size]`).
    """
    predictor = mtp.model
    embeds = predictor.embed_input_ids(input_ids)
    embeds = predictor.pre_fc_norm_embedding(embeds)
    hidden_states = predictor.pre_fc_norm_hidden(hidden_states)
    h_fc = predictor.fc(torch.cat([embeds, hidden_states], dim=-1))

    mtp_layer = predictor.layers[0]
    attn = mtp_layer.self_attn
    x = mtp_layer.input_layernorm(h_fc)
    kv = project_kv_only(attn.qkv_proj, x, attn)
    k, v = kv.split([attn.kv_size, attn.kv_size], dim=-1)
    k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim)).view(
        -1, attn.num_kv_heads * attn.head_dim
    )
    _, k = attn.rotary_emb(positions, k[:, : attn.head_dim], k)
    pallas_kv_cache_update_for_layer(attn.attn, k, v)
    return h_fc


def mtp_tip_step0_forward(
    mtp: Any,
    positions: torch.Tensor,
    h_fc: torch.Tensor,
) -> torch.Tensor:
    """Run step-0 decoder + final norm on gathered tip rows `[p, hidden_size]`.

    Uses precomputed `h_fc` (skipping embed + pre_fc_norms + fc) and reads the
    already-written KV cache via `skip_kv_update=True` (zero duplicate KV write).
    """
    predictor = mtp.model
    mtp_layer = predictor.layers[0]
    attn = mtp_layer.self_attn
    residual = h_fc
    x = mtp_layer.input_layernorm(h_fc)
    qkv, _ = attn.qkv_proj(x)
    q, _, _, gate = attn._project_qkv_gate(qkv, positions)
    attn_out = attention_skip_kv_update_for_layer(attn.attn, q)
    if gate is not None:
        attn_out = attn_out * torch.sigmoid(gate)
    attn_out, _ = attn.o_proj(attn_out)
    x_post, residual = mtp_layer.post_attention_layernorm(attn_out, residual)
    mlp_out = mtp_layer.mlp(x_post)
    if not get_pp_group().is_last_rank:
        raise RuntimeError(
            "mtp_tip_step0_forward expects the full MTP draft on the last PP stage."
        )
    out_hidden, _ = predictor.norm(mlp_out, residual)
    return out_hidden


class _MtpKvFillModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str, mtp: Any) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return mtp_kv_fill_step0(self.mtp, input_ids, positions, hidden_states)


class _MtpTipStep0Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str, mtp: Any) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp

    def forward(
        self,
        positions: torch.Tensor,
        h_fc: torch.Tensor,
    ) -> torch.Tensor:
        return mtp_tip_step0_forward(self.mtp, positions, h_fc)


def build_mtp_kv_fill_model(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: Any,
    dynamic_arg_dims: dict[str, int],
) -> nn.Module:
    init_kv_update_op()
    kv_dims = {
        k: v
        for k, v in dynamic_arg_dims.items()
        if k in ("input_ids", "positions", "hidden_states")
    }
    kv_dims.setdefault("input_ids", 0)
    kv_dims.setdefault("positions", -1)
    kv_dims.setdefault("hidden_states", 0)
    cls = support_torch_compile(dynamic_arg_dims=kv_dims)(
        type("MtpKvFillModel", (_MtpKvFillModel,), {})
    )
    return cls(vllm_config=vllm_config, prefix=prefix, mtp=mtp)


def build_mtp_tip_step0_model(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: Any,
    dynamic_arg_dims: dict[str, int],
) -> nn.Module:
    tip_dims = {
        "positions": dynamic_arg_dims.get("positions", -1),
        "h_fc": 0,
    }
    cls = support_torch_compile(dynamic_arg_dims=tip_dims)(
        type("MtpTipStep0Model", (_MtpTipStep0Model,), {})
    )
    return cls(vllm_config=vllm_config, prefix=prefix, mtp=mtp)
