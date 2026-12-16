# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Pure PyTorch versions of the upstream Beam Triton kernels.

Each public function is named after the upstream wrapper it replaces in
vllm/models/beam/nvidia/ (``layernorm.py``, ``activation.py``,
``attention_ops.py``, ``dflash2_context_ops.py``; vLLM v0.34.0) and reproduces
the kernel's FP32 math and activation-dtype rounding points.
"""

from typing import NamedTuple

import torch
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

from vllm_torchtpu.layers.adapter import ir_ops

_SSMAX_POSITION_SCALE = 2048.0
_SSMAX_EXPONENT = 0.1


class ResidualScales(NamedTuple):
    """Residual-add coefficients of the sublayer output and the residual."""

    branch: float
    residual: float


def _round_to_dtype_fp32(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Rounds ``x`` to ``dtype`` and returns the rounded values in FP32."""
    return x.to(dtype).float()


def _head_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Rounded per-head RMSNorm of ``[T, H * D]``, as FP32 ``[T, H, D]``."""
    heads = x.unflatten(-1, (-1, weight.shape[-1]))
    return beam_rms_norm(heads, weight, eps).float()


def _ssmax_scale(positions: torch.Tensor) -> torch.Tensor:
    """FP32 SSMax Q scale per token, in upstream's ``exp(log1p(.))`` form.

    ``(1 + (position + 1) / _SSMAX_POSITION_SCALE) ** _SSMAX_EXPONENT``.
    """
    normalized = (positions.float() + 1.0) / _SSMAX_POSITION_SCALE
    return torch.exp(_SSMAX_EXPONENT * torch.log1p(normalized))


def beam_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32 RMSNorm, rounded to ``x.dtype`` only after the affine multiply.

    Calls the plugin's TPU ``rms_norm`` IR op directly, not through
    ``vllm.ir.ops.rms_norm``, so a ``--kernel-config`` ``ir_op_priority`` cannot
    switch Beam to the native op, which rounds before the weight multiply.
    """
    return ir_ops.rms_norm.impl_fn(x, weight, eps)


def beam_norm_residual_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    post_weight: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    scales: ResidualScales,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-norm, depth-scaled residual add and the next pre-norm.

    Rounds after the post-norm affine, after each scale and after the add,
    like ``_norm_residual_norm_kernel``.

    Args:
        x: Sublayer output, ``[T, hidden]``.
        residual: Residual stream, ``[T, hidden]``, in ``x.dtype``.
        post_weight: Post-norm weight applied to ``x``.
        next_weight: Pre-norm weight of the next sublayer.
        eps: Epsilon of both norms.
        scales: Coefficients of ``x`` and ``residual`` in the add.

    Returns:
        The new residual stream and its normalization by ``next_weight``.
    """
    assert residual.dtype == x.dtype, (residual.dtype, x.dtype)
    dtype = x.dtype
    post_normed = beam_rms_norm(x, post_weight, eps).float()
    scaled_branch = _round_to_dtype_fp32(post_normed * scales.branch, dtype)
    scaled_residual = _round_to_dtype_fp32(residual.float() * scales.residual, dtype)
    hidden_states = (scaled_branch + scaled_residual).to(dtype)
    return hidden_states, beam_rms_norm(hidden_states, next_weight, eps)


def beam_silu_mul(x: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` of the ``[gate | up]`` halves, in ``x.dtype``.

    Computed in FP32 and rounded once, like upstream's kernel.
    """
    gate, up = x.float().chunk(2, dim=-1)
    # Spelled like upstream's kernel; F.silu's TPU lowering has not been
    # checked against this form.
    return (gate / (1.0 + torch.exp(-gate)) * up).to(x.dtype)


def beam_softcap_logits(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """``cap * tanh(logits * (1/cap))`` in FP32, written back into ``logits``.

    Multiplies by ``1/cap`` like upstream's ``_softcap_logits_kernel``; ``/ cap``
    differs in FP32 (and occasionally by one BF16 step after rounding).
    """
    capped = torch.tanh(logits.float() * (1.0 / cap)) * cap
    return logits.copy_(capped)


def _apply_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    rotary_emb: RotaryEmbedding,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if getattr(rotary_emb, "_in_graph_spec", None) is not None:
        # In-graph RoPE (Tier 1 and Tier 2): forward_native dispatches to
        # in_graph_spec_forward, which never reads or mutates cos_sin_cache
        # (Tier 2 removes that attribute).
        return rotary_emb.forward_native(positions, query, key)
    # Call forward_static rather than forward_native: forward_native mutates a
    # BF16 cos_sin_cache to FP32 in place in eager mode and casts the full
    # cache under torch.compile; forward_static indexes first and casts only
    # the selected slice.
    return rotary_emb.forward_static(
        positions,
        query,
        key,
        rotary_emb.head_size,
        rotary_emb.rotary_dim,
        rotary_emb.cos_sin_cache,
        rotary_emb.is_neox_style,
    )


def beam_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    rotary_emb: RotaryEmbedding | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head Q/K RMSNorm, rounded, then RoPE or SSMax in FP32.

    Sliding-window layers pass ``rotary_emb`` and rotate Q and K. The NoPE
    full-attention layers pass None and apply SSMax, which scales Q only.
    Upstream's kernel can also write K/V into the cache; here the TPU attention
    backend does that.

    Args:
        q: ``[T, num_heads * head_dim]``.
        k: ``[T, num_kv_heads * head_dim]``.
        q_weight: Per-head Q norm weight, ``[head_dim]``.
        k_weight: Per-head K norm weight, ``[head_dim]``.
        eps: Epsilon of both norms.
        positions: ``[T]`` token positions.
        rotary_emb: The RoPE of a sliding-window layer, or None for SSMax.

    Returns:
        Q and K in their input shapes and dtype.
    """
    dtype = q.dtype
    q_normed = _head_rms_norm(q, q_weight, eps)
    k_normed = _head_rms_norm(k, k_weight, eps)
    if rotary_emb is not None:
        q_normed, k_normed = _apply_rope(positions, q_normed, k_normed, rotary_emb)
        assert k_normed is not None
    else:
        q_normed = q_normed * _ssmax_scale(positions)[:, None, None]
    return q_normed.to(dtype).flatten(-2), k_normed.to(dtype).flatten(-2)


def context_kv(
    kv: torch.Tensor,
    k_norm_weight: torch.Tensor,
    *,
    eps: float,
    positions: torch.Tensor,
    rotary_emb: RotaryEmbedding,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-layer K RMSNorm, rounded, then NeoX RoPE in FP32; V passes through.

    Reproduces ``_context_kv_kernel`` in
    ``vllm/models/beam/nvidia/dflash2_context_ops.py`` (vLLM v0.34.0). The KV
    cache write is left to the TPU attention backend.

    Args:
        kv: ``[T, layers, 2, num_kv_heads, head_dim]`` projected context K/V.
        k_norm_weight: ``[layers, head_dim]`` per-layer K norm weights.
        eps: Epsilon of the K norm.
        positions: ``[T]`` context token positions.
        rotary_emb: The drafter's NeoX RoPE module.

    Returns:
        ``(keys, values)`` each of shape ``[layers, T, num_kv_heads, head_dim]``
        in ``kv.dtype``.
    """
    assert kv.ndim == 5 and kv.shape[2] == 2, kv.shape
    assert kv.dtype == torch.bfloat16, kv.dtype
    num_tokens, num_layers, _, num_heads, head_dim = kv.shape
    assert k_norm_weight.shape == (num_layers, head_dim), k_norm_weight.shape
    assert rotary_emb.is_neox_style, "context_kv requires NeoX RoPE"
    assert rotary_emb.head_size == head_dim and rotary_emb.rotary_dim == head_dim, (
        rotary_emb.head_size,
        rotary_emb.rotary_dim,
        head_dim,
    )
    # One norm weight per layer, so compute per-layer K RMSNorm in FP32 directly.
    k = kv[:, :, 0].float()
    k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps)
    k_normed = _round_to_dtype_fp32(k * k_norm_weight.float()[:, None], kv.dtype)
    k_roped, _ = _apply_rope(
        positions,
        k_normed.reshape(num_tokens, num_layers * num_heads, head_dim),
        None,
        rotary_emb,
    )
    k_roped = k_roped.to(kv.dtype).view(num_tokens, num_layers, num_heads, head_dim)
    return k_roped.transpose(0, 1), kv[:, :, 1].transpose(0, 1)


def beam_output_gate(
    attn_output: torch.Tensor, gate: torch.Tensor, gate_bias: torch.Tensor
) -> torch.Tensor:
    """``attn_output * sigmoid(gate + gate_bias)``, rounding after each step.

    Args:
        attn_output: ``[T, num_heads * head_dim]``.
        gate: Output-gate projection, shaped like ``attn_output``.
        gate_bias: Per-head bias, ``[num_heads]``.

    Returns:
        The gated attention output, in ``attn_output.dtype``.
    """
    dtype = gate.dtype
    num_heads = gate_bias.shape[0]
    gate_logits = (
        gate.float().unflatten(-1, (num_heads, -1)) + gate_bias.float()[:, None]
    )
    gate_logits = _round_to_dtype_fp32(gate_logits, dtype)
    # Spelled like upstream's kernel, as in beam_silu_mul.
    gate_sigmoid = _round_to_dtype_fp32(1.0 / (1.0 + torch.exp(-gate_logits)), dtype)
    gated = attn_output.float().unflatten(-1, (num_heads, -1)) * gate_sigmoid
    return gated.flatten(-2).to(attn_output.dtype)
