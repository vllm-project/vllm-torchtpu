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
"""PyTorch versions of upstream Ergo's fused CUDA kernels.

Each function reproduces the FP32 math and rounding points of the upstream
op it names (`vllm/models/ergo/nvidia/`): `residual_norm` of
`ops/norm.py`, the coefficients of `norm.ErgoResidual`, the per-head QK
RMSNorm and interleaved RoPE of `fused_qk_norm_rope`, and ReLU².
`routed_experts_reference` is the CPU twin of `kernels/routed_experts.py`.
"""

import torch
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

MXFP8_BLOCK = 32
_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """FP32 `x / rms(x) * weight`, rounded once to `out_dtype`."""
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return (x * weight.float()).to(out_dtype)


def residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`(sigmoid(s), sqrt(1 - sigmoid(s)²))` of a gated residual, in FP32.

    For `s >= 1` the second uses `sigmoid(s) * sqrt(2 exp(-s) + exp(-2s))`,
    the same value without the cancellation in `1 - sigmoid²`.
    """
    scale = scale.float()
    sigmoid = torch.sigmoid(scale)
    residual = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - sigmoid * sigmoid),
        sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return sigmoid, residual


def residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One sublayer boundary, per row in FP32.

    `branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`
    (the shared term only when given), `residual = branch_coef * branch *
    post_weight + residual_coef * residual`, and the next projection input
    `bf16(rms_norm(residual) * next_weight)`.

    Returns:
        The new FP32 residual and the next projection input in `branch.dtype`.
    """
    dtype = branch.dtype
    x = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s = s / torch.sqrt(s.square().mean(dim=-1, keepdim=True) + eps)
        s = (s * shared_scale.float()).to(dtype).float()
        x = (x + s).to(dtype).float()
    x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * post_weight
    residual = branch_coef * x + residual_coef * residual
    return residual, rms_norm(residual, next_weight, eps, dtype)


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    rotary_emb: RotaryEmbedding | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm of `[T, heads * head_dim]` Q and K, then RoPE (local
    layers) in FP32, rounded once to the input dtype."""
    dtype = q.dtype
    head_dim = q_weight.shape[-1]
    q32 = rms_norm(q.unflatten(-1, (-1, head_dim)), q_weight, eps, torch.float32)
    k32 = rms_norm(k.unflatten(-1, (-1, head_dim)), k_weight, eps, torch.float32)
    if rotary_emb is not None:
        q32, rotated_k = rotary_emb.forward_native(positions, q32, k32)
        assert rotated_k is not None
        k32 = rotated_k
    return q32.to(dtype).flatten(-2), k32.to(dtype).flatten(-2)


def relu2(x: torch.Tensor) -> torch.Tensor:
    """`relu(x) ** 2` in FP32, rounded to `x.dtype`."""
    return torch.relu(x.float()).square().to(x.dtype)


def mxfp8_quant_dequant(x: torch.Tensor) -> torch.Tensor:
    """Round to MXFP8 and back: E4M3 values, one `2 ** ceil(log2(amax / 448))`
    scale per 32 values of the last dimension (vLLM's MXFP8 activation
    quantization)."""
    blocks = x.float().unflatten(-1, (-1, MXFP8_BLOCK))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    amax = amax.clamp(min=torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.ceil(torch.log2(amax / _E4M3_MAX)).clamp(-127, 127))
    values = (blocks / scale).to(torch.float8_e4m3fn).float()
    return (values * scale).flatten(-2).to(x.dtype)


def routed_experts_reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    norm_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    experts_start: int | None,
    eps: float,
) -> torch.Tensor:
    """`kernels.routed_experts.routed_experts` in PyTorch, on the same
    K-major E4M3 weights and [E, K / 32, 1, N] FP32 scales."""

    def dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (w.float() * scale.squeeze(2).repeat_interleave(MXFP8_BLOCK, 1)).to(
            x.dtype
        )

    num_experts = w13.shape[0]
    local = topk_ids.long() - (experts_start or 0)
    owned = (local >= 0) & (local < num_experts)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xq = mxfp8_quant_dequant(x)
    for e in range(num_experts):
        tokens, slots = torch.nonzero(owned & (local == e), as_tuple=True)
        if tokens.numel() == 0:
            continue
        h = (
            xq[tokens].float()
            @ dequant(w13[e : e + 1], w13_scale[e : e + 1])[0].float()
        ).to(x.dtype)
        a = mxfp8_quant_dequant(relu2(h))
        y = (a.float() @ dequant(w2[e : e + 1], w2_scale[e : e + 1])[0].float()).to(
            x.dtype
        )
        route = rms_norm(y, norm_scale[e], eps, x.dtype).float()
        out.index_add_(0, tokens, route * topk_weights[tokens, slots, None].float())
    return out.to(x.dtype)
