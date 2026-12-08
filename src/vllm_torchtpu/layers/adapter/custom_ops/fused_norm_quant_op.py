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
"""TorchTPU custom ops for fused RMSNorm / GemmaRMSNorm + FP8 row-quant."""

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.rmsnorm_fp8 import (
    _LANE_ALIGN,
    fused_add_rmsnorm_fp8_quant,
    fused_rmsnorm_gated_fp8_quant,
)
from vllm_torchtpu.layers.adapter.prequant_registry import (
    clear_prequantized as clear_prequantized,
)
from vllm_torchtpu.layers.adapter.prequant_registry import (
    is_fuse_norm_quant_enabled as is_fuse_norm_quant_enabled,
)
from vllm_torchtpu.layers.adapter.prequant_registry import (
    lookup_prequantized as lookup_prequantized,
)
from vllm_torchtpu.layers.adapter.prequant_registry import (
    register_prequantized as register_prequantized,
)


def _fused_add_rms_norm_with_res_jax(
    x: jax.Array,
    weight: jax.Array,
    residual: jax.Array,
    eps: float = 1e-6,
    gamma_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    bm = envs.VLLM_TPU_FUSE_NORM_QUANT_BLOCK_M or None
    x_q, x_scale, res_out, normed_bf16 = fused_add_rmsnorm_fp8_quant(
        x,
        weight,
        residual,
        eps=eps,
        gamma_offset=gamma_offset,
        quant_dtype=jnp.float8_e4m3fn,
        return_normed=True,
        bm=bm,
    )
    assert res_out is not None and normed_bf16 is not None
    return x_q, x_scale, res_out, normed_bf16


def _fused_rms_norm_no_res_jax(
    x: jax.Array,
    weight: jax.Array,
    eps: float = 1e-6,
    gamma_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    bm = envs.VLLM_TPU_FUSE_NORM_QUANT_BLOCK_M or None
    x_q, x_scale, _, normed_bf16 = fused_add_rmsnorm_fp8_quant(
        x,
        weight,
        None,
        eps=eps,
        gamma_offset=gamma_offset,
        quant_dtype=jnp.float8_e4m3fn,
        return_normed=True,
        bm=bm,
    )
    assert normed_bf16 is not None
    return x_q, x_scale, normed_bf16


_fused_add_rms_norm_with_res_op = pallas.jax_op(
    "pallas::fused_add_rms_norm_rowquant_fp8",
    _fused_add_rms_norm_with_res_jax,
)
_fused_add_rms_norm_with_res_op.register_fake(
    lambda x, weight, residual, eps=1e-6, gamma_offset=0.0: (
        torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
        torch.empty_like(x),
        torch.empty_like(x),
    )
)

_fused_rms_norm_no_res_op = pallas.jax_op(
    "pallas::fused_rms_norm_rowquant_fp8",
    _fused_rms_norm_no_res_jax,
)
_fused_rms_norm_no_res_op.register_fake(
    lambda x, weight, eps=1e-6, gamma_offset=0.0: (
        torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
        torch.empty_like(x),
    )
)


def fused_add_rms_norm_rowquant_fp8_tpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    gamma_offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """TorchTPU entry point for fused Add + RMSNorm/GemmaRMSNorm + FP8 quant."""
    if residual is not None:
        return _fused_add_rms_norm_with_res_op(
            x, weight, residual, eps, gamma_offset
        )
    x_q, x_scale, normed_bf16 = _fused_rms_norm_no_res_op(
        x, weight, eps, gamma_offset
    )
    return x_q, x_scale, None, normed_bf16


def _fused_rms_norm_gated_jax(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    activation: str = "swish",
) -> tuple[jax.Array, jax.Array]:
    bm = envs.VLLM_TPU_FUSE_NORM_QUANT_BLOCK_M or None
    return fused_rmsnorm_gated_fp8_quant(
        x,
        z,
        weight,
        eps=eps,
        norm_before_gate=norm_before_gate,
        activation=activation,
        quant_dtype=jnp.float8_e4m3fn,
        bm=bm,
    )


_fused_rms_norm_gated_op = pallas.jax_op(
    "pallas::fused_rms_norm_gated_rowquant_fp8",
    _fused_rms_norm_gated_jax,
)
_fused_rms_norm_gated_op.register_fake(
    lambda x, z, weight, eps=1e-6, norm_before_gate=True, activation="swish": (
        torch.empty(
            (x.shape[0], x.shape[1] * x.shape[2]),
            dtype=torch.float8_e4m3fn,
            device=x.device,
        ),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )
)


def fused_rms_norm_gated_rowquant_fp8_tpu(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    activation: str = "swish",
) -> tuple[torch.Tensor, torch.Tensor]:
    """TorchTPU entry point for fused GDN RMSNormGated + FP8 row-quant."""
    return _fused_rms_norm_gated_op(
        x, z, weight, eps, norm_before_gate, activation
    )


# Heuristic floor to skip small per-head norms (e.g. 2D-flattened q_norm /
# k_norm with head_dim 128-512) that feed RoPE/attention rather than an FP8
# linear projection; model hidden sizes preceding FP8 linears are >= 1024.
_MIN_FUSED_HIDDEN_SIZE = 1024


def _can_fuse_norm_tensor(x: torch.Tensor) -> bool:
    return (
        is_fuse_norm_quant_enabled()
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[-1] >= _MIN_FUSED_HIDDEN_SIZE
        and x.shape[-1] % _LANE_ALIGN == 0
    )


class VllmRMSNorm(RMSNorm):
    """Fuses Add + RMSNorm + FP8 row-quantization in a single Pallas pass."""

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            not _can_fuse_norm_tensor(x)
            or self.weight is None
            or self.variance_size_override is not None
        ):
            return super().forward(x, residual)

        x_q, x_scale, res_out, normed_bf16 = fused_add_rms_norm_rowquant_fp8_tpu(
            x,
            self.weight,
            residual,
            eps=float(self.variance_epsilon),
            gamma_offset=0.0,
        )
        register_prequantized(normed_bf16, x_q, x_scale, x.dtype)
        if residual is not None:
            assert res_out is not None
            return normed_bf16, res_out
        return normed_bf16


class VllmGemmaRMSNorm(GemmaRMSNorm):
    """Fuses Add + GemmaRMSNorm + FP8 row-quantization in a single Pallas pass."""

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not _can_fuse_norm_tensor(x):
            return super().forward(x, residual)

        x_q, x_scale, res_out, normed_bf16 = fused_add_rms_norm_rowquant_fp8_tpu(
            x,
            self.weight,
            residual,
            eps=float(self.variance_epsilon),
            gamma_offset=1.0,
        )
        register_prequantized(normed_bf16, x_q, x_scale, x.dtype)
        if residual is not None:
            assert res_out is not None
            return normed_bf16, res_out
        return normed_bf16


if is_fuse_norm_quant_enabled():
    RMSNorm.register_oot(VllmRMSNorm)
    GemmaRMSNorm.register_oot(VllmGemmaRMSNorm)
