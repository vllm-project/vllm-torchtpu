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
"""Load-time FP4 (E2M1) requantization of MoE expert weights.

`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4` (or another `FP4_WEIGHT_DTYPE_ALIASES` name)
on the FP8 MoE method (`VllmFp8MoEMethodTPU`: FP8 checkpoints, and BF16
experts selected by `QUANTIZE_ON_LOAD_PREFIXES`) stores routed experts as
native fp4 with fp32 per-channel or `MOE_REQUANTIZE_BLOCK_SIZE` K-block
scales. gmm_v2 keeps bf16 activations for native fp4 weights, so these layers
run W4A16. Same recipe as MaxText's `fp4_moe` (`quantize_moe_weight_fp4`)
and tpu-inference's `MOE_REQUANTIZE_WEIGHT_DTYPE=fp4`.

torch carries native fp4 as `float4_e2m1fn_x2`, two values per element along
the last axis: the runtime weight, logically [E, K, N] (K-major), has torch
shape [E, K, N // 2]; its scale is [E, K // block, 1, N].

`fp8.py` owns the entry points and calls into this module only when the
target is fp4.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_torchtpu.layers.adapter.fused_moe import (
    quantize_nmajor_to_packed_fp4_kmajor_torch,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FP4_WEIGHT_DTYPE_NAME = "float4_e2m1fn"
# Every `MOE_REQUANTIZE_WEIGHT_DTYPE` name that selects FP4 (E2M1) weights,
# shared by this module and the compressed-tensors W4A16 MoE method.
FP4_WEIGHT_DTYPE_ALIASES = frozenset(
    {"fp4", "float4", FP4_WEIGHT_DTYPE_NAME, "mxfp4", "nvfp4"}
)
FP4_TORCH_DTYPE = torch.float4_e2m1fn_x2


def resolve_fp4_dtype(name: str | None) -> tuple[str, torch.dtype] | None:
    """`(canonical name, torch dtype)` if `name` selects FP4, else None."""
    if name and name.lower() in FP4_WEIGHT_DTYPE_ALIASES:
        return FP4_WEIGHT_DTYPE_NAME, FP4_TORCH_DTYPE
    return None


def is_fp4(quant_dtype: Any) -> bool:
    return quant_dtype == FP4_TORCH_DTYPE


def quantize_fp4_moe_weight_kmajor(
    w: torch.Tensor, *, name: str, block_size: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a padded float MoE weight [E, N, K] to FP4 for gmm_v2.

    Returns the weight K-major as packed uint8 [E, K // 2, N] (two E2M1
    values per byte along K) and its fp32 absmax scale [E, K // block, 1, N]:
    per output channel when `block_size` is None, else per K block. The op
    quantizes in the [E, N, K] layout and transposes only the packed bytes,
    so no K-major float copy of the chunk is made. The caller joins its
    chunks as uint8 and converts once with `unpack_packed_fp4_kmajor_torch`,
    so every load builds the runtime weight with the same programs. The
    quantization math is that of the JAX op the DeepSeek-V4 MXFP4 path uses
    (`quantize_native_fp4_kmajor`), with the same bytes, so the weight
    rounds to fp4 with the same cast gmm_v2 reads.
    """
    _, size_n, size_k = w.shape
    block = size_k if block_size is None else block_size
    if size_n % 2 or size_k % 2:
        raise ValueError(
            f"FP4 MoE requantization needs even {name} dims, got {tuple(w.shape)}."
        )
    # No `fresh_buffer` here: the op's outputs are already fresh buffers.
    return quantize_nmajor_to_packed_fp4_kmajor_torch(w.contiguous(), block=block)


def refuse_adaptive_fused_moe(requant_dtype_name: str) -> None:
    """Raise: the adaptive fused MoE kernel never falls back to GMM, and it
    does not serve FP4 layers on the FP8 method."""
    # TODO: admit FP4 here; the adaptive kernel infers its weight format from
    # the dtype but is only validated with NVFP4 layouts.
    raise ValueError(
        "MOE_FUSED_EP_KERNEL_IMPL=adaptive does not support "
        f"MOE_REQUANTIZE_WEIGHT_DTYPE={requant_dtype_name} on the FP8 MoE "
        "method (FP8 checkpoints and QUANTIZE_ON_LOAD_PREFIXES experts); unset "
        "MOE_FUSED_EP_KERNEL_IMPL to run these layers W4A16 on GMM."
    )


def refuse_routing_moe(requant_dtype_name: str) -> None:
    """Raise: TPU_USE_ROUTING_MOE does not serve FP4-requantized experts on
    the FP8 MoE method; fail rather than falling back to GMM."""
    raise ValueError(
        f"TPU_USE_ROUTING_MOE does not support MOE_REQUANTIZE_WEIGHT_DTYPE="
        f"{requant_dtype_name} experts; unset TPU_USE_ROUTING_MOE to run these "
        "layers W4A16 on GMM."
    )


def refuse_fused_ep(requant_dtype_name: str) -> None:
    """Raise: the fused EP kernel's FP4 form is W4A8 and admitted through the
    NVFP4/MXFP4 methods only, so it does not serve FP4 layers on the FP8
    method; fail rather than silently run them on GMM."""
    raise ValueError(
        "USE_MOE_FUSED_EP_KERNEL (or MOE_FUSED_EP_KERNEL_IMPL) does not support "
        f"MOE_REQUANTIZE_WEIGHT_DTYPE={requant_dtype_name} on the FP8 MoE method "
        "(FP8 checkpoints and QUANTIZE_ON_LOAD_PREFIXES experts); unset "
        "USE_MOE_FUSED_EP_KERNEL and MOE_FUSED_EP_KERNEL_IMPL to run these layers "
        "W4A16 on GMM."
    )


def log_fp4_gmm(block_size: int | None) -> None:
    # gmm_v2 keeps bf16 activations for native fp4 weights (W4A16).
    scales = "per-channel" if block_size is None else f"block-{block_size}"
    logger.info_once("MoE FP4 GMM W4A16 enabled: %s scales.", scales)
