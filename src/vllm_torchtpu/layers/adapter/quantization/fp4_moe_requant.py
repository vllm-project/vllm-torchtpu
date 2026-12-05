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

`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4` (alias `float4_e2m1fn`) on the FP8 MoE
method (`VllmFp8MoEMethodTPU`: FP8 checkpoints, and BF16 experts selected by
`QUANTIZE_ON_LOAD_PREFIXES`) stores routed experts as native fp4 with fp32
per-channel or `MOE_REQUANTIZE_BLOCK_SIZE` K-block scales. gmm_v2 keeps bf16
activations for native fp4 weights, so these layers run W4A16. Same recipe as
MaxText's `fp4_moe` (`quantize_moe_weight_fp4`) and tpu-inference's
`MOE_REQUANTIZE_WEIGHT_DTYPE=fp4`.

torch carries native fp4 as `float4_e2m1fn_x2`, two values per element along
the last axis: the runtime weight, logically [E, K, N] (K-major), has torch
shape [E, K, N // 2]; its scale is [E, K // block, 1, N].

`fp8.py` owns the entry points and calls into this module only when the
target is fp4.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.fused_moe import (
    quantize_native_fp4_kmajor,
    unpack_packed_fp4_kmajor_torch,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

FP4_WEIGHT_DTYPE_NAME = "float4_e2m1fn"
FP4_WEIGHT_DTYPE_ALIASES = frozenset({"fp4", FP4_WEIGHT_DTYPE_NAME})
FP4_TORCH_DTYPE = torch.float4_e2m1fn_x2


def resolve_fp4_dtype(name: str) -> tuple[str, torch.dtype] | None:
    """`(canonical name, torch dtype)` if `name` selects FP4, else None."""
    if name.lower() in FP4_WEIGHT_DTYPE_ALIASES:
        return FP4_WEIGHT_DTYPE_NAME, FP4_TORCH_DTYPE
    return None


def is_fp4(quant_dtype: Any) -> bool:
    return quant_dtype == FP4_TORCH_DTYPE


def quantize_fp4_moe_weight_kmajor(
    w: torch.Tensor, *, name: str, block_size: int | None, pack: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a padded float MoE weight [E, N, K] to native FP4 for gmm_v2.

    Returns the weight K-major as `float4_e2m1fn_x2` (logical [E, K, N]) and
    its fp32 absmax scale [E, K // block, 1, N]: per output channel when
    `block_size` is None, else per K block. The quantizer is the JAX op the
    DeepSeek-V4 MXFP4 path already uses, so the weight rounds to fp4 with the
    same cast gmm_v2 reads.

    `pack=True` returns the same weight as packed uint8 [E, K // 2, N]
    instead, for callers that concatenate chunks (see `pack_chunks`).
    """
    _, size_n, size_k = w.shape
    block = size_k if block_size is None else block_size
    if size_n % 2 or size_k % 2:
        raise ValueError(
            f"FP4 MoE requantization needs even {name} dims, got {tuple(w.shape)}."
        )
    # No `fresh_buffer` here: the op's outputs are already fresh buffers, and
    # `fresh_buffer` copies a non-float8 tensor with `+ 0`, which is not
    # meaningful arithmetic on packed `float4_e2m1fn_x2` pairs.
    return quantize_native_fp4_kmajor(
        w.transpose(1, 2).contiguous(), block=block, pack=pack
    )


def pack_chunks(
    format_kwargs: dict[str, Any], per_chunk: int, num_experts: int
) -> tuple[dict[str, Any], bool]:
    """Whether chunked requantization must join packed chunks.

    torch_tpu cannot concatenate `float4_e2m1fn_x2`, so FP4 split over several
    chunks is quantized to packed uint8, joined, and unpacked once by
    `finish_chunks`. Returns the formatting kwargs to use and that decision.
    """
    if is_fp4(format_kwargs.get("quant_dtype")) and per_chunk < num_experts:
        return {**format_kwargs, "fp4_packed": True}, True
    return format_kwargs, False


def finish_chunks(w: torch.Tensor, packed: bool) -> torch.Tensor:
    """Unpack the joined uint8 chunks `pack_chunks` asked for."""
    return unpack_packed_fp4_kmajor_torch(w) if packed else w


def refuse_adaptive_fused_moe(requant_dtype_name: str) -> None:
    """Log why an FP4 layer on the FP8 method does not take adaptive MoE."""
    # TODO: admit FP4 here; the adaptive kernel infers its weight format from
    # the dtype but is only validated with NVFP4 layouts.
    logger.warning_once(
        "MOE_FUSED_EP_KERNEL_IMPL=adaptive is not supported with "
        "MOE_REQUANTIZE_WEIGHT_DTYPE=%s on this path; using GMM.",
        requant_dtype_name,
    )


def log_fp4_gmm(block_size: int | None) -> None:
    # gmm_v2 keeps bf16 activations for native fp4 weights (W4A16). The fused
    # EP kernel's FP4 form is W4A8 and admitted through the NVFP4/MXFP4
    # methods only, so FP4 layers on the FP8 method stay on GMM.
    if envs.USE_MOE_FUSED_EP_KERNEL:
        logger.warning_once(
            "USE_MOE_FUSED_EP_KERNEL is set but does not apply to "
            "MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 layers on this path; they run "
            "W4A16 on GMM."
        )
    scales = "per-channel" if block_size is None else f"block-{block_size}"
    logger.info_once("MoE FP4 GMM W4A16 enabled: %s scales.", scales)
