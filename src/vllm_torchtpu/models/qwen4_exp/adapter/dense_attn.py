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
"""PyTorch adapter for Qwen4Exp dense attention via tokamax Batched RPA."""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_KV_CACHE_NDIM = 5
_WARNED_QUANTIZE_P_UNSUPPORTED = False


def _load_batched_rpa_op() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Lazily imports tokamax's PallasMosaicTpuBatchedRpa PyTorch op singleton."""
    # Lazy import avoids TPU custom-op registration at module import time on CPU.
    from tokamax.experimental.torch_tpu.ops.batched_rpa.torch_pallas_mosaic_tpu import (  # noqa: PLC0415
        PallasMosaicTpuBatchedRpa,
    )

    return PallasMosaicTpuBatchedRpa


def _quantize_kv_tensor(
    tensor: torch.Tensor, quant_dtype: torch.dtype, scale: float
) -> torch.Tensor:
    """Static per-tensor quantization matching vLLM's FP8 KV cache contract."""
    if scale == 0.0:
        raise ValueError("KV quantization scale must be non-zero.")
    info = torch.finfo(quant_dtype)
    return torch.clamp(tensor.to(torch.float32) / scale, info.min, info.max).to(
        quant_dtype
    )


def _warn_quantize_p_unsupported_once() -> None:
    global _WARNED_QUANTIZE_P_UNSUPPORTED  # noqa: PLW0603 - one-shot module warning flag
    if _WARNED_QUANTIZE_P_UNSUPPORTED:
        return
    _WARNED_QUANTIZE_P_UNSUPPORTED = True
    logging.getLogger(f"vllm.{__name__}").warning(
        "tpu_attn_w8a8=True: installed tokamax PallasMosaicTpuBatchedRpa does "
        "not expose quantize_p; running dense batched RPA without w8a8 "
        "(requires a newer tokamax release with quantize_p on the torch op)."
    )


def batched_rpa_attention(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_distribution: torch.Tensor,
    sm_scale: float,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    use_causal_mask: bool = True,
    skip_kv_update: bool = False,
    kv_layout: str = "head_along_sublane",
    decode_query_size: int = 1,
    quantize_p: bool = False,
) -> torch.Tensor:
    """Runs tokamax PallasMosaicTpuBatchedRpa and updates ``kv_cache`` in place.

    ``PallasMosaicTpuBatchedRpa`` donates ``kv_cache`` (arg 3), so XLA aliases
    the trailing ``kv_cache.copy_(new_kv_cache)`` back onto the donated pool
    without an extra HBM copy under ``torch.compile``.
    """
    if kv_cache.ndim != _KV_CACHE_NDIM:
        raise NotImplementedError(
            "Qwen4Exp dense batched RPA requires a 5D KV cache, "
            f"got {kv_cache.ndim}D shape {tuple(kv_cache.shape)}."
        )

    if kv_cache.dtype != k.dtype:
        if k_scale is None or v_scale is None:
            raise ValueError(
                "k_scale and v_scale are required when kv_cache dtype "
                f"({kv_cache.dtype}) differs from K/V dtype ({k.dtype})."
            )
        k = _quantize_kv_tensor(k, kv_cache.dtype, k_scale)
        v = _quantize_kv_tensor(v, kv_cache.dtype, v_scale)

    op = _load_batched_rpa_op()
    effective_q_scale = q_scale
    extra_kwargs: dict[str, bool] = {}
    if quantize_p:
        if "quantize_p" in inspect.signature(op).parameters:
            extra_kwargs["quantize_p"] = True
        else:
            _warn_quantize_p_unsupported_once()
            effective_q_scale = None

    out, new_kv_cache = op(
        q,
        k,
        v,
        kv_cache,
        seq_lens.to(torch.int32),
        block_tables.reshape(-1).to(torch.int32),
        query_start_loc.to(torch.int32),
        request_distribution.to(torch.int32),
        use_causal_mask=use_causal_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        q_scale=effective_q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        skip_kv_update=skip_kv_update,
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
        **extra_kwargs,
    )
    if new_kv_cache.shape != kv_cache.shape:
        raise RuntimeError(
            "Tokamax batched RPA returned an incompatible KV cache shape: "
            f"expected {tuple(kv_cache.shape)}, got {tuple(new_kv_cache.shape)}."
        )
    kv_cache.copy_(new_kv_cache)
    return out
