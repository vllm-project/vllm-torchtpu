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
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

_KV_CACHE_NDIM = 5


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


def batched_rpa_supports_quantize_p() -> bool:
    """Whether the installed tokamax PallasMosaicTpuBatchedRpa accepts quantize_p.

    Callers check this once at layer init, never in forward, so the probe stays
    out of torch.compile tracing. Temporary until the pinned tokamax release
    exposes quantize_p on the PyTorch op.
    """
    return "quantize_p" in inspect.signature(_load_batched_rpa_op()).parameters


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
    # Pass quantize_p only when set: tokamax releases without it reject the kwarg.
    # Callers gate quantize_p on batched_rpa_supports_quantize_p() at init.
    extra_kwargs: dict[str, bool] = {"quantize_p": True} if quantize_p else {}

    out, new_kv_cache = op(
        q,
        k,
        v,
        kv_cache,
        seq_lens.to(torch.int32),
        block_tables.reshape(-1).to(torch.int32),
        query_start_loc.to(torch.int32),
        request_distribution.to(torch.int32),
        use_causal_mask=True,
        sm_scale=sm_scale,
        sliding_window=None,
        soft_cap=None,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        skip_kv_update=False,
        kv_layout="head_along_sublane",
        decode_query_size=1,
        **extra_kwargs,
    )
    if new_kv_cache.shape != kv_cache.shape:
        raise RuntimeError(
            "Tokamax batched RPA returned an incompatible KV cache shape: "
            f"expected {tuple(kv_cache.shape)}, got {tuple(new_kv_cache.shape)}."
        )
    kv_cache.copy_(new_kv_cache)
    return out
