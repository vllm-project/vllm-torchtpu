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
# Tokamax's Batched RPA scheduler uses bit-shift/mask addressing (page_size_log2,
# page_size_mask) and TuningConfig caps bkv_sz at 4096 with bkv_sz % page_size == 0.
_MAX_BATCHED_RPA_PAGE_SIZE = 4096


def load_batched_rpa_op() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """Lazily imports tokamax's PallasMosaicTpuBatchedRpa PyTorch op singleton."""
    # Lazy import avoids TPU custom-op registration at module import time on CPU;
    # callers invoke it once at layer init so torch.compile never traces a cold import.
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


def _validate_batched_rpa_inputs(
    *,
    kv_cache: torch.Tensor,
    k_dtype: torch.dtype,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
    quantize_p: bool,
) -> None:
    """Validates runtime KV pool geometry and quantization scales for tokamax."""
    page_size = int(kv_cache.shape[1]) if kv_cache.ndim == _KV_CACHE_NDIM else -1
    is_valid_page = (
        0 < page_size <= _MAX_BATCHED_RPA_PAGE_SIZE
        and (page_size & (page_size - 1)) == 0
    )
    if (
        kv_cache.ndim != _KV_CACHE_NDIM
        or not kv_cache.is_contiguous()
        or not is_valid_page
    ):
        raise NotImplementedError(
            "additional_config['tpu_attn_batched_rpa']=True needs a contiguous 5D "
            f"KV cache with a power-of-two page size <= {_MAX_BATCHED_RPA_PAGE_SIZE}, "
            f"got {kv_cache.ndim}D shape {tuple(kv_cache.shape)} "
            f"(contiguous={kv_cache.is_contiguous()}; e.g. a unified hybrid pool "
            "page size or a block-major pool). Unset tpu_attn_batched_rpa for "
            "this configuration."
        )
    if kv_cache.dtype != k_dtype and (k_scale is None or v_scale is None):
        raise ValueError(
            "k_scale and v_scale are required when kv_cache dtype "
            f"({kv_cache.dtype}) differs from K/V dtype ({k_dtype})."
        )
    if quantize_p and q_scale == 0.0:
        raise ValueError("q_scale must be non-zero when fp8 attention is enabled.")


def batched_rpa_supports_quantize_p() -> bool:
    """Whether the installed tokamax PallasMosaicTpuBatchedRpa accepts quantize_p.

    Callers check this once at layer init, never in forward, so the probe stays
    out of torch.compile tracing. Temporary until the pinned tokamax release
    exposes quantize_p on the PyTorch op.
    """
    return "quantize_p" in inspect.signature(load_batched_rpa_op()).parameters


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
    _validate_batched_rpa_inputs(
        kv_cache=kv_cache,
        k_dtype=k.dtype,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        quantize_p=quantize_p,
    )

    if kv_cache.dtype != k.dtype:
        assert k_scale is not None and v_scale is not None
        k = _quantize_kv_tensor(k, kv_cache.dtype, k_scale)
        v = _quantize_kv_tensor(v, kv_cache.dtype, v_scale)

    op = load_batched_rpa_op()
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
