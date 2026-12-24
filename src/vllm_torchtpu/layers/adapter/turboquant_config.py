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
"""TurboQuant KV-cache config helpers and sparse (DSA) MLA validation."""

from __future__ import annotations

from typing import Any

import torch
from vllm.config import VllmConfig, get_current_vllm_config_or_none

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.dtype_utils import is_turboquant_kv_cache_dtype
from vllm_torchtpu.layers.core import turboquant as tq


def active_mla_turboquant_preset(
    cache_dtype: str | torch.dtype | None = None,
) -> str | None:
    """Return the active sparse-MLA TurboQuant preset, or `None`."""
    preset: str | None = None
    if isinstance(cache_dtype, str):
        if is_turboquant_kv_cache_dtype(cache_dtype):
            preset = cache_dtype.lower().strip()
        elif cache_dtype.lower().strip() != "auto":
            return None
    elif isinstance(cache_dtype, torch.dtype) and cache_dtype is not torch.uint8:
        return None
    if preset is None:
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            cfg_dtype = vllm_config.cache_config.cache_dtype
            if is_turboquant_kv_cache_dtype(cfg_dtype):
                preset = cfg_dtype.lower().strip()
    return preset if preset in tq.TURBOQUANT_KV_CACHE_DTYPES else None


def _clear_boundary_skip_layers(cache_config: Any, model_config: Any) -> None:
    """Strip vLLM's auto-added TurboQuant boundary skip layers before gating."""
    if not cache_config.kv_cache_dtype_skip_layers:
        return
    try:
        from vllm.model_executor.layers.quantization.turboquant.config import (
            TurboQuantConfig,
        )

        boundary = set(TurboQuantConfig.get_boundary_skip_layers(model_config))
    except Exception:
        boundary = set()
    if boundary:
        cache_config.kv_cache_dtype_skip_layers = [
            layer
            for layer in cache_config.kv_cache_dtype_skip_layers
            if layer not in boundary
        ]


def _get_sparse_mla_index_topk(hf_text: Any) -> int | None:
    """Return DSA `index_topk` from `hf_text_config` or nested `dsa_config`."""
    index_topk = getattr(hf_text, "index_topk", None)
    if index_topk is not None:
        return index_topk
    dsa_config = getattr(hf_text, "dsa_config", None)
    if isinstance(dsa_config, dict):
        return dsa_config.get("index_topk")
    return getattr(dsa_config, "index_topk", None)


def check_turboquant_sparse_mla_config(vllm_config: VllmConfig) -> None:
    """Validate `--kv-cache-dtype turboquant_4bit_nc` for sparse (DSA) MLA models."""
    cache_config = vllm_config.cache_config
    preset = cache_config.cache_dtype.lower().strip()
    model_config = vllm_config.model_config
    if model_config is None or not model_config.use_mla:
        raise NotImplementedError(
            "TurboQuant KV cache on TPU currently supports sparse (DSA) MLA "
            f"models only; got non-MLA model with {preset!r}."
        )
    if preset not in tq.TURBOQUANT_KV_CACHE_DTYPES:
        raise NotImplementedError(
            f"TurboQuant on sparse MLA models supports {tq.TURBOQUANT_KV_CACHE_DTYPES} "
            f"(the latent is shared between K and V), got {preset!r}."
        )
    hf_text = getattr(model_config, "hf_text_config", None)
    if _get_sparse_mla_index_topk(hf_text) is None:
        raise NotImplementedError(
            "TurboQuant KV cache on MLA models requires sparse (DSA) MLA "
            "(hf_text_config.index_topk or hf_text_config.dsa_config['index_topk'] "
            "set, e.g. GLM-5.2 or Kimi K3.1); dense MLA is not supported."
        )
    kv_lora_rank = getattr(hf_text, "kv_lora_rank", None)
    if kv_lora_rank != tq.MLA_TQ_LATENT_DIM:
        raise NotImplementedError(
            f"TurboQuant sparse MLA requires kv_lora_rank={tq.MLA_TQ_LATENT_DIM}, "
            f"got {kv_lora_rank}."
        )
    if (
        tpu_envs.TPU_SPARSE_MLA_NOPE_LAYOUT != "sparsecore"
        or tpu_envs.TPU_SPARSE_MLA_ROPE_LAYOUT != "sparsecore"
    ):
        raise NotImplementedError(
            "TurboQuant sparse MLA requires TPU_SPARSE_MLA_NOPE_LAYOUT=sparsecore "
            "and TPU_SPARSE_MLA_ROPE_LAYOUT=sparsecore."
        )
    if cache_config.user_specified_block_size and (
        cache_config.block_size < 32 or cache_config.block_size % 32 != 0
    ):
        raise ValueError(
            "TurboQuant sparse MLA requires block_size to be a multiple of 32, "
            f"got block_size={cache_config.block_size}."
        )
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size > 1:
        raise NotImplementedError("TurboQuant KV cache does not support PCP.")
    _clear_boundary_skip_layers(cache_config, model_config)
    if cache_config.kv_cache_dtype_skip_layers:
        raise NotImplementedError(
            "TurboQuant on TPU does not support kv_cache_dtype_skip_layers."
        )
    if getattr(cache_config, "kv_offloading_size", None) is not None:
        raise NotImplementedError(
            "TurboQuant sparse MLA does not support kv_offloading_size yet."
        )
    kv_transfer = vllm_config.kv_transfer_config
    if kv_transfer is not None:
        from vllm_torchtpu.distributed.kv_transfer.connector_names import (
            RAIDEN_PD_CONNECTOR_NAMES,
            kv_connector_names,
        )

        unsupported = [
            name
            for name in kv_connector_names(kv_transfer)
            if name not in RAIDEN_PD_CONNECTOR_NAMES
        ]
        if unsupported:
            raise NotImplementedError(
                "TurboQuant sparse MLA only supports Raiden P/D KV transfer "
                f"({RAIDEN_PD_CONNECTOR_NAMES}); got {unsupported}."
            )
