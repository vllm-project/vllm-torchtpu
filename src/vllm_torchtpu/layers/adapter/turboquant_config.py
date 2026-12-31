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
"""TurboQuant KV-cache config helpers for sparse (DSA) MLA and GQA."""

from __future__ import annotations

from typing import Any

import torch
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.dtype_utils import is_turboquant_kv_cache_dtype
from vllm_torchtpu.layers.core import turboquant as tq
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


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


def check_turboquant_config(vllm_config: VllmConfig) -> None:
    """Validate `--kv-cache-dtype turboquant_4bit_nc` for sparse MLA and GQA."""
    cache_config = vllm_config.cache_config
    preset = cache_config.cache_dtype.lower().strip()
    model_config = vllm_config.model_config
    if model_config is None:
        raise NotImplementedError(
            f"TurboQuant KV cache requires a model_config; got {preset!r}."
        )
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size > 1:
        raise NotImplementedError("TurboQuant KV cache does not support PCP.")
    _clear_boundary_skip_layers(cache_config, model_config)
    if cache_config.kv_cache_dtype_skip_layers:
        raise NotImplementedError(
            "TurboQuant on TPU does not support kv_cache_dtype_skip_layers."
        )

    if model_config.use_mla:
        check_turboquant_sparse_mla_config(vllm_config)
        return

    if parallel.decode_context_parallel_size > 1:
        raise NotImplementedError("TurboQuant GQA KV cache does not support DCP.")
    if (
        vllm_config.kv_transfer_config is not None
        or getattr(cache_config, "kv_offloading_size", None) is not None
    ):
        raise NotImplementedError(
            "TurboQuant GQA Batched RPA does not support kv_transfer_config / "
            "kv_offloading_size yet."
        )

    if preset not in tq.GQA_TURBOQUANT_PRESETS:
        raise NotImplementedError(
            f"TurboQuant on GQA models supports {tq.GQA_TURBOQUANT_PRESETS}, "
            f"got {preset!r}."
        )
    if model_config.is_hybrid:
        raise NotImplementedError(
            "TurboQuant GQA Batched RPA does not support hybrid GDN+GQA models yet."
        )
    head_dims = {model_config.get_head_size()}
    arch_config = getattr(model_config, "model_arch_config", None)
    if arch_config is not None:
        for i in range(arch_config.total_num_hidden_layers):
            head_dims.add(arch_config[i].head_size)
    bad_dims = [d for d in sorted(head_dims) if d < 128 or (d & (d - 1)) != 0]
    if bad_dims:
        raise NotImplementedError(
            "TurboQuant GQA Batched RPA requires power-of-2 head_dim >= 128 "
            f"on every attention layer, got head_dims={sorted(head_dims)}."
        )
    attn_backend = vllm_config.attention_config.backend
    if attn_backend is None:
        logger.info_once(
            "TurboQuant on GQA models: setting --attention-backend CUSTOM "
            "(Batched RPA)."
        )
        vllm_config.attention_config.backend = AttentionBackendEnum.CUSTOM
    elif attn_backend != AttentionBackendEnum.CUSTOM:
        raise NotImplementedError(
            "TurboQuant on GQA models uses the CUSTOM (Batched RPA) attention "
            f"backend; got --attention-backend {attn_backend.name}."
        )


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
    index_topk = getattr(hf_text, "index_topk", None)
    if index_topk is None:
        raise NotImplementedError(
            "TurboQuant KV cache on MLA models requires sparse (DSA) MLA "
            "(hf_text_config.index_topk set, e.g. GLM-5.2); dense MLA is not "
            "supported."
        )
    kv_lora_rank = getattr(hf_text, "kv_lora_rank", None)
    if kv_lora_rank != tq.MLA_TQ_LATENT_DIM:
        raise NotImplementedError(
            f"TurboQuant sparse MLA requires kv_lora_rank={tq.MLA_TQ_LATENT_DIM}, "
            f"got {kv_lora_rank}."
        )
    qk_rope_head_dim = getattr(hf_text, "qk_rope_head_dim", None)
    if qk_rope_head_dim != tq.MLA_TQ_ROPE_DIM:
        raise NotImplementedError(
            f"TurboQuant sparse MLA requires qk_rope_head_dim={tq.MLA_TQ_ROPE_DIM}, "
            f"got {qk_rope_head_dim}."
        )
    if (
        tpu_envs.TPU_SPARSE_MLA_NOPE_LAYOUT != "sparsecore"
        or tpu_envs.TPU_SPARSE_MLA_ROPE_LAYOUT != "sparsecore"
    ):
        raise NotImplementedError(
            "TurboQuant sparse MLA requires TPU_SPARSE_MLA_NOPE_LAYOUT=sparsecore "
            "and TPU_SPARSE_MLA_ROPE_LAYOUT=sparsecore."
        )
    use_rope4 = tpu_envs.TPU_TURBOQUANT_MLA_ROPE4
    if use_rope4:
        from vllm_torchtpu.kernels.mla.sparse.native_sc_gather import (
            OCCURRENCES_PER_ATOM,
        )

        if index_topk <= 0 or index_topk % OCCURRENCES_PER_ATOM != 0:
            raise ValueError(
                "TurboQuant sparse MLA with 4-bit RoPE requires index_topk "
                f"to be a positive multiple of {OCCURRENCES_PER_ATOM}, "
                f"got index_topk={index_topk}."
            )
    if cache_config.user_specified_block_size:
        bs = cache_config.block_size
        if use_rope4:
            if bs != 32 and (bs < 64 or bs % 64 != 0):
                raise ValueError(
                    "TurboQuant sparse MLA with 4-bit RoPE requires block_size "
                    f"to be 32 or a multiple of 64, got block_size={bs}."
                )
        elif bs < 32 or bs % 32 != 0:
            raise ValueError(
                "TurboQuant sparse MLA requires block_size to be a multiple of 32, "
                f"got block_size={bs}."
            )
    parallel = vllm_config.parallel_config
    if parallel.prefill_context_parallel_size > 1:
        raise NotImplementedError("TurboQuant KV cache does not support PCP.")
    if use_rope4 and parallel.decode_context_parallel_size > 1:
        raise NotImplementedError(
            "TurboQuant sparse MLA with 4-bit RoPE (TPU_TURBOQUANT_MLA_ROPE4=1) "
            "does not support DCP yet."
        )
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
