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
"""The KV cache block size the TPU platform derives for a Qwen3.5-397B-A17B
leg, for the tests: the platform's own derivation (tpu_block_size_utils) with
the real attention backends and vLLM's Qwen3.5 state shapes and dtypes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

QWEN35 = "Qwen3_5MoeForConditionalGeneration"

# Qwen3.5-397B-A17B's attention and GDN geometry (its config.json).
GEOMETRY = dict(
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=64,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
)


def platform_block_size(
    *,
    tp: int,
    attention_backend: str | None,
    block_size: int | None,
    ssm_dtype: str,
    kv_cache_dtype: str = "fp8",
    num_speculative_tokens: int = 1,
    kv_cache_layout: str = "LBNHC",
    kernel_page_tokens: int | None = None,
) -> int:
    """The block size of a leg without PCP; ``ssm_dtype`` is the SSM cache
    dtype after vLLM's Qwen3.5 config step ("float32", the checkpoint's, unless
    --mamba-ssm-cache-dtype sets another). ``kv_cache_layout`` is the resolved
    KV cache layout: "LBNHC" by default, "LBHNC" under VLLM_KV_CACHE_LAYOUT=HND.
    ``kernel_page_tokens`` is the leg's tpu_kv_transfer page (None: unset)."""
    import torch
    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_torchtpu.layers.adapter import attention
    from vllm_torchtpu.platforms.tpu_block_size_utils import (
        _derive_tpu_block_slot_config,
    )

    cfg = MagicMock(spec=VllmConfig)
    model = cfg.model_config = MagicMock(spec=ModelConfig)
    model.dtype = torch.bfloat16
    model.is_hybrid = True
    model.architecture = QWEN35
    model.max_model_len = 262144
    model.hf_text_config = SimpleNamespace(**GEOMETRY)
    model.get_num_kv_heads.side_effect = lambda parallel: max(
        1, GEOMETRY["num_key_value_heads"] // parallel.tensor_parallel_size
    )
    model.get_head_size.return_value = GEOMETRY["head_dim"]
    cache = cfg.cache_config = MagicMock(spec=CacheConfig)
    cache.block_size = 16 if block_size is None else block_size
    cache.user_specified_block_size = block_size is not None
    cache.cache_dtype = kv_cache_dtype
    cache.mamba_cache_dtype = "auto"
    cache.mamba_ssm_cache_dtype = ssm_dtype
    cache.mamba_cache_mode = "align"
    cache.get_resolved_kv_cache_layout.return_value = KVCacheLayout[kv_cache_layout]
    parallel = cfg.parallel_config = MagicMock()
    parallel.tensor_parallel_size = tp
    parallel.prefill_context_parallel_size = 1
    parallel.decode_context_parallel_size = 1
    parallel.pipeline_parallel_size = max(1, 8 // tp)
    cfg.scheduler_config = SimpleNamespace(max_num_seqs=32)
    # The leg's tpu_kv_transfer section, which attention.kv_transfer_kernel_page
    # reads; the leg has a KV transfer config (a mock attribute).
    cfg.additional_config = (
        {}
        if kernel_page_tokens is None
        else {"tpu_kv_transfer": {"kernel_page_tokens": kernel_page_tokens}}
    )
    cfg.speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens
    )
    backend = (
        attention.PallasBatchedRPAAttentionBackend
        if attention_backend == "CUSTOM"
        else attention.PallasAttentionBackend
    )
    model_cls, _ = ModelRegistry.resolve_model_cls([QWEN35], model_config=model)
    with (
        patch(
            "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
            return_value=(model_cls, QWEN35),
        ),
        patch.object(attention, "get_current_vllm_config", return_value=cfg),
    ):
        derivation = _derive_tpu_block_slot_config(
            cfg, backend, input_block_size=cache.block_size
        )
    return int(derivation["final_block_size"])
