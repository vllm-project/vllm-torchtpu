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
"""Config validation for MiniMax-M3.1-Flash on TPU.

Kept free of torch/jax/numpy imports so `models/minimax_m3.register()` passes
the import-free plugin load contract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SPARSE_BLOCK_SIZE_DEFAULT = 128

_SPARSE_FLAT_ALIASES: dict[str, str] = {
    "sparse_block_size": "index_block_size",
    "sparse_index_dim": "index_head_dim",
    "sparse_num_index_heads": "index_n_heads",
    "sparse_topk_blocks": "index_topk_blocks",
    "sparse_local_block": "index_local_blocks",
}


def sparse_cfg_get(config: Any, key: str, default: Any) -> Any:
    """Read a MiniMax-M3.1 sparse attention attribute from nested or flat config."""
    nested = getattr(config, "sparse_attention_config", None)
    if isinstance(nested, dict) and key in nested:
        return nested[key]
    val = getattr(config, key, None)
    if val is not None:
        return val
    alias = _SPARSE_FLAT_ALIASES.get(key)
    if alias is not None:
        alias_val = getattr(config, alias, None)
        if alias_val is not None:
            return alias_val
    return default


def register_mxfp8_quant() -> None:
    """Register MiniMax-M3.1 hybrid MXFP8 + NVFP4 quant config on demand.

    Idempotent: called from `verify_and_update_model_config` before vLLM
    validates the checkpoint's `mxfp8` quant method, and from the worker
    runner setup registered by `models/minimax_m3.register()`.
    """
    from vllm_torchtpu.layers.adapter.quantization import register_tpu_quant_config
    from vllm_torchtpu.models.minimax_m3.quant import VllmMxfp8Config

    register_tpu_quant_config("mxfp8", VllmMxfp8Config)


class TPUMiniMaxM3Config(VerifyAndUpdateConfig):
    """Validate and normalize vLLM config for MiniMax-M3.1-Flash on TPU."""

    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        del model_config
        register_mxfp8_quant()

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        register_mxfp8_quant()
        model_config = vllm_config.model_config
        text_config = getattr(model_config, "hf_text_config", model_config.hf_config)
        parallel_config = vllm_config.parallel_config
        cache_config = vllm_config.cache_config

        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "MiniMax-M3.1 on TPU currently requires pipeline_parallel_size=1."
            )
        if getattr(parallel_config, "decode_context_parallel_size", 1) > 1:
            raise NotImplementedError(
                "MiniMax-M3.1 on TPU does not implement decode context "
                "parallelism (decode_context_parallel_size must be 1)."
            )
        if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1:
            raise NotImplementedError(
                "MiniMax-M3.1 on TPU does not implement prefill context "
                "parallelism (prefill_context_parallel_size must be 1)."
            )
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise NotImplementedError(
                "MiniMax-M3.1 on TPU does not support speculative decoding."
            )

        import vllm_torchtpu.envs as envs

        if envs.MOE_REQUANTIZE_BLOCK_SIZE is not None:
            raise ValueError(
                "MiniMax-M3.1 on TPU requires native block-16 NVFP4 "
                "weights without requantization; unset MOE_REQUANTIZE_BLOCK_SIZE "
                f"(got {envs.MOE_REQUANTIZE_BLOCK_SIZE})."
            )

        tp = parallel_config.tensor_parallel_size
        num_q_heads = getattr(text_config, "num_attention_heads", 64)
        if num_q_heads % tp != 0:
            raise ValueError(
                f"MiniMax-M3.1 num_attention_heads ({num_q_heads}) must be "
                f"divisible by tensor_parallel_size ({tp})."
            )

        num_kv_heads = getattr(text_config, "num_key_value_heads", 4)
        kv_compat = (
            (num_kv_heads % tp == 0) if num_kv_heads >= tp else (tp % num_kv_heads == 0)
        )
        if not kv_compat:
            raise ValueError(
                f"MiniMax-M3.1 num_key_value_heads ({num_kv_heads}) is "
                f"incompatible with tensor_parallel_size ({tp})."
            )

        num_idx_heads = int(
            sparse_cfg_get(text_config, "sparse_num_index_heads", num_kv_heads)
        )
        if num_idx_heads != num_kv_heads:
            raise NotImplementedError(
                f"MiniMax-M3.1 on TPU requires sparse_num_index_heads == "
                f"num_key_value_heads (got {num_idx_heads} vs {num_kv_heads})."
            )

        required_block = int(
            sparse_cfg_get(text_config, "sparse_block_size", SPARSE_BLOCK_SIZE_DEFAULT)
        )
        if cache_config is not None:
            user_specified = bool(
                getattr(cache_config, "user_specified_block_size", False)
            )
            if cache_config.block_size != required_block or not user_specified:
                raise ValueError(
                    f"MiniMax-M3.1 MSA requires explicit --block-size {required_block} "
                    f"(got block_size={cache_config.block_size}, "
                    f"user_specified_block_size={user_specified})."
                )
            scheduler_config = getattr(vllm_config, "scheduler_config", None)
            max_model_len = getattr(model_config, "max_model_len", None)
            if (
                scheduler_config is not None
                and max_model_len is not None
                and getattr(scheduler_config, "max_num_seqs", None) is not None
            ):
                from vllm_torchtpu.layers.adapter.attention import (
                    get_tpu_min_page_size,
                )

                min_page_size = get_tpu_min_page_size(vllm_config)
                if min_page_size > required_block:
                    raise ValueError(
                        f"MiniMax-M3.1 MSA requires KV page size {required_block}, "
                        f"but TPU SMEM constraints with max_model_len={max_model_len} "
                        f"and max_num_seqs={scheduler_config.max_num_seqs} require "
                        f"min_page_size={min_page_size}; reduce --max-num-seqs or "
                        "--max-model-len."
                    )

        if getattr(parallel_config, "enable_expert_parallel", False):
            ep_size = (
                parallel_config.tensor_parallel_size
                * parallel_config.data_parallel_size
            )
            num_experts = getattr(text_config, "num_local_experts", 128)
            if num_experts % ep_size != 0:
                raise ValueError(
                    f"MiniMax-M3.1 num_local_experts ({num_experts}) must be "
                    f"divisible by EP size ({ep_size})."
                )
