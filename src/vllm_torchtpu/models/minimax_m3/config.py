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

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SPARSE_BLOCK_SIZE_DEFAULT = 128


class TPUMiniMaxM3Config(VerifyAndUpdateConfig):
    """Validate and normalize vLLM config for MiniMax-M3.1-Flash on TPU."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config
        text_config = getattr(model_config, "hf_text_config", model_config.hf_config)
        parallel_config = vllm_config.parallel_config
        cache_config = vllm_config.cache_config

        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "MiniMax-M3.1 on TPU currently requires pipeline_parallel_size=1."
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

        sparse_cfg = getattr(text_config, "sparse_attention_config", None)
        if isinstance(sparse_cfg, dict) and "sparse_block_size" in sparse_cfg:
            required_block = int(sparse_cfg["sparse_block_size"])
        else:
            required_block = int(
                getattr(text_config, "sparse_block_size", SPARSE_BLOCK_SIZE_DEFAULT)
            )
        if cache_config is not None:
            if cache_config.block_size is None:
                cache_config.block_size = required_block
            elif cache_config.block_size != required_block:
                raise ValueError(
                    f"MiniMax-M3.1 MSA requires cache_config.block_size="
                    f"{required_block}, got {cache_config.block_size}."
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
