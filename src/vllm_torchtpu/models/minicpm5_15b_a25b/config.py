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
"""vLLM config hook for MiniCPM5 MoE on TPU.

Imports no transformers: the model directory's `register()` imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

ARCHITECTURES = ("MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM")


class TPUMiniCPM5Config(VerifyAndUpdateConfig):
    """Rejects, before any worker starts, what the TPU model does not implement."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        hf_config = vllm_config.model_config.hf_config
        parallel_config = vllm_config.parallel_config
        if not getattr(hf_config, "use_gated_attention", True):
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU requires use_gated_attention=True, as the "
                "reference model does."
            )
        if hf_config.hidden_act != "silu":
            raise NotImplementedError(
                f"MiniCPM5 MoE on TPU supports hidden_act='silu', got "
                f"{hf_config.hidden_act!r}."
            )
        if hf_config.n_group != 1 or hf_config.topk_group != 1:
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU routes with one expert group; got "
                f"n_group={hf_config.n_group}, topk_group={hf_config.topk_group}."
            )
        if hf_config.n_shared_experts < 1:
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU builds one always-on shared expert; got "
                f"n_shared_experts={hf_config.n_shared_experts}."
            )
        if hf_config.tie_word_embeddings:
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU requires tie_word_embeddings=False, as the "
                "released checkpoint has."
            )
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU does not support pipeline parallelism; run "
                "with --pipeline-parallel-size 1."
            )
        if parallel_config.enable_eplb:
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU has not been validated with EPLB; run "
                "without --enable-eplb."
            )
        tp_size = parallel_config.tensor_parallel_size
        num_kv_heads = hf_config.num_key_value_heads
        if hf_config.num_attention_heads % tp_size or (
            num_kv_heads % tp_size and tp_size % num_kv_heads
        ):
            raise NotImplementedError(
                "MiniCPM5 MoE on TPU needs tensor_parallel_size to divide "
                f"num_attention_heads ({hf_config.num_attention_heads}) and to "
                f"divide or be a multiple of num_key_value_heads ({num_kv_heads}); "
                f"got {tp_size}."
            )
