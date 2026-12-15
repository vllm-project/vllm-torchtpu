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
"""Config checks for the TPU OLMo 3 text model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUOlmo3Config(VerifyAndUpdateConfig):
    """Rejects the configurations the TPU OLMo 3 model does not implement.

    Runs before the weights load, so an unsupported layout fails with the
    reason instead of inside the model's constructor.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "OLMo 3 on TPU does not support pipeline parallelism; run with "
                "--pipeline-parallel-size 1."
            )
        # The full-width Q/K norm sums squares over whole, distinct KV heads
        # per rank; with replicated KV heads the K sum would double count.
        tp_size = parallel_config.tensor_parallel_size
        num_kv_heads = hf_config.num_key_value_heads
        if num_kv_heads % tp_size != 0:
            valid = [n for n in range(1, num_kv_heads + 1) if num_kv_heads % n == 0]
            raise NotImplementedError(
                "OLMo 3 on TPU requires tensor_parallel_size to divide "
                f"num_key_value_heads ({num_kv_heads}): use one of {valid}, "
                f"got {tp_size}."
            )
        if hf_config.hidden_act != "silu":
            raise NotImplementedError(
                "OLMo 3 on TPU supports only hidden_act='silu', got "
                f"{hf_config.hidden_act!r}."
            )
        if hf_config.tie_word_embeddings:
            raise NotImplementedError(
                "OLMo 3 on TPU requires tie_word_embeddings=False."
            )
        # transformers 5 nests RoPE parameters by layer type for OLMo 3; the
        # model reads `rope_parameters[layer_type]`.
        missing = set(hf_config.layer_types) - set(hf_config.rope_parameters or {})
        if missing:
            raise NotImplementedError(
                "OLMo 3 on TPU expects rope_parameters keyed by layer type; "
                f"missing {sorted(missing)} in {hf_config.rope_parameters!r}."
            )
