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
"""Config hook for Mistral 3 checkpoints in Hugging Face format."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import ModelConfig


class TPUMistral3Config(VerifyAndUpdateConfig):
    """Carries Ministral 3's llama-4 attention scaling into the HF config.

    Upstream ``MistralAttention`` scales queries by
    ``1 + beta * log(1 + floor(pos / original_max_position_embeddings))`` only
    when its config has ``llama_4_scaling``, which vLLM's Mistral-format
    (``params.json``) parser sets. A Hugging Face ``config.json`` carries the
    same values in ``rope_parameters`` (``llama_4_scaling_beta``,
    ``original_max_position_embeddings``), so without this hook positions at
    or past ``original_max_position_embeddings`` (16384 for Ministral 3) run
    unscaled.

    Delete this hook once vLLM's Hugging Face config path sets
    ``llama_4_scaling`` for Ministral 3 itself.
    """

    @staticmethod
    def verify_and_update_model_config(model_config: ModelConfig) -> None:
        text_config = model_config.hf_text_config
        if getattr(text_config, "llama_4_scaling", None) is not None:
            return
        rope_parameters = getattr(text_config, "rope_parameters", None) or {}
        beta = rope_parameters.get("llama_4_scaling_beta")
        if not beta:
            # Absent, or 0 as in Mistral-Medium-3.5: no scaling.
            return
        original_max = rope_parameters.get("original_max_position_embeddings")
        if original_max is None:
            raise ValueError(
                "Ministral 3 config sets rope_parameters.llama_4_scaling_beta "
                "without original_max_position_embeddings"
            )
        text_config.llama_4_scaling = {
            "original_max_position_embeddings": original_max,
            "beta": beta,
        }
