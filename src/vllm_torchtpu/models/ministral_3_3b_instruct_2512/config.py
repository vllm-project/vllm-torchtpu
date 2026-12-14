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
"""Config hook for Ministral 3 checkpoints in the Hugging Face format."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.models.ministral_3_3b_instruct_2512.model import (
    wire_llama_4_scaling,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUMinistral3Config(VerifyAndUpdateConfig):
    """Completes the text config before vLLM builds the model.

    It writes into `hf_text_config`, which the engine core and the workers
    receive with `vllm_config`; vLLM calls the hook only once.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        wire_llama_4_scaling(vllm_config.model_config.hf_text_config)
