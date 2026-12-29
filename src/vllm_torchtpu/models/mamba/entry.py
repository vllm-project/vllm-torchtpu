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
"""Import-clean vLLM config hook for Mamba-3 on TPU."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUMamba3Config(VerifyAndUpdateConfig):
    """Mamba cache initialization and TPU support checks for Mamba3ForCausalLM."""

    @classmethod
    def verify_and_update_config(cls, vllm_config: VllmConfig) -> None:
        from vllm.model_executor.models.config import MambaModelConfig

        from vllm_torchtpu.layers.adapter.quantization.unquantized import (
            is_unquantized_tpu_quant_config,
        )
        from vllm_torchtpu.models.mamba.adapter.mamba_op_utils import (
            validate_tpu_mamba_config,
        )

        MambaModelConfig.verify_and_update_config(vllm_config)
        if (
            vllm_config.model_config.quantization is not None
            or not is_unquantized_tpu_quant_config(vllm_config.quant_config)
        ):
            raise NotImplementedError(
                "Quantized weights are not yet supported for Mamba3ForCausalLM on TPU."
            )
        validate_tpu_mamba_config(
            "Mamba3ForCausalLM",
            cache_config=vllm_config.cache_config,
            vllm_config=vllm_config,
        )
