# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Configuration checks for Bailing V3 on TPU."""

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_validation import (
    RAIDEN_PD_ADMISSION_FLAGS,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUBailingMoeV3Config(VerifyAndUpdateConfig):
    """Reject unsupported configurations before loading the TPU model."""

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        if tpu_envs.TPU_USE_RAIDEN_KV_CACHE_MANAGER and any(
            getattr(tpu_envs, name) for name in RAIDEN_PD_ADMISSION_FLAGS
        ):
            raise ValueError(
                "Bailing V3 on TPU does not support Raiden P/D admission; "
                "disable the TPU_RAIDEN_*_ADMISSION flags."
            )
        # TODO: Add KDA state propagation across PCP ranks for both cache layouts.
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            raise NotImplementedError(
                "Bailing V3 on TPU does not support prefill context parallelism; "
                "use --prefill-context-parallel-size 1."
            )
        text_config = vllm_config.model_config.hf_text_config
        # Hub text configs predate the layer_types field supplied by the VL config.
        if getattr(text_config, "layer_types", None) is None:
            from vllm.transformers_utils.configs.bailing_moe_v3_vl import (
                _build_layer_types,
            )

            text_config.layer_types = _build_layer_types(
                text_config.num_hidden_layers, text_config.layer_group_size
            )
