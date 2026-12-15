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
"""Configuration hook for MiMo-V2-Flash on TPU."""

from typing import TYPE_CHECKING

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.moe_reference_parity import SILU_BF16_KEY

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class TPUMiMoV2FlashConfig(VerifyAndUpdateConfig):
    """TPU defaults for MiMo-V2-Flash.

    Attention: MiMo's V heads (128) are narrower than its Q/K heads (192), and
    its sliding-window layers carry attention sinks. vLLM's MiMo model uses the
    configured backend only when that backend says it serves a narrower V;
    otherwise it picks a GPU DiffKV backend. RPA v3 (FLASH_ATTN on TPU, which
    model.py resolves to adapter/attention.py's backend for this model's layers)
    serves both, so it is set here unless the user chose a backend; the batched
    RPA kernel (CUSTOM) has no attention sinks and is refused.

    MoE: the experts' SwiGLU runs as gmm_v2's "silu_bf16" (bfloat16 rounding
    points, as upstream SiluAndMul). On MiMo's expert activations the fused
    "silu" output is ~12x further from a float64 reference than the kernel's
    rounding explains, at the same time. An explicit user value still wins.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # Not at module level: register() imports this module in every
        # process, where only vLLM's registries may be imported.
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        vllm_config.additional_config.setdefault(SILU_BF16_KEY, True)
        attention_config = vllm_config.attention_config
        if attention_config.backend is None:
            attention_config.backend = AttentionBackendEnum.FLASH_ATTN
        elif attention_config.backend != AttentionBackendEnum.FLASH_ATTN:
            raise ValueError(
                "MiMo-V2-Flash on TPU needs --attention-backend FLASH_ATTN "
                "(RPA v3): its sliding-window layers use attention sinks, which "
                f"{attention_config.backend.name} does not support."
            )
