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
"""K2HorizonForCausalLM on TPU: Llama with grouped RMSNorms.

K2-Horizon normalizes each of `layernorm_num_groups` equal slices of the
hidden state on its own (`K2HorizonRMSNorm` in the checkpoint's modeling
code); everything else in the dense checkpoints is Llama's. `config.py`
rejects the features of the larger checkpoints that are not here yet.
"""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM


class GroupedRMSNorm(RMSNormGated):
    """RMSNorm over `num_groups` equal slices of the last dim, with the residual
    interface of vLLM's `RMSNorm`.

    The residual add stays in the activation dtype, as in the checkpoint's
    decoder layer (`residual + hidden_states` in bf16, then the norm in fp32).
    """

    def __init__(self, hidden_size: int, num_groups: int, eps: float) -> None:
        super().__init__(hidden_size, eps=eps, group_size=hidden_size // num_groups)

    def forward(  # pyrefly: ignore[bad-override]
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return super().forward(x)
        residual = x + residual
        return super().forward(residual), residual


def _grouped_norm(vllm_config: VllmConfig) -> GroupedRMSNorm:
    config = vllm_config.model_config.hf_config
    return GroupedRMSNorm(
        config.hidden_size,
        getattr(config, "layernorm_num_groups", 1),
        config.rms_norm_eps,
    )


class K2HorizonDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config, prefix)
        self.input_layernorm = _grouped_norm(vllm_config)
        self.post_attention_layernorm = _grouped_norm(vllm_config)


class K2HorizonForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, layer_type=K2HorizonDecoderLayer
        )
        if get_pp_group().is_last_rank:
            self.model.norm = _grouped_norm(vllm_config)
