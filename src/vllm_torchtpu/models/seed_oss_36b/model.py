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
"""Seed-OSS (`SeedOssForCausalLM`): vLLM's Llama decoder with Seed-OSS's biases.

The architecture is Llama's (RMSNorm, GQA with an explicit `head_dim`, RoPE,
SwiGLU) except for the attention biases: q/k/v take theirs from
`attention_bias` and o_proj from `attention_out_bias`. Every block is a
library block; the TPU platform supplies the attention backend.
"""

from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
)


class SeedOssAttention(LlamaAttention):
    """`LlamaAttention` whose o_proj bias follows `attention_out_bias`.

    `LlamaDecoderLayer` gives o_proj the q/k/v bias flag; Seed-OSS checkpoints
    set `attention_bias` and ship no o_proj bias.
    """

    def __init__(self, config, **kwargs) -> None:
        kwargs["bias_o_proj"] = config.attention_out_bias
        super().__init__(config, **kwargs)


class SeedOssDecoderLayer(LlamaDecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        config=None,
        attn_layer_type: type[nn.Module] = SeedOssAttention,
    ) -> None:
        super().__init__(vllm_config, prefix, config, attn_layer_type)


class SeedOssForCausalLM(LlamaForCausalLM):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[nn.Module] = SeedOssDecoderLayer,
    ) -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)
