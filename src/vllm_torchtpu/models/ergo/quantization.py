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
"""The Ergo checkpoint's `quant_method: "mxfp8"` on TPU.

Only the routed experts are MXFP8 (E4M3 values, one E8M0 scale per 32 input
values); attention, the dense FFN, the shared expert, the router and the
embeddings are BF16 or FP32, although `config.json` lists no ignored layers.
The Ergo model loads the routed experts itself (`model.ErgoExperts`), so
this config gives every other layer the unquantized TPU methods.
"""

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
)

MXFP8 = "mxfp8"
ERGO_ARCHITECTURE = "ErgoForCausalLM"


class ErgoMxfp8Config(VllmUnquantizedConfig):
    # pyrefly: ignore[bad-override]
    @classmethod
    def get_name(cls) -> str:
        return MXFP8

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ErgoMxfp8Config":
        # `register_tpu_quant_config` serves every checkpoint that resolves to
        # "mxfp8"; other formats with that name quantize their linears too.
        vllm_config = cls.vllm_config
        architectures = (
            vllm_config.model_config.architectures if vllm_config is not None else []
        )
        if ERGO_ARCHITECTURE not in architectures:
            raise NotImplementedError(
                "MXFP8 checkpoints are supported on TPU only for "
                f"{ERGO_ARCHITECTURE}, got {architectures}."
            )
        block = config.get("weight_block_size")
        if block not in (None, [1, 32]):
            raise ValueError(f"Ergo MXFP8 needs weight_block_size [1, 32], got {block}")
        return cls()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            raise NotImplementedError(
                f"{prefix}: Ergo's MXFP8 routed experts are loaded by "
                "model.ErgoExperts, not by vLLM's RoutedExperts."
            )
        return super().get_quant_method(layer, prefix)


def register_ergo_quant_config() -> None:
    """Serve `quant_method: "mxfp8"` checkpoints with `ErgoMxfp8Config`.

    Ergo is the only TPU user of the name today. A built-in MXFP8 config for
    every model would replace this registration (`register_tpu_quant_config`
    refuses a name a built-in serves) and leave Ergo's experts to the model.
    """
    from vllm_torchtpu.layers.adapter.quantization import register_tpu_quant_config

    register_tpu_quant_config(MXFP8, ErgoMxfp8Config)
