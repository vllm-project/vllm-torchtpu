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
"""MiniMax-M3.1 dense SwiGLU-OAI MLP and 128-expert sigmoid-routed MoE on TPU."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from vllm.model_executor.layers.activation import SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import set_weight_attrs


class MiniMaxM3MLP(nn.Module):
    """Dense SwiGLU-OAI MLP (used for layers 0-2 and shared experts in layers 3-59)."""

    def __init__(
        self,
        config: Any,
        *,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            int(config.hidden_size),
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            int(config.hidden_size),
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMulWithClamp(
            swiglu_limit=float(getattr(config, "swiglu_limit", 7.0)),
            alpha=float(getattr(config, "swiglu_alpha", 1.702)),
            beta=1.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gate_up))
        return x


class MiniMaxM3MoE(nn.Module):
    """MiniMax-M3.1 sigmoid+bias FP32 router + 128 NVFP4 experts + 1 shared expert."""

    def __init__(
        self,
        config: Any,
        *,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.num_experts = int(config.num_local_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scaling_factor = float(
            getattr(config, "routed_scaling_factor", 2.0)
        )
        shared_inter = int(
            getattr(config, "shared_intermediate_size", config.intermediate_size)
        )

        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )
        set_weight_attrs(
            self.e_score_correction_bias,
            {"weight_loader": self._ebias_weight_loader},
        )

        # FP32 router weights & logits (explicitly excluded from MXFP8 in config.json).
        self.gate = GateLinear(
            int(config.hidden_size),
            self.num_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.shared_experts = MiniMaxM3MLP(
            config=config,
            intermediate_size=shared_inter,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.shared_experts",
        )

        self.experts = FusedMoEFactory(
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=int(config.hidden_size),
            intermediate_size=int(config.intermediate_size),
            scoring_func="sigmoid",
            e_score_correction_bias=self.e_score_correction_bias,
            renormalize=True,
            activation="swigluoai_uninterleave",
            swiglu_limit=float(getattr(config, "swiglu_limit", 7.0)),
            swiglu_alpha=float(getattr(config, "swiglu_alpha", 1.702)),
            swiglu_beta=1.0,
            routed_scaling_factor=self.routed_scaling_factor,
            router_logits_dtype=self.gate.out_dtype,
            shared_experts=self.shared_experts,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.experts",
        )

    @staticmethod
    def _ebias_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.shape == loaded_weight.shape, (
            f"e_score_correction_bias shape mismatch: {param.shape} vs "
            f"{loaded_weight.shape}"
        )
        param.data.copy_(loaded_weight.to(torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x2d = hidden_states.view(-1, orig_shape[-1])
        router_logits, _ = self.gate(x2d)
        out = self.experts(hidden_states=x2d, router_logits=router_logits)
        if isinstance(out, tuple):
            # When shared_experts is returned alongside routed output
            out = out[0] + out[1]
        return out.view(orig_shape)
