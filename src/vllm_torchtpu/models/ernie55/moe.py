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
"""ERNIE 5.5 feed-forward blocks: the dense SiTU-GLU MLP and the
multi-router latent MoE.

MoE (vLLM-ERNIE ``Ernie5_5MoE``)::

    s      = sigmoid(x W0^T) + sigmoid(x W1^T)              # two routers, fp32
    ids    = topk(s + e_score_correction_bias, k)
    w      = s[ids] / sum(s[ids]) * routed_scaling_factor_param[ids]
    routed = fc2(latent_norm(sum_k w_k E_ids_k(fc1(x))))     # experts in latent
    out    = routed + shared_expert(x)

Experts and the shared expert are SiTU-GLU.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_torchtpu.layers.adapter.gated_mlp import GatedMLP
from vllm_torchtpu.layers.adapter.latent_moe import RoutedOutputTransform


def ernie55_mlp(
    config: Any,
    intermediate_size: int,
    quant_config: Any,
    prefix: str,
    reduce_results: bool = True,
) -> GatedMLP:
    if config.hidden_act != "situ":
        raise NotImplementedError(
            f"ERNIE 5.5 MLPs are SiTU-GLU; got hidden_act={config.hidden_act!r}"
        )
    return GatedMLP(
        config.hidden_size,
        intermediate_size,
        config.hidden_act,
        quant_config=quant_config,
        prefix=prefix,
        reduce_results=reduce_results,
        situ_beta=config.activation_situ_beta,
        situ_linear_beta=config.activation_situ_linear_beta,
    )


def split_feature_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    bias: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias-corrected top-k over ``gating_output`` (the summed router
    sigmoids), renormalized, times the per-expert learnable scale."""
    del hidden_states
    scores = gating_output.float()
    _, ids = torch.topk(scores + bias.float(), topk, dim=-1)
    weights = scores.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
    weights = weights * scale.float()[ids]
    return weights, ids.to(torch.int32)


class Ernie55MoE(nn.Module):
    """Latent MoE with split-feature routing and per-expert scaling.

    ``gate.weight`` holds both routers as one ``[2E, H]`` fp32 matrix (the
    checkpoint's ``gate.weight`` and ``gate.weight_1``).
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        unsupported = []
        if not config.moe_split_feature_routing:
            unsupported.append("moe_split_feature_routing=False")
        if not config.routed_scaling_factor_learnable:
            unsupported.append("routed_scaling_factor_learnable=False")
        if config.n_group != 1 or config.topk_group != 1:
            unsupported.append("grouped top-k")
        if config.scoring_func != "sigmoid" or config.topk_method != "noaux_tc":
            unsupported.append(f"{config.scoring_func}/{config.topk_method} routing")
        if unsupported:
            raise NotImplementedError(
                f"ERNIE 5.5 MoE does not implement {', '.join(unsupported)}"
            )
        self.prefix = prefix
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.renormalize = config.norm_topk_prob
        hidden = config.hidden_size
        latent = config.moe_latent_size

        self.gate = GateLinear(
            hidden,
            2 * self.num_experts,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.routed_scaling_factor_param = nn.Parameter(
            torch.ones(self.num_experts, dtype=torch.float32), requires_grad=False
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32), requires_grad=False
        )
        self.shared_experts = ernie55_mlp(
            config,
            config.moe_intermediate_size * config.n_shared_experts,
            quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=False,
        )
        self.fc1_latent_proj = ReplicatedLinear(
            hidden,
            latent,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1_latent_proj",
        )
        self.latent_norm = RMSNorm(latent, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            latent,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )
        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=latent,
            intermediate_size=config.moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=config.activation_situ_beta,
            activation_situ_linear_beta=config.activation_situ_linear_beta,
            renormalize=self.renormalize,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=functools.partial(
                split_feature_routing,
                bias=self.e_score_correction_bias,
                scale=self.gate.routed_scaling_factor_param,
            ),
            router_logits_dtype=torch.float32,
            routed_input_transform=self.fc1_latent_proj,
            routed_output_transform=RoutedOutputTransform(
                self.latent_norm, self.fc2_latent_proj
            ),
        )

    def router_scores(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``sigmoid(l0) + sigmoid(l1)``, ``[T, E]`` fp32."""
        logits, _ = self.gate(hidden_states)
        l0, l1 = logits.float().split(self.num_experts, dim=-1)
        return torch.sigmoid(l0) + torch.sigmoid(l1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        scores = self.router_scores(hidden_states)
        return self.experts(hidden_states=hidden_states, router_logits=scores)
