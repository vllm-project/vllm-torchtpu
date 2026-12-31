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
"""Standard or latent MoE routed through vLLM's TPU Pallas fused-MoE backend."""

from __future__ import annotations

import zlib
from typing import cast

import torch
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig

from vllm_torchtpu.layers.adapter import expert_placement
from vllm_torchtpu.layers.adapter.latent_proj_intra_chip import make_latent_projection
from vllm_torchtpu.layers.adapter.moe_hierarchical import (
    hierarchical_moe_parallel_config,
    hierarchical_split_or_none,
)


class RoutedOutputTransform(nn.Module):
    def __init__(
        self,
        norm: RMSNorm | None,
        # Replicated or intra-chip sharded; both return ``(output, bias)``.
        up_proj: nn.Module,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj
        # Without the norm, a replicated bias-free projection commutes with
        # the TP sum, as `LatentMoE(caller_combines=True)` needs. Not named
        # `reduce_commutative`: vLLM's MoE runner reads that name, and it
        # would change the all-reduces of every latent MoE without a norm.
        self.commutes_with_all_reduce = (
            norm is None
            and isinstance(up_proj, ReplicatedLinear)
            and up_proj.bias is None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        hidden_states, _ = self.up_proj(hidden_states)
        return hidden_states


class LatentMoE(nn.Module):
    """Routed experts, optionally in a latent space, plus shared experts.

    The router scores the full-width input. With ``latent_size`` the routed
    experts see ``routed_expert_down_proj(x)`` and their reduced output goes
    through the optional ``routed_expert_norm`` and ``routed_expert_up_proj``
    (vLLM's routed input and output transforms).

    Args:
        intermediate_size: Routed expert width. Below
            ``min_intermediate_per_partition`` per MoE TP shard it is
            zero-padded up to that.
        shared_experts: Added to the routed output by the fused-MoE runner.
        caller_combines: The fused-MoE runner returns the routed experts'
            latent output unreduced, and ``forward`` returns it as is: the
            caller runs ``shared_experts`` and ``routed_expert_up_proj`` and
            all-reduces their sum, as the runner would. Needs an up
            projection that commutes with the all-reduce (no latent norm).
        latent_norm_eps: Adds ``routed_expert_norm`` with this epsilon when
            ``latent_size`` is set.
        use_score_correction_bias: Adds the router's
            ``gate.e_score_correction_bias``.
        swiglu_limit: Clamps the routed experts' SwiGLU inputs (gate to at
            most, up to within, this limit) before the SiLU-and-mul, as
            vLLM's ``swiglu_limit``. Only with ``hidden_act`` "silu", whose
            TPU kernels clamp that way (`get_fused_moe_activation`).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None,
        prefix: str,
        shared_experts: nn.Module | None,
        scoring_func: str,
        renormalize: bool,
        routed_scaling_factor: float,
        use_score_correction_bias: bool,
        latent_size: int | None = None,
        latent_norm_eps: float | None = None,
        use_grouped_topk: bool = False,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        situ_beta: float | None = None,
        situ_linear_beta: float | None = None,
        min_intermediate_per_partition: int = 128,
        swiglu_limit: float | None = None,
        caller_combines: bool = False,
    ) -> None:
        super().__init__()
        if swiglu_limit is not None and hidden_act != "silu":
            # "swiglustep" clamps silu(gate) after the SiLU, and other
            # activations drop the limit.
            raise NotImplementedError(
                f"swiglu_limit with hidden_act {hidden_act!r}: only 'silu' "
                "clamps the SwiGLU inputs on the TPU MoE kernels"
            )
        self.prefix = prefix
        self.tp_size = get_tensor_model_parallel_world_size()
        vllm_config = get_current_vllm_config_or_none()
        self.use_ep = (
            vllm_config is not None
            and vllm_config.parallel_config.enable_expert_parallel
        )
        expert_hidden_size = latent_size if latent_size is not None else hidden_size

        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.use_score_correction_bias = use_score_correction_bias
        if use_score_correction_bias:
            # fp32 whatever the model dtype, as the router adds it to fp32
            # scores; a bf16 parameter would truncate fp32 checkpoint biases.
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.zeros(num_experts, dtype=torch.float32)
            )

        # Replicated by default; sharded across a chip's cores under
        # TPU_LATENT_PROJ_INTRA_CHIP_TP. These two are a latent model's
        # largest unquantized weights and are read in full by every rank each
        # step.
        self.routed_expert_down_proj = (
            make_latent_projection(
                hidden_size,
                expert_hidden_size,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            if latent_size is not None
            else None
        )
        self.routed_expert_norm = (
            RMSNorm(expert_hidden_size, latent_norm_eps)
            if self.routed_expert_down_proj is not None and latent_norm_eps is not None
            else None
        )
        self.routed_expert_up_proj = (
            make_latent_projection(
                expert_hidden_size,
                hidden_size,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.routed_expert_up_proj",
            )
            if self.routed_expert_down_proj is not None
            else None
        )
        routed_output_transform = (
            RoutedOutputTransform(self.routed_expert_norm, self.routed_expert_up_proj)
            if self.routed_expert_up_proj is not None
            else None
        )
        self.shared_experts = shared_experts
        self.caller_combines = caller_combines
        if caller_combines and not (
            routed_output_transform is not None
            and routed_output_transform.commutes_with_all_reduce
        ):
            raise NotImplementedError(
                "caller_combines needs a latent MoE whose up projection commutes "
                "with the all-reduce: replicated (TPU_LATENT_PROJ_INTRA_CHIP_TP "
                "unset), bias-free, without a latent norm"
            )

        padded_intermediate_size = intermediate_size
        if self.use_ep:
            split = hierarchical_split_or_none()
            moe_tp_size = split[2] if split is not None else 1
        else:
            moe_tp_size = self.tp_size
        if (
            moe_tp_size > 1
            and padded_intermediate_size // moe_tp_size < min_intermediate_per_partition
        ):
            padded_intermediate_size = min_intermediate_per_partition * moe_tp_size

        is_situ = hidden_act == "situ"
        # The gate reads the hidden states, outside the runner (see
        # `forward`): a static placement renumbers it from here.
        expert_placement.register_outer_gate(f"{prefix}.experts", self.gate)
        # Under TPU_MOE_HIERARCHICAL_EP this builds the routed experts
        # with expert parallelism between chips and tensor parallelism
        # within one chip, instead of vLLM's flat all-experts-per-device EP.
        with hierarchical_moe_parallel_config():
            self.experts = FusedMoEFactory(
                shared_experts=None if caller_combines else self.shared_experts,
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=expert_hidden_size,
                intermediate_size=padded_intermediate_size,
                activation=hidden_act,
                activation_situ_beta=situ_beta if is_situ else None,
                activation_situ_linear_beta=situ_linear_beta if is_situ else None,
                renormalize=renormalize,
                quant_config=quant_config,
                use_grouped_topk=use_grouped_topk,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                prefix=f"{prefix}.experts",
                scoring_func=scoring_func,
                e_score_correction_bias=(
                    cast(torch.Tensor, self.gate.e_score_correction_bias)
                    if use_score_correction_bias
                    else None
                ),
                routed_scaling_factor=routed_scaling_factor,
                routed_input_transform=self.routed_expert_down_proj,
                routed_output_transform=(
                    None if caller_combines else routed_output_transform
                ),
                reduce_results=not caller_combines,
                swiglu_limit=swiglu_limit,
            )
        if caller_combines and not self.experts.moe_config.skip_final_all_reduce:
            raise NotImplementedError(
                "caller_combines: the runner reduces its output itself with "
                "all2all kernels, sequence-parallel MoE or zero experts"
            )
        if padded_intermediate_size != intermediate_size:
            routed_experts = self.experts.routed_experts
            w13_weight = getattr(routed_experts, "w13_weight", None)
            if w13_weight is None:
                w13_weight = cast(torch.Tensor, routed_experts.w13_weight_packed)
            w2_weight = getattr(routed_experts, "w2_weight", None)
            if w2_weight is None:
                w2_weight = cast(torch.Tensor, routed_experts.w2_weight_packed)
            w13_weight.data.zero_()
            w2_weight.data.zero_()
            self.experts.moe_config.intermediate_size_per_partition_unpadded = (
                intermediate_size // moe_tp_size
            )

    def initialize_dummy_router(self) -> None:
        """Use fan-in random weights and fixed, distinct random layer biases.

        The generic dummy loader's +/-0.001 weights tie every router logit,
        and make the correction bias dominate sigmoid routing scores. Match
        the prototype's unit logit variance for normalized inputs without
        imposing any route counts.
        """
        config = get_current_vllm_config_or_none()
        if config is None or str(config.load_config.load_format).lower() != "dummy":
            return
        generator = torch.Generator(device="cpu").manual_seed(
            1234 + zlib.crc32(self.prefix.encode())
        )
        updates: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.use_score_correction_bias:
            bias_param = cast(torch.Tensor, self.gate.e_score_correction_bias)
            bias = (
                torch.randn(
                    bias_param.shape,
                    generator=generator,
                    dtype=torch.float32,
                )
                * 0.02
            )
            updates.append((bias_param, bias))
        weight_param = cast(torch.Tensor, self.gate.weight)
        weight = torch.randn(
            weight_param.shape, generator=generator, dtype=torch.float32
        )
        # The TPU dense loader transposes weights to [input, output]. Use
        # the logical fan-in rather than depending on the stored layout.
        weight *= self.gate.input_size**-0.5
        updates.append((weight_param, weight))
        with torch.no_grad():
            for param, value in updates:
                param.copy_(value)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        router_logits, _ = self.gate(hidden_states)
        output = self.experts(hidden_states=hidden_states, router_logits=router_logits)
        # The latent width under `caller_combines`.
        return output.view(num_tokens, -1)
