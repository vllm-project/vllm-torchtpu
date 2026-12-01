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
"""The sparse MoE block of Qwen4Exp.

The block is upstream vLLM's Qwen3-Next block for everything that happens
before the first forward: the modules it creates, their names, and so the
weights that are loaded into them. Only the forward pass is this file's own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)

from vllm_torchtpu.models.qwen4_exp.adapter import moe as moe_adapter
from vllm_torchtpu.models.qwen4_exp.distributed.mesh import (
    build_ep_mesh,
    build_tp_mesh,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3-Next's MoE block with a forward pass of its own.

    The forward pass is the router, one call of routing MoE for the routed
    experts, and the shared expert. With sequence_parallel it takes this
    rank's share of the tokens and returns the complete output for that share.
    Otherwise it takes all tokens and returns the complete output on every
    rank.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        *,
        sequence_parallel: bool = False,
    ) -> None:
        super().__init__(vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        self._sequence_parallel = sequence_parallel
        if sequence_parallel:
            # A TP-sharded shared expert yields one part of a sum over the
            # ranks. The ranks hold different tokens here, so there is nothing
            # to sum, and every rank holds the whole shared expert instead, as
            # in upstream vLLM.
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                disable_tp=True,
                prefix=f"{prefix}.shared_expert",
            )
            # The runner still holds the TP-sharded shared expert that the
            # replicated one replaces, and has no public way to release it.
            self.experts._shared_experts = None  # noqa: SLF001
        self.experts_start: torch.Tensor | None
        if vllm_config.parallel_config.enable_expert_parallel:
            # vLLM's expert map holds, for every expert, its slot on this rank or
            # -1. Under linear placement a rank's experts are contiguous, so the
            # expert in slot 0 is the first of this rank. It is a buffer, because
            # the ranks share one compiled program and differ only in their data.
            expert_map = self.experts.routed_experts.expert_map
            self.register_buffer(
                "experts_start",
                (expert_map == 0).to(torch.int32).argmax().to(torch.int32),
                persistent=False,
            )
            mesh = build_ep_mesh()
            if mesh.size != self.ep_size:
                raise NotImplementedError(
                    f"qwen4_exp.moe: an EP group of {self.ep_size} ranks in a job of "
                    f"{mesh.size} ranks"
                )
        else:
            self.register_buffer("experts_start", None, persistent=False)
            mesh = build_tp_mesh()
            if mesh.size != self.tp_size:
                raise NotImplementedError(
                    f"qwen4_exp.moe: a TP group of {self.tp_size} ranks in a job of "
                    f"{mesh.size} ranks"
                )
        # Built here, because the compiled forward cannot create the op.
        self._moe, self._moe_output_complete = moe_adapter.build_moe(
            mesh=mesh,
            activation=config.hidden_act,
            sequence_parallel=sequence_parallel,
            moe_plan=None,
        )

    def _unsupported(self, hidden_size: int) -> str:
        """Names what the forward below does not handle, or '' if nothing."""
        runner = self.experts
        experts = runner.routed_experts
        config = runner.moe_config
        for name, present in (
            ("upstream's sequence parallel", self.is_sequence_parallel),
            ("a misaligned shared expert", self.replicate_shared_expert),
            ("no shared expert of its own", self.shared_expert is None),
            ("a routed input transform", runner.routed_input_transform is not None),
            ("a routed output transform", runner.routed_output_transform is not None),
            ("hidden states that need padding", config.hidden_dim != hidden_size),
            ("a zero-expert router", isinstance(runner.router, ZeroExpertRouter)),
            ("a dispatch of tokens between ranks", runner.do_naive_dispatch_combine),
            ("prefill context parallel", config.pcp_size > 1),
            ("an output that the model reduces itself", config.skip_final_all_reduce),
            (
                "a scoring function other than softmax",
                experts.scoring_func != "softmax",
            ),
            ("a score correction bias", experts.e_score_correction_bias is not None),
            ("a routed scaling factor", experts.routed_scaling_factor != 1.0),
            ("a custom routing function", experts.custom_routing_function is not None),
            (
                "an expert placement other than linear",
                experts.expert_placement_strategy != "linear",
            ),
        ):
            if present:
                return name
        return ""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])  # [tokens, hidden]
        unsupported = self._unsupported(x.shape[-1])
        if unsupported:
            raise NotImplementedError(f"qwen4_exp.moe: {unsupported}")
        experts = self.experts.routed_experts

        # The router: softmax scores, the top-k experts of each token, and
        # their weights renormalized to sum to one.
        router_logits, _ = self.gate(x)
        scores = router_logits.float().softmax(dim=-1)
        topk_weights, topk_ids = torch.topk(
            scores, k=experts.moe_config.experts_per_token, dim=-1
        )
        if experts.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # This rank's experts. The weights are in the layout that the FP8
        # method gave them when they were loaded.
        out = self._moe(
            hidden_states=x,
            topk_weights=topk_weights.to(x.dtype),
            topk_ids=topk_ids,
            w1=experts.w13_weight,
            w2=experts.w2_weight,
            w1_scale=experts.w13_weight_scale_inv,
            w2_scale=experts.w2_weight_scale_inv,
            experts_start=self.experts_start,
        )

        shared = self.shared_expert(x)
        if not self._moe_output_complete:
            # Both are this rank's part of a sum over the ranks, so that one
            # all-reduce completes them together.
            return tensor_model_parallel_all_reduce(out + shared).view(orig_shape)
        # The replicated shared expert's output is complete as well. The
        # TP-sharded shared expert yields this rank's part.
        if not self._sequence_parallel:
            shared = tensor_model_parallel_all_reduce(shared)
        return (out + shared).view(orig_shape)
