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
"""An MTP draft's loop steps 1..K-1 as one compiled program.

Each loop step used to be two host dispatches -- the draft forward and the
lm-head + argmax -- plus a metadata build, so K=3 paid for four programs and
two builds between step 0 and the verify. The steps differ only in values the
device can derive itself: positions and attention seq_lens advance by one, and
the input ids are the previous step's argmax. This program unrolls the steps
and advances both on device, so the host builds step 1's metadata once and
dispatches once.

seq_lens reaches the attention kernel through the forward context, not as an
argument, so the program is handed the same tensor the step-1 metadata holds
and bumps it in place between steps; the traced attention then reads the
bumped value. The caller must pass a tensor built for this call alone.

This lives outside eagle3.py because that module uses postponed annotations,
which ``support_torch_compile`` cannot read.
"""

from typing import Any, Protocol

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.runner import greedy_top_tokens
from vllm_torchtpu.spec_decode.mtp_kv_fill import mtp_tip_step0_forward


class MtpDraftModel(Protocol):
    """What the loop calls on the MTP draft. The draft is an nn.Module, but
    nn.Module types its attributes as Tensor | Module, so name the calls."""

    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...


class _MtpFusedLoop(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        greedy_head_owner: Any = None,
        fp8_lm_head: Any = None,
        include_step0_tip: bool = False,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.include_step0_tip = include_step0_tip
        # Keep head references in a tuple so nn.Module.__setattr__ does not
        # re-register target_model / fp8_lm_head as child submodules.
        self._greedy_head_refs = (greedy_head_owner, fp8_lm_head)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Run `num_steps` fused MTP decode steps.

        When `include_step0_tip` is False, `positions` and `seq_lens` start at
        step 1 and this returns the K-1 draft tokens. When `include_step0_tip` is
        True, `positions` and `seq_lens` start at step 0 (`base - num_rejected`),
        `hidden_states` holds the precomputed `h_fc` tip carries, step 0 runs
        tip-only (`skip_kv_update=True`), and this returns all K draft tokens.
        """
        greedy_head_owner, fp8_lm_head = self._greedy_head_refs
        tokens = []
        for i in range(self.num_steps):
            if i == 0 and self.include_step0_tip:
                out = mtp_tip_step0_forward(self.mtp, positions, hidden_states)
            else:
                if i > 0:
                    positions = positions + 1
                    seq_lens.add_(1)
                step_idx = i if self.include_step0_tip else i + 1
                out = type(self.mtp).forward(
                    self.mtp,
                    input_ids,
                    positions,
                    hidden_states,
                    intermediate_tensors,
                    inputs_embeds,
                    spec_step_idx=step_idx,
                )
            # Same normalisation as EagleProposer._unwrap_model_out.
            if isinstance(out, (list, tuple)) and len(out) == 1:
                out = out[0]
            if isinstance(out, (list, tuple)):
                last_hidden, hidden_states = out
            else:
                last_hidden = hidden_states = out
            if fp8_lm_head is not None:
                input_ids = (
                    greedy_head_owner.logits_processor.get_top_tokens(
                        fp8_lm_head, last_hidden
                    )
                    .view(-1)
                    .to(torch.int32)
                )
            elif greedy_head_owner is not None:
                input_ids = (
                    greedy_top_tokens.top_tokens(greedy_head_owner, last_hidden)
                    .view(-1)
                    .to(torch.int32)
                )
            else:
                input_ids = (
                    self.mtp.compute_logits(last_hidden).argmax(dim=-1).to(torch.int32)
                )
            tokens.append(input_ids)
        return tuple(tokens)


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    greedy_head_owner: Any = None,
    fp8_lm_head: Any = None,
    include_step0_tip: bool = False,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way."""
    cls = support_torch_compile(dynamic_arg_dims=dict(dynamic_arg_dims))(
        type("MtpFusedLoop", (_MtpFusedLoop,), {})
    )
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        greedy_head_owner=greedy_head_owner,
        fp8_lm_head=fp8_lm_head,
        include_step0_tip=include_step0_tip,
    )
