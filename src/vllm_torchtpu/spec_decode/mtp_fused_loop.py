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


class MtpDraftModel(Protocol):
    """What the loop calls on the MTP draft. The draft is an nn.Module, but
    nn.Module types its attributes as Tensor | Module, so name the calls."""

    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...


def _draft_step_top_tokens(
    mtp: MtpDraftModel,
    last_hidden: torch.Tensor,
    spec_step_idx: int,
    *,
    draft_replicated: bool = False,
) -> torch.Tensor:
    from vllm_torchtpu.spec_decode import draft_lm_head

    top = draft_lm_head.draft_top_tokens(
        mtp,  # type: ignore[arg-type]
        last_hidden,
        spec_step_idx=spec_step_idx,
        draft_replicated=draft_replicated,
    )
    if top is not None:
        return top
    return mtp.compute_logits(last_hidden).argmax(dim=-1).to(torch.int32)


class _MtpFusedLoop(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        fuse_step0_head: bool = False,
        draft_replicated: bool = False,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.fuse_step0_head = fuse_step0_head
        self.draft_replicated = draft_replicated

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run MTP loop steps in one compiled program.

        - When ``fuse_step0_head`` is False (default): ``input_ids`` is step
          0's ``[p]`` token ids, ``positions`` and ``seq_lens`` are step 1's,
          and returns the K-1 draft tokens as a tuple of ``[p]`` int32 tensors.
        - When ``fuse_step0_head`` is True: ``input_ids`` carries step 0's
          gathered ``[p, hidden]`` last hidden states, ``positions`` is step
          0's gathered positions (incremented in-graph for steps 1..K-1), and
          ``seq_lens`` is step 1's (incremented in-place for steps 2..K-1).
          Computes step 0's draft head + all K-1 loop steps and returns the
          stacked ``[p, K]`` int32 draft tokens in one dispatch.
        """
        tokens: list[torch.Tensor] = []
        if self.fuse_step0_head:
            cur_ids = _draft_step_top_tokens(
                self.mtp,
                input_ids,
                spec_step_idx=0,
                draft_replicated=self.draft_replicated,
            )
            tokens.append(cur_ids)
        else:
            cur_ids = input_ids
        for i in range(self.num_steps):
            if self.fuse_step0_head or i > 0:
                positions = positions + 1
            if i > 0:
                seq_lens.add_(1)
            out = type(self.mtp).forward(
                self.mtp,
                cur_ids,
                positions,
                hidden_states,
                intermediate_tensors,
                inputs_embeds,
                spec_step_idx=i + 1,
            )
            # Same normalisation as EagleProposer._unwrap_model_out.
            if isinstance(out, (list, tuple)) and len(out) == 1:
                out = out[0]
            if isinstance(out, (list, tuple)):
                last_hidden, hidden_states = out
            else:
                last_hidden = hidden_states = out
            cur_ids = _draft_step_top_tokens(
                self.mtp,
                last_hidden,
                spec_step_idx=i + 1,
                draft_replicated=self.draft_replicated,
            )
            tokens.append(cur_ids)
        if self.fuse_step0_head:
            return torch.stack(tokens, dim=1)
        return tuple(tokens)


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    fuse_step0_head: bool = False,
    draft_replicated: bool = False,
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
        fuse_step0_head=fuse_step0_head,
        draft_replicated=draft_replicated,
    )
