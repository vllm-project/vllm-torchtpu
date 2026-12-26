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
"""An MTP draft's steps after its first forward as one compiled program.

Each loop step used to be two host dispatches -- the draft forward and the
lm-head + argmax -- plus a metadata build, so K=3 paid for five programs
(step 0's lm-head and two per loop step) between step 0's forward and the
verify, each with its own launch gap on the device. The steps differ only in
values the device can derive itself: positions and attention seq_lens advance
by one, and the input ids are the previous step's argmax. This program takes
step 0's last hidden state, computes its token, unrolls the loop steps and
advances both on device, so the host builds step 1's metadata once and
dispatches once.

seq_lens reaches the attention kernel through the forward context, not as an
argument, so the program is handed the tensor the step-1 metadata holds, writes
step 1's values into it (base + 1 - rejected) and bumps it in place between
steps; the traced attention then reads the written value. The caller must pass
a tensor built for this call alone.

This lives outside eagle3.py because that module uses postponed annotations,
which ``support_torch_compile`` cannot read.
"""

import copy
import inspect
from typing import Any, Protocol

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.runner import greedy_top_tokens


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
        argmax_owner: nn.Module | None,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        # The draft's own head owner (or the draft itself), whose
        # vocab-parallel argmax picks the tokens; None to argmax the logits.
        self.argmax_owner = argmax_owner

    def _greedy_token(self, last_hidden: torch.Tensor) -> torch.Tensor:
        """The draft token of each row, as `Eagle3Proposer._draft_propose_token`
        picks it."""
        if self.argmax_owner is not None:
            tokens = greedy_top_tokens.top_tokens(self.argmax_owner, last_hidden)
            tokens = tokens.view(-1)
        else:
            tokens = self.mtp.compute_logits(last_hidden).argmax(dim=-1)
        return tokens.to(torch.int32)

    def forward(
        self,
        last_hidden: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        base_seq_lens: torch.Tensor,
        num_rejected: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`last_hidden`, `positions` and `hidden_states` are step 0's
        per-request carries; `seq_lens` is the step-1 metadata's buffer, which
        takes base_seq_lens + 1 - num_rejected. Returns the draft tokens of
        steps 0..K-1, [p, K] int32."""
        input_ids = self._greedy_token(last_hidden)
        tokens = [input_ids]
        seq_lens.copy_(base_seq_lens + 1 - num_rejected)
        for i in range(self.num_steps):
            positions = positions + 1
            if i > 0:
                seq_lens.add_(1)
            out = type(self.mtp).forward(
                self.mtp,
                input_ids,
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
            input_ids = self._greedy_token(last_hidden)
            tokens.append(input_ids)
        return torch.stack(tokens, dim=1)


def loop_compile_config(vllm_config: VllmConfig, sizes: list[int]) -> VllmConfig:
    """`vllm_config` compiling only at `sizes` (the loop's buckets: one row per
    request), so the program is never built at a prefill-sized bucket it
    cannot be called with."""
    compilation_config = copy.copy(vllm_config.compilation_config)
    compilation_config.compile_sizes = list(sizes)
    # No open range past them either: vLLM appends max_num_batched_tokens to
    # the range endpoints otherwise.
    compilation_config.compile_ranges_endpoints = []
    # Its own dict: the draft's backend adds its pre-grad pass to the shared
    # one when it compiles, and a fresh backend asserts the pass absent.
    compilation_config.inductor_compile_config = {
        k: v
        for k, v in dict(compilation_config.inductor_compile_config or {}).items()
        if k != "pre_grad_custom_pass"
    }
    config = copy.copy(vllm_config)
    object.__setattr__(config, "compilation_config", compilation_config)
    return config


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    argmax_owner: nn.Module | None,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way; `last_hidden` takes the hidden state's."""
    loop_args = inspect.signature(_MtpFusedLoop.forward).parameters
    dims = {k: v for k, v in dict(dynamic_arg_dims).items() if k in loop_args}
    dims["last_hidden"] = dynamic_arg_dims["hidden_states"]
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MtpFusedLoop", (_MtpFusedLoop,), {})
    )
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        argmax_owner=argmax_owner,
    )
