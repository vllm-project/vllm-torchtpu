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

- Folds step 0's lm-head + vocab-parallel argmax into the fused loop.
- Computes step 1's ``seq_lens = base_seq_lens + 1 - num_rejected`` in-graph
  into a reused buffer, then advances ``seq_lens`` and ``positions`` on device.
- Returns ``[p, K]`` int32 draft tokens directly.
- Provides ``loop_compile_config`` to restrict compile sizes to loop buckets.

This lives outside eagle3.py because that module uses postponed annotations,
which ``support_torch_compile`` cannot read.
"""

import copy
import inspect
from typing import Any, Protocol

import torch
from torch import _check as torch_check
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.layers.adapter.sample.distributed_sampling import greedy_tokens


class MtpDraftModel(Protocol):
    """What the loop calls on the MTP draft."""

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
        greedy_owner: nn.Module | None,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        # Tuple keeps nn.Module from registering the owner twice when it is
        # `mtp` or one of its submodules.
        self._greedy_owner: tuple[nn.Module | None] = (greedy_owner,)

    def _greedy_token(self, last_hidden: torch.Tensor) -> torch.Tensor:
        (greedy_owner,) = self._greedy_owner
        if greedy_owner is not None:
            tokens = greedy_tokens(greedy_owner, last_hidden).view(-1)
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
        """``last_hidden``, ``positions`` and ``hidden_states`` are step 0's
        per-request carries; ``seq_lens`` is step 1's buffer written in-graph
        with ``base_seq_lens + 1 - num_rejected``. Returns ``[p, K]`` int32."""
        # Equate all token-count symbols before any branch runs so every trace
        # resolves them to the same root ShapeEnv source for shape_variants
        # bucket hand-over.
        num_tokens = positions.shape[-1]
        torch_check(
            last_hidden.shape[0] == num_tokens,
            lambda: "MTP last_hidden and positions token counts must match",
        )
        torch_check(
            hidden_states.shape[0] == num_tokens,
            lambda: "MTP hidden_states and positions token counts must match",
        )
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
    """``vllm_config`` compiling only at ``sizes`` (the loop's buckets: one row
    per request), so the program is never built at a prefill-sized bucket."""
    compilation_config = copy.copy(vllm_config.compilation_config)
    compilation_config.compile_sizes = list(sizes)
    compilation_config.compile_ranges_endpoints = []
    # Own dict: draft's backend inserts pre_grad_custom_pass into its copy,
    # and a fresh backend asserts that pass is absent.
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
    greedy_owner: nn.Module | None,
    dynamic_arg_dims: dict,
) -> nn.Module:
    """Compile ``_MtpFusedLoop`` with the draft's dynamic dims; ``last_hidden``
    inherits ``hidden_states``'s dynamic dim."""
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
        greedy_owner=greedy_owner,
    )
