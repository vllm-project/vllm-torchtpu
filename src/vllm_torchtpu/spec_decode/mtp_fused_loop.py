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

import inspect
from typing import Any, Protocol

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.sequence import IntermediateTensors


def draft_shard_argmax_usable(model: Any) -> bool:
    """True when `model`'s greedy draft argmax can run per TP vocab shard and
    all-gather only `[rows, 2]` float32 `(max_val, local_arg)` instead of the
    full `[rows, vocab]` logits.

    Requires an unpadded, contiguous, rank-ordered TP vocab split
    (`num_embeddings_per_partition * tp_size == org_vocab_size`) so the graph
    is completely rank-symmetric (no `tp_rank` constant baked into a shared
    XLA compile cache) and bit-identical to `compute_logits(h).argmax(-1)`.
    """
    lp = getattr(model, "logits_processor", None)
    head = getattr(model, "lm_head", None)
    if not (isinstance(lp, LogitsProcessor) and isinstance(head, VocabParallelEmbedding)):
        return False
    if getattr(model, "masked_embedding", None) is not None:
        return False
    if getattr(model, "_suppress_idx", None) is not None or getattr(
        model, "_suppress_token_ids", None
    ):
        return False
    if getattr(head, "_tpu_dp_vocab", False):
        return False
    if head.tp_size <= 1 or head.tp_size != get_tensor_model_parallel_world_size():
        return False
    if lp.logits_as_input or not lp.use_all_gather:
        return False
    shard_indices = getattr(head, "shard_indices", None)
    if shard_indices is None or shard_indices.num_added_elements_padded != 0:
        return False
    shard = getattr(head, "num_embeddings_per_partition", 0)
    return bool(shard > 0 and shard < (1 << 24) and shard * head.tp_size == lp.org_vocab_size)


def greedy_draft_token(
    model: Any, hidden: torch.Tensor, *, use_shard_argmax: bool = False
) -> torch.Tensor:
    """Return int32 `[rows]` greedy token IDs matching `compute_logits(hidden).argmax(-1)`."""
    if not use_shard_argmax:
        return model.compute_logits(hidden).argmax(dim=-1).to(torch.int32)
    lp, head = model.logits_processor, model.lm_head
    local = lp._get_logits(hidden, head, None, skip_gather=True)
    if lp.soft_cap is not None:
        local = torch.tanh(local / lp.soft_cap) * lp.soft_cap
    if lp.scale != 1.0:
        local = local * lp.scale
    shard = local.shape[-1]
    arg = local.argmax(dim=-1, keepdim=True)
    val = torch.gather(local, -1, arg).float()
    cand = torch.cat([val, arg.float()], dim=-1)
    gathered = tensor_model_parallel_all_gather(cand, dim=-1)
    vals = gathered[..., 0::2]
    ids = gathered[..., 1::2]
    best = vals.argmax(dim=-1, keepdim=True)
    return best.squeeze(-1).to(torch.int32) * shard + torch.gather(
        ids, -1, best
    ).squeeze(-1).to(torch.int32)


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
        advance_positions: bool = True,
        start_step_idx: int = 1,
        stack_output: bool = False,
        use_shard_argmax: bool = False,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.advance_positions = advance_positions
        self.start_step_idx = start_step_idx
        self.stack_output = stack_output
        self.use_shard_argmax = use_shard_argmax

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        """`positions` and `seq_lens` are the first step's (`start_step_idx`).
        Returns either a tuple of `num_steps` `[p]` int32 tensors or, when
        `stack_output=True`, one `[p, num_steps]` int32 tensor."""
        tokens = []
        for i in range(self.num_steps):
            if i > 0 and self.advance_positions:
                positions = positions + 1
                seq_lens.add_(1)
            step_idx = self.start_step_idx + i
            if intermediate_tensors is None and inputs_embeds is None:
                out = type(self.mtp).forward(
                    self.mtp,
                    input_ids=input_ids,
                    positions=positions,
                    hidden_states=hidden_states,
                    spec_step_idx=step_idx,
                )
            else:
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
            input_ids = greedy_draft_token(
                self.mtp, last_hidden, use_shard_argmax=self.use_shard_argmax
            )
            tokens.append(input_ids)
        if self.stack_output:
            return torch.stack(tokens, dim=1)
        return tuple(tokens)


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    advance_positions: bool = True,
    start_step_idx: int = 1,
    stack_output: bool = False,
    use_shard_argmax: bool = False,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way."""
    loop_args = inspect.signature(_MtpFusedLoop.forward).parameters
    dims = {k: v for k, v in dict(dynamic_arg_dims).items() if k in loop_args}
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MtpFusedLoop", (_MtpFusedLoop,), {})
    )
    with set_current_vllm_config(vllm_config):
        return cls(
            vllm_config=vllm_config,
            prefix=prefix,
            mtp=mtp,
            num_steps=num_steps,
            advance_positions=advance_positions,
            start_step_idx=start_step_idx,
            stack_output=stack_output,
            use_shard_argmax=use_shard_argmax,
        )
