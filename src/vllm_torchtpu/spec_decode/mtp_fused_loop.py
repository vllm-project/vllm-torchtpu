# SPDX-License-Identifier: Apache-2.0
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

IndexShare (GLM-5.2 / DeepSeek-V3.2 DSA drafts): draft step 0 computes the
sparse top-k and steps 1..K-1 reuse it, read from the draft's one shared
``topk_indices_buffer``. The next chunk's step-0 indexer overwrites that
buffer, so the per-step loop puts each chunk's saved rows back from the host
before every step. With ``topk_indices_buffer`` the rows come in as
``shared_topk_indices`` and the program stores them into the buffer itself
before each unrolled step (#1517). Eagle3Proposer does not use that form: the
in-graph store is a mutation of a captured buffer, and the compiled program
copies the whole buffer back on every call (s32[4096, 2048], ~68 us/step on
tpu7x). It builds the program without the buffer and restores the chunk's
rows eagerly right before the call instead; no step writes the buffer while
``skip_topk`` is set, so every unrolled step reads those rows. Like every vLLM
program this one is compiled once with its guards dropped, so its first trace
must run with ``skip_topk`` True.

Two-pass step 0 (``pass2_mtp``): the program also runs step 0's pass 2 --
the full draft layer on one row per request, over the eh_proj rows pass 1
returned -- ahead of step 0's lm-head, so pass 2 and the loop are one
dispatch instead of two. Pass 2 computes its own top-k (indexer on) and the
loop steps reuse it, so the trace switches ``skip_topk`` off for pass 2 and
back on for the loop steps; every layer reads that flag while it is traced.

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


# `shared_topk_indices` is [p, index_topk]: one saved top-k row per request of
# the loop bucket p, so its dim 0 is the same token dimension the draft marks
# dynamic on every other argument. Left static, the first trace's p would be
# baked into the store, and with the guards dropped every other bucket would
# be handed a program built for the wrong row count.
SHARED_TOPK_DYNAMIC_ARG_DIMS = {"shared_topk_indices": 0}


class _MtpFusedLoop(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        topk_indices_buffer: torch.Tensor | None = None,
        allow_fused_uv_oproj: bool = False,
        include_step0_head: bool = False,
        pass2_mtp: nn.Module | None = None,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.allow_fused_uv_oproj = allow_fused_uv_oproj
        self.include_step0_head = include_step0_head
        # TPU_SAMPLER_VOCAB_PARALLEL: set (before the first call traces) when
        # the draft's compute_logits returns this rank's logit shard; the
        # step's token is then `draft_propose_token_vp` of it, as in
        # Eagle3Proposer._draft_propose_token. None: plain argmax.
        self.vocab_parallel_argmax = None
        # IndexShare only: the draft's top-k table -- the very tensor its MLA
        # layer reads while skip_topk is set. A plain attribute, not a
        # registered buffer: the draft owns it, and this module must not
        # save, move or cast it.
        self.topk_indices_buffer = topk_indices_buffer
        # Two-pass step 0's pass-2 draft (mtp_kv_only._MtpPass2Module's
        # wrapper): run at the head of the program. Needs the step-0 head.
        if pass2_mtp is not None and not include_step0_head:
            raise ValueError("pass2_mtp needs include_step0_head")
        self.pass2_mtp = pass2_mtp

    def _set_skip_topk(self, skip: bool) -> None:
        set_skip_topk = getattr(self.mtp.model, "set_skip_topk", None)
        if set_skip_topk is not None:
            set_skip_topk(skip)

    def _install_shared_topk(self, step: int, rows: torch.Tensor) -> None:
        """Put the chunk's step-0 top-k rows at the front of the table before
        loop step `step` reads it: the in-graph twin of
        `Eagle3Proposer._mtp_restore_topk`."""
        assert self.topk_indices_buffer is not None
        self.topk_indices_buffer[: rows.shape[0]] = rows

    def _propose_token(self, last_hidden: torch.Tensor) -> torch.Tensor:
        if self.vocab_parallel_argmax is not None:
            from vllm_torchtpu.spec_decode.utils import draft_propose_token_vp

            return draft_propose_token_vp(
                self.mtp, last_hidden, self.vocab_parallel_argmax
            )
        return self.mtp.compute_logits(last_hidden).argmax(dim=-1).to(torch.int32)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        shared_topk_indices: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        """When `include_step0_head=False` (default): `input_ids` is step 0's
        token, `positions` and `seq_lens` are step 1's; returns a tuple of K-1
        `[p]` int32 draft token tensors.

        When `include_step0_head=True`: `input_ids` carries step 0's pre-lm-head
        `[p, H]` hidden state, `positions` and `seq_lens` are step 0's (each
        advanced by +1 before every unrolled loop step 1..K-1); runs step 0's
        lm-head + argmax and all K-1 loop steps in one program and returns the
        stacked `[p, K]` int32 draft token tensor directly.

        With `pass2_mtp`: `input_ids` and `hidden_states` are both pass 1's
        `[p, H]` eh_proj rows and `positions` / `seq_lens` step 0's; pass 2
        turns them into step 0's pre-lm-head hidden state and carry, then the
        program continues as with `include_step0_head=True`.
        """
        if (shared_topk_indices is None) != (self.topk_indices_buffer is None):
            raise ValueError(
                "shared_topk_indices must be passed exactly when the fused MTP "
                "loop was built with a topk_indices_buffer (IndexShare)."
            )
        include_step0 = bool(getattr(self, "include_step0_head", False))
        tokens: list[torch.Tensor] = []
        pass2_mtp = getattr(self, "pass2_mtp", None)
        if pass2_mtp is not None:
            self._set_skip_topk(False)
            out = type(pass2_mtp).forward(
                pass2_mtp,
                input_ids,
                positions,
                hidden_states,
                intermediate_tensors,
                inputs_embeds,
                spec_step_idx=0,
            )
            self._set_skip_topk(True)
            input_ids, hidden_states = _unwrap(out)
        if include_step0:
            input_ids = self._propose_token(input_ids).clone()
            tokens.append(input_ids)
        for i in range(self.num_steps):
            if include_step0 or i > 0:
                positions = positions + 1
                seq_lens.add_(1)
            if shared_topk_indices is not None:
                self._install_shared_topk(i + 1, shared_topk_indices)
            out = type(self.mtp).forward(
                self.mtp,
                input_ids,
                positions,
                hidden_states,
                intermediate_tensors,
                inputs_embeds,
                spec_step_idx=i + 1,
            )
            last_hidden, hidden_states = _unwrap(out)
            input_ids = self._propose_token(last_hidden).clone()
            tokens.append(input_ids)
        if include_step0:
            return torch.stack(tokens, dim=1)
        return tuple(tokens)


def _unwrap(out: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """(last_hidden, hidden) of a draft forward: the same normalisation as
    EagleProposer._unwrap_model_out."""
    if isinstance(out, (list, tuple)) and len(out) == 1:
        out = out[0]
    if isinstance(out, (list, tuple)):
        last_hidden, hidden_states = out
        return last_hidden, hidden_states
    return out, out


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    topk_indices_buffer: torch.Tensor | None = None,
    allow_fused_uv_oproj: bool = False,
    include_step0_head: bool = False,
    pass2_mtp: nn.Module | None = None,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way. With `topk_indices_buffer` (IndexShare) the
    program also takes the chunk's top-k rows, dynamic on the same dim."""
    dims = dict(dynamic_arg_dims)
    if topk_indices_buffer is not None:
        dims.update(SHARED_TOPK_DYNAMIC_ARG_DIMS)
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MtpFusedLoop", (_MtpFusedLoop,), {})
    )
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        topk_indices_buffer=topk_indices_buffer,
        allow_fused_uv_oproj=allow_fused_uv_oproj,
        include_step0_head=include_step0_head,
        pass2_mtp=pass2_mtp,
    )
