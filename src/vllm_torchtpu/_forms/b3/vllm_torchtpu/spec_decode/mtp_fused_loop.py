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

This lives outside eagle3.py because that module uses postponed annotations,
which ``support_torch_compile`` cannot read.
"""

import inspect
import os
from typing import Any, Protocol, cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.runner import greedy_top_tokens
from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count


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
        top_tokens: bool = False,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        # VLLM_TPU_DRAFT_TOP_TOKENS: each step's token is the vocabulary-parallel
        # argmax of the MTP module's own LM head.
        self.top_tokens = top_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """`positions` and `seq_lens` are step 1's. Returns the K-1 draft
        tokens, one [p] int32 tensor per step."""
        tokens = []
        for i in range(self.num_steps):
            if i > 0:
                positions = positions + 1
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
            if self.top_tokens:
                input_ids = greedy_top_tokens.top_token_ids(
                    cast(nn.Module, self.mtp), last_hidden
                )
            else:
                input_ids = (
                    self.mtp.compute_logits(last_hidden).argmax(dim=-1).to(torch.int32)
                )
            tokens.append(input_ids)
        return tuple(tokens)


class _MtpCheckFusedLoop(_MtpFusedLoop):
    """The VLLM_TPU_MTP_DRAFT_CHECK reference copy. Its own ``forward``
    gives it its own AOT artifact key (the forward's qualified name)."""

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        return super().forward(
            input_ids,
            positions,
            hidden_states,
            seq_lens,
            intermediate_tensors,
            inputs_embeds,
        )


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    top_tokens: bool = False,
    reference: bool = False,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way."""
    # Keep only the draft dims the loop's forward takes: a draft-only
    # argument (e.g. Qwen4ExpMTP's `draft_rows`) makes support_torch_compile
    # reject the loop, which then silently falls back to per-step dispatch.
    loop_args = inspect.signature(_MtpFusedLoop.forward).parameters
    dims = {k: v for k, v in dict(dynamic_arg_dims).items() if k in loop_args}
    base = _MtpCheckFusedLoop if reference else _MtpFusedLoop
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MtpFusedLoop", (base,), {})
    )
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        top_tokens=top_tokens,
    )


# q38 VLLM_TPU_FUSED_DRAFT_ALL_STEPS (SHAGARW-5, 2026-12-01): port of Shubham Agarwal's za16
# key (shagarw/q38f-1130-clean 72da09ed87, spec_decode/mtp_fused_loop.py _MtpFusedAllSteps;
# credited). Draft step 0 (row-selected), its greedy token, the functional step-1 metadata
# transition and loop steps 1..K-1 as ONE compiled program: one host dispatch per propose
# instead of the step-0 program, the carry gathers, the token-0 program and the fused loop.
# The math is the stock path's: the same draft forward per step and the same greedy token
# (the vocabulary-parallel top token under VLLM_TPU_DRAFT_TOP_TOKENS, else the draft lm-head
# argmax); draft FLOPs are unchanged. Unregistered key, default off: unset, nothing here is
# built or called and every stock program is as before.
FUSED_DRAFT_ALL_STEPS_ENV = "VLLM_TPU_FUSED_DRAFT_ALL_STEPS"


def fused_draft_all_steps_requested() -> bool:
    """Whether VLLM_TPU_FUSED_DRAFT_ALL_STEPS is set (any value but '' or '0')."""
    return os.environ.get(FUSED_DRAFT_ALL_STEPS_ENV, "").strip() not in ("", "0")


class _MtpFusedAllSteps(nn.Module):
    """An MTP draft's step 0 (at ``draft_rows``) + its token + loop steps 1..K-1
    as one compiled program. The forward context holds step 0's metadata; the
    loop steps take their own ``query_start_loc`` (the loop's, one query per
    request) and ``seq_lens`` (step 0's + 1 - rejected, then + 1 per step, as
    ``_loop_step_attn_inputs`` builds them) as explicit arguments
    (``Qwen4ExpMTP.supports_explicit_step_metadata``), so step 0's metadata is
    never mutated. Block tables (and the pooled QSA ring slots) are per request
    and read from the context by every step, as in the stock loop. Each row
    kind defines its own ``forward`` so vLLM's AOT cache keys them apart."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        tokens_per_request: int = 0,
        top_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.tokens_per_request = tokens_per_request
        self.top_tokens = top_tokens

    def _propose_token(self, last_hidden: torch.Tensor) -> torch.Tensor:
        # _MtpFusedLoop.forward's token; Eagle3Proposer._draft_propose_token (step 0's
        # stock token) is the same op whenever this program is built (no draft->target
        # id map; the head owner is the draft itself or absent).
        if self.top_tokens:
            return greedy_top_tokens.top_token_ids(cast(nn.Module, self.mtp), last_hidden)
        return self.mtp.compute_logits(last_hidden).argmax(dim=-1).to(torch.int32)

    @staticmethod
    def _unwrap(out: Any) -> tuple[torch.Tensor, torch.Tensor]:
        # Same normalisation as EagleProposer._unwrap_model_out.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        if isinstance(out, (list, tuple)):
            return out[0], out[1]
        return out, out

    def _run_all_steps(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        rows: torch.Tensor,
        step0_seq_lens: torch.Tensor,
        num_rejected: torch.Tensor,
        loop_qsl: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        # Step 0: writes the draft caches for all T tokens and evaluates the layer at
        # the R selected rows (MtpStep0RowsModel._step0's call).
        out0 = type(self.mtp).forward(
            self.mtp, input_ids, positions, hidden_states, None, None, 0, rows
        )
        last_hidden, loop_hidden = self._unwrap(out0)
        tok = self._propose_token(last_hidden)
        tokens = [tok]
        # The R rows' position carry (Eagle3Proposer._draft_gather_positions; 1-D [T]
        # or mrope [3, T]); -1 rows are padding and gather row 0, as the stock clamp.
        loop_positions = torch.index_select(positions, positions.ndim - 1, rows.clamp_min(0))
        cur_seq_lens = step0_seq_lens + 1 - num_rejected
        for step_idx in range(1, self.num_steps):
            loop_positions = loop_positions + 1
            if step_idx > 1:
                cur_seq_lens = cur_seq_lens + 1
            out = type(self.mtp).forward(
                self.mtp,
                tok,
                loop_positions,
                loop_hidden,
                None,
                None,
                spec_step_idx=step_idx,
                draft_rows=None,
                query_start_loc=loop_qsl,
                seq_lens=cur_seq_lens,
            )
            last_hidden, loop_hidden = self._unwrap(out)
            tok = self._propose_token(last_hidden)
            tokens.append(tok)
        return (torch.stack(tokens, dim=1),)


class _MtpFusedAllStepsDecodeRows(_MtpFusedAllSteps):
    """``draft_rows`` is token-length (dynamic dim 0); every step evaluates its
    first ``decode_rows_count(T, tokens_per_request)`` rows."""

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        draft_rows: torch.Tensor,
        step0_seq_lens: torch.Tensor,
        num_rejected: torch.Tensor,
        loop_qsl: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        rows = draft_rows[: decode_rows_count(draft_rows.shape[0], self.tokens_per_request)]
        return self._run_all_steps(
            input_ids, positions, hidden_states, rows, step0_seq_lens, num_rejected, loop_qsl
        )


class _MtpFusedAllStepsCapacityRows(_MtpFusedAllSteps):
    """``draft_rows`` at the static request capacity; every step evaluates all
    of its rows."""

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        draft_rows: torch.Tensor,
        step0_seq_lens: torch.Tensor,
        num_rejected: torch.Tensor,
        loop_qsl: torch.Tensor,
    ) -> tuple[torch.Tensor]:
        return self._run_all_steps(
            input_ids, positions, hidden_states, draft_rows, step0_seq_lens, num_rejected, loop_qsl
        )


def build_mtp_fused_all_steps(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    tokens_per_request: int = 0,
    top_tokens: bool = False,
) -> nn.Module:
    """Compile ``_MtpFusedAllStepsDecodeRows`` (``tokens_per_request`` > 0) or
    ``_MtpFusedAllStepsCapacityRows`` with the draft's own token dynamic dims,
    plus ``draft_rows`` dim 0 when it is token-length (as
    mtp_loop_model.build_mtp_step0_rows_model)."""
    base: type[_MtpFusedAllSteps] = (
        _MtpFusedAllStepsDecodeRows if tokens_per_request > 0 else _MtpFusedAllStepsCapacityRows
    )
    fwd_args = inspect.signature(base.forward).parameters
    dims = {
        k: v
        for k, v in dict(dynamic_arg_dims).items()
        if k in ("input_ids", "positions", "hidden_states") and k in fwd_args
    }
    if tokens_per_request > 0:
        dims["draft_rows"] = 0
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type(base.__name__.lstrip("_"), (base,), {})
    )
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        tokens_per_request=tokens_per_request,
        top_tokens=top_tokens,
    )
