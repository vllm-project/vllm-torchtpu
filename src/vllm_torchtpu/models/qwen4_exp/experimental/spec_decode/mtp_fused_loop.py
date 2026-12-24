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

# Provenance: copied from src/vllm_torchtpu/spec_decode/mtp_fused_loop.py at
# 5e8bbc8ff07b16beb8b08920ebe5a5a29a294d65.
#   Owned by models/qwen4_exp from this copy on.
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
from vllm.sequence import IntermediateTensors

from .shard_argmax import greedy_draft_token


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
        use_mk: bool = False,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.use_mk = use_mk

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """`positions` are step 0's (each step advances them, step 1 too, so
        the caller launches no eager add) and `seq_lens` step 1's. Returns the
        K-1 draft tokens, one [p] int32 tensor per step."""
        tokens = []
        # VLLM_TPU_MK_DRAFT: each step is one kernel call returning the carry and the
        # greedy token (attached before the first trace, so a static choice here).
        # The MK choice is a construction-time attribute, never a branch on the token
        # count: vLLM traces one graph for every compile range, so a shape branch would
        # freeze at the first traced bucket (za9g ShapeSpecializationError). The MK
        # variant is a separate program compiled only at the kernel's rows
        # (`mk_draft_compile_config`); the caller picks it per step in Python.
        mk_step = getattr(self.mtp, "mk_draft_step", None) if self.use_mk else None
        # VLLM_TPU_MEGAKERNEL=...,mtpgreedy=1: the tail kernel also returns the greedy
        # token (attached by the driver before the first trace).
        has_greedy = getattr(self.mtp, "has_mk_tail_greedy", None)
        greedy_step = (
            self.mtp.mk_tail_greedy_step  # type: ignore[attr-defined]
            if mk_step is None and has_greedy is not None and has_greedy()
            else None
        )
        for i in range(self.num_steps):
            positions = positions + 1
            if i > 0:
                seq_lens.add_(1)
            if mk_step is not None:
                hidden_states, input_ids = mk_step(
                    input_ids, positions, hidden_states, 1
                )
                tokens.append(input_ids)
                continue
            if greedy_step is not None:
                hidden_states, input_ids = greedy_step(
                    input_ids, positions, hidden_states, i + 1
                )
                tokens.append(input_ids)
                continue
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
            input_ids = greedy_draft_token(self.mtp, last_hidden)
            tokens.append(input_ids)
        return tuple(tokens)


def mk_draft_rows_ok(inner: Any, rows: int, rows_per_request: int) -> bool:
    """VLLM_TPU_MK_DRAFT: the draft kernel takes this traced row count (`max_rows` of
    the attached MkDraft per T); larger compile ranges use the stock draft step."""
    mk = getattr(inner, "mk_draft", None)
    if mk is None:
        return False
    cap = getattr(mk, "max_rows", {}).get(rows_per_request, 0)
    return 0 < rows <= cap


def mk_draft_compile_config(vllm_config: VllmConfig, inner: Any, rows_per_request: int):
    """`(config, sizes)`: the draft config with compile sizes cut to the draft
    kernel's rows (`MkDraft.max_rows`), so the MK draft programs are never built at a
    prefill-sized range (VMEM: 1872 MiB at 8192 rows). Empty sizes:
    no MK program."""
    import copy

    cap = getattr(getattr(inner, "mk_draft", None), "max_rows", {}).get(
        rows_per_request, 0
    )
    sizes = [
        s for s in (vllm_config.compilation_config.compile_sizes or []) if 0 < s <= cap
    ]
    cfg = copy.copy(vllm_config)
    cc = copy.copy(vllm_config.compilation_config)
    cc.compile_sizes = list(sizes)
    # No open range either: vLLM appends max_num_batched_tokens to the range
    # endpoints, and an MK program must never be traced past the kernel's rows.
    cc.compile_ranges_endpoints = []
    # Built after the stock draft programs compiled: by then the shared inductor config
    # carries the backend's pre-grad pass, which a fresh backend asserts absent
    # (vllm backends.configure_post_pass). Give the MK programs their
    # own copy without it.
    cc.inductor_compile_config = {
        k: v
        for k, v in dict(cc.inductor_compile_config or {}).items()
        if k != "pre_grad_custom_pass"
    }
    object.__setattr__(cfg, "compilation_config", cc)
    return cfg, sizes


def build_mtp_fused_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    use_mk: bool = False,
) -> nn.Module:
    """Compile `_MtpFusedLoop` with the draft's own dynamic dims (Qwen3.5's
    MTP marks positions -1, DeepSeek's 0), so both programs specialise the
    token dimension the same way."""
    # Keep only the draft dims the loop's forward takes: a draft-only
    # argument (e.g. Qwen4ExpMTP's `draft_rows`) makes support_torch_compile
    # reject the loop, which then silently falls back to per-step dispatch.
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
            use_mk=use_mk,
        )


class _MkDraftStep0(nn.Module):
    """VLLM_TPU_MK_DRAFT: draft step 0 as one kernel call over the verify rows (4 per
    request) plus the per-request carry: `(hidden carry [p], token 0 [p] int32,
    positions carry [p])` at the last accepted row of each request (`rows`). Replaces
    the draft forward, `_draft_rows_carry_and_token`'s position gather and its
    lm-head + argmax. Only for uniform verify steps (the whole-step's), where every
    request has the same 4 rows."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        rows_per_request: int,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp
        self.rows_per_request = rows_per_request

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        draft_rows: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        carry, tokens = self.mtp.mk_draft_step(  # type: ignore[attr-defined]
            input_ids, positions, hidden_states, self.rows_per_request
        )
        rows = draft_rows.clamp_min(0)
        return (
            torch.index_select(carry, 0, rows),
            torch.index_select(tokens, 0, rows),
            torch.index_select(positions, positions.ndim - 1, rows),
        )


def build_mk_draft_step0(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    rows_per_request: int,
    dynamic_arg_dims: dict,
) -> nn.Module:
    """Compile `_MkDraftStep0` with the draft's own dynamic dims (as the fused loop)."""
    step_args = inspect.signature(_MkDraftStep0.forward).parameters
    dims = {k: v for k, v in dict(dynamic_arg_dims).items() if k in step_args}
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MkDraftStep0", (_MkDraftStep0,), {})
    )
    # The compile wrapper builds its backend from the *current* config, not the
    # vllm_config argument: pin it here so the caller's context cannot widen the
    # compile sizes.
    with set_current_vllm_config(vllm_config):
        return cls(
            vllm_config=vllm_config,
            prefix=prefix,
            mtp=mtp,
            rows_per_request=rows_per_request,
        )


class _MkDraftStep0Loop(_MtpFusedLoop):
    """VLLM_TPU_MK_DRAFT_FUSED_LOOP: MK draft step 0 (`_MkDraftStep0`) and the stock
    loop steps 1..K-1 (`_MtpFusedLoop`) as one program, so the host launches one
    compiled call per decode step for the whole draft instead of two.

    The forward context holds the loop's (step 1's) metadata; step 0's kernel takes
    its own query starts and seq_lens as arguments (the block tables are the same).
    The loop runs at `draft_rows`' width (the request capacity): rows past the
    chunk's requests are padding, as in `_MtpFusedLoop`. Returns the K draft tokens,
    one [width] int32 tensor per step, token 0 first."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        rows_per_request: int,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, mtp=mtp, num_steps=num_steps
        )
        self.rows_per_request = rows_per_request

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        draft_rows: torch.Tensor,
        step0_starts: torch.Tensor,
        step0_seq_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        carry, tokens = self.mtp.mk_draft_step(  # type: ignore[attr-defined]
            input_ids,
            positions,
            hidden_states,
            self.rows_per_request,
            starts=step0_starts,
            seq_lens=step0_seq_lens,
        )
        rows = draft_rows.clamp_min(0)
        token0 = torch.index_select(tokens, 0, rows)
        loop = _MtpFusedLoop.forward(
            self,
            token0,
            torch.index_select(positions, positions.ndim - 1, rows),
            torch.index_select(carry, 0, rows),
            seq_lens,
        )
        return (token0, *loop)


def build_mk_draft_step0_loop(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    rows_per_request: int,
    dynamic_arg_dims: dict,
) -> nn.Module:
    """Compile `_MkDraftStep0Loop` as `build_mk_draft_step0` compiles step 0: the
    draft's own dynamic dims, and the backend pinned to `vllm_config` (the MK
    step-0 compile sizes)."""
    args = inspect.signature(_MkDraftStep0Loop.forward).parameters
    dims = {k: v for k, v in dict(dynamic_arg_dims).items() if k in args}
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MkDraftStep0Loop", (_MkDraftStep0Loop,), {})
    )
    with set_current_vllm_config(vllm_config):
        return cls(
            vllm_config=vllm_config,
            prefix=prefix,
            mtp=mtp,
            num_steps=num_steps,
            rows_per_request=rows_per_request,
        )


class _MtpFusedAllSteps(nn.Module):
    """VLLM_TPU_FUSED_DRAFT_ALL_STEPS: MTP draft step 0 (row-selected) + its
    greedy token + loop steps 1..K-1 as one compiled program.

    The forward context holds step 0's metadata; loop steps pass their own
    ``query_start_loc`` (one query per request) and ``seq_lens`` (step 0's
    ``+ 1 - num_rejected``, then ``+ 1`` per step) explicitly so step 0's
    metadata is never mutated. Block tables are per request and read from the
    forward context by every step.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        mtp: MtpDraftModel,
        num_steps: int,
        tokens_per_request: int = 0,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.tokens_per_request = tokens_per_request

    @staticmethod
    def _unwrap(out: Any) -> tuple[torch.Tensor, torch.Tensor]:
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
        out0 = type(self.mtp).forward(
            self.mtp, input_ids, positions, hidden_states, None, None, 0, rows
        )
        last_hidden, loop_hidden = self._unwrap(out0)
        tok = greedy_draft_token(self.mtp, last_hidden)
        tokens = [tok]
        loop_positions = torch.index_select(
            positions, positions.ndim - 1, rows.clamp_min(0)
        )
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
            tok = greedy_draft_token(self.mtp, last_hidden)
            tokens.append(tok)
        return (torch.stack(tokens, dim=1),)


class _MtpFusedAllStepsDecodeRows(_MtpFusedAllSteps):
    """``draft_rows`` is token-length (dynamic dim 0); evaluates its first
    ``decode_rows_count(T, tokens_per_request)`` rows."""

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
        from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count

        rows = draft_rows[
            : decode_rows_count(draft_rows.shape[0], self.tokens_per_request)
        ]
        return self._run_all_steps(
            input_ids,
            positions,
            hidden_states,
            rows,
            step0_seq_lens,
            num_rejected,
            loop_qsl,
        )


class _MtpFusedAllStepsCapacityRows(_MtpFusedAllSteps):
    """``draft_rows`` at static request capacity; evaluates all of its rows."""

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
            input_ids,
            positions,
            hidden_states,
            draft_rows,
            step0_seq_lens,
            num_rejected,
            loop_qsl,
        )


def build_mtp_fused_all_steps(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    dynamic_arg_dims: dict,
    tokens_per_request: int = 0,
) -> nn.Module:
    """Compile ``_MtpFusedAllStepsDecodeRows`` (``tokens_per_request > 0``) or
    ``_MtpFusedAllStepsCapacityRows`` with the draft's dynamic token dims."""
    base: type[_MtpFusedAllSteps] = (
        _MtpFusedAllStepsDecodeRows
        if tokens_per_request > 0
        else _MtpFusedAllStepsCapacityRows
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
    with set_current_vllm_config(vllm_config):
        return cls(
            vllm_config=vllm_config,
            prefix=prefix,
            mtp=mtp,
            num_steps=num_steps,
            tokens_per_request=tokens_per_request,
        )
