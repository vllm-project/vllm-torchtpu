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
from typing import Any, Protocol, cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.sequence import IntermediateTensors

from vllm_torchtpu import envs
from vllm_torchtpu.runner import greedy_top_tokens
from vllm_torchtpu.spec_decode.mtp_loop_model import decode_rows_count
from vllm_torchtpu.spec_decode.shard_argmax import greedy_draft_token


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
        top_tokens: bool = False,
    ) -> None:
        super().__init__()
        # Own compile-cache folder, as in MtpLoopStepModel.
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.use_mk = use_mk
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
        if envs.VLLM_TPU_MK_MTP_PERSISTENT:
            mk_pers = getattr(getattr(self.mtp, "model", None), "mk_persistent", None)
            if mk_pers is not None:
                return mk_pers(
                    input_ids,
                    positions,
                    hidden_states,
                    seq_lens,
                    num_steps=self.num_steps,
                )
        return _loop_steps(
            self.mtp,
            self.num_steps,
            self.use_mk,
            input_ids,
            positions,
            hidden_states,
            seq_lens,
            intermediate_tensors,
            inputs_embeds,
            top_tokens=self.top_tokens,
        )


def _loop_steps(
    mtp: MtpDraftModel,
    num_steps: int,
    use_mk: bool,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    seq_lens: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    *,
    top_tokens: bool = False,
) -> tuple[torch.Tensor, ...]:
    """The fused loop's body: draft steps 1..`num_steps` from step 1's
    `positions` and `seq_lens` (bumped in place between steps). Shared by
    `_MtpFusedLoop` and `_MkDraftStep0LoopProgram`."""
    tokens = []
    # VLLM_TPU_MK_DRAFT: each step is one kernel call returning the carry and the
    # greedy token (attached before the first trace, so a static choice here).
    # The MK choice is a construction-time attribute, never a branch on the token
    # count: vLLM traces one graph for every compile range, so a shape branch would
    # freeze at the first traced bucket (za9g ShapeSpecializationError). The MK
    # variant is a separate program compiled only at the kernel's rows
    # (`mk_draft_compile_config`); the caller picks it per step in Python.
    mk_step = getattr(mtp, "mk_draft_step", None) if use_mk else None
    for i in range(num_steps):
        if i > 0:
            positions = positions + 1
            seq_lens.add_(1)
        if mk_step is not None:
            hidden_states, input_ids = mk_step(input_ids, positions, hidden_states, 1)
            tokens.append(input_ids)
            continue
        out = type(mtp).forward(
            mtp,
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
        if top_tokens:
            input_ids = greedy_top_tokens.top_token_ids(
                cast(nn.Module, mtp), last_hidden
            )
        else:
            input_ids = greedy_draft_token(mtp, last_hidden)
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
    use_mk: bool = False,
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
    with set_current_vllm_config(vllm_config):
        return cls(
            vllm_config=vllm_config,
            prefix=prefix,
            mtp=mtp,
            num_steps=num_steps,
            use_mk=use_mk,
            top_tokens=top_tokens,
        )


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
    prefill-sized range (VMEM: 1872 MiB at 8192 rows, za9e j-c6b8b17f). Empty sizes:
    no MK program."""
    import copy

    cap = getattr(getattr(inner, "mk_draft", None), "max_rows", {}).get(rows_per_request, 0)
    sizes = [s for s in (vllm_config.compilation_config.compile_sizes or []) if 0 < s <= cap]
    cfg = copy.copy(vllm_config)
    cc = copy.copy(vllm_config.compilation_config)
    cc.compile_sizes = list(sizes)
    # No open range either: vLLM appends max_num_batched_tokens to the range
    # endpoints, and an MK program must never be traced past the kernel's rows.
    cc.compile_ranges_endpoints = []
    # Built after the stock draft programs compiled: by then the shared inductor config
    # carries the backend's pre-grad pass, which a fresh backend asserts absent
    # (vllm backends.configure_post_pass; exos j-87ff00d1). Give the MK programs their
    # own copy without it.
    cc.inductor_compile_config = {
        k: v for k, v in dict(cc.inductor_compile_config or {}).items()
        if k != "pre_grad_custom_pass"
    }
    object.__setattr__(cfg, "compilation_config", cc)
    return cfg, sizes


def loop_compile_config(vllm_config: VllmConfig, max_num_reqs: int, max_t: int):
    """VLLM_TPU_DRAFT_LOOP_MAX_COMPILE_T: `(config, sizes, cap)` with the fused
    loop's compile sizes cut to `cap`. The loop runs on one row per request,
    padded to a token bucket (`propose`'s padded_nr), so its token count is at
    most the bucket of `max_num_reqs`; `cap` is never below that bucket, so
    every size the loop can run keeps its precompiled program. No open range:
    a token count past `cap` is not traced (the caller runs the per-step loop
    for it instead)."""
    import copy

    all_sizes = sorted(
        int(s) for s in (vllm_config.compilation_config.compile_sizes or [])
        if isinstance(s, int) and s > 0
    )
    reachable = [s for s in all_sizes if s >= max_num_reqs]
    loop_bucket = reachable[0] if reachable else (all_sizes[-1] if all_sizes else 0)
    cap = max(int(max_t), loop_bucket)
    sizes = [s for s in all_sizes if s <= cap]
    cfg = copy.copy(vllm_config)
    cc = copy.copy(vllm_config.compilation_config)
    cc.compile_sizes = list(sizes)
    cc.compile_ranges_endpoints = []
    object.__setattr__(cfg, "compilation_config", cc)
    return cfg, sizes, cap


class _MtpFusedAllSteps(nn.Module):
    """An MTP draft's step 0 (row-selected) + head + loop steps 1..K-1 as ONE
    compiled XLA program (``VLLM_TPU_FUSED_DRAFT_ALL_STEPS``).

    Folds step 0 (at ``draft_rows``), the step-0 position carry gather, the
    step-0 greedy token proposal, the functional step-1 metadata transition
    (``seq_lens = step0_seq_lens + 1 - num_rejected``,
    ``query_start_loc = loop_qsl``), all ``K - 1`` loop steps, and the final
    ``[R, K]`` token stack into a single host dispatch.

    Keeping only the single token-bucket dynamic symbol ``T`` (matching
    ``MtpStep0DecodeRows`` / ``MtpStep0CapacityRows``) avoids multi-symbol
    Dynamo specialization hazards across buckets ``16..384+``. Each variant
    defines its own ``forward`` so vLLM's AOT cache keys them separately.
    """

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
        if self.top_tokens:
            return greedy_top_tokens.top_token_ids(
                cast(nn.Module, self.mtp), last_hidden
            )
        return greedy_draft_token(self.mtp, last_hidden)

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
        # Step 0: writes QSA caches for all T tokens, updates carried shared
        # selection rows (when VLLM_TPU_QSA_DRAFT_SHARED_SELECTION=1), and
        # evaluates the MTP layer at the R selected rows.
        out0 = type(self.mtp).forward(
            self.mtp,
            input_ids,
            positions,
            hidden_states,
            None,
            None,
            spec_step_idx=0,
            draft_rows=rows,
        )
        last_hidden, loop_hidden = self._unwrap(out0)
        tok = self._propose_token(last_hidden)
        tokens = [tok]

        # Position carry for the R evaluated rows (handles both 1-D [T] and
        # 2-D mrope [3, T], matching Eagle3Proposer._draft_gather_positions).
        loop_positions = torch.index_select(
            positions, positions.ndim - 1, rows.clamp_min(0)
        )
        # Functional step 1..K-1 seq_lens (matches _loop_step_attn_inputs with
        # seq_lens_delta=1..K-1; step 0's forward-context metadata stays untouched).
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
    """``draft_rows`` is token-length (dynamic dim 0); evaluates its first
    ``decode_rows_count(T, tokens_per_request)`` rows across all K steps."""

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
    """``draft_rows`` has static length ``capacity``; evaluates all ``capacity``
    rows across all K steps."""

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
    top_tokens: bool = False,
) -> nn.Module:
    """Compile ``_MtpFusedAllStepsDecodeRows`` (``tokens_per_request`` > 0) or
    ``_MtpFusedAllStepsCapacityRows`` with the draft's own token dynamic dims,
    plus ``draft_rows`` dim 0 when it is token-length."""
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
    return cls(
        vllm_config=vllm_config,
        prefix=prefix,
        mtp=mtp,
        num_steps=num_steps,
        tokens_per_request=tokens_per_request,
        top_tokens=top_tokens,
    )


class _MkDraftStep0(nn.Module):
    """VLLM_TPU_MK_DRAFT: draft step 0 as one kernel call over the verify rows (4 per
    request) plus the per-request carry: `(hidden carry [p], token 0 [p] int32,
    positions carry [p])` at the last accepted row of each request (`rows`). Replaces
    the draft forward, `_draft_rows_carry_and_token`'s position gather and its
    lm-head + argmax. Only for uniform verify steps (the whole-step's), where every
    request has the same 4 rows."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", mtp: MtpDraftModel,
                 rows_per_request: int) -> None:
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
    ) -> tuple[torch.Tensor, ...]:
        out = _mk_step0_rows(
            self.mtp, self.rows_per_request, input_ids, positions, hidden_states,
            draft_rows,
        )
        if envs.VLLM_TPU_MK_DRAFT_ROWS_FRESH:
            # Also the fused loop's step-1 positions, so the caller needs no eager add.
            return (*out, out[2] + 1)
        return out


def _mk_step0_rows(
    mtp: MtpDraftModel,
    rows_per_request: int,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    draft_rows: torch.Tensor,
    query_start_loc: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MK draft step 0's `(hidden carry, token 0, positions carry)` at `draft_rows`
    (one row per request, -1 for none). `query_start_loc` / `seq_lens`: step 0's,
    when the forward context holds another step's metadata
    (`_MkDraftStep0LoopProgram`); None reads them from the context."""
    if query_start_loc is None and seq_lens is None:
        carry, tokens = mtp.mk_draft_step(  # type: ignore[attr-defined]
            input_ids, positions, hidden_states, rows_per_request
        )
    else:
        carry, tokens = mtp.mk_draft_step(  # type: ignore[attr-defined]
            input_ids, positions, hidden_states, rows_per_request,
            query_start_loc=query_start_loc, seq_lens=seq_lens,
        )
    if envs.VLLM_TPU_MK_WHOLE_EXPORT_SELECTION:
        # The whole-step call wrote this step's layer-47 selection to the sink; carry
        # the requests' rows to the loop steps as stock step 0 does (else they attend
        # the rows of the last stock step 0).
        mtp.carry_shared_selection(  # type: ignore[attr-defined]
            draft_rows, input_ids.shape[0]
        )
    rows = draft_rows.clamp_min(0)
    pos = torch.index_select(positions, positions.ndim - 1, rows)
    return (torch.index_select(carry, 0, rows), torch.index_select(tokens, 0, rows), pos)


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
    # compile sizes (za9j j-d4040629).
    with set_current_vllm_config(vllm_config):
        return cls(vllm_config=vllm_config, prefix=prefix, mtp=mtp,
                   rows_per_request=rows_per_request)


class _MkDraftStep0LoopProgram(nn.Module):
    """VLLM_TPU_MK_DRAFT_STEP0_LOOP_PROGRAM: MK draft step 0 and the stock loop steps
    1..K-1 traced into one program, so a decode step's draft is one host launch
    instead of two (`_MkDraftStep0`, then `_MtpFusedLoop`).

    The math is the two programs' own (`_mk_step0_rows`, then `_loop_steps` with the
    stock draft step); only the program boundary goes. The forward context holds the
    loop's metadata (step 1's, as `_MtpFusedLoop` is called with); step 0's kernel
    takes its own `step0_query_start_loc` / `step0_seq_lens` as arguments. Both
    steps read the same block tables. The loop runs at `draft_rows`' length, the
    chunk's request capacity: the rows past the chunk's requests are padding, as
    the rows past them in the [p] loop are. Returns the K draft tokens, each
    [capacity] int32, token 0 first."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", mtp: MtpDraftModel,
                 num_steps: int, rows_per_request: int) -> None:
        super().__init__()
        self.prefix = prefix
        self.mtp = mtp
        self.num_steps = num_steps
        self.rows_per_request = rows_per_request

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        draft_rows: torch.Tensor,
        step0_query_start_loc: torch.Tensor,
        step0_seq_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """`input_ids` / `positions` / `hidden_states`: step 0's verify rows;
        `seq_lens`: the loop's step-1 tensor, the one its context metadata holds
        (bumped in place between loop steps, as in `_MtpFusedLoop`)."""
        carry, token0, positions0 = _mk_step0_rows(
            self.mtp, self.rows_per_request, input_ids, positions, hidden_states,
            draft_rows, query_start_loc=step0_query_start_loc, seq_lens=step0_seq_lens,
        )
        loop_tokens = _loop_steps(
            self.mtp, self.num_steps, False, token0, positions0 + 1, carry, seq_lens,
            intermediate_tensors, inputs_embeds,
        )
        return (token0, *loop_tokens)


def build_mk_draft_step0_loop_program(
    *,
    vllm_config: VllmConfig,
    prefix: str,
    mtp: MtpDraftModel,
    num_steps: int,
    rows_per_request: int,
    dynamic_arg_dims: dict,
) -> nn.Module:
    """Compile `_MkDraftStep0LoopProgram` as `build_mk_draft_step0` compiles step 0:
    the draft's own dynamic dims (the step-0 token dimension; the loop's width is
    the static request capacity) under `vllm_config`, the MK step-0 compile sizes."""
    args = inspect.signature(_MkDraftStep0LoopProgram.forward).parameters
    dims = {k: v for k, v in dict(dynamic_arg_dims).items() if k in args}
    cls = support_torch_compile(dynamic_arg_dims=dims)(
        type("MkDraftStep0LoopProgram", (_MkDraftStep0LoopProgram,), {})
    )
    with set_current_vllm_config(vllm_config):
        return cls(vllm_config=vllm_config, prefix=prefix, mtp=mtp, num_steps=num_steps,
                   rows_per_request=rows_per_request)
