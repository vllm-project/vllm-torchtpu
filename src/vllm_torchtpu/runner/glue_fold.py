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
"""Folds async speculative-decode integer glue into four compiled programs
(``VLLM_TPU_GLUE_FOLD``, default off).

Each folded program runs the same integer ops in the same order as the stock
path it replaces:
  post    After verify: mamba read-offset scatter (``_update_read_offsets_impl``)
          + ``compute_num_rejected`` + bonus-column gather.
  asm     After draft proposal: ``[bonus, drafts]`` concat and append-pad to
          ``max_num_reqs * (1 + num_speculative_tokens)``.
  sub     Next step's ``_prepare_inputs``: ``subtract_num_rejected_tokens`` over
          bucketed shapes (recomputing counts from the previous verify's padded
          rows, or reading reusable ``max_num_reqs`` zeros after a prefill
          bootstrap).
  pre     Before the target forward: optional warmed-source cast/pad +
          placeholder substitution scatter + ``extract_draft_token_ids``.

Uniform RNG draws remain eager and untouched. Engages only on single-chunk
async speculative steps with an async drafter; other steps take the stock path.
``VLLM_TPU_GLUE_FOLD_CHECK=N`` runs stock ops on copies for the first ``N``
folded steps and logs accumulated mismatch counts once.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    assemble_spec_next_tokens,
    compute_num_rejected,
    subtract_num_rejected_rows,
    subtract_num_rejected_tokens,
)
from vllm_torchtpu.spec_decode.eagle3 import _static_shape_args
from vllm_torchtpu.spec_decode.utils import fit_rows
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

_GLUE_STATS_EVERY = 2000
GLUE_SUB_ZERO = "zero"

_tpu_compile = tpu_compile
_glue_post_verify_compiled: Any = None
_glue_assemble_compiled: Any = None
_glue_pre_compiled: Any = None
_glue_pre_identity_compiled: Any = None
_glue_subtract_compiled: Any = None
_glue_subtract_rows_compiled: Any = None


def _glue_post_verify_impl(
    read_offsets: torch.Tensor,
    groups: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
    draft_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_update_read_offsets_impl``, then ``compute_num_rejected`` and the
    bonus column of ``assemble_spec_next_tokens`` for ``draft_lengths`` rows."""
    from vllm_torchtpu.runner.tpu_runner import _update_read_offsets_impl

    offsets = _update_read_offsets_impl(read_offsets, groups, next_tokens, num_reqs)
    rows = draft_lengths.shape[0]
    nt = next_tokens[:rows]
    num_valid = (nt != INVALID_TOKEN_ID).sum(dim=1)
    num_rejected = (draft_lengths - num_valid + 1).clamp(min=0).to(torch.int32)
    last_valid_col = num_valid.clamp(min=1) - 1
    bonus = nt.gather(1, last_valid_col.unsqueeze(1))
    return offsets, num_rejected, bonus


def _glue_assemble_impl(
    bonus: torch.Tensor, drafts: torch.Tensor, bound: int
) -> torch.Tensor:
    """``assemble_spec_next_tokens`` concatenation from the bonus column, then
    ``sample_tokens`` append-pad of the source to ``bound``."""
    src = torch.cat([bonus.to(drafts.dtype), drafts], dim=1).reshape(-1)
    if src.shape[0] < bound:
        src = torch.nn.functional.pad(src, (0, bound - src.shape[0]))
    return src


def _glue_pre_impl(
    input_ids: torch.Tensor,
    cur_input_indices: torch.Tensor,
    pre_next_tokens_indices: torch.Tensor,
    next_tokens: torch.Tensor,
    final_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    warm: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_warmed_next_tokens`` (``warm`` = target length, 0 when unchanged),
    ``_substitute_placeholder_token``, then ``extract_draft_token_ids``."""
    if warm:
        flat = next_tokens.reshape(-1).to(torch.int64)
        if warm > flat.shape[0]:
            flat = torch.nn.functional.pad(flat, (0, warm - flat.shape[0]))
        next_tokens = flat
    mask = pre_next_tokens_indices > -1
    safe_idx = torch.clamp_min(pre_next_tokens_indices, 0)
    new_token_values = next_tokens[safe_idx].to(input_ids.dtype)
    original_values = input_ids[cur_input_indices]
    update_values = torch.where(mask, new_token_values, original_values)
    input_ids.scatter_(0, cur_input_indices, update_values)
    drafts = input_ids[final_logits_indices[target_logits_indices + 1]]
    return input_ids, drafts


def _glue_pre_identity_impl(
    next_tokens: torch.Tensor,
    like: torch.Tensor,
    final_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_apply_async_token_substitution`` fast path 1 (every slot substituted
    in order) fused with ``extract_draft_token_ids``."""
    ids = next_tokens.flatten().to(like.dtype)[: like.shape[0]]
    drafts = ids[final_logits_indices[target_logits_indices + 1]]
    return ids, drafts


def _compile_static(fn: Any) -> Any:
    # vLLM stamps dynamic dims onto input_ids / positions; wrap with
    # _static_shape_args so the TPU backend does not see lifted SymInts.
    return _static_shape_args(_tpu_compile(fn))


def _glue_post_verify_fn() -> Any:
    global _glue_post_verify_compiled
    if _glue_post_verify_compiled is None:
        _glue_post_verify_compiled = _compile_static(_glue_post_verify_impl)
    return _glue_post_verify_compiled


def _glue_assemble_fn() -> Any:
    global _glue_assemble_compiled
    if _glue_assemble_compiled is None:
        _glue_assemble_compiled = _compile_static(_glue_assemble_impl)
    return _glue_assemble_compiled


def _glue_pre_fn() -> Any:
    global _glue_pre_compiled
    if _glue_pre_compiled is None:
        _glue_pre_compiled = _compile_static(_glue_pre_impl)
    return _glue_pre_compiled


def _glue_pre_identity_fn() -> Any:
    global _glue_pre_identity_compiled
    if _glue_pre_identity_compiled is None:
        _glue_pre_identity_compiled = _compile_static(_glue_pre_identity_impl)
    return _glue_pre_identity_compiled


def _glue_subtract_fn() -> Any:
    """``subtract_num_rejected_tokens`` compiled as one program, built once."""
    global _glue_subtract_compiled
    if _glue_subtract_compiled is None:
        _glue_subtract_compiled = _compile_static(subtract_num_rejected_tokens)
    return _glue_subtract_compiled


def _glue_subtract_rows_fn() -> Any:
    """``subtract_num_rejected_rows`` compiled as one program, built once."""
    global _glue_subtract_rows_compiled
    if _glue_subtract_rows_compiled is None:
        _glue_subtract_rows_compiled = _compile_static(subtract_num_rejected_rows)
    return _glue_subtract_rows_compiled


def _glue_on_tpu(t: torch.Tensor) -> bool:
    # The TPU backend cannot trace CPU tensors; CPU tests run eager bodies.
    return t.device.type == "tpu"


def _glue_count(runner: Any, name: str) -> None:
    st = runner.__dict__.get("_glue_stats")
    if st is None:
        st = runner._glue_stats = dict(steps=0, post=0, asm=0, pre=0, pre_id=0, sub=0)
        logger.info(
            "GLUE_FOLD engaged=1 (post / asm / sub / pre programs; RNG draws eager; "
            "check=%d)",
            envs.VLLM_TPU_GLUE_FOLD_CHECK,
        )
    st[name] += 1
    if name == "post":
        st["steps"] += 1
        if st["steps"] == envs.VLLM_TPU_GLUE_FOLD_CHECK:
            _glue_check_report(runner)
        if st["steps"] % _GLUE_STATS_EVERY == 0:
            logger.info(
                "GLUE_FOLD steps=%d post=%d asm=%d sub=%d pre=%d pre_id=%d",
                st["steps"],
                st["post"],
                st["asm"],
                st["sub"],
                st["pre"],
                st["pre_id"],
            )


def _glue_check_on(runner: Any) -> bool:
    st = runner.__dict__.get("_glue_stats")
    steps = 0 if st is None else st["steps"]
    return steps < envs.VLLM_TPU_GLUE_FOLD_CHECK


def _glue_check_add(runner: Any, name: str, bad: torch.Tensor) -> None:
    """Accumulate one fold's mismatch count on device; read once at window end."""
    acc = runner.__dict__.get("_glue_check_bad")
    if acc is None:
        acc = runner._glue_check_bad = {}
    acc[name] = acc[name] + bad if name in acc else bad.to(torch.int64)
    n = runner.__dict__.setdefault("_glue_check_n", {})
    n[name] = n.get(name, 0) + 1


def _glue_check_report(runner: Any) -> None:
    acc = runner.__dict__.get("_glue_check_bad") or {}
    n = runner.__dict__.get("_glue_check_n") or {}
    vals = {k: int(v.item()) for k, v in acc.items()}
    logger.info(
        "GLUE_FOLD check: %s (mismatches / checked folds; must be 0)",
        " ".join(f"{k}={vals[k]}/{n[k]}" for k in sorted(vals)),
    )
    runner._glue_check_bad = {}
    runner._glue_check_n = {}


@torch.no_grad()
def glue_post_verify(
    runner: Any,
    mamba_indices: Any,
    next_tokens: torch.Tensor,
    num_reqs: int,
    md: Any,
    state: Any,
) -> torch.Tensor | None:
    """Fold ``_update_mamba_slot_read_offsets`` for a single-chunk async spec
    verify with its post-verify integer glue; park ``(next_tokens, rejected,
    bonus, rows)`` for ``glue_assemble``.

    Returns the per-row read offsets tensor when folded, or ``None`` so the
    caller runs the stock path.
    """
    runner.__dict__.pop("_glue_post_extras", None)
    if (
        not runner.scheduler_config.async_scheduling
        or not runner._is_async_drafter
        or runner.mamba_slot_read_offsets is None
        or not mamba_indices
        or not envs.VLLM_TPU_FUSED_READ_OFFSET_UPDATE
        or len(state.spec_decode_metadata_list) != 1
        or md is None
    ):
        return None
    bucketed = getattr(getattr(runner, "drafter", None), "bucketed_drafts", False)
    rows = next_tokens.shape[0] if bucketed else num_reqs
    if runner._scheduled_draft_counts(0, num_reqs, rows, md) is not None:
        return None
    draft_lengths = fit_rows(md.draft_lengths, rows)
    groups = list(mamba_indices)
    num_reqs_t = runner._num_reqs_tensor(num_reqs)
    check = _glue_check_on(runner)
    if check:
        ref_offsets = runner.mamba_slot_read_offsets.clone()
    fn = (
        _glue_post_verify_fn()
        if _glue_on_tpu(runner.mamba_slot_read_offsets)
        else _glue_post_verify_impl
    )
    offsets, rejected, bonus = fn(
        runner.mamba_slot_read_offsets, groups, next_tokens, num_reqs_t, draft_lengths
    )
    runner._glue_post_extras = (next_tokens, rejected, bonus, rows)
    if check:
        from vllm_torchtpu.runner.tpu_runner import _update_read_offsets_impl

        ref_row_offsets = _update_read_offsets_impl(
            ref_offsets, groups, next_tokens, num_reqs_t
        )
        ref_rej = compute_num_rejected(next_tokens, draft_lengths)
        nt = next_tokens[:rows]
        ref_bonus = nt.gather(
            1, ((nt != INVALID_TOKEN_ID).sum(dim=1).clamp(min=1) - 1).unsqueeze(1)
        )
        bad = (ref_offsets != runner.mamba_slot_read_offsets).sum()
        bad = bad + (ref_row_offsets != offsets).sum()
        bad = bad + (ref_rej != rejected).sum() + (ref_bonus != bonus).sum()
        _glue_check_add(runner, "post", bad)
    _glue_count(runner, "post")
    return offsets


@torch.no_grad()
def glue_assemble(runner: Any, drafts: Any, next_tokens_per_chunk: list, state: Any):
    """``_assemble_async_spec_substitution`` for the step ``glue_post_verify``
    folded, with the source already padded to ``sample_tokens``'s bound. Returns
    ``None`` when the stock assembler should run."""
    extras = runner.__dict__.pop("_glue_post_extras", None)
    if (
        extras is None
        or drafts is None
        or len(next_tokens_per_chunk) != 1
        or extras[0] is not next_tokens_per_chunk[0]
        or len(state.num_reqs_list) != 1
        or state.spec_decode_metadata_list[0] is None
    ):
        return None
    nt, rejected, bonus, rows = extras
    num_reqs = state.num_reqs_list[0]
    md = state.spec_decode_metadata_list[0]
    drafts_chunk = fit_rows(
        runner._drafts_per_chunk(drafts, state.num_reqs_list)[0], rows
    )
    assert runner.speculative_config is not None
    bound = runner.max_num_reqs * (1 + runner.speculative_config.num_speculative_tokens)
    fn = _glue_assemble_fn() if _glue_on_tpu(nt) else _glue_assemble_impl
    src = fn(bonus, drafts_chunk, bound)
    _glue_count(runner, "asm")
    if _glue_check_on(runner):
        bucketed = getattr(getattr(runner, "drafter", None), "bucketed_drafts", False)
        ref = assemble_spec_next_tokens(
            nt, drafts_chunk, None if bucketed else num_reqs
        )
        if ref.shape[0] < bound:
            ref = torch.nn.functional.pad(ref, (0, bound - ref.shape[0]))
        _glue_check_add(runner, "asm", (ref != src).sum())
    next_token_indices = {r: r for r in range(num_reqs)}
    num_draft_per_req = {r: int(md.draft_lengths_cpu[r]) for r in range(num_reqs)}
    glue_park_rejected(runner, rejected, (nt, md.draft_lengths))
    return [src], next_token_indices, rejected, num_draft_per_req


def glue_park_rejected(runner: Any, rejected: torch.Tensor, rows: Any) -> None:
    """Records how the next step's subtract fold reads ``rejected``.

    ``rows`` is ``(next_tokens, draft_lengths)`` of the verify that produced it,
    each with the verify's padded row count; ``None`` marks ``rejected`` as all
    zeros.
    """
    runner._glue_sub_src = (rejected, rows)


def glue_sub_source(runner: Any, rejected: torch.Tensor):
    """Looks up how the subtract fold reads ``rejected``.

    Returns its verify's ``(next_tokens, draft_lengths)``, ``GLUE_SUB_ZERO``, or
    ``None`` when nothing usable was parked for this tensor.
    """
    parked = runner.__dict__.get("_glue_sub_src")
    if parked is None or parked[0] is not rejected:
        return None
    if parked[1] is None:
        return GLUE_SUB_ZERO
    nt, draft_lengths = parked[1]
    if nt.dim() != 2 or nt.shape[0] != draft_lengths.shape[0]:
        return None
    return nt, draft_lengths


def _glue_zero_rejected(runner: Any, device: Any) -> torch.Tensor:
    """Returns ``max_num_reqs`` int32 zeros on ``device``, uploaded once."""
    zeros = runner.__dict__.get("_glue_sub_zeros")
    if zeros is None:
        zeros = torch.zeros(runner.max_num_reqs, dtype=torch.int32).to(device)
        runner._glue_sub_zeros = zeros
    return zeros


def glue_subtract_shapes(runner: Any) -> tuple[list[int], list[int], list[int], int]:
    """Lists the operand sizes the subtract fold takes: ``seq_lens`` lengths,
    ``positions`` token lengths, padded verify row counts, and the zero vector
    length."""
    from vllm_torchtpu.runner.tpu_runner import _get_padded_num_reqs_with_upper_limit

    seq_lens_lens = sorted(
        {
            n
            for n in (runner.num_reqs_max_model_len, runner.num_reqs_most_model_len)
            if n is not None
        }
    )
    rows = sorted(
        {
            _get_padded_num_reqs_with_upper_limit(n, runner.max_num_reqs)
            for n in range(1, runner.max_num_reqs + 1)
        }
    )
    return seq_lens_lens, list(runner.num_tokens_paddings), rows, runner.max_num_reqs


@torch.no_grad()
def glue_subtract_warm(runner: Any) -> int:
    """Compiles the subtract fold at every operand shape from
    ``glue_subtract_shapes`` with all-``-1`` indices and returns call count."""
    assert runner.speculative_config is not None
    width = 1 + runner.speculative_config.num_speculative_tokens
    seq_lens_lens, token_lens, row_counts, zeros_len = glue_subtract_shapes(runner)
    device = runner.device
    positions_cpu = (
        runner.mrope_positions.cpu if runner.uses_mrope else runner.positions_cpu
    )
    calls = 0
    for n_seq in seq_lens_lens:
        seq_lens = torch.zeros(n_seq, dtype=runner.seq_lens_cpu.dtype).to(device)
        seq_idx = torch.full((n_seq,), -1, dtype=torch.int32).to(device)
        on_tpu = _glue_on_tpu(seq_lens)
        rows_fn = _glue_subtract_rows_fn() if on_tpu else subtract_num_rejected_rows
        vec_fn = _glue_subtract_fn() if on_tpu else subtract_num_rejected_tokens
        for n_tok in token_lens:
            shape = (*positions_cpu.shape[:-1], n_tok)
            positions = torch.zeros(shape, dtype=positions_cpu.dtype).to(device)
            pos_idx = torch.full((n_tok,), -1, dtype=torch.int32).to(device)
            for n_rows in row_counts:
                nt = torch.full((n_rows, width), INVALID_TOKEN_ID, dtype=torch.int32)
                draft_lengths = torch.zeros(n_rows, dtype=torch.int32).to(device)
                out = rows_fn(
                    seq_lens, positions, nt.to(device), draft_lengths, seq_idx, pos_idx
                )
                synchronize_tensors(out)
                calls += 1
            zeros = torch.zeros(zeros_len, dtype=torch.int32).to(device)
            synchronize_tensors(vec_fn(seq_lens, positions, zeros, seq_idx, pos_idx))
            calls += 1
    return calls


def glue_subtract(runner: Any, seq_lens, positions, rejected, seq_idx, pos_idx):
    """Folds ``subtract_num_rejected_tokens`` into one program of bucketed
    shapes using the parked verify rows or cached ``max_num_reqs`` zeros."""
    on_tpu = _glue_on_tpu(seq_lens)
    src = glue_sub_source(runner, rejected)
    if src is not None and src is not GLUE_SUB_ZERO:
        fn = _glue_subtract_rows_fn() if on_tpu else subtract_num_rejected_rows
        out = fn(seq_lens, positions, src[0], src[1], seq_idx, pos_idx)
    else:
        operand = rejected
        if src is GLUE_SUB_ZERO and rejected.shape[0] <= runner.max_num_reqs:
            operand = _glue_zero_rejected(runner, rejected.device)
        fn = _glue_subtract_fn() if on_tpu else subtract_num_rejected_tokens
        out = fn(seq_lens, positions, operand, seq_idx, pos_idx)
    _glue_count(runner, "sub")
    if _glue_check_on(runner):
        ref = subtract_num_rejected_tokens(
            seq_lens, positions, rejected, seq_idx, pos_idx
        )
        _glue_check_add(
            runner, "sub", (ref[0] != out[0]).sum() + (ref[1] != out[1]).sum()
        )
    return out


def _glue_warm_target(runner: Any, next_tokens: torch.Tensor) -> int:
    """``_warmed_next_tokens`` decision on the host: target length, or 0 when
    the source is returned unchanged."""
    if not envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE:
        return 0
    n = next_tokens.numel()
    lens = runner.__dict__.get("_substitute_lens_cache")
    if lens is None:
        lens = runner._substitute_next_lens()
        runner._substitute_lens_cache = lens
    target = next((m for m in lens if m >= n), None)
    if target is None:
        return 0
    if next_tokens.dim() == 1 and n == target and next_tokens.dtype == torch.int64:
        return 0
    return target


def glue_pre(
    runner: Any,
    input_ids: torch.Tensor,
    cur_input_indices: torch.Tensor | None,
    pre_next_tokens_indices: torch.Tensor | None,
    md: Any,
) -> torch.Tensor:
    """Folds ``_apply_async_token_substitution`` with
    ``extract_draft_token_ids`` into ``md.draft_token_ids`` and sets
    ``runner._glue_pre_done = True``. ``cur_input_indices=None`` handles fast
    path 1 (identity prefix copy)."""
    nxt = runner._pre_async_results.next_tokens_tpu
    check = _glue_check_on(runner)
    on_tpu = _glue_on_tpu(input_ids)
    if cur_input_indices is None:
        fn = _glue_pre_identity_fn() if on_tpu else _glue_pre_identity_impl
        ids, drafts = fn(
            nxt, input_ids, md.final_logits_indices, md.target_logits_indices
        )
        _glue_count(runner, "pre_id")
        if check:
            ref = nxt.flatten().to(input_ids.dtype)[: len(input_ids)]
            ref_d = ref[md.final_logits_indices[md.target_logits_indices + 1]]
            _glue_check_add(runner, "pre", (ref != ids).sum() + (ref_d != drafts).sum())
    else:
        warm = _glue_warm_target(runner, nxt)
        if check:
            ref_in = input_ids.clone()
        fn = _glue_pre_fn() if on_tpu else _glue_pre_impl
        ids, drafts = fn(
            input_ids,
            cur_input_indices,
            pre_next_tokens_indices,
            nxt,
            md.final_logits_indices,
            md.target_logits_indices,
            warm,
        )
        _glue_count(runner, "pre")
        if check:
            from vllm_torchtpu.runner.tpu_runner import _substitute_placeholder_token

            src = (
                runner._warmed_next_tokens(nxt)
                if envs.VLLM_TPU_WARMED_SUBSTITUTE_SOURCE
                else nxt
            )
            sub_fn = (
                _substitute_placeholder_token
                if on_tpu
                else (
                    getattr(
                        _substitute_placeholder_token,
                        "_torchdynamo_orig_callable",
                        None,
                    )
                    or _substitute_placeholder_token
                )
            )
            ref = sub_fn(ref_in, cur_input_indices, pre_next_tokens_indices, src)
            ref_d = ref[md.final_logits_indices[md.target_logits_indices + 1]]
            _glue_check_add(runner, "pre", (ref != ids).sum() + (ref_d != drafts).sum())
    md.draft_token_ids = drafts
    runner._glue_pre_done = True
    return ids
