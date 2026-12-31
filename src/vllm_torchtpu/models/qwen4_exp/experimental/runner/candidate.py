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
# pyrefly: ignore-errors
"""VLLM_TPU_CANDIDATE_SAMPLING: the candidate verify programs of the runner.

Copied from the served reference's runner/tpu_runner.py (the
`_candidate_verify_*` helpers); `RunnerSteps` dispatches to them. The fused
program's read-offset scatter is this directory's `_update_read_offsets_impl`,
which returns the per-row offsets (the boundary state copies read them).
"""

import functools

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile as _tpu_compile
from vllm_torchtpu.models.qwen4_exp.experimental.sample.candidate_sampling import (
    candidate_verify_op,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.rejection_sampler import (
    assemble_rejection_output_dense,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    _static_shape_args as static_shape_args,
)
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID


def _candidate_uniforms_count(
    num_bonus: int, num_drafts: int, num_targets: int, width: int
) -> int:
    return (num_bonus + num_targets) * width + num_drafts + 2


def _rows_at(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """`values[index]` for a short [n, 1] table, index clamped into [0, n) as
    the TPU gather clamps it, as a compare-and-max instead of a gather (on the
    TPU each gather of a few values is its own HBM round trip)."""
    n = values.shape[0]
    rows = torch.arange(n, dtype=torch.int32, device=values.device)
    hit = index.to(torch.int32).clamp(min=0, max=n - 1)[:, None] == rows[None, :]
    floor = (
        torch.finfo(values.dtype).min
        if values.dtype.is_floating_point
        else torch.iinfo(values.dtype).min
    )
    return torch.where(hit, values[:, 0][None, :], floor).amax(dim=1, keepdim=True)


def _candidate_verify_operands(
    local_logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bounds: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    u: torch.Tensor,
    width: int,
) -> tuple[torch.Tensor, ...]:
    """The candidate verify op's operands (VLLM_TPU_CANDIDATE_SAMPLING), each
    with the leading rank axis it takes.

    `u` is one flat uniform draw, split in order into the bonus [B, width],
    accept [num drafts], recover [T, width] and seed [2] draws. Outside
    synthetic mode the accept draws stand in for the rates (unused there)."""
    num_bonus = bonus_logits_indices.shape[0]
    num_targets = target_logits_indices.shape[0]
    nb = num_bonus * width
    na = nb + draft_token_ids.numel()
    nr = na + num_targets * width
    bonus_u = u[:nb].reshape(num_bonus, width).to(local_logits.dtype)
    accept_u = u[nb:na].reshape(draft_token_ids.shape)
    recover_u = u[na:nr].reshape(num_targets, width)
    seed = (u[nr:] * (1 << 24)).to(torch.int32)
    rates = (
        accept_u
        if synthetic_conditional_rates is None
        else _rows_at(synthetic_conditional_rates[:, None], group_indices)[:, 0]
    )
    operands = (
        local_logits,
        bonus_logits_indices.to(torch.int32),
        target_logits_indices.to(torch.int32),
        bounds,
        draft_token_ids,
        temperatures,
        top_k,
        top_p,
        _rows_at(temperatures, segment_ids),
        _rows_at(top_k, segment_ids),
        _rows_at(top_p, segment_ids),
        bonus_u,
        accept_u,
        recover_u,
        rates,
        seed,
    )
    return tuple(t.reshape(1, *t.shape) for t in operands)


def _candidate_verify_tokens(
    outs: tuple[torch.Tensor, ...],
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """`candidate_rejection_output` on the candidate op's outputs as it
    returns them ([1, ...] per rank)."""
    bonus_token_ids, accepted, recovered_token_ids = (o[0] for o in outs[:3])
    return assemble_rejection_output_dense(
        accepted != 0,
        recovered_token_ids,
        draft_token_ids,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


@functools.cache
def _candidate_verify_fn(vocab_size: int, width: int, synthetic: bool):
    """A non-greedy verify chunk sampled from ``width`` candidates per shard,
    merged to ``width``: the draw split, the operand gathers, the candidate op
    and the rejection output."""
    op = candidate_verify_op(vocab_size, width, synthetic)

    def candidate_verify(
        local_logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bounds: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        synthetic_conditional_rates: torch.Tensor | None,
        u: torch.Tensor,
        max_draft_tokens: int,
    ) -> torch.Tensor:
        outs = op(
            *_candidate_verify_operands(
                local_logits,
                bonus_logits_indices,
                target_logits_indices,
                bounds,
                draft_token_ids,
                temperatures,
                top_k,
                top_p,
                segment_ids,
                group_indices,
                synthetic_conditional_rates,
                u,
                width,
            )
        )
        return _candidate_verify_tokens(
            outs,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            max_draft_tokens,
        )

    return candidate_verify


@functools.cache
def _candidate_verify_program(vocab_size: int, width: int, synthetic: bool):
    """`_candidate_verify_fn` as one program."""
    return static_shape_args(
        _tpu_compile(_candidate_verify_fn(vocab_size, width, synthetic))
    )


def _update_read_offsets_impl(
    read_offsets: torch.Tensor,
    groups: list[torch.Tensor],
    next_tokens: torch.Tensor,
    num_reqs: torch.Tensor,
) -> torch.Tensor:
    """Post-verify read-offset scatter for every mamba group in one program
    (same code as the runner's `_update_read_offsets_impl` in #2605, which is
    not on main). Each of `groups` is a [width] slot tensor; `next_tokens` the
    rejection sampler output ([>= num_reqs, K+1], INVALID_TOKEN_ID-padded);
    `num_reqs` a 0-d tensor, so it enters as a value, not a shape. Rows past it
    take offset 0 (their slots are the null block). Counts, offsets and the
    slot indices stay int32: int64 compiles to paired 32-bit ops on the TPU.
    Returns the offsets, one per batch position."""
    width = groups[0].shape[0]
    rows = next_tokens.shape[0]
    if rows >= width:
        next_tokens = next_tokens[:width]
    else:
        next_tokens = torch.nn.functional.pad(
            next_tokens, (0, 0, 0, width - rows), value=INVALID_TOKEN_ID
        )
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
    valid = (
        torch.arange(width, dtype=torch.int32, device=read_offsets.device) < num_reqs
    )
    offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0).to(read_offsets.dtype)
    indices = torch.cat(groups, dim=0) if len(groups) > 1 else groups[0]
    read_offsets.index_put_((indices,), offsets.repeat(len(groups)))
    return offsets


@functools.cache
def _candidate_verify_fused_program(vocab_size: int, width: int, synthetic: bool):
    """`_candidate_verify_fn` with its neighbours in one program (same ops):
    with `head` (VLLM_TPU_CANDIDATE_VERIFY_LOGITS) the LM head projection of
    `hidden[indices]` that `compute_selected_local_logits` runs, in place of
    the `local_logits` argument; with `read_offsets`
    (VLLM_TPU_CANDIDATE_VERIFY_RO) the post-verify `_update_read_offsets_impl`
    scatter; with `seed_input_ids` (VLLM_TPU_CANDIDATE_VERIFY_SEED) the
    drafter's fused async seed (`_async_seed_inputs_impl`) on the verify
    output, returned after it. The last two read the verify output only.
    Returns the verify output, then the per-row read offsets (with
    `read_offsets`), then the seed's outputs (with `seed_input_ids`)."""
    from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
        _async_seed_inputs_impl,
    )

    verify = _candidate_verify_fn(vocab_size, width, synthetic)

    def candidate_verify_fused(
        read_offsets,
        groups,
        ro_num_reqs,
        head,
        hidden,
        indices,
        seed_query_start_loc,
        seed_num_reqs,
        seed_input_ids,
        seed_p,
        seed_num_rows,
        seed_override,
        local_logits: torch.Tensor | None,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        bounds: torch.Tensor,
        draft_token_ids: torch.Tensor,
        draft_lengths: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        synthetic_conditional_rates: torch.Tensor | None,
        u: torch.Tensor,
        max_draft_tokens: int,
    ):
        # Explicit parameters (not `*args`): `tpu_compile`'s direct dispatch
        # needs a plain signature.
        if head is not None:
            selected = torch.index_select(hidden, 0, indices)
            local_logits = head.quant_method.apply(head, selected, bias=None)
        out = verify(
            local_logits,
            bonus_logits_indices,
            target_logits_indices,
            bounds,
            draft_token_ids,
            draft_lengths,
            temperatures,
            top_k,
            top_p,
            segment_ids,
            group_indices,
            synthetic_conditional_rates,
            u,
            max_draft_tokens,
        )
        outs: tuple = (out,)
        if read_offsets is not None:
            # This directory's scatter also returns the per-row offsets.
            outs += (_update_read_offsets_impl(read_offsets, groups, out, ro_num_reqs),)
        if seed_input_ids is not None:
            outs += tuple(
                _async_seed_inputs_impl(
                    out,
                    num_draft=draft_lengths,  # the draft lengths the verify reads
                    query_start_loc=seed_query_start_loc,
                    num_reqs=seed_num_reqs,
                    input_ids=seed_input_ids,
                    p=seed_p,
                    num_rows=seed_num_rows,
                    seed_override=seed_override,
                )
            )
        return outs[0] if len(outs) == 1 else outs

    return static_shape_args(_tpu_compile(candidate_verify_fused))
