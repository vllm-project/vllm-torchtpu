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
"""Fused non-greedy speculative verify of the served reference
(VLLM_TPU_VERIFY_FUSED, VLLM_TPU_VERIFY_ONE_DRAW, VLLM_TPU_VERIFY_FUSED_READ_OFFSETS):
the bonus/target logit gathers, the bonus-token sample, the per-position
sampling-parameter gathers and the rejection sampler as one program. Same
code as the reference runner; `RunnerSteps._sample_spec_verify_fused` calls it."""

import math

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile as _tpu_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    SAMPLING_EPS,
    apply_top_k_top_p,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.rejection_sampler import (
    _random_rejection_sample_impl,
)
from vllm_torchtpu.models.qwen4_exp.experimental.spec_decode.eagle3 import (
    _static_shape_args as static_shape_args,
)
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

from .. import plan


def _flat_mamba_groups(groups: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per-group [width] slot tensors; a VLLM_TPU_STAGED_WALK_STACKED
    [G, width] stack is split into its rows (eager views: only the rare
    non-default read-offset paths take this)."""
    if not any(g.ndim == 2 for g in groups):
        return groups
    return [r for g in groups for r in (g.unbind(0) if g.ndim == 2 else (g,))]


def _apply_temperature_impl(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    return logits / safe_temperatures


def _sample_from_logits_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
) -> torch.Tensor:
    """Non-greedy body of `TPUModelRunner.sample_from_logits`: temperature,
    top-k/top-p, then the Gumbel-max draw on the caller's uniforms `u`."""
    is_greedy = temperatures <= SAMPLING_EPS
    scaled_logits = _apply_temperature_impl(logits, temperatures)
    masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)


def _verify_fused_impl(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    topk_candidates: int,
    candidates_only: bool = False,
    num_reqs: torch.Tensor | None = None,
):
    """Non-greedy spec verify of one chunk as one program
    (VLLM_TPU_VERIFY_FUSED): the bonus/target logit gathers, the bonus-token
    sample, the per-position sampling-parameter gathers and the rejection
    sampler, op for op the same as `_sample_spec_verify_chunk`'s separate
    programs. The uniforms come from the caller's eager draws, in the same
    order and shapes, so the random stream is unchanged."""
    bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
    target_logits = torch.index_select(logits, 0, target_logits_indices)
    bonus_token_ids = _sample_from_logits_impl(
        bonus_logits, temperatures, bonus_u, top_k, top_p, topk_candidates
    ).view(-1)
    next_tokens = _random_rejection_sample_impl(
        draft_token_ids,
        target_logits,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures[segment_ids],
        top_k[segment_ids],
        top_p[segment_ids],
        accept_u,
        recover_u,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_candidates,
        candidates_only,
    )
    if num_reqs is None:
        return next_tokens
    # Per-row read offsets (`_update_read_offsets_impl` before its group
    # pad/scatter): rows past num_reqs take 0.
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
    valid = (
        torch.arange(next_tokens.shape[0], dtype=torch.int32, device=next_tokens.device)
        < num_reqs
    )
    row_offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0)
    return next_tokens, row_offsets


# Strip any dynamic-dim marks a caller's tensor carries (see eagle3).
_verify_fused_compiled = static_shape_args(_tpu_compile(_verify_fused_impl))


def _split_verify_uniforms(
    u: torch.Tensor,
    bonus_rows: int,
    vocab: int,
    accept_shape: tuple[int, ...],
    recover_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split one flat uniform draw into the fused verify's bonus, accept and
    recover uniforms, in the order `_sample_spec_verify_fused` draws them."""
    n_bonus = bonus_rows * vocab
    n_accept = math.prod(accept_shape)
    bonus_u = u[:n_bonus].reshape(bonus_rows, vocab)
    accept_u = u[n_bonus : n_bonus + n_accept].reshape(accept_shape)
    recover_u = u[n_bonus + n_accept :].reshape(recover_rows, vocab)
    return bonus_u, accept_u, recover_u


def _verify_uniforms_count(
    bonus_rows: int, vocab: int, accept_shape: tuple[int, ...], recover_rows: int
) -> int:
    return bonus_rows * vocab + math.prod(accept_shape) + recover_rows * vocab


def _verify_fused_one_draw_impl(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    topk_candidates: int,
    candidates_only: bool = False,
    num_reqs: torch.Tensor | None = None,
):
    """`_verify_fused_impl` fed by one flat uniform draw
    (VLLM_TPU_VERIFY_ONE_DRAW), split inside the program: the step issues one
    eager uniform program instead of three, and the compiled call gets the
    flat draw rather than views of it."""
    bonus_u, accept_u, recover_u = _split_verify_uniforms(
        u,
        bonus_logits_indices.shape[0],
        logits.shape[-1],
        tuple(draft_token_ids.shape),
        target_logits_indices.shape[0],
    )
    return _verify_fused_impl(
        logits,
        bonus_logits_indices,
        target_logits_indices,
        temperatures,
        top_k,
        top_p,
        bonus_u,
        accept_u,
        recover_u,
        draft_token_ids,
        draft_lengths,
        segment_ids,
        group_indices,
        synthetic_conditional_rates,
        max_draft_tokens,
        synthetic_mode,
        topk_candidates,
        candidates_only,
        num_reqs,
    )


_verify_fused_one_draw_compiled = static_shape_args(
    _tpu_compile(_verify_fused_one_draw_impl)
)


def sampler_candidates_only(topk_candidates: int) -> bool:
    """VLLM_TPU_SAMPLER_CANDIDATES_ONLY, for a chunk on top-k candidates."""
    return topk_candidates > 0 and plan.value("VLLM_TPU_SAMPLER_CANDIDATES_ONLY")
