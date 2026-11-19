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
"""Argmax-first prelude and precompile helpers for greedy spec-decode verify."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.compilation.helper_cache import helper_compile

if TYPE_CHECKING:
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@helper_compile("spec_bonus_and_target_argmax")
def spec_bonus_and_target_argmax(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy spec-decode verify prelude: compute argmax once per verify row
    and gather 1D bonus/target token IDs instead of gathering full-vocab target
    logits only to argmax them in the rejection sampler."""
    row_tokens = torch.argmax(logits, dim=-1)
    bonus_token_ids = torch.index_select(row_tokens, 0, bonus_logits_indices)
    target_argmax = torch.index_select(row_tokens, 0, target_logits_indices)
    return bonus_token_ids, target_argmax


def warmup_greedy_verify_from_argmax(
    runner: TPUModelRunner,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    target_argmax: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    warm_accept_u: torch.Tensor,
    warm_draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Warm up ``_greedy_rejection_sample_from_argmax`` from precomputed
    ``bonus_token_ids`` and ``target_argmax``."""
    sampler = runner.rejection_sampler
    assert sampler is not None
    return sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=draft_lengths,
        target_logits=None,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
        accept_u=(warm_accept_u if sampler.synthetic_mode else None),
        target_argmax=target_argmax,
        draft_flags=warm_draft_flags,
    )


def warmup_greedy_verify_argmax(
    runner: TPUModelRunner,
    dummy_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    warm_accept_u: torch.Tensor,
    warm_draft_flags: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Warm up ``spec_bonus_and_target_argmax`` and, when no greedy head owner
    is active, ``_greedy_rejection_sample_from_argmax``.

    When ``runner._greedy_head_owner is not None``, ``_precompile_verify``
    runs ``_precompile_top_token_verify_sweep`` over the same shapes and dtypes,
    warming ``_greedy_rejection_sample_from_argmax`` via
    :func:`warmup_greedy_verify_from_argmax`.
    """
    bonus_token_ids, target_argmax_warm = spec_bonus_and_target_argmax(
        dummy_logits,
        bonus_logits_indices,
        target_logits_indices,
    )
    if runner._greedy_head_owner is not None:
        return bonus_token_ids, None
    out = warmup_greedy_verify_from_argmax(
        runner,
        draft_token_ids=draft_token_ids,
        draft_lengths=draft_lengths,
        bonus_token_ids=bonus_token_ids,
        target_argmax=target_argmax_warm,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
        warm_accept_u=warm_accept_u,
        warm_draft_flags=warm_draft_flags,
    )
    return bonus_token_ids, out


def warmup_greedy_verify_dense_fallback(
    runner: TPUModelRunner,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    target_logits: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    warm_accept_u: torch.Tensor,
    warm_draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Warm up ``_greedy_rejection_sample_with_segment`` using gathered
    ``target_logits`` (used when grammar or chunk processors require dense logits)."""
    sampler = runner.rejection_sampler
    assert sampler is not None
    return sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=draft_lengths,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
        accept_u=(warm_accept_u if sampler.synthetic_mode else None),
        draft_flags=warm_draft_flags,
    )
