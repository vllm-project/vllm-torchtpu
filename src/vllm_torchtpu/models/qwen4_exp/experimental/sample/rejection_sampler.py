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
"""Non-greedy rejection sampling of the served reference: the full-vocab and
candidates-only (VLLM_TPU_SAMPLER_CANDIDATES_ONLY) target distributions and
the candidate verify output assembly. Same code as the reference
``rejection_sampler``; the fused verify program (``runner/verify.py``) traces
``_random_rejection_sample_impl`` inside its own graph."""

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.models.qwen4_exp.experimental.sample.top_k_top_p import (
    blocked_argmax,
    first_argmax_ids,
    top_k_top_p_candidate_logits,
)


def _random_rejection_sample_impl(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int = 0,
    candidates_only: bool = False,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch."""
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    is_greedy = temperatures.squeeze(-1) == 0
    if candidates_only and topk_candidates > 0:
        target_dist = _candidate_target_dist
    else:
        target_dist = _full_vocab_target_dist
    (
        target_logits_argmax,
        target_token_probs,
        recovered_token_ids,
        has_recovery_mass,
    ) = target_dist(
        draft_token_ids,
        target_logits,
        temperatures,
        top_k,
        top_p,
        recover_u,
        topk_candidates,
    )
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            accept_u < target_token_probs,
        )
    accepted = accepted & valid_draft_token_ids
    # Greedy rows recover the target argmax. Synthetic rejection can also leave
    # a random row with no residual mass: its target is one-hot at the draft,
    # so the draft is that row's unique argmax, which it recovers as well.
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,),
            large_value,
            dtype=torch.int32,
            device=device,
        )

    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[
            safe_segment_ids
        ]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        num_draft_tokens,
        first_rejection_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


def _full_vocab_target_dist(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    topk_candidates: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The target-side quantities of `_random_rejection_sample_impl` over the
    full vocab: (target argmax, p(draft), recovered token, has recovery
    mass)."""
    device = draft_token_ids.device
    vocab_size = target_logits.shape[-1]
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)

    # Temperature scaling cannot resolve greedy ties; greedy decisions below
    # use the original logits' first argmax, as in the all-greedy path.
    scaled_logits = target_logits.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
    target_probs = torch.softmax(masked_logits, dim=-1)

    # Accept test is the Leviathan ratio min(1, p(x) / q(x))
    # Our draft is greedy for now, so for q: drafted token
    # x (q(x) == 1, 0 elsewhere) and the ratio collapses to p(x).
    # Accept iff u < p(x): torch.rand can return exactly 0.0, and u <= p(x)
    # would then accept a token with p(x) == 0, e.g. one top-k masked out.
    target_token_probs = target_probs.gather(
        -1, safe_draft_token_ids.unsqueeze(-1)
    ).squeeze(-1)

    # On rejection, resample from the residual max(0, p - q). With q a delta at
    # x, subtracting q only touches entry x, so the residual is just p with the
    # drafted token zeroed out.
    draft_token_mask = torch.nn.functional.one_hot(
        safe_draft_token_ids, num_classes=vocab_size
    ).to(torch.bool)
    # Placeholder drafts have no q mass to subtract, so their recovery
    # distribution remains the full target distribution. In particular, do
    # not let the safe clamp above accidentally mask vocabulary token 0.
    draft_token_mask = draft_token_mask & valid_draft_token_ids.unsqueeze(-1)
    recovered_dist = torch.where(
        draft_token_mask,
        torch.tensor(0.0, dtype=target_probs.dtype, device=device),
        target_probs,
    )
    recover_u = torch.clamp(
        recover_u,
        min=torch.finfo(target_probs.dtype).tiny,
        max=1.0 - torch.finfo(target_probs.dtype).eps,
    )
    exp_noise = -torch.log(recover_u)
    recovered_token_ids = torch.argmax(
        recovered_dist / (exp_noise + torch.finfo(target_probs.dtype).tiny),
        dim=-1,
    ).to(torch.int32)
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    return (
        target_logits_argmax,
        target_token_probs,
        recovered_token_ids,
        has_recovery_mass,
    )


def _candidate_target_dist(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    topk_candidates: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`_full_vocab_target_dist` evaluated on the top-k candidate entries only
    (VLLM_TPU_SAMPLER_CANDIDATES_ONLY).

    The full-vocab masked logits are -1e12 outside the candidates, so their
    probabilities are exactly 0 there: p(draft), the residual and its
    exponential-race argmax (smallest id on ties) only need the candidates and
    the same uniforms read at the candidate ids. The softmax normalizer sums
    the same terms in a different order, so probabilities can differ in the
    last bit. The target argmax is the exact first full-row argmax.
    """
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    target_logits_argmax = blocked_argmax(target_logits).to(torch.int32)
    denominators = temperatures.to(torch.float32) + TEMPERATURE_EPS
    ids, masked_logits = top_k_top_p_candidate_logits(
        target_logits,
        lambda x: x.to(torch.float32) / denominators,
        top_k,
        top_p,
        topk_candidates,
    )
    target_probs = torch.softmax(masked_logits, dim=-1)
    zero = torch.zeros_like(target_probs)
    is_draft = ids == safe_draft_token_ids.unsqueeze(-1)
    # At most one candidate is the draft; a draft outside them has p == 0.
    target_token_probs = torch.where(is_draft, target_probs, zero).sum(dim=-1)
    recovered_dist = torch.where(
        is_draft & valid_draft_token_ids.unsqueeze(-1), zero, target_probs
    )
    recover_u = torch.clamp(
        torch.gather(recover_u, 1, ids),
        min=torch.finfo(target_probs.dtype).tiny,
        max=1.0 - torch.finfo(target_probs.dtype).eps,
    )
    exp_noise = -torch.log(recover_u)
    recovered_token_ids = first_argmax_ids(
        recovered_dist / (exp_noise + torch.finfo(target_probs.dtype).tiny), ids
    ).to(torch.int32)
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    return (
        target_logits_argmax,
        target_token_probs,
        recovered_token_ids,
        has_recovery_mass,
    )


# Candidate verify (VLLM_TPU_CANDIDATE_SAMPLING, PR #2821 049bb029b): the tail
# of _random_rejection_sample_impl as a function of per-slot decisions.
def assemble_rejection_output(
    accepted: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """[batch_size, max_draft_tokens + 1] tokens from per-slot decisions.

    accepted / recovered_token_ids: per draft slot, whether the draft passed
    and the token that replaces it at the first rejection.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,),
            large_value,
            dtype=torch.int32,
            device=device,
        )

    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[
            safe_segment_ids
        ]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        segment_ids,
        torch.full_like(segment_ids, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, group_indices, torch.zeros_like(group_indices)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        num_draft_tokens,
        first_rejection_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


def assemble_rejection_output_dense(
    accepted: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """``assemble_rejection_output`` as compare-and-reduce over [batch, slots]
    and [batch, columns, slots] instead of index gathers and scatters, for
    metadata where each (segment, group) of a declared slot is unique (the
    spec-decode layout). On the TPU each gather or scatter of a few int32 is
    its own HBM round trip; these fuse into a few small reductions."""
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    if total_tokens == 0:
        return assemble_rejection_output(
            accepted,
            recovered_token_ids,
            draft_token_ids,
            num_draft_tokens,
            bonus_token_ids,
            segment_ids,
            group_indices,
            max_draft_tokens,
        )
    device = draft_token_ids.device
    segment_ids = segment_ids.to(torch.int32)
    group_indices = group_indices.to(torch.int32)
    num_draft = num_draft_tokens.to(torch.int32)
    batch = torch.arange(batch_size, dtype=torch.int32, device=device)
    match = segment_ids[None, :] == batch[:, None]  # [B, T]
    declared = match & (group_indices[None, :] < num_draft[:, None])
    valid_slot_mask = declared.any(dim=0)
    large = torch.tensor(total_tokens, dtype=torch.int32, device=device)
    rejection = torch.where(valid_slot_mask & ~accepted, group_indices, large)
    first_rejection = torch.where(match, rejection[None, :], large).amin(dim=1)
    # first_rejection[segment clamped into the batch], as the gather reads it.
    owner = segment_ids.clamp(min=0, max=batch_size - 1)[None, :] == batch[:, None]
    int_min = torch.iinfo(torch.int32).min
    first_rejection_at = torch.where(owner, first_rejection[:, None], int_min).amax(0)
    before_rejection = valid_slot_mask & (group_indices < first_rejection_at)
    at_rejection = valid_slot_mask & (group_indices == first_rejection_at)
    placeholder = torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device)
    main_tokens = torch.where(
        before_rejection,
        draft_token_ids.to(torch.int32),
        torch.where(at_rejection, recovered_token_ids.to(torch.int32), placeholder),
    )
    columns = torch.arange(max_draft_tokens + 1, dtype=torch.int32, device=device)
    slot_at = (
        valid_slot_mask[None, None, :]
        & match[:, None, :]
        & (group_indices[None, None, :] == columns[None, :, None])
    )  # [B, K + 1, T]
    selected = torch.where(
        slot_at.any(dim=2),
        torch.where(slot_at, main_tokens[None, None, :], int_min).amax(dim=2),
        placeholder,
    )
    all_accepted = first_rejection == large
    should_get_bonus = all_accepted | (num_draft == 0)
    accepted_count = torch.where(all_accepted, num_draft, first_rejection)
    bonus_here = should_get_bonus[:, None] & (
        columns[None, :] == accepted_count[:, None]
    )
    return torch.where(bonus_here, bonus_token_ids.to(torch.int32)[:, None], selected)


@tpu_compile
def candidate_rejection_output(
    accepted: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """``assemble_rejection_output`` for the int32 decisions of the candidate
    verify program (layers/core/candidate_sampling.py)."""
    return assemble_rejection_output(
        accepted != 0,
        recovered_token_ids,
        draft_token_ids,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
