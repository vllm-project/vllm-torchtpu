# Copyright 2025 Google LLC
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
"""Torch-based rejection sampler for speculative decoding on TPU."""

from typing import TYPE_CHECKING

import torch

from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    SAMPLING_EPS,
    apply_top_k_top_p_probs_and_mask,
    gumbel_noise_from_uniform,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.structured_decoding.gaad import DRAFT_FLAG_GRAMMAR

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

logger = init_logger(__name__)


# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copied from vLLM v0.33.0 vllm/v1/spec_decode/utils.py, which v0.34.0 deletes;
# its successor lives in Model Runner V2's GPU rejection sampler.
def unconditional_to_conditional_rates(rates: list[float]) -> list[float]:
    """Convert per-position unconditional rates to per-position conditional
    rates for the early-terminating rejection loop (c_i = p_i / p_{i-1})."""
    return [p / q if q > 0.0 else 0.0 for p, q in zip(rates, [1.0, *rates[:-1]])]


# Placeholder token ID for rejected tokens
PLACEHOLDER_TOKEN_ID = -1
# Keep temperature scaling defined for greedy rows in mixed batches.
TEMPERATURE_EPS = 1e-9


class RejectionSampler:
    """Torch-based rejection sampler for speculative decoding on TPU."""

    def __init__(
        self,
        speculative_config: "SpeculativeConfig | None" = None,
        device: torch.device | None = None,
    ):
        self.synthetic_conditional_rates: torch.Tensor | None = None
        if (
            speculative_config is not None
            and speculative_config.rejection_sample_method == "synthetic"
        ):
            rates = speculative_config.synthetic_acceptance_rates
            assert rates is not None
            self.synthetic_conditional_rates = torch.tensor(
                unconditional_to_conditional_rates(rates),
                dtype=torch.float32,
                device=device,
            )
        self.synthetic_mode = self.synthetic_conditional_rates is not None

    def __call__(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        draft_flags: torch.Tensor | None = None,
        apply_top_k: bool = True,
        apply_top_p: bool = True,
    ) -> torch.Tensor:
        return self.forward(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens,
            target_logits=target_logits,
            bonus_token_ids=bonus_token_ids,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=max_draft_tokens,
            temperatures=temperatures,
            top_k=top_k,
            top_p=top_p,
            accept_u=accept_u,
            recover_u=recover_u,
            do_sampling=do_sampling,
            topk_candidates=topk_candidates,
            target_argmax=target_argmax,
            apply_topk_topp=apply_topk_topp,
            draft_probs=draft_probs,
            draft_flags=draft_flags,
            apply_top_k=apply_top_k,
            apply_top_p=apply_top_p,
        )

    def forward(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor | None,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor | None = None,
        top_k: torch.Tensor | None = None,
        top_p: torch.Tensor | None = None,
        accept_u: torch.Tensor | None = None,
        recover_u: torch.Tensor | None = None,
        do_sampling: bool = False,
        topk_candidates: int = 0,
        target_argmax: torch.Tensor | None = None,
        apply_topk_topp: bool = True,
        draft_probs: torch.Tensor | None = None,
        draft_flags: torch.Tensor | None = None,
        apply_top_k: bool = True,
        apply_top_p: bool = True,
    ) -> torch.Tensor:
        """Performs rejection sampling for speculative decoding.

        This function is intended to be torch.compiled for efficiency on TPU.

        Args:
          draft_token_ids: The token IDs from the draft model.
          num_draft_tokens: The number of draft tokens per sequence in the batch.
          target_logits: The logits from the target model.
          bonus_token_ids: The bonus token IDs to append if all draft tokens are
            accepted.
          segment_ids: Segment IDs to group tokens by batch item.
          group_indices: Indices within each segment.
          max_draft_tokens: The maximum number of draft tokens.
          temperatures: Per-draft-token temperatures, padded to target_logits.
          top_k: Per-draft-token top-k values, padded to target_logits.
          top_p: Per-draft-token top-p values, padded to target_logits.
          accept_u: Uniform random values for draft accept/reject decisions.
          recover_u: Uniform random values used to sample recovered tokens.
          do_sampling: Whether to use probabilistic rejection sampling. False
            keeps the existing greedy rejection path.
          topk_candidates: Candidate vocab blocks for small top-k; 0 searches
            the full vocab. See `apply_top_k_top_p_candidates`.
          target_argmax: The target's greedy token per row, standing in for
            target_logits on the greedy path (TPU_GREEDY_TOP_TOKENS).
          apply_topk_topp: False skips both top-k and top-p on the non-greedy
            path. Kept for callers that pass the combined switch.
          draft_probs: float32 distribution each draft token was sampled
            from (probabilistic drafting), shaped like target_logits. None
            treats the draft as one-hot (greedy drafting). Used by the
            non-greedy path; the greedy and synthetic decisions ignore it.
          draft_flags: int32 per-draft-token provenance, shaped like
            draft_token_ids (the DRAFT_FLAG_* values in
            structured_decoding/gaad.py). A GRAMMAR draft is accepted without
            comparing it with the target; a rejected draft ahead of it still
            rejects it. None treats every draft as MODEL.
          apply_top_k: False skips the top-k bisection (when ``no_top_k``).
          apply_top_p: False skips the top-p bisection (when ``no_top_p``).

        Returns:
          A tensor of shape [batch_size, max_draft_tokens + 1] containing the
          accepted tokens and bonus tokens, padded with PLACEHOLDER_TOKEN_ID.
        """
        if do_sampling:
            if target_argmax is not None or target_logits is None:
                raise ValueError(
                    "Non-greedy rejection sampling needs target_logits, not "
                    "target_argmax."
                )
            if (
                temperatures is None
                or top_k is None
                or top_p is None
                or accept_u is None
                or recover_u is None
            ):
                raise ValueError(
                    "Non-greedy rejection sampling requires temperatures, "
                    "top_k, top_p, accept_u, and recover_u."
                )
            # Checked eagerly: a mismatched q otherwise fails inside the
            # compiled graph with an opaque tracing error, or, e.g. [rows, 1],
            # broadcasts in p - q and returns wrong tokens.
            if draft_probs is not None and draft_probs.shape != target_logits.shape:
                raise ValueError(
                    f"draft_probs shape {tuple(draft_probs.shape)} does not "
                    f"match target_logits shape {tuple(target_logits.shape)}."
                )
            if draft_probs is not None and self.synthetic_mode:
                # As upstream, the synthetic schedule decides acceptance; q
                # only shapes the recovery distribution.
                logger.warning_once(
                    "Synthetic rejection sampling ignores draft_probs for the "
                    "accept decision."
                )
            eff_top_k = apply_topk_topp and apply_top_k
            eff_top_p = apply_topk_topp and apply_top_p
            return _random_rejection_sample_with_segment(
                draft_token_ids,
                target_logits,
                num_draft_tokens,
                bonus_token_ids,
                segment_ids,
                group_indices,
                max_draft_tokens,
                temperatures,
                top_k,
                top_p,
                accept_u,
                recover_u,
                self.synthetic_conditional_rates,
                self.synthetic_mode,
                topk_candidates,
                eff_top_k,
                eff_top_p,
                draft_probs,
                draft_flags,
            )
        if draft_probs is not None:
            # As upstream, greedy verification is an argmax match; q plays no
            # part, and computing it for an all-greedy batch is wasted work.
            logger.warning_once(
                "draft_probs passed to the greedy rejection path is ignored."
            )
        if self.synthetic_mode and accept_u is None:
            raise ValueError("Synthetic rejection sampling requires accept_u.")
        if target_argmax is not None:
            return _greedy_rejection_sample_from_argmax(
                draft_token_ids,
                target_argmax,
                num_draft_tokens,
                bonus_token_ids,
                segment_ids,
                group_indices,
                max_draft_tokens,
                accept_u,
                self.synthetic_conditional_rates,
                self.synthetic_mode,
                draft_flags,
            )
        if target_logits is None:
            raise ValueError(
                "Greedy rejection sampling needs target_logits or target_argmax."
            )
        return _greedy_rejection_sample_with_segment(
            draft_token_ids,
            target_logits,
            num_draft_tokens,
            bonus_token_ids,
            segment_ids,
            group_indices,
            max_draft_tokens,
            accept_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
            draft_flags,
        )

    def forward_fused_logits(
        self,
        *,
        logits: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        row_temperatures: torch.Tensor,
        row_top_k: torch.Tensor,
        row_top_p: torch.Tensor,
        accept_u: torch.Tensor,
        recover_u: torch.Tensor,
        topk_candidates: int = 0,
        apply_top_k: bool = True,
        apply_top_p: bool = True,
    ) -> torch.Tensor:
        """Non-greedy bonus + target verification directly on ``logits [R, V]``.

        Avoids copying ``logits`` through ``spec_gather_bonus_and_target_logits``
        and runs top-k/top-p/softmax once over the ``R`` verify rows instead of
        separate ``B``-row bonus and ``R``-row target dispatches.
        """
        return _random_rejection_sample_fused_logits(
            logits,
            bonus_logits_indices,
            target_logits_indices,
            draft_token_ids,
            num_draft_tokens,
            segment_ids,
            group_indices,
            max_draft_tokens,
            row_temperatures,
            row_top_k,
            row_top_p,
            accept_u,
            recover_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
            topk_candidates,
            apply_top_k,
            apply_top_p,
        )

    def forward_precomputed(
        self,
        *,
        sampled_tokens: torch.Tensor,
        draft_probs: torch.Tensor,
        recovered_tokens: torch.Tensor,
        greedy_tokens: torch.Tensor,
        bonus_logits_indices: torch.Tensor,
        target_logits_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor,
        accept_u: torch.Tensor,
    ) -> torch.Tensor:
        """Non-greedy verification from per-row precomputed tokens and probs."""
        return _precomputed_rejection_sample(
            sampled_tokens,
            draft_probs,
            recovered_tokens,
            greedy_tokens,
            bonus_logits_indices,
            target_logits_indices,
            draft_token_ids,
            num_draft_tokens,
            segment_ids,
            group_indices,
            max_draft_tokens,
            temperatures,
            accept_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
        )


def _get_segment_info(num_draft_tokens: torch.Tensor, total_tokens: int):
    """Helper to create segment IDs and per-segment indices."""
    batch_size = num_draft_tokens.shape[0]
    device = num_draft_tokens.device

    # segment_ids assigns a unique ID to each token.
    # In Torch, we can use repeat_interleave.
    segment_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        num_draft_tokens,
    )

    # group_indices creates a within-segment index for each token.
    # E.g., [0, 1, 2, 0, 1, 0, 1, 2, 3] for sequences [3, 2, 4].
    # We can use cumsum and subtraction.
    cum_draft_tokens = torch.cumsum(num_draft_tokens, dim=0)
    segment_starts = torch.cat(
        [
            torch.zeros(1, dtype=num_draft_tokens.dtype, device=device),
            cum_draft_tokens[:-1],
        ]
    )
    broadcast_starts = torch.repeat_interleave(segment_starts, num_draft_tokens)
    group_indices = (torch.arange(total_tokens, device=device) - broadcast_starts).to(
        torch.int32
    )
    return segment_ids, group_indices


@helper_compile("greedy_rejection_sample_with_segment")
def _greedy_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized greedy speculative decoding validation in Torch."""
    return _greedy_rejection_sample(
        draft_token_ids,
        torch.argmax(target_logits, dim=-1).to(torch.int32),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
        draft_flags,
    )


@helper_compile("greedy_rejection_sample_from_argmax")
def _greedy_rejection_sample_from_argmax(
    draft_token_ids: torch.Tensor,
    target_argmax: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Greedy validation from the target's argmax tokens, without logits."""
    return _greedy_rejection_sample(
        draft_token_ids,
        target_argmax.to(torch.int32),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
        draft_flags,
    )


def _greedy_rejection_sample(
    draft_token_ids: torch.Tensor,
    target_logits_argmax: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int32)

    # Find the first mismatch index per segment using matrix masking.
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    # Only declared draft slots may participate in rejection sampling.
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )

    # Large value for positions with no mismatches
    # Create an array where mismatched positions hold their `group_index`
    # and matched positions hold a large value.
    large_value = total_tokens

    if total_tokens > 0:
        if synthetic_mode:
            if accept_u is None or synthetic_conditional_rates is None:
                raise ValueError(
                    "synthetic rejection sampling requires accept_u and "
                    "synthetic_conditional_rates"
                )
            conditional_rates = synthetic_conditional_rates[
                group_indices.to(torch.int64)
            ]
            accepted = (accept_u < conditional_rates) & (draft_token_ids >= 0)
        else:
            # A -1 (grammar-invalidated) draft never equals an argmax token.
            accepted = draft_token_ids == target_logits_argmax
        if draft_flags is not None:
            is_grammar = (draft_flags.to(device) == DRAFT_FLAG_GRAMMAR) & (
                draft_token_ids >= 0
            )
            accepted = is_grammar | accepted
        mismatch_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )

        masked_mismatch_indices = torch.where(
            match_mask,
            mismatch_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_mismatch_idx_per_segment = torch.min(
            masked_mismatch_indices, dim=1
        ).values
    else:
        first_mismatch_idx_per_segment = torch.full(
            (batch_size,), large_value, dtype=torch.int32, device=device
        )

    # Step 3: Broadcast Mismatch Info and Generate Main Token Output
    if total_tokens > 0:
        # Clamp padding segment sentinels for a safe gather.
        safe_segment_ids = segment_ids.clamp(min=0, max=batch_size - 1)
        first_mismatch_idx_broadcast = first_mismatch_idx_per_segment[safe_segment_ids]

        before_mismatch = valid_slot_mask & (
            group_indices < first_mismatch_idx_broadcast
        )
        at_mismatch = valid_slot_mask & (group_indices == first_mismatch_idx_broadcast)
        main_tokens = torch.where(
            before_mismatch,
            draft_token_ids,
            torch.where(
                at_mismatch,
                target_logits_argmax,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    # Step 4: Handle Bonus Tokens
    all_accepted = first_mismatch_idx_per_segment == large_value
    no_draft_tokens = num_draft_tokens == 0
    should_get_bonus = all_accepted | no_draft_tokens

    # Step 5: Arrange into a [batch_size, max_draft_tokens + 1] matrix
    # Route padding positions to an extra sink row for a safe scatter.
    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )

    # Ensure all indices are uniformly int64 to prevent stablehlo.concatenate
    # type errors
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

    # Place main tokens at their exact per-request positions
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    # Place bonus tokens immediately after the accepted draft sequence
    # ONLY if all tokens were accepted or there were no draft tokens.
    # If a mismatch occurred at k, the request's selected_tokens[k] already
    # contains target_logits_argmax[k].
    accepted_count = torch.where(
        first_mismatch_idx_per_segment == large_value,
        num_draft_tokens,
        first_mismatch_idx_per_segment,
    ).to(torch.int64)

    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count

    return selected_tokens[:batch_size]


def _assemble_rejection_tokens(
    accepted: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """Assembles ``[batch_size, max_draft_tokens + 1]`` from per-slot decisions."""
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


@helper_compile("random_rejection_sample_with_segment")
def _random_rejection_sample_with_segment(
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
    apply_top_k: bool = True,
    apply_top_p: bool = True,
    draft_probs: torch.Tensor | None = None,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch.

    With `draft_probs` (the distribution q each draft token x was sampled
    from) this is standard speculative sampling: accept iff u < p(x) / q(x),
    recover from the residual max(0, p - q). Without it the draft is treated
    as one-hot at x: accept iff u < p(x), recover from p with x removed.
    Both are exact for the target distribution p.
    """
    device = draft_token_ids.device
    vocab_size = target_logits.shape[-1]

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    is_greedy = temperatures.squeeze(-1) == 0
    target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)

    # Temperature scaling cannot resolve greedy ties; greedy decisions below
    # use the original logits' first argmax, as in the all-greedy path.
    scaled_logits = target_logits.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    target_probs, target_kept = apply_top_k_top_p_probs_and_mask(
        scaled_logits,
        top_k,
        top_p,
        topk_candidates,
        apply_top_k=apply_top_k,
        apply_top_p=apply_top_p,
    )

    # Accept test is the Leviathan ratio min(1, p(x) / q(x)).
    # Greedy drafting (draft_probs None) has q one-hot at the drafted token
    # x, so the ratio collapses to p(x). Accept iff u < p(x): torch.rand can
    # return exactly 0.0, and u <= p(x) would then accept a token with
    # p(x) == 0, e.g. one top-k masked out. With draft_probs the same test
    # reads u * q(x) < p(x); q(x) == 0 (a draft q could not have produced)
    # rejects rather than divide by zero, as upstream does.
    target_token_probs = target_probs.gather(
        -1, safe_draft_token_ids.unsqueeze(-1)
    ).squeeze(-1)
    if draft_probs is not None:
        draft_token_probs = draft_probs.gather(
            -1, safe_draft_token_ids.unsqueeze(-1)
        ).squeeze(-1)
        random_accept = (draft_token_probs > 0) & (
            accept_u * draft_token_probs < target_token_probs
        )
    else:
        random_accept = accept_u < target_token_probs
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            random_accept,
        )
    if draft_flags is not None:
        is_grammar = draft_flags.to(device) == DRAFT_FLAG_GRAMMAR
        accepted = is_grammar | accepted
    accepted = accepted & valid_draft_token_ids

    # On rejection, resample in log-space via Gumbel-max so peaked low-temp
    # residuals never flush to zero under float32 FTZ. Placeholder drafts have
    # no q mass to subtract, so their recovery distribution remains full target.
    gumbel = gumbel_noise_from_uniform(recover_u)
    neg_inf = torch.tensor(float("-inf"), dtype=scaled_logits.dtype, device=device)
    if draft_probs is not None:
        recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(target_probs - draft_probs.to(target_probs.dtype), min=0.0),
            target_probs,
        )
        has_pos = recovered_dist > 0
        tiny = torch.finfo(target_probs.dtype).tiny
        rec_scores = torch.where(
            has_pos,
            torch.log(recovered_dist.clamp(min=tiny)) + gumbel,
            neg_inf,
        )
        has_recovery_mass = torch.any(has_pos, dim=-1)
    else:
        # Compare column iota instead of materializing an [R, V] one-hot bool
        # tensor so XLA fuses the mask directly into the recovery argmax.
        cols = torch.arange(vocab_size, device=device, dtype=torch.int64).unsqueeze(0)
        draft_token_mask = (
            cols == safe_draft_token_ids.unsqueeze(-1)
        ) & valid_draft_token_ids.unsqueeze(-1)
        rec_kept = target_kept & ~draft_token_mask
        rec_scores = torch.where(rec_kept, scaled_logits + gumbel, neg_inf)
        has_recovery_mass = torch.any(rec_kept, dim=-1)
    recovered_token_ids = torch.argmax(rec_scores, dim=-1).to(torch.int32)
    # Greedy rows recover the target argmax. Synthetic rejection can also leave
    # a random row with no residual mass: its target is one-hot at the draft,
    # so the draft is that row's unique argmax, which it recovers as well.
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )
    return _assemble_rejection_tokens(
        accepted,
        recovered_token_ids,
        draft_token_ids,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


@helper_compile("random_rejection_sample_fused_logits")
def _random_rejection_sample_fused_logits(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    row_temperatures: torch.Tensor,
    row_top_k: torch.Tensor,
    row_top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int = 0,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
) -> torch.Tensor:
    """Fused bonus sampling + target rejection directly on raw verify logits.

    Assumes real bonus rows and declared target rows are disjoint in ``logits``
    (guaranteed by ``SpeculativeDecodingManager.get_spec_decode_metadata``):
    target rows mask out their drafted token before Gumbel-max while bonus rows
    leave all kept tokens unmasked, so one ``[R, V]`` pass produces both bonus
    tokens and recovered target tokens without copying ``logits``.
    """
    num_rows, vocab_size = logits.shape
    batch_size = num_draft_tokens.shape[0]
    device = logits.device

    draft_token_ids = draft_token_ids.to(torch.int64)
    target_idx_i64 = target_logits_indices.to(torch.int64)
    bonus_idx_i64 = bonus_logits_indices.to(torch.int64)
    logits_argmax = torch.argmax(logits, dim=-1).to(torch.int32)

    row_is_greedy = row_temperatures.squeeze(-1) <= SAMPLING_EPS
    safe_row_temps = torch.where(
        row_temperatures.to(torch.float32) <= SAMPLING_EPS,
        torch.ones_like(row_temperatures, dtype=torch.float32),
        row_temperatures.to(torch.float32),
    )
    scaled_logits = logits.to(torch.float32) / safe_row_temps
    row_probs, row_kept = apply_top_k_top_p_probs_and_mask(
        scaled_logits,
        row_top_k,
        row_top_p,
        topk_candidates,
        apply_top_k=apply_top_k,
        apply_top_p=apply_top_p,
    )

    # Scatter valid draft token ids to their target rows; bonus and padding
    # rows stay PLACEHOLDER_TOKEN_ID (-1) so they sample from the full row_kept.
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    row_draft_ids = torch.full(
        (num_rows + 1,), PLACEHOLDER_TOKEN_ID, dtype=torch.int64, device=device
    )
    scatter_rows = torch.where(
        valid_slot_mask,
        target_idx_i64,
        torch.full_like(target_idx_i64, num_rows),
    )
    row_draft_ids[scatter_rows] = draft_token_ids
    row_draft_ids = row_draft_ids[:num_rows]

    valid_row_draft = row_draft_ids >= 0
    safe_row_draft = row_draft_ids.clamp(min=0)
    row_draft_probs = row_probs.gather(-1, safe_row_draft.unsqueeze(-1)).squeeze(-1)

    cols = torch.arange(vocab_size, device=device, dtype=torch.int64).unsqueeze(0)
    draft_mask = (cols == safe_row_draft.unsqueeze(-1)) & valid_row_draft.unsqueeze(-1)
    sample_kept = row_kept & ~draft_mask
    gumbel = gumbel_noise_from_uniform(recover_u)
    neg_inf = torch.tensor(float("-inf"), dtype=scaled_logits.dtype, device=device)
    sample_scores = torch.where(sample_kept, scaled_logits + gumbel, neg_inf)
    picked_tokens = torch.argmax(sample_scores, dim=-1).to(torch.int32)
    has_mass = torch.any(sample_kept, dim=-1)
    picked_tokens = torch.where(row_is_greedy | ~has_mass, logits_argmax, picked_tokens)

    bonus_token_ids = picked_tokens[bonus_idx_i64]
    recovered_token_ids = picked_tokens[target_idx_i64]
    target_logits_argmax = logits_argmax[target_idx_i64]
    target_token_probs = row_draft_probs[target_idx_i64]
    target_is_greedy = row_is_greedy[target_idx_i64]

    valid_draft_token_ids = draft_token_ids >= 0
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            target_is_greedy,
            draft_token_ids == target_logits_argmax,
            accept_u < target_token_probs,
        )
    accepted = accepted & valid_draft_token_ids
    return _assemble_rejection_tokens(
        accepted,
        recovered_token_ids,
        draft_token_ids,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


@helper_compile("precomputed_rejection_sample")
def _precomputed_rejection_sample(
    sampled_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    recovered_tokens: torch.Tensor,
    greedy_tokens: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    req_temperatures: torch.Tensor,
    accept_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> torch.Tensor:
    """Assembles rejection output from per-row precomputed samples & probs."""
    batch_size = num_draft_tokens.shape[0]
    target_idx_i64 = target_logits_indices.to(torch.int64)
    bonus_idx_i64 = bonus_logits_indices.to(torch.int64)
    bonus_token_ids = sampled_tokens[bonus_idx_i64].to(torch.int32)
    target_draft_probs = draft_probs[target_idx_i64]
    recovered_token_ids = recovered_tokens[target_idx_i64].to(torch.int32)
    target_greedy = greedy_tokens[target_idx_i64].to(torch.int32)

    draft_i64 = draft_token_ids.to(torch.int64)
    valid_draft = draft_i64 >= 0
    safe_seg = segment_ids.clamp(min=0, max=batch_size - 1)
    slot_temps = req_temperatures[safe_seg].squeeze(-1)
    is_greedy = slot_temps <= SAMPLING_EPS
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_i64 == target_greedy.to(torch.int64),
            accept_u < target_draft_probs,
        )
    accepted = accepted & valid_draft
    return _assemble_rejection_tokens(
        accepted,
        recovered_token_ids,
        draft_i64,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
