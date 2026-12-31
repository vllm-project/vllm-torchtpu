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

from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm_torchtpu.compilation.helper_cache import helper_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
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


class SparseDraftProbs(NamedTuple):
    """Sparse draft distribution `q` as `k` `(token_id, mass)` pairs.

    `token_ids` (`int32`/`int64`) and `probs` (`float32`) have shape `[rows, k]`.
    Ids outside `[0, vocab)` carry no mass; duplicate ids add up.
    """

    token_ids: torch.Tensor
    probs: torch.Tensor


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
        draft_probs: torch.Tensor | SparseDraftProbs | None = None,
        draft_flags: torch.Tensor | None = None,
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
        draft_probs: torch.Tensor | SparseDraftProbs | None = None,
        draft_flags: torch.Tensor | None = None,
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
            target_logits on the greedy path (TPU_GREEDY_TOP_TOKENS or
            spec_bonus_and_target_argmax).
          apply_topk_topp: False skips `apply_top_k_top_p` on the non-greedy
            path. The caller passes False only when no request sets top-k or
            top-p, where the two vocabulary searches are the identity. A
            separate graph.
          draft_probs: Draft distribution q each draft token was sampled from
            (probabilistic drafting), either a dense float32 tensor shaped like
            target_logits or a `SparseDraftProbs` `(token_ids, probs)` pair
            shaped `[rows, k]`. None treats the draft as one-hot (greedy
            drafting). Used by the non-greedy path; the greedy and synthetic
            decisions ignore it.
          draft_flags: int32 per-draft-token provenance, shaped like
            draft_token_ids (the DRAFT_FLAG_* values in
            structured_decoding/gaad.py). A GRAMMAR draft is accepted without
            comparing it with the target; a rejected draft ahead of it still
            rejects it. None treats every draft as MODEL.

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
            dense_draft_probs: torch.Tensor | None = None
            draft_prob_token_ids: torch.Tensor | None = None
            draft_prob_values: torch.Tensor | None = None
            if isinstance(draft_probs, SparseDraftProbs):
                cand_ids, cand_probs = draft_probs
                if (
                    cand_ids.dim() != 2
                    or cand_probs.dim() != 2
                    or cand_ids.shape != cand_probs.shape
                    or cand_ids.shape[0] != target_logits.shape[0]
                ):
                    raise ValueError(
                        "Sparse draft_probs fields token_ids "
                        f"{tuple(cand_ids.shape)} and probs "
                        f"{tuple(cand_probs.shape)} must both be 2-D [rows, k] "
                        f"with rows matching target_logits "
                        f"({target_logits.shape[0]})."
                    )
                if (
                    cand_ids.dtype not in (torch.int32, torch.int64)
                    or cand_probs.dtype != torch.float32
                ):
                    raise ValueError(
                        "Sparse draft_probs requires int32/int64 token_ids and "
                        f"float32 probs, got {cand_ids.dtype} and "
                        f"{cand_probs.dtype}."
                    )
                # Pass fields separately so compiled attribute reads cannot
                # widen sliced views to their whole backing buffers.
                draft_prob_token_ids = cand_ids
                draft_prob_values = cand_probs
            elif draft_probs is not None:
                if draft_probs.shape != target_logits.shape:
                    raise ValueError(
                        f"draft_probs shape {tuple(draft_probs.shape)} does not "
                        f"match target_logits shape {tuple(target_logits.shape)}."
                    )
                dense_draft_probs = draft_probs
            if draft_probs is not None and self.synthetic_mode:
                # As upstream, the synthetic schedule decides acceptance; q
                # only shapes the recovery distribution.
                logger.warning_once(
                    "Synthetic rejection sampling ignores draft q for the "
                    "accept decision."
                )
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
                apply_topk_topp,
                dense_draft_probs,
                draft_flags,
                draft_prob_token_ids,
                draft_prob_values,
            )
        if draft_probs is not None:
            # As upstream, greedy verification is an argmax match; q plays no
            # part, and computing it for an all-greedy batch is wasted work.
            logger.warning_once(
                "draft q passed to the greedy rejection path is ignored."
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


def _draft_token_probs(
    draft_probs: torch.Tensor | SparseDraftProbs,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Return q(x) for dense or sparse `draft_probs` at in-vocab `token_ids`."""
    if isinstance(draft_probs, SparseDraftProbs):
        cand_ids = draft_probs.token_ids.to(torch.int64)
        cand_probs = draft_probs.probs
        return torch.where(
            cand_ids == token_ids.unsqueeze(-1),
            cand_probs,
            torch.zeros((), dtype=cand_probs.dtype, device=cand_probs.device),
        ).sum(dim=-1)
    return draft_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)


def _subtract_draft_probs(
    dist: torch.Tensor,
    draft_probs: torch.Tensor | SparseDraftProbs,
    valid_draft_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ``clamp(dist - q, min=0)`` for dense or sparse ``draft_probs``.

    When ``valid_draft_token_ids`` is given, invalid (placeholder) rows keep
    ``dist`` unchanged: sparse zeroes their candidate masses before
    accumulation, and dense selects ``dist`` with ``torch.where``.
    """
    if isinstance(draft_probs, SparseDraftProbs):
        vocab_size = dist.shape[-1]
        cand_ids = draft_probs.token_ids
        # Compare in int32 for the vocab-wide equality loop; mask int64
        # out-of-vocab ids first so narrowing cannot wrap into [0, vocab_size).
        if cand_ids.dtype != torch.int32:
            in_vocab = (cand_ids >= 0) & (cand_ids < vocab_size)
            cand_ids = torch.where(
                in_vocab, cand_ids, torch.full_like(cand_ids, -1)
            ).to(torch.int32)
        cand_probs = draft_probs.probs.to(dist.dtype)
        zero = torch.zeros((), dtype=dist.dtype, device=dist.device)
        if valid_draft_token_ids is not None:
            cand_probs = torch.where(
                valid_draft_token_ids.unsqueeze(-1), cand_probs, zero
            )
        # Accumulate q via broadcast equality rather than scatter_add: on TPU,
        # scatter_add lowers to SparseCore offload with extra [rows, vocab]
        # temporaries, while this loop fuses into the surrounding reductions.
        vocab_ids = torch.arange(
            vocab_size, device=dist.device, dtype=cand_ids.dtype
        ).unsqueeze(0)
        q_dense = torch.zeros_like(dist)
        for j in range(cand_ids.shape[-1]):
            q_dense = q_dense + torch.where(
                vocab_ids == cand_ids[:, j : j + 1],
                cand_probs[:, j : j + 1],
                zero,
            )
        return torch.clamp(dist - q_dense, min=0.0)
    residual = torch.clamp(dist - draft_probs.to(dist.dtype), min=0.0)
    if valid_draft_token_ids is not None:
        return torch.where(valid_draft_token_ids.unsqueeze(-1), residual, dist)
    return residual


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
    apply_topk_topp: bool = True,
    draft_probs: torch.Tensor | None = None,
    draft_flags: torch.Tensor | None = None,
    draft_prob_token_ids: torch.Tensor | None = None,
    draft_prob_values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch.

    With `draft_probs` (dense `[rows, vocab]`) or the sparse pair
    `(draft_prob_token_ids, draft_prob_values)` (the distribution q each draft
    token x was sampled from) this is standard speculative sampling: accept iff
    u < p(x) / q(x), recover from the residual max(0, p - q). Without it the
    draft is treated as one-hot at x: accept iff u < p(x), recover from p with
    x removed. Both are exact for the target distribution p.
    """
    # Guard direct callers; forward validates and passes dense or sparse exclusively.
    if (draft_prob_token_ids is None) != (draft_prob_values is None):
        raise ValueError(
            "draft_prob_token_ids and draft_prob_values must be passed together."
        )
    sparse_draft_probs: SparseDraftProbs | None = None
    if draft_prob_token_ids is not None and draft_prob_values is not None:
        sparse_draft_probs = SparseDraftProbs(draft_prob_token_ids, draft_prob_values)
    if sparse_draft_probs is not None and draft_probs is not None:
        raise ValueError(
            "Pass either dense draft_probs or sparse "
            "draft_prob_token_ids/draft_prob_values, not both."
        )
    draft_probs_arg: torch.Tensor | SparseDraftProbs | None = (
        sparse_draft_probs if sparse_draft_probs is not None else draft_probs
    )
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
    if apply_topk_topp:
        masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p, topk_candidates)
    else:
        masked_logits = scaled_logits
    if sparse_draft_probs is not None:
        # Compute p(x) from the softmax denominator so XLA need not keep a
        # materialized [rows, vocab] buffer live alongside the fused residual.
        # Avoid logsumexp, which loses float32 precision at low temperature.
        max_logit = masked_logits.max(dim=-1, keepdim=True).values
        exp_shifted = torch.exp(masked_logits - max_logit)
        sum_exp = exp_shifted.sum(dim=-1, keepdim=True)
        target_probs = exp_shifted / sum_exp
        draft_logit = masked_logits.gather(-1, safe_draft_token_ids.unsqueeze(-1))
        target_token_probs = (torch.exp(draft_logit - max_logit) / sum_exp).squeeze(-1)
    else:
        target_probs = torch.softmax(masked_logits, dim=-1)
        target_token_probs = target_probs.gather(
            -1, safe_draft_token_ids.unsqueeze(-1)
        ).squeeze(-1)

    draft_token_probs = (
        _draft_token_probs(draft_probs_arg, safe_draft_token_ids)
        if draft_probs_arg is not None
        else None
    )

    # On rejection, resample from the residual max(0, p - q). Placeholder
    # drafts have no q mass to subtract, so their recovery distribution
    # remains the full target distribution.
    if draft_probs_arg is not None:
        recovered_dist = _subtract_draft_probs(
            target_probs, draft_probs_arg, valid_draft_token_ids
        )
    else:
        # With q a delta at x, subtracting q only touches entry x, so the
        # residual is just p with the drafted token zeroed out. Do not let
        # the safe clamp above accidentally mask vocabulary token 0.
        draft_token_mask = torch.nn.functional.one_hot(
            safe_draft_token_ids, num_classes=vocab_size
        ).to(torch.bool)
        draft_token_mask = draft_token_mask & valid_draft_token_ids.unsqueeze(-1)
        recovered_dist = torch.where(
            draft_token_mask,
            torch.tensor(0.0, dtype=target_probs.dtype, device=device),
            target_probs,
        )

    accepted, recovered_token_ids = decide_and_recover_rejection(
        draft_token_ids=draft_token_ids,
        valid_draft_token_ids=valid_draft_token_ids,
        is_greedy=is_greedy,
        target_argmax=target_logits_argmax,
        target_token_probs=target_token_probs,
        recovered_dist=recovered_dist,
        accept_u=accept_u,
        recover_u=recover_u,
        group_indices=group_indices,
        synthetic_mode=synthetic_mode,
        synthetic_conditional_rates=synthetic_conditional_rates,
        draft_token_probs=draft_token_probs,
        draft_flags=draft_flags,
        fuse_mass_check=sparse_draft_probs is not None,
    )

    return assemble_rejection_output(
        draft_token_ids,
        accepted,
        recovered_token_ids,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )[0]


def decide_and_recover_rejection(
    draft_token_ids: torch.Tensor,
    valid_draft_token_ids: torch.Tensor,
    is_greedy: torch.Tensor,
    target_argmax: torch.Tensor,
    target_token_probs: torch.Tensor,
    recovered_dist: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_mode: bool,
    synthetic_conditional_rates: torch.Tensor | None,
    draft_token_probs: torch.Tensor | None = None,
    draft_flags: torch.Tensor | None = None,
    candidate_ids: torch.Tensor | None = None,
    fuse_mass_check: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot accept test, synthetic acceptance, and residual recovery draw.

    Shared by full-vocabulary rejection sampling (``candidate_ids=None``) and
    vocabulary-shard candidate verification (``candidate_ids`` maps each column
    of ``recovered_dist`` to a global int64 token ID). Returns
    ``(accepted, recovered_token_ids)`` with int32 ``recovered_token_ids``.
    """
    device = draft_token_ids.device

    # Accept test is the Leviathan ratio min(1, p(x) / q(x)).
    # Greedy drafting (draft_token_probs None) has q one-hot at the drafted
    # token x, so the ratio collapses to p(x). Accept iff u < p(x): torch.rand
    # can return exactly 0.0, and u <= p(x) would then accept a token with
    # p(x) == 0, e.g. one top-k masked out. With draft_token_probs the same
    # test reads u * q(x) < p(x); q(x) == 0 (a draft q could not have produced)
    # rejects rather than divide by zero, as upstream does.
    if draft_token_probs is not None:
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
            draft_token_ids == target_argmax,
            random_accept,
        )
    if draft_flags is not None:
        is_grammar = draft_flags.to(device) == DRAFT_FLAG_GRAMMAR
        accepted = is_grammar | accepted
    accepted = accepted & valid_draft_token_ids

    recover_u = torch.clamp(
        recover_u,
        min=torch.finfo(recovered_dist.dtype).tiny,
        max=1.0 - torch.finfo(recovered_dist.dtype).eps,
    )
    exp_noise = -torch.log(recover_u)
    scores = recovered_dist / (exp_noise + torch.finfo(recovered_dist.dtype).tiny)
    if fuse_mass_check:
        # Check mass via max score so XLA fuses it with argmax instead of
        # keeping recovered_dist live for a separate any(recovered_dist > 0).
        max_score, max_idx = torch.max(scores, dim=-1)
        has_recovery_mass = max_score > 0
    else:
        max_idx = torch.argmax(scores, dim=-1)
        has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    if candidate_ids is not None:
        recovered_token_ids = (
            torch.gather(candidate_ids, 1, max_idx.unsqueeze(-1))
            .squeeze(-1)
            .to(torch.int32)
        )
    else:
        recovered_token_ids = max_idx.to(torch.int32)
    # Greedy rows recover the target argmax. Synthetic rejection can also leave
    # a random row with no residual mass: its target is one-hot at the draft,
    # so the draft is that row's unique argmax, which it recovers as well.
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_argmax,
        recovered_token_ids,
    )
    return accepted, recovered_token_ids


def assemble_rejection_output(
    draft_token_ids: torch.Tensor,
    accepted: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Places each request's accepted drafts, the recovered token at its first
    rejection or the bonus token after a full acceptance.

    `draft_token_ids` is int64, `accepted` the per-slot accept decisions and
    `recovered_token_ids` the int32 token to emit at a rejected slot. Returns
    the [batch_size, max_draft_tokens + 1] selected tokens, padded with
    PLACEHOLDER_TOKEN_ID, and the mask of declared draft slots."""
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

    return selected_tokens[:batch_size], valid_slot_mask
