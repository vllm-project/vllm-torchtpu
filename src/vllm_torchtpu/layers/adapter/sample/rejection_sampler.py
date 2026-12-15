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
# Bounds for block-verification likelihood ratios p(x) / q(x); clamping keeps
# subnormal q(x) from producing inf and triggering 0.0 * inf = NaN.
_BLOCK_MIN_DRAFT_PROB = 1e-30
_BLOCK_MAX_RATIO = 1e20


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
        self.block_verify_mode = (
            speculative_config is not None
            and speculative_config.rejection_sample_method == "block"
        )
        if self.block_verify_mode:
            logger.info(
                "RejectionSampler: exact joint block verification enabled "
                "(active when draft_probs is provided)."
            )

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
          apply_topk_topp: False skips `apply_top_k_top_p` on the non-greedy
            path. The caller passes False only when no request sets top-k or
            top-p, where the two 32-step bisections over the vocabulary are
            the identity (7.5 ms per 512 rows on Flash). A separate graph.
          draft_probs: float32 distribution each draft token was sampled
            from (probabilistic drafting), shaped like target_logits. None
            treats the draft as one-hot (greedy drafting). Used by the
            non-greedy path; the greedy and synthetic decisions ignore it.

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
            use_block = (
                self.block_verify_mode
                and draft_probs is not None
                and not self.synthetic_mode
                and draft_token_ids.shape[0] > 0
                and max_draft_tokens > 0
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
                draft_probs,
                use_block,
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


class _BlockVerifyState(NamedTuple):
    """State shared between block verification's forward and backward passes."""

    seg_indices: torch.Tensor
    grp_indices: torch.Tensor
    c_grid: torch.Tensor  # [B + 1, K + 1] clamped cumulative ratios
    c_tok: torch.Tensor  # [T] prefix factor c_j per flattened token


def _compute_valid_slot_mask(
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(match_mask, valid_slot_mask)`` for declared draft slots."""
    batch_indices = torch.arange(batch_size, device=segment_ids.device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    return match_mask, valid_slot_mask


def _scatter_indices_with_sink(
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    valid_slot_mask: torch.Tensor,
    batch_size: int,
    max_group_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int64 ``(segment, group)`` indices with invalid slots routed to
    sink row ``batch_size``."""
    seg_i64 = segment_ids.to(torch.int64)
    grp_i64 = group_indices.to(torch.int64)
    if max_group_index is not None:
        grp_i64 = grp_i64.clamp(0, max_group_index)
    sink_seg = torch.where(
        valid_slot_mask, seg_i64, torch.full_like(seg_i64, batch_size)
    )
    sink_grp = torch.where(valid_slot_mask, grp_i64, torch.zeros_like(grp_i64))
    return sink_seg, sink_grp


def _scatter_to_grid(
    values: torch.Tensor,
    seg_indices: torch.Tensor,
    grp_indices: torch.Tensor,
    shape: tuple[int, int],
    fill_value: float | bool,
) -> torch.Tensor:
    """Scatter flat per-token ``values`` into a 2D ``[B + 1, W]`` grid."""
    grid = torch.full(shape, fill_value, dtype=values.dtype, device=values.device)
    grid[seg_indices, grp_indices] = values
    return grid


def _compute_residual_distribution(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    valid_draft_token_ids: torch.Tensor,
    target_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute unnormalized recovery residual ``max(0, c * p - q)``.

    Placeholder drafts (``~valid_draft_token_ids``) have no ``q`` mass to
    subtract, so their residual remains the (optionally scaled) target
    distribution ``c * p``. Passing ``target_scale=None`` skips the multiply
    by 1 for standard verification.
    """
    scaled_target = (
        target_probs
        if target_scale is None
        else target_scale.unsqueeze(-1) * target_probs
    )
    return torch.where(
        valid_draft_token_ids.unsqueeze(-1),
        torch.clamp(scaled_target - draft_probs.to(target_probs.dtype), min=0.0),
        scaled_target,
    )


def _block_verify_forward(
    target_token_probs: torch.Tensor,
    draft_token_probs: torch.Tensor,
    valid_draft_token_ids: torch.Tensor,
    valid_slot_mask: torch.Tensor,
    is_greedy: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    batch_size: int,
    max_draft_tokens: int,
) -> _BlockVerifyState:
    """Forward pass of block verification (Sun et al., ICLR 2025, Algorithm 2).

    Computes clamped cumulative likelihood ratios ``c_0 = 1``,
    ``c_{i+1} = min(1, c_i * p_i(x_i) / q_i(x_i))`` on a ``[B + 1, K + 1]``
    grid (extra sink row for invalid slots), and gathers the per-token prefix
    factor ``c_j`` (forced to 1.0 for greedy and invalid slots).
    """
    dtype = target_token_probs.dtype
    device = target_token_probs.device
    seg_indices, grp_indices = _scatter_indices_with_sink(
        segment_ids,
        group_indices,
        valid_slot_mask,
        batch_size,
        max_group_index=max_draft_tokens - 1,
    )

    # 1. Bounded per-token likelihood ratios r_i = p_i(x_i) / q_i(x_i).
    draft_token_probs_f = draft_token_probs.to(dtype)
    r_tok = torch.where(
        valid_draft_token_ids & (draft_token_probs_f > 0.0),
        torch.clamp(
            target_token_probs / draft_token_probs_f.clamp(min=_BLOCK_MIN_DRAFT_PROB),
            max=_BLOCK_MAX_RATIO,
        ),
        torch.zeros_like(target_token_probs),
    )
    ratios = _scatter_to_grid(
        torch.where(valid_slot_mask, r_tok, torch.ones_like(r_tok)),
        seg_indices,
        grp_indices,
        (batch_size + 1, max_draft_tokens),
        fill_value=1.0,
    )

    # 2. Forward clamped cumulative product c_{i+1} = min(1, c_i * r_i).
    c_cols = [torch.ones((batch_size + 1,), dtype=dtype, device=device)]
    for pos in range(max_draft_tokens):
        c_prev = c_cols[-1]
        c_next = torch.where(
            c_prev > 0.0,
            torch.clamp(c_prev * ratios[:, pos], min=0.0, max=1.0),
            torch.zeros_like(c_prev),
        )
        c_cols.append(c_next)
    c_grid = torch.stack(c_cols, dim=1)

    # 3. Gather per-token prefix factor c_j; keep greedy/invalid slots at 1.0.
    c_tok = torch.where(
        is_greedy | ~valid_slot_mask,
        torch.ones_like(target_token_probs),
        c_grid[seg_indices, grp_indices],
    )
    return _BlockVerifyState(seg_indices, grp_indices, c_grid, c_tok)


def _compute_block_stopping_probs(
    recovered_dist: torch.Tensor,
    c_tok: torch.Tensor,
) -> torch.Tensor:
    """Compute backward stopping probability ``a_j = m_j / ((1 - c_j) + m_j)``."""
    m_sum = recovered_dist.sum(dim=-1)
    d_sum = torch.clamp(1.0 - c_tok, min=0.0) + m_sum
    tiny_f = torch.finfo(recovered_dist.dtype).tiny
    return torch.where(
        d_sum > 0.0,
        torch.clamp(m_sum / d_sum.clamp(min=tiny_f), 0.0, 1.0),
        torch.zeros_like(m_sum),
    )


def _block_verify_backward(
    state: _BlockVerifyState,
    recovered_dist: torch.Tensor,
    accept_u: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    is_greedy: torch.Tensor,
    valid_slot_mask: torch.Tensor,
    standard_first_rejection_idx: torch.Tensor,
    large_value: int,
) -> torch.Tensor:
    """Backward pass of block verification (Sun et al., ICLR 2025, Algorithm 2).

    Accepts the full block ``j == L_b`` with probability ``c_{L_b}``;
    otherwise stops at the largest ``1 <= j < L_b`` passing
    ``u_{j-1} < a_j``; otherwise rejects to ``j = 0``. Requests containing
    greedy slots keep ``standard_first_rejection_idx``.
    """
    dtype = recovered_dist.dtype
    device = recovered_dist.device
    batch_size = num_draft_tokens.shape[0]
    max_draft_tokens = state.c_grid.shape[1] - 1
    seg_idx, grp_idx = state.seg_indices, state.grp_indices

    # 1. Scatter per-slot stopping thresholds a_j and uniform draws u.
    a_tok = _compute_block_stopping_probs(recovered_dist, state.c_tok)
    a_grid = _scatter_to_grid(
        a_tok, seg_idx, grp_idx, (batch_size + 1, max_draft_tokens + 1), fill_value=0.0
    )
    u_grid = _scatter_to_grid(
        accept_u.to(dtype),
        seg_idx,
        grp_idx,
        (batch_size + 1, max_draft_tokens),
        fill_value=1.0,
    )

    # 2. Pick the largest j in 1..L_b whose threshold beats u_{j-1} (else 0).
    pos_j = torch.arange(
        1, max_draft_tokens + 1, dtype=torch.int32, device=device
    ).unsqueeze(0)
    num_draft_i32 = num_draft_tokens.to(torch.int32)
    num_draft_col = num_draft_i32.unsqueeze(1)
    prob_j = torch.where(
        pos_j == num_draft_col, state.c_grid[:batch_size, 1:], a_grid[:batch_size, 1:]
    )
    hit_j = (pos_j <= num_draft_col) & (u_grid[:batch_size, :] < prob_j)
    blk_acc_count = torch.where(hit_j, pos_j, torch.zeros_like(pos_j)).max(dim=1).values
    block_first_rej = torch.where(
        blk_acc_count == num_draft_i32,
        torch.tensor(large_value, dtype=torch.int32, device=device),
        blk_acc_count,
    )

    # 3. Preserve standard greedy argmax outcomes in mixed batches.
    greedy_grid = _scatter_to_grid(
        is_greedy & valid_slot_mask,
        seg_idx,
        grp_idx,
        (batch_size + 1, max_draft_tokens),
        fill_value=False,
    )
    req_is_greedy = greedy_grid[:batch_size].any(dim=1)
    return torch.where(req_is_greedy, standard_first_rejection_idx, block_first_rej)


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
    block_verify: bool = False,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch.

    With `draft_probs` (the distribution q each draft token x was sampled
    from) this is standard speculative sampling: accept iff u < p(x) / q(x),
    recover from the residual max(0, p - q). Without it the draft is treated
    as one-hot at x: accept iff u < p(x), recover from p with x removed.
    When `block_verify` is True (caller ensures `draft_probs` is provided,
    `synthetic_mode` is False, and both `total_tokens` and `max_draft_tokens`
    are positive), runs exact joint block verification (Sun et al., ICLR 2025,
    Algorithm 2) via `_block_verify_forward` and `_block_verify_backward`. All
    three modes are exact for the target distribution p.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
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
    target_probs = torch.softmax(masked_logits, dim=-1)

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
    draft_token_probs: torch.Tensor | None = None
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
    accepted = accepted & valid_draft_token_ids

    # Computed before recovery so block verification can mask padded slots
    # when building c_tok for recovered_dist.
    match_mask, valid_slot_mask = _compute_valid_slot_mask(
        segment_ids, group_indices, num_draft_tokens, batch_size
    )

    block_state: _BlockVerifyState | None = None
    if block_verify:
        assert draft_token_probs is not None
        block_state = _block_verify_forward(
            target_token_probs,
            draft_token_probs,
            valid_draft_token_ids,
            valid_slot_mask,
            is_greedy,
            segment_ids,
            group_indices,
            batch_size,
            max_draft_tokens,
        )
    # On rejection, resample from the residual max(0, p - q). Placeholder
    # drafts have no q mass to subtract, so their recovery distribution
    # remains the full target distribution.
    if draft_probs is not None:
        # In block mode, scaling by c_j also makes placeholder (-1) residuals
        # equal to c_j * p_j, giving m_j = c_j, d_j = 1, and a_j = c_j.
        recovered_dist = _compute_residual_distribution(
            target_probs,
            draft_probs,
            valid_draft_token_ids,
            target_scale=block_state.c_tok if block_state is not None else None,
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
    # Greedy rows recover the target argmax. Synthetic rejection can also leave
    # a random row with no residual mass: its target is one-hot at the draft,
    # so the draft is that row's unique argmax, which it recovers as well.
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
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
        if block_state is not None:
            first_rejection_idx_per_segment = _block_verify_backward(
                block_state,
                recovered_dist,
                accept_u,
                num_draft_tokens,
                is_greedy,
                valid_slot_mask,
                first_rejection_idx_per_segment,
                large_value,
            )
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

    scatter_segment_ids, scatter_group_indices = _scatter_indices_with_sink(
        segment_ids, group_indices, valid_slot_mask, batch_size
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
