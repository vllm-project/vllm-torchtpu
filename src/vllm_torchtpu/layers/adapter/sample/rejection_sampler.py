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
from vllm.v1.spec_decode.utils import unconditional_to_conditional_rates

from vllm_torchtpu.layers.adapter.sample import top_p_sample
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

logger = init_logger(__name__)
# (rows, tp) pairs already logged by TPU_SPEC_VERIFY_ROW_SPLIT (once per process).
_ROW_SPLIT_LOGGED: set = set()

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
        # TPU_SPEC_VERIFY_ROW_SPLIT: (this rank as an int32 [1] device tensor,
        # TP size), set by the runner. The non-greedy verify then runs its
        # vocabulary-wide row work on this rank's block of the rows only.
        self.verify_row_split: tuple[torch.Tensor, int] | None = None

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
        apply_top_k: bool = True,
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
            apply_top_k=apply_top_k,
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
        apply_top_k: bool = True,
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
            top-p, where the two 31-step bisections over the vocabulary are
            the identity (7.5 ms per 512 rows on Flash). A separate graph.
          draft_probs: float32 distribution each draft token was sampled
            from (probabilistic drafting), shaped like target_logits. None
            treats the draft as one-hot (greedy drafting). Used by the
            non-greedy path; the greedy and synthetic decisions ignore it.
          apply_top_k: False drops the top-k bisection from the non-greedy
            path while keeping top-p. The caller passes False only when no
            row sets top-k (top_k <= 0 everywhere), where top-k is the
            identity. A separate graph.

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
                apply_top_k,
                *self._row_split_args(
                    target_logits, draft_probs, draft_token_ids.shape[0]
                ),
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


    def _row_split_args(
        self,
        target_logits: torch.Tensor,
        draft_probs: torch.Tensor | None,
        rows: int | None = None,
    ) -> tuple[torch.Tensor, int] | tuple[()]:
        """``(rank, tp)`` for `_random_rejection_sample_with_segment` when
        TPU_SPEC_VERIFY_ROW_SPLIT splits this verify's rows over the TP
        ranks: the rows divide evenly, no draft distribution (its rows would
        need the same split), and the full verify work runs (not the
        synthetic one-row recovery). Else no extra arguments. ``rows``: the
        verify rows (the draft ids'); ``target_logits`` may hold only this
        rank's block of them (TPU_SPEC_VERIFY_ROW_SPLIT_HEAD)."""
        from vllm_torchtpu import envs

        if rows is None:
            rows = target_logits.shape[0]
        split = self.verify_row_split
        if (
            split is None
            or draft_probs is not None
            or rows % split[1] != 0
            or (self.synthetic_mode and not envs.TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER)
            # TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS: small buckets stay unsplit
            # (one row per rank is slower than the whole program). The row
            # count is the bucket's static shape, so every rank and the
            # precompile decide alike.
            or rows < envs.TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS
        ):
            if target_logits.shape[0] != rows:
                raise ValueError(
                    f"target_logits {tuple(target_logits.shape)} holds one rank's "
                    f"block of {rows} verify rows, but the row split does not apply"
                )
            return ()
        if not torch.compiler.is_compiling():
            # Compliance proof: every verify row (requests x (K + 1), the full
            # vocabulary each) is computed; only the rows are divided. Eager
            # only: int() of a traced size would specialize it.
            # rows: the verify rows (target_logits may hold one rank's block).
            rows, tp = int(rows), int(split[1])
            if (rows, tp) not in _ROW_SPLIT_LOGGED:
                _ROW_SPLIT_LOGGED.add((rows, tp))
                logger.warning(
                    "TPU_SPEC_VERIFY_ROW_SPLIT=1: %d verify rows x vocab %d split over %d TP "
                    "ranks (%d rows each, total computed rows %d)",
                    rows, int(target_logits.shape[-1]), tp, rows // tp, rows,
                )
        return split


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


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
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


def _target_probs(
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int,
    apply_topk_topp: bool,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Per-row target distribution after temperature, top-k and top-p."""
    scaled_logits = target_logits.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    if apply_topk_topp:
        masked_logits = apply_top_k_top_p(
            scaled_logits, top_k, top_p, topk_candidates, apply_top_k
        )
    else:
        masked_logits = scaled_logits
    return torch.softmax(masked_logits, dim=-1)


def _is_keys(recover_u: torch.Tensor) -> bool:
    """Whether ``recover_u`` holds per-row stream keys (int32 ``[rows]``)
    rather than uniforms (TPU_SAMPLER_KEYED_RNG)."""
    return recover_u.dim() == 1 and not recover_u.is_floating_point()


def _recover_tokens(
    target_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    topk_candidates: int,
    apply_topk_topp: bool,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor | None = None,
    target_logits_argmax: torch.Tensor | None = None,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Samples, per row, the token that replaces a rejected draft token.

    Every output row depends only on the same row of the inputs, so callers
    may pass any subset of rows. `target_probs` and `target_logits_argmax`
    are recomputed from `target_logits` when not given. ``recover_u`` is f32
    ``[rows, vocab]`` uniforms, or int32 ``[rows]`` stream keys
    (`keyed_uniform`, TPU_SAMPLER_KEYED_RNG).
    """
    if (
        draft_probs is None
        and target_probs is None
        and target_logits_argmax is None
        and topk_candidates == 0
        and not (apply_topk_topp and apply_top_k)
        and top_p_sample.applies(target_logits)
    ):
        # TPU_SAMPLER_TOP_P_KERNEL: the dense-row Pallas kernel.
        return top_p_sample.recover(
            target_logits,
            draft_token_ids,
            temperatures,
            top_p if apply_topk_topp else None,
            recover_u,
            top_p_marks=top_p,
        )
    if _is_keys(recover_u):
        # TPU_SAMPLER_KEYED_RNG: the kernel's uniforms, made in-graph.
        recover_u = keyed_uniform(recover_u, target_logits.shape[-1])
    if target_logits_argmax is None:
        target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)
    if target_probs is None:
        target_probs = _target_probs(
            target_logits,
            temperatures,
            top_k,
            top_p,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )
    is_greedy = temperatures.squeeze(-1) == 0
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    # On rejection, resample from the residual max(0, p - q). Placeholder
    # drafts have no q mass to subtract, so their recovery distribution
    # remains the full target distribution.
    if draft_probs is not None:
        recovered_dist = torch.where(
            valid_draft_token_ids.unsqueeze(-1),
            torch.clamp(target_probs - draft_probs.to(target_probs.dtype), min=0.0),
            target_probs,
        )
    else:
        # With q a delta at x, subtracting q only touches entry x, so the
        # residual is just p with the drafted token zeroed out. Do not let
        # the safe clamp above accidentally mask vocabulary token 0.
        draft_token_mask = torch.nn.functional.one_hot(
            safe_draft_token_ids, num_classes=target_logits.shape[-1]
        ).to(torch.bool)
        draft_token_mask = draft_token_mask & valid_draft_token_ids.unsqueeze(-1)
        recovered_dist = torch.where(
            draft_token_mask,
            torch.tensor(0.0, dtype=target_probs.dtype, device=target_probs.device),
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
    return torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )


def _full_verify_kernel_applies(
    target_logits: torch.Tensor,
    topk_candidates: int,
    apply_topk_topp: bool,
    draft_probs: torch.Tensor | None,
    apply_top_k: bool,
    verify_rows: int = 0,
) -> bool:
    """Whether the full verify runs on the dense-row kernel
    (TPU_SPEC_FULL_VERIFY_KERNEL): the cases `_recover_tokens` sends to the
    kernel (top-p only, greedy drafting, the full vocabulary).
    ``verify_rows``: the step's verify rows (all ranks' rows under
    TPU_SPEC_VERIFY_ROW_SPLIT); above TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS
    (when > 0) the verify keeps the XLA path."""
    from vllm_torchtpu import envs

    max_rows = envs.TPU_SPEC_FULL_VERIFY_KERNEL_MAX_ROWS
    return (
        envs.TPU_SPEC_FULL_VERIFY_KERNEL
        and not (max_rows > 0 and verify_rows > max_rows)
        and draft_probs is None
        and topk_candidates == 0
        and not (apply_topk_topp and apply_top_k)
        and top_p_sample.full_armed()
        and top_p_sample.applies(target_logits)
    )


def _full_verify_rows(
    target_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    apply_topk_topp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per verify row: the recovered token, the target argmax and p(draft)
    (`top_p_sample.recover_full`), every row on this rank. Row-split chunks
    (TPU_SPEC_VERIFY_ROW_SPLIT) take the kernel per block in
    `_verify_rows_block` instead."""
    return top_p_sample.recover_full(
        target_logits,
        draft_token_ids,
        temperatures,
        top_p if apply_topk_topp else None,
        recover_u,
        top_p_marks=top_p,
    )


def _random_rejection_sample_with_segment_impl(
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
    apply_top_k: bool = True,
    row_split_rank: torch.Tensor | None = None,
    row_split_tp: int = 1,
    gathered_split_rows: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch.

    With `draft_probs` (the distribution q each draft token x was sampled
    from) this is standard speculative sampling: accept iff u < p(x) / q(x),
    recover from the residual max(0, p - q). Without it the draft is treated
    as one-hot at x: accept iff u < p(x), recover from p with x removed.
    Both are exact for the target distribution p.

    ``gathered_split_rows``: `_split_verify_rows`'s result, already
    all-gathered by the caller (`_random_rejection_sample_keyed_impl` with a
    split bonus block); the row split then gathers nothing itself.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0

    from vllm_torchtpu import envs

    # TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER: under synthetic acceptance, do
    # the full verify work of real serving (argmax, target probabilities and
    # the accept-test gather on every row, recovery on every row); only the
    # accept decision comes from the schedule. The results feed the output
    # (recovery) or the accept mask through a no-op OR, so XLA keeps them.
    full_sampler = synthetic_mode and envs.TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER
    target_probs = None
    target_logits_argmax = None
    # TPU_SPEC_VERIFY_ROW_SPLIT: every row's vocabulary-wide work (argmax,
    # target probabilities, the accept-test gather, recovery) on this rank's
    # block of the rows, then one all-gather of the per-row results.
    split_rows = None
    if row_split_rank is not None and draft_probs is None:
        if synthetic_mode and not full_sampler:
            raise ValueError("TPU_SPEC_VERIFY_ROW_SPLIT needs the full verify work")
        split_rows = gathered_split_rows
        if split_rows is None:
            split_rows = _split_verify_rows(
                target_logits,
                draft_token_ids,
                temperatures,
                top_k,
                top_p,
                recover_u,
                row_split_rank,
                row_split_tp,
                topk_candidates,
                apply_topk_topp,
                apply_top_k,
            )
    kernel_recovered = None
    if synthetic_mode:
        # The schedule alone decides acceptance.
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
        if split_rows is not None:
            target_logits_argmax, _, target_token_probs = split_rows
            # As below: never true, keeps the rows' work live.
            accepted = accepted | (target_token_probs < 0)
        elif full_sampler and _full_verify_kernel_applies(
            target_logits, topk_candidates, apply_topk_topp, draft_probs, apply_top_k,
            total_tokens,
        ):
            # TPU_SPEC_FULL_VERIFY_KERNEL: the same per-row work (argmax,
            # top-p distribution, p(draft), recovery on every row) on the
            # dense-row kernel (rows below TPU_SPEC_VERIFY_ROW_SPLIT_MIN_ROWS;
            # split chunks take it in `_verify_rows_block`).
            kernel_recovered, target_logits_argmax, target_token_probs = (
                _full_verify_rows(
                    target_logits,
                    draft_token_ids,
                    temperatures,
                    top_p,
                    recover_u,
                    apply_topk_topp,
                )
            )
            accepted = accepted | (target_token_probs < 0)
        elif full_sampler:
            target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)
            target_probs = _target_probs(
                target_logits,
                temperatures,
                top_k,
                top_p,
                topk_candidates,
                apply_topk_topp,
                apply_top_k,
            )
            target_token_probs = target_probs.gather(
                -1, draft_token_ids.clamp(min=0).unsqueeze(-1)
            ).squeeze(-1)
            # A probability is never negative (and NaN < 0 is False), so this
            # leaves `accepted` unchanged while keeping the gather live.
            accepted = accepted | (target_token_probs < 0)
    elif split_rows is None and _full_verify_kernel_applies(
        target_logits, topk_candidates, apply_topk_topp, draft_probs, apply_top_k,
        total_tokens,
    ):
        # TPU_SPEC_FULL_VERIFY_KERNEL on the real verify: the kernel's argmax
        # and p(x) make the accept test below (greedy drafting: u < p(x)).
        is_greedy = temperatures.squeeze(-1) == 0
        kernel_recovered, target_logits_argmax, target_token_probs = (
            _full_verify_rows(
                target_logits,
                draft_token_ids,
                temperatures,
                top_p,
                recover_u,
                apply_topk_topp,
            )
        )
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            accept_u < target_token_probs,
        )
    else:
        is_greedy = temperatures.squeeze(-1) == 0
        if split_rows is not None:
            target_logits_argmax, _, target_token_probs = split_rows
        else:
            target_logits_argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)
            target_probs = _target_probs(
                target_logits,
                temperatures,
                top_k,
                top_p,
                topk_candidates,
                apply_topk_topp,
                apply_top_k,
            )
        # Accept test is the Leviathan ratio min(1, p(x) / q(x)).
        # Greedy drafting (draft_probs None) has q one-hot at the drafted
        # token x, so the ratio collapses to p(x). Accept iff u < p(x):
        # torch.rand can return exactly 0.0, and u <= p(x) would then accept a
        # token with p(x) == 0, e.g. one top-k masked out. With draft_probs
        # the same test reads u * q(x) < p(x); q(x) == 0 (a draft q could not
        # have produced) rejects rather than divide by zero, as upstream does.
        safe_draft_token_ids = draft_token_ids.clamp(min=0)
        if split_rows is None:
            assert target_probs is not None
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
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            random_accept,
        )
    accepted = accepted & valid_draft_token_ids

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
        first_rejection_idx_broadcast = (
            small_take(first_rejection_idx_per_segment, safe_segment_ids)
            if envs.TPU_SPEC_VERIFY_GLUE_TRIM
            else first_rejection_idx_per_segment[safe_segment_ids]
        )
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        if synthetic_mode and not full_sampler:
            # Recover on one row per request instead of all draft rows: the
            # vocabulary-wide work (top-k/top-p bisections, softmax, noise)
            # drops by the draft length. Each row's result depends only on
            # that row, so the tokens are unchanged. Requests with no rejected
            # slot point at an arbitrary row whose result is never used.
            token_range = torch.arange(total_tokens, device=device)
            rejection_rows = torch.where(
                match_mask & at_rejection.unsqueeze(0),
                token_range.unsqueeze(0),
                torch.tensor(total_tokens - 1, dtype=torch.int64, device=device),
            )
            rejection_rows = torch.min(rejection_rows, dim=1).values
            rows_draft_probs = (
                None
                if draft_probs is None
                else draft_probs.index_select(0, rejection_rows)
            )
            recovered_per_request = _recover_tokens(
                target_logits.index_select(0, rejection_rows),
                draft_token_ids.index_select(0, rejection_rows),
                temperatures.index_select(0, rejection_rows),
                top_k.index_select(0, rejection_rows),
                top_p.index_select(0, rejection_rows),
                recover_u.index_select(0, rejection_rows),
                topk_candidates,
                apply_topk_topp,
                rows_draft_probs,
                apply_top_k=apply_top_k,
            )
            recovered_token_ids = recovered_per_request[safe_segment_ids]
        elif split_rows is not None:
            recovered_token_ids = split_rows[1]
        elif kernel_recovered is not None:
            recovered_token_ids = kernel_recovered
        else:
            assert target_probs is not None and target_logits_argmax is not None
            recovered_token_ids = _recover_tokens(
                target_logits,
                draft_token_ids,
                temperatures,
                top_k,
                top_p,
                recover_u,
                topk_candidates,
                apply_topk_topp,
                draft_probs,
                target_probs=target_probs,
                target_logits_argmax=target_logits_argmax,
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


def small_take(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``values.index_select(0, idx)`` for a short ``values`` (``[n]`` or
    ``[n, c]``, n = requests) and in-range ``idx`` (``[m]``, 0 <= idx < n),
    without a gather (TPU_SPEC_VERIFY_GLUE_TRIM): on the values' bits (an
    integer view of the same width), row i is the sum over j of ``bits[j]``
    where ``idx[i] == j``, else 0. Exactly one j matches, so the sum is that
    element's bits and every element is the gathered one, bit for bit (NaN
    payloads and -0.0 included). On TPU, XLA lowers these small gathers to a
    chain of selects over n scalar operands (one fusion per gather); this is
    one compare-select-reduce over ``[m, n]``."""
    flat = values.reshape(values.shape[0], -1)  # [n, c]
    n = flat.shape[0]
    if flat.dtype == torch.bool:
        bits = flat.to(torch.int8)
    elif flat.dtype.is_floating_point:
        width = {2: torch.int16, 4: torch.int32, 8: torch.int64}
        bits = flat.view(width[flat.element_size()])
    else:
        bits = flat
    hit = idx.reshape(-1, 1, 1) == torch.arange(n, device=idx.device).view(1, n, 1)
    zero = torch.zeros((), dtype=bits.dtype, device=bits.device)
    picked = torch.where(hit, bits.unsqueeze(0), zero)
    out = torch.sum(picked, dim=1, dtype=bits.dtype)  # [m, c]
    if flat.dtype == torch.bool:
        out = out.to(torch.bool)
    elif flat.dtype.is_floating_point:
        out = out.view(flat.dtype)
    return out.view(-1, *values.shape[1:])


def _segment_take(segment_ids: torch.Tensor, *params: torch.Tensor):
    """Per-request params expanded to the verify rows, ``param[segment_ids]``;
    with TPU_SPEC_VERIFY_GLUE_TRIM as `small_take` on the ids clamped to the
    requests, as the TPU gather clamps (a padding row's id may equal the
    request count)."""
    from vllm_torchtpu import envs

    if not envs.TPU_SPEC_VERIFY_GLUE_TRIM:
        return tuple(p[segment_ids] for p in params)
    idx = segment_ids.to(torch.int64).clamp(min=0, max=params[0].shape[0] - 1)
    return tuple(small_take(p, idx) for p in params)


def _split_verify_rows(
    target_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    rank: torch.Tensor,
    tp: int,
    topk_candidates: int,
    apply_topk_topp: bool,
    apply_top_k: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per verify row ``[rows]``: the target argmax (int32), the recovered
    token (int32) and the target probability of the row's draft (f32), with
    the rows split over the ``tp`` ranks (TPU_SPEC_VERIFY_ROW_SPLIT).

    Each rank runs the unsplit path's ops (`_target_probs`, the gather,
    `_recover_tokens`) on its block ``rank`` of the rows, then the ranks
    all-gather the three results bit for bit (ids and probability bits as
    int32 words). Every row's result depends only on that row's inputs,
    which every rank holds, so each rank ends with the unsplit values while
    computing 1/tp of them and holding 1/tp of the ``[rows, vocab]`` f32
    buffers."""
    from vllm_torchtpu.distributed.pallas_all_reduce import tp_all_gather

    words = _verify_rows_block(
        target_logits,
        draft_token_ids,
        temperatures,
        top_k,
        top_p,
        recover_u,
        rank,
        tp,
        topk_candidates,
        apply_topk_topp,
        apply_top_k,
    )
    return _verify_words_split(tp_all_gather(words, dim=0))


def _verify_words_split(
    gathered: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`_split_verify_rows`'s results from the gathered ``[rows, 3]`` words
    (rows in rank order)."""
    return (
        gathered[:, 0],
        gathered[:, 1],
        gathered[:, 2].contiguous().view(torch.float32),
    )


def _gather_rank_blocks(*blocks: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``tp_all_gather(block, dim=0)`` of each 32-bit block, as one all-gather
    of every block's words packed into one row per rank: the same rank-ordered
    concatenations, one collective launch instead of one per block."""
    from vllm_torchtpu.distributed.pallas_all_reduce import tp_all_gather

    packed = torch.cat([b.reshape(1, -1) for b in blocks], dim=1)
    gathered = tp_all_gather(packed, dim=0)  # [tp, words]
    out = []
    start = 0
    for b in blocks:
        out.append(gathered[:, start : start + b.numel()].reshape(-1, *b.shape[1:]))
        start += b.numel()
    return tuple(out)


def _verify_rows_block(
    target_logits: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    rank: torch.Tensor,
    tp: int,
    topk_candidates: int,
    apply_topk_topp: bool,
    apply_top_k: bool,
) -> torch.Tensor:
    """int32 ``[rows / tp, 3]``: block ``rank``'s per-row (argmax, recovered
    token, draft probability bits), the rank-local half of
    `_split_verify_rows`."""
    per_rank = draft_token_ids.shape[0] // tp
    if target_logits.shape[0] == per_rank and tp > 1:
        # TPU_SPEC_VERIFY_ROW_SPLIT_HEAD: the head delivered this block only.
        logits = target_logits
    else:
        logits = _verify_block_rows(target_logits, rank, per_rank)
    draft = _rank_rows(draft_token_ids, rank, per_rank)
    temps = _rank_rows(temperatures, rank, per_rank)
    row_top_k = _rank_rows(top_k, rank, per_rank)
    row_top_p = _rank_rows(top_p, rank, per_rank)
    u = _verify_block_rows(recover_u, rank, per_rank)
    if _full_verify_kernel_applies(
        logits, topk_candidates, apply_topk_topp, None, apply_top_k,
        draft_token_ids.shape[0],
    ):
        # TPU_SPEC_FULL_VERIFY_KERNEL: the block's argmax, p(draft) and
        # recovery in one kernel pass per row instead of XLA's argmax, top-p
        # bisection and softmax over [rows / tp, vocab].
        recovered, argmax, draft_probs = _full_verify_rows(
            logits, draft, temps, row_top_p, u, apply_topk_topp
        )
        return torch.stack(
            [argmax, recovered.to(torch.int32), draft_probs.view(torch.int32)], dim=1
        )
    argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    probs = _target_probs(
        logits, temps, row_top_k, row_top_p, topk_candidates, apply_topk_topp,
        apply_top_k,
    )
    draft_probs = probs.gather(-1, draft.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    recovered = _recover_tokens(
        logits,
        draft,
        temps,
        row_top_k,
        row_top_p,
        u,
        topk_candidates,
        apply_topk_topp,
        None,
        target_probs=probs,
        target_logits_argmax=argmax,
    )
    return torch.stack(
        [argmax, recovered.to(torch.int32), draft_probs.view(torch.int32)], dim=1
    )


_random_rejection_sample_with_segment = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_random_rejection_sample_with_segment_impl)


# ---------------------------------------------------------------------------
# Synthetic verification on one logits row per request
#
# Under `rejection_sample_method=synthetic` the accept decisions depend only
# on the schedule's uniforms, not on the target logits. Each request then
# needs the target distribution at exactly one position: its first rejected
# draft slot, or its bonus slot when every draft is accepted. Deciding first
# lets the runner compute the LM head, the logits all-gather and the sampler
# on padded_num_reqs rows instead of every verify row (1 + K per request).
# ---------------------------------------------------------------------------


def _synthetic_verify_rows_impl(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    final_logits_indices: torch.Tensor,
    accept_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per request: (accepted count, the hidden-state row to sample, the
    rejected draft token or -1 when every draft is accepted).

    Same decisions as the synthetic rejection samplers above: a slot is
    accepted iff its uniform is below the schedule's conditional rate and its
    draft is a real token; a request stops at its first rejected slot.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    draft_token_ids = draft_token_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)

    accepted = (accept_u < synthetic_conditional_rates[group_indices]) & (
        draft_token_ids >= 0
    )
    match_mask = segment_ids.unsqueeze(0) == torch.arange(
        batch_size, device=device
    ).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask
        & (group_indices.unsqueeze(0) < num_draft_tokens.to(torch.int64).unsqueeze(1)),
        dim=0,
    )
    rejected_slot = match_mask & (valid_slot_mask & ~accepted).unsqueeze(0)
    large_value = torch.tensor(total_tokens, dtype=torch.int64, device=device)
    # Slots of a request are consecutive with increasing group index, so its
    # first rejected slot is the smallest position.
    positions = torch.arange(total_tokens, dtype=torch.int64, device=device)
    first_rejected_pos = torch.min(
        torch.where(rejected_slot, positions.unsqueeze(0), large_value), dim=1
    ).values
    any_rejected = first_rejected_pos < total_tokens
    safe_pos = torch.clamp(first_rejected_pos, max=total_tokens - 1)
    accepted_count = torch.where(
        any_rejected, group_indices[safe_pos], num_draft_tokens.to(torch.int64)
    )
    logits_row = torch.where(
        any_rejected,
        target_logits_indices.to(torch.int64)[safe_pos],
        bonus_logits_indices.to(torch.int64),
    )
    rows = final_logits_indices[logits_row].to(torch.int32)
    recover_draft = torch.where(
        any_rejected,
        draft_token_ids[safe_pos],
        torch.full_like(accepted_count, -1),
    )
    return accepted_count, rows, recover_draft


def _synthetic_sample_and_assemble_impl(
    logits: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Sample each request's token at its `synthetic_verify_rows` row and
    lay out ``[padded_num_reqs, 1 + K]`` like the rejection samplers: the
    accepted drafts, then the sampled token, then placeholders.

    A rejected row samples the target distribution with the rejected draft
    removed (`_recover_tokens`, draft one-hot); a bonus row (`recover_draft`
    -1) samples the full target distribution, as the bonus sampler does.
    """
    sampled = _recover_tokens(
        logits,
        recover_draft,
        temperatures,
        top_k,
        top_p,
        recover_u,
        topk_candidates,
        apply_topk_topp,
        None,
        apply_top_k=apply_top_k,
    )
    return _assemble_synthetic(
        sampled,
        accepted_count,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def synthetic_sample_rows_and_assemble(
    logit_rows: torch.Tensor,
    rank: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    recover_u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """`synthetic_sample_and_assemble` with the requests' rows split over the
    TP ranks: ``logit_rows`` holds this rank's block of them (block ``rank``
    of ``tp``, full vocabulary). Each rank samples its block, the ranks
    all-gather the sampled tokens and every rank lays out the whole batch.
    Same tokens: sampling is row-wise and every row sees the same inputs."""
    from vllm_torchtpu.distributed.pallas_all_reduce import tp_all_gather

    per_rank = logit_rows.shape[0]

    def rows(x: torch.Tensor) -> torch.Tensor:
        # One block index, so a slice of the block rather than a row gather
        # (which read all of `recover_u [rows, vocab]`, ~27 us at 64 rows).
        blocks = x.reshape(-1, per_rank, *x.shape[1:])
        return blocks.index_select(0, rank.view(-1)).view(per_rank, *x.shape[1:])

    sampled_rows = _recover_tokens(
        logit_rows,
        rows(recover_draft),
        rows(temperatures),
        rows(top_k),
        rows(top_p),
        rows(recover_u),
        topk_candidates,
        apply_topk_topp,
        None,
        apply_top_k=apply_top_k,
    )
    # Exchanged as float32, which holds every id below 2**24 exactly, as the
    # vocab-parallel argmax exchanges its ids.
    # TPU_TP_PALLAS_SMALL_ALL_GATHER: one Pallas call when armed.
    sampled = tp_all_gather(sampled_rows.float(), dim=0)
    sampled = sampled.to(torch.int32)
    return _assemble_synthetic(
        sampled,
        accepted_count,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


def _assemble_synthetic(
    sampled: torch.Tensor,
    accepted_count: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """``[padded_num_reqs, 1 + K]``: each request's accepted drafts, then its
    sampled token, then placeholders."""
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    # Gathers from per-request tables and the scatter into the output lower to
    # select chains on TPU (~200 us at 64 requests); masked reductions over
    # [requests, slots] do the same work vectorized. The [R, 1 + K, T] mask is
    # R * (1 + K) * T elements: 64 x 8 x 512 = 256K at max_num_seqs 64.
    match = segment_ids.unsqueeze(0) == torch.arange(
        batch_size, device=device
    ).unsqueeze(1)
    limit = torch.minimum(num_draft_tokens.to(torch.int64), accepted_count)
    group_indices = group_indices.to(torch.int64)
    kept = match & (group_indices.unsqueeze(0) < limit.unsqueeze(1))  # [R, T]
    column = torch.arange(max_draft_tokens + 1, device=device)
    at_column = kept.unsqueeze(1) & (
        group_indices.view(1, 1, -1) == column.view(1, -1, 1)
    )  # [R, 1 + K, T]
    drafts = torch.where(
        at_column,
        draft_token_ids.to(torch.int32).view(1, 1, -1),
        torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
    ).amax(dim=-1)
    selected_tokens = torch.where(
        column.unsqueeze(0) == accepted_count.unsqueeze(1),
        sampled.to(torch.int32).unsqueeze(1),
        drafts,
    )
    return selected_tokens


synthetic_verify_rows = torch.compile(backend="tpu", fullgraph=True, dynamic=False)(
    _synthetic_verify_rows_impl
)
synthetic_sample_and_assemble = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_synthetic_sample_and_assemble_impl)


# ---------------------------------------------------------------------------
# In-graph uniforms for the synthetic one-row verify
#
# The synthetic path draws two uniform tensors per verify chunk. Drawn with
# eager torch.rand on the sampling generator they are two extra programs per
# step, and the recovery draw is a [rows, vocab] f32 tensor written to HBM and
# read back by the sampler. Drawing them inside the compiled sampler programs
# needs a random source the graph can take as an input: a device int32
# counter. Each draw hashes (counter, element index) with two keyed rounds of
# the murmur3 32-bit finalizer, which is a bijection of the 32-bit words, so
# the words of one draw are distinct and successive counters give
# independent-looking draws. The top 24 bits become the float32 uniform in
# [0, 1), the resolution torch.rand has. Every TP rank holds the same counter
# and runs the same programs, so the ranks draw the same uniforms (the
# property the sampling generator gives the eager path).
# ---------------------------------------------------------------------------

_FMIX_C1 = -2048144789  # 0x85EBCA6B as int32
_FMIX_C2 = -1028477387  # 0xC2B2AE35 as int32
_GOLDEN = -1640531527  # 0x9E3779B9 as int32
_KEY2_SALT = 0x5BD1E995


def _fmix32(x: torch.Tensor) -> torch.Tensor:
    """murmur3 fmix32 on int32 words (wrapping multiply, logical shifts)."""
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * _FMIX_C1
    x = x ^ ((x >> 13) & 0x7FFFF)
    x = x * _FMIX_C2
    x = x ^ ((x >> 16) & 0xFFFF)
    return x


def counter_uniform(shape: tuple[int, ...], counter: torch.Tensor) -> torch.Tensor:
    """float32 uniforms in [0, 1) of ``shape`` for one int32 counter value
    (a 0-d device tensor)."""
    numel = 1
    for d in shape:
        numel *= d
    k1 = _fmix32(counter * _GOLDEN)
    k2 = _fmix32(counter ^ _KEY2_SALT)
    idx = torch.arange(numel, dtype=torch.int32, device=counter.device)
    h = _fmix32(_fmix32(idx ^ k1) + k2)
    u = ((h >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)
    return u.view(shape)


def initial_rng_counter(seed: int) -> int:
    """The counter's start value for a seed, as an int32."""
    x = (int(seed) * 0x9E3779B9 + 0x7F4A7C15) & 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def _synthetic_verify_rows_rng_impl(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    final_logits_indices: torch.Tensor,
    rng_counter: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`synthetic_verify_rows` with accept_u drawn in-graph from
    ``rng_counter``; also returns the advanced counter."""
    accept_u = counter_uniform(tuple(draft_token_ids.shape), rng_counter)
    accepted_count, rows, recover_draft = _synthetic_verify_rows_impl(
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        target_logits_indices,
        bonus_logits_indices,
        final_logits_indices,
        accept_u,
        synthetic_conditional_rates,
    )
    return accepted_count, rows, recover_draft, rng_counter + 1


def _synthetic_sample_and_assemble_rng_impl(
    logits: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`synthetic_sample_and_assemble` with recover_u drawn in-graph from
    ``rng_counter``; also returns the advanced counter."""
    recover_u = counter_uniform(tuple(logits.shape), rng_counter)
    out = _synthetic_sample_and_assemble_impl(
        logits,
        recover_draft,
        accepted_count,
        temperatures,
        top_k,
        top_p,
        recover_u,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        topk_candidates,
        apply_topk_topp,
        apply_top_k,
    )
    return out, rng_counter + 1


synthetic_verify_rows_rng = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_synthetic_verify_rows_rng_impl)
synthetic_sample_and_assemble_rng = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_synthetic_sample_and_assemble_rng_impl)


# ---------------------------------------------------------------------------
# Keyed uniforms (TPU_SAMPLER_KEYED_RNG)
#
# Every sampler draw of a step from the device counter, made where it is
# consumed: row r of draw `stream` gets the int32 key `stream_keys(counter,
# ., stream)[r]`, and element (r, v) the uniform `keyed_uniform` of
# (key, v) -- the top-p kernel's `uniform_from_key`, which makes the same
# uniforms from the key in VMEM. No [rows, vocab] draw is written to HBM,
# and a row's uniforms depend only on (counter, stream, global row), so a TP
# row split draws exactly its rows' share of the gathered draw. Every TP
# rank holds the same counter, so the ranks draw alike.
# ---------------------------------------------------------------------------

STREAM_ACCEPT = 0
STREAM_RECOVER = 1
STREAM_BONUS = 2
_STREAM_SALT = 0x632BE5AB
_ROW_MULT = 0x27D4EB2F


def _hash32(x: torch.Tensor) -> torch.Tensor:
    """`top_p_sample.hash32` (lowbias32) on int32 words in torch."""
    from vllm_torchtpu.kernels.top_p_sample import HASH_MULTS

    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * HASH_MULTS[0]
    x = x ^ ((x >> 15) & 0x1FFFF)
    x = x * HASH_MULTS[1]
    return x ^ ((x >> 16) & 0xFFFF)


def stream_keys(
    counter: torch.Tensor,
    num_rows: int,
    stream: int,
    row0: torch.Tensor | int = 0,
) -> torch.Tensor:
    """int32 ``[num_rows]`` keys of global rows ``row0 ..`` of one draw."""
    base = _fmix32(counter * _GOLDEN + stream * _STREAM_SALT)
    rows = torch.arange(num_rows, dtype=torch.int32, device=counter.device) + row0
    return _fmix32(base ^ (rows * _ROW_MULT))


def keyed_uniform(keys: torch.Tensor, vocab: int) -> torch.Tensor:
    """f32 ``[rows, vocab]`` uniforms in [0, 1) on 24-bit steps:
    `top_p_sample.uniform_from_key` of every vocab id for each row's key."""
    from vllm_torchtpu.kernels.top_p_sample import ID_MULT

    ids = torch.arange(vocab, dtype=torch.int32, device=keys.device)
    bits = _hash32(ids.unsqueeze(0) * ID_MULT + keys.unsqueeze(1))
    return ((bits >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


def keyed_row_uniform(keys: torch.Tensor) -> torch.Tensor:
    """f32 ``[rows]``: one uniform per row (vocab id 0 of `keyed_uniform`)."""
    return keyed_uniform(keys, 1).view(-1)


def counter_uniform_shards(
    counter: torch.Tensor, tp: int, rows: int, lanes: int, row_width: int, vocab: int
) -> torch.Tensor:
    """`counter_uniform((rows, vocab), counter)` laid out like gathered vocab
    shards ``[tp, rows, lanes]`` (id ``g * row_width + w``; columns past
    ``row_width`` and ids past ``vocab`` get uniforms nobody reads): the same
    uniform at every real (row, id), for TPU_SAMPLER_SHARD_LAYOUT."""
    g = torch.arange(tp, dtype=torch.int32, device=counter.device).view(tp, 1, 1)
    r = torch.arange(rows, dtype=torch.int32, device=counter.device).view(1, rows, 1)
    w = torch.arange(lanes, dtype=torch.int32, device=counter.device).view(1, 1, lanes)
    idx = r * vocab + g * row_width + w
    k1 = _fmix32(counter * _GOLDEN)
    k2 = _fmix32(counter ^ _KEY2_SALT)
    h = _fmix32(_fmix32(idx ^ k1) + k2)
    return ((h >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


def _synthetic_sample_and_assemble_keyed_impl(
    logits: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`synthetic_sample_and_assemble` on keyed uniforms (one key per
    request row, `STREAM_RECOVER`); also returns the advanced counter."""
    keys = stream_keys(rng_counter, logits.shape[0], STREAM_RECOVER)
    out = _synthetic_sample_and_assemble_impl(
        logits,
        recover_draft,
        accepted_count,
        temperatures,
        top_k,
        top_p,
        keys,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        topk_candidates,
        apply_topk_topp,
        apply_top_k,
    )
    return out, rng_counter + 1


synthetic_sample_and_assemble_keyed = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_synthetic_sample_and_assemble_keyed_impl)


def _verify_block_rows(
    x: torch.Tensor, rank: torch.Tensor, per_rank: int
) -> torch.Tensor:
    """`_rank_rows` for a vocabulary-wide ``[rows, vocab]`` verify input.
    When the block is not a whole number of 16-row tiles (e.g. 36 rows of a
    288-row verify over 8 ranks), the block reshape relayouts the whole
    ``[rows, vocab]`` array on TPU, so gather this rank's rows instead. Same
    rows, same values. Under TPU_SPEC_VERIFY_ROW_SPLIT_SLICE the block is
    one dynamic slice (`_rank_vocab_rows`)."""
    if _ROW_BLOCK_OP is not None:
        return _rank_vocab_rows(x, rank, per_rank)
    if per_rank % 16 == 0:
        return _rank_rows(x, rank, per_rank)
    rows = rank.to(torch.int64) * per_rank + torch.arange(
        per_rank, dtype=torch.int64, device=x.device
    )
    return x.index_select(0, rows)


def _rank_rows(x: torch.Tensor, rank: torch.Tensor, per_rank: int) -> torch.Tensor:
    """Block ``rank`` of ``per_rank`` rows of ``x`` (a block slice, not a row
    gather; see `synthetic_sample_rows_and_assemble`)."""
    blocks = x.reshape(-1, per_rank, *x.shape[1:])
    return blocks.index_select(0, rank.view(-1)).view(per_rank, *x.shape[1:])


# Built by `arm_row_block_slice` (TPU_SPEC_VERIFY_ROW_SPLIT_SLICE), eagerly:
# Dynamo cannot build a jax_op inside a traced function.
_ROW_BLOCK_OP = None


def arm_row_block_slice() -> None:
    """Build the jax op `_rank_vocab_rows` slices with (idempotent)."""
    global _ROW_BLOCK_OP
    if _ROW_BLOCK_OP is not None:
        return
    import jax
    from torch_tpu._internal import pallas

    def _block(x: jax.Array, start: jax.Array, *, per_rank: int) -> jax.Array:
        return jax.lax.dynamic_slice_in_dim(x, start[0], per_rank, axis=0)

    op = pallas.jax_op("pallas::verify_rank_row_block", _block)

    def _fake(x, start, *, per_rank):
        return x.new_empty((per_rank, *x.shape[1:]))

    op.register_fake(_fake)
    _ROW_BLOCK_OP = op


def _rank_vocab_rows(
    x: torch.Tensor, rank: torch.Tensor, per_rank: int
) -> torch.Tensor:
    """`_rank_rows` of a ``[rows, vocab]`` tensor. The reshape to
    ``[tp, per_rank, vocab]`` relayouts the whole tensor on TPU when
    ``per_rank`` is not a multiple of the 8-row tile (c32: 96 f32 rows x 200k
    vocab, ~0.09 ms; the bf16 logits ~0.05 ms). Under
    TPU_SPEC_VERIFY_ROW_SPLIT_SLICE one dynamic slice reads only the block's
    rows instead. Same values: both copy rows ``rank * per_rank`` onward."""
    if _ROW_BLOCK_OP is None:
        return _rank_rows(x, rank, per_rank)
    start = rank.view(-1).to(torch.int32) * per_rank
    return _ROW_BLOCK_OP(x, start, per_rank=per_rank)


def _gather_rank_tokens_and_assemble(
    sampled_rows: torch.Tensor,
    accepted_count: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
) -> torch.Tensor:
    """All-gather each rank's sampled block and lay out the whole batch, as
    `synthetic_sample_rows_and_assemble` does."""
    from vllm_torchtpu.distributed.pallas_all_reduce import tp_all_gather

    sampled = tp_all_gather(sampled_rows.float(), dim=0).to(torch.int32)
    return _assemble_synthetic(
        sampled,
        accepted_count,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def synthetic_sample_rows_and_assemble_keyed(
    logit_rows: torch.Tensor,
    rank: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`synthetic_sample_rows_and_assemble` with this rank's keys drawn
    in-graph (TPU_SAMPLER_KEYED_RNG): no eager ``[padded_reqs, vocab]`` draw,
    no row slice of it. The keys are the gathered draw's keys of this rank's
    rows, so the tokens equal `synthetic_sample_and_assemble_keyed`'s.
    Also returns the advanced counter."""
    per_rank = logit_rows.shape[0]
    keys = stream_keys(rng_counter, per_rank, STREAM_RECOVER, rank * per_rank)
    sampled_rows = _recover_tokens(
        logit_rows,
        _rank_rows(recover_draft, rank, per_rank),
        _rank_rows(temperatures, rank, per_rank),
        _rank_rows(top_k, rank, per_rank),
        _rank_rows(top_p, rank, per_rank),
        keys,
        topk_candidates,
        apply_topk_topp,
        None,
        apply_top_k=apply_top_k,
    )
    out = _gather_rank_tokens_and_assemble(
        sampled_rows,
        accepted_count,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
    return out, rng_counter + 1


# ---------------------------------------------------------------------------
# Shard layout (TPU_SAMPLER_SHARD_LAYOUT): the top-p kernel on the gathered
# vocab shards ``[tp, rows, padded shard]``. Callers take these only when the
# kernel serves the step (no top-k, no draft probabilities); the uniforms are
# keyed (one key per row) or the in-graph counter draw laid out like the
# shards (`counter_uniform_shards`, the same values as the dense draw).
# ---------------------------------------------------------------------------


def _shard_uniforms(
    logits: torch.Tensor,
    rng_counter: torch.Tensor,
    keyed: bool,
    row_width: int,
    vocab: int,
    row0: torch.Tensor | int = 0,
) -> torch.Tensor:
    tp, rows, lanes = logits.shape
    if keyed:
        return stream_keys(rng_counter, rows, STREAM_RECOVER, row0)
    return counter_uniform_shards(rng_counter, tp, rows, lanes, row_width, vocab)


def _synthetic_sample_shards_and_assemble_impl(
    logits: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    row_width: int,
    vocab: int,
    keyed: bool,
    apply_topk_topp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`synthetic_sample_and_assemble_rng` (``keyed`` False: the same
    uniforms) or `synthetic_sample_and_assemble_keyed` (``keyed``) on the
    gathered shards; also returns the advanced counter."""
    u = _shard_uniforms(logits, rng_counter, keyed, row_width, vocab)
    sampled = top_p_sample.recover_shards(
        logits,
        recover_draft,
        temperatures,
        top_p if apply_topk_topp else None,
        u,
        row_width,
        vocab,
    )
    out = _assemble_synthetic(
        sampled,
        accepted_count,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
    return out, rng_counter + 1


synthetic_sample_shards_and_assemble = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_synthetic_sample_shards_and_assemble_impl)


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def synthetic_sample_rows_shards_and_assemble(
    logit_rows: torch.Tensor,
    rank: torch.Tensor,
    recover_draft: torch.Tensor,
    accepted_count: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    row_width: int,
    vocab: int,
    apply_topk_topp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`synthetic_sample_rows_and_assemble_keyed` on this rank's block as the
    all-to-all delivers it, ``[tp, rows / tp, padded shard]`` (no relayout).
    Keyed only; also returns the advanced counter."""
    per_rank = logit_rows.shape[1]
    u = _shard_uniforms(
        logit_rows, rng_counter, True, row_width, vocab, rank * per_rank
    )
    sampled_rows = top_p_sample.recover_shards(
        logit_rows,
        _rank_rows(recover_draft, rank, per_rank),
        _rank_rows(temperatures, rank, per_rank),
        _rank_rows(top_p, rank, per_rank) if apply_topk_topp else None,
        u,
        row_width,
        vocab,
    )
    out = _gather_rank_tokens_and_assemble(
        sampled_rows,
        accepted_count,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
    return out, rng_counter + 1


# ---------------------------------------------------------------------------
# Real (non-synthetic) verify on keyed uniforms (TPU_SAMPLER_KEYED_RNG)
# ---------------------------------------------------------------------------


def sample_bonus(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """The runner's `sample_from_logits` (non-greedy), op for op: the bonus
    token per row ``[rows, 1]``."""
    sampling_eps = 1e-5  # tpu_runner.SAMPLING_EPS
    is_greedy = temperatures <= sampling_eps
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    scaled_logits = logits / safe_temperatures
    if apply_topk_topp:
        masked_logits = apply_top_k_top_p(
            scaled_logits, top_k, top_p, topk_candidates, apply_top_k
        )
    else:
        masked_logits = scaled_logits
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)


_bonus_vmem_op = None
_bonus_vmem_vocab = 0


def arm_bonus_vmem_kernel(vocab: int) -> bool:
    """Register the TPU_SAMPLER_BONUS_VMEM_KERNEL op for ``vocab`` eagerly,
    before any sampler graph traces. Returns whether it is armed."""
    global _bonus_vmem_op, _bonus_vmem_vocab
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.sample.top_k_top_p import arm_topp_vmem_kernel

    if not (envs.TPU_SAMPLER_BONUS_VMEM_KERNEL and arm_topp_vmem_kernel()):
        return False
    if _bonus_vmem_op is not None:
        return _bonus_vmem_vocab == vocab
    import functools

    from torch_tpu._internal import pallas

    from vllm_torchtpu.layers.adapter.sample import bonus_vmem, topp_vmem
    from vllm_torchtpu.logger import init_logger

    if topp_vmem.one_row_tiles(vocab) is None:
        init_logger(__name__).info(
            "TPU_SAMPLER_BONUS_VMEM_KERNEL: no served top-p order for vocab %d; "
            "the bonus rows keep the XLA sampler.",
            vocab,
        )
        return False
    op = pallas.jax_op(
        "pallas::bonus_vmem_sample",
        functools.partial(bonus_vmem.bonus_sample, vocab=vocab),
    )
    op.register_fake(
        lambda slab, fscal, iscal: slab.new_empty(slab.shape[:1], dtype=torch.int32)
    )
    _bonus_vmem_op, _bonus_vmem_vocab = op, vocab
    init_logger(__name__).info(
        "TPU_SAMPLER_BONUS_VMEM_KERNEL: keyed bonus sample in one Pallas call "
        "(vocab %d).",
        vocab,
    )
    return True


def _bonus_vmem_applies(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    topk_candidates: int,
    apply_top_k: bool,
) -> bool:
    """The armed op on bf16 TPU rows with bf16 temperatures, no top-k, and a
    row count whose top-p search `bonus_vmem` keeps in the served order (the
    vmem search's: not with TPU_SAMPLER_TOPP_CANDIDATES, which `topp_mask`
    would take first)."""
    if _bonus_vmem_op is None:
        return False
    from vllm_torchtpu.layers.adapter.sample import bonus_vmem, top_k_top_p

    if top_k_top_p._topp_threshold_op is not None:
        return False

    return (
        logits.device.type == "tpu"
        and logits.dim() == 2
        and logits.dtype == torch.bfloat16
        and temperatures.dtype == torch.bfloat16
        and logits.shape[-1] == _bonus_vmem_vocab
        and topk_candidates == 0
        and not apply_top_k
        and bonus_vmem.order_known(logits.shape[0], logits.shape[-1])
    )


def sample_bonus_vmem(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor,
    top_p: torch.Tensor,
    apply_topk_topp: bool,
) -> torch.Tensor:
    """`sample_bonus` with ``keyed_uniform(keys, vocab)`` (no top-k) through
    `bonus_vmem.bonus_sample`: the token per row ``[rows, 1]``. The ops up to
    the softmax's reductions are `sample_bonus`'s and torch.softmax's."""
    from vllm_torchtpu.layers.adapter.sample import bonus_vmem

    sampling_eps = 1e-5  # tpu_runner.SAMPLING_EPS
    is_greedy = temperatures <= sampling_eps
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    scaled_logits = logits / safe_temperatures
    row_max = scaled_logits.amax(dim=-1, keepdim=True).to(torch.float32)
    exp_sum = torch.exp(scaled_logits.to(torch.float32) - row_max).sum(
        dim=-1, keepdim=True
    )
    inv_sum = torch.ones_like(exp_sum) / exp_sum
    rows, vocab = logits.shape
    tiles = vocab // bonus_vmem.LANES
    slab = torch.nn.functional.pad(
        logits.reshape(rows, tiles, bonus_vmem.LANES),
        (0, 0, 0, bonus_vmem.slab_rows(vocab) - tiles),
    )
    fscal = torch.cat(
        [
            safe_temperatures.to(torch.float32),
            top_p.to(torch.float32),
            row_max,
            inv_sum,
        ],
        dim=1,
    )
    if apply_topk_topp:
        apply_top_p = top_p < 1.0
    else:
        apply_top_p = torch.zeros_like(top_p, dtype=torch.bool)
    iscal = torch.cat(
        [keys.view(rows, 1), is_greedy.to(torch.int32), apply_top_p.to(torch.int32)],
        dim=1,
    )
    assert _bonus_vmem_op is not None
    return _bonus_vmem_op(slab, fscal, iscal).view(rows, 1).to(torch.int64)


def _sample_bonus_block(
    bonus_block: torch.Tensor,
    req_temperatures: torch.Tensor,
    req_top_k: torch.Tensor,
    req_top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    rank: torch.Tensor | None,
    tp: int,
    topk_candidates: int,
    apply_topk_topp: bool,
    apply_top_k: bool,
) -> torch.Tensor:
    """TPU_SPEC_VERIFY_ROW_SPLIT_BONUS: the keyed bonus tokens ``[reqs]``
    from this rank's block ``rank`` of the bonus rows' logits
    ``[reqs / tp, vocab]``. Each row samples on its global row's
    `STREAM_BONUS` key and its own request's params, as in the unsplit
    `sample_bonus`; the ranks then all-gather the tokens in rank order."""
    from vllm_torchtpu.distributed.pallas_all_reduce import tp_all_gather

    tokens = _bonus_block_tokens(
        bonus_block,
        req_temperatures,
        req_top_k,
        req_top_p,
        rng_counter,
        rank,
        tp,
        topk_candidates,
        apply_topk_topp,
        apply_top_k,
    )
    gathered = tp_all_gather(tokens.to(torch.int32), dim=0)  # [reqs, 1]
    return gathered.view(-1).to(tokens.dtype)


def _bonus_block_tokens(
    bonus_block: torch.Tensor,
    req_temperatures: torch.Tensor,
    req_top_k: torch.Tensor,
    req_top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    rank: torch.Tensor | None,
    tp: int,
    topk_candidates: int,
    apply_topk_topp: bool,
    apply_top_k: bool,
) -> torch.Tensor:
    """The rank-local half of `_sample_bonus_block`: block ``rank``'s
    ``[reqs / tp, 1]`` int64 bonus tokens, before the all-gather."""
    per_rank = bonus_block.shape[0]
    num_reqs = req_temperatures.shape[0]
    if rank is None or per_rank * tp != num_reqs:
        raise ValueError(
            f"bonus logits {tuple(bonus_block.shape)} are not one rank's block of "
            f"{num_reqs} bonus rows over {tp} ranks"
        )
    keys = stream_keys(rng_counter, per_rank, STREAM_BONUS, rank * per_rank)
    temperatures = _rank_rows(req_temperatures, rank, per_rank)
    top_p = _rank_rows(req_top_p, rank, per_rank)
    if _bonus_vmem_applies(bonus_block, temperatures, topk_candidates, apply_top_k):
        tokens = sample_bonus_vmem(
            bonus_block, temperatures, keys, top_p, apply_topk_topp
        )
    else:
        tokens = sample_bonus(
            bonus_block,
            temperatures,
            keyed_uniform(keys, bonus_block.shape[-1]),
            _rank_rows(req_top_k, rank, per_rank),
            top_p,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )  # [per_rank, 1] int64
    return tokens


def _random_rejection_sample_keyed_impl(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    bonus_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    req_temperatures: torch.Tensor,
    req_top_k: torch.Tensor,
    req_top_p: torch.Tensor,
    rng_counter: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
    row_split_rank: torch.Tensor | None = None,
    row_split_tp: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The non-greedy verify of `tpu_runner._sample_spec_verify_chunk` --
    the bonus sample (`sample_bonus`) and `_random_rejection_sample_with_
    segment` -- in one program, every uniform keyed from ``rng_counter``
    (bonus, accept, recover streams) instead of three eager draws. The
    per-request params are expanded to the verify rows in-graph. Also
    returns the advanced counter.

    ``row_split_rank``/``row_split_tp`` (TPU_SAMPLER_KEYED_ROW_SPLIT): the
    rejection sampler's TPU_SPEC_VERIFY_ROW_SPLIT, each rank on its block of
    the verify rows. The recover keys are per global row, so a block slices
    exactly its rows' keys and the tokens equal the unsplit keyed verify's.
    ``target_logits`` may then hold only this rank's block
    (TPU_SPEC_VERIFY_ROW_SPLIT_HEAD); the streams are drawn over every
    verify row (the draft ids'). ``bonus_logits`` may likewise hold only
    this rank's block of the padded_num_reqs bonus rows
    (TPU_SPEC_VERIFY_ROW_SPLIT_BONUS): the block samples on its rows' keys,
    and its tokens and the verify rows' results share one all-gather."""
    num_rows = draft_token_ids.shape[0]
    accept_u = keyed_row_uniform(stream_keys(rng_counter, num_rows, STREAM_ACCEPT))
    recover_keys = stream_keys(rng_counter, num_rows, STREAM_RECOVER)
    row_temperatures, row_top_k, row_top_p = _segment_take(
        segment_ids, req_temperatures, req_top_k, req_top_p
    )
    gathered_split_rows = None
    if bonus_logits.shape[0] != req_temperatures.shape[0]:
        bonus_tokens = _bonus_block_tokens(
            bonus_logits,
            req_temperatures,
            req_top_k,
            req_top_p,
            rng_counter,
            row_split_rank,
            row_split_tp,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )
        # A bonus block implies the verify row split (its rank): the rows'
        # words, as `_split_verify_rows` computes them, ride the same gather.
        words = _verify_rows_block(
            target_logits,
            draft_token_ids.to(torch.int64),
            row_temperatures,
            row_top_k,
            row_top_p,
            recover_keys,
            row_split_rank,
            row_split_tp,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        )
        gathered_words, gathered_bonus = _gather_rank_blocks(
            words, bonus_tokens.to(torch.int32)
        )
        gathered_split_rows = _verify_words_split(gathered_words)
        bonus_token_ids = gathered_bonus.view(-1).to(bonus_tokens.dtype)
    else:
        bonus_u = keyed_uniform(
            stream_keys(rng_counter, bonus_logits.shape[0], STREAM_BONUS),
            bonus_logits.shape[-1],
        )
        bonus_token_ids = sample_bonus(
            bonus_logits,
            req_temperatures,
            bonus_u,
            req_top_k,
            req_top_p,
            topk_candidates,
            apply_topk_topp,
            apply_top_k,
        ).view(-1)
    out = _random_rejection_sample_with_segment_impl(
        draft_token_ids,
        target_logits,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        row_temperatures,
        row_top_k,
        row_top_p,
        accept_u,
        recover_keys,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_candidates,
        apply_topk_topp,
        None,
        apply_top_k,
        row_split_rank,
        row_split_tp,
        gathered_split_rows,
    )
    return out, rng_counter + 1


random_rejection_sample_keyed = torch.compile(
    backend="tpu", fullgraph=True, dynamic=False
)(_random_rejection_sample_keyed_impl)
