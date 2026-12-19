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

from vllm_torchtpu.compilation.direct_call import direct_compile
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)
from vllm_torchtpu.layers.adapter.sample.uniform_draws import (
    uniform_draws,
    uniform_draws_like,
)
from vllm_torchtpu.layers.core import table_lookup

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

# Placeholder token ID for rejected tokens
PLACEHOLDER_TOKEN_ID = -1
# The fused decode program's first-mismatch index when every draft is accepted
# (`fused_draw_and_verify_head_ids`): above any group index.
_NO_MISMATCH = 1 << 30
# Added to the per-token temperature before dividing the target logits. Greedy
# rows carry temperature == 0.0, so dividing by this tiny value sharpens their
# logits into a one-hot at argmax -> deterministic accept/recover for free
# (mirrors JAX tpu-inference's `logits /= (temperatures + 1e-9)`).
TEMPERATURE_EPS = 1e-9
# Rows whose temperature is at or below this sample greedily.
SAMPLING_EPS = 1e-5


def gumbel_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> torch.Tensor:
    """Sample one token per row by Gumbel-max on the shaped logits.

    ``u`` holds one uniform draw per logit; rows at temperature
    <= SAMPLING_EPS take the plain argmax. Returns [rows, 1].
    """
    is_greedy = temperatures <= SAMPLING_EPS
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    scaled_logits = logits / safe_temperatures
    masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p)
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, logits, noisy_logits)
    return torch.argmax(final_logits, dim=-1, keepdim=True)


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
        target_logits: torch.Tensor,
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
        draft_logits: torch.Tensor | None = None,
        draft_valid: torch.Tensor | None = None,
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
            draft_logits=draft_logits,
            draft_valid=draft_valid,
        )

    def forward(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_logits: torch.Tensor,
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
        draft_logits: torch.Tensor | None = None,
        draft_valid: torch.Tensor | None = None,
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
          top_k: Per-draft-token top-k values, padded to target_logits; None
            when no row filters by top-k.
          top_p: Per-draft-token top-p values, padded to target_logits; None
            when no row filters by top-p.
          accept_u: Uniform random values for draft accept/reject decisions.
          recover_u: Uniform random values used to sample recovered tokens.
          do_sampling: Whether to use probabilistic rejection sampling. False
            keeps the existing greedy rejection path.
          draft_logits: With do_sampling, the pre-temperature logits [num_tokens,
            vocab] of drafts SAMPLED from softmax(draft_logits / temperature);
            see `_draft_token_probs`.
          draft_valid: [num_tokens] bool, required with draft_logits.

        Returns:
          A tensor of shape [batch_size, max_draft_tokens + 1] containing the
          accepted tokens and bonus tokens, padded with PLACEHOLDER_TOKEN_ID.
        """
        if do_sampling:
            if temperatures is None or accept_u is None or recover_u is None:
                raise ValueError(
                    "Non-greedy rejection sampling requires temperatures, "
                    "accept_u, and recover_u."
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
                draft_logits,
                draft_valid,
            )
        assert draft_logits is None, "draft logits need do_sampling"
        if self.synthetic_mode and accept_u is None:
            raise ValueError("Synthetic rejection sampling requires accept_u.")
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

    def greedy_from_token_ids(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        target_token_ids: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        accept_u: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Validate drafts against already reduced target token IDs."""
        if self.synthetic_mode and accept_u is None:
            raise ValueError("Synthetic rejection sampling requires accept_u.")
        return _greedy_rejection_sample_from_token_ids(
            draft_token_ids,
            target_token_ids,
            num_draft_tokens,
            bonus_token_ids,
            segment_ids,
            group_indices,
            max_draft_tokens,
            accept_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
        )

    def greedy_from_head_ids(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        head_token_ids: torch.Tensor,
        bonus_indices: torch.Tensor,
        target_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        accept_u: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``greedy_from_token_ids`` on the fused greedy head's per-row IDs.

        Selecting the bonus and target rows runs in the same compiled program
        as the validation, instead of as a separate program before it.
        """
        if self.synthetic_mode and accept_u is None:
            raise ValueError("Synthetic rejection sampling requires accept_u.")
        return _greedy_rejection_sample_from_head_ids(
            draft_token_ids,
            head_token_ids,
            bonus_indices,
            target_indices,
            num_draft_tokens,
            segment_ids,
            group_indices,
            max_draft_tokens,
            accept_u,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
        )

    def synthetic_from_head_ids(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        head_token_ids: torch.Tensor,
        bonus_indices: torch.Tensor,
        target_indices: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        rng_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``greedy_from_head_ids`` under synthetic acceptance, as one program
        that draws its accept uniforms from ``rng_state`` (``uniform_draws``).
        Returns the selected tokens and the generator state for the next call.
        """
        assert self.synthetic_mode
        return _draw_and_verify_head_ids(
            draft_token_ids,
            head_token_ids,
            bonus_indices,
            target_indices,
            num_draft_tokens,
            segment_ids,
            group_indices,
            max_draft_tokens,
            rng_state,
            self.synthetic_conditional_rates,
        )

    def sample_and_verify(
        self,
        logits: torch.Tensor,
        bonus_indices: torch.Tensor,
        target_indices: torch.Tensor,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        group_indices: torch.Tensor,
        max_draft_tokens: int,
        temperatures: torch.Tensor,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        rng_state: torch.Tensor,
        draft_logits: torch.Tensor | None = None,
        draft_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Non-greedy verify of one chunk as a single compiled program.

        Draws its uniforms from ``rng_state`` (``uniform_draws``) inside the
        program, then verifies with one sample per request
        (``_sample_one_row_per_request``). ``temperatures``, ``top_k`` and
        ``top_p`` are per request ([padded_num_reqs, 1]); ``draft_logits`` and
        ``draft_valid`` as in `forward`, per draft slot. Returns the selected
        tokens and the generator state for the next call.
        """
        assert draft_logits is None or not self.synthetic_mode
        return _draw_and_verify(
            logits,
            bonus_indices,
            target_indices,
            draft_token_ids,
            num_draft_tokens,
            segment_ids,
            group_indices,
            max_draft_tokens,
            temperatures,
            top_k,
            top_p,
            rng_state,
            self.synthetic_conditional_rates,
            self.synthetic_mode,
            draft_logits,
            draft_valid,
        )


def _draft_token_probs(
    draft_logits: torch.Tensor,
    draft_valid: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The draft distribution of sampled drafts, per draft slot.

    A draft x drawn from q = softmax(draft_logits / T) (DSpark's probabilistic
    drafting) is verified with the Leviathan test u * q(x) <= p(x), and a
    rejection resamples from max(0, p - q): that accepts sum(min(p, q)) of the
    mass where a greedy test (q a delta at x) accepts p(x). A slot keeps the
    delta test, exact for any x, unless ``draft_valid`` says its logits are the
    ones its draft was drawn from; greedy (T = 0) slots keep it too, and so
    does a slot whose q is NaN (a NaN or +inf logit, or no finite logit, in its
    row), whose ratio test and residual would otherwise be NaN.
    Returns q [slots, vocab], q(x) [slots] (1 for a delta slot) and the
    slots whose q applies.
    """
    draft_probs = torch.softmax(
        draft_logits.to(torch.float32)
        / (temperatures.to(torch.float32).view(-1, 1) + TEMPERATURE_EPS),
        dim=-1,
    )
    token_probs = draft_probs.gather(
        -1, draft_token_ids.clamp(min=0).to(torch.int64).unsqueeze(-1)
    ).squeeze(-1)
    use_q = (
        draft_valid
        & (temperatures.view(-1) > SAMPLING_EPS)
        & torch.isfinite(token_probs)
    )
    return draft_probs, torch.where(use_q, token_probs, 1.0), use_q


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
    return _greedy_rejection_sample_from_token_ids(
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
def _greedy_rejection_sample_from_head_ids(
    draft_token_ids: torch.Tensor,
    head_token_ids: torch.Tensor,
    bonus_indices: torch.Tensor,
    target_indices: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    no_mismatch: int | None = None,
) -> torch.Tensor:
    return _greedy_rejection_sample_from_token_ids(
        draft_token_ids,
        torch.index_select(head_token_ids, 0, target_indices),
        num_draft_tokens,
        torch.index_select(head_token_ids, 0, bonus_indices),
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
        no_mismatch,
    )


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _greedy_rejection_sample_from_token_ids(
    draft_token_ids: torch.Tensor,
    target_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    accept_u: torch.Tensor | None,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    no_mismatch: int | None = None,
) -> torch.Tensor:
    """Validate greedy drafts after reducing the vocabulary dimension.

    ``no_mismatch`` replaces the token count as a request's first-mismatch
    index when every draft is accepted (any value above every group index
    gives the same outputs): a program traced with a dynamic token count must
    not build a tensor from it."""
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    target_logits_argmax = target_token_ids.to(torch.int32)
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
    large_value = total_tokens if no_mismatch is None else no_mismatch

    if total_tokens > 0:
        if synthetic_mode:
            assert accept_u is not None
            assert synthetic_conditional_rates is not None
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
        first_mismatch_idx_broadcast = table_lookup.take(
            first_mismatch_idx_per_segment, safe_segment_ids
        )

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


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _random_rejection_sample_with_segment(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_logits: torch.Tensor | None = None,
    draft_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch."""
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    vocab_size = target_logits.shape[-1]

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)

    # Shape the target distribution with temperature + top-k/top-p, then
    # softmax. Greedy rows carry temperature == 0.0, so dividing by
    # (temperatures + TEMPERATURE_EPS) collapses them to a one-hot at argmax.
    scaled_logits = target_logits.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    masked_logits = apply_top_k_top_p(scaled_logits, top_k, top_p)
    target_probs = torch.softmax(masked_logits, dim=-1)

    # Accept test is the Leviathan ratio min(1, p(x) / q(x))
    # Our draft is greedy for now, so for q: drafted token
    # x (q(x) == 1, 0 elsewhere) and the ratio collapses to p(x).
    target_token_probs = target_probs.gather(
        -1, safe_draft_token_ids.unsqueeze(-1)
    ).squeeze(-1)
    draft_probs = use_q = None
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    elif draft_logits is not None:
        assert draft_valid is not None
        draft_probs, draft_token_probs, use_q = _draft_token_probs(
            draft_logits, draft_valid, draft_token_ids, temperatures
        )
        accepted = target_token_probs >= accept_u * draft_token_probs
    else:
        accepted = target_token_probs >= accept_u
    accepted = accepted & valid_draft_token_ids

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
    if draft_probs is not None:
        assert use_q is not None
        recovered_dist = torch.where(
            (use_q & valid_draft_token_ids).unsqueeze(-1),
            torch.clamp(target_probs - draft_probs, min=0.0),
            recovered_dist,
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
    # A synthetic rejection can reject a greedy draft that matches the target
    # argmax. In that case p and q are the same one-hot distribution, leaving
    # no residual mass. Match upstream's greedy path by recovering the target
    # argmax instead of letting argmax(all-zero) fall through to token 0.
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    recovered_token_ids = torch.where(
        has_recovery_mass,
        recovered_token_ids,
        torch.argmax(target_probs, dim=-1).to(torch.int32),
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


def _sample_one_row_per_request(
    logits: torch.Tensor,
    bonus_indices: torch.Tensor,
    target_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    sample_u: torch.Tensor,
    accept_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_logits: torch.Tensor | None = None,
    draft_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-greedy verify with one vocabulary-wide sample per request.

    Each request emits exactly one sampled token: the bonus token when every
    draft is accepted, else the recovered token at its first rejection. So
    the accept test runs first and then one Gumbel-max pass over one logits
    row per request picks that token, from ``sample_u`` [num_reqs, vocab]:
    the bonus row as ``gumbel_sample`` does, or the rejected slot's target row
    with the draft token excluded, which samples the residual max(0, p - q)
    of a greedy draft q (Gumbel-max over log p restricted to tokens other
    than the draft). Greedy requests take the row's argmax either way.
    ``temperatures``, ``top_k`` and ``top_p`` are per request ([num_reqs, 1]);
    ``accept_u`` holds one uniform per draft slot. With ``draft_logits`` and
    ``draft_valid`` (per draft slot), sampled drafts take the ratio test and
    the residual max(0, p - q) (`_draft_token_probs`).
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    # The bookkeeping below is on a few dozen int32 entries: dense compares
    # and sums over [num_reqs, slots] fuse, where gathers, scatters and int64
    # indices would each be a separate small op.
    draft_token_ids = draft_token_ids.to(torch.int32)
    segment_ids = segment_ids.to(torch.int32)
    group_indices = group_indices.to(torch.int32)
    num_draft_tokens = num_draft_tokens.to(torch.int32)

    residual = use_q = None
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        accepted = accept_u < table_lookup.take(
            synthetic_conditional_rates, group_indices
        )
    else:
        # Accept test is the Leviathan ratio min(1, p(x) / q(x)); the draft is
        # greedy (q(x) == 1), so it collapses to p(x).
        target_logits = torch.index_select(logits, 0, target_indices)
        scaled_logits = target_logits.to(torch.float32) / (
            temperatures[segment_ids].to(torch.float32) + TEMPERATURE_EPS
        )
        masked_logits = apply_top_k_top_p(
            scaled_logits,
            None if top_k is None else top_k[segment_ids],
            None if top_p is None else top_p[segment_ids],
        )
        target_probs = torch.softmax(masked_logits, dim=-1)
        target_token_probs = target_probs.gather(
            -1, draft_token_ids.clamp(min=0).to(torch.int64).unsqueeze(-1)
        ).squeeze(-1)
        if draft_logits is None:
            accepted = target_token_probs >= accept_u
        else:
            assert draft_valid is not None
            draft_probs, draft_token_probs, use_q = _draft_token_probs(
                draft_logits, draft_valid, draft_token_ids, temperatures[segment_ids]
            )
            accepted = target_token_probs >= accept_u * draft_token_probs
            residual = torch.clamp(target_probs - draft_probs, min=0.0)
    accepted = accepted & (draft_token_ids >= 0)

    # [num_reqs, slots]: slot t holds draft group_indices[t] of its request;
    # only declared draft slots take part.
    requests = torch.arange(batch_size, dtype=torch.int32, device=device)
    in_request = (segment_ids.unsqueeze(0) == requests.unsqueeze(1)) & (
        group_indices.unsqueeze(0) < num_draft_tokens.unsqueeze(1)
    )
    first_rejection = (
        torch.where(in_request & ~accepted, group_indices, total_tokens)
        .min(dim=1)
        .values
    )
    all_accepted = first_rejection == total_tokens
    accepted_count = torch.where(all_accepted, num_draft_tokens, first_rejection)

    # The row each request samples from: its first rejected slot's target row,
    # else its bonus row; a rejected slot's draft is excluded (none for -1).
    at_rejection = in_request & (
        group_indices.unsqueeze(0) == first_rejection.unsqueeze(1)
    )

    def at_first_rejection(values: torch.Tensor) -> torch.Tensor:
        picked = torch.where(at_rejection, values.unsqueeze(0), 0)
        return picked.sum(1, dtype=torch.int32)

    sample_rows = torch.where(
        all_accepted, bonus_indices, at_first_rejection(target_indices)
    )
    excluded_token_ids = torch.where(
        all_accepted, -1, at_first_rejection(draft_token_ids)
    )

    row_logits = torch.index_select(logits, 0, sample_rows).to(torch.float32)
    is_greedy = temperatures <= SAMPLING_EPS
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    masked_logits = apply_top_k_top_p(row_logits / safe_temperatures, top_k, top_p)
    sample_u = torch.clamp(
        sample_u,
        min=torch.finfo(sample_u.dtype).tiny,
        max=1.0 - torch.finfo(sample_u.dtype).eps,
    )
    gumbel = -torch.log(-torch.log(sample_u))
    noisy_logits = masked_logits + gumbel
    vocab_ids = torch.arange(logits.shape[-1], dtype=torch.int32, device=device)
    vocab_ids = vocab_ids.unsqueeze(0)
    noisy_logits = torch.where(
        vocab_ids == excluded_token_ids.unsqueeze(1), float("-inf"), noisy_logits
    )
    if residual is not None:
        assert use_q is not None
        # A sampled draft's rejection draws from its slot's max(0, p - q).
        slots = torch.arange(total_tokens, dtype=torch.int32, device=device)
        residual_rows = torch.index_select(residual, 0, at_first_rejection(slots))
        from_residual = ~all_accepted & (at_first_rejection(use_q.to(torch.int32)) > 0)
        noisy_logits = torch.where(
            from_residual.unsqueeze(1), torch.log(residual_rows) + gumbel, noisy_logits
        )
    best, sampled = torch.max(torch.where(is_greedy, row_logits, noisy_logits), dim=-1)
    # With the draft excluded, only filtered-out tokens may be left: the
    # residual has no mass and the slot takes the draft, as p's argmax. A
    # residual that is merely tiny (p(draft) ~ 1 at a low temperature) is
    # still sampled, where a softmax over it would have underflowed to zero.
    sampled_token_ids = torch.where(
        (excluded_token_ids >= 0) & (best <= MASKED_LOGIT_VALUE / 2),
        excluded_token_ids,
        sampled.to(torch.int32),
    )

    # Accepted drafts, then the sampled token (the recovered one at the first
    # rejection, else the bonus after the last draft), then placeholders.
    columns = torch.arange(max_draft_tokens + 1, dtype=torch.int32, device=device)
    in_column = in_request.unsqueeze(1) & (
        group_indices.view(1, 1, -1) == columns.view(1, -1, 1)
    )
    drafts = torch.where(in_column, draft_token_ids.view(1, 1, -1), 0).sum(
        -1, dtype=torch.int32
    )
    accepted_count = accepted_count.unsqueeze(1)
    return torch.where(
        columns < accepted_count,
        drafts,
        torch.where(
            columns == accepted_count,
            sampled_token_ids.unsqueeze(1),
            PLACEHOLDER_TOKEN_ID,
        ),
    ).to(torch.int32)


@direct_compile(backend="tpu")
def _draw_and_verify(
    logits: torch.Tensor,
    bonus_indices: torch.Tensor,
    target_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    rng_state: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_logits: torch.Tensor | None = None,
    draft_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sample_u, accept_u, rng_state = uniform_draws(
        rng_state, bonus_indices.shape[0], logits.shape[-1], draft_token_ids.shape[0]
    )
    selected_tokens = _sample_one_row_per_request(
        logits,
        bonus_indices,
        target_indices,
        draft_token_ids,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures,
        top_k,
        top_p,
        sample_u,
        accept_u,
        synthetic_conditional_rates,
        synthetic_mode,
        draft_logits,
        draft_valid,
    )
    return selected_tokens, rng_state


@direct_compile(backend="tpu")
def _draw_and_verify_head_ids(
    draft_token_ids: torch.Tensor,
    head_token_ids: torch.Tensor,
    bonus_indices: torch.Tensor,
    target_indices: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    rng_state: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, accept_u, rng_state = uniform_draws(rng_state, 0, 0, draft_token_ids.shape[0])
    selected_tokens = _greedy_rejection_sample_from_head_ids(
        draft_token_ids,
        head_token_ids,
        bonus_indices,
        target_indices,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        True,
    )
    return selected_tokens, rng_state


def fused_draw_and_verify_head_ids(
    draft_token_ids: torch.Tensor,
    head_token_ids: torch.Tensor,
    bonus_indices: torch.Tensor,
    target_indices: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    rng_state: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_draw_and_verify_head_ids` (same draws, same tokens) traced into the
    fused decode program (TPU_DEEPSEEK_V41_CED_FUSED_TARGET_HEAD), whose token
    count is a dynamic dim: the draw count comes from a tensor's shape and the
    no-mismatch index is a constant."""
    accept_u, rng_state = uniform_draws_like(rng_state, draft_token_ids)
    selected_tokens = _greedy_rejection_sample_from_head_ids(
        draft_token_ids,
        head_token_ids,
        bonus_indices,
        target_indices,
        num_draft_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        accept_u,
        synthetic_conditional_rates,
        True,
        _NO_MISMATCH,
    )
    return selected_tokens, rng_state
