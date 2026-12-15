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
"""MiniMax M3's non-greedy spec-decode verify as one program.

The runner's unfused verify runs, per step, the bonus/target logits gather
(a materialized `[num_tokens, vocab]` copy), the bonus sampler, three eager
`[segment_ids]` gathers of the sampling parameters and the rejection sampler:
five programs. `spec_verify_sample_fused` traces the same math into one
graph, so the gathers fuse into their consumers. It takes the runner's
random draws in the runner's order (`runner/spec_verify_inputs.py` builds
them), so the tokens are the same.

Two exact reductions of the vocabulary-wide work are part of this program:
- synthetic acceptance recovers one row per request (the first rejected
  slot) instead of every draft row (`_random_rejection_sample_with_segment_impl`);
- when no running request sets top-k, the top-k bisection is left out of the
  graph and top-p kept (`apply_top_k=False`; every row's top_k is 0 then).

The model plan's `spec_verify` slot picks `FusedSpecVerify`; the runner hooks
(`runner.MiniMaxM3Hooks.sample_verify_chunk`, `precompile`) call it.
"""

from collections.abc import Sequence
from dataclasses import replace

import torch

from vllm_torchtpu.compilation.decorators import tpu_compile
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p_candidates,
    topk_mask,
    topp_mask,
)
from vllm_torchtpu.runner.spec_verify_inputs import SpecVerifyInputs
from vllm_torchtpu.utils import synchronize_tensors

SAMPLING_EPS = 1e-5


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Masks logits to the top-k values, then to the top-p mass.

    Rows with top_k <= 0 skip top-k and rows with top_p >= 1 skip top-p.
    `apply_top_k=False` drops the top-k bisection (32 reductions over the
    vocabulary) from the graph; the caller passes it only when every row has
    top_k <= 0, where the bisection's result is discarded anyway.
    """
    if topk_candidates > 0:
        return apply_top_k_top_p_candidates(logits, top_k, top_p, topk_candidates)
    if apply_top_k:
        should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
        topk_masked = topk_mask(logits, top_k, MASKED_LOGIT_VALUE)
        masked_logits = torch.where(should_apply_topk, topk_masked, logits)
    else:
        masked_logits = logits

    should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
    topp_masked = topp_mask(masked_logits, top_p, MASKED_LOGIT_VALUE)
    return torch.where(should_apply_topp, topp_masked, masked_logits)


def sample_rows(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """The non-greedy body of `TPUModelRunner.sample_from_logits`: Gumbel-max
    over the temperature-scaled, top-k/top-p masked logits; greedy rows
    (temperature <= SAMPLING_EPS) take the raw argmax. Returns [rows, 1]."""
    is_greedy = temperatures <= SAMPLING_EPS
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
    are recomputed from `target_logits` when not given.
    """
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
) -> torch.Tensor:
    """Vectorized non-greedy speculative decoding validation in Torch.

    With `draft_probs` (the distribution q each draft token x was sampled
    from) this is standard speculative sampling: accept iff u < p(x) / q(x),
    recover from the residual max(0, p - q). Without it the draft is treated
    as one-hot at x: accept iff u < p(x), recover from p with x removed.
    Both are exact for the target distribution p.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0

    target_probs = None
    target_logits_argmax = None
    if synthetic_mode:
        # The schedule alone decides acceptance, so the target distribution
        # is needed only to recover the first rejected slot of each request.
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        is_greedy = temperatures.squeeze(-1) == 0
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
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[
            safe_segment_ids
        ]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        if synthetic_mode:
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


@tpu_compile
def spec_verify_sample_fused(
    logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    max_draft_tokens: int,
    topk_candidates: int = 0,
    apply_topk_topp: bool = True,
    apply_top_k: bool = True,
) -> torch.Tensor:
    """Bonus sampling and non-greedy rejection of one verify chunk.

    `temperatures`, `top_k`, `top_p` are per request ([num_reqs, 1], as from
    `_build_padded_sampling_params`); `bonus_u` [num_reqs, vocab], `accept_u`
    [num_tokens] and `recover_u` [num_tokens, vocab] are the draws the unfused
    path takes, in its order. Returns the rejection sampler's
    [num_reqs, max_draft_tokens + 1] tokens.
    """
    bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
    target_logits = torch.index_select(logits, 0, target_logits_indices)
    bonus_token_ids = sample_rows(
        bonus_logits,
        temperatures,
        bonus_u,
        top_k,
        top_p,
        topk_candidates,
        apply_topk_topp,
        apply_top_k,
    ).view(-1)
    # Padding slots carry segment id num_reqs, which can equal the padded
    # request count; clamp as the TPU gather of the unfused path does. Their
    # rows are masked out of the result either way.
    param_rows = segment_ids.clamp(max=temperatures.shape[0] - 1)
    return _random_rejection_sample_with_segment_impl(
        draft_token_ids,
        target_logits,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures[param_rows],
        top_k[param_rows],
        top_p[param_rows],
        accept_u,
        recover_u,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_candidates,
        apply_topk_topp,
        None,
        apply_top_k,
    )


class FusedSpecVerify:
    """The non-greedy verify of `MiniMaxM3Hooks.sample_verify_chunk` over
    `spec_verify_sample_fused`, on `runner.spec_verify_inputs` inputs."""

    def sample(self, inputs: SpecVerifyInputs) -> torch.Tensor:
        # Under speculative decoding the top-k bisection is dropped when
        # top-k/top-p is applied and no running request sets top-k.
        apply_top_k = not inputs.apply_topk_topp or inputs.any_top_k
        return spec_verify_sample_fused(
            inputs.logits,
            inputs.bonus_logits_indices,
            inputs.target_logits_indices,
            inputs.draft_token_ids,
            inputs.num_draft_tokens,
            inputs.segment_ids,
            inputs.group_indices,
            inputs.temperatures,
            inputs.top_k,
            inputs.top_p,
            inputs.bonus_u,
            inputs.accept_u,
            inputs.recover_u,
            inputs.synthetic_conditional_rates,
            inputs.synthetic_mode,
            inputs.max_draft_tokens,
            topk_candidates=inputs.topk_candidates,
            apply_topk_topp=inputs.apply_topk_topp,
            apply_top_k=apply_top_k,
        )

    def precompile(
        self,
        inputs: SpecVerifyInputs,
        sampler_variants: Sequence[tuple[int, bool]],
    ) -> None:
        """Every variant `sample` can pick: the runner's (topk_candidates,
        apply_topk_topp) choices with top-k, then the top-p-only graph."""
        variants = [(*variant, True) for variant in sampler_variants]
        variants.append((0, True, False))
        for topk_candidates, apply_topk_topp, any_top_k in variants:
            out = self.sample(
                replace(
                    inputs,
                    topk_candidates=topk_candidates,
                    apply_topk_topp=apply_topk_topp,
                    any_top_k=any_top_k,
                )
            )
            synchronize_tensors(out)


FUSED_SPEC_VERIFY = FusedSpecVerify()
