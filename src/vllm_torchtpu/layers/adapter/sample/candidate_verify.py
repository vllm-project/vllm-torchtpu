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
"""Non-greedy speculative verify on each row's top-k candidate blocks.

When every request keeps 1 <= top_k <= num_blocks // 2, the distribution left
after top-k and top-p lies inside the `num_blocks` blocks of CANDIDATE_BLOCK
logits with the largest maxima (see `apply_top_k_top_p_candidates`). This
program samples the bonus token, runs the accept test and samples the recovery
token on those candidates only. The only vocabulary-wide work is one block-max
pass over the verify logits; the separate path gathers full logits rows, draws
a uniform per vocabulary entry and makes several full-vocabulary passes in
each of its two samplers.

Outputs match `RejectionSampler` with `do_sampling=True` and
`topk_candidates=num_blocks` in distribution. They do not match seed for seed:
the noise is drawn per candidate, not per vocabulary entry.
"""

import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    apply_top_k_top_p,
)

# Same greedy threshold as the runner's sample_from_logits.
SAMPLING_EPS = 1e-5


def num_candidates(num_blocks: int) -> int:
    """Candidates per row, the width of the bonus and recovery noise."""
    return num_blocks * CANDIDATE_BLOCK


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def candidate_verify(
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
    max_draft_tokens: int,
    num_blocks: int,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
) -> torch.Tensor:
    """Samples bonus tokens and verifies drafts on candidate blocks.

    Args:
      logits: [rows, vocab] logits of the verify positions; vocab a multiple
        of CANDIDATE_BLOCK.
      bonus_logits_indices: [num_reqs] row of each request's bonus position.
      target_logits_indices: [num_tokens] row of each draft position.
      draft_token_ids: [num_tokens] drafted tokens, -1 for invalid ones.
      num_draft_tokens: [num_reqs] drafts per request.
      segment_ids: [num_tokens] request of each draft position.
      group_indices: [num_tokens] index within its request.
      temperatures, top_k, top_p: [num_reqs, 1] per-request parameters; rows
        with temperature <= SAMPLING_EPS are greedy.
      bonus_u: [num_reqs, num_candidates(num_blocks)] uniform noise.
      accept_u: [num_tokens] uniform noise for the accept test.
      recover_u: [num_tokens, num_candidates(num_blocks)] uniform noise.
      max_draft_tokens: K.
      num_blocks: candidate blocks per row.
      synthetic_conditional_rates, synthetic_mode: as in RejectionSampler.

    Returns:
      [num_reqs, max_draft_tokens + 1] accepted tokens, the recovered or bonus
      token, then PLACEHOLDER_TOKEN_ID.
    """
    num_reqs = bonus_logits_indices.shape[0]
    total_tokens = draft_token_ids.shape[0]
    device = logits.device
    num_rows, vocab_size = logits.shape
    blocks_per_row = vocab_size // CANDIDATE_BLOCK

    # Bonus rows first, then draft rows; each row takes its request's params.
    rows = torch.cat([bonus_logits_indices, target_logits_indices]).to(torch.int64)
    row_req = torch.cat(
        [
            torch.arange(num_reqs, device=device),
            segment_ids.to(torch.int64).clamp(min=0, max=num_reqs - 1),
        ]
    )
    flat_blocks = logits.reshape(num_rows * blocks_per_row, CANDIDATE_BLOCK)
    block_max = logits.reshape(num_rows, blocks_per_row, CANDIDATE_BLOCK).amax(-1)
    row_block_max = block_max.index_select(0, rows)
    row_block_base = rows * blocks_per_row

    # Greedy token: the first block holding the row max, then the first index
    # of the max inside it, which is torch.argmax over the full row.
    first_block = torch.argmax(row_block_max, dim=-1)
    first_rows = flat_blocks.index_select(0, row_block_base + first_block)
    greedy_tokens = (
        first_block * CANDIDATE_BLOCK + torch.argmax(first_rows, dim=-1)
    ).to(torch.int32)

    block_ids = torch.topk(row_block_max, num_blocks, dim=-1, sorted=False).indices
    candidates = flat_blocks.index_select(
        0, (row_block_base.unsqueeze(-1) + block_ids).reshape(-1)
    ).reshape(rows.shape[0], num_blocks * CANDIDATE_BLOCK)
    candidate_ids = (
        block_ids.unsqueeze(-1) * CANDIDATE_BLOCK
        + torch.arange(CANDIDATE_BLOCK, device=device)
    ).reshape(rows.shape[0], num_blocks * CANDIDATE_BLOCK)

    row_temps = temperatures.index_select(0, row_req).to(torch.float32)
    is_greedy = row_temps.squeeze(-1) <= SAMPLING_EPS
    scaled = candidates.to(torch.float32) / (row_temps + TEMPERATURE_EPS)
    masked = apply_top_k_top_p(
        scaled, top_k.index_select(0, row_req), top_p.index_select(0, row_req)
    )
    tiny = torch.finfo(torch.float32).tiny
    eps = torch.finfo(torch.float32).eps

    # Bonus token: Gumbel-max over the masked candidates.
    bonus_masked = masked[:num_reqs]
    gumbel = -torch.log(-torch.log(torch.clamp(bonus_u, min=tiny, max=1.0 - eps)))
    bonus_pick = torch.argmax(bonus_masked + gumbel, dim=-1, keepdim=True)
    bonus_token_ids = torch.where(
        is_greedy[:num_reqs],
        greedy_tokens[:num_reqs],
        candidate_ids[:num_reqs].gather(-1, bonus_pick).squeeze(-1).to(torch.int32),
    )

    # Accept test on the draft rows, as RejectionSampler with greedy drafting:
    # accept iff u < p(x); a draft outside the candidates has p(x) == 0.
    draft_greedy = is_greedy[num_reqs:]
    draft_greedy_tokens = greedy_tokens[num_reqs:]
    probs = torch.softmax(masked[num_reqs:], dim=-1)
    draft_ids = candidate_ids[num_reqs:]
    drafts = draft_token_ids.to(torch.int64)
    valid_drafts = drafts >= 0
    is_draft = (draft_ids == drafts.unsqueeze(-1)) & valid_drafts.unsqueeze(-1)
    draft_token_probs = torch.where(is_draft, probs, torch.zeros_like(probs)).sum(-1)
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        accepted = accept_u < synthetic_conditional_rates[group_indices.to(torch.int64)]
    else:
        accepted = torch.where(
            draft_greedy,
            drafts == draft_greedy_tokens.to(torch.int64),
            accept_u < draft_token_probs,
        )
    accepted = accepted & valid_drafts

    # Recovery from p with the draft removed, by the exponential race.
    residual = torch.where(is_draft, torch.zeros_like(probs), probs)
    exp_noise = -torch.log(torch.clamp(recover_u, min=tiny, max=1.0 - eps))
    recover_pick = torch.argmax(residual / (exp_noise + tiny), dim=-1, keepdim=True)
    recovered = draft_ids.gather(-1, recover_pick).squeeze(-1).to(torch.int32)
    has_mass = torch.any(residual > 0, dim=-1)
    recovered = torch.where(draft_greedy | ~has_mass, draft_greedy_tokens, recovered)

    return _assemble(
        draft_token_ids,
        accepted,
        recovered,
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        total_tokens,
    )


def _assemble(
    draft_token_ids: torch.Tensor,
    accepted: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    total_tokens: int,
) -> torch.Tensor:
    """Accepted prefix, then the recovered token at the first rejection or the
    bonus token after a fully accepted row; the layout of
    `_random_rejection_sample_with_segment`."""
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device
    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = num_draft_tokens.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = torch.tensor(total_tokens, dtype=torch.int32, device=device)
    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted, group_indices, large_value
        )
        first_rejection = torch.min(
            torch.where(match_mask, rejection_indices.unsqueeze(0), large_value),
            dim=1,
        ).values
        first_rejection_bcast = first_rejection[
            segment_ids.clamp(min=0, max=batch_size - 1)
        ]
        main_tokens = torch.where(
            valid_slot_mask & (group_indices < first_rejection_bcast),
            draft_token_ids.to(torch.int32),
            torch.where(
                valid_slot_mask & (group_indices == first_rejection_bcast),
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        first_rejection = torch.full(
            (batch_size,), total_tokens, dtype=torch.int32, device=device
        )
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection == total_tokens
    should_get_bonus = all_accepted | (num_draft_tokens == 0)
    # Padding positions go to an extra sink row, for a safe scatter.
    selected = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    segment_ids = segment_ids.to(torch.int64)
    group_indices = group_indices.to(torch.int64)
    selected[
        torch.where(
            valid_slot_mask, segment_ids, torch.full_like(segment_ids, batch_size)
        ),
        torch.where(valid_slot_mask, group_indices, torch.zeros_like(group_indices)),
    ] = main_tokens
    accepted_count = torch.where(all_accepted, num_draft_tokens, first_rejection).to(
        torch.int64
    )
    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    selected[batch_range, accepted_count] = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected[batch_range, accepted_count],
    )
    return selected[:batch_size]
