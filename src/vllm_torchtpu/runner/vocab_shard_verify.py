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
"""Speculative verify on vocabulary-shard candidates (VLLM_TPU_VERIFY_SHARD_TOPK).

Each tensor-parallel rank takes the top k' logits of its slice of the LM head
and the ranks all-gather only those (value, id) pairs (the logits program); the
verify merges them into each row's k' largest candidates, sorted by value. A
step whose requests all sample greedily or with 1 <= top_k < k', ask for no
logprobs, carry no grammar, and need no min_tokens, repetition penalty, or
chunk processors needs nothing else: top-k keeps the top_k largest logits,
top-p acts on their softmax, and the bonus sample, the recovered sample at a
rejection and the accept test read only the kept tokens. Other steps gather
the full logits.

The candidates hold every logit at or above a row's top-k cutoff unless k' or
more of them tie with it. Such rows are flagged (their last candidate equals the
cutoff) and counted, not corrected. Uniforms are drawn per candidate instead of
per vocabulary id, so a seed gives the same distribution as the full-logits
path, not the same tokens.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import torch
from vllm.distributed import tensor_model_parallel_all_gather

from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    _mask_shard_padding,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    TEMPERATURE_EPS,
    assemble_rejection_output,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    gumbel_noise_from_uniform,
)
from vllm_torchtpu.runner import token_id_logprobs

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )


def shard_candidates(
    owner: torch.nn.Module, hidden_states: torch.Tensor, k: int
) -> torch.Tensor:
    """Each rank's k largest logits of its LM-head slice, all-gathered as f32
    ``[rows, ranks * 2k]``: per rank its k values, then their token ids.

    Values are the LM head's logits converted to f32 (exact from bf16); ids
    are exact in f32 below 2**24, as in LogitsProcessor.get_top_tokens."""
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    local = processor(head, hidden_states, bias, skip_gather=True)
    # Read rank-specific shard bounds from device buffers so every TP rank
    # traces an identical graph around the collective.
    vocab_start = cast(torch.Tensor, head.org_vocab_start_index).to(torch.int32)
    num_pad = cast(torch.Tensor, head.num_org_vocab_padding).to(torch.int32)
    local = _mask_shard_padding(local, num_pad)
    values, ids = torch.topk(local, k, dim=-1, sorted=False)
    ids = ids + vocab_start
    pairs = torch.cat([values.float(), ids.float()], dim=-1)
    if head.tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


def merge(pairs: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's k largest candidates of a shard_candidates result: values
    f32 [rows, k] sorted descending and their ids int64 [rows, k]."""
    rows = pairs.shape[0]
    pairs = pairs.reshape(rows, -1, 2, k)
    all_values = pairs[:, :, 0, :].reshape(rows, -1)
    all_ids = pairs[:, :, 1, :].reshape(rows, -1)
    values, pos = torch.topk(all_values, k, dim=-1, sorted=True)
    return values, torch.gather(all_ids, 1, pos).to(torch.int64)


def candidate_argmax(values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The id of each row's largest value, the lowest id on ties, as
    torch.argmax over the full row gives. int32 [rows]."""
    lowest = torch.where(
        values == values[:, :1], ids, torch.full_like(ids, torch.iinfo(torch.int64).max)
    )
    return lowest.amin(dim=-1).to(torch.int32)


def keep_mask(
    values: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """The candidates apply_top_k_top_p keeps, for values sorted descending.

    Top-k keeps every value at or above the top_k-th largest (topk_mask's
    cutoff, ties included); top-p keeps the probabilities at or above the
    largest threshold whose mass reaches top_p (topp_mask), over the softmax of
    the top-k survivors. Rows with top_k <= 0 or top_p >= 1 skip that mask.
    Computed in the dtype of `values`, as the full-row masks are.
    """
    width = values.shape[-1]
    cutoff = torch.gather(values, 1, (top_k.clamp(min=1, max=width) - 1).long())
    kept = torch.where(
        top_k > 0, values >= cutoff, torch.ones_like(values, dtype=torch.bool)
    )
    masked = torch.where(kept, values, torch.full_like(values, MASKED_LOGIT_VALUE))
    probs = torch.softmax(masked, dim=-1)
    # mass[i]: the probability mass at or above probs[i], summed as
    # topp_mask's predicate sums it.
    mass = torch.sum(
        torch.where(
            probs.unsqueeze(-2) >= probs.unsqueeze(-1),
            probs.unsqueeze(-2),
            torch.zeros_like(probs).unsqueeze(-2),
        ),
        dim=-1,
    )
    threshold = torch.where(
        mass >= top_p, probs, torch.full_like(probs, float("-inf"))
    ).amax(dim=-1, keepdim=True)
    return torch.where(top_p < 1.0, kept & (probs >= threshold), kept)


def tie_flags(
    values: torch.Tensor, top_k: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    """Rows whose last candidate equals their top-k cutoff: there may be
    further logits equal to it that the candidates do not hold."""
    width = values.shape[-1]
    cutoff = torch.gather(values, 1, (top_k.clamp(min=1, max=width) - 1).long())
    return active & (values[:, -1:] >= cutoff).squeeze(-1)


def _bonus_tokens(
    values: torch.Tensor,
    ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TPUModelRunner.sample_from_logits on candidates: temperature in the
    logits dtype, top-k/top-p, then the Gumbel-max draw. Returns (int32 [rows],
    scaled logits passed to keep_mask)."""
    logits = values.to(temperatures.dtype)
    is_greedy = (temperatures <= SAMPLING_EPS).squeeze(-1)
    safe = torch.where(temperatures == 0.0, torch.ones_like(temperatures), temperatures)
    scaled = logits / safe
    masked = torch.where(
        keep_mask(scaled, top_k, top_p),
        scaled,
        torch.full_like(scaled, MASKED_LOGIT_VALUE),
    )
    noisy = masked + gumbel_noise_from_uniform(u)
    sampled = torch.gather(ids, 1, noisy.argmax(dim=-1, keepdim=True)).squeeze(-1)
    tokens = torch.where(is_greedy, candidate_argmax(values, ids).long(), sampled).to(
        torch.int32
    )
    return tokens, scaled


def verify_candidates_impl(
    pairs: torch.Tensor,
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
    tie_counts: torch.Tensor,
    max_draft_tokens: int,
    synthetic_mode: bool,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-greedy spec verify of one chunk on candidates: mirrors
    ``TPUModelRunner.sample_from_logits`` + ``_random_rejection_sample_impl``
    with each row's ``width`` candidates in place of full logits, merged here
    from the ranks' ``pairs``.

    `temperatures` is in the logits dtype; `bonus_u` and `recover_u` hold one
    uniform per candidate. Returns the [num_reqs, K+1] selected tokens and
    `tie_counts` (int32 [2]: flagged rows, rows top-k/top-p applied to) plus
    this chunk's rows."""
    all_values, all_ids = merge(pairs, width)
    bonus_values = torch.index_select(all_values, 0, bonus_logits_indices)
    bonus_ids = torch.index_select(all_ids, 0, bonus_logits_indices)
    values = torch.index_select(all_values, 0, target_logits_indices)
    ids = torch.index_select(all_ids, 0, target_logits_indices)
    bonus_token_ids, bonus_scaled = _bonus_tokens(
        bonus_values, bonus_ids, temperatures, top_k, top_p, bonus_u
    )

    row_temps = temperatures[segment_ids]
    row_top_k = top_k[segment_ids]
    row_top_p = top_p[segment_ids]
    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft = draft_token_ids >= 0
    is_greedy = row_temps.squeeze(-1) <= SAMPLING_EPS
    target_argmax = candidate_argmax(values, ids)
    scaled = values / (row_temps.to(torch.float32) + TEMPERATURE_EPS)
    masked = torch.where(
        keep_mask(scaled, row_top_k, row_top_p),
        scaled,
        torch.full_like(scaled, MASKED_LOGIT_VALUE),
    )
    probs = torch.softmax(masked, dim=-1)
    draft_mask = (ids == draft_token_ids.unsqueeze(-1)) & valid_draft.unsqueeze(-1)
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        accepted = accept_u < synthetic_conditional_rates[group_indices.to(torch.int64)]
    else:
        draft_probs = torch.where(draft_mask, probs, torch.zeros_like(probs)).sum(-1)
        accepted = torch.where(
            is_greedy, draft_token_ids == target_argmax, accept_u < draft_probs
        )
    accepted = accepted & valid_draft

    recovered_dist = torch.where(draft_mask, torch.zeros_like(probs), probs)
    recover_u = torch.clamp(
        recover_u,
        min=torch.finfo(probs.dtype).tiny,
        max=1.0 - torch.finfo(probs.dtype).eps,
    )
    race = recovered_dist / (-torch.log(recover_u) + torch.finfo(probs.dtype).tiny)
    recovered = torch.gather(ids, 1, race.argmax(dim=-1, keepdim=True)).squeeze(-1)
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass, target_argmax.long(), recovered
    ).to(torch.int32)

    selected, valid_slot_mask = assemble_rejection_output(
        draft_token_ids,
        accepted,
        recovered_token_ids,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
    )
    bonus_active = (top_k > 0).squeeze(-1) & (temperatures > SAMPLING_EPS).squeeze(-1)
    target_active = valid_slot_mask & (row_top_k > 0).squeeze(-1) & ~is_greedy
    flagged = (
        tie_flags(bonus_scaled, top_k, bonus_active).sum()
        + tie_flags(scaled, row_top_k, target_active).sum()
    )
    active = bonus_active.sum() + target_active.sum()
    counts = tie_counts + torch.stack([flagged, active]).to(tie_counts.dtype)
    return selected, counts


def step_eligible(
    input_batch: InputBatch,
    requests: Mapping[str, CachedRequestState],
    width: int,
) -> bool:
    """Whether every request of the step reads only the candidates: greedy or
    1 <= top_k < width, no logprobs, no grammar, and not all greedy (an
    all-greedy step takes the greedy verify)."""
    if (
        input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
    ):
        return False
    num_reqs = input_batch.num_reqs
    temps = input_batch.temperature_cpu_tensor[:num_reqs]
    top_k = input_batch.top_k_cpu_tensor[:num_reqs]
    sampled = temps > SAMPLING_EPS
    if bool((sampled & ((top_k < 1) | (top_k >= width))).any()):
        return False
    for req_id in input_batch.req_ids[:num_reqs]:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            return False
    return True
