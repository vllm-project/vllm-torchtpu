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
"""Speculative verification on vocabulary-shard candidates.

Enabled by ``tpu_vocab_parallel_sampling="all"`` (see
``docs/reference/env_vars.md`` section 7).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed import tensor_model_parallel_all_gather

from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    CANDIDATES_PER_SHARD,
    MAX_DISTRIBUTED_TOPK,
    _extract_candidates,
    _prepare_shard_logits,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    TEMPERATURE_EPS,
    assemble_rejection_output,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import distributed_sampling, token_id_logprobs
from vllm_torchtpu.runner.utils import VOCAB_PARALLEL_SAMPLING_KEY

if TYPE_CHECKING:
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import (
        CachedRequestState,
        InputBatch,
    )

logger = init_logger(__name__)

# Spec steps between VERIFY_SHARD counter lines.
VERIFY_SHARD_LOG_STEPS = 200


def resolve_head_owner(
    model: torch.nn.Module,
    dp_lockstep: bool,
    *,
    uses_selected_logits_hidden_states: bool = False,
) -> tuple[torch.nn.Module | None, int]:
    """Resolves the LM-head owner and per-shard candidate width, or ``(None, 0)``
    with one ``warning_once`` when ineligible."""
    if uses_selected_logits_hidden_states:
        reason: str | None = "sequence layout samples from selected hidden states"
        owner: torch.nn.Module | None = None
    else:
        owner, reason = distributed_sampling._ineligible_reason(
            model, dp_lockstep, speculative=False
        )
    if reason is None and owner is not None:
        _, shard_vocab = distributed_sampling.head_tp_and_shard_vocab(owner)
        width = min(shard_vocab, CANDIDATES_PER_SHARD)
        if width < 2:
            owner, reason = None, f"LM-head shard width {shard_vocab} < 2"
        else:
            return owner, width
    logger.warning_once(
        "Ignoring %s=%s for speculative verify: %s. Falling back to "
        "full-logits verification.",
        VOCAB_PARALLEL_SAMPLING_KEY,
        distributed_sampling.VocabParallelSamplingConfig.ALL.value,
        reason,
    )
    return None, 0


def max_eligible_top_k(width: int) -> int:
    """Maximum ``top_k`` served by candidate verification for shard ``width``."""
    return min(MAX_DISTRIBUTED_TOPK, width - 1)


def shard_candidates(
    owner: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Per-rank top candidates packed as int32 ``[rows, ranks * 2 * width]``:
    for each rank its float32-bitcast values followed by int32 global ids."""
    logits, vocab_start, _greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    values, ids = _extract_candidates(logits, vocab_start)
    pairs = torch.cat([values.to(torch.float32).view(torch.int32), ids], dim=-1)
    if tp_size > 1:
        pairs = tensor_model_parallel_all_gather(pairs, dim=-1)
    return pairs


def merge(pairs: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Merges gathered shard pairs into descending f32 ``[rows, width]`` values
    and int64 ``[rows, width]`` global token ids."""
    rows = pairs.shape[0]
    pairs = pairs.reshape(rows, -1, 2, width)
    all_values = pairs[:, :, 0, :].reshape(rows, -1).view(torch.float32)
    all_ids = pairs[:, :, 1, :].reshape(rows, -1)
    values, pos = torch.topk(all_values, width, dim=-1, sorted=True)
    return values, torch.gather(all_ids, 1, pos).to(torch.int64)


def candidate_argmax(values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Lowest token id attaining each row's maximum value, as int32 ``[rows]``."""
    lowest = torch.where(
        values == values[:, :1], ids, torch.full_like(ids, torch.iinfo(torch.int64).max)
    )
    return lowest.amin(dim=-1).to(torch.int32)


def tie_flags(
    values: torch.Tensor, top_k: torch.Tensor, active: torch.Tensor
) -> torch.Tensor:
    """Flags active rows whose last candidate equals the ``top_k``-th cutoff."""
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
    """Samples bonus tokens from candidates; returns ``(int32 [rows], scaled)``."""
    logits = values.to(temperatures.dtype)
    is_greedy = (temperatures <= SAMPLING_EPS).squeeze(-1)
    safe = torch.where(temperatures == 0.0, torch.ones_like(temperatures), temperatures)
    scaled = logits / safe
    masked = apply_top_k_top_p(scaled, top_k, top_p, topk_candidates=0)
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
    """Non-greedy speculative verify on gathered shard candidates; returns
    ``([num_reqs, K+1] selected tokens, updated int32 [2] tie_counts)``."""
    all_values, all_ids = merge(pairs, width)
    bonus_values = torch.index_select(all_values, 0, bonus_logits_indices)
    bonus_ids = torch.index_select(all_ids, 0, bonus_logits_indices)
    values = torch.index_select(all_values, 0, target_logits_indices)
    ids = torch.index_select(all_ids, 0, target_logits_indices)
    bonus_token_ids, bonus_scaled = _bonus_tokens(
        bonus_values, bonus_ids, temperatures, top_k, top_p, bonus_u
    )

    safe_segment_ids = segment_ids.clamp(min=0, max=temperatures.shape[0] - 1)
    row_temps = temperatures[safe_segment_ids]
    row_top_k = top_k[safe_segment_ids]
    row_top_p = top_p[safe_segment_ids]
    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft = draft_token_ids >= 0
    is_greedy = row_temps.squeeze(-1) <= SAMPLING_EPS
    target_argmax = candidate_argmax(values, ids)
    scaled = values / (row_temps.to(torch.float32) + TEMPERATURE_EPS)
    masked = apply_top_k_top_p(scaled, row_top_k, row_top_p, topk_candidates=0)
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
    width: int = CANDIDATES_PER_SHARD,
) -> bool:
    """Whether every request in the step is greedy or uses
    ``1 <= top_k <= max_eligible_top_k(width)``, with no logprobs or grammar."""
    if (
        input_batch.all_greedy
        or input_batch.max_num_logprobs is not None
        or token_id_logprobs.has_active(input_batch.logprob_token_ids)
    ):
        return False
    top_k_cap = max_eligible_top_k(width)
    num_reqs = input_batch.num_reqs
    temps = input_batch.temperature_cpu_tensor[:num_reqs]
    top_k = input_batch.top_k_cpu_tensor[:num_reqs]
    sampled = temps > SAMPLING_EPS
    if bool((sampled & ((top_k < 1) | (top_k > top_k_cap))).any()):
        return False
    for req_id in input_batch.req_ids[:num_reqs]:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            return False
    return True


def warmup_sampling_kwargs(candidate_path: bool) -> list[dict[str, bool]]:
    """Keyword arguments per synthetic spec warmup run."""
    variants = [{"greedy": True}, {"greedy": False}]
    if candidate_path:
        variants.append({"greedy": False, "candidates": True})
    return variants


def warmup_sampling_params(greedy: bool, top_k: int) -> Any:
    """SamplingParams for a synthetic spec warmup request."""
    from vllm.sampling_params import SamplingParams

    if greedy:
        return SamplingParams(temperature=0.0)
    if top_k > 0:
        return SamplingParams(temperature=1.0, top_k=top_k)
    return SamplingParams(temperature=1.0)


def log_shard_counters(
    steps: list[int], width: int, tie_counts: torch.Tensor | None
) -> None:
    """Logs step counters; syncs device tie counts only at DEBUG."""
    if logger.isEnabledFor(logging.DEBUG) and tie_counts is not None:
        flagged, masked = tie_counts.tolist()
        logger.debug(
            "VERIFY_SHARD spec_steps candidate=%d full_logits=%d "
            "tie_flagged_rows=%d masked_rows=%d width=%d",
            steps[0],
            steps[1],
            flagged,
            masked,
            width,
        )
        return
    logger.info(
        "VERIFY_SHARD spec_steps candidate=%d full_logits=%d width=%d",
        steps[0],
        steps[1],
        width,
    )
