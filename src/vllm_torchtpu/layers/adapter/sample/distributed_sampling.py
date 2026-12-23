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
"""Device-side non-greedy sampling from tensor-parallel LM head shards.

For ``TP > 1``, each rank projects onto its own ``[B, V_shard]`` slice via
``LogitsProcessor(..., skip_gather=True)`` and only small per-row tensors cross
TP:

- ``TOPK_TOPP`` (``1 <= top_k <= MAX_DISTRIBUTED_TOPK``, any ``top_p``): each
  rank extracts the exact top ``CANDIDATES_PER_SHARD`` (= 128) ``(logit, id)``
  pairs via a two-stage block-max filter + ``torch.topk``, all-gathers them
  across TP, and runs ``apply_top_k_top_p`` + Gumbel-max on the merged set.
  Matches full-vocab ``apply_top_k_top_p`` unless more than
  ``CANDIDATES_PER_SHARD - top_k + 1`` tokens tie at the ``top_k``-th logit on
  a single shard.
- ``PURE_TEMP`` (no ``top_k``, ``top_p = 1.0``): each rank samples one token
  from its shard via two-level Gumbel-max and computes its shard ``logsumexp``;
  the winning shard is drawn with ``argmax(shard_lse + Gumbel)``. All ranks
  share the in-shard uniform columns because only the winning shard's draw is
  observed and the cross-shard draw is independent, keeping the marginal exact.

Both modes carry each rank's greedy ``(max, global id)`` pair for greedy rows;
``greedy_tokens`` exchanges that pair alone.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import LogprobsTensors

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    assemble_rejection_output,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
)
from vllm_torchtpu.structured_decoding.gaad import DRAFT_FLAG_GRAMMAR

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

MAX_DISTRIBUTED_TOPK = 100
# 128 matches the native TPU vector lane width and gives >= 29 tie slots at
# MAX_DISTRIBUTED_TOPK=100 (65 at top_k=64), matching apply_top_k_top_p_candidates.
CANDIDATES_PER_SHARD = CANDIDATE_BLOCK
# Minimizes total two-stage top-k width (V_shard / b + M * b): optimum is
# sqrt(V_shard / M) in [16, 32] for V_shard in [32k, 131k] and M = 128.
_STAGE1_BLOCK = 32


class DistributedSamplingMode(StrEnum):
    TOPK_TOPP = "topk_topp"
    PURE_TEMP = "pure_temp"
    MIXED = "mixed"


def rng_width(mode: DistributedSamplingMode, tp_size: int, shard_vocab: int) -> int:
    """Per-row width of the ``float32`` uniform draw consumed by ``mode``."""
    if mode is DistributedSamplingMode.TOPK_TOPP:
        return tp_size * min(shard_vocab, CANDIDATES_PER_SHARD)
    if mode is DistributedSamplingMode.PURE_TEMP:
        return tp_size + cdiv(shard_vocab, CANDIDATE_BLOCK) + CANDIDATE_BLOCK
    raise ValueError(f"rng_width expects TOPK_TOPP or PURE_TEMP, got {mode!r}")


def _mask_shard_padding(
    logits: torch.Tensor, num_padding: torch.Tensor
) -> torch.Tensor:
    """Sets trailing ``num_padding`` padding columns of ``logits`` to ``-inf``."""
    shard_vocab = logits.shape[-1]
    cols = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device)
    return torch.where(
        cols.unsqueeze(0) < shard_vocab - num_padding,
        logits,
        torch.full_like(logits, float("-inf")),
    )


def _prepare_shard_logits(
    owner: torch.nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Projects shard logits, masks vocab padding, and packs the greedy pair."""
    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    bias = getattr(head, "bias", None)
    logits = processor(head, hidden_states, bias, skip_gather=True)
    assert logits is not None
    vocab_start = cast(torch.Tensor, head.org_vocab_start_index).to(torch.int32)
    num_padding = cast(torch.Tensor, head.num_org_vocab_padding).to(torch.int32)
    logits = _mask_shard_padding(logits, num_padding)
    shard_max, shard_argmax = torch.max(logits, dim=-1, keepdim=True)
    greedy_pair = torch.cat(
        [
            shard_max.to(torch.float32).view(torch.int32),
            shard_argmax.to(torch.int32) + vocab_start,
        ],
        dim=-1,
    )
    return logits, vocab_start, greedy_pair, int(head.tp_size)


def _pad_to_blocks(logits: torch.Tensor, block_size: int) -> torch.Tensor:
    """Pads ``[B, V]`` with ``-inf`` to ``block_size`` as ``[B, N, block_size]``."""
    rows, width = logits.shape
    tail = width % block_size
    if tail:
        logits = F.pad(logits, (0, block_size - tail), value=float("-inf"))
    return logits.reshape(rows, -1, block_size)


def _extract_candidates(
    logits: torch.Tensor, vocab_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact top-``CANDIDATES_PER_SHARD`` ``(logits, global_token_ids)`` per shard.

    Direct ``torch.topk`` over a full shard (e.g. 131k columns) takes 7.7 ms on
    TPU v7x. Filtering first by block maxima of width ``_STAGE1_BLOCK`` shrinks
    both top-k inputs to ~4k elements (~0.34 ms on v7x) while preserving every
    top-k token (exact unless > ``CANDIDATES_PER_SHARD - k + 1`` tokens tie at
    the k-th logit).
    """
    rows, shard_vocab = logits.shape
    if shard_vocab <= CANDIDATES_PER_SHARD:
        ids = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device)
        return logits, ids.unsqueeze(0).expand(rows, shard_vocab) + vocab_start
    if shard_vocab <= CANDIDATES_PER_SHARD * _STAGE1_BLOCK:
        vals, idx = torch.topk(logits, CANDIDATES_PER_SHARD, dim=-1, sorted=False)
        return vals, idx.to(torch.int32) + vocab_start

    # TODO(https://github.com/google-pytorch/torch_tpu/issues/7812): remove the
    # clamp and -inf restore once compiled TPU topk+gather handles -inf blocks.
    floor = torch.finfo(logits.dtype).min
    blocks = _pad_to_blocks(logits, _STAGE1_BLOCK).clamp_min(floor)
    block_max = blocks.amax(dim=-1)
    top_blocks = torch.topk(
        block_max, CANDIDATES_PER_SHARD, dim=-1, sorted=False
    ).indices
    gathered = torch.gather(
        blocks, 1, top_blocks.unsqueeze(-1).expand(-1, -1, _STAGE1_BLOCK)
    ).reshape(rows, CANDIDATES_PER_SHARD * _STAGE1_BLOCK)
    vals, local_idx = torch.topk(gathered, CANDIDATES_PER_SHARD, dim=-1, sorted=False)
    orig_block = torch.gather(top_blocks, 1, local_idx // _STAGE1_BLOCK)
    global_ids = (orig_block * _STAGE1_BLOCK + (local_idx % _STAGE1_BLOCK)).to(
        torch.int32
    ) + vocab_start
    vals = torch.where(vals != floor, vals, torch.full_like(vals, float("-inf")))
    return vals, global_ids


def _select_column(table: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """``table[row, col[row]]`` as ``[B, 1]`` int64, without an HLO gather."""
    cols = torch.arange(table.shape[1], dtype=col.dtype, device=table.device)
    picked = torch.where(cols.unsqueeze(0) == col, table, torch.zeros_like(table))
    return picked.sum(dim=-1, keepdim=True, dtype=torch.int32).to(torch.int64)


def _gather_with_greedy(
    payload: torch.Tensor, greedy_pair: torch.Tensor, tp_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gathers ``[payload, greedy_pair]`` across TP and decodes greedy tokens."""
    packed = torch.cat([payload, greedy_pair], dim=-1)
    rows, width = packed.shape
    gathered = tensor_model_parallel_all_gather(packed, dim=-1).reshape(
        rows, tp_size, width
    )
    return gathered[:, :, :-2], _decode_greedy(gathered)


def _decode_greedy(gathered: torch.Tensor) -> torch.Tensor:
    """``[B, 1]`` int64 greedy tokens from all-gathered ``[B, tp, width]`` rows
    whose last two columns hold each rank's greedy pair."""
    shard_max = gathered[:, :, -2].view(torch.float32)
    shard_argmax = gathered[:, :, -1]
    return _select_column(shard_argmax, torch.argmax(shard_max, dim=-1, keepdim=True))


def greedy_tokens(owner: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The greedy token of each row over the whole vocabulary, ``[B, 1]`` int64
    like ``torch.argmax(logits, dim=-1, keepdim=True)``, all-gathering only
    each rank's greedy pair. Ties resolve to the lowest token id: the local
    max keeps the first index of the shard and the cross-rank argmax the first
    rank, which owns the lower ids."""
    _, _, greedy_pair, tp_size = _prepare_shard_logits(owner, hidden_states)
    rows = greedy_pair.shape[0]
    gathered = tensor_model_parallel_all_gather(greedy_pair, dim=-1).reshape(
        rows, tp_size, 2
    )
    return _decode_greedy(gathered)


def _safe_temperatures(temperatures: torch.Tensor) -> torch.Tensor:
    temps = temperatures.to(torch.float32)
    return torch.where(temps <= SAMPLING_EPS, 1.0, temps)


def sample_topk_topp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """``TOPK_TOPP`` mode: sample from merged exact per-shard top candidates."""
    rows = hidden_states.shape[0]
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    cand_logits, cand_ids = _extract_candidates(logits, vocab_start)
    num_cands = cand_logits.shape[-1]

    payload = torch.cat(
        [cand_logits.to(torch.float32).view(torch.int32), cand_ids], dim=-1
    )
    gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    all_logits = gathered[:, :, :num_cands].reshape(rows, -1).view(torch.float32)
    all_ids = gathered[:, :, num_cands : 2 * num_cands].reshape(rows, -1)

    scaled = all_logits / _safe_temperatures(temperatures)
    masked = apply_top_k_top_p(scaled, top_k, top_p, topk_candidates=0)
    masked = torch.where(
        masked <= MASKED_LOGIT_VALUE, torch.full_like(masked, float("-inf")), masked
    )
    noisy = masked + gumbel_noise_from_uniform(u[:, : all_logits.shape[-1]])
    sampled = _select_column(all_ids, torch.argmax(noisy, dim=-1, keepdim=True))
    return torch.where(temperatures <= SAMPLING_EPS, greedy, sampled)


def _safe_logsumexp(
    x: torch.Tensor, dim: int = -1, keepdim: bool = False
) -> torch.Tensor:
    """``logsumexp`` that returns ``-inf`` (never ``NaN``) on all-``-inf`` slices."""
    m = x.amax(dim=dim, keepdim=True)
    finite = torch.isfinite(m)
    safe_m = torch.where(finite, m, torch.zeros_like(m))
    lse = safe_m + torch.log(torch.exp(x - safe_m).sum(dim=dim, keepdim=True))
    out = torch.where(finite, lse, torch.full_like(lse, float("-inf")))
    return out if keepdim else out.squeeze(dim)


def _sample_within_shard(
    blocks: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-level Gumbel-max over ``[B, num_blocks, CANDIDATE_BLOCK]`` logits."""
    num_blocks = blocks.shape[1]
    block_lse = _safe_logsumexp(blocks, dim=-1)
    shard_lse = _safe_logsumexp(block_lse, dim=-1, keepdim=True)

    u_cross = u[:, :tp_size]
    u_local = u[:, tp_size : tp_size + num_blocks + CANDIDATE_BLOCK]
    block = torch.argmax(
        block_lse + gumbel_noise_from_uniform(u_local[:, :num_blocks]),
        dim=-1,
        keepdim=True,
    )
    block_ids = torch.arange(num_blocks, dtype=block.dtype, device=blocks.device)
    block_logits = torch.where(
        block_ids.view(1, num_blocks, 1) == block.unsqueeze(-1),
        blocks,
        torch.full_like(blocks, float("-inf")),
    ).amax(dim=1)
    offset = torch.argmax(
        block_logits + gumbel_noise_from_uniform(u_local[:, num_blocks:]),
        dim=-1,
        keepdim=True,
    )
    token_id = (block * CANDIDATE_BLOCK + offset).to(torch.int32) + vocab_start
    return shard_lse, token_id, u_cross


def sample_pure_temp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """``PURE_TEMP`` mode: exact sample from ``softmax(logits / T)``."""
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    scaled = logits.to(torch.float32) / _safe_temperatures(temperatures)
    blocks = _pad_to_blocks(scaled, CANDIDATE_BLOCK)
    shard_lse, token_id, u_cross = _sample_within_shard(blocks, vocab_start, tp_size, u)

    payload = torch.cat([shard_lse.view(torch.int32), token_id], dim=-1)
    gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    winner = torch.argmax(
        gathered[:, :, 0].view(torch.float32) + gumbel_noise_from_uniform(u_cross),
        dim=-1,
        keepdim=True,
    )
    sampled = _select_column(gathered[:, :, 1], winner)
    return torch.where(temperatures <= SAMPLING_EPS, greedy, sampled)


def _compute_spec_accepted(
    draft_ids_i64: torch.Tensor,
    valid_draft: torch.Tensor,
    is_greedy: torch.Tensor,
    target_logits_argmax: torch.Tensor,
    target_token_probs: torch.Tensor,
    accept_u: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shared accept decision for vocab-parallel speculative verification."""
    if synthetic_mode:
        if synthetic_conditional_rates is None:
            raise ValueError(
                "synthetic rejection sampling requires synthetic_conditional_rates"
            )
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        random_accept = accept_u < target_token_probs
        accepted = torch.where(
            is_greedy,
            draft_ids_i64 == target_logits_argmax.to(torch.int64),
            random_accept,
        )
    if draft_flags is not None:
        is_grammar = draft_flags.to(draft_ids_i64.device) == DRAFT_FLAG_GRAMMAR
        accepted = is_grammar | accepted
    return accepted & valid_draft


def verify_and_sample_pure_temp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    bonus_temperatures: torch.Tensor,
    accept_u: torch.Tensor,
    bonus_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """``PURE_TEMP`` speculative verify + bonus sampling on sharded LM head.

    Computes ``[T, V_shard]`` logits once per step (skipping the full-vocab
    ``[T, V]`` all-gather) and performs exact global logsumexp acceptance plus
    two-level Gumbel-max recovery with only a 6-scalar-per-row TP all-gather.
    """
    shard_logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )

    # --- Bonus token sampling ---
    bonus_logits = torch.index_select(shard_logits, 0, bonus_logits_indices)
    bonus_greedy_pair = torch.index_select(greedy_pair, 0, bonus_logits_indices)
    bonus_scaled = bonus_logits.to(torch.float32) / _safe_temperatures(
        bonus_temperatures
    )
    bonus_blocks = _pad_to_blocks(bonus_scaled, CANDIDATE_BLOCK)
    bonus_shard_lse, bonus_local_tok, bonus_u_cross = _sample_within_shard(
        bonus_blocks, vocab_start, tp_size, bonus_u
    )
    bonus_payload = torch.cat(
        [bonus_shard_lse.view(torch.int32), bonus_local_tok], dim=-1
    )
    bonus_gathered, bonus_greedy = _gather_with_greedy(
        bonus_payload, bonus_greedy_pair, tp_size
    )
    bonus_winner = torch.argmax(
        bonus_gathered[:, :, 0].view(torch.float32)
        + gumbel_noise_from_uniform(bonus_u_cross),
        dim=-1,
        keepdim=True,
    )
    bonus_sampled = _select_column(bonus_gathered[:, :, 1], bonus_winner)
    bonus_token_ids = (
        torch.where(bonus_temperatures <= SAMPLING_EPS, bonus_greedy, bonus_sampled)
        .view(-1)
        .to(torch.int32)
    )

    # --- Target verification + residual recovery ---
    target_logits = torch.index_select(shard_logits, 0, target_logits_indices)
    target_greedy_pair = torch.index_select(greedy_pair, 0, target_logits_indices)
    target_temperatures = bonus_temperatures[segment_ids]
    target_scaled = target_logits.to(torch.float32) / _safe_temperatures(
        target_temperatures
    )
    shard_vocab = target_scaled.shape[-1]

    draft_ids_i64 = draft_token_ids.to(torch.int64)
    valid_draft = draft_ids_i64 >= 0
    vocab_start_i64 = vocab_start.to(torch.int64)
    owns_draft = (
        valid_draft
        & (draft_ids_i64 >= vocab_start_i64)
        & (draft_ids_i64 < vocab_start_i64 + shard_vocab)
    )
    local_draft_idx = (draft_ids_i64 - vocab_start_i64).clamp(0, shard_vocab - 1)
    gathered_draft_logit = target_scaled.gather(-1, local_draft_idx.unsqueeze(-1))
    local_draft_logit = torch.where(
        owns_draft.unsqueeze(-1),
        gathered_draft_logit,
        torch.full_like(gathered_draft_logit, float("-inf")),
    )

    target_blocks = _pad_to_blocks(target_scaled, CANDIDATE_BLOCK)
    target_shard_lse = _safe_logsumexp(
        _safe_logsumexp(target_blocks, dim=-1), dim=-1, keepdim=True
    )

    cols = torch.arange(shard_vocab, dtype=torch.int64, device=target_scaled.device)
    is_local_draft = owns_draft.unsqueeze(-1) & (
        cols.unsqueeze(0) == local_draft_idx.unsqueeze(-1)
    )
    rec_scaled = torch.where(
        is_local_draft,
        torch.full_like(target_scaled, float("-inf")),
        target_scaled,
    )
    rec_blocks = _pad_to_blocks(rec_scaled, CANDIDATE_BLOCK)
    rec_shard_lse, rec_local_tok, rec_u_cross = _sample_within_shard(
        rec_blocks, vocab_start, tp_size, recover_u
    )

    target_payload = torch.cat(
        [
            target_shard_lse.view(torch.int32),
            local_draft_logit.view(torch.int32),
            rec_shard_lse.view(torch.int32),
            rec_local_tok,
        ],
        dim=-1,
    )
    target_gathered, target_greedy = _gather_with_greedy(
        target_payload, target_greedy_pair, tp_size
    )
    target_logits_argmax = target_greedy.view(-1).to(torch.int32)
    all_target_lse = target_gathered[:, :, 0].view(torch.float32)
    all_draft_logits = target_gathered[:, :, 1].view(torch.float32)
    all_rec_lse = target_gathered[:, :, 2].view(torch.float32)
    all_rec_tok = target_gathered[:, :, 3]

    global_lse = _safe_logsumexp(all_target_lse, dim=-1)
    draft_logit = all_draft_logits.amax(dim=-1)
    target_token_probs = torch.where(
        torch.isfinite(draft_logit) & torch.isfinite(global_lse),
        torch.exp(draft_logit - global_lse),
        torch.zeros_like(global_lse),
    )

    is_greedy = target_temperatures.squeeze(-1) <= SAMPLING_EPS
    accepted = _compute_spec_accepted(
        draft_ids_i64=draft_ids_i64,
        valid_draft=valid_draft,
        is_greedy=is_greedy,
        target_logits_argmax=target_logits_argmax,
        target_token_probs=target_token_probs,
        accept_u=accept_u,
        group_indices=group_indices,
        synthetic_conditional_rates=synthetic_conditional_rates,
        synthetic_mode=synthetic_mode,
        draft_flags=draft_flags,
    )

    has_recovery_mass = torch.isfinite(all_rec_lse).any(dim=-1)
    rec_winner = torch.argmax(
        all_rec_lse + gumbel_noise_from_uniform(rec_u_cross),
        dim=-1,
        keepdim=True,
    )
    recovered_token_ids = (
        _select_column(all_rec_tok, rec_winner).view(-1).to(torch.int32)
    )
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    return assemble_rejection_output(
        draft_token_ids=draft_token_ids,
        accepted=accepted,
        recovered_token_ids=recovered_token_ids,
        num_draft_tokens=num_draft_tokens,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
    )


def verify_and_sample_topk_topp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    bonus_temperatures: torch.Tensor,
    bonus_top_k: torch.Tensor,
    bonus_top_p: torch.Tensor,
    accept_u: torch.Tensor,
    bonus_u: torch.Tensor,
    recover_u: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
    draft_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """``TOPK_TOPP`` speculative verify + bonus sampling on sharded LM head.

    Extracts exact per-shard top ``CANDIDATES_PER_SHARD`` candidates once for
    all rows, all-gathers them across TP, then performs bonus sampling and
    rejection sampling on the merged ``TP * CANDIDATES_PER_SHARD`` candidates.
    """
    rows = hidden_states.shape[0]
    shard_logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    cand_logits, cand_ids = _extract_candidates(shard_logits, vocab_start)
    num_cands = cand_logits.shape[-1]

    payload = torch.cat(
        [cand_logits.to(torch.float32).view(torch.int32), cand_ids], dim=-1
    )
    gathered, all_greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    all_logits = gathered[:, :, :num_cands].reshape(rows, -1).view(torch.float32)
    all_ids = gathered[:, :, num_cands : 2 * num_cands].reshape(rows, -1)
    cand_width = all_logits.shape[-1]

    # --- Bonus token sampling ---
    bonus_all_logits = torch.index_select(all_logits, 0, bonus_logits_indices)
    bonus_all_ids = torch.index_select(all_ids, 0, bonus_logits_indices)
    bonus_greedy = torch.index_select(all_greedy, 0, bonus_logits_indices)
    bonus_scaled = bonus_all_logits / _safe_temperatures(bonus_temperatures)
    bonus_masked = apply_top_k_top_p(
        bonus_scaled, bonus_top_k, bonus_top_p, topk_candidates=0
    )
    bonus_masked = torch.where(
        bonus_masked <= MASKED_LOGIT_VALUE,
        torch.full_like(bonus_masked, float("-inf")),
        bonus_masked,
    )
    bonus_noisy = bonus_masked + gumbel_noise_from_uniform(bonus_u[:, :cand_width])
    bonus_sampled = _select_column(
        bonus_all_ids, torch.argmax(bonus_noisy, dim=-1, keepdim=True)
    )
    bonus_token_ids = (
        torch.where(bonus_temperatures <= SAMPLING_EPS, bonus_greedy, bonus_sampled)
        .view(-1)
        .to(torch.int32)
    )

    # --- Target verification + residual recovery ---
    target_all_logits = torch.index_select(all_logits, 0, target_logits_indices)
    target_all_ids = torch.index_select(all_ids, 0, target_logits_indices)
    target_logits_argmax = (
        torch.index_select(all_greedy, 0, target_logits_indices)
        .view(-1)
        .to(torch.int32)
    )
    target_temperatures = bonus_temperatures[segment_ids]
    target_top_k = bonus_top_k[segment_ids]
    target_top_p = bonus_top_p[segment_ids]

    target_scaled = target_all_logits / _safe_temperatures(target_temperatures)
    target_masked = apply_top_k_top_p(
        target_scaled, target_top_k, target_top_p, topk_candidates=0
    )
    target_masked = torch.where(
        target_masked <= MASKED_LOGIT_VALUE,
        torch.full_like(target_masked, float("-inf")),
        target_masked,
    )
    target_probs = torch.softmax(target_masked, dim=-1)

    draft_ids_i64 = draft_token_ids.to(torch.int64)
    valid_draft = draft_ids_i64 >= 0
    is_draft = (
        target_all_ids.to(torch.int64) == draft_ids_i64.unsqueeze(-1)
    ) & valid_draft.unsqueeze(-1)
    target_token_probs = torch.where(
        is_draft, target_probs, torch.zeros_like(target_probs)
    ).sum(dim=-1)

    is_greedy = target_temperatures.squeeze(-1) <= SAMPLING_EPS
    accepted = _compute_spec_accepted(
        draft_ids_i64=draft_ids_i64,
        valid_draft=valid_draft,
        is_greedy=is_greedy,
        target_logits_argmax=target_logits_argmax,
        target_token_probs=target_token_probs,
        accept_u=accept_u,
        group_indices=group_indices,
        synthetic_conditional_rates=synthetic_conditional_rates,
        synthetic_mode=synthetic_mode,
        draft_flags=draft_flags,
    )

    rec_masked = torch.where(
        is_draft, torch.full_like(target_masked, float("-inf")), target_masked
    )
    has_recovery_mass = torch.isfinite(rec_masked).any(dim=-1)
    rec_noisy = rec_masked + gumbel_noise_from_uniform(recover_u[:, :cand_width])
    recovered_token_ids = (
        _select_column(target_all_ids, torch.argmax(rec_noisy, dim=-1, keepdim=True))
        .view(-1)
        .to(torch.int32)
    )
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass,
        target_logits_argmax,
        recovered_token_ids,
    )

    return assemble_rejection_output(
        draft_token_ids=draft_token_ids,
        accepted=accepted,
        recovered_token_ids=recovered_token_ids,
        num_draft_tokens=num_draft_tokens,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
    )


def gather_logprobs_distributed(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    sampled_tokens: torch.Tensor,
    *,
    include_top1: bool = False,
) -> LogprobsTensors:
    """Gather exact FP32 sampled-token (and optional top-1) logprobs and ranks
    directly from TP-sharded LM head logits without gathering full ``[N, V]``.

    Matches ``token_id_logprobs.gather_logprobs`` for ``max_num_logprobs == 0``
    (``include_top1=False``, 1 column) and ``max_num_logprobs == 1``
    (``include_top1=True``, 2 columns).
    """
    num_rows = hidden_states.shape[0]
    shard_logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    shard_logits_f32 = shard_logits.to(torch.float32)
    shard_vocab = shard_logits_f32.shape[-1]

    token_ids = sampled_tokens.reshape(num_rows, 1).to(torch.int64)
    vocab_start_i64 = vocab_start.to(torch.int64)
    owns_tok = (token_ids >= vocab_start_i64) & (
        token_ids < vocab_start_i64 + shard_vocab
    )
    local_idx = (token_ids - vocab_start_i64).clamp(0, shard_vocab - 1)
    gathered_tok_logit = shard_logits_f32.gather(-1, local_idx)
    local_tok_logit = torch.where(
        owns_tok,
        gathered_tok_logit,
        torch.full_like(gathered_tok_logit, float("-inf")),
    )
    shard_lse = _safe_logsumexp(shard_logits_f32, dim=-1, keepdim=True)

    payload = torch.cat(
        [local_tok_logit.view(torch.int32), shard_lse.view(torch.int32)], dim=-1
    )
    packed = torch.cat([payload, greedy_pair], dim=-1)
    width = packed.shape[-1]
    gathered = tensor_model_parallel_all_gather(packed, dim=-1).reshape(
        num_rows, tp_size, width
    )
    all_tok_logits = gathered[:, :, 0].view(torch.float32)
    all_shard_lse = gathered[:, :, 1].view(torch.float32)
    all_greedy_max = gathered[:, :, 2].view(torch.float32)
    all_greedy_argmax = gathered[:, :, 3]

    sampled_logit = all_tok_logits.amax(dim=-1, keepdim=True)
    log_normalizers = _safe_logsumexp(all_shard_lse, dim=-1, keepdim=True)
    token_logprobs = sampled_logit - log_normalizers

    local_ranks = (shard_logits_f32 >= sampled_logit).sum(
        dim=-1, keepdim=True, dtype=torch.int32
    )
    token_ranks = tensor_model_parallel_all_gather(local_ranks, dim=-1).sum(
        dim=-1, dtype=torch.int32
    )

    if include_top1:
        top1_shard = torch.argmax(all_greedy_max, dim=-1, keepdim=True)
        top1_id = _select_column(all_greedy_argmax, top1_shard)
        top1_logit = all_greedy_max.amax(dim=-1, keepdim=True)
        top1_logprobs = top1_logit - log_normalizers
        all_ids = torch.cat((token_ids, top1_id), dim=1)
        all_logprobs = torch.cat((token_logprobs, top1_logprobs), dim=1)
    else:
        all_ids = token_ids
        all_logprobs = token_logprobs

    return LogprobsTensors(
        logprob_token_ids=all_ids.to(torch.int32),
        logprobs=all_logprobs,
        selected_token_ranks=token_ranks,
    )
