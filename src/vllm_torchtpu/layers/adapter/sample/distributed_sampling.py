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

A speculative verify chunk in ``TOPK_TOPP`` mode (``spec_verify_topk_topp``)
samples its bonus tokens and runs the rejection sampler on the same merged
candidates, cut to the global top ``CANDIDATES_PER_SHARD``; a chunk whose
sampled rows all keep a small top_k extracts fewer per shard
(``verify_candidates_per_shard``).
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.utils.math_utils import cdiv

from vllm_torchtpu.layers.adapter import lm_head_top1
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    random_rejection_sample_from_candidates,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    apply_top_k_top_p,
    apply_top_k_top_p_sorted,
    gumbel_noise_from_uniform,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

MAX_DISTRIBUTED_TOPK = 100
# 128 matches the native TPU vector lane width and gives >= 29 tie slots at
# MAX_DISTRIBUTED_TOPK=100 (65 at top_k=64), matching apply_top_k_top_p_candidates.
CANDIDATES_PER_SHARD = CANDIDATE_BLOCK
# Per-shard candidates of a verify chunk whose sampled rows keep top_k <= 32.
SMALL_VERIFY_CANDIDATES_PER_SHARD = CANDIDATES_PER_SHARD // 2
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
    vocab_start = cast(torch.Tensor, head.org_vocab_start_index).to(torch.int32)
    num_padding = cast(torch.Tensor, head.num_org_vocab_padding).to(torch.int32)
    if lm_head_top1.supports(processor, head, hidden_states):
        valid = head.num_embeddings_per_partition - num_padding
        logits, shard_max, shard_argmax = lm_head_top1.shard_top1(
            head, hidden_states, valid, with_logits=True
        )
    else:
        bias = getattr(head, "bias", None)
        logits = processor(head, hidden_states, bias, skip_gather=True)
        assert logits is not None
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


def _pad_to_blocks(
    logits: torch.Tensor, block_size: int, value: float = float("-inf")
) -> torch.Tensor:
    """Pads ``[B, V]`` with ``value`` to ``block_size`` as ``[B, N, block_size]``."""
    rows, width = logits.shape
    tail = width % block_size
    if tail:
        logits = F.pad(logits, (0, block_size - tail), value=value)
    return logits.reshape(rows, -1, block_size)


def _take_columns(table: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """``torch.gather(table, 1, cols)`` for a small integer ``table`` as a
    one-hot select-sum: on TPU an HLO gather here is offloaded to the
    SparseCore, several times slower than this select at [64, 128] x 128."""
    ids = torch.arange(table.shape[1], dtype=cols.dtype, device=cols.device)
    picked = torch.where(
        cols.unsqueeze(-1) == ids, table.unsqueeze(1), torch.zeros_like(table)[:, None]
    )
    return picked.sum(dim=-1, dtype=table.dtype)


def _extract_candidates(
    logits: torch.Tensor, num_candidates: int = CANDIDATES_PER_SHARD
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact top-``num_candidates`` ``(logits, shard-local int32 ids)``.

    Direct ``torch.topk`` over a full shard (e.g. 131k columns) takes 7.7 ms on
    TPU v7x. Filtering first by block maxima of width ``_STAGE1_BLOCK`` shrinks
    both top-k inputs to ~4k elements (~0.34 ms on v7x) while preserving every
    top-k token (exact unless > ``num_candidates - k + 1`` tokens tie at the
    k-th logit).
    """
    rows, shard_vocab = logits.shape
    if shard_vocab <= num_candidates:
        ids = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device)
        return logits, ids.unsqueeze(0).expand(rows, shard_vocab)
    if shard_vocab <= num_candidates * _STAGE1_BLOCK:
        vals, idx = torch.topk(logits, num_candidates, dim=-1, sorted=False)
        return vals, idx.to(torch.int32)

    # On TPU, torch.gather over a -inf returns NaN in nearly every gathered
    # element of its row, so masked vocab padding and the block padding enter
    # the gather below as the lowest finite value instead.
    lowest = torch.finfo(logits.dtype).min
    blocks = _pad_to_blocks(logits.clamp_min(lowest), _STAGE1_BLOCK, lowest)
    block_max = blocks.amax(dim=-1)
    top_blocks = torch.topk(block_max, num_candidates, dim=-1, sorted=False).indices
    gathered = torch.gather(
        blocks, 1, top_blocks.unsqueeze(-1).expand(-1, -1, _STAGE1_BLOCK)
    ).reshape(rows, num_candidates * _STAGE1_BLOCK)
    vals, local_idx = torch.topk(gathered, num_candidates, dim=-1, sorted=False)
    orig_block = _take_columns(top_blocks, local_idx // _STAGE1_BLOCK)
    ids = orig_block * _STAGE1_BLOCK + (local_idx % _STAGE1_BLOCK)
    return vals, ids.to(torch.int32)


def _select_column(table: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
    """``table[row, col[row]]`` as ``[B, 1]`` int64, without an HLO gather."""
    return _take_columns(table.to(torch.int32), col).to(torch.int64)


def _gather_with_greedy(
    payload: torch.Tensor, greedy_pair: torch.Tensor, tp_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gathers ``[payload, greedy_pair]`` across TP and decodes greedy tokens."""
    packed = torch.cat([payload, greedy_pair], dim=-1)
    rows, width = packed.shape
    gathered = tensor_model_parallel_all_gather(packed, dim=-1).reshape(
        rows, tp_size, width
    )
    shard_max = gathered[:, :, -2].view(torch.float32)
    shard_argmax = gathered[:, :, -1]
    greedy = _select_column(shard_argmax, torch.argmax(shard_max, dim=-1, keepdim=True))
    return gathered[:, :, :-2], greedy


def _safe_temperatures(temperatures: torch.Tensor) -> torch.Tensor:
    temps = temperatures.to(torch.float32)
    return torch.where(temps <= SAMPLING_EPS, 1.0, temps)


def _gathered_candidates(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    num_candidates: int = CANDIDATES_PER_SHARD,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every shard's exact top ``num_candidates`` logits (in the shard logits'
    dtype) and int32 global ids, ``[B, tp_size * num_candidates]`` each, and
    the greedy tokens ``[B, 1]``, from one all-gather across TP."""
    rows = hidden_states.shape[0]
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    cand_logits, cand_ids = _extract_candidates(logits, num_candidates)
    num_cands = cand_logits.shape[-1]

    if logits.dtype.itemsize == 2 and logits.shape[-1] <= 1 << 16:
        # One int32 per candidate: the 16 logit bits over the 16-bit local id.
        words = (cand_logits.view(torch.int16).to(torch.int32) << 16) | cand_ids
        payload = torch.cat([words, vocab_start.expand(rows, 1)], dim=-1)
        gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
        words = gathered[:, :, :num_cands]
        bits = (words >> 16).to(torch.int16)
        all_logits = bits.view(logits.dtype).reshape(rows, -1)
        all_ids = (words & 0xFFFF) + gathered[:, :, num_cands : num_cands + 1]
        return all_logits, all_ids.reshape(rows, -1), greedy

    payload = torch.cat(
        [cand_logits.to(torch.float32).view(torch.int32), cand_ids + vocab_start],
        dim=-1,
    )
    gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    all_logits = (
        gathered[:, :, :num_cands]
        .reshape(rows, -1)
        .view(torch.float32)
        .to(logits.dtype)
    )
    all_ids = gathered[:, :, num_cands : 2 * num_cands].reshape(rows, -1)
    return all_logits, all_ids, greedy


def _sample_candidates(
    all_logits: torch.Tensor,
    all_ids: torch.Tensor,
    greedy: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
    candidates_sorted: bool = False,
) -> torch.Tensor:
    """``[B, 1]`` tokens: Gumbel-max over each row's top-k/top-p candidates,
    the greedy token on greedy rows. ``candidates_sorted``: every row of
    ``all_logits`` is in descending order."""
    scaled = all_logits / _safe_temperatures(temperatures)
    if candidates_sorted:
        masked = apply_top_k_top_p_sorted(scaled, top_k, top_p)
    else:
        masked = apply_top_k_top_p(scaled, top_k, top_p, topk_candidates=0)
    masked = torch.where(
        masked <= MASKED_LOGIT_VALUE, torch.full_like(masked, float("-inf")), masked
    )
    noisy = masked + gumbel_noise_from_uniform(u[:, : all_logits.shape[-1]])
    sampled = _select_column(all_ids, torch.argmax(noisy, dim=-1, keepdim=True))
    return torch.where(temperatures <= SAMPLING_EPS, greedy, sampled)


def sample_topk_topp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """``TOPK_TOPP`` mode: sample from merged exact per-shard top candidates."""
    all_logits, all_ids, greedy = _gathered_candidates(owner, hidden_states)
    return _sample_candidates(
        all_logits.to(torch.float32), all_ids, greedy, temperatures, top_k, top_p, u
    )


def verify_candidate_width(tp_size: int, shard_vocab: int) -> int:
    """Candidates per row ``spec_verify_topk_topp`` samples from: the merged
    shard candidates, cut to the global top ``CANDIDATES_PER_SHARD``."""
    return min(tp_size * min(shard_vocab, CANDIDATES_PER_SHARD), CANDIDATES_PER_SHARD)


def verify_candidates_per_shard(top_k: torch.Tensor) -> int:
    """Candidates each shard extracts for a verify chunk whose sampled rows
    keep these ``top_k`` (CPU): ``SMALL_VERIFY_CANDIDATES_PER_SHARD`` when
    every one keeps 1 to half of it, else ``CANDIDATES_PER_SHARD``.

    The verify width stays ``verify_candidate_width`` either way (TP >= 2).
    Every token a row keeps is among its global top
    ``SMALL_VERIFY_CANDIDATES_PER_SHARD`` (unless more than that minus
    top_k + 1 tokens tie at the top_k-th logit), at the same column with
    the same logit, and every later column is masked, so the tokens drawn
    for the same uniforms are those of ``CANDIDATES_PER_SHARD``. Same
    column: TPU's top-k returns value-descending order with ties at the
    lower index, so each per-shard top 64 is a prefix of the top 128.
    """
    small = SMALL_VERIFY_CANDIDATES_PER_SHARD
    if bool(((top_k >= 1) & (top_k <= small // 2)).all()):
        return small
    return CANDIDATES_PER_SHARD


def _keep_top_candidates(
    logits: torch.Tensor, ids: torch.Tensor, keep: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's ``keep`` largest candidates (all of them if fewer), sorted
    in descending order (ties: lower column first), as float32 logits.

    ``logits`` stay in the shard logits' dtype: on TPU a bfloat16 top-k sorts
    one packed (value, column) key, 2.6x faster than a float32 one.
    """
    values, cols = torch.topk(logits, min(keep, logits.shape[-1]), dim=-1)
    return values.to(torch.float32), torch.gather(ids, -1, cols)


def spec_verify_topk_topp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
    candidates_per_shard: int = CANDIDATES_PER_SHARD,
) -> torch.Tensor:
    """``TOPK_TOPP`` speculative verify from the LM head shards: the bonus
    tokens and the rejection sampler's ``[num_reqs, max_draft_tokens + 1]``
    output, from the verify chunk's ``hidden_states`` (one row per logits
    index).

    Every sampled row keeps at most ``MAX_DISTRIBUTED_TOPK`` tokens, all among
    its global top ``CANDIDATES_PER_SHARD`` candidates (exact unless more than
    ``CANDIDATES_PER_SHARD - top_k + 1`` tokens tie at the top_k-th logit), so
    the bonus draw and every accept/recover decision see the same p as the
    vocab-wide sampler. ``temperatures``, ``top_k`` and ``top_p`` are
    ``[num_reqs, 1]``; ``u`` is ``[num_reqs + num_target_rows, width + 1]``
    uniforms (``verify_candidate_width``): the bonus rows' Gumbel noise, then
    each target row's recovery noise and, in the last column, its accept draw.
    ``candidates_per_shard``: ``verify_candidates_per_shard`` of the rows.
    """
    all_logits, all_ids, greedy = _gathered_candidates(
        owner, hidden_states, candidates_per_shard
    )
    all_logits, all_ids = _keep_top_candidates(
        all_logits, all_ids, CANDIDATES_PER_SHARD
    )
    width = all_logits.shape[-1]
    num_reqs = bonus_logits_indices.shape[0]

    # candidates_sorted below: _keep_top_candidates sorts each row, and the
    # samplers' division by a positive temperature keeps the order.
    bonus_token_ids = _sample_candidates(
        torch.index_select(all_logits, 0, bonus_logits_indices),
        torch.index_select(all_ids, 0, bonus_logits_indices),
        torch.index_select(greedy, 0, bonus_logits_indices),
        temperatures,
        top_k,
        top_p,
        u[:num_reqs, :width],
        candidates_sorted=True,
    ).view(-1)

    request = segment_ids.clamp(min=0, max=num_reqs - 1)
    return random_rejection_sample_from_candidates(
        draft_token_ids,
        torch.index_select(all_logits, 0, target_logits_indices),
        torch.index_select(all_ids, 0, target_logits_indices),
        torch.index_select(greedy, 0, target_logits_indices).view(-1),
        num_draft_tokens,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        torch.index_select(temperatures, 0, request),
        torch.index_select(top_k, 0, request),
        torch.index_select(top_p, 0, request),
        accept_u=u[num_reqs:, width],
        recover_u=u[num_reqs:, :width],
        candidates_sorted=True,
    )


def _sample_within_shard(
    blocks: torch.Tensor,
    vocab_start: torch.Tensor,
    tp_size: int,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-level Gumbel-max over ``[B, num_blocks, CANDIDATE_BLOCK]`` logits."""
    num_blocks = blocks.shape[1]
    block_lse = torch.logsumexp(blocks, dim=-1)
    shard_lse = torch.logsumexp(block_lse, dim=-1, keepdim=True)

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
