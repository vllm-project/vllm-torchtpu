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
- ``SEARCH_TOPP`` / ``SEARCH_TOPK_TOPP`` (``top_p < 1.0`` without ``top_k``,
  ``top_k > MAX_DISTRIBUTED_TOPK``, or mixed modes): cutoff search + ``PURE_TEMP``.

All modes carry each rank's greedy ``(max, global id)`` pair for greedy rows;
``greedy_tokens`` exchanges that pair alone.

``verify_spec_vocab_parallel`` runs speculative-decoding rejection sampling on
the same per-mode supports.

``verify_pure_temp`` is the ``PURE_TEMP`` counterpart of the rejection
sampler's verify of one-hot drafts, for a model that verifies speculative
drafts from the shards itself (``ModelHooks.verify_logits``).
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.nn.functional as F
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.utils.math_utils import cdiv

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    collapse_and_scatter_accepted_drafts,
    finalize_spec_tokens,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
    monotonic_int_keys,
    quaternary_search,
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
# Minimizes total two-stage top-k width (V_shard / b + M * b): optimum is
# sqrt(V_shard / M) in [16, 32] for V_shard in [32k, 131k] and M = 128.
_STAGE1_BLOCK = 32
# Full-width descending topk beats 16-round quaternary search on TPU7x up to
# W=1024 (TP<=8); at W=2048 (TP=16) the sort crosses over and becomes slower.
_MAX_SORTED_CUTOFF_WIDTH = 1024


class DistributedSamplingMode(StrEnum):
    TOPK_TOPP = "topk_topp"
    PURE_TEMP = "pure_temp"
    SEARCH_TOPP = "search_topp"
    SEARCH_TOPK_TOPP = "search_topk_topp"


def rng_width(mode: DistributedSamplingMode, tp_size: int, shard_vocab: int) -> int:
    """Per-row width of the ``float32`` uniform draw consumed by ``mode``."""
    if mode is DistributedSamplingMode.TOPK_TOPP:
        return tp_size * min(shard_vocab, CANDIDATES_PER_SHARD)
    return tp_size + cdiv(shard_vocab, CANDIDATE_BLOCK) + CANDIDATE_BLOCK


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


def _global_greedy(
    shard_max: torch.Tensor, shard_argmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global ``(max [B] float32, argmax [B, 1] int64)`` from ``[B, tp]`` pairs."""
    winner = torch.argmax(shard_max, dim=-1, keepdim=True)
    return shard_max.amax(dim=-1), _select_column(shard_argmax, winner)


def _all_gather_per_shard(packed: torch.Tensor, tp_size: int) -> torch.Tensor:
    """All-gathers ``[B, W]`` across TP as ``[B, tp_size, W]``."""
    rows, width = packed.shape
    return tensor_model_parallel_all_gather(packed, dim=-1).reshape(
        rows, tp_size, width
    )


def _gather_with_greedy(
    payload: torch.Tensor, greedy_pair: torch.Tensor, tp_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gathers ``[payload, greedy_pair]`` across TP and decodes greedy tokens."""
    gathered = _all_gather_per_shard(torch.cat([payload, greedy_pair], dim=-1), tp_size)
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


def _masked_candidates(
    logits: torch.Tensor,
    vocab_start: torch.Tensor,
    greedy_pair: torch.Tensor,
    tp_size: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merges every shard's top candidates and applies top-k / top-p to them.

    Returns:
      masked: ``float32`` ``logits / T`` with dropped candidates at ``-inf``.
        [B, tp_size * num_cands]
      ids: Global token id of each candidate, ``int32``. Same shape.
      greedy: Greedy token per row, ``int64``. [B, 1]
    """
    rows = logits.shape[0]
    cand_logits, cand_ids = _extract_candidates(logits, vocab_start)
    num_cands = cand_logits.shape[-1]

    payload = torch.cat(
        [cand_logits.to(torch.float32).view(torch.int32), cand_ids], dim=-1
    )
    gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    all_logits = gathered[:, :, :num_cands].reshape(rows, -1).view(torch.float32)
    all_ids = gathered[:, :, num_cands : 2 * num_cands].reshape(rows, -1)

    scaled = all_logits / _safe_temperatures(temperatures)
    masked = apply_top_k_top_p(
        scaled,
        top_k,
        top_p,
        topk_candidates=0,
        sorted_cutoff=scaled.shape[-1] <= _MAX_SORTED_CUTOFF_WIDTH,
    )
    masked = torch.where(
        masked <= MASKED_LOGIT_VALUE, torch.full_like(masked, float("-inf")), masked
    )
    return masked, all_ids, greedy


def sample_topk_topp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """``TOPK_TOPP`` mode: sample from merged exact per-shard top candidates."""
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    masked, all_ids, greedy = _masked_candidates(
        logits, vocab_start, greedy_pair, tp_size, temperatures, top_k, top_p
    )
    noisy = masked + gumbel_noise_from_uniform(u[:, : masked.shape[-1]])
    sampled = _select_column(all_ids, torch.argmax(noisy, dim=-1, keepdim=True))
    return torch.where(temperatures <= SAMPLING_EPS, greedy, sampled)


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


def _shard_sample_payload(
    scaled_shard: torch.Tensor, vocab_start: torch.Tensor, tp_size: int, u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples one token per shard; returns ``([lse, token_id] int32, u_cross)``."""
    blocks = _pad_to_blocks(scaled_shard, CANDIDATE_BLOCK)
    shard_lse, token_id, u_cross = _sample_within_shard(blocks, vocab_start, tp_size, u)
    return torch.cat([shard_lse.view(torch.int32), token_id], dim=-1), u_cross


def _pick_shard_winner(
    gathered: torch.Tensor,
    u_cross: torch.Tensor,
    greedy: torch.Tensor,
    temperatures: torch.Tensor,
) -> torch.Tensor:
    """Draws the winning shard from gathered ``[lse, token_id]`` payloads.

    Greedy rows, and rows with no finite mass on any shard, take ``greedy``.
    """
    all_lse = gathered[:, :, 0].view(torch.float32)
    has_mass = torch.isfinite(all_lse).any(dim=-1, keepdim=True)
    winner = torch.argmax(
        all_lse + gumbel_noise_from_uniform(u_cross), dim=-1, keepdim=True
    )
    sampled = _select_column(gathered[:, :, 1], winner)
    return torch.where((temperatures <= SAMPLING_EPS) | ~has_mass, greedy, sampled)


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
    payload, u_cross = _shard_sample_payload(scaled, vocab_start, tp_size, u)
    gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    return _pick_shard_winner(gathered, u_cross, greedy, temperatures)


def _sharded_cutoff_key(
    keys: torch.Tensor, values: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Largest key ``theta`` per row whose global mass at or above it reaches
    ``target``: ``all_reduce(sum(values[keys >= theta])) >= target``.

    Rows whose total mass is below ``target`` return the minimum key.
    """
    zero = torch.zeros((), dtype=values.dtype, device=values.device)
    target = target.unsqueeze(-1)

    def count_passing(
        q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor
    ) -> torch.Tensor:
        local = torch.stack(
            [torch.where(keys >= q, values, zero).sum(dim=-1) for q in (q1, q2, q3)],
            dim=-1,
        )
        masses = tensor_model_parallel_all_reduce(local)
        return (masses >= target).sum(dim=-1, dtype=torch.int32)

    return quaternary_search(keys.dtype, keys.device, count_passing)


def _cutoff_keep_mask(
    logits: torch.Tensor,
    scaled: torch.Tensor,
    scaled_max: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Per-shard mask of the tokens kept by top-k (if given), then top-p.

    The cutoffs are searched over keys of the unscaled ``logits``: dividing by
    a positive temperature keeps their order, so a ``bfloat16`` shard needs 8
    rounds per search instead of the 16 its ``float32`` scaled values would.
    """
    keys = monotonic_int_keys(logits)
    keep = torch.isfinite(scaled)
    if top_k is not None:
        k = top_k.squeeze(-1)
        # float32 counts are exact below 2**24 tokens.
        kth_key = _sharded_cutoff_key(keys, keep.to(torch.float32), k.to(torch.float32))
        keep = keep & ((k <= 0).unsqueeze(-1) | (keys >= kth_key.unsqueeze(-1)))
    zero = torch.zeros((), dtype=torch.float32, device=scaled.device)
    weights = torch.where(keep, torch.exp(scaled - scaled_max.unsqueeze(-1)), zero)
    total = tensor_model_parallel_all_reduce(weights.sum(dim=-1))
    p = top_p.squeeze(-1).to(torch.float32)
    p_key = _sharded_cutoff_key(keys, weights, p * total)
    return keep & ((p >= 1.0).unsqueeze(-1) | (keys >= p_key.unsqueeze(-1)))


def _masked_shard_logits(
    logits: torch.Tensor,
    greedy_pair: torch.Tensor,
    tp_size: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """This rank's ``float32`` ``logits / T`` with dropped tokens at ``-inf``.

    ``top_p=None`` skips the cutoff search and keeps every finite token.

    Returns:
      masked: [B, V_shard]
      scaled_max: Largest ``logits / T`` over the whole vocabulary. [B]
      greedy: Greedy token per row, ``int64``. [B, 1]
    """
    safe_temps = _safe_temperatures(temperatures)
    scaled = logits.to(torch.float32) / safe_temps
    gathered_greedy = _all_gather_per_shard(greedy_pair, tp_size)
    global_max, greedy = _global_greedy(
        gathered_greedy[:, :, 0].view(torch.float32), gathered_greedy[:, :, 1]
    )
    scaled_max = global_max / safe_temps.squeeze(-1)
    if top_p is None:
        keep = torch.isfinite(scaled)
    else:
        keep = _cutoff_keep_mask(logits, scaled, scaled_max, top_k, top_p)
    # A non-finite maximum (+inf, or logits / T overflowing) has no softmax to
    # search; leaving the row empty resolves it to the argmax.
    keep = keep & torch.isfinite(scaled_max).unsqueeze(-1)
    masked = torch.where(keep, scaled, torch.full_like(scaled, float("-inf")))
    return masked, scaled_max, greedy


def sample_by_cutoff_search(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """``SEARCH_TOPP`` / ``SEARCH_TOPK_TOPP``: sharded cutoff search + Gumbel-max.

    Pass ``top_k=None`` when no row sets top-k to skip the top-k search.
    """
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    masked, _, greedy = _masked_shard_logits(
        logits, greedy_pair, tp_size, temperatures, top_k, top_p
    )
    payload, u_cross = _shard_sample_payload(masked, vocab_start, tp_size, u)
    gathered = _all_gather_per_shard(payload, tp_size)
    return _pick_shard_winner(gathered, u_cross, greedy, temperatures)


def sampled_token_logprobs(
    owner: torch.nn.Module, hidden_states: torch.Tensor, tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(logprobs, ranks)`` for ``tokens`` from each rank's shard.

    Reduces each shard before TP collectives, returning ``[B, 1]`` float32
    log-probabilities and ``[B]`` int32 ranks (logits at or above the token).
    """
    logits, vocab_start, _, tp_size = _prepare_shard_logits(owner, hidden_states)
    logits = logits.to(torch.float32)
    token_ids = (
        torch.arange(logits.shape[-1], dtype=torch.int32, device=logits.device)
        + vocab_start
    )
    is_token = token_ids.unsqueeze(0) == tokens.to(torch.int32)
    # Zero on every shard but the one that holds the token.
    zero = torch.zeros((), dtype=logits.dtype, device=logits.device)
    token_logit = torch.where(is_token, logits, zero).sum(dim=-1, keepdim=True)
    shard_lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    gathered = _all_gather_per_shard(
        torch.cat([token_logit, shard_lse], dim=-1), tp_size
    )
    token_logit = gathered[:, :, 0].sum(dim=-1, keepdim=True)
    logprobs = token_logit - torch.logsumexp(gathered[:, :, 1], dim=-1, keepdim=True)
    # float32 counts are exact below 2**24 tokens.
    shard_rank = (logits >= token_logit).sum(dim=-1, dtype=torch.float32)
    ranks = tensor_model_parallel_all_reduce(shard_rank).to(torch.int32)
    return logprobs, ranks


class _VerifyRows(NamedTuple):
    """Sampling support of some verify rows, dropped tokens at ``-inf``.

    ``TOPK_TOPP`` holds the merged candidates of every shard, identical on all
    ranks; the other modes hold this rank's shard.
    """

    masked: torch.Tensor  # [R, W] float32 logits / T
    ids: torch.Tensor  # [R, W] (candidates) or [1, W] (shard) int32 token ids
    offset: torch.Tensor  # [R] float32, subtracted before exp; equal on all ranks
    greedy: torch.Tensor  # [R, 1] int64
    vocab_start: torch.Tensor
    tp_size: int


def _verify_rows(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    mode: DistributedSamplingMode,
) -> _VerifyRows:
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    if mode is DistributedSamplingMode.TOPK_TOPP:
        masked, ids, greedy = _masked_candidates(
            logits, vocab_start, greedy_pair, tp_size, temperatures, top_k, top_p
        )
        # A non-finite max (+inf or overflowed logits / T) has no softmax;
        # clear the row to -inf so it resolves to the argmax.
        offset = masked.amax(dim=-1)
        masked = torch.where(
            torch.isfinite(offset).unsqueeze(-1),
            masked,
            torch.full_like(masked, float("-inf")),
        )
        return _VerifyRows(masked, ids, offset, greedy, vocab_start, tp_size)
    masked, scaled_max, greedy = _masked_shard_logits(
        logits,
        greedy_pair,
        tp_size,
        temperatures,
        top_k if mode is DistributedSamplingMode.SEARCH_TOPK_TOPP else None,
        None if mode is DistributedSamplingMode.PURE_TEMP else top_p,
    )
    ids = torch.arange(logits.shape[-1], dtype=torch.int32, device=logits.device)
    return _VerifyRows(
        masked, ids.unsqueeze(0) + vocab_start, scaled_max, greedy, vocab_start, tp_size
    )


def _accept_drafts(
    rows: _VerifyRows,
    draft_ids: torch.Tensor,
    temperatures: torch.Tensor,
    accept_u: torch.Tensor,
    sharded: bool,
) -> torch.Tensor:
    """Accepts draft ``x`` iff ``u < p(x)``, ``p`` the target distribution over
    the kept tokens of its row; the first ``T`` of ``rows`` verify the drafts.

    Greedy rows, and rows that keep no token, accept iff ``x`` is the argmax.
    """
    num_drafts = draft_ids.shape[0]
    masked = rows.masked[:num_drafts]
    zero = torch.zeros((), dtype=torch.float32, device=masked.device)
    weights = torch.where(
        torch.isfinite(masked),
        torch.exp(masked - rows.offset[:num_drafts].unsqueeze(-1)),
        zero,
    )
    draft_weight = torch.where(
        rows.ids[:num_drafts] == draft_ids.unsqueeze(-1), weights, zero
    )
    sums = torch.stack([weights.sum(dim=-1), draft_weight.sum(dim=-1)], dim=-1)
    if sharded:
        sums = tensor_model_parallel_all_reduce(sums)
    total, draft_weight = sums[:, 0], sums[:, 1]
    use_argmax = (temperatures.squeeze(-1) <= SAMPLING_EPS) | ~(total > 0)
    is_argmax = draft_ids == rows.greedy[:num_drafts, 0]
    return torch.where(use_argmax, is_argmax, accept_u * total < draft_weight)


def verify_spec_vocab_parallel(
    owner: torch.nn.Module,
    sample_hidden_states: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    target_logits_indices: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    sample_u: torch.Tensor,
    *,
    mode: DistributedSamplingMode,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
) -> torch.Tensor:
    """Speculative-decoding rejection sampling from tensor-parallel head shards.

    Treats each draft as one-hot at its token ``x`` (greedy drafting): accepts
    ``x`` iff ``u < p(x)`` and, at a request's first rejection, resamples from
    ``p`` with ``x`` removed. ``p`` is the distribution ``mode`` samples from,
    so ``TOPK_TOPP`` needs ``1 <= top_k <= MAX_DISTRIBUTED_TOPK`` on every
    non-greedy row. Each request draws one token, from the row of its first
    rejected draft or from its bonus row when every draft is accepted.

    Args:
      owner: Module holding ``lm_head`` and ``logits_processor``.
      sample_hidden_states: [N, hidden]
      draft_token_ids: Negative ids are always rejected. [T]
      num_draft_tokens: [B]
      target_logits_indices: Row of ``sample_hidden_states`` that verifies
        each draft. [T]
      bonus_logits_indices: Row of ``sample_hidden_states`` that follows each
        request's last draft. [B]
      segment_ids: Request of each draft; out-of-range for padding. [T]
      group_indices: Position of each draft within its request. [T]
      max_draft_tokens: Upper bound of ``num_draft_tokens``.
      temperatures: [B, 1]
      top_k: [B, 1]
      top_p: [B, 1]
      accept_u: Uniform draws for the accept tests. [T]
      sample_u: Uniform draws for the one token sampled per request.
        [B, rng_width(mode, tp_size, shard_vocab)]
      mode: Sampling mode of the step.
      synthetic_conditional_rates: Per-position accept rates that replace
        ``p(x)`` when ``synthetic_mode`` is set.
      synthetic_mode: Accept by ``synthetic_conditional_rates``.

    Returns:
      Accepted drafts followed by the sampled token, padded with
      ``PLACEHOLDER_TOKEN_ID``, ``int32``. [B, max_draft_tokens + 1]
    """
    if synthetic_mode and synthetic_conditional_rates is None:
        raise ValueError(
            "synthetic rejection sampling requires synthetic_conditional_rates"
        )
    num_drafts = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = sample_hidden_states.device
    sharded = mode is not DistributedSamplingMode.TOPK_TOPP
    draft_ids = draft_token_ids.to(torch.int32)
    groups = group_indices.to(torch.int32)
    requests = torch.arange(batch_size, dtype=torch.int32, device=device)
    # Verify rows are the T draft rows followed by the B bonus rows.
    hidden_rows = torch.cat([target_logits_indices, bonus_logits_indices])

    def verify_rows(
        rows: torch.Tensor, temps: torch.Tensor, k: torch.Tensor, p: torch.Tensor
    ) -> _VerifyRows:
        hidden = torch.index_select(sample_hidden_states, 0, rows)
        return _verify_rows(owner, hidden, temps, k, p, mode)

    all_rows: _VerifyRows | None = None
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        accepted = accept_u < synthetic_conditional_rates[groups.to(torch.int64)]
    elif num_drafts == 0:
        accepted = torch.zeros(0, dtype=torch.bool, device=device)
    else:
        draft_request = segment_ids.clamp(min=0, max=batch_size - 1)
        all_rows = verify_rows(
            hidden_rows,
            torch.cat([temperatures[draft_request], temperatures]),
            torch.cat([top_k[draft_request], top_k]),
            torch.cat([top_p[draft_request], top_p]),
        )
        accepted = _accept_drafts(
            all_rows, draft_ids, temperatures[draft_request], accept_u, sharded
        )
    accepted = accepted & (draft_ids >= 0)

    tokens, _, rejected_row, accepted_count = collapse_and_scatter_accepted_drafts(
        draft_ids,
        accepted,
        num_draft_tokens,
        segment_ids,
        groups,
        max_draft_tokens,
    )
    rejected_id = torch.index_select(
        F.pad(draft_ids, (0, 1), value=PLACEHOLDER_TOKEN_ID), 0, rejected_row
    )
    active = torch.where(rejected_row < num_drafts, rejected_row, num_drafts + requests)

    if all_rows is None:
        rows = verify_rows(
            torch.index_select(hidden_rows, 0, active), temperatures, top_k, top_p
        )
        masked, ids, greedy = rows.masked, rows.ids, rows.greedy
    else:
        rows = all_rows
        # TODO(https://github.com/google-pytorch/torch_tpu/issues/7812): remove
        # the clamp and -inf restore once compiled TPU row gather handles -inf.
        floor = torch.finfo(torch.float32).min
        masked = torch.index_select(rows.masked.clamp(floor, -floor), 0, active)
        masked = torch.where(
            masked > floor, masked, torch.full_like(masked, float("-inf"))
        )
        ids = torch.index_select(rows.ids, 0, active) if not sharded else rows.ids
        greedy = torch.index_select(rows.greedy, 0, active)
    masked = torch.where(
        ids == rejected_id.unsqueeze(-1),
        torch.full_like(masked, float("-inf")),
        masked,
    )
    if sharded:
        payload, u_cross = _shard_sample_payload(
            masked, rows.vocab_start, rows.tp_size, sample_u
        )
        gathered = _all_gather_per_shard(payload, rows.tp_size)
        sampled = _pick_shard_winner(gathered, u_cross, greedy, temperatures)
    else:
        noisy = masked + gumbel_noise_from_uniform(sample_u[:, : masked.shape[-1]])
        sampled = _select_column(ids, torch.argmax(noisy, dim=-1, keepdim=True))
        has_mass = torch.isfinite(masked).any(dim=-1, keepdim=True)
        sampled = torch.where(
            (temperatures <= SAMPLING_EPS) | ~has_mass, greedy, sampled
        )

    return finalize_spec_tokens(tokens, accepted_count, sampled.squeeze(-1))


def verify_pure_temp(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    accept_u: torch.Tensor,
    u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``PURE_TEMP`` speculative verify of one-hot (greedy) drafts.

    Row ``i`` holds ``draft_token_ids[i]`` (negative: no draft, e.g. a bonus
    row) and samples from ``p = softmax(logits / T)``, as the rejection
    sampler does for a draft without ``draft_probs``. The draft is accepted
    iff ``accept_u[i] < p(draft)``. The row's token is a sample of ``p``
    with the draft's mass removed: the recovered token. Each shard
    contributes the draft's scaled logit (when it holds the draft) and the
    logsumexp of its other columns, so ``p(draft)`` needs no full-vocabulary
    softmax. The sample is ``sample_pure_temp``'s two-level Gumbel-max over
    the other columns (`_pick_shard_winner`). Greedy rows accept iff the
    draft is the argmax, which is also their token. So is the token of a row
    with no finite mass outside its draft (``p`` one-hot at the draft, or
    every other scaled logit overflowed). A row is greedy at
    ``temperatures <= SAMPLING_EPS``, as in the other sampling ops here; the
    rejection sampler tests ``temperatures == 0``.

    ``draft_token_ids`` and ``accept_u`` are ``[N]``; ``temperatures`` is
    ``[N, 1]``. Returns ``(accepted [N] bool, tokens [N] int32)``.
    """
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    scaled = logits.to(torch.float32) / _safe_temperatures(temperatures)
    draft = draft_token_ids.to(torch.int32).unsqueeze(-1)
    cols = torch.arange(scaled.shape[-1], dtype=torch.int32, device=scaled.device)
    is_draft = cols.unsqueeze(0) == draft - vocab_start
    neg_inf = torch.full_like(scaled, float("-inf"))
    draft_logit = torch.where(is_draft, scaled, neg_inf).amax(dim=-1, keepdim=True)
    rest = _pad_to_blocks(torch.where(is_draft, neg_inf, scaled), CANDIDATE_BLOCK)
    rest_lse, token_id, u_cross = _sample_within_shard(rest, vocab_start, tp_size, u)

    payload = torch.cat(
        [rest_lse.view(torch.int32), token_id, draft_logit.view(torch.int32)], dim=-1
    )
    gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
    shard_lse = gathered[:, :, 0].view(torch.float32)
    draft_logit = gathered[:, :, 2].view(torch.float32).amax(dim=-1, keepdim=True)
    total = torch.logsumexp(torch.cat([shard_lse, draft_logit], dim=-1), dim=-1)
    p_draft = torch.exp(draft_logit - total.unsqueeze(-1))

    is_greedy = temperatures <= SAMPLING_EPS
    accepted = torch.where(
        is_greedy, draft == greedy, accept_u.unsqueeze(-1) < p_draft
    ) & (draft >= 0)
    tokens = _pick_shard_winner(gathered, u_cross, greedy, temperatures)
    return accepted.squeeze(-1), tokens.squeeze(-1).to(torch.int32)
