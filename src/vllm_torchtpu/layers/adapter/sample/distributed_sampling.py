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
- ``TOPP_ONLY`` / ``TOPP_GENERAL`` (``top_p < 1.0`` without ``top_k``, wide
  ``top_k > MAX_DISTRIBUTED_TOPK``, or arbitrary mixtures): each rank keeps
  logits sharded, finds exact global ``top_k`` / ``top_p`` cutoffs via 4-way
  bit-sliced search with ``[B, 3]`` TP all-reduces per round (8 rounds for
  ``bfloat16``, 16 for ``float32``), and draws with the same two-level
  Gumbel-max sampler.
- ``verify_spec_vocab_parallel`` (speculative decoding): evaluates exact
  per-draft acceptance probabilities from sharded verify logits and collapses
  each request's ``(K + 1)`` draft/bonus slots to a single active row before
  recovery or bonus sampling.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.utils.math_utils import cdiv

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
    monotonic_int_keys,
    quaternary_search_keys,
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
_MIN_TOP_P_EPS = 1e-7


class DistributedSamplingMode(StrEnum):
    TOPK_TOPP = "topk_topp"
    PURE_TEMP = "pure_temp"
    MIXED = "mixed"
    TOPP_ONLY = "topp_only"
    TOPP_GENERAL = "topp_general"


SPEC_VERIFY_MODES = (
    DistributedSamplingMode.TOPK_TOPP,
    DistributedSamplingMode.PURE_TEMP,
    DistributedSamplingMode.TOPP_ONLY,
    DistributedSamplingMode.TOPP_GENERAL,
)


def rng_width(mode: DistributedSamplingMode, tp_size: int, shard_vocab: int) -> int:
    """Per-row width of the ``float32`` uniform draw consumed by ``mode``."""
    if mode is DistributedSamplingMode.TOPK_TOPP:
        return tp_size * min(shard_vocab, CANDIDATES_PER_SHARD)
    if mode in (
        DistributedSamplingMode.PURE_TEMP,
        DistributedSamplingMode.TOPP_ONLY,
        DistributedSamplingMode.TOPP_GENERAL,
    ):
        return tp_size + cdiv(shard_vocab, CANDIDATE_BLOCK) + CANDIDATE_BLOCK
    raise ValueError(
        f"rng_width expects TOPK_TOPP, PURE_TEMP, TOPP_ONLY, or TOPP_GENERAL, "
        f"got {mode!r}"
    )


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

    blocks = _pad_to_blocks(logits, _STAGE1_BLOCK)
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
    shard_max = gathered[:, :, -2].view(torch.float32)
    shard_argmax = gathered[:, :, -1]
    greedy = _select_column(shard_argmax, torch.argmax(shard_max, dim=-1, keepdim=True))
    return gathered[:, :, :-2], greedy


def _gather_greedy_max_and_argmax(
    greedy_pair: torch.Tensor, tp_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns global ``(max_logit_f32 [B], argmax_id_i64 [B, 1])`` across TP."""
    rows = greedy_pair.shape[0]
    gathered = tensor_model_parallel_all_gather(greedy_pair, dim=-1).reshape(
        rows, tp_size, 2
    )
    shard_max = gathered[:, :, 0].view(torch.float32)
    shard_argmax = gathered[:, :, 1]
    winner = torch.argmax(shard_max, dim=-1, keepdim=True)
    return shard_max.amax(dim=-1), _select_column(shard_argmax, winner)


def _safe_temperatures(temperatures: torch.Tensor) -> torch.Tensor:
    temps = temperatures.to(torch.float32)
    return torch.where(temps <= SAMPLING_EPS, 1.0, temps)


def _vp_4way_key_search(
    keys: torch.Tensor,
    values: torch.Tensor,
    target: torch.Tensor,
    total_bits: int,
) -> torch.Tensor:
    """Vocab-parallel 4-way bit-sliced search over signed monotonic ``keys``.

    Finds the largest ``theta`` per row such that
    ``all_reduce_sum(sum(values[keys >= theta])) >= target`` (or ``min_key``
    if total mass is below ``target``). Refines 2 bits per round with one
    ``[B, 3]`` TP all-reduce per round (8 rounds for ``bfloat16``, 16 for
    ``float32``).
    """
    zero = torch.zeros((), dtype=values.dtype, device=values.device)
    target_col = target.unsqueeze(-1)

    def _quarter(q1: torch.Tensor, q2: torch.Tensor, q3: torch.Tensor) -> torch.Tensor:
        masses = torch.stack(
            [
                torch.where(keys >= q1, values, zero).sum(dim=-1),
                torch.where(keys >= q2, values, zero).sum(dim=-1),
                torch.where(keys >= q3, values, zero).sum(dim=-1),
            ],
            dim=-1,
        )
        masses = tensor_model_parallel_all_reduce(masses)
        return (masses >= target_col).to(torch.int32).sum(dim=-1, dtype=torch.int32)

    return quaternary_search_keys(keys.dtype, total_bits, keys.device, _quarter)


def _mask_candidates(
    cand_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Scales and applies exact top-k/top-p to merged candidate logits."""
    scaled = cand_logits / _safe_temperatures(temperatures)
    masked = apply_top_k_top_p(scaled, top_k, top_p, topk_candidates=0)
    return torch.where(
        masked <= MASKED_LOGIT_VALUE, torch.full_like(masked, float("-inf")), masked
    )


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

    masked = _mask_candidates(all_logits, temperatures, top_k, top_p)
    noisy = masked + gumbel_noise_from_uniform(u[:, : all_logits.shape[-1]])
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


def _vp_gumbel_sample_from_shard(
    scaled_shard: torch.Tensor,
    vocab_start: torch.Tensor,
    greedy_pair: torch.Tensor | None,
    temperatures: torch.Tensor,
    tp_size: int,
    u: torch.Tensor,
    *,
    pre_gathered_greedy: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-level vocab-parallel Gumbel-max with exact greedy & empty-mass fallback."""
    blocks = _pad_to_blocks(scaled_shard, CANDIDATE_BLOCK)
    shard_lse, token_id, u_cross = _sample_within_shard(blocks, vocab_start, tp_size, u)

    payload = torch.cat([shard_lse.view(torch.int32), token_id], dim=-1)
    if pre_gathered_greedy is not None:
        rows, width = payload.shape
        gathered = tensor_model_parallel_all_gather(payload, dim=-1).reshape(
            rows, tp_size, width
        )
        greedy = pre_gathered_greedy
    else:
        assert greedy_pair is not None
        gathered, greedy = _gather_with_greedy(payload, greedy_pair, tp_size)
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
    return _vp_gumbel_sample_from_shard(
        scaled, vocab_start, greedy_pair, temperatures, tp_size, u
    )


def _vp_topp_general_mask_state(
    logits: torch.Tensor,
    scaled: torch.Tensor,
    scaled_max: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
    tp_size: int,
    *,
    apply_topk: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(keep, w_after_topk, z_after_topk, has_topp)`` for sharded search."""
    finite_mask = torch.isfinite(scaled)
    zero_f32 = torch.zeros((), dtype=torch.float32, device=scaled.device)
    weights = torch.where(
        finite_mask, torch.exp(scaled - scaled_max.unsqueeze(-1)), zero_f32
    )

    keys, total_bits = monotonic_int_keys(logits)
    keep = finite_mask
    w_cur = weights
    if apply_topk:
        assert top_k is not None
        vocab_size = logits.shape[-1] * tp_size
        tk = top_k.squeeze(-1)
        has_topk = (tk > 0) & (tk < vocab_size)
        k_target = torch.where(
            has_topk, tk.to(torch.float32), torch.ones_like(scaled_max)
        )
        theta_k = _vp_4way_key_search(
            keys, finite_mask.to(torch.float32), k_target, total_bits
        )
        keep = keep & ((~has_topk.unsqueeze(-1)) | (keys >= theta_k.unsqueeze(-1)))
        w_cur = torch.where(keep, weights, zero_f32)
    z_cur = tensor_model_parallel_all_reduce(w_cur.sum(dim=-1))

    tp = top_p.squeeze(-1).to(torch.float32)
    has_topp = tp < 1.0
    p_eff = torch.clamp(tp, min=_MIN_TOP_P_EPS)
    theta_p = _vp_4way_key_search(keys, w_cur, p_eff * z_cur, total_bits)
    keep = keep & ((~has_topp.unsqueeze(-1)) | (keys >= theta_p.unsqueeze(-1)))
    return keep, w_cur, z_cur, has_topp


def _vp_topp_general_keep_mask(
    logits: torch.Tensor,
    scaled: torch.Tensor,
    scaled_max: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
    tp_size: int,
    *,
    apply_topk: bool,
) -> torch.Tensor:
    """Computes the exact per-shard keep mask for ``TOPP_ONLY`` / ``TOPP_GENERAL``."""
    keep, _, _, _ = _vp_topp_general_mask_state(
        logits,
        scaled,
        scaled_max,
        top_k,
        top_p,
        tp_size,
        apply_topk=apply_topk,
    )
    return keep


def sample_topp_general(
    owner: torch.nn.Module,
    hidden_states: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor,
    u: torch.Tensor,
    *,
    apply_topk: bool = True,
) -> torch.Tensor:
    """``TOPP_ONLY`` / ``TOPP_GENERAL``: exact sharded 4-way search + Gumbel-max.

    Keeps logits sharded across TP for ``top_p < 1.0`` without ``top_k``, wide
    ``top_k > MAX_DISTRIBUTED_TOPK``, and arbitrary mixed batches. Because
    dividing by positive temperature preserves logit order, ``bfloat16`` shards
    search over exact 16-bit keys (8 rounds) while accumulating exact
    ``float32`` softmax weights.
    """
    logits, vocab_start, greedy_pair, tp_size = _prepare_shard_logits(
        owner, hidden_states
    )
    safe_temps = _safe_temperatures(temperatures)
    scaled = logits.to(torch.float32) / safe_temps
    global_max, global_argmax = _gather_greedy_max_and_argmax(greedy_pair, tp_size)
    scaled_max = torch.where(
        torch.isfinite(global_max), global_max / safe_temps.squeeze(-1), 0.0
    )
    keep = _vp_topp_general_keep_mask(
        logits,
        scaled,
        scaled_max,
        top_k,
        top_p,
        tp_size,
        apply_topk=apply_topk,
    )
    masked = torch.where(keep, scaled, torch.full_like(scaled, float("-inf")))
    return _vp_gumbel_sample_from_shard(
        masked,
        vocab_start,
        None,
        temperatures,
        tp_size,
        u,
        pre_gathered_greedy=global_argmax,
    )


def _reduce_draft_mass_and_token_weight(
    shard_weights: torch.Tensor,
    draft_ids: torch.Tensor,
    valid_draft: torch.Tensor,
    vocab_start: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduces per-row shard mass and each draft token's weight in one all-reduce."""
    shard_vocab = shard_weights.shape[-1]
    owns = (
        valid_draft
        & (draft_ids >= vocab_start)
        & (draft_ids < vocab_start + shard_vocab)
    )
    local_idx = (draft_ids - vocab_start).clamp(0, shard_vocab - 1).to(torch.int64)
    picked = torch.gather(shard_weights, 1, local_idx.unsqueeze(-1)).squeeze(-1)
    zero = torch.zeros((), dtype=shard_weights.dtype, device=shard_weights.device)
    w_x_local = torch.where(owns, picked, zero)
    pair = tensor_model_parallel_all_reduce(
        torch.stack([shard_weights.sum(dim=-1), w_x_local], dim=-1)
    )
    return pair[:, 0], pair[:, 1]


def _synthetic_accept_mask(
    accept_u: torch.Tensor,
    group_indices: torch.Tensor,
    valid_draft: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
) -> torch.Tensor:
    if synthetic_conditional_rates is None:
        raise ValueError(
            "synthetic rejection sampling requires synthetic_conditional_rates"
        )
    max_idx = max(synthetic_conditional_rates.shape[0] - 1, 0)
    safe_grp = group_indices.to(torch.int64).clamp(min=0, max=max_idx)
    return (accept_u < synthetic_conditional_rates[safe_grp]) & valid_draft


def _collapse_and_scatter_spec_tokens(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    accepted: torch.Tensor,
    max_draft_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatters accepted drafts and identifies each request's single active slot.

    Returns ``(selected_tokens, should_get_bonus, first_rej_row, accepted_count)``
    where ``selected_tokens`` has shape ``[B + 1, max_draft_tokens + 1]`` with
    strictly-accepted draft tokens written and row ``B`` used as a padding sink.
    """
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = num_draft_tokens.device
    large_value = max(total_tokens, max_draft_tokens) + 1

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    grp_i32 = group_indices.to(torch.int32)
    draft_limits = num_draft_tokens.to(torch.int32).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask
        & (grp_i32.unsqueeze(0) >= 0)
        & (grp_i32.unsqueeze(0) < draft_limits),
        dim=0,
    )

    if total_tokens > 0:
        large_t = torch.tensor(large_value, dtype=torch.int32, device=device)
        mismatch_indices = torch.where(valid_slot_mask & ~accepted, grp_i32, large_t)
        masked_mismatch = torch.where(
            match_mask, mismatch_indices.unsqueeze(0), large_t
        )
        first_mismatch = torch.min(masked_mismatch, dim=1).values

        pos_range = torch.arange(total_tokens, dtype=torch.int32, device=device)
        is_first_rej = (
            match_mask
            & valid_slot_mask.unsqueeze(0)
            & (grp_i32.unsqueeze(0) == first_mismatch.unsqueeze(1))
        )
        zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
        first_rej_row = torch.where(
            is_first_rej, pos_range.unsqueeze(0), zero_i32
        ).amax(dim=1)
    else:
        first_mismatch = torch.full(
            (batch_size,), large_value, dtype=torch.int32, device=device
        )
        first_rej_row = torch.zeros(batch_size, dtype=torch.int32, device=device)

    all_accepted = first_mismatch == large_value
    should_get_bonus = all_accepted | (num_draft_tokens == 0)
    accepted_count = torch.where(
        all_accepted, num_draft_tokens.to(torch.int32), first_mismatch
    ).to(torch.int64)

    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    if total_tokens > 0:
        safe_seg = segment_ids.clamp(min=0, max=max(batch_size - 1, 0))
        before_mismatch = valid_slot_mask & (grp_i32 < first_mismatch[safe_seg])
        seg64 = segment_ids.to(torch.int64)
        grp64 = grp_i32.to(torch.int64)
        scatter_seg = torch.where(
            before_mismatch, seg64, torch.full_like(seg64, batch_size)
        )
        scatter_grp = torch.where(before_mismatch, grp64, torch.zeros_like(grp64))
        selected_tokens[scatter_seg, scatter_grp] = draft_token_ids

    return selected_tokens, should_get_bonus, first_rej_row, accepted_count


def _draft_accept_mask(
    draft_ids: torch.Tensor,
    valid_draft: torch.Tensor,
    is_greedy_draft: torch.Tensor,
    argmax_all: torch.Tensor,
    target_logits_indices: torch.Tensor,
    random_accept: torch.Tensor,
) -> torch.Tensor:
    d_argmax = torch.index_select(
        argmax_all.squeeze(-1).to(torch.int32), 0, target_logits_indices
    )
    return (
        torch.where(is_greedy_draft, draft_ids == d_argmax, random_accept) & valid_draft
    )


def _exclude_rejected_draft(
    sel_masked: torch.Tensor,
    token_ids: torch.Tensor,
    should_get_bonus: torch.Tensor,
    rej_draft_id: torch.Tensor,
) -> torch.Tensor:
    should_exclude = (~should_get_bonus) & (rej_draft_id >= 0)
    return torch.where(
        should_exclude.unsqueeze(-1) & (token_ids == rej_draft_id.unsqueeze(-1)),
        torch.full_like(sel_masked, float("-inf")),
        sel_masked,
    )


def _finalize_spec_tokens(
    selected_tokens: torch.Tensor,
    accepted_count: torch.Tensor,
    collapsed_tok: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    batch_range = torch.arange(
        batch_size, dtype=torch.int64, device=collapsed_tok.device
    )
    selected_tokens[batch_range, accepted_count] = collapsed_tok.to(torch.int32)
    return selected_tokens[:batch_size]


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
    mode: DistributedSamplingMode = DistributedSamplingMode.TOPP_GENERAL,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
) -> torch.Tensor:
    """Exact vocab-parallel speculative rejection sampling with (K + 1) -> 1 collapse.

    Evaluates exact per-draft acceptance probabilities for greedy drafting
    (one-hot draft at ``draft_token_ids``) without gathering full-vocabulary
    ``[T, V]`` logits across TP, collapses each request's ``(K + 1)`` draft and
    bonus rows to its single active recovery or bonus row before Gumbel-max
    sampling, and returns ``[B, max_draft_tokens + 1]`` ``int32`` matching
    ``RejectionSampler``.
    """
    if mode not in SPEC_VERIFY_MODES:
        raise ValueError(
            "verify_spec_vocab_parallel expects TOPK_TOPP, PURE_TEMP, TOPP_ONLY, "
            f"or TOPP_GENERAL, got {mode!r}"
        )
    if synthetic_mode and synthetic_conditional_rates is None:
        raise ValueError(
            "synthetic rejection sampling requires synthetic_conditional_rates"
        )
    if max_draft_tokens < 0:
        raise ValueError(f"max_draft_tokens must be >= 0, got {max_draft_tokens}")

    batch_size = num_draft_tokens.shape[0]
    total_tokens = draft_token_ids.shape[0]
    device = sample_hidden_states.device
    zero_f32 = torch.zeros((), dtype=torch.float32, device=device)

    logits_all, vocab_start, greedy_pair_all, tp_size = _prepare_shard_logits(
        owner, sample_hidden_states
    )
    shard_vocab = logits_all.shape[-1]
    min_u_width = rng_width(mode, tp_size, shard_vocab)
    if sample_u.shape[-1] < min_u_width:
        raise ValueError(
            f"sample_u width {sample_u.shape[-1]} is smaller than required "
            f"rng_width({mode.value})={min_u_width}"
        )

    draft_ids_i32 = draft_token_ids.to(torch.int32)
    valid_draft = draft_ids_i32 >= 0
    safe_seg = segment_ids.clamp(min=0, max=max(batch_size - 1, 0))
    draft_temps = temperatures[safe_seg]
    draft_k = top_k[safe_seg]
    draft_p = top_p[safe_seg]
    is_greedy_draft = draft_temps.squeeze(-1) <= SAMPLING_EPS

    def _rej_draft_ids(first_rej_row: torch.Tensor) -> torch.Tensor:
        if total_tokens > 0:
            return torch.index_select(draft_ids_i32, 0, first_rej_row)
        return torch.full(
            (batch_size,), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device
        )

    if mode is DistributedSamplingMode.TOPK_TOPP:
        cand_logits, cand_ids = _extract_candidates(logits_all, vocab_start)
        num_cands = cand_logits.shape[-1]
        payload = torch.cat(
            [cand_logits.to(torch.float32).view(torch.int32), cand_ids], dim=-1
        )
        gathered, argmax_all = _gather_with_greedy(payload, greedy_pair_all, tp_size)
        rows_all = logits_all.shape[0]
        all_cand_logits = (
            gathered[:, :, :num_cands].reshape(rows_all, -1).view(torch.float32)
        )
        all_cand_ids = gathered[:, :, num_cands : 2 * num_cands].reshape(rows_all, -1)

        if total_tokens == 0:
            accepted = torch.zeros((0,), dtype=torch.bool, device=device)
        elif synthetic_mode:
            accepted = _synthetic_accept_mask(
                accept_u, group_indices, valid_draft, synthetic_conditional_rates
            )
        else:
            d_cand_logits = torch.index_select(
                all_cand_logits, 0, target_logits_indices
            )
            d_cand_ids = torch.index_select(all_cand_ids, 0, target_logits_indices)
            d_probs = torch.softmax(
                _mask_candidates(d_cand_logits, draft_temps, draft_k, draft_p), dim=-1
            )
            hit = (d_cand_ids == draft_ids_i32.unsqueeze(-1)) & valid_draft.unsqueeze(
                -1
            )
            p_draft = torch.where(hit, d_probs, zero_f32).sum(dim=-1)
            accepted = _draft_accept_mask(
                draft_ids_i32,
                valid_draft,
                is_greedy_draft,
                argmax_all,
                target_logits_indices,
                accept_u < p_draft,
            )

        selected_tokens, should_get_bonus, first_rej_row, accepted_count = (
            _collapse_and_scatter_spec_tokens(
                draft_ids_i32,
                num_draft_tokens,
                segment_ids,
                group_indices,
                accepted,
                max_draft_tokens,
            )
        )
        rej_src = (
            torch.index_select(target_logits_indices, 0, first_rej_row)
            if total_tokens > 0
            else bonus_logits_indices
        )
        sel_src = torch.where(should_get_bonus, bonus_logits_indices, rej_src)
        sel_ids = torch.index_select(all_cand_ids, 0, sel_src)
        sel_greedy = torch.index_select(argmax_all, 0, sel_src)
        sel_masked = _mask_candidates(
            torch.index_select(all_cand_logits, 0, sel_src), temperatures, top_k, top_p
        )
        sel_masked = _exclude_rejected_draft(
            sel_masked, sel_ids, should_get_bonus, _rej_draft_ids(first_rej_row)
        )
        has_mass = torch.isfinite(sel_masked).any(dim=-1, keepdim=True)
        noisy = sel_masked + gumbel_noise_from_uniform(
            sample_u[:, : sel_masked.shape[-1]]
        )
        sampled = _select_column(sel_ids, torch.argmax(noisy, dim=-1, keepdim=True))
        collapsed_tok = torch.where(
            (temperatures <= SAMPLING_EPS) | ~has_mass, sel_greedy, sampled
        ).squeeze(-1)
        return _finalize_spec_tokens(
            selected_tokens, accepted_count, collapsed_tok, batch_size
        )

    apply_topk = mode is DistributedSamplingMode.TOPP_GENERAL
    apply_topp = mode in (
        DistributedSamplingMode.TOPP_ONLY,
        DistributedSamplingMode.TOPP_GENERAL,
    )
    max_all, argmax_all = _gather_greedy_max_and_argmax(greedy_pair_all, tp_size)

    bonus_logits = torch.index_select(logits_all, 0, bonus_logits_indices)
    bonus_max = torch.index_select(max_all, 0, bonus_logits_indices)
    bonus_argmax = torch.index_select(argmax_all, 0, bonus_logits_indices)
    if total_tokens > 0:
        comb_logits = torch.cat(
            [torch.index_select(logits_all, 0, target_logits_indices), bonus_logits],
            dim=0,
        )
        comb_max = torch.cat(
            [torch.index_select(max_all, 0, target_logits_indices), bonus_max], dim=0
        )
        comb_argmax = torch.cat(
            [torch.index_select(argmax_all, 0, target_logits_indices), bonus_argmax],
            dim=0,
        )
        comb_temps = torch.cat([draft_temps, temperatures], dim=0)
        comb_k = torch.cat([draft_k, top_k], dim=0)
        comb_p = torch.cat([draft_p, top_p], dim=0)
    else:
        comb_logits, comb_max, comb_argmax = bonus_logits, bonus_max, bonus_argmax
        comb_temps, comb_k, comb_p = temperatures, top_k, top_p

    comb_safe_temps = _safe_temperatures(comb_temps)
    comb_scaled = comb_logits.to(torch.float32) / comb_safe_temps
    comb_scaled_max = torch.where(
        torch.isfinite(comb_max), comb_max / comb_safe_temps.squeeze(-1), 0.0
    )

    comb_keep: torch.Tensor | None = None
    if total_tokens == 0:
        accepted = torch.zeros((0,), dtype=torch.bool, device=device)
    elif synthetic_mode:
        accepted = _synthetic_accept_mask(
            accept_u, group_indices, valid_draft, synthetic_conditional_rates
        )
    else:
        if not apply_topp:
            d_sc = comb_scaled[:total_tokens]
            d_smax = comb_scaled_max[:total_tokens]
            d_w = torch.where(
                torch.isfinite(d_sc),
                torch.exp(d_sc - d_smax.unsqueeze(-1)),
                zero_f32,
            )
            z_nuc_draft, w_x = _reduce_draft_mass_and_token_weight(
                d_w, draft_ids_i32, valid_draft, vocab_start
            )
        else:
            comb_keep, comb_w_cur, comb_z_cur, comb_has_topp = (
                _vp_topp_general_mask_state(
                    comb_logits,
                    comb_scaled,
                    comb_scaled_max,
                    comb_k if apply_topk else None,
                    comb_p,
                    tp_size,
                    apply_topk=apply_topk,
                )
            )
            d_w_kept = torch.where(
                comb_keep[:total_tokens], comb_w_cur[:total_tokens], zero_f32
            )
            z_p_draft, w_x = _reduce_draft_mass_and_token_weight(
                d_w_kept, draft_ids_i32, valid_draft, vocab_start
            )
            z_nuc_draft = torch.where(
                comb_has_topp[:total_tokens], z_p_draft, comb_z_cur[:total_tokens]
            )

        accepted = _draft_accept_mask(
            draft_ids_i32,
            valid_draft,
            is_greedy_draft,
            argmax_all,
            target_logits_indices,
            accept_u * z_nuc_draft < w_x,
        )

    selected_tokens, should_get_bonus, first_rej_row, accepted_count = (
        _collapse_and_scatter_spec_tokens(
            draft_ids_i32,
            num_draft_tokens,
            segment_ids,
            group_indices,
            accepted,
            max_draft_tokens,
        )
    )
    bonus_offset = torch.arange(
        total_tokens, total_tokens + batch_size, dtype=torch.int32, device=device
    )
    sel_row = torch.where(should_get_bonus, bonus_offset, first_rej_row)
    sel_scaled = torch.index_select(comb_scaled, 0, sel_row)
    sel_greedy = torch.index_select(comb_argmax, 0, sel_row)
    if apply_topp:
        if comb_keep is None:
            # Synthetic or bonus-only step: search only the B collapsed rows.
            sel_keep = _vp_topp_general_keep_mask(
                torch.index_select(comb_logits, 0, sel_row),
                sel_scaled,
                torch.index_select(comb_scaled_max, 0, sel_row),
                top_k if apply_topk else None,
                top_p,
                tp_size,
                apply_topk=apply_topk,
            )
        else:
            sel_keep = torch.index_select(comb_keep, 0, sel_row)
        sel_masked = torch.where(
            sel_keep, sel_scaled, torch.full_like(sel_scaled, float("-inf"))
        )
    else:
        sel_masked = sel_scaled

    col_ids = (
        torch.arange(shard_vocab, dtype=torch.int32, device=device).unsqueeze(0)
        + vocab_start
    )
    sel_masked = _exclude_rejected_draft(
        sel_masked, col_ids, should_get_bonus, _rej_draft_ids(first_rej_row)
    )
    collapsed_tok = _vp_gumbel_sample_from_shard(
        sel_masked,
        vocab_start,
        None,
        temperatures,
        tp_size,
        sample_u,
        pre_gathered_greedy=sel_greedy,
    ).squeeze(-1)
    return _finalize_spec_tokens(
        selected_tokens, accepted_count, collapsed_tok, batch_size
    )
