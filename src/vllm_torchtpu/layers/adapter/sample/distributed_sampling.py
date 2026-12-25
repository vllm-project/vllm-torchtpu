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
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal, cast, overload

import torch
import torch.nn.functional as F
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.utils.math_utils import cdiv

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


def _desc_keys(x: torch.Tensor, index_bits: int) -> torch.Tensor:
    """Tie-free int32 keys ordering bf16 ``x`` by value desc, then position asc."""
    n = x.shape[-1]
    assert (
        x.dtype == torch.bfloat16 and n <= (1 << index_bits) and 16 + index_bits <= 31
    )
    # Canonicalize all NaNs (+NaN, -NaN, arbitrary payloads) to positive quiet
    # NaN (0x7FC0) so NaNs sort first and tie-break by ascending position.
    x_canon = torch.where(torch.isnan(x), torch.full_like(x, float("nan")), x)
    v = monotonic_int_keys(x_canon).to(torch.int32)
    pos = torch.arange(n, device=x.device, dtype=torch.int32)
    return v * (1 << index_bits) + ((1 << index_bits) - 1 - pos)


def _first_k_desc(x: torch.Tensor, k: int, index_bits: int) -> torch.Tensor:
    """Indices of stable descending top-``k`` via tie-free int32 keys."""
    return torch.topk(
        _desc_keys(x, index_bits), k, dim=-1, largest=True, sorted=True
    ).indices


@overload
def _extract_candidates(
    logits: torch.Tensor,
    vocab_start: torch.Tensor | int,
    *,
    num_candidates: int = CANDIDATES_PER_SHARD,
    block_size: int = _STAGE1_BLOCK,
    return_sentinel: Literal[False] = False,
    stable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def _extract_candidates(
    logits: torch.Tensor,
    vocab_start: torch.Tensor | int,
    *,
    num_candidates: int = CANDIDATES_PER_SHARD,
    block_size: int = _STAGE1_BLOCK,
    return_sentinel: Literal[True],
    stable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def _extract_candidates(
    logits: torch.Tensor,
    vocab_start: torch.Tensor | int,
    *,
    num_candidates: int = CANDIDATES_PER_SHARD,
    block_size: int = _STAGE1_BLOCK,
    return_sentinel: bool = False,
    stable: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Extract top-``num_candidates`` ``(logits, global_ids[, sentinel])`` per shard.

    When ``return_sentinel=True``, also returns the ``(num_candidates + 1)``-th
    largest value per row (``-inf`` when ``shard_vocab <= num_candidates``).
    When ``stable=True``, breaks ties by ascending global ID (matching
    ``torch.sort(..., descending=True, stable=True)``).
    """
    rows, shard_vocab = logits.shape
    k = num_candidates + (1 if return_sentinel else 0)
    if shard_vocab <= num_candidates:
        if stable:
            vals, idx = torch.sort(logits, dim=-1, descending=True, stable=True)
            global_ids = idx.to(torch.int32) + vocab_start
        else:
            vals = logits
            ids = torch.arange(shard_vocab, dtype=torch.int32, device=logits.device)
            global_ids = ids.unsqueeze(0).expand(rows, shard_vocab) + vocab_start
        if return_sentinel:
            sent = torch.full(
                (rows, 1), float("-inf"), dtype=logits.dtype, device=logits.device
            )
            return vals, global_ids, sent
        return vals, global_ids

    if shard_vocab <= k * block_size:
        if stable:
            if logits.dtype == torch.bfloat16 and shard_vocab <= 8192:
                idx = _first_k_desc(logits, k, 13)
                vals = torch.gather(logits, 1, idx)
            else:
                sorted_vals, sorted_idx = torch.sort(
                    logits, dim=-1, descending=True, stable=True
                )
                vals, idx = sorted_vals[:, :k], sorted_idx[:, :k]
        else:
            vals, idx = torch.topk(logits, k, dim=-1, sorted=return_sentinel)
        global_ids = idx.to(torch.int32) + vocab_start
    else:
        # TODO(https://github.com/google-pytorch/torch_tpu/issues/7812): remove the
        # clamp and -inf restore once compiled TPU topk+gather handles -inf blocks.
        floor = torch.finfo(logits.dtype).min
        blocks = _pad_to_blocks(logits, block_size).clamp_min(floor)
        num_blocks = blocks.shape[1]
        block_max = blocks.amax(dim=-1)
        if stable:
            use_keys = (
                logits.dtype == torch.bfloat16
                and num_blocks <= 256
                and k * block_size <= 8192
            )
            if use_keys:
                order = _first_k_desc(block_max, k, 8)
            else:
                order = torch.sort(
                    block_max, dim=-1, descending=True, stable=True
                ).indices[:, :k]
            top_blocks = torch.sort(order, dim=-1).values
            gathered = torch.gather(
                blocks, 1, top_blocks.unsqueeze(-1).expand(-1, -1, block_size)
            ).reshape(rows, k * block_size)
            if use_keys:
                local_idx = _first_k_desc(gathered, k, 13)
            else:
                local_idx = torch.sort(
                    gathered, dim=-1, descending=True, stable=True
                ).indices[:, :k]
            vals = torch.gather(gathered, 1, local_idx)
        else:
            top_blocks = torch.topk(block_max, k, dim=-1, sorted=False).indices
            gathered = torch.gather(
                blocks, 1, top_blocks.unsqueeze(-1).expand(-1, -1, block_size)
            ).reshape(rows, k * block_size)
            vals, local_idx = torch.topk(gathered, k, dim=-1, sorted=return_sentinel)
        orig_block = torch.gather(
            top_blocks, 1, torch.div(local_idx, block_size, rounding_mode="floor")
        )
        global_ids = (orig_block * block_size + (local_idx % block_size)).to(
            torch.int32
        ) + vocab_start
        vals = torch.where(vals != floor, vals, torch.full_like(vals, float("-inf")))

    if return_sentinel:
        return (
            vals[:, :num_candidates],
            global_ids[:, :num_candidates],
            vals[:, num_candidates:],
        )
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
    safe_temps = _safe_temperatures(temperatures)
    scaled = logits.to(torch.float32) / safe_temps
    gathered_greedy = _all_gather_per_shard(greedy_pair, tp_size)
    global_max, greedy = _global_greedy(
        gathered_greedy[:, :, 0].view(torch.float32), gathered_greedy[:, :, 1]
    )
    scaled_max = global_max / safe_temps.squeeze(-1)
    keep = _cutoff_keep_mask(logits, scaled, scaled_max, top_k, top_p)
    # A non-finite maximum (+inf, or logits / T overflowing) has no softmax to
    # search; leaving the row empty resolves it to the argmax.
    keep = keep & torch.isfinite(scaled_max).unsqueeze(-1)
    masked = torch.where(keep, scaled, torch.full_like(scaled, float("-inf")))
    payload, u_cross = _shard_sample_payload(masked, vocab_start, tp_size, u)
    gathered = _all_gather_per_shard(payload, tp_size)
    return _pick_shard_winner(gathered, u_cross, greedy, temperatures)
