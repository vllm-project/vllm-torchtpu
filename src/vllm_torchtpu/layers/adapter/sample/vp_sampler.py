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
"""Vocab-parallel speculative-decode verify sampler (VPS).

Instead of all-gathering full target logits ``[N, V/TP] -> [N, V]`` across TP
ranks before speculative verification, each rank extracts its shard's exact
top-``VP_KC`` candidates per row (ranked value desc, global ID asc) via a
block-max preselection, all-gathers only the ``[N, VP_KC]`` values and global
IDs (``[N, TP * VP_KC]``), and runs bonus sampling and rejection sampling on
the merged candidates.

Optional per-row full-vocabulary fallback (``vp_verify_fb``) handles active
non-greedy rows whose ``top_k`` falls outside ``[1, VP_KC]`` or that fail the
sentinel completeness test, gathering full logits only for up to
``fallback_rows`` rows (any flagged rows beyond ``fallback_rows``, including
tie-flagged rows when ``fallback_rows == 0``, remain on candidate-only sampling
and increment the ``uncovered`` stat). Optional in-graph counter-based uniforms
(``draws``) compute only the uniform entries actually indexed, avoiding eager
full-vocab ``torch.rand`` allocations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)

SAMPLING_EPS = 1e-5
INVALID_TOKEN_ID = -1
VP_KC = 32
# Preselection block: the kc blocks with the largest maxima hold the exact
# top-kc, so a smaller block shrinks the second top-k (kc * block candidates)
# at the price of a longer first one (shard / block maxima); 32 keeps both
# near 1k on a 31,040-wide shard instead of 194 and 5,280 at 160.
VP_BLOCK = 32
_F32_MAX = 3.4028234663852886e38  # torch.finfo(torch.float32).max


def _topk_mask_cutoff(
    logits: torch.Tensor,
    k: torch.Tensor,
    replace_val: float = MASKED_LOGIT_VALUE,
) -> torch.Tensor:
    """Bitwise-identical top-k mask using one descending top-k cutoff instead of
    32-step float32 bisection.

    ``top_k_top_p.topk_mask`` computes per row the smallest finite float32 ``c``
    with fewer than ``k`` values strictly above it. With ``v_k`` the ``k``-th
    largest value (treating NaN as ``-inf``): ``c = v_k`` for finite ``v_k``,
    ``c = -FLT_MAX`` when ``v_k`` is ``-inf`` or ``k > W``, and ``c = +inf``
    when ``v_k`` is ``+inf`` or ``k <= 0``.
    """
    w = logits.shape[-1]
    kk = k.to(torch.int64)
    x = torch.where(torch.isnan(logits), torch.full_like(logits, float("-inf")), logits)
    vals = torch.topk(x, w, dim=-1, largest=True, sorted=True).values
    v = torch.gather(vals, -1, (kk - 1).clamp(min=0, max=w - 1)).to(torch.float32)
    v = torch.clamp(v, min=-_F32_MAX)
    cutoff = torch.where(kk <= 0, torch.full_like(v, float("inf")), v)
    replace_tensor = torch.full_like(logits, replace_val)
    return torch.where(logits >= cutoff, logits, replace_tensor)


def _topp_mask_pairwise(
    logits: torch.Tensor,
    p: torch.Tensor,
    replace_val: float = MASKED_LOGIT_VALUE,
) -> torch.Tensor:
    """``top_k_top_p.topp_mask`` of a short row in one pass instead of a
    33-step float32 bisection (33 dependent reductions).

    The bisection's predicate at any threshold equals its predicate at the
    smallest probability of the row at or above it (same masked row, same
    sum), so its threshold is the largest probability whose mass at or above
    it is not below ``p``. At its ends: a ``p`` above every mass ends on -inf
    (keeps the row), and ``p <= 0`` (or NaN) passes the empty mass above every
    probability (FLT_MAX: keeps nothing; inf here, as probabilities are
    finite). Every mass is the predicate's masked sum.
    """
    p = p.squeeze(-1).unsqueeze(-1)
    probs = torch.softmax(logits, dim=-1)
    zero = torch.zeros_like(probs)
    mass = torch.sum(
        torch.where(
            probs.unsqueeze(-2) >= probs.unsqueeze(-1),
            probs.unsqueeze(-2),
            zero.unsqueeze(-2),
        ),
        dim=-1,
    )
    ok = ~(mass < p)
    threshold = torch.where(ok, probs, torch.full_like(probs, float("-inf"))).amax(
        dim=-1, keepdim=True
    )
    threshold = torch.where(
        ~(torch.zeros_like(p) < p), torch.full_like(threshold, float("inf")), threshold
    )
    return torch.where(
        probs >= threshold, logits, torch.full_like(logits, replace_val)
    )


def _apply_top_k_top_p_cutoff(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """``apply_top_k_top_p`` with the one-pass ``_topk_mask_cutoff`` and
    ``_topp_mask_pairwise`` replacing the bisections of ``topk_mask`` and
    ``topp_mask`` (for the short candidate rows of VPS verify)."""
    should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
    topk_masked = _topk_mask_cutoff(logits, top_k, MASKED_LOGIT_VALUE)
    masked_logits = torch.where(should_apply_topk, topk_masked, logits)

    should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
    topp_masked = _topp_mask_pairwise(masked_logits, top_p, MASKED_LOGIT_VALUE)
    return torch.where(should_apply_topp, topp_masked, masked_logits)


def _desc_keys(x: torch.Tensor, index_bits: int) -> torch.Tensor:
    """Tie-free int32 keys whose descending order matches a stable descending
    sort of bf16 ``x`` along the last dimension (value desc, then position asc).

    Requires ``16 + index_bits <= 31`` and ``x.shape[-1] <= 2**index_bits``.
    """
    n = x.shape[-1]
    assert (
        x.dtype == torch.bfloat16 and n <= (1 << index_bits) and 16 + index_bits <= 31
    )
    b = (x + 0.0).contiguous().view(torch.int16).to(torch.int32)
    v = torch.where(b < 0, b ^ 0x7FFF, b)
    pos = torch.arange(n, device=x.device, dtype=torch.int32)
    return v * (1 << index_bits) + ((1 << index_bits) - 1 - pos)


def _first_kc_desc(x: torch.Tensor, kc: int, index_bits: int) -> torch.Tensor:
    """Indices of stable descending top-``kc`` via tie-free int32 keys."""
    return torch.topk(
        _desc_keys(x, index_bits), kc, dim=-1, largest=True, sorted=True
    ).indices


def local_candidates(
    local_logits: torch.Tensor,
    shard_offset: int,
    kc: int = VP_KC,
    block: int = VP_BLOCK,
    *,
    topk_keys: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract the shard's exact top-``kc`` per row: ``(values, int32 global IDs)``,
    ranked value descending, global ID ascending.

    Block-max preselection selects the ``kc`` blocks with the largest maxima
    (ties broken by lower block index), gathers them in ascending block order,
    and takes the exact top-``kc`` inside the gathered subset.
    """
    rows, vs = local_logits.shape
    if vs % block or vs // block < kc:
        raise ValueError(f"vocab shard {vs} needs >= {kc} whole blocks of {block}")
    num_blocks = vs // block
    blocks = local_logits.reshape(rows, num_blocks, block)
    block_bits = max(1, (num_blocks - 1).bit_length())
    cand_bits = max(1, (kc * block - 1).bit_length())
    use_keys = (
        topk_keys
        and local_logits.dtype == torch.bfloat16
        and 16 + max(block_bits, cand_bits) <= 31
    )
    if use_keys:
        order = _first_kc_desc(blocks.amax(dim=-1), kc, block_bits)
    else:
        order = torch.sort(
            blocks.amax(dim=-1), dim=-1, descending=True, stable=True
        ).indices[:, :kc]
    bid = torch.sort(order, dim=-1).values
    cand = torch.gather(blocks, 1, bid.unsqueeze(-1).expand(-1, -1, block)).reshape(
        rows, kc * block
    )
    if use_keys:
        pos = _first_kc_desc(cand, kc, cand_bits)
    else:
        pos = torch.sort(cand, dim=-1, descending=True, stable=True).indices[:, :kc]
    pos_bid = torch.div(pos, block, rounding_mode="floor")
    if use_keys:
        vals, cand_bid = _take_rows(cand, pos), _take_rows(bid, pos_bid)
    else:
        vals, cand_bid = torch.gather(cand, 1, pos), torch.gather(bid, 1, pos_bid)
    ids = cand_bid * block + pos % block + shard_offset
    return vals, ids.to(torch.int32)


def _take_rows(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``torch.gather(x, 1, index)`` for short rows (any dtype ``_pack_i32``
    takes) as one compare-select-sum over the bits (exact: one term per sum
    is nonzero). A data-dependent gather of a few dozen elements per row costs
    ~5 us on TPU; the [rows, k, cols] select stays small at verify widths."""
    bits, (dtype, _, mode) = _pack_i32(x)
    cols = torch.arange(x.shape[1], device=x.device, dtype=index.dtype)
    hit = index.unsqueeze(-1) == cols
    picked = torch.where(hit, bits.unsqueeze(1), 0).sum(dim=-1, dtype=torch.int32)
    return _unpack_i32(picked, (dtype, tuple(index.shape), mode), index.shape[0])


def merge_candidates(
    vals: torch.Tensor,
    ids: torch.Tensor,
    all_gather: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge ``[N, KC]`` per rank to ``[N, TP * KC]`` across TP ranks."""
    return all_gather(vals), all_gather(ids)


def _argmax_min_id(score: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Argmax over candidates with first-occurrence tie breaking in global ID order."""
    best = score.amax(dim=-1, keepdim=True)
    big = torch.full_like(ids, torch.iinfo(torch.int32).max)
    return torch.where(score == best, ids, big).amin(dim=-1).to(torch.int32)


def _candidate_mask(
    cand: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    topk_cutoff: bool = False,
) -> torch.Tensor:
    """Apply top-k/top-p filtering on the candidate row and mask below cutoff."""
    if topk_cutoff:
        kept = _apply_top_k_top_p_cutoff(cand, top_k, top_p) > MASKED_LOGIT_VALUE
    else:
        kept = apply_top_k_top_p(cand, top_k, top_p) > MASKED_LOGIT_VALUE
    inf = torch.full_like(cand, float("inf"))
    cutoff = torch.where(kept, cand, inf).amin(dim=-1, keepdim=True)
    masked = torch.where(
        cand >= cutoff, cand, torch.full_like(cand, MASKED_LOGIT_VALUE)
    )
    return torch.where(top_k > 0, masked, cand)


def _vp_bonus(
    cv: torch.Tensor,
    ci: torch.Tensor,
    temperatures: torch.Tensor,
    u_c: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    topk_cutoff: bool = False,
) -> torch.Tensor:
    """Bonus-token Gumbel-max sampling on merged candidates."""
    is_greedy = temperatures <= SAMPLING_EPS
    safe_temperatures = torch.where(temperatures == 0.0, 1.0, temperatures)
    masked_logits = _candidate_mask(
        cv / safe_temperatures, top_k, top_p, topk_cutoff=topk_cutoff
    )
    u_clamped = torch.clamp(
        u_c, min=torch.finfo(u_c.dtype).tiny, max=1.0 - torch.finfo(u_c.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, cv, noisy_logits)
    return _argmax_min_id(final_logits, ci)


def _vp_reject(
    draft_token_ids: torch.Tensor,
    cv: torch.Tensor,
    ci: torch.Tensor,
    num_draft_tokens: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u_c: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    row_override: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    topk_cutoff: bool = False,
) -> torch.Tensor:
    """Rejection sampling on merged candidates with optional per-row override."""
    total_tokens = draft_token_ids.shape[0]
    batch_size = num_draft_tokens.shape[0]
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    is_greedy = temperatures.squeeze(-1) == 0
    target_logits_argmax = _argmax_min_id(cv, ci)

    scaled_logits = cv.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    masked_logits = _candidate_mask(
        scaled_logits, top_k, top_p, topk_cutoff=topk_cutoff
    )
    target_probs = torch.softmax(masked_logits, dim=-1)
    draft_hit = ci.to(torch.int64) == safe_draft_token_ids.unsqueeze(-1)
    target_token_probs = torch.where(draft_hit, target_probs, 0.0).sum(dim=-1)
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            is_greedy,
            draft_token_ids == target_logits_argmax,
            accept_u < target_token_probs,
        )
    accepted = accepted & valid_draft_token_ids

    draft_token_mask = draft_hit & valid_draft_token_ids.unsqueeze(-1)
    recovered_dist = torch.where(
        draft_token_mask,
        torch.tensor(0.0, dtype=target_probs.dtype, device=device),
        target_probs,
    )
    recover_u = torch.clamp(
        recover_u_c,
        min=torch.finfo(target_probs.dtype).tiny,
        max=1.0 - torch.finfo(target_probs.dtype).eps,
    )
    exp_noise = -torch.log(recover_u)
    recovered_token_ids = _argmax_min_id(
        recovered_dist / (exp_noise + torch.finfo(target_probs.dtype).tiny), ci
    )
    has_recovery_mass = torch.any(recovered_dist > 0, dim=-1)
    recovered_token_ids = torch.where(
        is_greedy | ~has_recovery_mass, target_logits_argmax, recovered_token_ids
    )
    if row_override is not None:
        use_row, accepted_full, recovered_full = row_override
        accepted = torch.where(use_row, accepted_full, accepted)
        recovered_token_ids = torch.where(use_row, recovered_full, recovered_token_ids)

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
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


_CounterDraws = tuple[
    torch.Tensor, int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
]


def _counter_draws(
    draws: _CounterDraws,
    bonus_ci: torch.Tensor,
    target_ci: torch.Tensor,
    draft_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(bonus_u_c, accept_u, recover_u_c)`` in-graph at candidate IDs."""
    counter, vocab, at = draws
    nb, nt, na = bonus_ci.shape[0], target_ci.shape[0], draft_token_ids.numel()
    if (nb + nt) * vocab + na >= (1 << 31):
        raise ValueError(
            f"VPS in-graph RNG: ({nb} + {nt}) x {vocab} + {na} draw elements, "
            "exceeds int32 range"
        )
    dev = bonus_ci.device
    rb = torch.arange(nb, dtype=torch.int32, device=dev).unsqueeze(-1) * vocab
    rt = torch.arange(nt, dtype=torch.int32, device=dev).unsqueeze(-1) * vocab
    bonus_u_c = at(counter, rb + bonus_ci.to(torch.int32))
    accept_u = at(
        counter, nb * vocab + torch.arange(na, dtype=torch.int32, device=dev)
    ).view(draft_token_ids.shape)
    recover_u_c = at(counter, (nb * vocab + na) + rt + target_ci.to(torch.int32))
    return bonus_u_c, accept_u, recover_u_c


def _counter_rows(
    draws: _CounterDraws,
    base: int,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Compute whole-vocabulary uniform rows ``[F, V]`` starting at ``base``."""
    counter, vocab, at = draws
    col = torch.arange(vocab, dtype=torch.int32, device=rows.device)
    return at(counter, base + rows.to(torch.int32).unsqueeze(-1) * vocab + col)


def vp_verify(
    cand_vals: torch.Tensor,
    cand_ids: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor | None,
    accept_u: torch.Tensor | None,
    recover_u: torch.Tensor | None,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    num_reqs: torch.Tensor | None = None,
    draws: Any = None,
    *,
    topk_cutoff: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run speculative verification on merged ``[N, TP * KC]`` candidates."""
    bonus_c = torch.index_select(cand_vals, 0, bonus_logits_indices)
    bonus_ci = torch.index_select(cand_ids, 0, bonus_logits_indices)
    target_c = torch.index_select(cand_vals, 0, target_logits_indices)
    target_ci = torch.index_select(cand_ids, 0, target_logits_indices)
    if draws is None:
        assert bonus_u is not None and accept_u is not None and recover_u is not None
        bonus_u_c = torch.gather(bonus_u, 1, bonus_ci.to(torch.int64))
        recover_u_c = torch.gather(recover_u, 1, target_ci.to(torch.int64))
        accept_draw = accept_u
    else:
        bonus_u_c, accept_draw, recover_u_c = _counter_draws(
            draws, bonus_ci, target_ci, draft_token_ids
        )
    bonus_token_ids = _vp_bonus(
        bonus_c,
        bonus_ci,
        temperatures,
        bonus_u_c,
        top_k,
        top_p,
        topk_cutoff=topk_cutoff,
    )
    next_tokens = _vp_reject(
        draft_token_ids,
        target_c,
        target_ci,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temperatures[segment_ids],
        top_k[segment_ids],
        top_p[segment_ids],
        accept_draw,
        recover_u_c,
        synthetic_conditional_rates,
        synthetic_mode,
        topk_cutoff=topk_cutoff,
    )
    if num_reqs is None:
        return next_tokens
    num_valid = (next_tokens != INVALID_TOKEN_ID).sum(dim=1)
    valid = torch.arange(next_tokens.shape[0], device=next_tokens.device) < num_reqs
    row_offsets = torch.where(valid, (num_valid - 1).clamp(min=0), 0)
    return next_tokens, row_offsets


def vp_verify_from_local(
    local_logits: torch.Tensor,
    shard_offset: int,
    all_gather: Callable[[torch.Tensor], torch.Tensor],
    *args: Any,
    kc: int = VP_KC,
    block: int = VP_BLOCK,
    topk_keys: bool = False,
    topk_cutoff: bool = False,
    **kwargs: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run local candidate selection, candidate all-gather, and ``vp_verify``."""
    vals, ids = local_candidates(
        local_logits, shard_offset, kc, block, topk_keys=topk_keys
    )
    cv, ci = merge_candidates(vals, ids, all_gather)
    return vp_verify(cv, ci, *args, topk_cutoff=topk_cutoff, **kwargs)


def local_candidates_ext(
    local_logits: torch.Tensor,
    shard_offset: int,
    kc: int = VP_KC,
    block: int = VP_BLOCK,
    *,
    topk_keys: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``local_candidates`` plus each shard's ``(kc + 1)``-th largest sentinel value."""
    vals, ids = local_candidates(
        local_logits, shard_offset, kc + 1, block, topk_keys=topk_keys
    )
    return vals[:, :kc], ids[:, :kc], vals[:, kc:]


def _scaled_bonus(x: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    return x / torch.where(temperatures == 0.0, 1.0, temperatures)


def _scaled_target(x: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32) / (temperatures.to(torch.float32) + TEMPERATURE_EPS)


def _need_full(
    scaled_c: torch.Tensor,
    scaled_s: torch.Tensor,
    greedy: torch.Tensor,
    top_k: torch.Tensor,
    active: torch.Tensor,
    kc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Classify rows needing full-vocab fallback into ``(range_rows, tie_rows)``."""
    k = top_k.squeeze(-1)
    m = scaled_s.amax(dim=-1, keepdim=True)
    complete = (scaled_c > m).sum(dim=-1) >= k
    in_range = (k >= 1) & (k <= kc)
    live = active & ~greedy
    return live & ~in_range, live & in_range & ~complete


def _full_bonus(
    rows: torch.Tensor,
    temperatures: torch.Tensor,
    u: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Full-vocabulary bonus sampling for fallback rows."""
    is_greedy = temperatures <= SAMPLING_EPS
    masked_logits = apply_top_k_top_p(_scaled_bonus(rows, temperatures), top_k, top_p)
    u_clamped = torch.clamp(
        u, min=torch.finfo(u.dtype).tiny, max=1.0 - torch.finfo(u.dtype).eps
    )
    gumbel_noise = -torch.log(-torch.log(u_clamped))
    noisy_logits = masked_logits + gumbel_noise
    final_logits = torch.where(is_greedy, rows, noisy_logits)
    return torch.argmax(final_logits, dim=-1).to(torch.int32)


def _full_target(
    rows: torch.Tensor,
    draft_token_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-vocabulary accept decision and recovery token for fallback rows."""
    vocab_size = rows.shape[-1]
    drafts = draft_token_ids.to(torch.int64)
    valid = drafts >= 0
    safe = drafts.clamp(min=0)
    greedy = temperatures.squeeze(-1) == 0
    argmax_t = torch.argmax(rows, dim=-1).to(torch.int32)
    masked_logits = apply_top_k_top_p(_scaled_target(rows, temperatures), top_k, top_p)
    probs = torch.softmax(masked_logits, dim=-1)
    p_draft = probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    if synthetic_mode:
        assert conditional_rates is not None
        acc = accept_u < conditional_rates
    else:
        acc = torch.where(greedy, drafts == argmax_t, accept_u < p_draft)
    acc = acc & valid
    hit = torch.nn.functional.one_hot(safe, num_classes=vocab_size).to(
        torch.bool
    ) & valid.unsqueeze(-1)
    dist = torch.where(
        hit, torch.tensor(0.0, dtype=probs.dtype, device=rows.device), probs
    )
    ru = torch.clamp(
        recover_u,
        min=torch.finfo(probs.dtype).tiny,
        max=1.0 - torch.finfo(probs.dtype).eps,
    )
    noise = -torch.log(ru)
    rec = torch.argmax(dist / (noise + torch.finfo(probs.dtype).tiny), dim=-1).to(
        torch.int32
    )
    mass = torch.any(dist > 0, dim=-1)
    return acc, torch.where(greedy | ~mass, argmax_t, rec)


# VLLM_TPU_HXS_VERIFY_FUSE: `vp_verify_fb`'s glue in fewer gathers, every value
# bit for bit. The three candidate all-gathers (values, ids, sentinels) become
# one all-gather of them packed as int32 columns, the six candidate-row
# index_selects become one index_select of
# the three tensors packed as int32 columns (a row gather copies bits), the
# per-row parameter gathers become one packed gather per index vector, and the
# flag arithmetic runs in int32 (row counts, slots and draft lengths < 2**31).
def _pack_i32(t: torch.Tensor) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """``t`` as int32 ``[rows, cols]`` holding its bits, and how to restore it."""
    shape = t.shape
    t2 = t.reshape(shape[0], -1)
    if t.dtype in (torch.int32, torch.float32):
        return t2.view(torch.int32), (t.dtype, shape, "view32")
    if t.dtype in (torch.bfloat16, torch.float16, torch.int16):
        return t2.view(torch.int16).to(torch.int32), (t.dtype, shape, "view16")
    if t.dtype in (torch.int64, torch.uint8, torch.int8, torch.bool):
        # Lengths, top-k values and flags: exact in int32.
        return t2.to(torch.int32), (t.dtype, shape, "cast")
    raise TypeError(f"VLLM_TPU_HXS_VERIFY_FUSE: cannot pack {t.dtype}")


def _unpack_i32(p: torch.Tensor, how: tuple[Any, ...], rows: int) -> torch.Tensor:
    dtype, shape, mode = how
    out_shape = (rows, *shape[1:])
    if mode == "view32":
        return p.contiguous().view(dtype).reshape(out_shape)
    if mode == "view16":
        return p.to(torch.int16).view(dtype).reshape(out_shape)
    return p.to(dtype).reshape(out_shape)


def _gather_packed(
    index: torch.Tensor, tensors: tuple[torch.Tensor, ...], select: bool
) -> list[torch.Tensor]:
    """``[t[index] for t in tensors]`` (``torch.index_select(t, 0, index)``
    with ``select``) from one gather of the packed rows."""
    packs = [_pack_i32(t) for t in tensors]
    packed = torch.cat([p for p, _ in packs], dim=1)
    g = torch.index_select(packed, 0, index) if select else packed[index]
    out, lo = [], 0
    for p, how in packs:
        w = p.shape[1]
        out.append(_unpack_i32(g[:, lo : lo + w], how, g.shape[0]))
        lo += w
    return out


def _all_gather_packed(
    tensors: tuple[torch.Tensor, ...],
    all_gather: Callable[[torch.Tensor], torch.Tensor],
) -> list[torch.Tensor]:
    """``[all_gather(t) for t in tensors]`` (concatenation along the last
    dimension, rank-major) from one all-gather of the packed ``[rows, cols]``
    tensors: one collective's latency instead of one per tensor."""
    packs = [_pack_i32(t) for t in tensors]
    packed = torch.cat([p for p, _ in packs], dim=1)
    rows, width = packed.shape
    g = all_gather(packed)
    g = g.reshape(rows, g.shape[-1] // width, width)
    out, lo = [], 0
    for p, (dtype, shape, mode) in packs:
        w = p.shape[1]
        part = g[:, :, lo : lo + w].reshape(rows, -1)
        out.append(_unpack_i32(part, (dtype, (rows, part.shape[1]), mode), rows))
        lo += w
    return out


def _packed_rows(
    cands: tuple[torch.Tensor, ...],
    bonus_idx: torch.Tensor,
    target_idx: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """The bonus and target rows of ``cands`` from one index_select."""
    nb = bonus_idx.shape[0]
    idx = torch.cat([bonus_idx, target_idx.to(bonus_idx.dtype)])
    rows = _gather_packed(idx, cands, select=True)
    return tuple(r[:nb] for r in rows), tuple(r[nb:] for r in rows)


def _packed_take(index: torch.Tensor, *tensors: torch.Tensor) -> tuple[Any, ...]:
    """``tuple(t[index] for t in tensors)`` from one packed gather."""
    return tuple(_gather_packed(index, tensors, select=False))


def _flags_i32(
    num_active: torch.Tensor,
    num_bonus: int,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    draft_lengths: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """`vp_verify_fb`'s flag block in int32 with one packed gather at seg_c."""
    na = num_active.reshape(()).to(torch.int32)
    active_b = torch.arange(num_bonus, device=device, dtype=torch.int32) < na
    seg = segment_ids.to(torch.int32)
    seg_ok = (seg >= 0) & (seg < num_bonus)
    seg_c = seg.clamp(min=0, max=num_bonus - 1)
    temps_t, top_k_t, top_p_t, dl_t = _packed_take(
        seg_c, temperatures, top_k, top_p, draft_lengths.to(torch.int32)
    )
    active_t = seg_ok & (seg_c < na) & (group_indices.to(torch.int32) < dl_t)
    return na.to(torch.int64), active_b, seg_c, active_t, temps_t, top_k_t, top_p_t


def accept_stats_i32(
    out: torch.Tensor,
    num_active: torch.Tensor,
    draft_lengths: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    """``[accepted drafts, drafted tokens, spec rows]`` over the active rows
    with int32 sums (each at most ``rows * (K + 1) < 2**31``)."""
    active = torch.arange(rows, device=out.device, dtype=torch.int32) < (
        num_active.reshape(()).to(torch.int32)
    )
    emitted = (out != INVALID_TOKEN_ID).sum(dim=1, dtype=torch.int32)
    dl = draft_lengths[:rows].to(torch.int32)
    spec = active & (dl > 0)
    return torch.stack(
        [
            torch.where(spec, (emitted - 1).clamp(min=0), 0).sum(dtype=torch.int32),
            torch.where(active, dl, 0).sum(dtype=torch.int32),
            spec.sum(dtype=torch.int32),
        ]
    )


def vp_verify_fb(
    local_logits: torch.Tensor,
    shard_offset: int,
    all_gather: Callable[[torch.Tensor], torch.Tensor],
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor | None,
    accept_u: torch.Tensor | None,
    recover_u: torch.Tensor | None,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    max_draft_tokens: int,
    synthetic_mode: bool,
    num_active: torch.Tensor,
    fallback_rows: int = 0,
    cand_draws: bool = False,
    fb_u: torch.Tensor | None = None,
    kc: int = VP_KC,
    block: int = VP_BLOCK,
    draws: Any = None,
    *,
    topk_keys: bool = False,
    topk_cutoff: bool = False,
    verify_fuse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VPS verify with per-row full-vocabulary fallback and optional candidate or
    in-graph counter draws.

    ``verify_fuse`` (VLLM_TPU_HXS_VERIFY_FUSE) packs the glue gathers; the
    result is the same bit for bit.

    Returns ``(next_tokens [B, K + 1] int32, stats [3] int32)`` where ``stats``
    is ``[flagged_rows, covered_rows, uncovered_rows]``.
    """
    vals, ids, sent = local_candidates_ext(
        local_logits, shard_offset, kc, block, topk_keys=topk_keys
    )
    if verify_fuse:
        cv, ci, cs = _all_gather_packed((vals, ids, sent), all_gather)
    else:
        cv, ci = merge_candidates(vals, ids, all_gather)
        cs = all_gather(sent)
    num_bonus = bonus_logits_indices.shape[0]
    num_target = target_logits_indices.shape[0]
    device = local_logits.device

    if verify_fuse:
        (bonus_c, bonus_ci, bonus_s), (target_c, target_ci, target_s) = _packed_rows(
            (cv, ci, cs), bonus_logits_indices, target_logits_indices
        )
    else:
        bonus_c = torch.index_select(cv, 0, bonus_logits_indices)
        bonus_ci = torch.index_select(ci, 0, bonus_logits_indices)
        bonus_s = torch.index_select(cs, 0, bonus_logits_indices)
        target_c = torch.index_select(cv, 0, target_logits_indices)
        target_ci = torch.index_select(ci, 0, target_logits_indices)
        target_s = torch.index_select(cs, 0, target_logits_indices)
    if draws is not None:
        bonus_u_c, accept_draw, recover_u_c = _counter_draws(
            draws, bonus_ci, target_ci, draft_token_ids
        )
    elif cand_draws:
        assert bonus_u is not None and accept_u is not None and recover_u is not None
        bonus_u_c, accept_draw, recover_u_c = bonus_u, accept_u, recover_u
    else:
        assert bonus_u is not None and accept_u is not None and recover_u is not None
        bonus_u_c = torch.gather(bonus_u, 1, bonus_ci.long())
        accept_draw = accept_u
        recover_u_c = torch.gather(recover_u, 1, target_ci.long())

    if verify_fuse:
        num_active, active_b, seg_c, active_t, temps_t, top_k_t, top_p_t = _flags_i32(
            num_active,
            num_bonus,
            segment_ids,
            group_indices,
            draft_lengths,
            temperatures,
            top_k,
            top_p,
            device,
        )
    else:
        num_active = num_active.reshape(()).to(torch.int64)
        active_b = torch.arange(num_bonus, device=device) < num_active
        seg64 = segment_ids.to(torch.int64)
        seg_ok = (seg64 >= 0) & (seg64 < num_bonus)
        seg_c = seg64.clamp(min=0, max=num_bonus - 1)
        active_t = (
            seg_ok
            & (seg_c < num_active)
            & (group_indices.to(torch.int64) < draft_lengths.to(torch.int64)[seg_c])
        )
        temps_t, top_k_t, top_p_t = temperatures[seg_c], top_k[seg_c], top_p[seg_c]
    range_b, tie_b = _need_full(
        _scaled_bonus(bonus_c, temperatures),
        _scaled_bonus(bonus_s, temperatures),
        (temperatures <= SAMPLING_EPS).squeeze(-1),
        top_k,
        active_b,
        kc,
    )
    range_t, tie_t = _need_full(
        _scaled_target(target_c, temps_t),
        _scaled_target(target_s, temps_t),
        temps_t.squeeze(-1) == 0,
        top_k_t,
        active_t,
        kc,
    )
    flag = torch.cat([range_b | tie_b, range_t | tie_t])
    first = torch.cat([range_b, range_t])
    num_flagged = flag.sum().to(torch.int32)

    bonus_token_ids = _vp_bonus(
        bonus_c,
        bonus_ci,
        temperatures,
        bonus_u_c,
        top_k,
        top_p,
        topk_cutoff=topk_cutoff,
    )
    row_override = None
    if fallback_rows > 0:
        prio = torch.where(first, 0, torch.where(flag, 1, 2)).to(torch.int32)
        order = torch.sort(prio, dim=-1, stable=True).indices[:fallback_rows]
        used = torch.index_select(flag, 0, order)
        is_b = order < num_bonus
        b_idx = order.clamp(max=num_bonus - 1)
        t_idx = (order - num_bonus).clamp(min=0, max=max(num_target - 1, 0))
        lrow = torch.where(
            is_b, bonus_logits_indices[b_idx], target_logits_indices[t_idx]
        )
        rows = all_gather(torch.index_select(local_logits, 0, lrow))
        isb = is_b.unsqueeze(-1)
        t_f = torch.where(isb, temperatures[b_idx], temps_t[t_idx])
        k_f = torch.where(isb, top_k[b_idx], top_k_t[t_idx])
        p_f = torch.where(isb, top_p[b_idx], top_p_t[t_idx])
        if draws is not None:
            na = draft_token_ids.numel()
            u_b = _counter_rows(draws, 0, b_idx)
            u_t = _counter_rows(draws, num_bonus * draws[1] + na, t_idx)
        elif cand_draws:
            assert fb_u is not None and fb_u.shape[0] == fallback_rows
            fb_u_used = fb_u[: order.shape[0]]
            u_b, u_t = fb_u_used, fb_u_used
        else:
            assert bonus_u is not None and recover_u is not None
            u_b, u_t = bonus_u[b_idx], recover_u[t_idx]
        full_b = _full_bonus(rows, t_f, u_b, k_f, p_f)
        rates_f = None
        if synthetic_mode:
            assert synthetic_conditional_rates is not None
            rates_f = synthetic_conditional_rates[group_indices.to(torch.int64)[t_idx]]
        acc_f, rec_f = _full_target(
            rows,
            draft_token_ids[t_idx],
            t_f,
            k_f,
            p_f,
            accept_draw[t_idx],
            u_t,
            rates_f,
            synthetic_mode,
        )
        use_b = used & is_b
        use_t = used & ~is_b
        sink_b = torch.where(use_b, b_idx, num_bonus)
        sink_t = torch.where(use_t, t_idx, num_target)
        bonus_ext = torch.cat([bonus_token_ids, bonus_token_ids[:1]])
        bonus_ext[sink_b] = torch.where(use_b, full_b, bonus_ext[sink_b])
        bonus_token_ids = bonus_ext[:num_bonus]
        flag_t = torch.zeros(num_target + 1, dtype=torch.bool, device=device)
        acc_t = torch.zeros(num_target + 1, dtype=torch.bool, device=device)
        rec_t = torch.zeros(num_target + 1, dtype=torch.int32, device=device)
        flag_t[sink_t] = use_t
        acc_t[sink_t] = acc_f
        rec_t[sink_t] = rec_f
        row_override = (flag_t[:num_target], acc_t[:num_target], rec_t[:num_target])
        num_covered = used.sum().to(torch.int32)
    else:
        num_covered = torch.zeros((), dtype=torch.int32, device=device)

    if verify_fuse:
        temps_s, top_k_s, top_p_s = _packed_take(
            segment_ids, temperatures, top_k, top_p
        )
    else:
        temps_s = temperatures[segment_ids]
        top_k_s = top_k[segment_ids]
        top_p_s = top_p[segment_ids]
    next_tokens = _vp_reject(
        draft_token_ids,
        target_c,
        target_ci,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temps_s,
        top_k_s,
        top_p_s,
        accept_draw,
        recover_u_c,
        synthetic_conditional_rates,
        synthetic_mode,
        row_override=row_override,
        topk_cutoff=topk_cutoff,
    )
    stats = torch.stack([num_flagged, num_covered, num_flagged - num_covered])
    return next_tokens, stats
