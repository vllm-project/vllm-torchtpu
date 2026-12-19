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

See ``docs/developers_guide/vocab_parallel_spec_verify.md`` for design details.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.layers.adapter.sample.counter_uniform import vps_rng_layout
from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    _extract_candidates,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
    _assemble_selected_tokens,
    _rejection_accept_and_recover,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    SAMPLING_EPS,
    apply_top_k_top_p,
    gumbel_noise_from_uniform,
    topp_mask,
)

VP_KC = 32
VP_BLOCK = 160
_F32_MAX = 3.4028234663852886e38  # torch.finfo(torch.float32).max

CounterDraws = tuple[
    torch.Tensor, int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
]


def _topk_mask_cutoff(
    logits: torch.Tensor,
    k: torch.Tensor,
    replace_val: float = MASKED_LOGIT_VALUE,
) -> torch.Tensor:
    """Bitwise-identical top-k mask using a single descending top-k cutoff."""
    w = logits.shape[-1]
    kk = k.to(torch.int64)
    x = torch.where(torch.isnan(logits), torch.full_like(logits, float("-inf")), logits)
    vals = torch.topk(x, w, dim=-1, largest=True, sorted=True).values
    v = torch.gather(vals, -1, (kk - 1).clamp(min=0, max=w - 1)).to(torch.float32)
    v = torch.clamp(v, min=-_F32_MAX)
    cutoff = torch.where(kk <= 0, torch.full_like(v, float("inf")), v)
    replace_tensor = torch.full_like(logits, replace_val)
    return torch.where(logits >= cutoff, logits, replace_tensor)


def _apply_top_k_top_p_cutoff(
    logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Apply top-k (via ``_topk_mask_cutoff``) and top-p masking."""
    should_apply_topk = (top_k > 0).expand(-1, logits.shape[-1])
    topk_masked = _topk_mask_cutoff(logits, top_k, MASKED_LOGIT_VALUE)
    masked_logits = torch.where(should_apply_topk, topk_masked, logits)

    should_apply_topp = (top_p < 1.0).expand(-1, masked_logits.shape[-1])
    topp_masked = topp_mask(masked_logits, top_p, MASKED_LOGIT_VALUE)
    return torch.where(should_apply_topp, topp_masked, masked_logits)


def _argmax_min_id(score: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Argmax over candidates with first-occurrence tie breaking in global ID order."""
    best = score.amax(dim=-1, keepdim=True)
    big = torch.full_like(ids, torch.iinfo(torch.int32).max)
    return torch.where(score == best, ids, big).amin(dim=-1).to(torch.int32)


def _scaled_bonus(x: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    return x / torch.where(temperatures == 0.0, 1.0, temperatures)


def _scaled_target(x: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32) / (temperatures.to(torch.float32) + TEMPERATURE_EPS)


def _vp_bonus(
    cv: torch.Tensor,
    ci: torch.Tensor,
    temperatures: torch.Tensor,
    u_c: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
) -> torch.Tensor:
    """Bonus-token Gumbel-max sampling on merged candidates."""
    is_greedy = temperatures <= SAMPLING_EPS
    masked_logits = _apply_top_k_top_p_cutoff(
        _scaled_bonus(cv, temperatures), top_k, top_p
    )
    noisy_logits = masked_logits + gumbel_noise_from_uniform(u_c)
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
) -> torch.Tensor:
    """Rejection sampling on merged candidates with optional per-row override."""
    device = draft_token_ids.device

    draft_token_ids = draft_token_ids.to(torch.int64)
    valid_draft_token_ids = draft_token_ids >= 0
    safe_draft_token_ids = draft_token_ids.clamp(min=0)
    is_greedy = temperatures.squeeze(-1) == 0
    target_logits_argmax = _argmax_min_id(cv, ci)

    masked_logits = _apply_top_k_top_p_cutoff(
        _scaled_target(cv, temperatures), top_k, top_p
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

    return _assemble_selected_tokens(
        accepted=accepted,
        recovered_token_ids=recovered_token_ids,
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft_tokens,
    )


def _counter_draws(
    draws: CounterDraws,
    bonus_ci: torch.Tensor,
    target_ci: torch.Tensor,
    draft_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(bonus_u_c, accept_u, recover_u_c)`` in-graph at candidate IDs."""
    counter, vocab, at = draws
    nb, nt, na = bonus_ci.shape[0], target_ci.shape[0], draft_token_ids.numel()
    accept_base, recover_base, _ = vps_rng_layout(nb, na, nt, vocab)
    dev = bonus_ci.device
    rb = torch.arange(nb, dtype=torch.int32, device=dev).unsqueeze(-1) * vocab
    rt = torch.arange(nt, dtype=torch.int32, device=dev).unsqueeze(-1) * vocab
    bonus_u_c = at(counter, rb + bonus_ci.to(torch.int32))
    accept_u = at(
        counter, accept_base + torch.arange(na, dtype=torch.int32, device=dev)
    ).view(draft_token_ids.shape)
    recover_u_c = at(counter, recover_base + rt + target_ci.to(torch.int32))
    return bonus_u_c, accept_u, recover_u_c


def _counter_rows(
    draws: CounterDraws,
    base: int,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Compute whole-vocabulary uniform rows ``[F, V]`` starting at ``base``."""
    counter, vocab, at = draws
    col = torch.arange(vocab, dtype=torch.int32, device=rows.device)
    return at(counter, base + rows.to(torch.int32).unsqueeze(-1) * vocab + col)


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
    noisy_logits = masked_logits + gumbel_noise_from_uniform(u)
    final_logits = torch.where(is_greedy, rows, noisy_logits)
    return torch.argmax(final_logits, dim=-1).to(torch.int32)


def _pack_i32(t: torch.Tensor) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """Bit-pack ``t`` as int32 ``[rows, cols]`` along with restore metadata."""
    shape = t.shape
    t2 = t.reshape(shape[0], -1)
    if t.dtype in (torch.int32, torch.float32):
        return t2.view(torch.int32), (t.dtype, shape, "view32")
    if t.dtype in (torch.bfloat16, torch.float16, torch.int16):
        return t2.view(torch.int16).to(torch.int32), (t.dtype, shape, "view16")
    if t.dtype in (torch.int64, torch.uint8, torch.int8, torch.bool):
        return t2.to(torch.int32), (t.dtype, shape, "cast")
    raise TypeError(f"vp_sampler: cannot pack {t.dtype}")


def _unpack_i32(
    p: torch.Tensor,
    how: tuple[Any, ...],
    rows: int,
    *,
    infer_cols: bool = False,
) -> torch.Tensor:
    dtype, shape, mode = how
    out_shape = (rows, -1) if infer_cols else (rows, *shape[1:])
    if mode == "view32":
        return p.contiguous().view(dtype).reshape(out_shape)
    if mode == "view16":
        return p.to(torch.int16).view(dtype).reshape(out_shape)
    return p.to(dtype).reshape(out_shape)


def _gather_packed(
    index: torch.Tensor, tensors: tuple[torch.Tensor, ...], select: bool
) -> list[torch.Tensor]:
    """Gather ``tensors`` at ``index`` using a single packed int32 gather."""
    packs = [_pack_i32(t) for t in tensors]
    packed = torch.cat([p for p, _ in packs], dim=1)
    g = torch.index_select(packed, 0, index) if select else packed[index]
    out, lo = [], 0
    for p, how in packs:
        w = p.shape[1]
        out.append(_unpack_i32(g[:, lo : lo + w], how, g.shape[0]))
        lo += w
    return out


def _packed_rows(
    cands: tuple[torch.Tensor, ...],
    bonus_idx: torch.Tensor,
    target_idx: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Select bonus and target rows of ``cands`` in one packed index_select."""
    nb = bonus_idx.shape[0]
    idx = torch.cat([bonus_idx, target_idx.to(bonus_idx.dtype)])
    rows = _gather_packed(idx, cands, select=True)
    return tuple(r[:nb] for r in rows), tuple(r[nb:] for r in rows)


def _packed_take(index: torch.Tensor, *tensors: torch.Tensor) -> tuple[Any, ...]:
    """Index ``tensors`` by ``index`` in one packed gather."""
    return tuple(_gather_packed(index, tensors, select=False))


def _merge_candidates_packed(
    vals: torch.Tensor,
    ids: torch.Tensor,
    sent: torch.Tensor,
    all_gather: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-gather ``(vals, ids, sent)`` across TP in a single int32 payload."""
    rows, kc = vals.shape
    vals_p, vals_how = _pack_i32(vals)
    sent_p, sent_how = _pack_i32(sent)
    width = 2 * kc + 1
    packed = torch.cat([vals_p, ids, sent_p], dim=1)
    gathered = all_gather(packed).reshape(rows, -1, width)
    cv = _unpack_i32(
        gathered[:, :, :kc].reshape(rows, -1), vals_how, rows, infer_cols=True
    )
    ci = gathered[:, :, kc : 2 * kc].reshape(rows, -1)
    cs = _unpack_i32(
        gathered[:, :, 2 * kc :].reshape(rows, -1), sent_how, rows, infer_cols=True
    )
    return cv, ci, cs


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
    """Compute active masks and per-target sampling params in int32."""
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
    """Return int32 ``[accepted_drafts, drafted_tokens, spec_rows]`` for active rows."""
    active = torch.arange(rows, device=out.device, dtype=torch.int32) < (
        num_active.reshape(()).to(torch.int32)
    )
    emitted = (out != PLACEHOLDER_TOKEN_ID).sum(dim=1, dtype=torch.int32)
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
    draws: CounterDraws | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run vocab-parallel speculative verification with optional full-vocab fallback.

    Returns ``(next_tokens [B, K + 1] int32, stats [3] int32)`` where ``stats``
    is ``[flagged_rows, covered_rows, uncovered_rows]``.
    """
    vals, ids, sent = _extract_candidates(
        local_logits,
        shard_offset,
        num_candidates=kc,
        block_size=block,
        return_sentinel=True,
        stable=True,
    )
    cv, ci, cs = _merge_candidates_packed(vals, ids, sent, all_gather)
    num_bonus = bonus_logits_indices.shape[0]
    num_target = target_logits_indices.shape[0]
    device = local_logits.device

    (bonus_c, bonus_ci, bonus_s), (target_c, target_ci, target_s) = _packed_rows(
        (cv, ci, cs), bonus_logits_indices, target_logits_indices
    )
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
        bonus_c, bonus_ci, temperatures, bonus_u_c, top_k, top_p
    )
    row_override = None
    if fallback_rows > 0:
        prio = torch.where(first, 0, torch.where(flag, 1, 2)).to(torch.int32)
        order = torch.sort(prio, dim=-1, stable=True).indices[:fallback_rows]
        used = torch.index_select(flag, 0, order)
        is_b = order < num_bonus
        b_idx = order.clamp(max=num_bonus - 1)
        if num_target > 0:
            t_idx = (order - num_bonus).clamp(min=0, max=num_target - 1)
            lrow = torch.where(
                is_b, bonus_logits_indices[b_idx], target_logits_indices[t_idx]
            )
            isb = is_b.unsqueeze(-1)
            t_f = torch.where(isb, temperatures[b_idx], temps_t[t_idx])
            k_f = torch.where(isb, top_k[b_idx], top_k_t[t_idx])
            p_f = torch.where(isb, top_p[b_idx], top_p_t[t_idx])
        else:
            t_idx = None
            lrow = bonus_logits_indices[b_idx]
            t_f = temperatures[b_idx]
            k_f = top_k[b_idx]
            p_f = top_p[b_idx]
        rows = all_gather(torch.index_select(local_logits, 0, lrow))
        if draws is not None:
            na = draft_token_ids.numel()
            _, recover_base, _ = vps_rng_layout(num_bonus, na, num_target, draws[1])
            u_b = _counter_rows(draws, 0, b_idx)
            u_t = (
                _counter_rows(draws, recover_base, t_idx) if t_idx is not None else None
            )
        elif cand_draws:
            assert fb_u is not None and fb_u.shape[0] == fallback_rows
            fb_u_used = fb_u[: order.shape[0]]
            u_b = fb_u_used
            u_t = fb_u_used if t_idx is not None else None
        else:
            assert bonus_u is not None
            u_b = bonus_u[b_idx]
            if t_idx is not None:
                assert recover_u is not None
                u_t = recover_u[t_idx]
            else:
                u_t = None
        full_b = _full_bonus(rows, t_f, u_b, k_f, p_f)
        use_b = used & is_b
        sink_b = torch.where(use_b, b_idx, num_bonus)
        bonus_ext = torch.cat([bonus_token_ids, bonus_token_ids[:1]])
        bonus_ext[sink_b] = torch.where(use_b, full_b, bonus_ext[sink_b])
        bonus_token_ids = bonus_ext[:num_bonus]
        if t_idx is not None:
            assert u_t is not None
            acc_f, rec_f = _rejection_accept_and_recover(
                draft_token_ids=draft_token_ids[t_idx],
                target_logits=rows,
                group_indices=group_indices[t_idx],
                temperatures=t_f,
                top_k=k_f,
                top_p=p_f,
                accept_u=accept_draw[t_idx],
                recover_u=u_t,
                synthetic_conditional_rates=synthetic_conditional_rates,
                synthetic_mode=synthetic_mode,
            )
            use_t = used & ~is_b
            sink_t = torch.where(use_t, t_idx, num_target)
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

    next_tokens = _vp_reject(
        draft_token_ids,
        target_c,
        target_ci,
        draft_lengths,
        bonus_token_ids,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temps_t,
        top_k_t,
        top_p_t,
        accept_draw,
        recover_u_c,
        synthetic_conditional_rates,
        synthetic_mode,
        row_override=row_override,
    )
    stats = torch.stack([num_flagged, num_covered, num_flagged - num_covered])
    return next_tokens, stats
