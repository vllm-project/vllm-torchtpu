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
"""CPU unit tests for radix top-p, single-softmax probs, and fused rejection."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import top_k_top_p as tk
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampler,
)


def _sample_bonus_reference(
    bonus_logits: torch.Tensor,
    temps: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    u: torch.Tensor,
    *,
    topk_candidates: int = 0,
    apply_top_k: bool = True,
    apply_top_p: bool = True,
) -> torch.Tensor:
    is_greedy = temps.squeeze(-1) <= tk.SAMPLING_EPS
    safe_t = torch.where(
        temps <= tk.SAMPLING_EPS, torch.ones_like(temps), temps.to(torch.float32)
    )
    scaled = bonus_logits.to(torch.float32) / safe_t
    _, kept = tk.apply_top_k_top_p_probs_and_mask(
        scaled,
        top_k,
        top_p,
        topk_candidates,
        apply_top_k=apply_top_k,
        apply_top_p=apply_top_p,
    )
    neg_inf = torch.tensor(float("-inf"), dtype=scaled.dtype, device=scaled.device)
    scores = torch.where(kept, scaled + tk.gumbel_noise_from_uniform(u), neg_inf)
    picked = torch.argmax(scores, dim=-1).to(torch.int32)
    argmax = torch.argmax(bonus_logits, dim=-1).to(torch.int32)
    has_mass = torch.any(kept, dim=-1)
    return torch.where(is_greedy | ~has_mass, argmax, picked)


def _build_verify_layout(
    draft_lengths: list[int],
    padded_num_reqs: int,
    padded_rows: int,
    max_k: int,
    req_temps: list[float],
    req_top_k: list[int],
    req_top_p: list[float],
    drafts_per_req: list[list[int]],
):
    """Builds verify logits layout matching SpeculativeDecodingManager."""
    target_idx: list[int] = []
    bonus_idx: list[int] = []
    draft_ids: list[int] = []
    seg_ids: list[int] = []
    grp_ids: list[int] = []
    row_temps = torch.zeros(padded_rows, dtype=torch.float32)
    row_top_k = torch.zeros(padded_rows, dtype=torch.int32)
    row_top_p = torch.ones(padded_rows, dtype=torch.float32)

    cur = 0
    for req_i, dlen in enumerate(draft_lengths):
        for pos in range(dlen):
            target_idx.append(cur)
            draft_ids.append(drafts_per_req[req_i][pos])
            seg_ids.append(req_i)
            grp_ids.append(pos)
            row_temps[cur] = req_temps[req_i]
            row_top_k[cur] = req_top_k[req_i]
            row_top_p[cur] = req_top_p[req_i]
            cur += 1
        bonus_idx.append(cur)
        row_temps[cur] = req_temps[req_i]
        row_top_k[cur] = req_top_k[req_i]
        row_top_p[cur] = req_top_p[req_i]
        cur += 1

    # Pad bonus_idx to padded_num_reqs and target lists to padded_rows.
    while len(bonus_idx) < padded_num_reqs:
        bonus_idx.append(0)
    padded_draft_lengths = list(draft_lengths) + [0] * (
        padded_num_reqs - len(draft_lengths)
    )
    while len(target_idx) < padded_rows:
        target_idx.append(0)
        draft_ids.append(0)
        seg_ids.append(padded_num_reqs)  # out-of-range sentinel like TPU runner
        grp_ids.append(0)

    return dict(
        bonus_logits_indices=torch.tensor(bonus_idx, dtype=torch.int32),
        target_logits_indices=torch.tensor(target_idx, dtype=torch.int32),
        draft_token_ids=torch.tensor(draft_ids, dtype=torch.int32),
        num_draft_tokens=torch.tensor(padded_draft_lengths, dtype=torch.int32),
        segment_ids=torch.tensor(seg_ids, dtype=torch.int64),
        group_indices=torch.tensor(grp_ids, dtype=torch.int32),
        max_draft_tokens=max_k,
        row_temperatures=row_temps.unsqueeze(1),
        row_top_k=row_top_k.unsqueeze(1),
        row_top_p=row_top_p.unsqueeze(1),
    )


def _exact_topp_threshold_ref(probs: torch.Tensor, p_sq: torch.Tensor) -> torch.Tensor:
    """Exact reference: largest probability threshold per row with mass >= p."""
    zero = torch.zeros((), dtype=probs.dtype, device=probs.device)
    ref_th = torch.zeros(probs.shape[0], dtype=probs.dtype, device=probs.device)
    for row_idx in range(probs.shape[0]):
        row = probs[row_idx]
        target = p_sq[row_idx]
        # Evaluate in descending unique order: first value whose retained mass
        # reaches target is the exact largest threshold.
        for cand in torch.unique(row, sorted=True).flip(0):
            if torch.where(row >= cand, row, zero).sum() >= target:
                ref_th[row_idx] = cand
                break
    return ref_th


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("p_val", [0.01, 0.5, 0.95, 0.9999, 1.0])
def test_radix_topp_mask_bit_exact_against_float32_bsearch(dtype, p_val):
    gen = torch.Generator().manual_seed(7)
    rows = [
        torch.randn(6, 1024, generator=gen) * 4.0,
        torch.randn(6, 1024, generator=gen) * 0.05,
        torch.zeros(3, 1024),
    ]
    ties = torch.full((3, 1024), -10.0)
    ties[:, :8] = 2.0
    ties[:, 8:40] = 1.0
    rows.append(ties)
    logits = torch.cat(rows, dim=0).to(dtype)
    p = torch.full((logits.shape[0], 1), p_val, dtype=torch.float32)

    probs = torch.softmax(logits, dim=-1)
    ref_th = _exact_topp_threshold_ref(probs, p.squeeze(-1))
    ref = torch.where(
        probs >= ref_th.unsqueeze(-1),
        logits,
        torch.full_like(logits, tk.MASKED_LOGIT_VALUE),
    )
    got = tk.topp_mask(logits, p)
    assert torch.equal(got, ref)


def test_apply_top_k_top_p_probs_matches_two_softmax_reference():
    gen = torch.Generator().manual_seed(13)
    logits = torch.randn(12, 1024, generator=gen) * 3.0
    for k_val in (0, 1, 5, 50):
        for p_val in (0.01, 0.5, 0.95, 1.0):
            top_k = torch.full((12, 1), k_val, dtype=torch.int32)
            top_p = torch.full((12, 1), p_val, dtype=torch.float32)
            ref = torch.softmax(tk.apply_top_k_top_p(logits, top_k, top_p), dim=-1)
            got = tk.apply_top_k_top_p_probs(
                logits,
                top_k,
                top_p,
                apply_top_k=(k_val > 0),
                apply_top_p=(p_val < 1.0),
            )
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "padded_num_reqs,draft_lengths,synthetic_mode,topk_candidates",
    [
        pytest.param(4, [3, 0, 2, 1], False, 0, id="full_active_mixed_zero_draft"),
        pytest.param(6, [3, 0, 2], False, 0, id="padded_reqs_with_sentinels"),
        pytest.param(4, [0, 0, 0, 0], False, 0, id="all_zero_drafts"),
        pytest.param(4, [3, 2, 0, 1], True, 0, id="synthetic_mode"),
        pytest.param(4, [2, 1, 2, 0], False, 2, id="topk_candidates_blocks"),
    ],
)
def test_forward_fused_logits_matches_separate_bonus_and_forward(
    padded_num_reqs, draft_lengths, synthetic_mode, topk_candidates
):
    """forward_fused_logits matches separate bonus sampling + forward() bit-for-bit
    across mixed draft_lengths (incl. 0), full vs padded reqs, mixed greedy and
    non-greedy rows, placeholder draft -1, min_tokens -inf masks, candidate
    blocks, and synthetic acceptance."""
    vocab_size = 2 * tk.CANDIDATE_BLOCK  # 256
    max_k = 3
    padded_rows = 16
    gen = torch.Generator().manual_seed(123 + padded_num_reqs + topk_candidates)

    logits = torch.randn(padded_rows, vocab_size, generator=gen) * 2.5
    # Apply min_tokens-style -inf masking on one target row and one bonus row.
    logits[0, :16] = float("-inf")
    logits[3, 100:120] = float("-inf")

    num_active = len(draft_lengths)
    req_temps = [0.0 if i == 2 else (0.7 + 0.2 * i) for i in range(num_active)]
    if topk_candidates > 0:
        req_top_k = [1 for _ in range(num_active)]
        req_top_p = [0.95 for _ in range(num_active)]
        apply_top_k, apply_top_p = True, True
    else:
        req_top_k = [0, 0, 0, 10][:num_active]
        req_top_p = [0.95, 0.9, 1.0, 0.95][:num_active]
        apply_top_k = any(k > 0 for k in req_top_k)
        apply_top_p = any(p < 1.0 for p in req_top_p)

    drafts_per_req: list[list[int]] = []
    cur = 0
    for req_i, dlen in enumerate(draft_lengths):
        req_drafts = []
        for pos in range(dlen):
            if req_i == 0 and pos == 1:
                req_drafts.append(PLACEHOLDER_TOKEN_ID)
            elif pos == 0:
                req_drafts.append(int(logits[cur].argmax().item()))
            else:
                rand_tok = int(torch.randint(0, vocab_size, (1,), generator=gen))
                req_drafts.append(rand_tok)
            cur += 1
        drafts_per_req.append(req_drafts)
        cur += 1

    layout = _build_verify_layout(
        draft_lengths,
        padded_num_reqs,
        padded_rows,
        max_k,
        req_temps,
        req_top_k,
        req_top_p,
        drafts_per_req,
    )
    accept_u = torch.rand(padded_rows, generator=gen)
    recover_u = torch.rand(padded_rows, vocab_size, generator=gen)

    spec_cfg = (
        SimpleNamespace(
            rejection_sample_method="synthetic",
            synthetic_acceptance_rates=[0.9, 0.5, 0.2],
        )
        if synthetic_mode
        else None
    )
    sampler = RejectionSampler(spec_cfg, torch.device("cpu"))

    with torch.compiler.set_stance("force_eager"):
        got = sampler.forward_fused_logits(
            logits=logits,
            accept_u=accept_u,
            recover_u=recover_u,
            topk_candidates=topk_candidates,
            apply_top_k=apply_top_k,
            apply_top_p=apply_top_p,
            **layout,
        )

        # Reference: gather bonus & target rows, sample bonus with the exact
        # same recover_u rows, then run RejectionSampler.forward().
        b_idx = layout["bonus_logits_indices"].to(torch.int64)
        t_idx = layout["target_logits_indices"].to(torch.int64)
        bonus_tokens = _sample_bonus_reference(
            logits[b_idx],
            layout["row_temperatures"][b_idx],
            layout["row_top_k"][b_idx],
            layout["row_top_p"][b_idx],
            recover_u[b_idx],
            topk_candidates=topk_candidates,
            apply_top_k=apply_top_k,
            apply_top_p=apply_top_p,
        )
        ref = sampler.forward(
            draft_token_ids=layout["draft_token_ids"],
            num_draft_tokens=layout["num_draft_tokens"],
            target_logits=logits[t_idx],
            bonus_token_ids=bonus_tokens,
            segment_ids=layout["segment_ids"],
            group_indices=layout["group_indices"],
            max_draft_tokens=max_k,
            temperatures=layout["row_temperatures"][t_idx],
            top_k=layout["row_top_k"][t_idx],
            top_p=layout["row_top_p"][t_idx],
            accept_u=accept_u,
            recover_u=recover_u[t_idx],
            do_sampling=True,
            topk_candidates=topk_candidates,
            apply_top_k=apply_top_k,
            apply_top_p=apply_top_p,
        )
    assert torch.equal(got, ref)


def test_rejection_sampler_bf16_low_temp_no_ftz_underflow():
    """Adversarial P0-2 regression: BF16 T=0.2 peaked logits where the sole
    valid recovery token has p ~ 1.86e-38 (above f32.tiny but subnormal after
    dividing by Exp(1) noise) must never return -1 or masked token 0."""
    vocab = 256
    trials = 64
    sampler = RejectionSampler()
    # Token 10 is drafted (logit 20.0), token 20 is the ONLY other top_k=2
    # token (logit 2.625 -> scaled diff -86.875, p ~ 1.86e-38).
    row_logits = torch.full((2, vocab), -10.0, dtype=torch.bfloat16)
    row_logits[:, 10] = 20.0
    row_logits[:, 20] = 2.625

    gen = torch.Generator().manual_seed(2026)
    with torch.compiler.set_stance("force_eager"):
        for _ in range(trials):
            recover_u = torch.rand(2, vocab, generator=gen, dtype=torch.float32)
            # Force rejection (accept_u = 1.0) so row 0 must recover token 20.
            out_fused = sampler.forward_fused_logits(
                logits=row_logits,
                bonus_logits_indices=torch.tensor([1], dtype=torch.int32),
                target_logits_indices=torch.tensor([0], dtype=torch.int32),
                draft_token_ids=torch.tensor([10], dtype=torch.int32),
                num_draft_tokens=torch.tensor([1], dtype=torch.int32),
                segment_ids=torch.tensor([0], dtype=torch.int64),
                group_indices=torch.tensor([0], dtype=torch.int32),
                max_draft_tokens=1,
                row_temperatures=torch.full((2, 1), 0.2, dtype=torch.float32),
                row_top_k=torch.full((2, 1), 2, dtype=torch.int32),
                row_top_p=torch.ones((2, 1), dtype=torch.float32),
                accept_u=torch.tensor([1.0], dtype=torch.float32),
                recover_u=recover_u,
                apply_top_k=True,
                apply_top_p=False,
            )
            assert int(out_fused[0, 0].item()) == 20

            out_sep = sampler.forward(
                draft_token_ids=torch.tensor([10], dtype=torch.int32),
                num_draft_tokens=torch.tensor([1], dtype=torch.int32),
                target_logits=row_logits[:1],
                bonus_token_ids=torch.tensor([10], dtype=torch.int32),
                segment_ids=torch.tensor([0], dtype=torch.int64),
                group_indices=torch.tensor([0], dtype=torch.int32),
                max_draft_tokens=1,
                temperatures=torch.full((1, 1), 0.2, dtype=torch.float32),
                top_k=torch.full((1, 1), 2, dtype=torch.int32),
                top_p=torch.ones((1, 1), dtype=torch.float32),
                accept_u=torch.tensor([1.0], dtype=torch.float32),
                recover_u=recover_u[:1],
                do_sampling=True,
                apply_top_k=True,
                apply_top_p=False,
            )
            assert int(out_sep[0, 0].item()) == 20

            # Also verify draft_probs residual path with tiny ~1.86e-38 residual.
            q_probs = torch.zeros((1, vocab), dtype=torch.float32)
            q_probs[0, 10] = 1.0
            out_q = sampler.forward(
                draft_token_ids=torch.tensor([10], dtype=torch.int32),
                num_draft_tokens=torch.tensor([1], dtype=torch.int32),
                target_logits=row_logits[:1],
                bonus_token_ids=torch.tensor([10], dtype=torch.int32),
                segment_ids=torch.tensor([0], dtype=torch.int64),
                group_indices=torch.tensor([0], dtype=torch.int32),
                max_draft_tokens=1,
                temperatures=torch.full((1, 1), 0.2, dtype=torch.float32),
                top_k=torch.full((1, 1), 2, dtype=torch.int32),
                top_p=torch.ones((1, 1), dtype=torch.float32),
                accept_u=torch.tensor([1.0], dtype=torch.float32),
                recover_u=recover_u[:1],
                do_sampling=True,
                apply_top_k=True,
                apply_top_p=False,
                draft_probs=q_probs,
            )
            assert int(out_q[0, 0].item()) == 20

        # All -inf logits row (pure_temp) must fall back to argmax 0, never -1.
        all_neginf = torch.full((2, vocab), float("-inf"), dtype=torch.float32)
        out_neginf = sampler.forward_fused_logits(
            logits=all_neginf,
            bonus_logits_indices=torch.tensor([1], dtype=torch.int32),
            target_logits_indices=torch.tensor([0], dtype=torch.int32),
            draft_token_ids=torch.tensor([5], dtype=torch.int32),
            num_draft_tokens=torch.tensor([1], dtype=torch.int32),
            segment_ids=torch.tensor([0], dtype=torch.int64),
            group_indices=torch.tensor([0], dtype=torch.int32),
            max_draft_tokens=1,
            row_temperatures=torch.ones((2, 1), dtype=torch.float32),
            row_top_k=torch.zeros((2, 1), dtype=torch.int32),
            row_top_p=torch.ones((2, 1), dtype=torch.float32),
            accept_u=torch.tensor([0.5], dtype=torch.float32),
            recover_u=torch.full((2, vocab), 0.5, dtype=torch.float32),
            apply_top_k=False,
            apply_top_p=False,
        )
        assert int(out_neginf[0, 0].item()) == 0
