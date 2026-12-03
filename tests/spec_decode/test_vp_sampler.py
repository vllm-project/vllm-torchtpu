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
"""CPU unit tests for vocab-parallel spec verify (VPS) and in-graph counter RNG."""

from __future__ import annotations

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import (
    counter_uniform,
    top_k_top_p,
    vp_sampler,
    vps_rng,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    _random_rejection_sample_with_segment,
)

_random_rejection_sample_ref = getattr(
    _random_rejection_sample_with_segment,
    "__wrapped__",
    _random_rejection_sample_with_segment,
)


def _sim_tp_all_gather(shards: list[torch.Tensor], dim: int = -1) -> torch.Tensor:
    return torch.cat(shards, dim=dim)


def _reference_verify_full(
    full_logits: torch.Tensor,
    bonus_idx: torch.Tensor,
    target_idx: torch.Tensor,
    temps: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    bonus_u: torch.Tensor,
    accept_u: torch.Tensor,
    recover_u: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    max_draft_tokens: int,
    *,
    synthetic_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
) -> torch.Tensor:
    bonus_logits = torch.index_select(full_logits, 0, bonus_idx)
    target_logits = torch.index_select(full_logits, 0, target_idx)
    bonus_tokens = vp_sampler._full_bonus(bonus_logits, temps, bonus_u, top_k, top_p)
    return _random_rejection_sample_ref(
        draft_token_ids,
        target_logits,
        draft_lengths,
        bonus_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temps[segment_ids],
        top_k[segment_ids],
        top_p[segment_ids],
        accept_u,
        recover_u,
        synthetic_rates,
        synthetic_mode,
        topk_candidates=0,
    )


class TestCounterUniformAndVpsRng:
    def test_counter_uniform_range_and_determinism(self):
        c0 = torch.tensor(counter_uniform.initial_counter(42), dtype=torch.int32)
        c1 = torch.tensor(counter_uniform.initial_counter(43), dtype=torch.int32)
        u0 = counter_uniform.counter_uniform((4, 32), c0)
        u0_again = counter_uniform.counter_uniform((4, 32), c0)
        u1 = counter_uniform.counter_uniform((4, 32), c1)
        assert u0.dtype == torch.float32
        assert u0.shape == (4, 32)
        assert torch.all((u0 >= 0.0) & (u0 < 1.0))
        assert torch.equal(u0, u0_again)
        assert not torch.equal(u0, u1)

    def test_counter_uniform_at_bitwise_matches_counter_uniform(self):
        ctr = torch.tensor(vps_rng.vps_initial_counter(7), dtype=torch.int32)
        full = counter_uniform.counter_uniform((256,), ctr)
        idx = torch.tensor([[0, 5, 17, 255], [128, 64, 3, 199]], dtype=torch.int32)
        got = vps_rng.counter_uniform_at(ctr, idx)
        assert torch.equal(got, full[idx.long()])

    def test_vps_rng_layout_and_full_draws(self):
        ctr = torch.tensor(vps_rng.vps_initial_counter(123), dtype=torch.int32)
        a0, r0, total = vps_rng.layout(2, 6, 6, 32)
        assert (a0, r0, total) == (64, 70, 262)
        bonus_u, accept_u, recover_u = vps_rng.full_draws(ctr, 2, (6,), 6, 32)
        assert bonus_u.shape == (2, 32)
        assert accept_u.shape == (6,)
        assert recover_u.shape == (6, 32)
        flat = counter_uniform.counter_uniform((total,), ctr)
        assert torch.equal(bonus_u.reshape(-1), flat[:a0])
        assert torch.equal(accept_u.reshape(-1), flat[a0:r0])
        assert torch.equal(recover_u.reshape(-1), flat[r0:])

    def test_vps_rng_layout_overflow_raises(self):
        with pytest.raises(ValueError, match="int32"):
            vps_rng.layout(10000, 100, 10000, 200000)


class TestLocalCandidatesAndTopkCutoff:
    @pytest.mark.parametrize("topk_keys", [False, True])
    def test_local_candidates_exact_with_ties_and_signed_zeros(self, topk_keys):
        torch.manual_seed(0)
        kc, block = 4, 8
        vs = 64  # 8 blocks of 8
        logits = torch.randn((5, vs), dtype=torch.bfloat16)
        # Inject exact ties and -0.0 / +0.0 across blocks.
        logits[0, [1, 9, 17, 25, 33]] = torch.tensor(10.0, dtype=torch.bfloat16)
        logits[1, :] = torch.tensor(-0.0, dtype=torch.bfloat16)
        logits[1, 12] = torch.tensor(0.0, dtype=torch.bfloat16)
        vals, ids = vp_sampler.local_candidates(
            logits, shard_offset=100, kc=kc, block=block, topk_keys=topk_keys
        )
        sorted_vals, sorted_idx = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        assert torch.equal(vals, sorted_vals[:, :kc])
        assert torch.equal(ids, sorted_idx[:, :kc].to(torch.int32) + 100)

    def test_local_candidates_invalid_shard_raises(self):
        with pytest.raises(ValueError, match="whole blocks"):
            vp_sampler.local_candidates(torch.zeros((2, 30)), 0, kc=4, block=8)
        with pytest.raises(ValueError, match="whole blocks"):
            vp_sampler.local_candidates(torch.zeros((2, 24)), 0, kc=4, block=8)

    def test_local_candidates_ext_matches_kc_plus_one(self):
        torch.manual_seed(1)
        logits = torch.randn((3, 64), dtype=torch.bfloat16)
        vals, ids, sent = vp_sampler.local_candidates_ext(
            logits, shard_offset=64, kc=4, block=8, topk_keys=True
        )
        sorted_vals, sorted_idx = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        assert torch.equal(vals, sorted_vals[:, :4])
        assert torch.equal(ids, sorted_idx[:, :4].to(torch.int32) + 64)
        assert torch.equal(sent, sorted_vals[:, 4:5])

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_topk_mask_cutoff_bitwise_matches_topk_mask(self, dtype):
        torch.manual_seed(2)
        logits = torch.randn((8, 16), dtype=dtype)
        logits[1, [2, 5, 9]] = logits[1, 2].item()
        logits[2, :] = float("-inf")
        logits[3, 0] = float("inf")
        logits[4, 3] = float("nan")
        k = torch.tensor([[1], [3], [2], [1], [4], [0], [20], [-2]], dtype=torch.int32)
        ref = top_k_top_p.topk_mask(logits, k)
        got = vp_sampler._topk_mask_cutoff(logits, k)
        assert torch.equal(got.isnan(), ref.isnan())
        mask = ~ref.isnan()
        assert torch.equal(got[mask], ref[mask])

    def test_apply_top_k_top_p_cutoff_matches_apply_top_k_top_p(self):
        torch.manual_seed(3)
        logits = torch.randn((6, 16), dtype=torch.float32)
        top_k = torch.tensor([[0], [4], [8], [1], [16], [5]], dtype=torch.int32)
        top_p = torch.tensor(
            [[1.0], [0.9], [0.5], [0.8], [1.0], [0.95]], dtype=torch.float32
        )
        ref = top_k_top_p.apply_top_k_top_p(logits, top_k, top_p)
        got = vp_sampler._apply_top_k_top_p_cutoff(logits, top_k, top_p)
        assert torch.equal(got, ref)


class TestVpVerifyAndFallback:
    def _make_problem(self, tp: int = 2, shard: int = 40, b: int = 3, k_draft: int = 2):
        torch.manual_seed(11)
        vocab = tp * shard
        t_rows = b * k_draft
        n_rows = b + t_rows
        full_logits = torch.randn((n_rows, vocab), dtype=torch.bfloat16)
        bonus_idx = torch.arange(b, dtype=torch.int32)
        target_idx = torch.arange(b, b + t_rows, dtype=torch.int32)
        draft_token_ids = torch.randint(0, vocab, (t_rows,), dtype=torch.int32)
        draft_lengths = torch.full((b,), k_draft, dtype=torch.int32)
        segment_ids = torch.repeat_interleave(
            torch.arange(b, dtype=torch.int64), k_draft
        )
        group_indices = torch.arange(k_draft, dtype=torch.int32).repeat(b)
        temps = torch.tensor([[0.0], [0.8], [1.2]], dtype=torch.bfloat16)
        top_k = torch.tensor([[0], [4], [3]], dtype=torch.int32)
        top_p = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float32)
        bonus_u = torch.rand((b, vocab), dtype=torch.float32)
        accept_u = torch.rand((t_rows,), dtype=torch.float32)
        recover_u = torch.rand((t_rows, vocab), dtype=torch.float32)
        return (
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
        )

    @pytest.mark.parametrize("topk_cutoff", [False, True])
    def test_vp_verify_matches_full_reference(self, topk_cutoff):
        (
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
        ) = self._make_problem(tp=2, shard=40)
        kc, block = 4, 8
        shards = full_logits.chunk(2, dim=-1)
        c_vals, c_ids = zip(
            *(
                vp_sampler.local_candidates(
                    s, i * 40, kc=kc, block=block, topk_keys=True
                )
                for i, s in enumerate(shards)
            )
        )
        cv = _sim_tp_all_gather(list(c_vals))
        ci = _sim_tp_all_gather(list(c_ids))
        got, offsets = vp_sampler.vp_verify(
            cv,
            ci,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            None,
            2,
            False,
            num_reqs=torch.tensor(2, dtype=torch.int64),
            topk_cutoff=topk_cutoff,
        )
        ref = _reference_verify_full(
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            2,
        )
        assert torch.equal(got, ref)
        assert int(offsets[2]) == 0

    def test_vp_verify_fb_handles_out_of_range_topk_and_ingraph_rng_parity(self):
        (
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            _top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
        ) = self._make_problem(tp=2, shard=48)
        # Request 1 has top_k=0 (unset -> full vocab -> range fallback).
        # Request 2 has top_k=4 (in range -> candidates).
        top_k = torch.tensor([[0], [0], [4]], dtype=torch.int32)
        kc, block = 4, 8
        num_active = torch.tensor([3], dtype=torch.int32)

        def run_rank_fb(draws=None, b_u=bonus_u, a_u=accept_u, r_u=recover_u):
            # Single-process multi-rank simulation via rank-0 gather helper.
            shards = list(full_logits.chunk(2, dim=-1))
            vals_list, ids_list, sent_list = zip(
                *(
                    vp_sampler.local_candidates_ext(
                        s, i * 48, kc=kc, block=block, topk_keys=True
                    )
                    for i, s in enumerate(shards)
                )
            )

            # Run vp_verify_fb using rank 0 with a mock all_gather that stitches
            # both ranks' tensors cleanly by checking shape.
            def gather_sim(x: torch.Tensor) -> torch.Tensor:
                if x.shape[-1] == kc and x.dtype == vals_list[0].dtype:
                    return torch.cat(list(vals_list), dim=-1)
                if x.shape[-1] == kc and x.dtype == torch.int32:
                    return torch.cat(list(ids_list), dim=-1)
                if x.shape[-1] == 1:
                    return torch.cat(list(sent_list), dim=-1)
                # Fallback full-row gather [F, shard] -> [F, 2*shard]
                # Find row indices by matching against shard 0.
                rows_out = []
                for row in x:
                    idx = int(torch.where((shards[0] == row).all(dim=-1))[0][0])
                    rows_out.append(full_logits[idx])
                return torch.stack(rows_out, dim=0)

            return vp_sampler.vp_verify_fb(
                shards[0],
                0,
                gather_sim,
                bonus_idx,
                target_idx,
                temps,
                top_k,
                top_p,
                b_u,
                a_u,
                r_u,
                draft_token_ids,
                draft_lengths,
                segment_ids,
                group_indices,
                None,
                2,
                False,
                num_active,
                fallback_rows=4,
                cand_draws=False,
                fb_u=None,
                kc=kc,
                block=block,
                draws=draws,
                topk_keys=True,
                topk_cutoff=True,
            )

        got, stats = run_rank_fb()
        ref = _reference_verify_full(
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u,
            accept_u,
            recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            2,
        )
        assert torch.equal(got, ref)
        # Request 1 has 1 bonus + 2 target = 3 flagged range rows, all covered.
        assert stats.tolist() == [3, 3, 0]

        # In-graph counter RNG must match full_draws bitwise!
        ctr = torch.tensor(vps_rng.vps_initial_counter(99), dtype=torch.int32)
        fb_u, fa_u, fr_u = vps_rng.full_draws(
            ctr,
            bonus_idx.shape[0],
            tuple(draft_token_ids.shape),
            target_idx.shape[0],
            96,
        )
        got_rng, stats_rng = run_rank_fb(
            draws=(ctr, 96, vps_rng.counter_uniform_at), b_u=None, a_u=None, r_u=None
        )
        ref_rng = _reference_verify_full(
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            fb_u,
            fa_u,
            fr_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            2,
        )
        assert torch.equal(got_rng, ref_rng)
        assert stats_rng.tolist() == [3, 3, 0]

    def test_vp_verify_fb_cand_draws_and_uncovered_counter(self):
        (
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            _top_k,
            top_p,
            _bonus_u,
            accept_u,
            _recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
        ) = self._make_problem(tp=1, shard=48)
        top_k = torch.tensor([[0], [0], [0]], dtype=torch.int32)
        kc, block = 4, 8
        bonus_u_c = torch.rand((3, kc), dtype=torch.float32)
        recover_u_c = torch.rand((6, kc), dtype=torch.float32)
        fb_u = torch.rand((2, 48), dtype=torch.float32)
        # Requests 1 and 2 are non-greedy with top_k=0 -> 6 flagged rows, only 2 slots.
        out, stats = vp_sampler.vp_verify_fb(
            full_logits,
            0,
            lambda x: x,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            bonus_u_c,
            accept_u,
            recover_u_c,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            None,
            2,
            False,
            torch.tensor([3], dtype=torch.int32),
            fallback_rows=2,
            cand_draws=True,
            fb_u=fb_u,
            kc=kc,
            block=block,
        )
        assert out.shape == (3, 3)
        assert stats.tolist() == [6, 2, 4]
