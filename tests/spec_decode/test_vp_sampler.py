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
"""Unit tests for vocab-parallel spec verify (VPS) and in-graph counter RNG."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from vllm_torchtpu.experimental.export import sampling as export_sampling
from vllm_torchtpu.layers.adapter.sample import (
    counter_uniform,
    distributed_sampling,
    top_k_top_p,
    vp_sampler,
)
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    _random_rejection_sample_with_segment,
)

_random_rejection_sample_ref = getattr(
    _random_rejection_sample_with_segment,
    "__wrapped__",
    _random_rejection_sample_with_segment,
)
INVALID = PLACEHOLDER_TOKEN_ID


def _counter_uniform(shape: tuple[int, ...], counter: torch.Tensor) -> torch.Tensor:
    """Reference materialized uniform array matching ``counter_uniform_at``."""
    numel = 1
    for d in shape:
        numel *= d
    idx = torch.arange(numel, dtype=torch.int32, device=counter.device)
    return counter_uniform.counter_uniform_at(counter, idx).view(shape)


def _full_draws(
    counter: torch.Tensor,
    num_bonus: int,
    accept_shape: tuple[int, ...],
    num_target: int,
    vocab: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize ``(bonus [B, V], accept, recover [T, V])`` for ``vps_rng_layout``."""
    na = 1
    for d in accept_shape:
        na *= d
    a0, r0, total = counter_uniform.vps_rng_layout(num_bonus, na, num_target, vocab)
    u = _counter_uniform((total,), counter)
    return (
        u[:a0].view(num_bonus, vocab),
        u[a0:r0].view(accept_shape),
        u[r0:].view(num_target, vocab),
    )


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
    is_greedy = temps <= top_k_top_p.SAMPLING_EPS
    safe_temps = torch.where(temps == 0.0, 1.0, temps)
    masked_bonus = top_k_top_p.apply_top_k_top_p(
        bonus_logits / safe_temps, top_k, top_p
    )
    noisy_bonus = masked_bonus + top_k_top_p.gumbel_noise_from_uniform(bonus_u)
    bonus_tokens = torch.argmax(
        torch.where(is_greedy, bonus_logits, noisy_bonus), dim=-1
    ).to(torch.int32)
    seg_c = segment_ids.clamp(min=0, max=temps.shape[0] - 1)
    return _random_rejection_sample_ref(
        draft_token_ids,
        target_logits,
        draft_lengths,
        bonus_tokens,
        segment_ids,
        group_indices,
        max_draft_tokens,
        temps[seg_c],
        top_k[seg_c],
        top_p[seg_c],
        accept_u,
        recover_u,
        synthetic_rates,
        synthetic_mode,
        topk_candidates=0,
    )


def _make_tp_all_gather(
    full_logits: torch.Tensor, tp: int, kc: int, block: int
) -> tuple[torch.Tensor, list[int], Callable[[torch.Tensor], torch.Tensor]]:
    """Simulate a multi-rank TP all-gather for packed candidates and fallback rows."""
    shard = full_logits.shape[-1] // tp
    shards = list(full_logits.chunk(tp, dim=-1))
    packed_parts = []
    for r, s in enumerate(shards):
        vals, ids, sent = distributed_sampling._extract_candidates(
            s,
            r * shard,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=True,
        )
        vp, _ = vp_sampler._pack_i32(vals)
        sp, _ = vp_sampler._pack_i32(sent)
        packed_parts.append(torch.cat([vp, ids, sp], dim=1))
    all_packed = torch.cat(packed_parts, dim=-1)
    calls = [0]

    def gather_sim(x: torch.Tensor) -> torch.Tensor:
        calls[0] += 1
        if x.dtype == torch.int32 and x.shape[-1] == 2 * kc + 1:
            return all_packed
        rows_out = []
        for row in x:
            idx = int(torch.where((shards[0] == row).all(dim=-1))[0][0])
            rows_out.append(full_logits[idx])
        return torch.stack(rows_out, dim=0)

    return shards[0], calls, gather_sim


class TestCounterUniformAndVpsRng:
    def test_counter_uniform_range_and_determinism(self):
        c0 = torch.tensor(counter_uniform.initial_counter(42), dtype=torch.int32)
        c1 = torch.tensor(counter_uniform.initial_counter(43), dtype=torch.int32)
        u0 = _counter_uniform((4, 32), c0)
        u0_again = _counter_uniform((4, 32), c0)
        u1 = _counter_uniform((4, 32), c1)
        assert u0.dtype == torch.float32
        assert u0.shape == (4, 32)
        assert torch.all((u0 >= 0.0) & (u0 < 1.0))
        assert torch.equal(u0, u0_again)
        assert not torch.equal(u0, u1)

    def test_counter_uniform_golden_murmur3_and_uniformity(self):
        def py_fmix32(x: int) -> int:
            x &= 0xFFFFFFFF
            x ^= x >> 16
            x = (x * 0x85EBCA6B) & 0xFFFFFFFF
            x ^= x >> 13
            x = (x * 0xC2B2AE35) & 0xFFFFFFFF
            x ^= x >> 16
            return x

        def py_uniform(ctr_val: int, idx: int) -> float:
            k1 = py_fmix32((ctr_val * 0x9E3779B9) & 0xFFFFFFFF)
            k2 = py_fmix32((ctr_val ^ 0x5BD1E995) & 0xFFFFFFFF)
            h = py_fmix32((py_fmix32(idx ^ k1) + k2) & 0xFFFFFFFF)
            return ((h >> 8) & 0xFFFFFF) * (1.0 / 16777216.0)

        for seed in (0, 42, -123456):
            ctr_int = counter_uniform.initial_counter(seed)
            ctr = torch.tensor(ctr_int, dtype=torch.int32)
            idxs = [0, 1, 7, 1023, 65537]
            got = counter_uniform.counter_uniform_at(
                ctr, torch.tensor(idxs, dtype=torch.int32)
            )
            expected = torch.tensor(
                [py_uniform(ctr_int, i) for i in idxs], dtype=torch.float32
            )
            assert torch.equal(got, expected)

        # Verify export_sampling.uniform_per_logit uses the shared fmix32.
        row_u = torch.tensor([0.25, 0.75], dtype=torch.float32)
        got_export = export_sampling.uniform_per_logit(row_u, 16)
        seed_i32 = row_u.view(torch.int32)
        expected_export = torch.tensor(
            [
                [
                    (
                        (
                            py_fmix32(int(s.item()) ^ ((j * 0x9E3779B9) & 0xFFFFFFFF))
                            >> 8
                        )
                        & 0xFFFFFF
                    )
                    for j in range(16)
                ]
                for s in seed_i32
            ],
            dtype=torch.float32,
        )
        expected_export = (expected_export + 0.5) * (1.0 / (1 << 24))
        assert torch.equal(got_export, expected_export)

        # Coarse uniformity check over 100k draws (mean ~ 0.5, 16 equal buckets).
        n = 100_000
        u = _counter_uniform(
            (n,), torch.tensor(counter_uniform.initial_counter(7), dtype=torch.int32)
        )
        assert abs(float(u.mean()) - 0.5) < 0.01
        buckets = torch.bincount((u * 16).to(torch.int64).clamp(max=15), minlength=16)
        expected_per_bucket = n / 16
        assert torch.all((buckets - expected_per_bucket).abs() < 400)

    def test_counter_uniform_at_bitwise_matches_counter_uniform(self):
        ctr = torch.tensor(counter_uniform.vps_initial_counter(7), dtype=torch.int32)
        full = _counter_uniform((256,), ctr)
        idx = torch.tensor([[0, 5, 17, 255], [128, 64, 3, 199]], dtype=torch.int32)
        got = counter_uniform.counter_uniform_at(ctr, idx)
        assert torch.equal(got, full[idx.long()])

    def test_counter_uniform_at_torch_compile_fullgraph(self):
        ctr = torch.tensor(counter_uniform.vps_initial_counter(19), dtype=torch.int32)
        full = _counter_uniform((256,), ctr)
        idx = torch.tensor([[0, 11, 42, 255], [127, 63, 1, 200]], dtype=torch.int32)
        compiled_at = torch.compile(
            counter_uniform.counter_uniform_at, backend="eager", fullgraph=True
        )
        got = compiled_at(ctr, idx)
        assert torch.equal(got, full[idx.long()])

    def test_vps_rng_layout_and_full_draws(self):
        ctr = torch.tensor(counter_uniform.vps_initial_counter(123), dtype=torch.int32)
        a0, r0, total = counter_uniform.vps_rng_layout(2, 6, 6, 32)
        assert (a0, r0, total) == (64, 70, 262)
        bonus_u, accept_u, recover_u = _full_draws(ctr, 2, (6,), 6, 32)
        assert bonus_u.shape == (2, 32)
        assert accept_u.shape == (6,)
        assert recover_u.shape == (6, 32)
        flat = _counter_uniform((total,), ctr)
        assert torch.equal(bonus_u.reshape(-1), flat[:a0])
        assert torch.equal(accept_u.reshape(-1), flat[a0:r0])
        assert torch.equal(recover_u.reshape(-1), flat[r0:])

    def test_vps_rng_layout_overflow_raises(self):
        with pytest.raises(ValueError, match="int32"):
            counter_uniform.vps_rng_layout(10000, 100, 10000, 200000)


class TestExtractCandidatesAndTopkCutoff:
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("vs", [64, 50, 20])
    def test_extract_candidates_stable_with_ties_signed_zeros_and_unaligned_shards(
        self, dtype, vs
    ):
        torch.manual_seed(0)
        kc, block = 4, 8
        logits = torch.randn((5, vs), dtype=dtype)
        logits[0, [1, 3, 7, 11, 15]] = torch.tensor(10.0, dtype=dtype)
        logits[1, :] = torch.tensor(-0.0, dtype=dtype)
        logits[1, 12] = torch.tensor(0.0, dtype=dtype)
        vals, ids, sent = distributed_sampling._extract_candidates(
            logits,
            100,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=True,
        )
        sorted_vals, sorted_idx = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        assert torch.equal(vals, sorted_vals[:, :kc])
        assert torch.equal(ids, sorted_idx[:, :kc].to(torch.int32) + 100)
        assert torch.equal(sent, sorted_vals[:, kc : kc + 1])

    def test_extract_candidates_stable_bf16_sort_fallback_over_256_blocks(self):
        """bf16 with num_blocks > 256 takes the stable torch.sort fallback."""
        torch.manual_seed(4)
        kc, block, vs = 4, 2, 600  # 300 blocks > 256
        logits = torch.randn((4, vs), dtype=torch.bfloat16)
        logits[0, [5, 100, 250, 400, 599]] = torch.tensor(12.0, dtype=torch.bfloat16)
        vals, ids, sent = distributed_sampling._extract_candidates(
            logits,
            200,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=True,
        )
        sorted_vals, sorted_idx = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        assert torch.equal(vals, sorted_vals[:, :kc])
        assert torch.equal(ids, sorted_idx[:, :kc].to(torch.int32) + 200)
        assert torch.equal(sent, sorted_vals[:, kc : kc + 1])

    @pytest.mark.parametrize("vs", [20, 64])
    def test_extract_candidates_unstable_return_sentinel_is_sorted(self, vs):
        """return_sentinel=True with stable=False returns exact top-k and sentinel."""
        torch.manual_seed(6)
        kc, block = 4, 8
        logits = torch.randn((4, vs), dtype=torch.float32)
        vals, _ids, sent = distributed_sampling._extract_candidates(
            logits,
            0,
            num_candidates=kc,
            block_size=block,
            return_sentinel=True,
            stable=False,
        )
        sorted_vals = torch.sort(logits, dim=-1, descending=True).values
        assert torch.equal(vals, sorted_vals[:, :kc])
        assert torch.equal(sent, sorted_vals[:, kc : kc + 1])

    def test_extract_candidates_small_shard_sentinel_is_neg_inf(self):
        logits = torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.bfloat16)
        vals, ids, sent = distributed_sampling._extract_candidates(
            logits,
            10,
            num_candidates=4,
            block_size=8,
            return_sentinel=True,
            stable=True,
        )
        assert torch.equal(vals, torch.tensor([[3.0, 2.0, 1.0]], dtype=torch.bfloat16))
        assert torch.equal(ids, torch.tensor([[11, 12, 10]], dtype=torch.int32))
        assert torch.equal(sent, torch.tensor([[float("-inf")]], dtype=torch.bfloat16))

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

    @pytest.mark.parametrize("top_p_active", [1.0, 0.85])
    @pytest.mark.parametrize("synthetic_mode", [False, True])
    def test_vp_verify_fb_no_fallback_matches_full_reference_and_single_all_gather(
        self, top_p_active, synthetic_mode
    ):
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
        top_p = torch.tensor([[1.0], [top_p_active], [1.0]], dtype=torch.float32)
        synth_rates = (
            torch.tensor([0.75, 0.35], dtype=torch.float32) if synthetic_mode else None
        )
        kc, block = 4, 8
        shard0, calls, gather_sim = _make_tp_all_gather(full_logits, 2, kc, block)
        got, stats = vp_sampler.vp_verify_fb(
            shard0,
            0,
            gather_sim,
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
            synth_rates,
            2,
            synthetic_mode,
            torch.tensor([3], dtype=torch.int32),
            fallback_rows=0,
            kc=kc,
            block=block,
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
            synthetic_rates=synth_rates,
            synthetic_mode=synthetic_mode,
        )
        assert torch.equal(got, ref)
        assert stats.tolist() == [0, 0, 0]
        # Candidate values, IDs and sentinels share a single packed all-gather.
        assert calls[0] == 1

    @pytest.mark.parametrize("top_p_active", [1.0, 0.85])
    @pytest.mark.parametrize("synthetic_mode", [False, True])
    def test_vp_verify_fb_handles_out_of_range_topk_and_ingraph_rng_parity(
        self, top_p_active, synthetic_mode
    ):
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
        top_k = torch.tensor([[0], [0], [4]], dtype=torch.int32)
        top_p = torch.tensor([[1.0], [1.0], [top_p_active]], dtype=torch.float32)
        synth_rates = (
            torch.tensor([0.75, 0.35], dtype=torch.float32) if synthetic_mode else None
        )
        kc, block = 4, 8
        num_active = torch.tensor([3], dtype=torch.int32)

        def run_rank_fb(draws=None, b_u=bonus_u, a_u=accept_u, r_u=recover_u):
            shard0, calls, gather_sim = _make_tp_all_gather(full_logits, 2, kc, block)
            out, stats = vp_sampler.vp_verify_fb(
                shard0,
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
                synth_rates,
                2,
                synthetic_mode,
                num_active,
                fallback_rows=4,
                cand_draws=False,
                fb_u=None,
                kc=kc,
                block=block,
                draws=draws,
            )
            # 1 packed candidate all-gather + 1 fallback row all-gather.
            assert calls[0] == 2
            return out, stats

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
            synthetic_rates=synth_rates,
            synthetic_mode=synthetic_mode,
        )
        assert torch.equal(got, ref)
        assert stats.tolist() == [3, 3, 0]

        ctr = torch.tensor(counter_uniform.vps_initial_counter(99), dtype=torch.int32)
        fb_u, fa_u, fr_u = _full_draws(
            ctr,
            bonus_idx.shape[0],
            tuple(draft_token_ids.shape),
            target_idx.shape[0],
            96,
        )
        got_rng, stats_rng = run_rank_fb(
            draws=(ctr, 96, counter_uniform.counter_uniform_at),
            b_u=None,
            a_u=None,
            r_u=None,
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
            synthetic_rates=synth_rates,
            synthetic_mode=synthetic_mode,
        )
        assert torch.equal(got_rng, ref_rng)
        assert stats_rng.tolist() == [3, 3, 0]

    def test_vp_verify_fb_uncovered_row_preserves_top_p_when_topk_zero(self):
        """Uncovered rows with top_k == 0 and top_p < 1.0 must still apply top_p."""
        torch.manual_seed(21)
        vocab, kc, block = 48, 4, 8
        full_logits = torch.full((1, vocab), -20.0, dtype=torch.bfloat16)
        # Token 5 dominates softmax mass (> 0.99); token 10 has small mass.
        full_logits[0, 5] = 8.0
        full_logits[0, 10] = 0.0
        bonus_idx = torch.tensor([0], dtype=torch.int32)
        target_idx = torch.empty((0,), dtype=torch.int32)
        temps = torch.tensor([[1.0]], dtype=torch.bfloat16)
        top_k = torch.tensor([[0]], dtype=torch.int32)
        top_p = torch.tensor([[0.5]], dtype=torch.float32)
        # Give token 10 a huge Gumbel draw so it would win if top_p were dropped.
        bonus_u = torch.full((1, vocab), 0.01, dtype=torch.float32)
        bonus_u[0, 10] = 0.999999
        accept_u = torch.empty((0,), dtype=torch.float32)
        recover_u = torch.empty((0, vocab), dtype=torch.float32)
        draft_token_ids = torch.empty((0,), dtype=torch.int32)
        draft_lengths = torch.tensor([0], dtype=torch.int32)
        segment_ids = torch.empty((0,), dtype=torch.int64)
        group_indices = torch.empty((0,), dtype=torch.int32)

        out, stats = vp_sampler.vp_verify_fb(
            full_logits,
            0,
            lambda x: x,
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
            1,
            False,
            torch.tensor([1], dtype=torch.int32),
            fallback_rows=0,
            kc=kc,
            block=block,
        )
        assert stats.tolist() == [1, 0, 1]
        assert int(out[0, 0]) == 5

    def test_vp_verify_fb_zero_target_rows_with_fallback(self):
        """num_target == 0 with fallback_rows > 0 must not raise IndexError."""
        torch.manual_seed(23)
        tp, shard, b, kc, block = 2, 48, 3, 4, 8
        vocab = tp * shard
        full_logits = torch.randn((b, vocab), dtype=torch.bfloat16)
        bonus_idx = torch.arange(b, dtype=torch.int32)
        target_idx = torch.empty((0,), dtype=torch.int32)
        temps = torch.tensor([[0.0], [0.8], [1.1]], dtype=torch.bfloat16)
        top_k = torch.tensor([[0], [0], [4]], dtype=torch.int32)
        top_p = torch.tensor([[1.0], [0.9], [1.0]], dtype=torch.float32)
        bonus_u = torch.rand((b, vocab), dtype=torch.float32)
        accept_u = torch.empty((0,), dtype=torch.float32)
        recover_u = torch.empty((0, vocab), dtype=torch.float32)
        draft_token_ids = torch.empty((0,), dtype=torch.int32)
        draft_lengths = torch.zeros((b,), dtype=torch.int32)
        segment_ids = torch.empty((0,), dtype=torch.int64)
        group_indices = torch.empty((0,), dtype=torch.int32)

        shard0, _, gather_sim = _make_tp_all_gather(full_logits, tp, kc, block)
        got, stats = vp_sampler.vp_verify_fb(
            shard0,
            0,
            gather_sim,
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
            torch.tensor([b], dtype=torch.int32),
            fallback_rows=2,
            kc=kc,
            block=block,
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
        assert stats.tolist() == [1, 1, 0]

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

    def test_vp_verify_fb_cand_draws_fallback_exceeds_rows(self):
        """cand_draws=True works when fallback_rows > num_bonus + num_target."""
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
        fb_u = torch.rand((16, 48), dtype=torch.float32)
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
            fallback_rows=16,
            cand_draws=True,
            fb_u=fb_u,
            kc=kc,
            block=block,
        )
        assert out.shape == (3, 3)
        assert stats.tolist() == [6, 6, 0]

        full_bonus_u = torch.full((3, 48), 0.5, dtype=torch.float32)
        full_recover_u = torch.full((6, 48), 0.5, dtype=torch.float32)
        full_bonus_u[1] = fb_u[0]
        full_bonus_u[2] = fb_u[1]
        for slot, t_row in enumerate((2, 3, 4, 5), start=2):
            full_recover_u[t_row] = fb_u[slot]
        ref = _reference_verify_full(
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            full_bonus_u,
            accept_u,
            full_recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            2,
        )
        assert torch.equal(out, ref)

    def test_padding_segment_ids_equal_num_bonus_does_not_oob(self):
        """Padding slots with segment_ids == num_bonus must not raise IndexError."""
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
        ) = self._make_problem(tp=1, shard=48)
        num_bonus = bonus_idx.shape[0]
        draft_lengths = torch.tensor([2, 2, 0], dtype=torch.int32)
        segment_ids = segment_ids.clone()
        segment_ids[-2:] = num_bonus
        kc, block = 4, 8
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
        got_fb, stats = vp_sampler.vp_verify_fb(
            full_logits,
            0,
            lambda x: x,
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
            torch.tensor([num_bonus], dtype=torch.int32),
            fallback_rows=2,
            kc=kc,
            block=block,
        )
        assert torch.equal(got_fb, ref)
        assert stats.tolist() == [0, 0, 0]

    def test_vp_verify_fb_sentinel_tie_triggers_fallback(self):
        """A sentinel tie triggers fallback and matches full-vocab verify."""
        torch.manual_seed(17)
        tp, shard, kc, block = 2, 48, 4, 8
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
        ) = self._make_problem(tp=tp, shard=shard)
        top_k = torch.tensor([[kc], [kc], [kc]], dtype=torch.int32)
        b_row = int(bonus_idx[1].item())
        full_logits[b_row] = -10.0
        full_logits[b_row, : kc + 1] = 5.0

        shard0, _, gather_sim = _make_tp_all_gather(full_logits, tp, kc, block)
        got, stats = vp_sampler.vp_verify_fb(
            shard0,
            0,
            gather_sim,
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
            torch.tensor([3], dtype=torch.int32),
            fallback_rows=4,
            kc=kc,
            block=block,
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
        assert stats.tolist() == [1, 1, 0]
        assert torch.equal(got, ref)

    def test_vp_verify_fb_prioritizes_range_over_tie_fallback(self):
        """With fallback_rows=1, a later range-flagged row beats an earlier tie row."""
        torch.manual_seed(29)
        tp, shard, kc, block = 2, 48, 4, 8
        vocab = tp * shard
        # 2 bonus rows, 0 target rows so fallback slots compete directly between them.
        full_logits = torch.full((2, vocab), -10.0, dtype=torch.bfloat16)
        # Row 0: tie-flagged (top_k=kc, 5-way tie on shard 0 at value 5.0).
        full_logits[0, : kc + 1] = 5.0
        # Row 1: range-flagged (top_k=0 -> full vocab); token 30 is outside top-kc
        # on shard 0 (tokens 0..3 have value 4.0, token 30 has value 3.5).
        full_logits[1, :kc] = 4.0
        full_logits[1, 30] = 3.5

        bonus_idx = torch.arange(2, dtype=torch.int32)
        target_idx = torch.empty((0,), dtype=torch.int32)
        temps = torch.tensor([[1.0], [1.0]], dtype=torch.bfloat16)
        top_k = torch.tensor([[kc], [0]], dtype=torch.int32)
        top_p = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
        # Give token 30 a huge Gumbel draw on row 1 so it wins iff row 1 gets
        # full-vocab fallback, and give token kc (outside top-kc) a huge draw on
        # row 0 so row 0 would pick token kc iff row 0 got full-vocab fallback.
        bonus_u = torch.full((2, vocab), 0.01, dtype=torch.float32)
        bonus_u[0, kc] = 0.999999
        bonus_u[1, 30] = 0.999999
        accept_u = torch.empty((0,), dtype=torch.float32)
        recover_u = torch.empty((0, vocab), dtype=torch.float32)
        draft_token_ids = torch.empty((0,), dtype=torch.int32)
        draft_lengths = torch.zeros((2,), dtype=torch.int32)
        segment_ids = torch.empty((0,), dtype=torch.int64)
        group_indices = torch.empty((0,), dtype=torch.int32)

        shard0, _, gather_sim = _make_tp_all_gather(full_logits, tp, kc, block)
        got, stats = vp_sampler.vp_verify_fb(
            shard0,
            0,
            gather_sim,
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
            1,
            False,
            torch.tensor([2], dtype=torch.int32),
            fallback_rows=1,
            kc=kc,
            block=block,
        )
        assert stats.tolist() == [2, 1, 1]
        # Row 1 (range-flagged) got full-vocab fallback and selected token 30.
        assert int(got[1, 0]) == 30
        # Row 0 (tie-flagged) remained uncovered and could not select token kc.
        assert int(got[0, 0]) != kc

    @pytest.mark.tpu_test
    def test_tpu_compiled_vp_verify_fb_matches_cpu_reference(self):
        """Compiled TPU vp_verify_fb matches CPU eager tokens and stats bitwise."""
        import torch_tpu  # noqa: F401

        from vllm_torchtpu.utils import synchronize_tensors

        tpu = torch.device("tpu")
        (
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            _top_k,
            _top_p,
            _bonus_u,
            _accept_u,
            _recover_u,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
        ) = self._make_problem(tp=1, shard=64)
        # Exercise -0.0 / +0.0 canonicalization, fallback (top_k=0), and top_k/top_p.
        full_logits[0, :] = torch.tensor(-0.0, dtype=torch.bfloat16)
        full_logits[0, 12] = torch.tensor(0.0, dtype=torch.bfloat16)
        top_k = torch.tensor([[0], [0], [4]], dtype=torch.int32)
        top_p = torch.tensor([[1.0], [0.9], [0.85]], dtype=torch.float32)
        num_active = torch.tensor([3], dtype=torch.int32)
        ctr = torch.tensor(counter_uniform.vps_initial_counter(77), dtype=torch.int32)
        kc, block, vocab = 4, 8, 64

        def run_verify(
            logits,
            b_idx,
            t_idx,
            t_vals,
            k_vals,
            p_vals,
            drafts,
            d_lens,
            seg_ids,
            grp_idx,
            n_act,
            counter,
        ):
            return vp_sampler.vp_verify_fb(
                logits,
                0,
                lambda x: x,
                b_idx,
                t_idx,
                t_vals,
                k_vals,
                p_vals,
                None,
                None,
                None,
                drafts,
                d_lens,
                seg_ids,
                grp_idx,
                None,
                2,
                False,
                n_act,
                fallback_rows=4,
                kc=kc,
                block=block,
                draws=(counter, vocab, counter_uniform.counter_uniform_at),
            )

        cpu_args = (
            full_logits,
            bonus_idx,
            target_idx,
            temps,
            top_k,
            top_p,
            draft_token_ids,
            draft_lengths,
            segment_ids,
            group_indices,
            num_active,
            ctr,
        )
        with torch.compiler.set_stance("force_eager"):
            cpu_tokens, cpu_stats = run_verify(*cpu_args)

        compiled_verify = torch.compile(
            run_verify, backend="tpu", fullgraph=True, dynamic=False
        )
        tpu_tokens, tpu_stats = compiled_verify(*(t.to(tpu) for t in cpu_args))
        synchronize_tensors([tpu_tokens, tpu_stats])
        assert torch.equal(tpu_tokens.cpu(), cpu_tokens)
        assert torch.equal(tpu_stats.cpu(), cpu_stats)


class TestPackedHelpersAndStats:
    @pytest.mark.parametrize("select", [False, True])
    def test_gather_packed_matches_separate_gathers(self, select):
        torch.manual_seed(5)
        cols = (
            torch.randn((6, 3), dtype=torch.bfloat16),
            torch.randn((6, 1), dtype=torch.float32),
            torch.randint(-(2**31), 2**31 - 1, (6, 2), dtype=torch.int32),
            torch.randint(0, 100, (6,), dtype=torch.int64),
            torch.randn((6, 2), dtype=torch.float16),
            torch.randint(-(2**15), 2**15 - 1, (6, 1), dtype=torch.int16),
            torch.rand((6, 1)) > 0.5,
        )
        cols[0][0, 0] = -0.0
        cols[1][1, 0] = float("nan")
        index = torch.tensor([5, 0, 3, 3, 1], dtype=torch.int32)
        if not select:
            index = torch.tensor([5, -1, 0, 3, 3], dtype=torch.int64)
        got = vp_sampler._gather_packed(index, cols, select=select)
        for g, t in zip(got, cols):
            ref = torch.index_select(t, 0, index) if select else t[index]
            assert g.dtype == ref.dtype and g.shape == ref.shape
            assert torch.equal(g.view(torch.uint8), ref.view(torch.uint8))

    def test_pack_refuses_unsupported_dtype(self):
        with pytest.raises(TypeError, match="vp_sampler"):
            vp_sampler._pack_i32(torch.zeros((2, 2), dtype=torch.float64))

    def test_accept_stats_i32_matches_int64_sums(self):
        out = torch.tensor(
            [
                [7, 8, INVALID, INVALID],
                [1, 2, 3, 4],
                [9, INVALID, INVALID, INVALID],
                [5, 6, INVALID, INVALID],
            ],
            dtype=torch.int32,
        )
        draft_lengths = torch.tensor([3, 3, 0, 3, 3], dtype=torch.int32)
        num_active = torch.tensor([3], dtype=torch.int32)
        rows = out.shape[0]
        active = torch.arange(rows) < num_active.reshape(()).to(torch.int64)
        emitted = (out != INVALID).sum(dim=1)
        dl = draft_lengths[:rows].to(torch.int64)
        spec = active & (dl > 0)
        ref = torch.stack(
            [
                torch.where(spec, (emitted - 1).clamp(min=0), 0).sum(),
                torch.where(active, dl, 0).sum(),
                spec.sum(),
            ]
        ).to(torch.int32)
        got = vp_sampler.accept_stats_i32(out, num_active, draft_lengths, rows)
        assert got.dtype == torch.int32
        assert torch.equal(got, ref)
        assert got.tolist() == [4, 6, 2]
