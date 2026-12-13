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
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.sample import top_k_top_p as sampling
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def test_int32_search_boundaries():
    thresholds = torch.tensor(
        [[-2147483648, -37, -1], [0, 128, 2147483647]], dtype=torch.int32
    )
    result = sampling._int32_bsearch(
        thresholds.shape, lambda x: x > thresholds, thresholds.device
    )
    torch.testing.assert_close(result, thresholds)


def test_float32_search_boundaries():
    maximum = torch.finfo(torch.float32).max
    thresholds = torch.tensor([-maximum, -10.5, -1.0, 0.0, 3.25, maximum])
    result = sampling._float32_bsearch(
        thresholds.shape, lambda x: x > thresholds, thresholds.device
    )
    torch.testing.assert_close(
        result, thresholds, rtol=0, atol=torch.finfo(torch.float32).tiny
    )


@pytest.mark.parametrize("shape", [(5,), (2, 5), (2, 3, 5)])
@pytest.mark.parametrize("k", [1, 2, 5])
def test_topk_matches_sorted_cutoff(shape, k):
    logits = torch.tensor([-4.0, 3.0, 1.0, 3.0, -2.0]).expand(shape)
    cutoff = logits.sort(dim=-1).values[..., -k, None]
    expected = torch.where(logits >= cutoff, logits, -999.0)
    result = sampling.topk_mask(logits, torch.full((*shape[:-1], 1), k), -999.0)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    "p, keep",
    [
        (0.1, [True, False, False, False, False]),
        (0.65, [True, True, True, False, False]),
        (1.0, [True, True, True, True, True]),
    ],
)
def test_topp_includes_cutoff_ties(p, keep):
    logits = torch.log(torch.tensor([0.5, 0.2, 0.2, 0.08, 0.02]))
    expected = torch.where(torch.tensor(keep), logits, -999.0)
    result = sampling.topp_mask(logits, torch.tensor([p]), -999.0)
    torch.testing.assert_close(result, expected)


def test_apply_top_k_top_p_per_request():
    probabilities = np.array(
        [
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
            [0.40, 0.30, 0.20, 0.10],
        ],
        dtype=np.float32,
    )
    logits = torch.from_numpy(np.log(probabilities))
    top_k = torch.tensor([[0], [2], [-1], [3]])
    top_p = torch.tensor([[1.0], [1.0], [0.65], [0.5]])
    # In row 3, top-k renormalizes .4/.3/.2; top-p needs two tokens to reach .5.
    keep = torch.tensor(
        [
            [True, True, True, True],
            [True, True, False, False],
            [True, True, False, False],
            [True, True, False, False],
        ]
    )
    expected = torch.where(keep, logits, sampling.MASKED_LOGIT_VALUE)
    original = logits.clone()
    result = sampling.apply_top_k_top_p(logits, top_k, top_p)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(logits, original)


def test_candidate_blocks_match_full_vocab_for_top_k_sampling():
    gen = torch.Generator().manual_seed(0)
    logits = (torch.randn(6, 128 * 400, generator=gen) * 3).bfloat16().float() / 0.6
    top_k = torch.full((6, 1), 20, dtype=torch.int32)
    top_p = torch.full((6, 1), 0.95)
    expected = sampling.apply_top_k_top_p(logits, top_k, top_p)
    result = sampling.apply_top_k_top_p_candidates(logits, top_k, top_p, 64)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_candidate_blocks_keep_ties_within_the_documented_bound():
    # 19 distinct large logits plus 13 ties at the 20th value, one per block:
    # 32 logits >= the 20th largest, exactly num_blocks.
    num_blocks, k = 32, 20
    logits = torch.full((1, 128 * 100), -5.0)
    for i in range(k - 1):
        logits[0, 128 * i] = 10.0 + i
    for j in range(num_blocks - k + 1):
        logits[0, 128 * (k - 1 + j) + 7] = 9.0
    top_k = torch.tensor([[k]], dtype=torch.int32)
    for p in (1.0, 0.9):
        top_p = torch.tensor([[p]])
        expected = sampling.apply_top_k_top_p(logits, top_k, top_p)
        result = sampling.apply_top_k_top_p_candidates(logits, top_k, top_p, num_blocks)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_candidate_blocks_leave_rows_without_top_k_unmasked():
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(3, 128 * 50, generator=gen)
    top_k = torch.tensor([[0], [-1], [5]], dtype=torch.int32)
    top_p = torch.tensor([[1.0], [1.0], [0.9]])
    expected = sampling.apply_top_k_top_p(logits, top_k, top_p)
    result = sampling.apply_top_k_top_p_candidates(logits, top_k, top_p, 16)
    torch.testing.assert_close(result[:2], logits[:2], rtol=0, atol=0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_topk_candidate_blocks_gating(monkeypatch):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.vocab_size = 248320

    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 0)
    assert runner._topk_candidate_blocks() == 0

    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 64)
    runner.vocab_size = 248321
    assert runner._topk_candidate_blocks() == 0
    runner.vocab_size = 248320
    assert runner._topk_candidate_blocks() == 64


def test_sampler_topk_candidates_gating(monkeypatch):
    runner = TPUModelRunner.__new__(TPUModelRunner)
    runner.vocab_size = 248320
    monkeypatch.setattr(envs, "TPU_SAMPLER_TOPK_CANDIDATES", 64)

    input_batch = SimpleNamespace(
        top_k_cpu_tensor=torch.tensor([20, 20, 20, 20], dtype=torch.int64)
    )
    runner.input_batch = input_batch

    assert runner._sampler_topk_candidates(0, 4, None) == 64
    assert runner._sampler_topk_candidates(0, 4, object()) == 0

    input_batch.top_k_cpu_tensor = torch.tensor([40, 20, 20, 20], dtype=torch.int64)
    assert runner._sampler_topk_candidates(0, 4, None) == 0

    input_batch.top_k_cpu_tensor = torch.tensor([0, 20, 20, 20], dtype=torch.int64)
    assert runner._sampler_topk_candidates(0, 4, None) == 0


def test_rejection_sampler_topk_candidates_cpu_parity():
    gen = torch.Generator().manual_seed(42)
    vocab_size = 128 * 400
    rows = 4
    logits = (torch.randn(rows, vocab_size, generator=gen) * 3).float() / 0.6
    top_k = torch.full((rows, 1), 20, dtype=torch.int32)
    top_p = torch.full((rows, 1), 0.95)

    expected = sampling.apply_top_k_top_p(logits, top_k, top_p, topk_candidates=0)
    result = sampling.apply_top_k_top_p(logits, top_k, top_p, topk_candidates=64)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_topk_mask_max_k_parity_with_ties():
    gen = torch.Generator().manual_seed(7)
    logits = torch.randn(16, 256, generator=gen)
    # Introduce multi-way ties at and below the top-k boundary.
    logits[:, :50] = torch.round(logits[:, :50] * 2.0) / 2.0
    top_k = torch.randint(0, 33, (16, 1), generator=gen, dtype=torch.int32)
    top_p = torch.tensor([[0.85 if i % 2 == 0 else 1.0] for i in range(16)])

    expected = sampling.apply_top_k_top_p(logits, top_k, top_p, max_k=0)
    result = sampling.apply_top_k_top_p(logits, top_k, top_p, max_k=32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def _pack_candidates(rows):
    """Packed candidates, one float32 row per `(candidate logits, candidate
    ids)` pair: the logits, then the ids."""
    return torch.tensor(
        [list(logits) + [float(i) for i in ids] for logits, ids in rows],
        dtype=torch.float32,
    )


def _fused_candidates_cpu(rows, draft_ids, temps, accept_u, u_all):
    """Run the fused candidate verify-and-sample program eagerly on packed
    candidates: request i's draft row is `rows[i]`, its bonus row
    `rows[batch + i]`; each row is `(candidate logits, candidate ids)`."""
    from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

    batch = len(draft_ids)
    packed = _pack_candidates(rows)
    num_cand = packed.shape[1] // 2
    return rs._fused_spec_verify_and_sample_candidates._torchdynamo_orig_callable(
        packed,
        torch.tensor(draft_ids, dtype=torch.int32),
        torch.ones(batch, dtype=torch.int32),
        torch.arange(batch, 2 * batch, dtype=torch.int32),
        torch.arange(batch, dtype=torch.int32),
        torch.arange(batch, dtype=torch.int64),
        torch.zeros(batch, dtype=torch.int32),
        1,
        torch.tensor(temps, dtype=torch.float32).reshape(-1, 1),
        torch.full((batch, 1), num_cand, dtype=torch.int32),
        torch.ones((batch, 1), dtype=torch.float32),
        torch.tensor(accept_u, dtype=torch.float32),
        torch.tensor(u_all, dtype=torch.float32),
        None,
        False,
        0,
    ).tolist()


# Request 0 is greedy and its two top candidates tie (ids 7 and 3, so the first
# argmax is 3); request 1 samples at T = 1 from one dominant candidate.
_TIED = ([5.0, 5.0, 1.0, 0.0], [7, 3, 9, 11])
_SAMPLED_DRAFT = ([10.0, 0.0, 0.0, 0.0], [20, 21, 22, 23])
_SAMPLED_BONUS = ([10.0, 0.0, 0.0, 0.0], [30, 31, 32, 33])
# Bonus noise that favours the first tied candidate (id 7).
_U_ALL = [[0.99, 0.01, 0.5, 0.5], [0.5] * 4, [0.5] * 4, [0.5] * 4]


@pytest.mark.parametrize(
    "greedy_draft,greedy_u,expected_greedy",
    [
        # The first argmax is accepted whatever the draw, and the bonus is the
        # first argmax too, not the tied id the noise favours.
        (3, 0.9, [3, 3]),
        # A tied id that is not the first argmax is rejected, whatever the
        # draw, and recovers the first argmax.
        (7, 0.1, [3, -1]),
    ],
)
def test_fused_candidates_greedy_rows_take_the_first_argmax(
    greedy_draft, greedy_u, expected_greedy
):
    out = _fused_candidates_cpu(
        [_TIED, _SAMPLED_DRAFT, _TIED, _SAMPLED_BONUS],
        [greedy_draft, 20],
        [0.0, 1.0],
        [greedy_u, 0.5],
        _U_ALL,
    )
    assert out == [expected_greedy, [20, 30]]


def test_fused_candidates_reject_a_zero_probability_draft_at_u_zero():
    # Draft 99 is not a candidate (p = 0); a uniform draw of exactly 0.0 must
    # still reject it and recover from the target, as main's sampler does.
    out = _fused_candidates_cpu(
        [_SAMPLED_DRAFT, _SAMPLED_DRAFT, _SAMPLED_BONUS, _SAMPLED_BONUS],
        [99, 20],
        [1.0, 1.0],
        [0.0, 0.0],
        [[0.5] * 4] * 4,
    )
    assert out == [[20, -1], [20, 30]]


def test_fused_candidates_greedy_row_recovers_the_first_argmax():
    # Three candidates tie (ids 7, 3, 9; first argmax 3) and the draft is the
    # last of them, so the greedy row rejects it. Its recovered token must be
    # the first argmax whatever the noise, which here favours the other
    # remaining tie (id 7).
    tied3 = ([5.0, 5.0, 5.0, 0.0], [7, 3, 9, 11])
    out = _fused_candidates_cpu(
        [tied3, _SAMPLED_DRAFT, tied3, _SAMPLED_BONUS],
        [9, 20],
        [0.0, 1.0],
        [0.1, 0.5],
        [[0.5] * 4, [0.5] * 4, [0.99, 0.01, 0.5, 0.5], [0.5] * 4],
    )
    assert out == [[3, -1], [20, 30]]


def test_fused_candidates_synthetic_draws_follow_the_acceptance_schedule():
    """A synthetic sampler accepts or rejects each draft by its draw against
    the acceptance schedule (0.5) alone. Request 0's draft has no target mass
    and is accepted (draw 0.1), so its bonus follows. The other two reject
    (draw 0.9): request 1's target is one-hot at the draft, which leaves no
    recovery mass, so it recovers the draft itself; request 2 rejects its
    target's top candidate and recovers the only other one with mass."""
    sampler = RejectionSampler(
        SimpleNamespace(
            rejection_sample_method="synthetic", synthetic_acceptance_rates=[0.5]
        ),
        torch.device("cpu"),
    )
    rows = [
        ([10.0, 0.0, 0.0, 0.0], [20, 21, 22, 23]),  # targets
        ([0.0, 10.0, 0.0, 0.0], [40, 41, 42, 43]),
        ([10.0, 9.0, 0.0, 0.0], [50, 51, 52, 53]),
        ([10.0, 0.0, 0.0, 0.0], [30, 31, 32, 33]),  # bonus rows
        ([10.0, 0.0, 0.0, 0.0], [30, 31, 32, 33]),
        ([10.0, 0.0, 0.0, 0.0], [30, 31, 32, 33]),
    ]
    with torch.compiler.set_stance("force_eager"):
        out = sampler.fused_verify_and_sample_candidates(
            logits=_pack_candidates(rows),
            draft_token_ids=torch.tensor([22, 41, 50], dtype=torch.int32),
            num_draft_tokens=torch.ones(3, dtype=torch.int32),
            bonus_logits_indices=torch.tensor([3, 4, 5], dtype=torch.int32),
            target_logits_indices=torch.tensor([0, 1, 2], dtype=torch.int32),
            segment_ids=torch.arange(3, dtype=torch.int64),
            group_indices=torch.zeros(3, dtype=torch.int32),
            max_draft_tokens=1,
            req_temperatures=torch.ones((3, 1)),
            req_top_k=torch.tensor([[1], [1], [2]], dtype=torch.int32),
            req_top_p=torch.ones((3, 1)),
            accept_u=torch.tensor([0.1, 0.9, 0.9]),
            u_all=torch.full((6, 4), 0.5),
            topk_candidates=0,
        )
    assert sampler.synthetic_mode
    assert out.tolist() == [[22, 30], [41, -1], [51, -1]]


def _fused_candidates_without_draws(rows, draft_ids, top_k):
    """Run `fused_verify_and_sample_candidates` eagerly on packed candidates
    with no draws (`accept_u` and `u_all` None), as serving and warm-up call
    it: request i's draft row is `rows[i]` and its bonus row
    `rows[batch + i]`, at T = 1 and the given top_k."""
    batch = len(draft_ids)
    with torch.compiler.set_stance("force_eager"):
        out = RejectionSampler().fused_verify_and_sample_candidates(
            logits=_pack_candidates(rows),
            draft_token_ids=torch.tensor(draft_ids, dtype=torch.int32),
            num_draft_tokens=torch.ones(batch, dtype=torch.int32),
            bonus_logits_indices=torch.arange(batch, 2 * batch, dtype=torch.int32),
            target_logits_indices=torch.arange(batch, dtype=torch.int32),
            segment_ids=torch.arange(batch, dtype=torch.int64),
            group_indices=torch.zeros(batch, dtype=torch.int32),
            max_draft_tokens=1,
            req_temperatures=torch.ones((batch, 1)),
            req_top_k=torch.full((batch, 1), top_k, dtype=torch.int32),
            req_top_p=torch.ones((batch, 1)),
            accept_u=None,
            u_all=None,
            topk_candidates=0,
        )
    return out.tolist()


def test_fused_candidates_without_draws_on_dominant_rows():
    """With no draws given, the program draws its own; at top_k = 1 the
    tokens do not depend on them. Request 0's draft is its target's token
    and is accepted; request 1's is not a candidate and recovers it."""
    out = _fused_candidates_without_draws(
        [_SAMPLED_DRAFT, _SAMPLED_DRAFT, _SAMPLED_BONUS, _SAMPLED_BONUS],
        [20, 99],
        top_k=1,
    )
    assert out == [[20, 30], [20, -1]]


def test_fused_candidates_without_draws_draw_uniforms():
    """The program's own draws are uniform: one accept draw per draft, apart
    from the candidates' noise. Each target row has two candidates at 1/2
    and the draft is the first, so a draw accepts it half the time and the
    request otherwise recovers the second. Each bonus row has two candidates
    at 1/2 too, and an accepted request gets either half the time."""
    n = 4096
    halves = [0.0, 0.0, -50.0, -50.0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        out = torch.tensor(
            _fused_candidates_without_draws(
                [(halves, [20, 21, 22, 23])] * n + [(halves, [30, 31, 32, 33])] * n,
                [20] * n,
                top_k=2,
            )
        )
    assert set(map(tuple, out.tolist())) <= {(20, 30), (20, 31), (21, -1)}
    accepted = out[:, 0] == 20
    assert abs(accepted.float().mean().item() - 0.5) < 0.05
    assert abs((out[accepted, 1] == 30).float().mean().item() - 0.5) < 0.05


def test_gumbel_noise_from_uniform_stays_finite_at_endpoints():
    u = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    g = sampling.gumbel_noise_from_uniform(u)
    assert torch.isfinite(g).all()
    assert float(g[0]) < float(g[1]) < float(g[2])
