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
"""candidate_verify against the full-vocabulary rejection sampler, on CPU.

The compiled programs are called through their Python bodies. Accept
decisions and greedy rows must match exactly; sampled tokens must follow the
same distribution.
"""

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import candidate_verify as cv
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    apply_top_k_top_p,
)

NUM_BLOCKS = 8
VOCAB = 16 * CANDIDATE_BLOCK


def _raw(fn):
    return getattr(fn, "_torchdynamo_orig_callable", fn)


CANDIDATE_VERIFY = _raw(cv.candidate_verify)
REFERENCE = _raw(rs._random_rejection_sample_with_segment)


def _batch(num_reqs, k, gen, temps, top_ks, top_ps, dtype=torch.bfloat16):
    """Logits laid out like the runner's verify chunk: request i's k draft rows
    then its bonus row; per-request parameters [num_reqs, 1]."""
    logits = (3 * torch.randn(num_reqs * (k + 1), VOCAB, generator=gen)).to(dtype)
    target_idx = torch.tensor(
        [i * (k + 1) + j for i in range(num_reqs) for j in range(k)], dtype=torch.int32
    )
    bonus_idx = torch.tensor(
        [i * (k + 1) + k for i in range(num_reqs)], dtype=torch.int32
    )
    segment_ids = torch.arange(num_reqs, dtype=torch.int64).repeat_interleave(k)
    group_indices = torch.arange(k, dtype=torch.int32).repeat(num_reqs)
    return dict(
        logits=logits,
        bonus_idx=bonus_idx,
        target_idx=target_idx,
        segment_ids=segment_ids,
        group_indices=group_indices,
        num_draft=torch.full((num_reqs,), k, dtype=torch.int32),
        temps=torch.tensor(temps, dtype=dtype).view(-1, 1),
        top_k=torch.tensor(top_ks, dtype=torch.int32).view(-1, 1),
        top_p=torch.tensor(top_ps, dtype=torch.float32).view(-1, 1),
    )


def _target_probs(b):
    """The distribution each row samples from: softmax(top-p(top-k(l / T)))."""
    rows = torch.cat([b["target_idx"], b["bonus_idx"]]).long()
    req = torch.cat([b["segment_ids"], torch.arange(b["bonus_idx"].shape[0])])
    temps = b["temps"][req].float()
    masked = apply_top_k_top_p(
        b["logits"][rows].float() / (temps + rs.TEMPERATURE_EPS),
        b["top_k"][req],
        b["top_p"][req],
    )
    probs = torch.softmax(masked, dim=-1)
    n = b["target_idx"].shape[0]
    return probs[:n], probs[n:]


def _run_candidate(b, drafts, accept_u, gen, synthetic_rates=None):
    num_reqs, n = b["bonus_idx"].shape[0], drafts.shape[0]
    width = cv.num_candidates(NUM_BLOCKS)
    return CANDIDATE_VERIFY(
        b["logits"],
        b["bonus_idx"],
        b["target_idx"],
        drafts,
        b["num_draft"],
        b["segment_ids"],
        b["group_indices"],
        b["temps"],
        b["top_k"],
        b["top_p"],
        torch.rand(num_reqs, width, generator=gen),
        accept_u,
        torch.rand(n, width, generator=gen),
        max_draft_tokens=int(b["num_draft"].max()),
        num_blocks=NUM_BLOCKS,
        synthetic_conditional_rates=synthetic_rates,
        synthetic_mode=synthetic_rates is not None,
    )


def _run_reference(b, drafts, accept_u, gen, bonus_ids, synthetic_rates=None):
    seg = b["segment_ids"]
    target_logits = b["logits"][b["target_idx"].long()]
    return REFERENCE(
        drafts,
        target_logits,
        b["num_draft"],
        bonus_ids,
        seg,
        b["group_indices"],
        int(b["num_draft"].max()),
        b["temps"][seg],
        b["top_k"][seg],
        b["top_p"][seg],
        accept_u,
        torch.rand(target_logits.shape, generator=gen),
        synthetic_rates,
        synthetic_rates is not None,
    )


@pytest.mark.parametrize("synthetic", [False, True])
def test_accept_decisions_match_full_vocab_sampler(synthetic):
    gen = torch.Generator().manual_seed(1)
    num_reqs, k = 6, 3
    b = _batch(
        num_reqs,
        k,
        gen,
        temps=[1.0, 0.7, 1.0, 0.5, 1.0, 0.7],
        top_ks=[4, 3, 2, 4, 1, 4],
        top_ps=[0.95, 1.0, 0.9, 0.8, 1.0, 0.95],
    )
    target_probs, _ = _target_probs(b)
    # Drafts: mostly a kept token (p > 0), some outside the kept set, one -1.
    drafts = torch.multinomial(target_probs, 1, generator=gen).view(-1)
    drafts[[2, 7]] = torch.argmin(target_probs[[2, 7]], dim=-1)
    drafts[10] = -1
    drafts = drafts.to(torch.int32)
    p_x = target_probs.gather(1, drafts.clamp(min=0).long().view(-1, 1)).view(-1)
    accept_u = torch.rand(drafts.shape, generator=gen)
    # Keep the decisions away from float rounding at u == p(x).
    accept_u = torch.where((accept_u - p_x).abs() < 1e-4, accept_u * 0.5, accept_u)
    rates = torch.tensor([0.9, 0.6, 0.3]) if synthetic else None

    got = _run_candidate(b, drafts, accept_u, gen, rates)
    ref = _run_reference(
        b, drafts, accept_u, gen, torch.zeros(num_reqs, dtype=torch.int32), rates
    )

    # Same accepted prefix per request; the token after it is sampled.
    draft_rows = drafts.view(num_reqs, k)
    for i in range(num_reqs):
        n_ref = int(next((j for j in range(k) if ref[i, j] != draft_rows[i, j]), k))
        n_got = int(next((j for j in range(k) if got[i, j] != draft_rows[i, j]), k))
        assert n_got == n_ref, (i, got[i], ref[i])
        assert (got[i, n_got + 1 :] == rs.PLACEHOLDER_TOKEN_ID).all()
    assert got.shape == (num_reqs, k + 1)


def test_greedy_rows_match_exactly_with_ties():
    gen = torch.Generator().manual_seed(2)
    num_reqs, k = 3, 2
    b = _batch(num_reqs, k, gen, temps=[0.0] * 3, top_ks=[0] * 3, top_ps=[1.0] * 3)
    # Row 0 ties ids 5 (block 0) and 1500 (block 11) at the max; row 1 ties
    # two ids in one block.
    b["logits"][0] = 0
    b["logits"][0, [5, 1500]] = 9
    b["logits"][1] = 0
    b["logits"][1, [300, 301]] = 9
    argmax = b["logits"].argmax(dim=-1).to(torch.int32)
    drafts = argmax[b["target_idx"].long()].clone()
    drafts[3] = 7  # request 1's second draft misses
    accept_u = torch.rand(drafts.shape, generator=gen)

    got = _run_candidate(b, drafts, accept_u, gen)
    ref = _run_reference(b, drafts, accept_u, gen, argmax[b["bonus_idx"].long()])

    assert torch.equal(got, ref)
    assert got[0, :2].tolist() == [5, 300]


def _frequencies(tokens, vocab):
    return torch.bincount(tokens.long(), minlength=vocab).float() / tokens.numel()


def _assert_close_to(freq, probs, n):
    # 5 sigma per token, plus a floor for tokens of tiny mass.
    sigma = (probs * (1 - probs) / n).sqrt()
    assert ((freq - probs).abs() <= 5 * sigma + 2e-3).all(), (
        (freq - probs).abs().max(),
        int((freq - probs).abs().argmax()),
    )


@pytest.mark.parametrize("temp,top_k,top_p", [(1.0, 4, 0.95), (0.7, 3, 1.0)])
def test_sampled_tokens_follow_the_target_distribution(temp, top_k, top_p):
    """Many copies of one request. Position 0 of every output is a draw from
    p whatever the draft (accept, else recover from the residual); with no
    draft it is the bonus token, also a draw from p."""
    gen = torch.Generator().manual_seed(3)
    copies, rounds = 512, 8
    one = _batch(1, 1, gen, temps=[temp], top_ks=[top_k], top_ps=[top_p])
    b = _batch(copies, 1, gen, [temp] * copies, [top_k] * copies, [top_p] * copies)
    b["logits"] = one["logits"].repeat(copies, 1)
    target_probs, bonus_probs = _target_probs(one)
    kept = torch.nonzero(target_probs[0]).view(-1)
    draft = kept[0].item()
    cases = {
        "kept draft": (torch.full((copies,), draft, dtype=torch.int32), b["num_draft"]),
        "rejected draft": (
            torch.full((copies,), int(target_probs[0].argmin()), dtype=torch.int32),
            b["num_draft"],
        ),
        "no draft": (
            torch.zeros(copies, dtype=torch.int32),
            torch.zeros(copies, dtype=torch.int32),
        ),
    }
    for name, (drafts, num_draft) in cases.items():
        case = dict(b, num_draft=num_draft)
        tokens = torch.cat(
            [
                _run_candidate(case, drafts, torch.rand(copies, generator=gen), gen)[
                    :, 0
                ]
                for _ in range(rounds)
            ]
        )
        expected = bonus_probs[0] if name == "no draft" else target_probs[0]
        _assert_close_to(_frequencies(tokens, VOCAB), expected, tokens.numel())
        support = torch.nonzero(expected).view(-1)
        assert set(tokens.tolist()) <= set(support.tolist()), name


@pytest.mark.parametrize("flag", ["0", "1"])
def test_runner_verify_chunk_takes_the_candidate_program(monkeypatch, flag):
    """`_sample_spec_verify_chunk` with TPU_SAMPLER_CANDIDATE_VERIFY on routes
    a top-k chunk through candidate_verify, with the same tokens as the
    separate samplers on rows whose distribution is a point mass."""
    from types import SimpleNamespace

    import numpy as np

    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    monkeypatch.setenv("TPU_SAMPLER_TOPK_CANDIDATES", str(NUM_BLOCKS))
    monkeypatch.setenv("TPU_SAMPLER_CANDIDATE_VERIFY", flag)
    calls = []
    real = cv.candidate_verify
    monkeypatch.setattr(
        cv, "candidate_verify", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    # Two requests, drafts of 3 and 1; each row's token beats the rest by 40
    # logits, so top-k 4 / top-p 0.9 / temperature 1 sample it with p ~ 1.
    prefer = [[1, 1, 1, 3], [1500, 5]]
    rows = [t for req in prefer for t in req]
    logits = torch.zeros(len(rows), VOCAB)
    for r, t in enumerate(rows):
        logits[r, t] = 40.0
    md = SimpleNamespace(
        draft_token_ids=torch.tensor([1, 1, 7, 1500], dtype=torch.int32),
        draft_lengths=torch.tensor([3, 1], dtype=torch.int32),
        draft_lengths_cpu=np.array([3, 1]),
        target_logits_indices=torch.tensor([0, 1, 2, 4], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([3, 5], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 2, 0], dtype=torch.int32),
    )
    spec_config = SimpleNamespace(
        num_speculative_tokens=3,
        rejection_sample_method="strict",
        synthetic_acceptance_rates=None,
    )
    runner = object.__new__(TPUModelRunner)
    runner.speculative_config = spec_config
    runner.rejection_sampler = rs.RejectionSampler(spec_config, torch.device("cpu"))
    runner.sample_from_logits_func = runner.sample_from_logits
    runner.vocab_size = VOCAB
    runner.input_batch = SimpleNamespace(
        no_top_k=False,
        no_top_p=False,
        temperature_cpu_tensor=torch.ones(2),
        top_k_cpu_tensor=torch.full((2,), 4, dtype=torch.int32),
        top_p_cpu_tensor=torch.full((2,), 0.9),
    )
    with torch.compiler.set_stance("force_eager"):
        out = TPUModelRunner._sample_spec_verify_chunk(
            runner,
            logits,
            md,
            None,
            SimpleNamespace(scheduled_spec_decode_tokens={}),
            0,
            2,
            False,
            torch.Generator().manual_seed(0),
            False,
            {},
        ).tolist()

    assert out == [[1, 1, 1, -1], [1500, 5, -1, -1]]
    assert len(calls) == (1 if flag == "1" else 0)
