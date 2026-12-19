# Copyright 2025 Google LLC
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

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch._dynamo

from vllm_torchtpu.layers.adapter.sample import uniform_draws
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    SAMPLING_EPS,
    RejectionSampler,
    _sample_one_row_per_request,
    fused_draw_and_verify_head_ids,
    gumbel_sample,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)


@pytest.fixture(autouse=True)
def _raise_dynamo_recompile_limit():
    """The sampler is torch.compiled with dynamic=False, so every distinct
    input shape recompiles. Production raises this limit in the runner
    (tpu_runner.py); the unit test never builds a runner, so the default (8)
    is hit once the parametrized cases span >8 shapes. Mirror the runner here
    and restore afterwards so the bump doesn't leak into other tests."""
    cfg = torch._dynamo.config
    names = [n for n in ("recompile_limit", "cache_size_limit") if hasattr(cfg, n)]
    saved = {n: getattr(cfg, n) for n in names}
    for n in names:
        setattr(cfg, n, 1024)
    yield
    for n, v in saved.items():
        setattr(cfg, n, v)


def test_rejection_sampler_greedy_all_accepted(device):
    sampler = RejectionSampler()
    num_draft_tokens = torch.tensor([3, 2], dtype=torch.int32, device=device)

    # Target logits should match the draft tokens at corresponding indices
    # To make argmax match, we set a high logit value at the draft index
    vocab_size = 500
    target_logits = torch.zeros((5, vocab_size), dtype=torch.float32, device=device)
    # First request tokens: index 0, 1, 2
    target_logits[0, 10] = 10.0
    target_logits[1, 20] = 10.0
    target_logits[2, 30] = 10.0
    # Second request tokens: index 3, 4
    target_logits[3, 100] = 10.0
    target_logits[4, 200] = 10.0

    bonus_token_ids = torch.tensor([40, 300], dtype=torch.int32, device=device)

    # Segment IDs & Group Indices (flattened representation)
    # First request: indices 0, 1, 2 in target_logits
    # Second request: indices 3, 4 in target_logits
    segment_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int64, device=device)

    # Flatten draft tokens for the segment forward call
    flat_draft_token_ids = torch.tensor(
        [10, 20, 30, 100, 200], dtype=torch.int32, device=device
    )

    output = sampler(
        draft_token_ids=flat_draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
    )

    # Expected output shape: [batch_size, max_draft_tokens + 1] -> [2, 4]
    # Request 0: 3 draft tokens accepted (10, 20, 30) + bonus (40) -> [10, 20, 30, 40]
    # Request 1: 2 draft tokens accepted (100, 200) + bonus (300) + padding (-1)
    # -> [100, 200, 300, -1]
    expected = torch.tensor(
        [[10, 20, 30, 40], [100, 200, 300, -1]], dtype=torch.int32, device=device
    )

    assert torch.equal(output, expected)


def test_rejection_sampler_greedy_with_mismatches(device):
    sampler = RejectionSampler()

    # Batch size = 2, max_draft_tokens = 3
    # Request 0: mismatch at index 1 (draft has 20, target argmax will be 99)
    # Request 1: mismatch at index 0 (draft has 100, target argmax will be 888)
    flat_draft_token_ids = torch.tensor(
        [10, 20, 30, 100, 200], dtype=torch.int32, device=device
    )
    num_draft_tokens = torch.tensor([3, 2], dtype=torch.int32, device=device)

    vocab_size = 1000
    target_logits = torch.zeros((5, vocab_size), dtype=torch.float32, device=device)
    # Request 0 target argmax: [10, 99, 30] (index 1 mismatched!)
    target_logits[0, 10] = 10.0
    target_logits[1, 99] = 10.0
    target_logits[2, 30] = 10.0
    # Request 1 target argmax: [888, 200] (index 0 mismatched!)
    target_logits[3, 888] = 10.0
    target_logits[4, 200] = 10.0

    bonus_token_ids = torch.tensor([40, 300], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 2, 0, 1], dtype=torch.int64, device=device)

    output = sampler(
        draft_token_ids=flat_draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
    )

    # Request 0: index 0 accepted (10), index 1 mismatched -> accept target argmax (99),
    # subsequent masked.
    # -> [10, 99, -1, -1]
    # Request 1: index 0 mismatched -> accept target argmax (888), subsequent masked.
    # -> [888, -1, -1, -1]
    expected = torch.tensor(
        [[10, 99, -1, -1], [888, -1, -1, -1]], dtype=torch.int32, device=device
    )

    assert torch.equal(output, expected)


def test_rejection_sampler_greedy_zero_draft_tokens(device):
    sampler = RejectionSampler()

    # Batch size = 2, max_draft_tokens = 3
    # Both requests have 0 draft tokens (prefill / fallback)
    flat_draft_token_ids = torch.tensor([], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([0, 0], dtype=torch.int32, device=device)

    target_logits = torch.zeros(
        (0, 10), dtype=torch.float32, device=device
    )  # No tokens mapped
    bonus_token_ids = torch.tensor([40, 300], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([], dtype=torch.int64, device=device)
    group_indices = torch.tensor([], dtype=torch.int64, device=device)

    output = sampler(
        draft_token_ids=flat_draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
    )

    # Zero draft tokens -> accept bonus tokens instantly at index 0
    # -> [40, -1, -1, -1]
    # -> [300, -1, -1, -1]
    expected = torch.tensor(
        [[40, -1, -1, -1], [300, -1, -1, -1]], dtype=torch.int32, device=device
    )

    assert torch.equal(output, expected)


VOCAB_SIZE = 256


@dataclass
class RejectionSamplerCase:
    """A greedy rejection-sampling scenario.

    `target_tokens` are the per-position target argmax ids (length == total
    draft tokens). `expected` mirrors the sibling's variable-length rows; the
    test pads them to the torch sampler's fixed matrix width.
    """

    name: str
    draft_tokens: list[int]
    target_tokens: list[int]
    num_draft_per_seq: list[int]
    bonus_tokens: list[int]
    expected: list[list[int]]


# One representative case per distinct branch of the greedy sampler.
GREEDY_CASES: list[RejectionSamplerCase] = [
    # accept-all + bonus (single seq).
    RejectionSamplerCase(
        "perfect_match", [1, 2, 3], [1, 2, 3], [3], [4], [[1, 2, 3, 4]]
    ),
    # mismatch mid-sequence -> corrected token, rest masked, no bonus.
    RejectionSamplerCase("early_mismatch", [1, 2, 3], [1, 5, 3], [3], [4], [[1, 5]]),
    # mismatch at position 0.
    RejectionSamplerCase("first_token_mismatch", [1], [2], [1], [3], [[2]]),
    # multi-seq batch mixing accept-all and mismatch.
    RejectionSamplerCase(
        "multiple_sequences",
        [1, 2, 3, 4],
        [1, 2, 3, 7],
        [2, 2],
        [5, 6],
        [[1, 2, 5], [3, 7]],
    ),
    # zero-draft seq alongside a normal one (bonus-only vs accepted).
    RejectionSamplerCase(
        "zero_length_mixed", [1, 2], [1, 2], [0, 2], [5, 6], [[5], [1, 2, 6]]
    ),
    # whole batch has no draft tokens (bonus-only).
    RejectionSamplerCase("all_zero_length", [], [], [0, 0], [5, 6], [[5], [6]]),
    # per-seq variable lengths, all accepted.
    RejectionSamplerCase(
        "all_different_lengths",
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3],
        [7, 9, 10],
        [[1, 7], [2, 3, 9], [4, 5, 6, 10]],
    ),
    # large-K stress with a late mismatch.
    RejectionSamplerCase(
        "single_long_sequence",
        list(range(1, 31)),
        list(range(1, 28)) + [99, 29, 30],
        [30],
        [100],
        [list(range(1, 28)) + [99]],
    ),
]


def _target_logits_from_tokens(target_tokens: list[int], device):
    """Build [num_tokens, VOCAB_SIZE] logits whose per-row argmax is the
    desired target token id."""
    num_tokens = len(target_tokens)
    logits = torch.full(
        (num_tokens, VOCAB_SIZE), -100.0, dtype=torch.float32, device=device
    )
    for i, tok in enumerate(target_tokens):
        logits[i, tok] = 100.0
    return logits


def _segment_info(num_draft_per_seq: list[int], device):
    """Build segment_ids / group_indices the way the runner does, but with
    numpy."""
    counts = np.asarray(num_draft_per_seq, dtype=np.int64)
    seg = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    starts = np.zeros(len(counts), dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    grp = np.arange(seg.shape[0], dtype=np.int64) - np.repeat(starts, counts)
    return (
        torch.tensor(seg, dtype=torch.int64, device=device),
        torch.tensor(grp, dtype=torch.int64, device=device),
    )


def _expected_matrix(expected_rows: list[list[int]], max_draft: int, device):
    """Pad the sibling's variable-length rows to the torch sampler's fixed
    [batch, max_draft + 1] output, filling with PLACEHOLDER_TOKEN_ID."""
    width = max_draft + 1
    padded = [
        row + [PLACEHOLDER_TOKEN_ID] * (width - len(row)) for row in expected_rows
    ]
    return torch.tensor(padded, dtype=torch.int32, device=device)


def _synthetic_sampler(rates: list[float], device) -> RejectionSampler:
    speculative_config = SimpleNamespace(
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=rates,
    )
    return RejectionSampler(speculative_config, device)


@pytest.mark.parametrize("case", GREEDY_CASES, ids=lambda c: c.name)
def test_rejection_sampler_greedy_scenarios(case: RejectionSamplerCase, device):
    sampler = RejectionSampler()

    num_draft_tokens = torch.tensor(
        case.num_draft_per_seq, dtype=torch.int32, device=device
    )
    draft_token_ids = torch.tensor(case.draft_tokens, dtype=torch.int32, device=device)
    target_logits = _target_logits_from_tokens(case.target_tokens, device)
    bonus_token_ids = torch.tensor(case.bonus_tokens, dtype=torch.int32, device=device)

    segment_ids, group_indices = _segment_info(case.num_draft_per_seq, device)

    max_draft = max(case.num_draft_per_seq)
    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max_draft,
    )

    expected = _expected_matrix(case.expected, max_draft, device)
    assert torch.equal(output, expected), (
        f"case '{case.name}': expected {expected.tolist()}, got {output.tolist()}"
    )


def test_rejection_sampler_synthetic_converts_to_conditional_rates(device):
    sampler = _synthetic_sampler([0.8, 0.4, 0.0], device)

    assert sampler.synthetic_mode
    expected = torch.tensor([0.8, 0.5, 0.0], device=device)
    assert torch.allclose(sampler.synthetic_conditional_rates, expected)


def test_rejection_sampler_synthetic_greedy_uses_acceptance_schedule(device):
    sampler = _synthetic_sampler([1.0, 0.5, 0.0], device)
    draft_token_ids = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([3], dtype=torch.int32, device=device)
    target_logits = _target_logits_from_tokens([4, 5, 6], device)
    bonus_token_ids = torch.tensor([7], dtype=torch.int32, device=device)
    segment_ids, group_indices = _segment_info([3], device)
    accept_u = torch.tensor([0.99, 0.6, 0.0], device=device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
        accept_u=accept_u,
    )

    expected = torch.tensor([[1, 5, -1, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_synthetic_rejects_placeholder_draft(device):
    sampler = _synthetic_sampler([1.0], device)
    draft_token_ids = torch.tensor([-1], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    target_logits = _target_logits_from_tokens([3], device)
    bonus_token_ids = torch.tensor([4], dtype=torch.int32, device=device)
    segment_ids, group_indices = _segment_info([1], device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        accept_u=torch.zeros(1, device=device),
    )

    expected = torch.tensor([[3, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("padding_token_id", [-1, 0])
def test_rejection_sampler_greedy_ignores_padded_draft_slots(device, padding_token_id):
    """Ignore static-shape padding beyond the declared draft length."""
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor(
        [1, 2, padding_token_id, padding_token_id], dtype=torch.int32, device=device
    )
    num_draft_tokens = torch.tensor([2], dtype=torch.int32, device=device)
    # Mismatched padding must not replace the real bonus token.
    target_logits = _target_logits_from_tokens([1, 2, 4, 5], device)
    bonus_token_ids = torch.tensor([3], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
    )

    expected = torch.tensor([[1, 2, 3, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_apply_top_k_top_p_top_k(device):
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]], device=device)
    top_k = torch.tensor([[2]], dtype=torch.int32, device=device)
    top_p = torch.tensor([[1.0]], dtype=torch.float32, device=device)

    out = apply_top_k_top_p(logits, top_k, top_p)

    assert torch.equal(out[0, 1:3], logits[0, 1:3])
    assert out[0, 0] == MASKED_LOGIT_VALUE
    assert out[0, 3] == MASKED_LOGIT_VALUE


def test_apply_top_k_top_p_top_k_with_negatives(device):
    # Regression guard for the bit-pattern binary search sign-bit handling:
    # with negative logits present, an incorrect total-order transform keeps the
    # wrong set. Top-3 of {1,3,2,0,-5,7} is {7,3,2} -> keep indices 1,2,5.
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0, -5.0, 7.0]], device=device)
    top_k = torch.tensor([[3]], dtype=torch.int32, device=device)
    top_p = torch.tensor([[1.0]], dtype=torch.float32, device=device)

    out = apply_top_k_top_p(logits, top_k, top_p)

    kept = out > MASKED_LOGIT_VALUE / 2
    expected_kept = torch.tensor(
        [[False, True, True, False, False, True]], device=device
    )
    assert torch.equal(kept, expected_kept), out.tolist()
    assert torch.equal(out[0, [1, 2, 5]], logits[0, [1, 2, 5]])


def test_apply_top_k_top_p_top_p(device):
    probs = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32, device=device)
    logits = torch.log(probs)
    top_k = torch.tensor([[0]], dtype=torch.int32, device=device)
    top_p = torch.tensor([[0.7]], dtype=torch.float32, device=device)

    out = apply_top_k_top_p(logits, top_k, top_p)

    assert torch.equal(out[0, :2], logits[0, :2])
    assert out[0, 2] == MASKED_LOGIT_VALUE


def test_apply_top_k_top_p_neutral_is_noop(device):
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]], device=device)
    top_k = torch.tensor([[0]], dtype=torch.int32, device=device)
    top_p = torch.tensor([[1.0]], dtype=torch.float32, device=device)

    out = apply_top_k_top_p(logits, top_k, top_p)

    assert torch.equal(out, logits)


def test_rejection_sampler_random_all_accepted_uses_bonus(device):
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([1, 2], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([2], dtype=torch.int32, device=device)
    target_logits = torch.full((2, 5), -100.0, device=device)
    target_logits[0, 1] = 100.0
    target_logits[1, 2] = 100.0
    bonus_token_ids = torch.tensor([4], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1], dtype=torch.int64, device=device)
    temperatures = torch.ones((2, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((2, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((2, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.01, 0.01], dtype=torch.float32, device=device)
    recover_u = torch.full_like(target_logits, 0.5)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=2,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=accept_u,
        recover_u=recover_u,
        do_sampling=True,
    )

    expected = torch.tensor([[1, 2, 4]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_random_without_filters_matches_neutral(device):
    """top_k/top_p None (no row filters) samples exactly as neutral values do."""
    gen = torch.Generator().manual_seed(0)
    num_tokens, vocab = 6, 64
    draft_token_ids = torch.randint(0, vocab, (num_tokens,), generator=gen)
    target_logits = torch.randn(num_tokens, vocab, generator=gen)
    accept_u = torch.rand(num_tokens, generator=gen)
    recover_u = torch.rand(num_tokens, vocab, generator=gen)
    common = dict(
        draft_token_ids=draft_token_ids.to(torch.int32).to(device),
        num_draft_tokens=torch.tensor([3, 3], dtype=torch.int32, device=device),
        target_logits=target_logits.to(device),
        bonus_token_ids=torch.tensor([7, 9], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0, 0, 0, 1, 1, 1], device=device),
        group_indices=torch.tensor([0, 1, 2, 0, 1, 2], device=device),
        max_draft_tokens=3,
        temperatures=torch.full((num_tokens, 1), 0.8, device=device),
        accept_u=accept_u.to(device),
        recover_u=recover_u.to(device),
        do_sampling=True,
    )
    sampler = RejectionSampler()
    neutral = sampler(
        top_k=torch.zeros((num_tokens, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((num_tokens, 1), device=device),
        **common,
    )
    assert torch.equal(sampler(top_k=None, top_p=None, **common), neutral)


@pytest.mark.parametrize("padding_token_id", [-1, 0])
def test_rejection_sampler_random_ignores_padded_draft_slots(device, padding_token_id):
    """Ignore static-shape padding beyond the declared draft length."""
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor(
        [1, 2, padding_token_id, padding_token_id], dtype=torch.int32, device=device
    )
    num_draft_tokens = torch.tensor([2], dtype=torch.int32, device=device)
    target_logits = _target_logits_from_tokens([1, 2, 4, 5], device)
    bonus_token_ids = torch.tensor([3], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0, 0, 0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    temperatures = torch.ones((4, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((4, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((4, 1), dtype=torch.float32, device=device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=torch.full((4,), 0.01, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
    )

    expected = torch.tensor([[1, 2, 3, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_random_rejects_and_recovers(device):
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([3], dtype=torch.int32, device=device)
    target_logits = torch.full((3, 6), -100.0, device=device)
    target_logits[0, 1] = 100.0
    target_logits[1, 2] = 0.0
    target_logits[1, 4] = 0.0
    target_logits[2, 3] = 100.0
    bonus_token_ids = torch.tensor([5], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0, 0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    temperatures = torch.ones((3, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((3, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((3, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.01, 0.75, 0.01], dtype=torch.float32, device=device)
    recover_u = torch.full_like(target_logits, 0.5)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=3,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=accept_u,
        recover_u=recover_u,
        do_sampling=True,
    )

    expected = torch.tensor([[1, 4, -1, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_synthetic_random_uses_acceptance_schedule(device):
    sampler = _synthetic_sampler([1.0, 0.0], device)
    draft_token_ids = torch.tensor([1, 2], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([2], dtype=torch.int32, device=device)
    target_logits = torch.full((2, 6), -100.0, device=device)
    target_logits[0, 3] = 100.0
    target_logits[1, 4] = 100.0
    bonus_token_ids = torch.tensor([5], dtype=torch.int32, device=device)
    segment_ids, group_indices = _segment_info([2], device)
    temperatures = torch.ones((2, 1), dtype=torch.float32, device=device)
    top_k = torch.ones((2, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((2, 1), dtype=torch.float32, device=device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=2,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=torch.tensor([0.99, 0.0], device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
    )

    expected = torch.tensor([[1, 4, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_synthetic_random_placeholder_recovers_target(device):
    sampler = _synthetic_sampler([0.0], device)
    draft_token_ids = torch.tensor([-1], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    target_logits = torch.tensor(
        [[-0.1053605, -2.3025851]], dtype=torch.float32, device=device
    )
    bonus_token_ids = torch.tensor([1], dtype=torch.int32, device=device)
    segment_ids, group_indices = _segment_info([1], device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=torch.ones((1, 1), device=device),
        top_k=torch.zeros((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), device=device),
        accept_u=torch.zeros(1, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
    )

    expected = torch.tensor([[0, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_synthetic_mixed_batch_recovers_greedy_argmax(device):
    sampler = _synthetic_sampler([0.0], device)
    draft_token_ids = torch.tensor([3, 1], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    target_logits = torch.tensor(
        [
            [-100.0, -100.0, -100.0, 100.0, -100.0],
            [-100.0, -0.5108256, -100.0, -100.0, -0.9162907],
        ],
        device=device,
    )
    bonus_token_ids = torch.tensor([4, 3], dtype=torch.int32, device=device)
    segment_ids, group_indices = _segment_info([1, 1], device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=torch.tensor([[0.0], [1.0]], device=device),
        top_k=torch.zeros((2, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((2, 1), device=device),
        accept_u=torch.zeros(2, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
    )

    expected = torch.tensor([[3, -1], [4, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_random_top_k_forces_recovery(device):
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([1], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    target_logits = torch.tensor(
        [[0.0, 1.0, 2.0, 9.0]], dtype=torch.float32, device=device
    )
    bonus_token_ids = torch.tensor([2], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0], dtype=torch.int64, device=device)
    temperatures = torch.ones((1, 1), dtype=torch.float32, device=device)
    top_k = torch.tensor([[1]], dtype=torch.int32, device=device)
    top_p = torch.ones((1, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.01], dtype=torch.float32, device=device)
    recover_u = torch.full_like(target_logits, 0.5)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=accept_u,
        recover_u=recover_u,
        do_sampling=True,
    )

    expected = torch.tensor([[3, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_random_greedy_row_accepts_argmax(device):
    # A temperature-0 (greedy) request routed through the random path must
    # accept the draft token deterministically iff it equals the target argmax,
    # even when the raw softmax over the target logits is far from one-hot.
    # `accept_u` is pinned high (0.99) so a soft-softmax accept probability
    # (~0.52 here) would spuriously reject -- the temperature->one-hot collapse
    # is what makes this pass.
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([0, 3], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([2], dtype=torch.int32, device=device)
    target_logits = torch.tensor(
        [[2.0, 1.9, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]], dtype=torch.float32, device=device
    )
    bonus_token_ids = torch.tensor([7], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1], dtype=torch.int64, device=device)
    temperatures = torch.zeros((2, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((2, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((2, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.99, 0.99], dtype=torch.float32, device=device)
    recover_u = torch.full_like(target_logits, 0.5)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=2,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=accept_u,
        recover_u=recover_u,
        do_sampling=True,
    )

    expected = torch.tensor([[0, 3, 7]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_random_greedy_row_recovers_argmax(device):
    # A temperature-0 (greedy) request whose draft token is NOT the target
    # argmax must reject deterministically and recover the argmax, regardless of
    # `accept_u`. `accept_u` is pinned low (0.01) so a soft-softmax accept
    # probability (~0.48 for the drafted token) would spuriously accept.
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([1], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    target_logits = torch.tensor(
        [[2.0, 1.9, 0.0, 0.0]], dtype=torch.float32, device=device
    )
    bonus_token_ids = torch.tensor([7], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0], dtype=torch.int64, device=device)
    temperatures = torch.zeros((1, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((1, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((1, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.01], dtype=torch.float32, device=device)
    recover_u = torch.full_like(target_logits, 0.5)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=accept_u,
        recover_u=recover_u,
        do_sampling=True,
    )

    expected = torch.tensor([[0, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


def test_rejection_sampler_ignores_padded_segment_sentinel(device):
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([1, 0], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1, 0], dtype=torch.int32, device=device)
    # The mismatched out-of-range padding segment must be ignored.
    target_logits = _target_logits_from_tokens([1, 7], device)
    bonus_token_ids = torch.tensor([9, 8], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 2], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 0], dtype=torch.int64, device=device)

    output = sampler(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=bonus_token_ids,
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
    )

    expected = torch.tensor([[1, 9], [8, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("edge", ["ragged", "ties", "nonfinite", "zero_drafts"])
def test_greedy_token_ids_match_logits_path(device, synthetic, edge):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    sampler = RejectionSampler()
    if synthetic:
        sampler.synthetic_mode = True
        sampler.synthetic_conditional_rates = torch.tensor(
            [0.8, 0.5, 0.2], device=device
        )
    torch.manual_seed(17)
    logits = torch.randn(12, 257, dtype=torch.bfloat16)
    if edge == "ties":
        logits[:, 7] = 20
        logits[:, 130] = 20
    elif edge == "nonfinite":
        logits[0, 3] = float("nan")
        logits[0, 132] = float("nan")
        logits[1, 12] = float("inf")
        logits[2] = -float("inf")
    logits = logits.to(device)
    target_indices = torch.tensor([0, 1, 2, 6, 7, 0], dtype=torch.int32, device=device)
    bonus_indices = torch.tensor([3, 5, 8], dtype=torch.int32, device=device)
    lengths = [0, 0, 0] if edge == "zero_drafts" else [3, 0, 2]
    num_drafts = torch.tensor(lengths, dtype=torch.int32, device=device)
    segments = torch.tensor([0, 0, 0, 2, 2, 3], dtype=torch.int64, device=device)
    groups = torch.tensor([0, 1, 2, 0, 1, 0], dtype=torch.int32, device=device)
    gathered = torch.index_select(logits, 0, target_indices)
    drafts = torch.argmax(gathered, dim=-1).to(torch.int32)
    drafts[1] = (drafts[1] + 1) % logits.shape[1]
    accept_u = torch.tensor([0.1, 0.7, 0.3, 0.9, 0.2, 0.0], device=device)
    common = dict(
        draft_token_ids=drafts,
        num_draft_tokens=num_drafts,
        segment_ids=segments,
        group_indices=groups,
        max_draft_tokens=3,
        accept_u=accept_u if synthetic else None,
    )
    bonus_reference = torch.argmax(torch.index_select(logits, 0, bonus_indices), dim=-1)
    expected = sampler(
        target_logits=gathered, bonus_token_ids=bonus_reference, **common
    )
    bonus_ids, target_ids = TPUModelRunner.spec_bonus_and_target_token_ids(
        None, logits, bonus_indices, target_indices
    )
    actual = sampler.greedy_from_token_ids(
        target_token_ids=target_ids, bonus_token_ids=bonus_ids, **common
    )
    assert torch.equal(bonus_ids.cpu(), bonus_reference.cpu())
    assert torch.equal(target_ids.cpu(), torch.argmax(gathered, dim=-1).cpu())
    assert torch.equal(actual.cpu(), expected.cpu())


def _verify_chunk(device, synthetic, filtered, seed=7):
    """3 requests padded to 4; request 1 has no drafts, the last slot is
    padding with the num_reqs sentinel segment."""
    gen = torch.Generator().manual_seed(seed)
    vocab = 64
    logits = torch.randn((12, vocab), generator=gen)
    target_indices = torch.tensor([0, 1, 2, 6, 7, 9, 10], dtype=torch.int32)
    drafts = torch.argmax(torch.index_select(logits, 0, target_indices), dim=-1)
    drafts = drafts.to(torch.int32)
    drafts[1] = (drafts[1] + 1) % vocab
    drafts[-1] = PLACEHOLDER_TOKEN_ID
    chunk = dict(
        logits=logits,
        bonus_indices=torch.tensor([3, 5, 8, 11], dtype=torch.int32),
        target_indices=target_indices,
        draft_token_ids=drafts,
        num_draft_tokens=torch.tensor([3, 0, 3, 0], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 0, 2, 2, 2, 3], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 2, 0, 1, 2, 0], dtype=torch.int32),
        temperatures=torch.tensor([[0.7], [1.0], [0.0], [1.0]]),
        top_k=None,
        top_p=None,
    )
    if filtered:
        chunk["top_k"] = torch.tensor([[5], [0], [0], [0]], dtype=torch.int32)
        chunk["top_p"] = torch.tensor([[1.0], [0.9], [1.0], [1.0]])
    chunk = {k: None if v is None else v.to(device) for k, v in chunk.items()}
    sampler = (
        _synthetic_sampler([0.9, 0.6, 0.3], device) if synthetic else RejectionSampler()
    )
    return sampler, chunk


@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_sample_and_verify_draws_in_program(device, synthetic, filtered):
    """The single-program verify draws from its generator state and returns
    the next one: the same as drawing first and verifying with those draws.
    Off TPU the draws come from the bridge's hash stand-in, so only a TPU run
    reaches the RngBitGenerator op."""
    sampler, chunk = _verify_chunk(device, synthetic, filtered)
    state = torch.from_numpy(uniform_draws.initial_state(3)).to(device)
    sample_u, accept_u, next_state = uniform_draws.uniform_draws(
        state, 4, chunk["logits"].shape[-1], 7
    )
    assert sample_u.dtype == accept_u.dtype == torch.float32
    assert float(sample_u.min()) >= 0.0 and float(sample_u.max()) < 1.0
    expected = _sample_one_row_per_request(
        **chunk,
        max_draft_tokens=3,
        sample_u=sample_u,
        accept_u=accept_u,
        synthetic_conditional_rates=sampler.synthetic_conditional_rates,
        synthetic_mode=sampler.synthetic_mode,
    )
    actual, actual_state = sampler.sample_and_verify(
        chunk["logits"],
        chunk["bonus_indices"],
        chunk["target_indices"],
        chunk["draft_token_ids"],
        chunk["num_draft_tokens"],
        chunk["segment_ids"],
        chunk["group_indices"],
        3,
        chunk["temperatures"],
        chunk["top_k"],
        chunk["top_p"],
        state,
    )
    assert torch.equal(actual.cpu(), expected.cpu())
    assert torch.equal(actual_state.cpu(), next_state.cpu())
    assert not torch.equal(next_state.cpu(), state.cpu())


@pytest.mark.parametrize("synthetic", [False, True])
@pytest.mark.parametrize("filtered", [False, True])
def test_one_row_per_request_accepts_like_unfused_path(device, synthetic, filtered):
    """Given the same accept draws, the verify accepts the same drafts as the
    unfused random rejection sampler, and a greedy request (temperature 0)
    gets the same tokens whatever the noise."""
    sampler, chunk = _verify_chunk(device, synthetic, filtered)
    gen = torch.Generator().manual_seed(11)
    vocab = chunk["logits"].shape[-1]
    accept_u = torch.rand((7,), generator=gen).to(device)
    actual = _sample_one_row_per_request(
        **chunk,
        max_draft_tokens=3,
        sample_u=torch.rand((4, vocab), generator=gen).to(device),
        accept_u=accept_u,
        synthetic_conditional_rates=sampler.synthetic_conditional_rates,
        synthetic_mode=sampler.synthetic_mode,
    )
    segments = chunk["segment_ids"]
    bonus = gumbel_sample(
        torch.index_select(chunk["logits"], 0, chunk["bonus_indices"]),
        chunk["temperatures"],
        torch.rand((4, vocab), generator=gen).to(device),
        chunk["top_k"],
        chunk["top_p"],
    ).view(-1)
    expected = sampler(
        draft_token_ids=chunk["draft_token_ids"],
        num_draft_tokens=chunk["num_draft_tokens"],
        target_logits=torch.index_select(chunk["logits"], 0, chunk["target_indices"]),
        bonus_token_ids=bonus,
        segment_ids=segments,
        group_indices=chunk["group_indices"],
        max_draft_tokens=3,
        temperatures=chunk["temperatures"][segments],
        top_k=None if chunk["top_k"] is None else chunk["top_k"][segments],
        top_p=None if chunk["top_p"] is None else chunk["top_p"][segments],
        accept_u=accept_u,
        recover_u=torch.rand((7, vocab), generator=gen).to(device),
        do_sampling=True,
    )
    actual, expected = actual.cpu(), expected.cpu()
    emitted = (actual != PLACEHOLDER_TOKEN_ID).sum(dim=1)
    assert torch.equal(emitted, (expected != PLACEHOLDER_TOKEN_ID).sum(dim=1))
    for row, count in enumerate(emitted.tolist()):
        assert torch.equal(actual[row, : count - 1], expected[row, : count - 1])
    greedy = (chunk["temperatures"].cpu() == 0).view(-1)
    assert torch.equal(actual[greedy], expected[greedy])


@pytest.mark.parametrize("synthetic", [False, True])
def test_one_row_per_request_samples_the_target_distribution(device, synthetic):
    """Speculative sampling's guarantee: with one draft per request, the first
    emitted token follows the target distribution p, the recovered token the
    residual (p without the draft, renormalized) and the bonus token p."""
    num_reqs, calls, vocab, draft = 500, 40, 8, 4
    row = torch.tensor([1.0, 2.5, 0.3, -1.0, 2.0, 0.0, 1.5, -0.5])
    rates = torch.tensor([0.6], device=device) if synthetic else None
    gen = torch.Generator().manual_seed(5)
    chunk = dict(
        logits=row.repeat(2 * num_reqs, 1).to(device),
        bonus_indices=torch.arange(1, 2 * num_reqs, 2, dtype=torch.int32).to(device),
        target_indices=torch.arange(0, 2 * num_reqs, 2, dtype=torch.int32).to(device),
        draft_token_ids=torch.full((num_reqs,), draft, dtype=torch.int32).to(device),
        num_draft_tokens=torch.ones(num_reqs, dtype=torch.int32).to(device),
        segment_ids=torch.arange(num_reqs).to(device),
        group_indices=torch.zeros(num_reqs, dtype=torch.int32).to(device),
        max_draft_tokens=1,
        temperatures=torch.ones(num_reqs, 1).to(device),
        top_k=None,
        top_p=None,
        synthetic_conditional_rates=rates,
        synthetic_mode=synthetic,
    )
    out = torch.cat(
        [
            _sample_one_row_per_request(
                **chunk,
                sample_u=torch.rand((num_reqs, vocab), generator=gen).to(device),
                accept_u=torch.rand((num_reqs,), generator=gen).to(device),
            ).cpu()
            for _ in range(calls)
        ]
    )
    p = torch.softmax(row.double(), dim=-1)
    residual = torch.where(torch.arange(vocab) == draft, 0.0, p)
    residual /= residual.sum()

    def chi_square(tokens, q):
        observed = torch.bincount(tokens.long(), minlength=vocab).double()
        expected = q * tokens.numel()
        assert observed[expected == 0].sum() == 0
        keep = expected > 0
        return float(((observed - expected)[keep] ** 2 / expected[keep]).sum())

    accepted = out[:, 0] == draft
    # 99.9th percentile of chi-square with 6 / 7 degrees of freedom.
    assert chi_square(out[~accepted, 0], residual) < 22.5
    assert chi_square(out[accepted, 1], p) < 24.3
    if not synthetic:
        assert chi_square(out[:, 0], p) < 24.3


def test_one_row_per_request_is_lossless_for_sampled_drafts(device):
    """DSpark's probabilistic drafting draws each draft from its own
    distribution q; the verify's test (accept with p(x), else sample p
    without x) still emits the target distribution p, whatever q is."""
    num_reqs, calls, vocab = 500, 40, 8
    row = torch.tensor([1.0, 2.5, 0.3, -1.0, 2.0, 0.0, 1.5, -0.5])
    q = torch.softmax(torch.tensor([0.0, 0.5, 2.0, 1.0, -1.0, 0.0, 1.5, 0.3]), -1)
    gen = torch.Generator().manual_seed(9)
    out = []
    for _ in range(calls):
        drafts = torch.multinomial(q, num_reqs, replacement=True, generator=gen)
        out.append(
            _sample_one_row_per_request(
                logits=row.repeat(2 * num_reqs, 1).to(device),
                bonus_indices=torch.arange(1, 2 * num_reqs, 2, dtype=torch.int32).to(
                    device
                ),
                target_indices=torch.arange(0, 2 * num_reqs, 2, dtype=torch.int32).to(
                    device
                ),
                draft_token_ids=drafts.to(torch.int32).to(device),
                num_draft_tokens=torch.ones(num_reqs, dtype=torch.int32).to(device),
                segment_ids=torch.arange(num_reqs).to(device),
                group_indices=torch.zeros(num_reqs, dtype=torch.int32).to(device),
                max_draft_tokens=1,
                temperatures=torch.ones(num_reqs, 1).to(device),
                top_k=None,
                top_p=None,
                sample_u=torch.rand((num_reqs, vocab), generator=gen).to(device),
                accept_u=torch.rand((num_reqs,), generator=gen).to(device),
                synthetic_conditional_rates=None,
                synthetic_mode=False,
            ).cpu()
        )
    first = torch.cat(out)[:, 0]
    p = torch.softmax(row.double(), dim=-1)
    observed = torch.bincount(first.long(), minlength=vocab).double()
    expected = p * first.numel()
    # 99.9th percentile of chi-square with 7 degrees of freedom.
    assert float(((observed - expected) ** 2 / expected).sum()) < 24.3


def _one_draft_chunk(device, num_reqs, row, drafts, temperature=1.0):
    vocab = row.shape[0]
    return dict(
        logits=row.repeat(2 * num_reqs, 1).to(device),
        bonus_indices=torch.arange(1, 2 * num_reqs, 2, dtype=torch.int32).to(device),
        target_indices=torch.arange(0, 2 * num_reqs, 2, dtype=torch.int32).to(device),
        draft_token_ids=drafts.to(torch.int32).to(device),
        num_draft_tokens=torch.ones(num_reqs, dtype=torch.int32).to(device),
        segment_ids=torch.arange(num_reqs).to(device),
        group_indices=torch.zeros(num_reqs, dtype=torch.int32).to(device),
        max_draft_tokens=1,
        temperatures=torch.full((num_reqs, 1), temperature).to(device),
        top_k=None,
        top_p=None,
        synthetic_conditional_rates=None,
        synthetic_mode=False,
    ), vocab


def test_one_row_per_request_ratio_test_for_sampled_drafts(device):
    """Drafts drawn from q with their draft logits: the ratio test accepts
    sum(min(p, q)) of the mass, the first emitted token follows p, and a
    rejection's token follows the residual max(0, p - q)."""
    num_reqs, calls = 500, 40
    row = torch.tensor([1.0, 2.5, 0.3, -1.0, 2.0, 0.0, 1.5, -0.5])
    q_logits = torch.tensor([0.0, 0.5, 2.0, 1.0, -1.0, 0.0, 1.5, 0.3])
    q = torch.softmax(q_logits, -1)
    gen = torch.Generator().manual_seed(11)
    outs = []
    for _ in range(calls):
        drafts = torch.multinomial(q, num_reqs, replacement=True, generator=gen)
        chunk, vocab = _one_draft_chunk(device, num_reqs, row, drafts)
        out = _sample_one_row_per_request(
            **chunk,
            sample_u=torch.rand((num_reqs, vocab), generator=gen).to(device),
            accept_u=torch.rand((num_reqs,), generator=gen).to(device),
            draft_logits=q_logits.repeat(num_reqs, 1).to(device),
            draft_valid=torch.ones(num_reqs, dtype=torch.bool).to(device),
        ).cpu()
        outs.append(out)
    out = torch.cat(outs)
    first = out[:, 0]
    # An accepted draft is followed by its bonus token.
    accepted = out[:, 1] != PLACEHOLDER_TOKEN_ID
    p = torch.softmax(row.double(), dim=-1)
    q = q.double()
    n = first.numel()
    want = float(torch.minimum(p, q).sum())
    assert abs(float(accepted.double().mean()) - want) < 4 * (want / n) ** 0.5

    def chi_square(tokens, dist):
        observed = torch.bincount(tokens.long(), minlength=vocab).double()
        expected = dist * tokens.numel()
        assert observed[expected == 0].sum() == 0
        keep = expected > 0
        return float(((observed - expected)[keep] ** 2 / expected[keep]).sum())

    # 99.9th percentile of chi-square with 7 degrees of freedom.
    assert chi_square(first, p) < 24.3
    residual = torch.clamp(p - q, min=0)
    residual /= residual.sum()
    assert chi_square(first[~accepted], residual) < 24.3


def test_one_row_per_request_greedy_invalid_or_nonfinite_slots_ignore_draft_logits(
    device,
):
    """A greedy request, a slot whose kept logits are not its draft's, or one
    whose logits are not finite verifies exactly as without draft logits."""
    num_reqs, vocab = 64, 8
    gen = torch.Generator().manual_seed(3)
    row = torch.randn(vocab, generator=gen)
    drafts = torch.randint(0, vocab, (num_reqs,), generator=gen)
    sample_u = torch.rand((num_reqs, vocab), generator=gen).to(device)
    accept_u = torch.rand((num_reqs,), generator=gen).to(device)
    q_logits = torch.randn((num_reqs, vocab), generator=gen).to(device)
    # A non-finite logit anywhere in a valid slot's row (here NaN, +inf and an
    # all -inf row) would make its ratio test and residual NaN.
    broken = q_logits.clone()
    broken[0::3, 1] = float("nan")
    broken[1::3, 2] = float("inf")
    broken[2::3] = float("-inf")
    cases = ((0.0, True, q_logits), (1.0, False, q_logits), (1.0, True, broken))
    for temperature, valid, logits in cases:
        chunk, _ = _one_draft_chunk(device, num_reqs, row, drafts, temperature)
        want = _sample_one_row_per_request(
            **chunk, sample_u=sample_u, accept_u=accept_u
        )
        got = _sample_one_row_per_request(
            **chunk,
            sample_u=sample_u,
            accept_u=accept_u,
            draft_logits=logits,
            draft_valid=torch.full((num_reqs,), valid).to(device),
        )
        assert torch.equal(got.cpu(), want.cpu())


def test_random_rejection_nonfinite_draft_logits_keep_the_delta_test(device):
    """The grammar-path verify, like the fused one, verifies a slot whose
    draft logits are NaN (a NaN or +inf logit, or no finite one) exactly as
    without draft logits."""
    sampler = RejectionSampler()
    num_reqs, vocab = 48, 8
    gen = torch.Generator().manual_seed(17)
    row = torch.randn(vocab, generator=gen)
    broken = torch.randn((num_reqs, vocab), generator=gen)
    broken[0::3, 1] = float("nan")
    broken[1::3, 2] = float("inf")
    broken[2::3] = float("-inf")
    chunk = dict(
        draft_token_ids=torch.randint(0, vocab, (num_reqs,), generator=gen)
        .to(torch.int32)
        .to(device),
        num_draft_tokens=torch.ones(num_reqs, dtype=torch.int32).to(device),
        target_logits=row.repeat(num_reqs, 1).to(device),
        bonus_token_ids=torch.zeros(num_reqs, dtype=torch.int32).to(device),
        segment_ids=torch.arange(num_reqs, dtype=torch.int32).to(device),
        group_indices=torch.zeros(num_reqs, dtype=torch.int32).to(device),
        max_draft_tokens=1,
        temperatures=torch.ones(num_reqs, 1).to(device),
        accept_u=torch.rand((num_reqs,), generator=gen).to(device),
        recover_u=torch.rand((num_reqs, vocab), generator=gen).to(device),
        do_sampling=True,
    )
    want = sampler(**chunk)
    got = sampler(
        **chunk,
        draft_logits=broken.to(device),
        draft_valid=torch.ones(num_reqs, dtype=torch.bool).to(device),
    )
    assert torch.equal(got.cpu(), want.cpu())


def test_random_rejection_ratio_test_for_sampled_drafts(device):
    """The grammar-path verify (`RejectionSampler` with do_sampling) takes the
    same ratio test: the first emitted token follows p for drafts from q."""
    sampler = RejectionSampler()
    num_reqs, calls = 400, 30
    row = torch.tensor([1.0, 2.5, 0.3, -1.0, 2.0, 0.0, 1.5, -0.5])
    q_logits = torch.tensor([0.0, 0.5, 2.0, 1.0, -1.0, 0.0, 1.5, 0.3])
    q = torch.softmax(q_logits, -1)
    vocab = row.shape[0]
    gen = torch.Generator().manual_seed(13)
    outs = []
    for _ in range(calls):
        drafts = torch.multinomial(q, num_reqs, replacement=True, generator=gen)
        out = sampler(
            draft_token_ids=drafts.to(torch.int32).to(device),
            num_draft_tokens=torch.ones(num_reqs, dtype=torch.int32).to(device),
            target_logits=row.repeat(num_reqs, 1).to(device),
            bonus_token_ids=torch.zeros(num_reqs, dtype=torch.int32).to(device),
            segment_ids=torch.arange(num_reqs, dtype=torch.int32).to(device),
            group_indices=torch.zeros(num_reqs, dtype=torch.int32).to(device),
            max_draft_tokens=1,
            temperatures=torch.ones(num_reqs, 1).to(device),
            accept_u=torch.rand((num_reqs,), generator=gen).to(device),
            recover_u=torch.rand((num_reqs, vocab), generator=gen).to(device),
            do_sampling=True,
            draft_logits=q_logits.repeat(num_reqs, 1).to(device),
            draft_valid=torch.ones(num_reqs, dtype=torch.bool).to(device),
        ).cpu()
        outs.append(out)
    out = torch.cat(outs)
    first = out[:, 0]
    p = torch.softmax(row.double(), dim=-1)
    observed = torch.bincount(first.long(), minlength=vocab).double()
    expected = p * first.numel()
    assert float(((observed - expected) ** 2 / expected).sum()) < 24.3
    want = float(torch.minimum(p, q.double()).sum())
    rate = float((out[:, 1] != PLACEHOLDER_TOKEN_ID).double().mean())
    assert abs(rate - want) < 4 * (want / first.numel()) ** 0.5


def _row_tokens(chunk, sample_u):
    """Each logits row's token as the vocab-parallel head samples it: a
    greedy request's argmax, else the Gumbel-max of the row at its request's
    temperature with the row's draft token excluded (noise of its request)."""
    logits = chunk["logits"].cpu().float()
    temps = chunk["temperatures"].cpu()[:, 0]
    request = torch.zeros(logits.shape[0], dtype=torch.int64)
    excluded = torch.full((logits.shape[0],), -1, dtype=torch.int64)
    num_drafts = chunk["num_draft_tokens"].cpu()
    for t, (row, seg, group) in enumerate(
        zip(
            chunk["target_indices"].cpu(),
            chunk["segment_ids"].cpu(),
            chunk["group_indices"].cpu(),
            strict=True,
        )
    ):
        if seg < num_drafts.shape[0] and group < num_drafts[seg]:
            request[row] = seg
            excluded[row] = chunk["draft_token_ids"][t]
    for i, row in enumerate(chunk["bonus_indices"].cpu()):
        request[row] = i
    tokens = []
    for row in range(logits.shape[0]):
        t = float(temps[request[row]])
        if t <= SAMPLING_EPS:
            tokens.append(int(torch.argmax(logits[row])))
            continue
        noise = -torch.log(-torch.log(sample_u.cpu()[request[row]]))
        scores = logits[row] / t + noise
        if excluded[row] >= 0:
            scores[excluded[row]] = -float("inf")
        tokens.append(int(torch.argmax(scores)))
    return torch.tensor(tokens, dtype=torch.int32, device=chunk["logits"].device)


def test_synthetic_head_ids_select_like_one_row_per_request(device):
    """Per-row tokens (each row's own draw, noise shared by a request's rows)
    verified as head IDs emit what the one-sample-per-request verify emits
    with the same draws: synthetic acceptance reads no probabilities."""
    sampler, chunk = _verify_chunk(device, synthetic=True, filtered=False)
    gen = torch.Generator().manual_seed(5)
    sample_u = torch.rand((4, chunk["logits"].shape[-1]), generator=gen).to(device)
    accept_u = torch.rand((7,), generator=gen).to(device)
    expected = _sample_one_row_per_request(
        **chunk,
        max_draft_tokens=3,
        sample_u=sample_u,
        accept_u=accept_u,
        synthetic_conditional_rates=sampler.synthetic_conditional_rates,
        synthetic_mode=True,
    )
    actual = sampler.greedy_from_head_ids(
        draft_token_ids=chunk["draft_token_ids"],
        num_draft_tokens=chunk["num_draft_tokens"],
        head_token_ids=_row_tokens(chunk, sample_u),
        bonus_indices=chunk["bonus_indices"],
        target_indices=chunk["target_indices"],
        segment_ids=chunk["segment_ids"],
        group_indices=chunk["group_indices"],
        max_draft_tokens=3,
        accept_u=accept_u,
    )
    assert torch.equal(actual.cpu(), expected.cpu())


def test_synthetic_head_ids_draw_in_program(device):
    sampler, chunk = _verify_chunk(device, synthetic=True, filtered=False)
    head_ids = torch.arange(12, dtype=torch.int32, device=device) * 5
    state = torch.from_numpy(uniform_draws.initial_state(4)).to(device)
    _, accept_u, next_state = uniform_draws.uniform_draws(state, 0, 0, 7)
    args = dict(
        draft_token_ids=chunk["draft_token_ids"],
        num_draft_tokens=chunk["num_draft_tokens"],
        head_token_ids=head_ids,
        bonus_indices=chunk["bonus_indices"],
        target_indices=chunk["target_indices"],
        segment_ids=chunk["segment_ids"],
        group_indices=chunk["group_indices"],
        max_draft_tokens=3,
    )
    expected = sampler.greedy_from_head_ids(**args, accept_u=accept_u)
    actual, actual_state = sampler.synthetic_from_head_ids(**args, rng_state=state)
    assert torch.equal(actual.cpu(), expected.cpu())
    assert torch.equal(actual_state.cpu(), next_state.cpu())


@pytest.mark.parametrize("accept_all", [False, True])
def test_fused_verify_matches_the_verify_program(device, accept_all):
    """The fused decode program's verify (count from a tensor's shape, constant
    no-mismatch index) selects the same tokens and draw state as the verify
    program, also when every draft is accepted (the index's only reader)."""
    sampler, chunk = _verify_chunk(device, synthetic=True, filtered=False)
    if accept_all:
        sampler.synthetic_conditional_rates = torch.ones_like(
            sampler.synthetic_conditional_rates
        )
    head_ids = torch.arange(12, dtype=torch.int32, device=device) * 5
    state = torch.from_numpy(uniform_draws.initial_state(4)).to(device)
    args = dict(
        draft_token_ids=chunk["draft_token_ids"],
        num_draft_tokens=chunk["num_draft_tokens"],
        head_token_ids=head_ids,
        bonus_indices=chunk["bonus_indices"],
        target_indices=chunk["target_indices"],
        segment_ids=chunk["segment_ids"],
        group_indices=chunk["group_indices"],
        max_draft_tokens=3,
    )
    expected, expected_state = sampler.synthetic_from_head_ids(**args, rng_state=state)
    actual, actual_state = fused_draw_and_verify_head_ids(
        args["draft_token_ids"],
        args["head_token_ids"],
        args["bonus_indices"],
        args["target_indices"],
        args["num_draft_tokens"],
        args["segment_ids"],
        args["group_indices"],
        3,
        state,
        sampler.synthetic_conditional_rates,
    )
    assert torch.equal(actual.cpu(), expected.cpu())
    assert torch.equal(actual_state.cpu(), expected_state.cpu())
