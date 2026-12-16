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

import math
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch._dynamo

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampler,
    SparseDraftProbs,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
)
from vllm_torchtpu.structured_decoding.gaad import (
    DRAFT_FLAG_GRAMMAR,
    DRAFT_FLAG_MODEL,
)

pytestmark = pytest.mark.tpu_test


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


def _grammar_case(device):
    # Request 0 drafts [G 10, M 20, G 30]; request 1 drafts [G 100, G 200].
    # The target's argmax disagrees with every GRAMMAR draft and with 20.
    draft_token_ids = torch.tensor(
        [10, 20, 30, 100, 200], dtype=torch.int32, device=device
    )
    draft_flags = torch.tensor([2, 1, 2, 2, 2], dtype=torch.int32, device=device)
    target_logits = torch.zeros((5, 1000), dtype=torch.float32, device=device)
    for row, token in enumerate([11, 99, 31, 101, 201]):
        target_logits[row, token] = 10.0
    return dict(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=torch.tensor([3, 2], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([40, 300], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0, 0, 0, 1, 1], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0, 1, 2, 0, 1], dtype=torch.int64, device=device),
        max_draft_tokens=3,
        draft_flags=draft_flags,
    )


def test_rejection_sampler_greedy_accepts_grammar_drafts(device):
    output = RejectionSampler()(**_grammar_case(device))
    # Request 0: G 10 accepted, M 20 rejected for the target's 99, and the G 30
    # after it rejected with it. Request 1: both G accepted, then the bonus.
    expected = torch.tensor(
        [[10, 99, -1, -1], [100, 200, 300, -1]], dtype=torch.int32, device=device
    )
    assert torch.equal(output, expected)


def test_rejection_sampler_random_accepts_grammar_drafts(device):
    case = _grammar_case(device)
    num_tokens = case["draft_token_ids"].shape[0]
    output = RejectionSampler()(
        **case,
        temperatures=torch.ones((num_tokens, 1), device=device),
        top_k=torch.zeros((num_tokens, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((num_tokens, 1), device=device),
        # u = 1 rejects every MODEL draft the target does not pick.
        accept_u=torch.ones(num_tokens, device=device),
        recover_u=torch.full((num_tokens, 1000), 0.5, device=device),
        do_sampling=True,
    )
    assert output[0, 0].item() == 10
    assert output[0, 2:].tolist() == [-1, -1]
    assert output[1].tolist() == [100, 200, 300, -1]


def _model_and_grammar_case(device):
    # One request drafts [M 10, G 20, M 30]. The target picks both MODEL drafts
    # and disagrees with the GRAMMAR draft between them.
    target_logits = torch.zeros((3, 1000), dtype=torch.float32, device=device)
    for row, token in enumerate([10, 21, 30]):
        target_logits[row, token] = 10.0
    return dict(
        draft_token_ids=torch.tensor([10, 20, 30], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([3], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([40], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0, 0, 0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0, 1, 2], dtype=torch.int64, device=device),
        max_draft_tokens=3,
        draft_flags=torch.tensor(
            [DRAFT_FLAG_MODEL, DRAFT_FLAG_GRAMMAR, DRAFT_FLAG_MODEL],
            dtype=torch.int32,
            device=device,
        ),
    )


def test_rejection_sampler_greedy_accepts_model_drafts_beside_grammar(device):
    output = RejectionSampler()(**_model_and_grammar_case(device))
    assert output.tolist() == [[10, 20, 30, 40]]


def test_rejection_sampler_random_accepts_model_drafts_beside_grammar(device):
    case = _model_and_grammar_case(device)
    num_tokens = case["draft_token_ids"].shape[0]
    output = RejectionSampler()(
        **case,
        temperatures=torch.ones((num_tokens, 1), device=device),
        top_k=torch.zeros((num_tokens, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((num_tokens, 1), device=device),
        # The target gives each MODEL draft about 0.96 and the GRAMMAR draft
        # about 0.00004, so u = 0.5 accepts the MODEL drafts on probability
        # and the GRAMMAR draft only through its flag.
        accept_u=torch.full((num_tokens,), 0.5, device=device),
        recover_u=torch.full((num_tokens, 1000), 0.5, device=device),
        do_sampling=True,
    )
    assert output.tolist() == [[10, 20, 30, 40]]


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


def _segment_info(num_draft_per_seq: list[int], device, num_padding: int = 0):
    """Build segment_ids / group_indices the way the runner does, but with
    numpy."""
    counts = np.asarray(num_draft_per_seq, dtype=np.int64)
    seg = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    starts = np.zeros(len(counts), dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    grp = np.arange(seg.shape[0], dtype=np.int64) - np.repeat(starts, counts)
    if num_padding > 0:
        seg = np.concatenate([seg, np.full(num_padding, len(counts), dtype=np.int64)])
        grp = np.concatenate([grp, np.zeros(num_padding, dtype=np.int64)])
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


@pytest.mark.parametrize("case", GREEDY_CASES, ids=lambda c: c.name)
def test_rejection_sampler_greedy_from_target_argmax(
    case: RejectionSamplerCase, device
):
    """TPU_GREEDY_TOP_TOKENS verifies on the target's argmax tokens; the
    result must equal the target_logits path."""
    sampler = RejectionSampler()
    segment_ids, group_indices = _segment_info(case.num_draft_per_seq, device)
    inputs = dict(
        draft_token_ids=torch.tensor(
            case.draft_tokens, dtype=torch.int32, device=device
        ),
        num_draft_tokens=torch.tensor(
            case.num_draft_per_seq, dtype=torch.int32, device=device
        ),
        bonus_token_ids=torch.tensor(
            case.bonus_tokens, dtype=torch.int64, device=device
        ),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=max(case.num_draft_per_seq),
    )
    target_logits = _target_logits_from_tokens(case.target_tokens, device)

    from_logits = sampler(target_logits=target_logits, **inputs)
    from_argmax = sampler(
        target_logits=None,
        target_argmax=torch.argmax(target_logits, dim=-1),
        **inputs,
    )

    assert torch.equal(from_argmax, from_logits)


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


def test_rejection_sampler_random_skip_topk_topp_matches_full_path(device):
    """apply_topk_topp=False is the identity when top_k == 0 and top_p == 1."""
    sampler = RejectionSampler()
    torch.manual_seed(0)
    draft_token_ids = torch.tensor([1, 2, 3, 0], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([2, 2], dtype=torch.int32, device=device)
    target_logits = torch.randn((4, 8), device=device) * 3
    bonus_token_ids = torch.tensor([4, 5], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
    temperatures = torch.ones((4, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((4, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((4, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.3, 0.6, 0.2, 0.9], dtype=torch.float32, device=device)
    recover_u = torch.rand_like(target_logits)

    outputs = []
    for apply_topk_topp in (True, False):
        outputs.append(
            sampler(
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
                apply_topk_topp=apply_topk_topp,
            )
        )
    assert torch.equal(outputs[0], outputs[1])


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


# torch.rand can return exactly 0.0; a draft that top-k masks out has
# p(x) == 0 and must still be rejected.
@pytest.mark.parametrize("accept_u_value", [0.01, 0.0])
def test_rejection_sampler_random_top_k_forces_recovery(device, accept_u_value):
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
    accept_u = torch.tensor([accept_u_value], dtype=torch.float32, device=device)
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "logits,draft_token,accept_u,expected_greedy",
    [
        pytest.param([5.0, 5.0, 0.0], 0, 0.99, [0, 2], id="accept-first-tie"),
        pytest.param([5.0, 5.0, 0.0], 1, 0.1, [0, -1], id="reject-second-tie"),
        pytest.param([5.0, 5.0, 0.0], 2, 0.1, [0, -1], id="recover-first-tie"),
        pytest.param([5.0, 0.0, 0.0], 1, 0.0, [0, -1], id="reject-zero-draw"),
        pytest.param([5.0, 0.0, 0.0], 0, 0.99, [0, 2], id="accept-sole-maximum"),
    ],
)
@pytest.mark.parametrize(
    "random_accept_u,expected_random",
    [(0.1, [1, 2]), (0.75, [0, -1])],
)
def test_rejection_sampler_mixed_batch_preserves_greedy_decisions(
    device,
    dtype,
    logits,
    draft_token,
    accept_u,
    expected_greedy,
    random_accept_u,
    expected_random,
):
    sampler = RejectionSampler()
    segment_ids, group_indices = _segment_info([1, 1], device)

    output = sampler(
        draft_token_ids=torch.tensor(
            [draft_token, 1], dtype=torch.int32, device=device
        ),
        num_draft_tokens=torch.tensor([1, 1], dtype=torch.int32, device=device),
        target_logits=torch.tensor(
            [logits, [5.0, 5.0, 0.0]], dtype=dtype, device=device
        ),
        bonus_token_ids=torch.tensor([2, 2], dtype=torch.int32, device=device),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=torch.tensor([[0.0], [1.0]], device=device),
        top_k=torch.zeros((2, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((2, 1), device=device),
        accept_u=torch.tensor([accept_u, random_accept_u], device=device),
        # Favor the second tied token during random recovery. Greedy recovery
        # must still return the first argmax, independently of this noise.
        recover_u=torch.tensor([[0.1, 0.99, 0.5], [0.5, 0.5, 0.5]], device=device),
        do_sampling=True,
    )

    expected = torch.tensor(
        [expected_greedy, expected_random], dtype=torch.int32, device=device
    )
    assert torch.equal(output, expected)


@pytest.mark.parametrize(
    "acceptance_rate,draft_token,expected",
    [
        pytest.param(1.0, 1, [[1, 2], [1, 2]], id="accept-non-argmax"),
        pytest.param(0.0, 0, [[0, -1], [0, -1]], id="reject-first-tie"),
        pytest.param(0.0, 1, [[0, -1], [0, -1]], id="reject-second-tie"),
    ],
)
def test_rejection_sampler_synthetic_mixed_ties_follow_acceptance_schedule(
    device,
    acceptance_rate,
    draft_token,
    expected,
):
    sampler = _synthetic_sampler([acceptance_rate], device)
    segment_ids, group_indices = _segment_info([1, 1], device)

    output = sampler(
        draft_token_ids=torch.tensor(
            [draft_token, 1], dtype=torch.int32, device=device
        ),
        num_draft_tokens=torch.tensor([1, 1], dtype=torch.int32, device=device),
        target_logits=torch.tensor([[5.0, 5.0, 0.0], [5.0, 5.0, 0.0]], device=device),
        bonus_token_ids=torch.tensor([2, 2], dtype=torch.int32, device=device),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=torch.tensor([[0.0], [1.0]], device=device),
        top_k=torch.zeros((2, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((2, 1), device=device),
        accept_u=torch.full((2,), 0.1, device=device),
        recover_u=torch.tensor([[0.1, 0.99, 0.5], [0.5, 0.5, 0.5]], device=device),
        do_sampling=True,
    )

    assert torch.equal(output, torch.tensor(expected, dtype=torch.int32, device=device))


def test_rejection_sampler_random_greedy_row_accepts_argmax(device):
    # A temperature-0 (greedy) request routed through the random path must
    # accept the draft token deterministically iff it equals the target argmax,
    # even when the raw softmax over the target logits is far from one-hot.
    # `accept_u` is pinned high (0.99) so a soft-softmax accept probability
    # (~0.52 here) would spuriously reject.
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


@pytest.mark.tpu_test
def test_random_rejection_sample_with_candidate_blocks_matches_full_vocab(device):
    num_reqs, k, vocab_size = 4, 3, 128 * 200
    tokens = num_reqs * k
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(tokens, vocab_size, generator=gen) * 3
    random_drafts = torch.randint(0, vocab_size, (tokens,), generator=gen)
    even = torch.arange(tokens) % 2 == 0
    drafts = torch.where(even, logits.argmax(dim=-1), random_drafts)
    kwargs = dict(
        draft_token_ids=drafts.to(torch.int32).to(device),
        num_draft_tokens=torch.full((num_reqs,), k, dtype=torch.int32, device=device),
        target_logits=logits.to(device),
        bonus_token_ids=torch.arange(num_reqs, dtype=torch.int32, device=device),
        segment_ids=torch.arange(num_reqs, device=device).repeat_interleave(k),
        group_indices=torch.arange(k, device=device).repeat(num_reqs),
        max_draft_tokens=k,
        temperatures=torch.full((tokens, 1), 0.6, device=device),
        top_k=torch.full((tokens, 1), 20, dtype=torch.int32, device=device),
        top_p=torch.full((tokens, 1), 0.95, device=device),
        accept_u=torch.rand(tokens, generator=gen).to(device),
        recover_u=torch.rand(tokens, vocab_size, generator=gen).to(device),
        do_sampling=True,
    )
    sampler = RejectionSampler()
    expected = sampler(**kwargs)
    result = sampler(**kwargs, topk_candidates=64)
    torch.testing.assert_close(result, expected)


def _as_q(dense: torch.Tensor, form: str) -> torch.Tensor | SparseDraftProbs:
    """Convert dense `[rows, vocab]` draft probs to `dense`, `sparse`, or
    `sparse_dup` (splitting each row's non-zeros into duplicate halves)."""
    if form == "dense":
        return dense
    assert form in ("sparse", "sparse_dup"), form
    rows, vocab = dense.shape
    dense_cpu = dense.detach().cpu()
    nz = [torch.nonzero(dense_cpu[r] != 0, as_tuple=True)[0] for r in range(rows)]
    dup = form == "sparse_dup"
    max_nnz = max((int(idx.numel()) for idx in nz), default=0)
    k = (2 * max_nnz if dup else max_nnz) + 1
    token_ids = torch.full((rows, k), -1, dtype=torch.int32)
    probs = torch.zeros((rows, k), dtype=torch.float32)
    for r, idx in enumerate(nz):
        if idx.numel() == 0:
            continue
        ids_r = idx.to(torch.int32)
        probs_r = dense_cpu[r, idx].to(torch.float32)
        if dup:
            ids_r = ids_r.repeat_interleave(2)
            probs_r = probs_r.repeat_interleave(2) * 0.5
        token_ids[r, : ids_r.numel()] = ids_r
        probs[r, : probs_r.numel()] = probs_r
    if rows > 1:
        token_ids[-1, -1] = vocab
    return SparseDraftProbs(token_ids.to(dense.device), probs.to(dense.device))


_Q_FORMS = ("dense", "sparse", "sparse_dup")


@pytest.mark.parametrize("form", _Q_FORMS)
def test_rejection_sampler_random_draft_probs_ratio_and_residual(device, form):
    """Probabilistic drafting: accept iff u < p(x) / q(x); recover from
    max(0, p - q) rather than from p with x removed."""
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([3], dtype=torch.int32, device=device)
    # Slot 0: p(1) = 0.5, q(1) = 0.25 -> ratio 2 -> accepted even at u = 0.9.
    # Slot 1: p(2) = 0.25, q(2) = 1.0 -> ratio 0.25 -> rejected at u = 0.5.
    #   Residual max(0, p - q) = p with token 2 removed = [0.25, 0, 0, 0.5,
    #   0, 0] (token 3 has twice the mass of token 0, while the one-hot
    #   recovery p\{2} would be the same here), so recovered_u picks 3.
    target_logits = torch.full((3, 6), -1e9, device=device)
    target_logits[0, 1] = 0.0
    target_logits[0, 4] = 0.0  # p = [0, .5, 0, 0, .5, 0]
    target_logits[1, 0] = 0.0
    target_logits[1, 2] = 0.0
    target_logits[1, 3] = math.log(2.0)  # p = [.25, 0, .25, .5, 0, 0]
    target_logits[2, 3] = 0.0
    draft_probs = torch.zeros((3, 6), dtype=torch.float32, device=device)
    draft_probs[0, 1] = 0.25
    draft_probs[0, 4] = 0.75
    draft_probs[1, 2] = 1.0
    draft_probs[2, 3] = 1.0
    bonus_token_ids = torch.tensor([5], dtype=torch.int32, device=device)
    segment_ids = torch.tensor([0, 0, 0], dtype=torch.int64, device=device)
    group_indices = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    temperatures = torch.ones((3, 1), dtype=torch.float32, device=device)
    top_k = torch.zeros((3, 1), dtype=torch.int32, device=device)
    top_p = torch.ones((3, 1), dtype=torch.float32, device=device)
    accept_u = torch.tensor([0.9, 0.5, 0.0], dtype=torch.float32, device=device)
    # Equal recovery noise everywhere: the residual's largest entry wins.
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
        draft_probs=_as_q(draft_probs, form),
    )
    expected = torch.tensor([[1, 3, -1, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)

    # The same inputs without draft_probs treat the draft as one-hot:
    # slot 0 then needs u < p(1) = 0.5 and is rejected at u = 0.9; recovery
    # from p with token 1 removed gives token 4.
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
    expected = torch.tensor([[4, -1, -1, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("form", _Q_FORMS)
def test_rejection_sampler_random_draft_probs_residual_subtracts_q(device, form):
    """A residual where the one-hot and the p - q recoveries differ."""
    sampler = RejectionSampler()
    draft_token_ids = torch.tensor([0], dtype=torch.int32, device=device)
    num_draft_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    # p = [.1, .6, .3]; q = [.3, .6, .1]. Draft 0: ratio 1/3, u = 0.5 rejects.
    # One-hot recovery (p without 0) peaks at token 1; p - q = [0, 0, .2]
    # peaks at token 2.
    target_logits = torch.log(torch.tensor([[0.1, 0.6, 0.3]], device=device))
    draft_probs = torch.tensor([[0.3, 0.6, 0.1]], dtype=torch.float32, device=device)
    common = dict(
        draft_token_ids=draft_token_ids,
        num_draft_tokens=num_draft_tokens,
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0], dtype=torch.int64, device=device),
        max_draft_tokens=1,
        temperatures=torch.ones((1, 1), dtype=torch.float32, device=device),
        top_k=torch.zeros((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), dtype=torch.float32, device=device),
        accept_u=torch.tensor([0.5], dtype=torch.float32, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
    )
    with_q = sampler(**common, draft_probs=_as_q(draft_probs, form))
    assert with_q.tolist() == [[2, -1]]
    one_hot = sampler(**common)
    assert one_hot.tolist() == [[1, -1]]


@pytest.mark.parametrize("form", _Q_FORMS)
def test_rejection_sampler_random_draft_probs_zero_q_rejects(device, form):
    """q(x) == 0 rejects instead of dividing by zero, as upstream."""
    sampler = RejectionSampler()
    target_logits = torch.zeros((1, 3), device=device)  # p uniform
    draft_probs = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=device)
    recover_u = torch.full_like(target_logits, 0.5)
    recover_u[0, 2] = 1.0 - 1e-7  # recovery picks token 2
    output = sampler(
        draft_token_ids=torch.tensor([0], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0], dtype=torch.int64, device=device),
        max_draft_tokens=1,
        temperatures=torch.ones((1, 1), dtype=torch.float32, device=device),
        top_k=torch.zeros((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), dtype=torch.float32, device=device),
        accept_u=torch.tensor([0.0], dtype=torch.float32, device=device),
        recover_u=recover_u,
        do_sampling=True,
        draft_probs=_as_q(draft_probs, form),
    )
    assert output.tolist() == [[2, -1]]


@pytest.mark.parametrize(
    "q_spec,match",
    [
        pytest.param((1, 3), "does not match target_logits", id="dense-rows"),
        pytest.param((1, 2, 3), "does not match target_logits", id="dense-3d"),
        pytest.param((2, 1), "does not match target_logits", id="dense-vocab-1"),
        pytest.param(((2,), (2,)), r"\[rows, k\]", id="sparse-1d"),
        pytest.param(((1, 2, 4), (1, 2, 4)), r"\[rows, k\]", id="sparse-3d"),
        pytest.param(((2, 4), (2,)), r"\[rows, k\]", id="sparse-probs-1d"),
        pytest.param(((2, 4), (2, 3)), r"\[rows, k\]", id="sparse-k-mismatch"),
        pytest.param(((1, 4), (1, 4)), r"\[rows, k\]", id="sparse-rows-mismatch"),
    ],
)
def test_rejection_sampler_random_draft_probs_shape_mismatch_raises(
    device, q_spec, match
):
    """q not shaped like target_logits (or sparse [rows, k]) raises eagerly.
    Unpadded rows and [batch, k, vocab] would otherwise fail inside the compiled
    graph with an opaque error; [rows, 1] would broadcast and return wrong tokens."""
    sampler = RejectionSampler()
    target_logits = torch.zeros((2, 3), device=device)
    if isinstance(q_spec[0], tuple):
        ids_shape, probs_shape = q_spec
        draft_probs: torch.Tensor | SparseDraftProbs = SparseDraftProbs(
            torch.zeros(ids_shape, dtype=torch.int32, device=device),
            torch.full(probs_shape, 0.25, dtype=torch.float32, device=device),
        )
    else:
        draft_probs = torch.full(q_spec, 1 / 3, device=device)
    with pytest.raises(ValueError, match=match):
        sampler(
            draft_token_ids=torch.tensor([0, 1], dtype=torch.int32, device=device),
            num_draft_tokens=torch.tensor([2], dtype=torch.int32, device=device),
            target_logits=target_logits,
            bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
            segment_ids=torch.tensor([0, 0], dtype=torch.int64, device=device),
            group_indices=torch.tensor([0, 1], dtype=torch.int64, device=device),
            max_draft_tokens=2,
            temperatures=torch.ones((2, 1), dtype=torch.float32, device=device),
            top_k=torch.zeros((2, 1), dtype=torch.int32, device=device),
            top_p=torch.ones((2, 1), dtype=torch.float32, device=device),
            accept_u=torch.full((2,), 0.5, dtype=torch.float32, device=device),
            recover_u=torch.full_like(target_logits, 0.5),
            do_sampling=True,
            draft_probs=draft_probs,
        )


def test_rejection_sampler_synthetic_random_draft_probs(device):
    """As upstream: with q, the synthetic schedule still decides acceptance,
    q only shapes the max(0, p - q) recovery, and the caller is warned once."""
    sampler = _synthetic_sampler([1.0, 0.0], device)
    # Both rows: p = [.1, .6, .3], q = [.3, .6, .1], draft token 0.
    # Row 0: rate 1.0 accepts, though the ratio test would reject
    # (u * q(0) = .297 > p(0) = .1).
    # Row 1: rate 0.0 rejects; p - q = [0, 0, .2] recovers token 2, where the
    # one-hot recovery (p without 0) would give token 1.
    target_logits = torch.log(torch.tensor([[0.1, 0.6, 0.3]] * 2, device=device))
    draft_probs = torch.tensor(
        [[0.3, 0.6, 0.1]] * 2, dtype=torch.float32, device=device
    )
    segment_ids, group_indices = _segment_info([2], device)
    with mock.patch(
        "vllm_torchtpu.layers.adapter.sample.rejection_sampler.logger"
    ) as log:
        output = sampler(
            draft_token_ids=torch.tensor([0, 0], dtype=torch.int32, device=device),
            num_draft_tokens=torch.tensor([2], dtype=torch.int32, device=device),
            target_logits=target_logits,
            bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=2,
            temperatures=torch.ones((2, 1), dtype=torch.float32, device=device),
            top_k=torch.zeros((2, 1), dtype=torch.int32, device=device),
            top_p=torch.ones((2, 1), dtype=torch.float32, device=device),
            accept_u=torch.tensor([0.99, 0.0], dtype=torch.float32, device=device),
            recover_u=torch.full_like(target_logits, 0.5),
            do_sampling=True,
            draft_probs=draft_probs,
        )
    assert output.tolist() == [[0, 2, -1]]
    log.warning_once.assert_called_once()
    assert "Synthetic" in log.warning_once.call_args.args[0]


@pytest.mark.parametrize(
    "ids_dtype,probs_dtype",
    [
        (torch.float32, torch.float32),
        (torch.bool, torch.float32),
        (torch.int32, torch.int32),
        (torch.int32, torch.bfloat16),
    ],
)
def test_rejection_sampler_sparse_draft_probs_dtype_mismatch_raises(
    device, ids_dtype, probs_dtype
):
    """Swapped or wrong-dtype SparseDraftProbs raises eagerly."""
    target_logits = torch.zeros((2, 3), device=device)
    with pytest.raises(ValueError, match="int32/int64 token_ids"):
        RejectionSampler()(
            draft_token_ids=torch.tensor([0, 1], dtype=torch.int32, device=device),
            num_draft_tokens=torch.tensor([2], dtype=torch.int32, device=device),
            target_logits=target_logits,
            bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
            segment_ids=torch.tensor([0, 0], dtype=torch.int64, device=device),
            group_indices=torch.tensor([0, 1], dtype=torch.int64, device=device),
            max_draft_tokens=2,
            temperatures=torch.ones((2, 1), dtype=torch.float32, device=device),
            top_k=torch.zeros((2, 1), dtype=torch.int32, device=device),
            top_p=torch.ones((2, 1), dtype=torch.float32, device=device),
            accept_u=torch.full((2,), 0.5, dtype=torch.float32, device=device),
            recover_u=torch.full_like(target_logits, 0.5),
            do_sampling=True,
            draft_probs=SparseDraftProbs(
                torch.zeros((2, 4), dtype=ids_dtype, device=device),
                torch.ones((2, 4), dtype=probs_dtype, device=device),
            ),
        )


@pytest.mark.parametrize("form", [None, *_Q_FORMS])
def test_rejection_sampler_synthetic_random_one_hot_target_recovers_draft(device, form):
    # top_k=1 makes the target one-hot at the draft, so a synthetic rejection
    # leaves no residual mass and the row recovers the draft itself.
    sampler = _synthetic_sampler([0.0], device)
    target_logits = torch.tensor([[0.0, 1.0, 9.0, 2.0]], device=device)
    segment_ids, group_indices = _segment_info([1], device)
    draft_probs = (
        None
        if form is None
        else _as_q(torch.tensor([[0.0, 0.0, 1.0, 0.0]], device=device), form)
    )

    output = sampler(
        draft_token_ids=torch.tensor([2], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([3], dtype=torch.int32, device=device),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=1,
        temperatures=torch.ones((1, 1), device=device),
        top_k=torch.ones((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), device=device),
        accept_u=torch.zeros(1, device=device),
        recover_u=torch.tensor([[0.99, 0.99, 0.01, 0.99]], device=device),
        do_sampling=True,
        draft_probs=draft_probs,
    )

    expected = torch.tensor([[2, -1]], dtype=torch.int32, device=device)
    assert torch.equal(output, expected)


@pytest.mark.parametrize("form", _Q_FORMS)
def test_rejection_sampler_synthetic_random_uses_draft_probs_for_recovery(device, form):
    """Synthetic mode warns once and still subtracts q for recovery."""
    sampler = _synthetic_sampler([0.0], device)
    target_logits = torch.log(torch.tensor([[0.1, 0.6, 0.3]], device=device))
    draft_probs = torch.tensor([[0.3, 0.6, 0.1]], dtype=torch.float32, device=device)
    common = dict(
        draft_token_ids=torch.tensor([0], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0], dtype=torch.int64, device=device),
        max_draft_tokens=1,
        temperatures=torch.ones((1, 1), dtype=torch.float32, device=device),
        top_k=torch.zeros((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), dtype=torch.float32, device=device),
        accept_u=torch.tensor([0.0], dtype=torch.float32, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
    )
    with mock.patch(
        "vllm_torchtpu.layers.adapter.sample.rejection_sampler.logger"
    ) as log:
        output = sampler(**common, draft_probs=_as_q(draft_probs, form))
    assert output.tolist() == [[2, -1]]
    log.warning_once.assert_called_once()
    assert "ignores" in log.warning_once.call_args.args[0]


@pytest.mark.parametrize("form", _Q_FORMS)
def test_rejection_sampler_greedy_path_ignores_draft_probs(device, form):
    """As upstream: the greedy path verifies by argmax match, so draft_probs
    does not change its decision; the caller is warned once."""
    sampler = RejectionSampler()
    kwargs = dict(
        draft_token_ids=torch.tensor([1, 2], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([2], dtype=torch.int32, device=device),
        target_logits=torch.tensor([[0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], device=device),
        bonus_token_ids=torch.tensor([0], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0, 0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0, 1], dtype=torch.int64, device=device),
        max_draft_tokens=2,
    )
    expected = sampler(**kwargs)
    with mock.patch(
        "vllm_torchtpu.layers.adapter.sample.rejection_sampler.logger"
    ) as log:
        output = sampler(
            **kwargs,
            draft_probs=_as_q(torch.ones((2, 3), device=device) / 3, form),
        )
    assert torch.equal(output, expected)
    log.warning_once.assert_called_once()
    assert "ignored" in log.warning_once.call_args.args[0]


@pytest.mark.parametrize("apply_topk_topp", [True, False])
def test_rejection_sampler_sparse_draft_probs_matches_dense(device, apply_topk_topp):
    """Sparse and dense q match across segments, padding rows, mixed greedy/
    sampled rows, duplicate ids, placeholder drafts, and non-zero OOB slots."""
    vocab, k, num_drafts, num_padding = 16, 6, [3, 1, 0, 2], 2
    batch, real = len(num_drafts), sum(num_drafts)
    rows = real + num_padding
    gen = torch.Generator().manual_seed(0)
    sampler = RejectionSampler()
    segment_ids, group_indices = _segment_info(num_drafts, device, num_padding)
    num_draft_tokens = torch.tensor(num_drafts, dtype=torch.int32, device=device)
    bonus_token_ids = torch.arange(100, 100 + batch, dtype=torch.int32, device=device)

    ids_dtype = torch.int32 if apply_topk_topp else torch.int64
    differs_from_one_hot = False
    for _ in range(16):
        cand_ids = torch.stack(
            [torch.randperm(vocab, generator=gen)[:k] for _ in range(rows)]
        )
        cand_probs = torch.softmax(torch.randn(rows, k, generator=gen) * 2, dim=-1)
        # Split row 0's leading candidate across duplicate ids before sampling,
        # then mark ~20% of real-row candidates out-of-vocab (non-zero mass) and
        # drop some real drafts to -1.
        cand_ids[0, 1] = cand_ids[0, 0]
        cand_probs[0, :2] = cand_probs[0, 0] * 0.5
        pick = torch.multinomial(cand_probs, 1, generator=gen).squeeze(-1)
        drafts = cand_ids.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
        oob = torch.rand(real, k, generator=gen) < 0.2
        low_oob = -(1 << 32) if ids_dtype == torch.int64 else -1
        high_oob = 1 << 32 if ids_dtype == torch.int64 else vocab
        oob_vals = torch.where(
            torch.rand(real, k, generator=gen) < 0.5, low_oob, high_oob
        )
        cand_ids[:real] = torch.where(oob, oob_vals, cand_ids[:real])
        cand_ids[real:] = torch.randint(-2, vocab + 2, (num_padding, k), generator=gen)
        drafts[:real] = torch.where(
            torch.rand(real, generator=gen) < 0.15, -1, drafts[:real]
        )
        drafts[real:] = -1
        in_vocab = (cand_ids >= 0) & (cand_ids < vocab)
        dense_q = torch.zeros(rows, vocab).scatter_add(
            -1,
            torch.where(in_vocab, cand_ids, 0),
            torch.where(in_vocab, cand_probs, 0.0),
        )
        target_logits = torch.randn(rows, vocab, generator=gen) * 2
        # Keep token 0 just above token 1 so any OOB leak to id 0 flips recovery.
        target_logits[:, :2] = torch.tensor([2.1, 2.0])
        common = dict(
            draft_token_ids=drafts.to(torch.int32).to(device),
            num_draft_tokens=num_draft_tokens,
            target_logits=target_logits.to(device),
            bonus_token_ids=bonus_token_ids,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=max(num_drafts),
            temperatures=torch.where(
                torch.rand(rows, 1, generator=gen) < 0.25, 0.0, 0.8
            ).to(device),
            top_k=torch.randint(0, 8, (rows, 1), generator=gen, dtype=torch.int32).to(
                device
            ),
            top_p=torch.where(torch.rand(rows, 1, generator=gen) < 0.5, 0.85, 1.0).to(
                device
            ),
            accept_u=torch.rand(rows, generator=gen).to(device),
            recover_u=torch.rand(rows, vocab, generator=gen).to(device),
            do_sampling=True,
            apply_topk_topp=apply_topk_topp,
        )
        sparse_out = sampler(
            **common,
            draft_probs=SparseDraftProbs(
                cand_ids.to(ids_dtype).to(device), cand_probs.to(device)
            ),
        )
        assert torch.equal(
            sparse_out, sampler(**common, draft_probs=dense_q.to(device))
        )
        differs_from_one_hot |= not torch.equal(sparse_out, sampler(**common))
    assert differs_from_one_hot


def test_rejection_sampler_sparse_draft_probs_sliced_buffers(device):
    """Fields sliced from larger buffers (non-zero offsets) match dense q."""
    rows, vocab, k = 4, 8, 3
    gen = torch.Generator().manual_seed(7)
    cand_ids = torch.stack(
        [torch.randperm(vocab, generator=gen)[:k] for _ in range(rows)]
    ).to(torch.int32)
    cand_probs = torch.softmax(torch.randn(rows, k, generator=gen), dim=-1)
    # Force row 0 (draft 0) to accept under sparse/dense q (0.99 * 0.1 < p(0))
    # while rejecting under one_hot (0.99 >= p(0)) and poison slices (q(0)=30).
    cand_ids[0] = torch.tensor([0, 1, 2], dtype=torch.int32)
    cand_probs[0] = torch.tensor([0.1, 0.9, 0.0], dtype=torch.float32)
    drafts = cand_ids[:, 0].clone()
    dense_q = torch.zeros(rows, vocab).scatter_add(
        -1, cand_ids.to(torch.int64), cand_probs
    )
    # Surround the slice with poison mass on token 0 so any widened or
    # offset-0 read changes acceptance or recovery.
    big_ids = torch.zeros((rows + 5, k + 3), dtype=torch.int32, device=device)
    big_probs = torch.full((rows + 5, k + 3), 10.0, dtype=torch.float32, device=device)
    sliced_ids = big_ids[3 : 3 + rows, 1 : 1 + k]
    sliced_probs = big_probs[3 : 3 + rows, 1 : 1 + k]
    sliced_ids.copy_(cand_ids.to(device))
    sliced_probs.copy_(cand_probs.to(device))
    target_logits = torch.randn(rows, vocab, generator=gen) * 2
    target_logits[:, :2] = torch.tensor([2.1, 2.0])
    target_logits[0, 2:] = -5.0
    common = dict(
        draft_token_ids=drafts.to(device),
        num_draft_tokens=torch.tensor([2, 2], dtype=torch.int32, device=device),
        target_logits=target_logits.to(device),
        bonus_token_ids=torch.tensor([10, 11], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device),
        max_draft_tokens=2,
        temperatures=torch.full((rows, 1), 0.8, dtype=torch.float32, device=device),
        top_k=torch.zeros((rows, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((rows, 1), dtype=torch.float32, device=device),
        accept_u=torch.tensor([0.99, 0.5, 0.5, 0.5], device=device),
        recover_u=torch.rand(rows, vocab, generator=gen).to(device),
        do_sampling=True,
        apply_topk_topp=False,
    )
    sampler = RejectionSampler()
    sparse_out = sampler(
        **common, draft_probs=SparseDraftProbs(sliced_ids, sliced_probs)
    )
    dense_out = sampler(**common, draft_probs=dense_q.to(device))
    assert torch.equal(sparse_out, dense_out)
    assert not torch.equal(sparse_out, sampler(**common))


def test_rejection_sampler_sparse_draft_probs_recovery_tie_picks_lowest(device):
    """Sparse recovery max() matches argmax() by returning the lowest tied id."""
    target_logits = torch.zeros((1, 4), dtype=torch.float32, device=device)
    dense_q = torch.tensor([[0.5, 0.0, 0.0, 0.5]], dtype=torch.float32, device=device)
    sparse_q = SparseDraftProbs(
        torch.tensor([[0, 3]], dtype=torch.int32, device=device),
        torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device),
    )
    common = dict(
        draft_token_ids=torch.tensor([0], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([9], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0], dtype=torch.int64, device=device),
        max_draft_tokens=1,
        temperatures=torch.ones((1, 1), dtype=torch.float32, device=device),
        top_k=torch.zeros((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), dtype=torch.float32, device=device),
        accept_u=torch.tensor([0.9], dtype=torch.float32, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
        apply_topk_topp=False,
    )
    sampler = RejectionSampler()
    sparse_out = sampler(**common, draft_probs=sparse_q)
    assert sparse_out.tolist() == [[1, -1]]
    assert torch.equal(sparse_out, sampler(**common, draft_probs=dense_q))


def test_rejection_sampler_sparse_draft_probs_low_temp_matches_dense(device):
    """Low non-greedy temperature keeps softmax precision (no logsumexp loss)."""
    target_logits = torch.tensor([[20.0, 20.0, 0.0]], device=device)
    dense_q = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    sparse_q = SparseDraftProbs(
        torch.tensor([[0]], dtype=torch.int32, device=device),
        torch.tensor([[1.0]], dtype=torch.float32, device=device),
    )
    common = dict(
        draft_token_ids=torch.tensor([0], dtype=torch.int32, device=device),
        num_draft_tokens=torch.tensor([1], dtype=torch.int32, device=device),
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([2], dtype=torch.int32, device=device),
        segment_ids=torch.tensor([0], dtype=torch.int64, device=device),
        group_indices=torch.tensor([0], dtype=torch.int64, device=device),
        max_draft_tokens=1,
        temperatures=torch.tensor([[1e-6]], dtype=torch.float32, device=device),
        top_k=torch.zeros((1, 1), dtype=torch.int32, device=device),
        top_p=torch.ones((1, 1), dtype=torch.float32, device=device),
        accept_u=torch.tensor([0.75], dtype=torch.float32, device=device),
        recover_u=torch.full_like(target_logits, 0.5),
        do_sampling=True,
        apply_topk_topp=False,
    )
    sampler = RejectionSampler()
    # With p = [0.5, 0.5, 0.0], accept_u=0.75 rejects 0 and recovers 1;
    # logsumexp would round p(0) to 1.0 and wrongly accept 0.
    sparse_out = sampler(**common, draft_probs=sparse_q)
    assert sparse_out.tolist() == [[1, -1]]
    assert torch.equal(sparse_out, sampler(**common, draft_probs=dense_q))
