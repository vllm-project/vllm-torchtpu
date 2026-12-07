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
"""MiniMax M3's fused non-greedy verify (spec_verify.FUSED_SPEC_VERIFY): its
exact reductions (synthetic acceptance, top-p without top-k)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RejectionSampler,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.models.minimax_m3.experimental import spec_verify

K = 7
SAMPLING_EPS = 1e-5


def _spec_config(synthetic: bool):
    if not synthetic:
        return None
    return SimpleNamespace(
        rejection_sample_method="synthetic",
        # Mean acceptance length ~4 of 7, so both bonus and recovered tokens
        # occur.
        synthetic_acceptance_rates=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
    )


def _segment_info(lengths):
    counts = np.asarray(lengths, dtype=np.int64)
    seg = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    starts = np.zeros(len(counts), dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    grp = np.arange(seg.shape[0], dtype=np.int64) - np.repeat(starts, counts)
    return torch.from_numpy(seg), torch.from_numpy(grp)


def _impl(sampler, kwargs, **overrides):
    kw = dict(kwargs, **overrides)
    return spec_verify._random_rejection_sample_with_segment_impl(
        kw["draft_token_ids"],
        kw["target_logits"],
        kw["num_draft_tokens"],
        kw["bonus_token_ids"],
        kw["segment_ids"],
        kw["group_indices"],
        kw["max_draft_tokens"],
        kw["temperatures"],
        kw["top_k"],
        kw["top_p"],
        kw["accept_u"],
        kw["recover_u"],
        sampler.synthetic_conditional_rates,
        sampler.synthetic_mode,
        0,
        kw.get("apply_topk_topp", True),
        kw.get("draft_probs"),
        kw.get("apply_top_k", True),
    )


@pytest.mark.parametrize("with_draft_probs", [False, True])
@pytest.mark.parametrize("apply_topk_topp", [True, False])
def test_synthetic_recovers_rejected_rows_only(apply_topk_topp, with_draft_probs):
    """Synthetic sampling recovers one row per request. The tokens must match
    recovering every draft row and keeping the first rejected slot (the
    shared rejection sampler), at the served bucket (64 requests x 7 drafts)
    with padding, short drafts, greedy rows and top-k rows."""
    num_reqs, k, vocab_size = 64, 7, 128 * 64
    rates = [0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.2]
    sampler = RejectionSampler(
        SimpleNamespace(
            rejection_sample_method="synthetic", synthetic_acceptance_rates=rates
        )
    )
    gen = torch.Generator().manual_seed(0)
    lengths = [k] * num_reqs
    for i in range(1, num_reqs, 5):
        lengths[i] = i % k
    rows = num_reqs * k
    used = sum(lengths)
    segment_ids, group_indices = _segment_info(lengths)
    # Rows past the last draft are bucket padding with a sentinel segment.
    segment_ids = torch.cat([segment_ids, torch.full((rows - used,), num_reqs)])
    group_indices = torch.cat(
        [group_indices, torch.zeros((rows - used,), dtype=torch.int64)]
    )
    logits = torch.randn(rows, vocab_size, generator=gen) * 4
    drafts = torch.where(
        torch.rand(rows, generator=gen) < 0.5,
        logits.argmax(dim=-1),
        torch.randint(0, vocab_size, (rows,), generator=gen),
    )
    drafts[used:] = -1
    temperatures = torch.ones((rows, 1))
    temperatures[::9] = 0.0
    top_k = torch.zeros((rows, 1), dtype=torch.int32)
    top_k[::4] = 40
    top_p = torch.full((rows, 1), 0.95)
    draft_probs = None
    if with_draft_probs:
        draft_probs = torch.softmax(torch.randn(rows, vocab_size, generator=gen), -1)
    kwargs = dict(
        draft_token_ids=drafts.to(torch.int32),
        num_draft_tokens=torch.tensor(lengths, dtype=torch.int32),
        target_logits=logits,
        bonus_token_ids=torch.arange(num_reqs, dtype=torch.int32),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=k,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        accept_u=torch.rand(rows, generator=gen),
        recover_u=torch.rand(rows, vocab_size, generator=gen),
        apply_topk_topp=apply_topk_topp,
        draft_probs=draft_probs,
    )
    output = _impl(sampler, kwargs)
    with torch.compiler.set_stance("force_eager"):
        shared = sampler(**kwargs, do_sampling=True)
    assert torch.equal(output, shared)

    # Reference: recover every row, then take the first rejected slot.
    recovered = spec_verify._recover_tokens(
        kwargs["target_logits"],
        kwargs["draft_token_ids"].to(torch.int64),
        kwargs["temperatures"],
        kwargs["top_k"],
        kwargs["top_p"],
        kwargs["recover_u"],
        0,
        apply_topk_topp,
        draft_probs,
    )
    conditional = sampler.synthetic_conditional_rates
    accept_u = kwargs["accept_u"]
    expected = torch.full((num_reqs, k + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
    row = 0
    for req, length in enumerate(lengths):
        for slot in range(length):
            token = int(drafts[row + slot])
            if token >= 0 and accept_u[row + slot] < conditional[slot]:
                expected[req, slot] = token
            else:
                expected[req, slot] = recovered[row + slot]
                break
        else:
            expected[req, length] = req
        row += length
    assert torch.equal(output, expected)


@pytest.mark.parametrize("synthetic", [False, True])
def test_skip_top_k_matches_full_path(synthetic):
    """apply_top_k=False (no request sets top-k) gives the same tokens as the
    full top-k + top-p path at the served bucket, synthetic or not."""
    num_reqs, k, vocab_size = 64, 7, 128 * 64
    rows = num_reqs * k
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(rows, vocab_size, generator=gen) * 4
    drafts = torch.where(
        torch.rand(rows, generator=gen) < 0.5,
        logits.argmax(dim=-1),
        torch.randint(0, vocab_size, (rows,), generator=gen),
    )
    temperatures = torch.ones((rows, 1))
    temperatures[::9] = 0.0
    segment_ids, group_indices = _segment_info([k] * num_reqs)
    kwargs = dict(
        draft_token_ids=drafts.to(torch.int32),
        num_draft_tokens=torch.full((num_reqs,), k, dtype=torch.int32),
        target_logits=logits,
        bonus_token_ids=torch.arange(num_reqs, dtype=torch.int32),
        segment_ids=segment_ids,
        group_indices=group_indices,
        max_draft_tokens=k,
        temperatures=temperatures,
        top_k=torch.zeros((rows, 1), dtype=torch.int32),
        top_p=torch.full((rows, 1), 0.95),
        accept_u=torch.rand(rows, generator=gen),
        recover_u=torch.rand(rows, vocab_size, generator=gen),
    )
    sampler = RejectionSampler(
        _spec_config(True) if synthetic else None,
    )
    expected = _impl(sampler, kwargs)
    result = _impl(sampler, kwargs, apply_top_k=False)
    assert torch.equal(result, expected)
    # Positive control: the inputs reject and recover somewhere.
    assert bool((expected[:, :k] != kwargs["draft_token_ids"].view(num_reqs, k)).any())


def test_apply_top_k_top_p_skip_top_k_is_exact_without_top_k():
    gen = torch.Generator().manual_seed(2)
    logits = torch.randn(16, 4096, generator=gen) * 4
    top_k = torch.zeros((16, 1), dtype=torch.int32)
    top_p = torch.rand((16, 1), generator=gen)
    top_p[::3] = 1.0
    expected = apply_top_k_top_p(logits, top_k, top_p)
    assert torch.equal(spec_verify.apply_top_k_top_p(logits, top_k, top_p), expected)
    result = spec_verify.apply_top_k_top_p(logits, top_k, top_p, apply_top_k=False)
    assert torch.equal(result, expected)
    # With top-k set on a row the skip is not exact, so the caller must not
    # take it then.
    top_k[0] = 5
    assert not torch.equal(
        spec_verify.apply_top_k_top_p(logits, top_k, top_p),
        spec_verify.apply_top_k_top_p(logits, top_k, top_p, apply_top_k=False),
    )
