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
"""The candidate-only sampling fast paths (VLLM_TPU_SAMPLER_CANDIDATES_ONLY,
VLLM_TPU_CANDIDATE_SAMPLING) against their full-vocab references, on CPU."""

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    apply_top_k_top_p,
    apply_top_k_top_p_candidates,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.rejection_sampler import (
    TEMPERATURE_EPS,
    _candidate_target_dist,
    _full_vocab_target_dist,
    assemble_rejection_output,
    assemble_rejection_output_dense,
)
from vllm_torchtpu.models.qwen4_exp.experimental.sample.top_k_top_p import (
    blocked_argmax,
    first_argmax_ids,
    top_k_top_p_candidate_logits,
)

VOCAB_BLOCKS, NUM_BLOCKS = 16, 8
VOCAB = VOCAB_BLOCKS * CANDIDATE_BLOCK


def _logits(rows, seed, coarse):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, VOCAB, generator=g) * 4
    # Coarse values: many ties, also at the row max and the top-k cutoff.
    return torch.round(x * 2) / 2 if coarse else x


def _sampling(rows, seed):
    """Rows 0..rows-2 active (1 <= top_k <= NUM_BLOCKS // 2), last row padded."""
    g = torch.Generator().manual_seed(seed + 1)
    top_k = torch.randint(1, NUM_BLOCKS // 2 + 1, (rows, 1), generator=g)
    top_p = torch.rand(rows, 1, generator=g) * 0.5 + 0.5
    top_p[0] = 1.0  # top-k only
    top_k[-1], top_p[-1] = 0, 1.0
    temperatures = torch.rand(rows, 1, generator=g) + 0.3
    return temperatures, top_k, top_p


@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_blocked_argmax_matches_argmax(seed, coarse):
    logits = _logits(9, seed, coarse)
    logits[1] = 0.0  # all tied: first index
    logits[2, 5] = logits[2, VOCAB - 3] = logits[2].max() + 1  # tie across blocks
    assert torch.equal(blocked_argmax(logits), torch.argmax(logits, dim=-1))


def test_first_argmax_ids_takes_the_smallest_tied_vocab_id():
    # Entries gathered out of vocab order: the tied maxima's smallest vocab id
    # wins, not the first position (a full-vocab argmax's tie rule).
    values = torch.tensor(
        [
            [1.0, 3.0, 2.0, 3.0, 3.0],
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [4.0, 1.0, 2.0, 3.0, 0.0],
        ]
    )
    ids = torch.tensor([[7, 900, 3, 41, 260], [512, 9, 300, 8, 77], [6, 1, 2, 3, 4]])
    assert first_argmax_ids(values, ids).tolist() == [41, 8, 6]


@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_top_k_top_p_candidate_logits_matches_full_row(seed, coarse):
    rows = 6
    logits = _logits(rows, seed, coarse)
    temperatures, top_k, top_p = _sampling(rows, seed)

    def scale(x):
        return x.to(torch.float32) / (temperatures + TEMPERATURE_EPS)

    ids, masked = top_k_top_p_candidate_logits(logits, scale, top_k, top_p, NUM_BLOCKS)
    ref = apply_top_k_top_p_candidates(scale(logits), top_k, top_p, NUM_BLOCKS)
    assert ids.shape == masked.shape == (rows, NUM_BLOCKS * CANDIDATE_BLOCK)
    assert torch.equal(torch.gather(ref, 1, ids), masked)
    outside = torch.ones_like(ref, dtype=torch.bool).scatter(1, ids, False)
    active = (top_k > 0).squeeze(-1)
    assert torch.all(ref[active][outside[active]] == MASKED_LOGIT_VALUE)
    # Padded rows: the unmasked scaled candidates.
    assert torch.equal(masked[~active], torch.gather(scale(logits), 1, ids)[~active])


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("tpu", marks=pytest.mark.tpu_test)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_top_k_top_p_candidate_logits_with_masked_logits_compiled(device, dtype):
    gen = torch.Generator().manual_seed(0)
    vocab_size = 128 * 400
    logits = (torch.randn(4, vocab_size, generator=gen) * 3).to(dtype)
    logits[:, -200:] = float("-inf")
    logits[:, 5000] = float("-inf")
    logits[3] = float("-inf")
    logits[3, 100:160] = torch.randn(60, generator=gen).to(dtype)
    # Padded row (top_k = 0) gets the unmasked candidates; at temperature > 1
    # a missing -inf restore leaks finfo.min / temperature there.
    logits = torch.cat([logits, logits[3:4]])
    top_k = torch.tensor([[20], [20], [20], [20], [0]], dtype=torch.int32)
    top_p_val = 1.0 if dtype == torch.bfloat16 else 0.95
    top_p = torch.tensor([[top_p_val]] * 4 + [[1.0]], dtype=torch.float32)
    temperatures = torch.tensor([[0.5]] * 4 + [[2.0]], dtype=torch.float32)

    def scale(x, t):
        return x.to(torch.float32) / t

    expected = apply_top_k_top_p(scale(logits, temperatures), top_k, top_p)
    compiled = torch.compile(
        lambda x, k, p, t: top_k_top_p_candidate_logits(
            x, lambda y: scale(y, t), k, p, 64
        ),
        backend="eager" if device == "cpu" else "tpu",
        fullgraph=True,
        dynamic=False,
    )
    ids, masked = compiled(
        logits.to(device), top_k.to(device), top_p.to(device), temperatures.to(device)
    )
    ids, masked = ids.cpu(), masked.cpu()
    torch.testing.assert_close(masked, torch.gather(expected, 1, ids), rtol=0, atol=0)
    outside = torch.ones_like(expected, dtype=torch.bool).scatter(1, ids, False)
    active = (top_k > 0).squeeze(-1)
    assert torch.all(expected[active][outside[active]] == MASKED_LOGIT_VALUE)


@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_candidate_target_dist_matches_full_vocab(seed, coarse):
    rows = 8
    logits = _logits(rows, seed, coarse)
    temperatures, top_k, top_p = _sampling(rows, seed)
    g = torch.Generator().manual_seed(seed + 2)
    argmax = torch.argmax(logits, dim=-1)
    # Drafts: the target argmax (accepted), a random token (mostly outside the
    # candidates) and the placeholder -1.
    draft = torch.randint(0, VOCAB, (rows,), generator=g)
    draft[::3] = argmax[::3]
    draft[1] = -1
    # Keep token 0 (the clamped placeholder) among the candidates, so only the
    # valid-draft mask keeps it in the recovery distribution.
    logits[1, 0] = logits[1].max()
    recover_u = torch.rand(rows, VOCAB, generator=g)
    recover_u[1, 0] = 1.0  # ... where it then wins the recovery draw
    args = (draft, logits, temperatures, top_k, top_p, recover_u, NUM_BLOCKS)
    got = _candidate_target_dist(*args)
    want = _full_vocab_target_dist(*args)
    assert torch.equal(got[0], want[0])  # target argmax, padded rows too
    active = (top_k > 0).squeeze(-1)
    torch.testing.assert_close(got[1][active], want[1][active], rtol=1e-5, atol=1e-7)
    assert torch.equal(got[3][active], want[3][active])
    live = active & want[3]
    assert torch.equal(got[2][live], want[2][live])


def _layout(num_draft, max_draft, pad):
    """Spec-decode metadata: one slot per declared draft, then `pad` padding slots
    whose segment id is past the batch."""
    seg, grp = [], []
    for r, n in enumerate(num_draft):
        seg += [r] * n
        grp += list(range(n))
    seg += [len(num_draft)] * pad
    grp += [0] * pad
    return (
        torch.tensor(num_draft, dtype=torch.int32),
        torch.tensor(seg, dtype=torch.int32),
        torch.tensor(grp, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "num_draft, pad",
    [([3, 3, 3], 0), ([3, 0, 2, 1], 2), ([0, 0], 3), ([1], 0), ([3, 2], 5)],
)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_assemble_rejection_output_dense_matches(num_draft, pad, seed):
    max_draft = 3
    num_draft_t, seg, grp = _layout(num_draft, max_draft, pad)
    total, batch = seg.shape[0], len(num_draft)
    g = torch.Generator().manual_seed(seed)
    args = (
        torch.rand(total, generator=g) < 0.6,  # accepted (rejected drafts too)
        torch.randint(0, 1000, (total,), generator=g, dtype=torch.int32),
        torch.randint(0, 1000, (total,), generator=g, dtype=torch.int32),
        num_draft_t,
        torch.randint(0, 1000, (batch,), generator=g, dtype=torch.int32),
        seg,
        grp,
        max_draft,
    )
    assert torch.equal(
        assemble_rejection_output_dense(*args), assemble_rejection_output(*args)
    )
