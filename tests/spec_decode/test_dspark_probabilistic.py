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
"""CPU tests for DSpark probabilistic drafting (q sampling + q lookup)."""

from types import SimpleNamespace

import torch

from vllm_torchtpu.spec_decode import dspark
from vllm_torchtpu.spec_decode.dspark import DSparkProposer, _probabilistic_markov

V, H, BLOCK = 8, 4, 3


class _FakeDraft:
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(H, V, generator=g)
        self.markov = torch.randn(V, V, generator=g) * 0.7

    def compute_draft_logits(self, h):
        return h @ self.w

    def markov_embed(self, prev):
        return prev

    def markov_bias(self, prev):
        return self.markov[prev]

    def map_draft_to_target(self, ids):
        return ids


def _probs_fn():
    f = dspark._draft_probs_from_logits
    return getattr(f, "_torchdynamo_orig_callable", f)


def test_markov_samples_follow_returned_q():
    draft = _FakeDraft()
    rows = 4000
    hidden = torch.randn(1, BLOCK, H).expand(rows, BLOCK, H).reshape(rows * BLOCK, H)
    prev = torch.full((rows,), 3, dtype=torch.long)
    temps = torch.full((rows,), 0.8)
    counts = torch.zeros(V)
    q0 = None
    for step in range(10):
        ids, q_logits = _probabilistic_markov(
            draft, hidden, prev, rows, BLOCK, 0, temps,
            torch.tensor(step + 1, dtype=torch.int32),
        )
        assert ids.shape == (rows, BLOCK) and q_logits.shape == (rows, BLOCK, V)
        q0 = torch.softmax(q_logits[0, 0].float(), -1)
        counts += torch.bincount(ids[:, 0], minlength=V).float()
        # Step 2's q depends on the sampled step-1 token (Markov bias).
        r = int((ids[:, 0] != ids[0, 0]).nonzero()[0])
        assert not torch.equal(q_logits[0, 1], q_logits[r, 1])
    emp = counts / counts.sum()
    assert 0.5 * (emp - q0).abs().sum() < 0.02


def test_greedy_rows_take_argmax():
    draft = _FakeDraft()
    rows = 16
    hidden = torch.randn(rows * BLOCK, H)
    prev = torch.arange(rows) % V
    temps = torch.zeros(rows)
    ids, q_logits = _probabilistic_markov(
        draft, hidden, prev, rows, BLOCK, 0, temps, torch.tensor(5, dtype=torch.int32)
    )
    logits = (hidden @ draft.w).view(rows, BLOCK, V)
    expect = (logits[:, 0] + draft.markov[prev]).argmax(-1)
    assert torch.equal(ids[:, 0], expect)


def test_take_draft_probs_maps_rows_by_request(monkeypatch):
    K = 2
    q_chunk = torch.randn(3, K, V).to(torch.bfloat16)  # 3 bucketed rows
    stub = SimpleNamespace(
        probabilistic=True,
        speculative_config=SimpleNamespace(num_speculative_tokens=K),
        _draft_q=[(q_chunk, 0, ["a", "b"])],
    )
    # Verify order differs from the proposal order; "b" verifies 1 draft.
    monkeypatch.setattr(dspark, "_draft_probs_from_logits", _probs_fn())
    out = DSparkProposer.take_draft_probs(stub, ["b", "a"], [1, 2], 4)
    flat = q_chunk.reshape(-1, V).float()
    expect_rows = [1 * K + 0, 0 * K + 0, 0 * K + 1, 0]
    assert torch.allclose(out, torch.softmax(flat[expect_rows], -1))
    # Unknown request -> None (verifier falls back to one-hot, still exact).
    assert DSparkProposer.take_draft_probs(stub, ["zz"], [1], 1) is None
