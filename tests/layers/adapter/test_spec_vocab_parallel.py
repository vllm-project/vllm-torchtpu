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
"""CPU tests for the vocabulary-parallel speculative verify: TP ranks are
simulated in turn, with the collectives replaced by the stitched result of
every rank's payload."""

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import spec_vocab_parallel as svp

TP = 4
SHARD = 256  # two 128-column blocks per shard
VOCAB = TP * SHARD


class _FakeTP:
    """Runs fn on every rank in turn, repeatedly: each pass's collectives
    return the stitched payloads every rank recorded in the previous pass, so
    after as many passes as there are chained collectives every rank sees the
    real results."""

    PASSES = 4

    def __init__(self, monkeypatch):
        self.prev: dict[int, list[torch.Tensor]] = {}
        self.cur: dict[int, list[torch.Tensor]] = {}
        self.rank = 0
        self.calls = 0
        monkeypatch.setattr(svp, "get_tensor_model_parallel_world_size", lambda: TP)
        monkeypatch.setattr(svp, "tensor_model_parallel_all_gather", self._gather)
        monkeypatch.setattr(svp, "tensor_model_parallel_all_reduce", self._reduce)

    def _record(self, x):
        k = self.calls
        self.calls += 1
        self.cur.setdefault(k, [None] * TP)[self.rank] = x.clone()
        return self.prev.get(k)

    def _gather(self, x, dim=-1):
        seen = self._record(x)
        return torch.cat(seen if seen else [x] * TP, dim=dim)

    def _reduce(self, x):
        seen = self._record(x)
        return sum(seen) if seen else x * TP

    def run(self, fn):
        for _ in range(self.PASSES):
            outs = []
            for r in range(TP):
                self.rank = r
                self.calls = 0
                outs.append(fn(r))
            self.prev, self.cur = self.cur, {}
        return outs


def _shard(full, r):
    return full[:, r * SHARD : (r + 1) * SHARD]


def _start(r):
    return torch.tensor(r * SHARD, dtype=torch.int32)


def _verify_all(fake, logits, draft, t_temps, b_temps, u):
    t = draft.shape[0]
    b = b_temps.shape[0]
    rows = logits.shape[0]
    assert rows == t + b
    target_rows = torch.arange(t)
    bonus_rows = torch.arange(t, t + b)
    outs = fake.run(
        lambda r: svp.verify(
            _shard(logits, r),
            _start(r),
            target_rows,
            bonus_rows,
            draft,
            t_temps,
            b_temps,
            u,
        )
    )
    # Every rank decides alike.
    for o in outs[1:]:
        for a, c in zip(o, outs[0]):
            assert torch.equal(a, c)
    return outs[0]


def test_greedy_matches_full_argmax_with_ties(monkeypatch):
    fake = _FakeTP(monkeypatch)
    torch.manual_seed(0)
    t, b = 6, 3
    logits = torch.randn(t + b, VOCAB).to(torch.bfloat16)
    # Ties across shards and inside a shard: the lowest id must win.
    logits[0, 5] = logits[0, 700] = 50.0
    logits[1, 300] = logits[1, 301] = 50.0
    logits[t, 900] = logits[t, 3] = 60.0
    full_argmax = torch.argmax(logits, dim=-1).to(torch.int32)
    draft = torch.tensor([5, 300, 7, int(full_argmax[3]), 11, -1], dtype=torch.int32)
    zeros_t = torch.zeros(t, 1)
    zeros_b = torch.zeros(b, 1)
    u = torch.rand(t + b, 1 + svp.rng_width(SHARD, TP))
    accepted, recovered, bonus, argmax = _verify_all(
        fake, logits, draft, zeros_t, zeros_b, u
    )
    assert torch.equal(argmax, full_argmax[:t])
    assert torch.equal(accepted, (draft == full_argmax[:t]) & (draft >= 0))
    assert torch.equal(recovered, full_argmax[:t])
    assert torch.equal(bonus, full_argmax[t:])
    assert int(argmax[0]) == 5 and int(argmax[1]) == 300 and int(bonus[0]) == 3


def test_sampling_distribution(monkeypatch):
    """T = 0.7: accept rate is p(x); recovered tokens follow p without x;
    bonus tokens follow p."""
    fake = _FakeTP(monkeypatch)
    torch.manual_seed(1)
    n = 4000
    temp = 0.7
    base = (torch.randn(VOCAB) * 2.0).to(torch.bfloat16)
    p = torch.softmax(base.float() / temp, dim=-1)
    x = int(torch.argsort(p, descending=True)[2])
    logits = base.unsqueeze(0).expand(2 * n, VOCAB).contiguous()
    draft = torch.full((n,), x, dtype=torch.int32)
    temps = torch.full((n, 1), temp)
    u = torch.rand(2 * n, 1 + svp.rng_width(SHARD, TP))
    accepted, recovered, bonus, _ = _verify_all(fake, logits, draft, temps, temps, u)
    assert (
        abs(accepted.float().mean().item() - p[x].item())
        < 4 * (p[x] * (1 - p[x]) / n).sqrt().item() + 1e-3
    )
    resid = p.clone()
    resid[x] = 0
    resid /= resid.sum()
    rec = torch.bincount(recovered.long(), minlength=VOCAB).float() / n
    assert rec[x] == 0
    top = torch.argsort(resid, descending=True)[:8]
    for k in top:
        sd = (resid[k] * (1 - resid[k]) / n).sqrt()
        assert abs(rec[k] - resid[k]) < 5 * sd + 1e-3
    bon = torch.bincount(bonus.long(), minlength=VOCAB).float() / n
    for k in torch.argsort(p, descending=True)[:8]:
        sd = (p[k] * (1 - p[k]) / n).sqrt()
        assert abs(bon[k] - p[k]) < 5 * sd + 1e-3


def test_full_mass_on_draft_is_accepted(monkeypatch):
    fake = _FakeTP(monkeypatch)
    logits = torch.full((2, VOCAB), -1e4).to(torch.bfloat16)
    logits[0, 10] = 0.0
    logits[1, 10] = 0.0
    draft = torch.tensor([10], dtype=torch.int32)
    u = torch.ones(2, 1 + svp.rng_width(SHARD, TP)) * 0.999
    accepted, recovered, _, _ = _verify_all(
        fake, logits, draft, torch.ones(1, 1), torch.ones(1, 1), u
    )
    # p(x) == 1 in f32: accepted for any u < 1.
    assert bool(accepted[0])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_token_logprobs_match_full(monkeypatch, dtype):
    fake = _FakeTP(monkeypatch)
    torch.manual_seed(2)
    logits = (torch.randn(5, VOCAB) * 3).to(dtype)
    tokens = torch.tensor([[0], [255], [256], [1023], [600]])
    logits[4, 600] = logits[4, 17] = logits[4].max() + 1  # a tie for the rank
    outs = fake.run(
        lambda r: svp.token_logprobs(_shard(logits, r), _start(r), tokens, 3)
    )
    ids, lp, ranks = outs[0]
    want_logit = logits.gather(-1, tokens)
    want_lp = want_logit.float() - torch.logsumexp(logits.float(), -1, keepdim=True)
    want_rank = (logits >= want_logit).sum(-1, dtype=torch.int32)
    assert torch.equal(ids[:, :1].long(), tokens)
    torch.testing.assert_close(lp[:, :1], want_lp, rtol=0, atol=1e-5)
    assert torch.equal(ranks, want_rank)
    top_vals, _ = torch.topk(logits.float(), 3, dim=-1)
    want_top = top_vals - torch.logsumexp(logits.float(), -1, keepdim=True)
    torch.testing.assert_close(lp[:, 1:], want_top, rtol=0, atol=1e-5)
    # Each returned id carries its logit (tie order may differ from a
    # full-vocabulary topk); row 4 ties at the top.
    torch.testing.assert_close(
        logits.float().gather(-1, ids[:, 1:].long()), top_vals, rtol=0, atol=0
    )
    assert set(ids[4, 1:3].tolist()) == {17, 600}
