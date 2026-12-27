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
"""CPU distribution tests for block verification and probabilistic drafts.

A toy bigram target T and draft D over a small vocab: drafts are sampled
from D (or argmaxed, greedy drafting), the verifier sees T's rows along the
drafted prefix, and the first two emitted tokens must follow T exactly.
"""

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    _block_rejection_sample_with_segment_impl,
    _random_rejection_sample_with_segment_impl,
)

V, K = 6, 3


def _bigrams(seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.softmax(torch.randn(V, V, generator=g) * 1.5, dim=-1)
    d = torch.softmax(torch.log(t) + torch.randn(V, V, generator=g) * 0.8, dim=-1)
    return t, d


def _run(method, probabilistic, t, d, ctx, n_batches=40, batch=1500, seed=0,
         lengths=None):
    g = torch.Generator().manual_seed(seed)
    joint = torch.zeros(V, V, dtype=torch.float64)
    emitted = 0
    steps = 0
    for _ in range(n_batches):
        nd = torch.full((batch,), K, dtype=torch.int32)
        if lengths is not None:
            nd = torch.tensor(lengths, dtype=torch.int32).repeat(batch // len(lengths))
        b = nd.shape[0]
        prev = torch.full((b,), ctx, dtype=torch.long)
        drafts, qrows, prows = [], [], []
        for _k in range(K):
            q = d[prev]
            x = (torch.multinomial(q, 1, generator=g).squeeze(-1)
                 if probabilistic else q.argmax(-1))
            drafts.append(x)
            qrows.append(q)
            prows.append(t[prev])
            prev = x
        bonus_rows = t[prev]
        draft_mat = torch.stack(drafts, 1)
        mask = torch.arange(K).unsqueeze(0) < nd.unsqueeze(1).long()
        draft_ids = draft_mat[mask]
        q_flat = torch.stack(qrows, 1)[mask]
        p_flat = torch.stack(prows, 1)[mask]
        # Bonus sits after the last declared draft.
        last = (nd.long() - 1).clamp(min=0)
        bonus_src = torch.stack(prows + [bonus_rows], 1)[torch.arange(b), nd.long()]
        del last
        bonus = torch.multinomial(bonus_src, 1, generator=g).squeeze(-1)
        seg = torch.repeat_interleave(torch.arange(b), nd.long())
        grp = torch.cat([torch.arange(int(n)) for n in nd]).to(torch.int32)
        n = draft_ids.shape[0]
        args = dict(
            draft_token_ids=draft_ids.to(torch.int32),
            target_logits=torch.log(p_flat),
            num_draft_tokens=nd,
            bonus_token_ids=bonus.to(torch.int32),
            segment_ids=seg.to(torch.int32),
            group_indices=grp,
            max_draft_tokens=K,
            temperatures=torch.ones(n, 1),
            top_k=torch.zeros(n, dtype=torch.int32),
            top_p=torch.ones(n),
            accept_u=torch.rand(n, generator=g),
            recover_u=torch.rand(n, V, generator=g),
            topk_candidates=0,
            apply_topk_topp=False,
            draft_probs=q_flat if probabilistic else None,
            apply_top_k=False,
        )
        if method == "block":
            out = _block_rejection_sample_with_segment_impl(**args)
        else:
            out = _random_rejection_sample_with_segment_impl(
                synthetic_conditional_rates=None, synthetic_mode=False, **args
            )
        n_out = (out != PLACEHOLDER_TOKEN_ID).sum(1)
        assert torch.all(n_out >= 1)
        # Emitted tokens are a contiguous prefix.
        assert torch.all((out[:, 1:] != PLACEHOLDER_TOKEN_ID) <= (out[:, :-1] != PLACEHOLDER_TOKEN_ID))
        y1 = out[:, 0].long()
        y2_sampled = torch.multinomial(t[y1], 1, generator=g).squeeze(-1)
        y2 = torch.where(n_out >= 2, out[:, 1].long(), y2_sampled)
        joint.index_put_((y1, y2), torch.ones(b, dtype=torch.float64), accumulate=True)
        emitted += int(n_out.sum())
        steps += b
    return joint / joint.sum(), emitted / steps


@pytest.mark.parametrize("probabilistic", [True, False])
@pytest.mark.parametrize("method", ["block", "standard"])
def test_preserves_target_distribution(method, probabilistic):
    t, d = _bigrams(1)
    ctx = 2
    emp, _ = _run(method, probabilistic, t, d, ctx)
    exact = (t[ctx].unsqueeze(1) * t).double()
    tv = 0.5 * (emp - exact).abs().sum()
    assert tv < 0.02, f"TV {tv:.4f}"


def test_variable_lengths_preserve_distribution():
    t, d = _bigrams(3)
    ctx = 0
    emp, _ = _run("block", True, t, d, ctx, lengths=[1, 2, 3])
    exact = (t[ctx].unsqueeze(1) * t).double()
    assert 0.5 * (emp - exact).abs().sum() < 0.02


def test_block_accepts_at_least_as_much():
    t, d = _bigrams(2)
    _, al_block = _run("block", True, t, d, 1, n_batches=20)
    _, al_std = _run("standard", True, t, d, 1, n_batches=20)
    _, al_greedy_std = _run("standard", False, t, d, 1, n_batches=20)
    assert al_block >= al_std - 0.02
    print(f"AL block-prob {al_block:.3f} std-prob {al_std:.3f} std-greedy {al_greedy_std:.3f}")


def test_harness_detects_wrong_draft_probs(monkeypatch):
    """Sanity check of the harness: passing a q other than the one the
    drafts were sampled from must break exactness."""
    import sys

    mod = sys.modules[__name__]
    orig = _block_rejection_sample_with_segment_impl

    def wrong_q(**kw):
        kw["draft_probs"] = torch.full_like(kw["draft_probs"], 1.0 / V)
        return orig(**kw)

    monkeypatch.setattr(mod, "_block_rejection_sample_with_segment_impl", wrong_q)
    t, d = _bigrams(1)
    emp, _ = _run("block", True, t, d, 2)
    exact = (t[2].unsqueeze(1) * t).double()
    assert 0.5 * (emp - exact).abs().sum() > 0.1
