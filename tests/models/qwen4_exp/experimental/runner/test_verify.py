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
"""The fused non-greedy verify program (VLLM_TPU_VERIFY_FUSED) against the
separate gathers, bonus sample and rejection sampler, on CPU (eager bodies)."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as shared_rs
from vllm_torchtpu.models.qwen4_exp.experimental.runner import verify
from vllm_torchtpu.models.qwen4_exp.experimental.sample import (
    rejection_sampler as folder_rs,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

_shared_random = getattr(
    shared_rs._random_rejection_sample_with_segment,
    "_torchdynamo_orig_callable",
    shared_rs._random_rejection_sample_with_segment,
)

# Top-k candidate blocks of a 1024-token vocabulary (8 blocks of 128): rows
# must keep 1 <= top_k <= 4 for the candidate path.
_BLOCKS = 8


def _runner_sample(*args, **kwargs):
    """The runner's sampler, `TPUModelRunner.sample_from_logits`, unwrapped."""
    runner = SimpleNamespace()
    runner._apply_temperature = TPUModelRunner._apply_temperature.__get__(runner)
    return TPUModelRunner.sample_from_logits.__wrapped__(runner, *args, **kwargs)


def _inputs(seed: int, reqs: int = 4, k: int = 3, vocab: int = 1024, top_k=None):
    g = torch.Generator().manual_seed(seed)
    tokens = reqs * (k + 1)
    logits = torch.randn(tokens, vocab, generator=g) * 4
    bonus_idx = torch.arange(reqs, dtype=torch.int32) * (k + 1) + k
    target_idx = torch.tensor(
        [r * (k + 1) + j for r in range(reqs) for j in range(k)], dtype=torch.int32
    )
    drafts = torch.randint(0, vocab, (reqs * k,), generator=g, dtype=torch.int32)
    # Some drafts are the target argmax, so some get accepted.
    drafts[::2] = logits[target_idx.long()].argmax(-1)[::2].to(torch.int32)
    draft_lengths = torch.full((reqs,), k, dtype=torch.int32)
    segment_ids = torch.arange(reqs).repeat_interleave(k)
    group_indices = torch.arange(k, dtype=torch.int32).repeat(reqs)
    temps = torch.tensor([[0.0], [0.7], [1.0], [1.3]])[:reqs]
    if top_k is None:
        top_k = [0, 5, 20, 0]
    top_k = torch.tensor(top_k, dtype=torch.int32)[:reqs, None]
    top_p = torch.tensor([[1.0], [0.9], [1.0], [0.8]])[:reqs]
    u = torch.rand(
        verify._verify_uniforms_count(reqs, vocab, (reqs * k,), reqs * k),
        generator=g,
    )
    return (
        logits,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        u,
        drafts,
        draft_lengths,
        segment_ids,
        group_indices,
        k,
    )


def _separate(args, topk_candidates=0):
    """The separate programs from shared code: the three uniform draws in
    `_sample_spec_verify_fused`'s order (bonus [rows, vocab], accept [drafts],
    recover [targets, vocab]) sliced by hand, the runner's sampler for the
    bonus token and the shared rejection sampler."""
    (logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
     grp, k) = args  # fmt: skip
    rows, vocab = bonus_idx.shape[0], logits.shape[-1]
    n_bonus, n_accept = rows * vocab, drafts.shape[0]
    bonus_u = u[:n_bonus].view(rows, vocab)
    accept_u = u[n_bonus : n_bonus + n_accept]
    recover_u = u[n_bonus + n_accept :].view(target_idx.shape[0], vocab)
    bonus_logits = logits[bonus_idx.long()]
    target_logits = logits[target_idx.long()]
    bonus = _runner_sample(
        bonus_logits, temps, bonus_u, top_k, top_p, topk_candidates=topk_candidates
    ).view(-1)
    return _shared_random(
        drafts, target_logits, lens, bonus, seg, grp, k, temps[seg], top_k[seg],
        top_p[seg], accept_u, recover_u, None, False, topk_candidates,
    )  # fmt: skip


@pytest.mark.parametrize(
    "topk_candidates,candidates_only",
    # The full vocabulary; top-k candidate blocks; and the served c1-c32
    # combination (VLLM_TPU_SAMPLER_CANDIDATES_ONLY with candidate blocks),
    # against the full-vocabulary rejection sampler at the same blocks.
    [(0, False), (_BLOCKS, False), (_BLOCKS, True)],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_draw_fused_verify_matches_separate_programs(
    monkeypatch, seed, topk_candidates, candidates_only
):
    # The candidates-only target distribution runs only with candidate
    # blocks; the separate programs always use the full vocabulary.
    candidate_dists = []
    candidate_dist = folder_rs._candidate_target_dist
    monkeypatch.setattr(
        folder_rs,
        "_candidate_target_dist",
        lambda *a, **k: candidate_dists.append(1) or candidate_dist(*a, **k),
    )
    top_k = [1, 2, 4, 3] if topk_candidates else None
    args = _inputs(seed, top_k=top_k)
    (logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
     grp, k) = args  # fmt: skip
    fused = verify._verify_fused_one_draw_impl(
        logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
        grp, None, k, False, topk_candidates, candidates_only,
    )  # fmt: skip
    assert torch.equal(fused, _separate(args, topk_candidates))
    assert bool(candidate_dists) == (candidates_only and topk_candidates > 0)


def test_fused_verify_returns_row_offsets_with_num_reqs():
    args = _inputs(3)
    (logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
     grp, k) = args  # fmt: skip
    out, offsets = verify._verify_fused_one_draw_impl(
        logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
        grp, None, k, False, 0, False, torch.tensor(3),
    )  # fmt: skip
    num_valid = (out != -1).sum(dim=1)
    expected = torch.where(
        torch.arange(out.shape[0]) < 3, (num_valid - 1).clamp(min=0), 0
    )
    assert torch.equal(offsets, expected.to(offsets.dtype))
