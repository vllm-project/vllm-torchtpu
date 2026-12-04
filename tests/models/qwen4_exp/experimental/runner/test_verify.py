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

import pytest
import torch

# TODO(DRZDONG): drop this guard once #4079 is on main. Until then the shared code this
# module needs is missing there and the module is skipped.
try:
    from vllm_torchtpu.compilation import direct_dispatch  # noqa: F401
except ImportError:
    pytest.skip(
        "needs #4079 (not on main yet)",
        allow_module_level=True,
    )

from vllm_torchtpu.layers.adapter.sample import rejection_sampler as shared_rs
from vllm_torchtpu.models.qwen4_exp.experimental.runner import verify

_shared_random = getattr(
    shared_rs._random_rejection_sample_with_segment,
    "_torchdynamo_orig_callable",
    shared_rs._random_rejection_sample_with_segment,
)


def _inputs(seed: int, reqs: int = 4, k: int = 3, vocab: int = 1024):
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
    top_k = torch.tensor([[0], [5], [20], [0]], dtype=torch.int32)[:reqs]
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


def _separate(args):
    (logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
     grp, k) = args  # fmt: skip
    bonus_u, accept_u, recover_u = verify._split_verify_uniforms(
        u,
        bonus_idx.shape[0],
        logits.shape[-1],
        tuple(drafts.shape),
        target_idx.shape[0],
    )
    bonus_logits = logits[bonus_idx.long()]
    target_logits = logits[target_idx.long()]
    bonus = verify._sample_from_logits_impl(
        bonus_logits, temps, bonus_u, top_k, top_p
    ).view(-1)
    return _shared_random(
        drafts, target_logits, lens, bonus, seg, grp, k, temps[seg], top_k[seg],
        top_p[seg], accept_u, recover_u, None, False,
    )  # fmt: skip


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_one_draw_fused_verify_matches_separate_programs(seed):
    args = _inputs(seed)
    (logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
     grp, k) = args  # fmt: skip
    fused = verify._verify_fused_one_draw_impl(
        logits, bonus_idx, target_idx, temps, top_k, top_p, u, drafts, lens, seg,
        grp, None, k, False, 0,
    )  # fmt: skip
    assert torch.equal(fused, _separate(args))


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
