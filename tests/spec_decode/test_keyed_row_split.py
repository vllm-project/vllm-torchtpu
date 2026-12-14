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
"""TPU_SAMPLER_KEYED_ROW_SPLIT: the keyed verify program
(`random_rejection_sample_keyed`, TPU_SAMPLER_KEYED_RNG) with the rejection
sampler's TPU_SPEC_VERIFY_ROW_SPLIT gives the unsplit keyed tokens bit for bit
on 8 simulated TP ranks."""

from unittest import mock

import pytest
import torch

from vllm_torchtpu.distributed import pallas_all_reduce
from vllm_torchtpu.layers.adapter.sample import rejection_sampler as rs

TP = 8


def _batch(seed, synthetic, vocab=384):
    g = torch.Generator().manual_seed(seed)
    counts = [4, 3, 4, 5, 4, 4, 2, 6]  # 32 verify rows, 4 per rank at tp 8
    num_reqs = len(counts)
    total = sum(counts)
    segment_ids, group_indices = [], []
    for seq, n in enumerate(counts):
        segment_ids += [seq] * n
        group_indices += list(range(n))
    target = torch.randn(total, vocab, generator=g) * 3
    draft = torch.randint(0, vocab, (total,), generator=g, dtype=torch.int32)
    draft[5] = -1
    for r in (0, 1, 9, 17, 18, 30):
        draft[r] = int(target[r].argmax())
    return dict(
        draft_token_ids=draft,
        target_logits=target.to(torch.bfloat16),
        bonus_logits=(torch.randn(num_reqs, vocab, generator=g) * 3).to(torch.bfloat16),
        num_draft_tokens=torch.tensor(counts, dtype=torch.int32),
        segment_ids=torch.tensor(segment_ids, dtype=torch.int64),
        group_indices=torch.tensor(group_indices, dtype=torch.int32),
        max_draft_tokens=max(counts),
        req_temperatures=torch.tensor([0.0, 1.0, 1.0, 0.7, 1.0, 1.3, 1.0, 1.0])
        .view(-1, 1)
        .to(torch.bfloat16),
        req_top_k=torch.tensor([0, 0, 0, 5, 0, 0, 0, 0], dtype=torch.int32).view(-1, 1),
        req_top_p=torch.tensor([1.0, 0.95, 0.95, 1.0, 0.95, 0.8, 0.95, 0.95]).view(
            -1, 1
        ),
        rng_counter=torch.tensor(seed * 7919 + 3, dtype=torch.int32),
        synthetic_conditional_rates=(
            torch.tensor([0.9, 0.8, 0.6, 0.5, 0.4, 0.3]) if synthetic else None
        ),
        synthetic_mode=synthetic,
    )


def _split_run(batch, fault=None):
    """Every rank's (tokens, counter) under the split, the all-gather emulated
    in two passes (record each rank's words, then hand every rank their
    rank-ordered concatenation)."""
    words = {}
    current = {}

    def record(x, dim=0):
        words[current["rank"]] = x.clone()
        return torch.cat([x] * TP, dim=dim)

    def gather(x, dim=0):
        return torch.cat([words[r] for r in range(TP)], dim=dim)

    outs = []
    for stub in (record, gather):
        outs = []
        with mock.patch.object(pallas_all_reduce, "tp_all_gather", stub):
            for r in range(TP):
                current["rank"] = r
                block = (r + 1) % TP if fault == "rank" else r
                outs.append(
                    rs._random_rejection_sample_keyed_impl(
                        **batch,
                        row_split_rank=torch.tensor([block], dtype=torch.int32),
                        row_split_tp=TP,
                    )
                )
    return outs


@pytest.mark.parametrize("synthetic", [True, False], ids=["synthetic", "real"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_keyed_row_split_matches_unsplit(monkeypatch, synthetic, seed):
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    batch = _batch(seed, synthetic)
    expected, counter = rs._random_rejection_sample_keyed_impl(**batch)
    for out, out_counter in _split_run(batch):
        assert torch.equal(out, expected)
        assert torch.equal(out_counter, counter)


def test_keyed_row_split_fault_is_caught(monkeypatch):
    """A rank computing the wrong block changes the tokens on some seed."""
    monkeypatch.setenv("TPU_SPEC_SYNTHETIC_FULL_VERIFY_SAMPLER", "1")
    caught = False
    for seed in range(4):
        batch = _batch(seed, False)
        expected, _ = rs._random_rejection_sample_keyed_impl(**batch)
        outs = _split_run(batch, fault="rank")
        caught |= any(not torch.equal(o, expected) for o, _ in outs)
    assert caught
