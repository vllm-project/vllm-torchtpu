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
"""DeepSeek-V4.1's runner hooks."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.models.deepseek_v41.experimental import runner_hooks
from vllm_torchtpu.runner.model_adapters import VerifyChunk


def _chunk(logits, *, all_greedy=True, grammar=None, min_toks=None):
    # Two requests with 2 and 1 drafts: rows [r0d0, r0d1, r0bonus, r1d0, r1bonus].
    md = SimpleNamespace(
        draft_token_ids=torch.tensor([3, 5, 2], dtype=torch.int32),
        draft_lengths=torch.tensor([2, 1], dtype=torch.int32),
        bonus_logits_indices=torch.tensor([2, 4], dtype=torch.int32),
        target_logits_indices=torch.tensor([0, 1, 3], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0, 1], dtype=torch.int64),
        group_indices=torch.tensor([0, 1, 0], dtype=torch.int32),
    )
    return VerifyChunk(
        logits=logits,
        md=md,
        grammar_output=grammar,
        scheduler_output=None,
        cur_start_idx=0,
        cur_end_idx=2,
        all_greedy=all_greedy,
        sampling_generator=None,
        min_toks=min_toks,
    )


def _runner():
    return SimpleNamespace(
        rejection_sampler=RejectionSampler(),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
    )


@pytest.mark.tpu_test
def test_greedy_chunk_matches_the_logits_path(device):
    torch.manual_seed(0)
    logits = torch.randn(5, 11)
    # Request 0 accepts its first draft only; request 1 rejects its draft.
    logits[0, 3] = 10.0
    logits[1, 7] = 10.0
    logits = logits.to(device)
    runner = _runner()
    chunk = _chunk(logits)
    chunk.md.__dict__.update({k: v.to(device) for k, v in vars(chunk.md).items()})
    owned = runner_hooks.DeepseekV41Hooks().sample_verify_chunk(runner, chunk)
    md = chunk.md
    stock = runner.rejection_sampler(
        draft_token_ids=md.draft_token_ids,
        num_draft_tokens=md.draft_lengths,
        target_logits=logits[md.target_logits_indices.long()],
        bonus_token_ids=logits[md.bonus_logits_indices.long()].argmax(-1),
        segment_ids=md.segment_ids,
        group_indices=md.group_indices,
        max_draft_tokens=2,
    )
    assert torch.equal(owned.cpu(), stock.cpu())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"all_greedy": False},
        {"grammar": object()},
        {"min_toks": {1: object()}},
    ],
)
def test_other_chunks_take_the_stock_path(kwargs):
    chunk = _chunk(torch.zeros(5, 11), **kwargs)
    assert runner_hooks.DeepseekV41Hooks().sample_verify_chunk(_runner(), chunk) is None


def test_cache_hooks_delegate_to_the_model_cache(monkeypatch):
    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import cache

    calls = []
    monkeypatch.setattr(
        cache,
        "materialize_upstream_kv_cache",
        lambda config, device, layout, *, word_rows: calls.append(
            (config, device, layout, word_rows)
        )
        or "materialized",
    )
    monkeypatch.setattr(
        cache,
        "reserve_scale_companion",
        lambda vllm_config, available, *, auto: available - (1 if auto else 2),
    )
    runner = SimpleNamespace(
        device="cpu",
        vllm_config="config",
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: "BLHNC"),
    )
    hooks = runner_hooks.DeepseekV41Hooks()
    assert hooks.materialize_kv_cache(runner, "kv") == "materialized"
    assert calls == [("kv", "cpu", "BLHNC", True)]
    assert hooks.available_kv_cache_memory(runner, 100, auto=True) == 99
    assert hooks.available_kv_cache_memory(runner, 100, auto=False) == 98
