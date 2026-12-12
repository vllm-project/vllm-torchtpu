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
"""DeepSeek V4.1 v2 CED with prefix caching through SWA bounded replay.

The scheduler resumes a prefix hit at its replay start (the hit minus the SWA
window). The model must bound SWA visibility by that start and leave the
prefix-cached KV of the replayed tokens untouched; the runner keeps the start
per request (the runner's side is tested with the runner).
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.v2 import attention as v2_attn
from vllm_torchtpu.models.deepseek_v41.experimental.v2.ced import (
    plan_decoder_replay,
    prefix_replay_enabled,
)

WINDOW = 128


@pytest.mark.parametrize("local_rows,peer_rows", [(0, 128), (128, 0), (0, 0)])
def test_dp_decoder_bucket_preserves_empty_local_plan(
    monkeypatch, local_rows, peer_rows
):
    from vllm_torchtpu.models.deepseek_v41.experimental.v2 import ced

    group = SimpleNamespace(world_size=8, cpu_group=object())
    monkeypatch.setattr(ced, "get_dp_group", lambda: group)

    def reduce(count, op, group):
        count.fill_(max(local_rows, peer_rows))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    plan = ced.DecoderReplayPlan(
        tuple(range(local_rows)), (0, local_rows), (65536,), local_rows
    )
    coordinated = ced.coordinate_decoder_replay(plan, 8192)
    assert coordinated.padded_num_tokens == max(local_rows, peer_rows)
    assert coordinated.indices == plan.indices
    assert coordinated.query_start_loc == plan.query_start_loc


def _plan_metadata(bounds, lengths, prompts, hits=None):
    return SimpleNamespace(
        host_schedule=SimpleNamespace(
            query_start_loc=tuple(bounds),
            seq_lens=tuple(lengths),
            prompt_lens=tuple(prompts),
            replay_starts=(0,) * len(lengths) if hits is None else tuple(hits),
        )
    )


def test_plan_without_schedule_runs_both_stages_at_the_full_bucket():
    assert (
        plan_decoder_replay(SimpleNamespace(host_schedule=None), WINDOW, 8, ()) is None
    )


def test_plan_without_hits_keeps_prompt_tail():
    # One 1024-token prompt in one chunk: the decoder runs the last window.
    plan = plan_decoder_replay(
        _plan_metadata([0, 1024], [1024], [1024]), WINDOW, 1024, ()
    )
    assert plan.replay_starts == (1024 - WINDOW,)
    assert plan.indices == tuple(range(1024 - WINDOW, 1024))


def test_plan_fresh_hit_resumes_inside_the_scheduled_chunk():
    # A 1024-token prompt hit at 640 resumes at 512. The decoder still starts
    # at the prompt tail, which the scheduled chunk [512, 1024) covers.
    metadata = _plan_metadata([0, 512], [1024], [1024], hits=[512])
    plan = plan_decoder_replay(metadata, WINDOW, 512, ())
    assert plan.replay_starts == (1024 - WINDOW,)
    assert plan.indices == tuple(range(512 - WINDOW, 512))


def test_plan_resumed_hit_past_the_prompt_bounds_the_decoder():
    # A preempted request (prompt 256, 1000 tokens so far) resumes at 768:
    # no decoder SWA row exists below it.
    metadata = _plan_metadata([0, 232], [1000], [256], hits=[768])
    plan = plan_decoder_replay(metadata, WINDOW, 256, ())
    assert plan.replay_starts == (768,)
    assert plan.indices == tuple(range(232))


def test_plan_rejects_mismatched_hits():
    metadata = _plan_metadata([0, 4, 8], [4, 8], [4, 8], hits=[0])
    with pytest.raises(ValueError, match="Invalid decoder replay"):
        plan_decoder_replay(metadata, WINDOW, 8, ())


def test_replayed_marks_only_the_hit_window():
    # Two requests: the first resumes at 256 (tokens 256..300 scheduled),
    # the second has no hit (replay start 0).
    positions = torch.cat((torch.arange(256, 400), torch.arange(0, 16)))
    metadata = SimpleNamespace(query_start_loc=torch.tensor([0, 144, 160]))
    replayed = v2_attn._replayed(metadata, positions, torch.tensor([256, 0]), WINDOW)
    expected = torch.cat(
        (
            torch.arange(256, 400) < 256 + WINDOW,
            torch.zeros(16, dtype=torch.bool),
        )
    )
    assert torch.equal(replayed, expected)


@pytest.mark.parametrize(
    "ced,caching,bounded,pcp,expected",
    [
        (True, True, True, 1, True),
        (False, True, True, 1, True),
        (True, False, True, 1, False),
        (True, True, False, 1, False),
        (True, True, True, 2, False),
    ],
)
def test_prefix_replay_enabled(ced, caching, bounded, pcp, expected):
    config = SimpleNamespace(
        additional_config={"deepseek_v41": {"execution": "ced" if ced else "full"}},
        engram_config=None,
        cache_config=SimpleNamespace(
            enable_prefix_caching=caching, swa_bounded_replay=bounded
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
    )
    assert prefix_replay_enabled(config) is expected
