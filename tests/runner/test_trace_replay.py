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
"""Trace replay on the TPU runner: the requests it tracks and the forced token
of each chunk row."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import trace_replay
from vllm_torchtpu.runner.trace_replay import NO_FORCED_TOKEN


def test_chunk_forced_ids_by_output_position():
    traces = {"a": np.array([5, 6, 7], np.int32), "b": np.array([9], np.int32)}
    forced = trace_replay.chunk_forced_ids(
        ["a", "b", None, "c", "b"], [1, 0, 0, 0, 1], traces, width=8
    )
    assert forced is not None
    np.testing.assert_array_equal(forced[:5], [6, 9, -1, -1, -1])
    assert (forced[5:] == NO_FORCED_TOKEN).all() and forced.dtype == np.int32


def test_chunk_forced_ids_none_without_forced_rows():
    traces = {"a": np.array([5], np.int32)}
    assert trace_replay.chunk_forced_ids(["a"], [-1], traces, width=4) is None
    assert trace_replay.chunk_forced_ids(["a"], [1], traces, width=4) is None
    with pytest.raises(ValueError, match="width"):
        trace_replay.chunk_forced_ids(["a"] * 5, [0] * 5, traces, width=4)


def _scheduler_output(new=(), finished=()):
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id=r, sampling_params=SimpleNamespace(trace_decode_token_ids=t)
            )
            for r, t in new
        ],
        finished_req_ids=set(finished),
    )


def test_tracker_positions_from_token_counts():
    uploads = []
    tracker = trace_replay.TraceReplayTracker(
        max_num_reqs=4,
        device=torch.device("cpu"),
        upload=lambda key, host: uploads.append(key) or host,
    )
    tracker.update_states(_scheduler_output(new=[("a", [11, 12, 13]), ("b", None)]))
    assert set(tracker.requests) == {"a"}
    requests = {
        # Prompt 10, 11 computed + 1 scheduled: this step samples output 2.
        "a": SimpleNamespace(num_computed_tokens=11, num_prompt_tokens=10),
        "b": SimpleNamespace(num_computed_tokens=4, num_prompt_tokens=4),
    }
    chunk = tracker.plain_chunk(
        ["b", "a"], 0, 2, requests, {"a": 1, "b": 1}, discard_req_ids=set()
    )
    assert chunk is not None and uploads == ["trace_replay_forced_ids_0"]
    np.testing.assert_array_equal(chunk.forced_ids.numpy(), [-1, 13, -1, -1])
    # A partial prefill samples nothing.
    assert (
        tracker.plain_chunk(["a"], 0, 1, requests, {"a": 1}, discard_req_ids={"a"})
        is None
    )
    tracker.update_states(_scheduler_output(finished=["a"]))
    assert not tracker
