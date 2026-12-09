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
"""The runner's choice of reducer for the DP step metadata
(TPUModelRunner._dp_step_max)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from vllm_torchtpu import model_features
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


@pytest.mark.parametrize(
    ("feature_on", "one_host", "shared_memory"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_dp_step_max_reduces_through_shared_memory_only_when_asked(
    monkeypatch, feature_on, one_host, shared_memory
):
    """The reducer is chosen once: shared memory only with
    dp_step_shared_memory_allreduce on and every rank on one x86 host; the
    gloo all-reduce otherwise."""
    monkeypatch.setattr(
        model_features,
        "_current",
        model_features.SharedFeatures(dp_step_shared_memory_allreduce=feature_on),
    )
    runner = SimpleNamespace(_dp_step_reduce=None)
    host_max = torch.tensor([5, -1])
    gloo_max = torch.tensor([7, -2])
    host_reduce = MagicMock(return_value=host_max)

    def gloo_all_reduce(t, op, group):
        t.copy_(gloo_max)

    with (
        patch(
            "vllm_torchtpu.distributed.host_allreduce.usable", return_value=one_host
        ) as probe,
        patch(
            "vllm_torchtpu.distributed.host_allreduce.HostMaxAllReduce",
            return_value=host_reduce,
        ) as make,
        patch.object(dist, "all_reduce", side_effect=gloo_all_reduce) as gloo,
        patch.object(dist, "get_world_size", return_value=8),
    ):
        for _ in range(2):
            t = torch.tensor([3, -3], dtype=torch.int64)
            got = TPUModelRunner._dp_step_max(runner, t, "cpu-group")
            assert torch.equal(got, host_max if shared_memory else gloo_max)
    assert probe.call_count == int(feature_on)
    assert make.call_count == int(shared_memory)
    assert host_reduce.call_count == 2 * int(shared_memory)
    assert gloo.call_count == 2 * int(not shared_memory)
