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
"""CPU contract: reused window starts equal a fresh upload."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from vllm_torchtpu.models.deepseek_v41.experimental.v2.model import (
    DeepseekV41ForCausalLM,
    DeepseekV41VLForCausalLM,
    _with_window_starts,
)
from vllm_torchtpu.utils import HostScheduleModel


@dataclass(frozen=True)
class _Context:
    additional_kwargs: dict = field(default_factory=dict)


def _first(starts, requests):
    schedule = None if starts is None else SimpleNamespace(replay_starts=starts)
    return SimpleNamespace(
        seq_lens=torch.zeros(requests, dtype=torch.int32), host_schedule=schedule
    )


def _starts(context):
    return context.additional_kwargs["deepseek_v41_window_starts"]


def test_reuse_keeps_values_and_uploads_only_on_change():
    positions = torch.zeros(288, dtype=torch.int64)
    context = _Context(additional_kwargs={"other": 1})
    reuse = {}
    first = _first((97, 0, 5), 4)
    fresh = _starts(_with_window_starts(context, first, positions))
    reused = _with_window_starts(context, first, positions, reuse)
    assert reused.additional_kwargs["other"] == 1
    assert torch.equal(_starts(reused), fresh) and _starts(reused).dtype == fresh.dtype
    again = _starts(
        _with_window_starts(context, _first((97, 0, 5), 4), positions, reuse)
    )
    assert again is _starts(reused)
    changed = _starts(
        _with_window_starts(context, _first((97, 1, 5), 4), positions, reuse)
    )
    assert changed is not again
    assert changed.tolist() == [97, 1, 5, 0]
    # A different request count is a different upload even with equal prefixes.
    wider = _starts(
        _with_window_starts(context, _first((97, 1, 5), 5), positions, reuse)
    )
    assert wider.tolist() == [97, 1, 5, 0, 0]


def test_missing_host_schedule_publishes_zero_starts():
    positions = torch.zeros(8, dtype=torch.int64)
    context = _with_window_starts(_Context(), _first(None, 3), positions)
    assert _starts(context).tolist() == [0, 0, 0]


def test_registered_models_ask_the_runner_for_the_host_schedule():
    # The runner builds `host_schedule` only for HostScheduleModel instances.
    assert issubclass(DeepseekV41VLForCausalLM, HostScheduleModel)
    assert issubclass(DeepseekV41ForCausalLM, HostScheduleModel)
