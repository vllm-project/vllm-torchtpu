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
"""Unit tests for vllm_torchtpu.utils.record_fence_event."""

import sys
import types

import pytest
import torch

from vllm_torchtpu.utils import record_fence_event


def test_record_fence_event_creates_records_and_returns_event(
    monkeypatch: pytest.MonkeyPatch,
):
    class _FakeEvent:
        def __init__(self) -> None:
            self.record_calls = 0
            created.append(self)

        def record(self) -> None:
            self.record_calls += 1

    created: list[_FakeEvent] = []

    fake_tpu_mod = types.ModuleType("torch.tpu")
    fake_tpu_mod.Event = _FakeEvent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu_mod)
    monkeypatch.setattr(torch, "tpu", fake_tpu_mod, raising=False)

    event = record_fence_event()

    assert len(created) == 1
    assert event is created[0]
    assert event.record_calls == 1
