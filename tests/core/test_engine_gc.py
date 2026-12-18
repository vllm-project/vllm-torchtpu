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
"""VLLM_TPU_ENGINE_GC_FREEZE (core/engine_gc.py)."""

import gc
import weakref

import pytest

from vllm_torchtpu.core import engine_gc
from vllm_torchtpu.core.engine_gc import StepGcFreeze


@pytest.fixture
def unfreeze():
    yield
    gc.unfreeze()


class _Node:
    pass


def _cycle():
    a, b = _Node(), _Node()
    a.peer, b.peer = b, a
    return weakref.ref(a)


def test_step_collects_young_cycles_and_freezes_survivors(monkeypatch, unfreeze):
    monkeypatch.setattr(engine_gc.envs, "VLLM_TPU_ENGINE_GC_FREEZE", True)
    step_gc = StepGcFreeze(async_scheduling=True)
    garbage = _cycle()
    frozen_before = gc.get_freeze_count()

    step_gc.step()

    assert garbage() is None
    assert gc.get_freeze_count() > frozen_before
    # A frozen object is still freed by reference counting.
    marker = _Node()
    ref = weakref.ref(marker)
    step_gc.step()
    del marker
    assert ref() is None


@pytest.mark.parametrize("flag,async_scheduling", [(False, True), (True, False)])
def test_step_is_inert_off_or_sync(monkeypatch, unfreeze, flag, async_scheduling):
    monkeypatch.setattr(engine_gc.envs, "VLLM_TPU_ENGINE_GC_FREEZE", flag)
    step_gc = StepGcFreeze(async_scheduling=async_scheduling)
    frozen_before = gc.get_freeze_count()
    step_gc.step()
    assert not step_gc.enabled
    assert gc.get_freeze_count() == frozen_before
