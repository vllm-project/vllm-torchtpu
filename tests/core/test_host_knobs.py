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
"""CPU unit tests for VLLM_TPU_HOST_GC (q38 D1e, core/host_knobs.py)."""

from __future__ import annotations

import gc
import inspect
from types import SimpleNamespace

import pytest

from vllm_torchtpu.core import host_knobs


@pytest.fixture
def knobs(monkeypatch):
    """Module globals set per test; GC thresholds and callbacks restored."""
    saved_threshold = gc.get_threshold()
    saved_callbacks = list(gc.callbacks)
    saved_hooked = host_knobs._gc["hooked"]

    def configure(mode, after=3, gen0=12345):
        monkeypatch.setattr(host_knobs, "GC_MODE", mode)
        monkeypatch.setattr(host_knobs, "GC_AFTER", after)
        monkeypatch.setattr(host_knobs, "GC_GEN0", gen0)
        host_knobs._resolve()
        host_knobs._reset_for_tests()

    yield configure
    gc.set_threshold(*saved_threshold)
    gc.callbacks[:] = saved_callbacks
    host_knobs._gc["hooked"] = saved_hooked
    monkeypatch.undo()
    host_knobs._resolve()
    host_knobs._reset_for_tests()


@pytest.mark.parametrize("mode", ["", "0", "off"])
def test_off_spellings_disable(knobs, mode):
    knobs(mode)
    assert not host_knobs.ENABLED


def test_misspelled_mode_raises(knobs):
    with pytest.raises(ValueError, match="VLLM_TPU_HOST_GC"):
        knobs("treshold")


def test_threshold_raises_gen0_after_the_step_count(knobs):
    knobs("threshold", after=3, gen0=12345)
    assert host_knobs.ENABLED
    gc.set_threshold(700, 11, 22)
    host_knobs.on_step("worker")
    host_knobs.on_step("worker")
    assert gc.get_threshold() == (700, 11, 22)
    host_knobs.on_step("worker")
    # Only gen 0 moves; gens 1 and 2 (e.g. VLLM_TPU_GC_WORKER's) are kept.
    assert gc.get_threshold() == (12345, 11, 22)
    gc.set_threshold(700, 11, 22)
    host_knobs.on_step("worker")
    assert gc.get_threshold() == (700, 11, 22), "the raise is one-shot"


def test_freeze_collects_and_freezes_once(knobs, monkeypatch):
    knobs("freeze", after=2, gen0=9999)
    calls = []
    monkeypatch.setattr(host_knobs.gc, "collect", lambda *a: calls.append("collect"))
    monkeypatch.setattr(host_knobs.gc, "freeze", lambda: calls.append("freeze"))
    gc.set_threshold(700, 10, 10)
    host_knobs.on_step("worker")
    assert calls == []
    host_knobs.on_step("worker")
    host_knobs.on_step("worker")
    assert calls == ["collect", "freeze"]
    assert gc.get_threshold()[0] == 9999


def test_engine_core_schedule_counts_steps(knobs):
    knobs("threshold", after=2, gen0=4321)
    gc.set_threshold(700, 10, 10)
    seen = []
    core = SimpleNamespace(scheduler=SimpleNamespace(schedule=lambda: seen.append(1)))
    assert host_knobs.install_engine_core(core)
    assert not host_knobs.install_engine_core(core), "idempotent"
    core.scheduler.schedule()
    core.scheduler.schedule()
    assert seen == [1, 1]
    assert gc.get_threshold()[0] == 4321


def test_both_runners_call_the_worker_hook():
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import (
        Qwen38Runner,
    )
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    for cls in (TPUModelRunner, Qwen38Runner):
        src = inspect.getsource(cls.execute_model)
        assert '_host_knobs.on_step("worker")' in src, cls.__name__
