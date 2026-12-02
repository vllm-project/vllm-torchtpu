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
"""Engine-core stall probe / GC refreeze (`core.ec_stall`), CPU only."""

import gc

import pytest

from vllm_torchtpu.core import ec_stall


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _probe(threshold=20.0):
    lines = []
    clock = Clock()
    probe = ec_stall.StallProbe(threshold, clock=clock, log=lambda fmt, *a: lines.append(fmt % a))
    return probe, clock, lines


def test_record_logs_only_slow_events_and_summarises():
    probe, clock, lines = _probe()
    probe.record("schedule", 5.0)
    probe.record("schedule", 25.0, " x=1")
    assert lines == ["EC_STALL cause=schedule ms=25.0 x=1"]
    clock.t = 30.0
    probe.maybe_summary()
    assert len(lines) == 1  # not 60 s yet
    clock.t = 61.0
    probe.maybe_summary()
    assert lines[-1].startswith("EC_STALL_SUMMARY 61s schedule:n=2,ms=30,slow=1,max=25.0")
    assert not probe.calls and not probe.total_ms


def test_wrap_times_calls_and_keeps_results():
    probe, clock, lines = _probe(threshold=10.0)

    def slow(x):
        clock.t += 0.015
        return x + 1

    w = probe.wrap("update", slow)
    assert w(1) == 2
    assert probe.calls["update"] == 1 and probe.total_ms["update"] == pytest.approx(15.0)
    assert lines == ["EC_STALL cause=update ms=15.0"]
    assert w._ec_stall_wrapped


def test_gc_callback_records_generation():
    probe, clock, lines = _probe(threshold=1.0)
    probe.gc_callback("start", {"generation": 2})
    clock.t += 0.4
    probe.gc_callback("stop", {"generation": 2, "collected": 7})
    assert lines == ["EC_STALL cause=gc2 ms=400.0 collected=7"]


def test_real_gc_callback_fires():
    probe = ec_stall.StallProbe(1e9, log=lambda *a: None)
    gc.callbacks.append(probe.gc_callback)
    try:
        gc.collect(0)
    finally:
        gc.callbacks.remove(probe.gc_callback)
    assert probe.calls["gc0"] >= 1


def test_refreezer_period():
    clock = Clock()
    r = ec_stall.GcRefreezer(30.0, clock=clock)
    assert not r.maybe_refreeze()
    clock.t = 31.0
    try:
        assert r.maybe_refreeze()
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()
    assert not r.maybe_refreeze()
    assert not ec_stall.GcRefreezer(0.0, clock=clock).maybe_refreeze()


def test_parse_threshold():
    assert ec_stall.parse_threshold("") is None
    assert ec_stall.parse_threshold("50000,50,100") == (50000, 50, 100)
    with pytest.raises(ValueError):
        ec_stall.parse_threshold("1,2,3,4")


class _Sched:
    def __init__(self):
        self.connector = type("C", (), {"build_connector_meta": lambda self, s: "meta"})()

    def schedule(self, throttle=False):
        return "out"

    def update_from_output(self, so, mo):
        return {0: "o"}


class _Exec:
    def execute_model(self, so, non_block=False):
        return "fut"

    def sample_tokens(self, g, non_block=False):
        return "fut2"


def test_instrument_instance_wraps_scheduler_executor_connector():
    probe, _, _ = _probe()
    core = type("Core", (), {})()
    core.scheduler, core.model_executor = _Sched(), _Exec()
    ec_stall._instrument_instance(core, probe)
    ec_stall._instrument_instance(core, probe)  # idempotent
    assert core.scheduler.schedule() == "out"
    assert core.scheduler.update_from_output(1, 2) == {0: "o"}
    assert core.scheduler.connector.build_connector_meta(1) == "meta"
    assert core.model_executor.execute_model(1, non_block=True) == "fut"
    assert core.model_executor.sample_tokens(1) == "fut2"
    assert probe.calls == {"schedule": 1, "update": 1, "kv_offload": 1, "dispatch": 2}


def test_patch_off_by_default(monkeypatch):
    for k in ("VLLM_TPU_EC_STALL_LOG_MS", "VLLM_TPU_EC_GC_FREEZE", "VLLM_TPU_EC_GC_THRESHOLD"):
        monkeypatch.delenv(k, raising=False)
    assert ec_stall.patch_engine_core_for_stall_probe(None) is False


def test_patch_engine_core_step(monkeypatch):
    core_mod = pytest.importorskip("vllm.v1.engine.core")
    cls = core_mod.EngineCoreProc
    saved = {k: cls.__dict__.get(k) for k in ("_process_engine_step", "_handle_client_request", "post_step")}
    monkeypatch.setenv("VLLM_TPU_EC_STALL_LOG_MS", "20")
    monkeypatch.setenv("VLLM_TPU_EC_GC_FREEZE", "1")
    monkeypatch.setattr(cls, "_process_engine_step", lambda self: "stepped", raising=False)
    try:
        assert ec_stall.patch_engine_core_for_stall_probe(None) is True
        core = object.__new__(cls)
        core.scheduler, core.model_executor = _Sched(), _Exec()
        assert cls._process_engine_step(core) == "stepped"
        assert cls._process_engine_step(core) == "stepped"
        assert core.scheduler.schedule._ec_stall_wrapped
    finally:
        gc.callbacks[:] = [c for c in gc.callbacks if getattr(c, "__self__", None).__class__ is not ec_stall.StallProbe]
        for k, v in saved.items():
            if v is not None:
                setattr(cls, k, v)
        if hasattr(cls, "_tpu_ec_stall_patched"):
            del cls._tpu_ec_stall_patched
