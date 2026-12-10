# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_ENGINE_PHASES: the engine core loop's time is charged to its
phases and logged every N calls; with 0 nothing is patched."""

import sys
import types

from vllm_torchtpu.core import engine_phases


def _fake_modules(monkeypatch):
    class Scheduler:
        def schedule(self):
            return "out"

        def update_from_output(self, out):
            return {}

    class Executor:
        def execute_model(self, out):
            return "future"

        def sample_tokens(self, grammar):
            return "future"

    class MultiprocExecutor(Executor):
        def execute_model(self, out):
            return super().execute_model(out)

    class EngineCore:
        def __init__(self):
            self.scheduler = Scheduler()
            self.executor = MultiprocExecutor()
            self.calls = 0

        def step_with_batch_queue(self):
            self.calls += 1
            out = self.scheduler.schedule()
            self.executor.execute_model(out)
            self.executor.sample_tokens(None)
            if self.calls % 2 == 0:
                self.scheduler.update_from_output(out)
            return None, True

    for name, attrs in (
        ("vllm.v1.core.sched.scheduler", {"Scheduler": Scheduler}),
        ("vllm.v1.engine.core", {"EngineCore": EngineCore}),
        ("vllm.v1.executor.abstract", {"Executor": Executor}),
    ):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return EngineCore


def test_off_patches_nothing(monkeypatch):
    engine_core = _fake_modules(monkeypatch)
    monkeypatch.setattr(engine_phases, "EVERY", 0)
    orig = engine_core.step_with_batch_queue
    engine_phases.patch_engine_phases()
    assert engine_core.step_with_batch_queue is orig


def test_phases_logged_every_n_calls(monkeypatch):
    engine_core = _fake_modules(monkeypatch)
    monkeypatch.setattr(engine_phases, "EVERY", 4)
    lines = []
    monkeypatch.setattr(
        engine_phases.logger, "info", lambda fmt, *args: lines.append(fmt % args)
    )
    engine_phases.patch_engine_phases()
    engine = engine_core()
    for _ in range(8):
        engine.step_with_batch_queue()
    report = [line for line in lines if line.startswith("ENGINEPHASES")]
    assert len(report) == 2
    assert "steps=4 calls_with_output=2 " in report[0]
    assert "steps=8 calls_with_output=2 " in report[1]
    for name in (
        "loop=",
        "pre_schedule=",
        "schedule=",
        "post_schedule=",
        "execute_model=",
        "sample_tokens=",
        "wait=",
        "update_from_output=",
        "post_update=",
        "post_dispatch=",
    ):
        assert name in report[1], name
    # Patching twice does not wrap twice.
    patched = engine_core.step_with_batch_queue
    engine_phases.patch_engine_phases()
    assert engine_core.step_with_batch_queue is patched
