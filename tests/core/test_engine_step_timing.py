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
"""Engine-step timing: aggregation, return values, log cadence."""

from concurrent.futures import Future
from types import SimpleNamespace

from vllm_torchtpu.core import engine_step_timing
from vllm_torchtpu.core.engine_step_timing import EngineStepTiming


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _fake_core(clock: _Clock):
    """A core whose step schedules, launches, waits on a future and updates."""
    calls = []

    def build_connector_meta(output):
        clock.now += 0.002
        calls.append("meta")
        return "meta"

    connector = SimpleNamespace(build_connector_meta=build_connector_meta)

    def schedule(*args):
        clock.now += 0.001
        connector.build_connector_meta("out")
        calls.append("schedule")
        return "sched-out"

    def update_from_output(sched_out, model_out):
        clock.now += 0.003
        calls.append("update")
        return {"outputs": model_out}

    scheduler = SimpleNamespace(
        schedule=schedule, update_from_output=update_from_output, connector=connector
    )

    def execute_model(sched_out, non_block=False):
        fut = Future()
        fut.set_result("model-out")
        return fut

    def wait_result(fut):
        # Waiting on the device: the clock advances inside result().
        inner = fut.result

        def slow(*a, **k):
            clock.now += 0.010
            return inner(*a, **k)

        fut.result = slow
        return fut

    executor = SimpleNamespace(
        execute_model=lambda s, non_block=False: wait_result(
            execute_model(s, non_block)
        )
    )
    core = SimpleNamespace(scheduler=scheduler, model_executor=executor)

    def step():
        out = core.scheduler.schedule()
        fut = core.model_executor.execute_model(out, non_block=True)
        model_out = fut.result()
        return core.scheduler.update_from_output(out, model_out), True

    core.step_fn = step
    return core, calls


def test_wrapped_calls_return_unchanged_and_keep_their_order():
    clock = _Clock()
    core, calls = _fake_core(clock)
    EngineStepTiming(core, interval_s=1e9, clock=clock)
    result = core.step_fn()
    assert result == ({"outputs": "model-out"}, True)
    assert calls == ["meta", "schedule", "update"]


def test_accumulates_each_item_and_logs_once_per_interval(monkeypatch):
    clock = _Clock()
    core, _ = _fake_core(clock)
    logged = []
    monkeypatch.setattr(
        engine_step_timing.logger, "info", lambda fmt, *args: logged.append(fmt % args)
    )
    timing = EngineStepTiming(core, interval_s=0.05, clock=clock)
    for _ in range(2):
        core.step_fn()
    acc = timing._acc
    assert acc["schedule"].count == 2
    assert abs(acc["schedule"].total - 0.006) < 1e-9  # 1 ms own + 2 ms meta, x2
    assert abs(acc["build_connector_meta"].total - 0.004) < 1e-9
    assert abs(acc["update_from_output"].total - 0.006) < 1e-9
    assert abs(acc["future_wait"].total - 0.020) < 1e-9
    assert abs(acc["step"].total - 0.032) < 1e-9
    assert not logged
    for _ in range(2):  # the 4th step crosses 0.05 s of wall time
        core.step_fn()
    assert len(logged) == 1
    line = logged[0]
    assert line.startswith("Engine step timing | wall=0.064s")
    assert "schedule: n=4 sum=12.0ms" in line
    assert "future_wait: n=4 sum=40.0ms" in line
    assert "step_minus_waits=24.0ms" in line
    assert "wall_per_output_step=16.000ms" in line
    # Accumulators reset in place, so the wrappers keep counting.
    assert timing._acc["step"].count == 0
    core.step_fn()
    assert timing._acc["step"].count == 1


def test_non_future_results_pass_through():
    clock = _Clock()
    core, _ = _fake_core(clock)
    core.model_executor.sample_tokens = lambda *a, **k: "not-a-future"
    EngineStepTiming(core, interval_s=1e9, clock=clock)
    assert core.model_executor.sample_tokens(None, non_block=True) == "not-a-future"


def test_patch_is_off_when_the_interval_is_zero(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    monkeypatch.setattr(
        engine_step_timing.envs, "TPU_ENGINE_STEP_TIMING_LOG_INTERVAL", 0.0
    )
    before = EngineCore.__init__
    engine_step_timing.patch_engine_core_for_step_timing(None)
    assert EngineCore.__init__ is before


def test_overhead_per_wrapped_call_is_microseconds():
    """CPU microbench of the instrumentation's own cost (printed, loosely bounded)."""
    import time

    obj = SimpleNamespace(f=lambda: None)
    core = SimpleNamespace(
        scheduler=SimpleNamespace(schedule=obj.f, update_from_output=obj.f),
        model_executor=SimpleNamespace(),
        step_fn=obj.f,
    )
    timing = EngineStepTiming(core, interval_s=1e9)
    n = 200_000
    t0 = time.perf_counter()
    for _ in range(n):
        obj.f()
    bare = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(n):
        core.scheduler.schedule()
    wrapped = (time.perf_counter() - t0) / n
    print(
        f"engine step timing overhead: {(wrapped - bare) * 1e6:.3f} us per wrapped call"
    )
    assert timing._acc["schedule"].count == n
    assert wrapped - bare < 50e-6
