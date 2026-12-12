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
"""Engine-core host time per step, aggregated over an interval.

With ``TPU_ENGINE_STEP_TIMING_LOG_INTERVAL`` > 0 (seconds), the engine core
times, on its own thread:

- the step function (``step``, ``step_with_batch_queue`` or a TPU
  replacement such as the pipeline's early-load-completion step);
- the scheduler's ``schedule()`` and ``update_from_output()``;
- the scheduler-side KV connector's ``build_connector_meta()``, which
  ``schedule()`` calls, so its time is also inside ``schedule()``'s;
- the engine's waits in ``result()`` on the futures that
  ``execute_model()`` and ``sample_tokens()`` return.

Every interval it logs one line with each item's count, total, mean and max,
the wall time, and two derived figures: the step function's time outside
those waits (host work on the engine thread while it is not blocked on a
device result) and the time outside the step function (the busy loop's input
handling). Nothing is logged per step. Diagnostics only: it changes no
return value and no call order.
"""

import time
from concurrent.futures import Future
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_ITEMS = (
    "step",
    "schedule",
    "build_connector_meta",
    "update_from_output",
    "future_wait",
)


class _Acc:
    __slots__ = ("count", "total", "max")

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.max = 0.0

    def reset(self) -> None:
        self.count = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, seconds: float) -> None:
        self.count += 1
        self.total += seconds
        if seconds > self.max:
            self.max = seconds


class EngineStepTiming:
    """Wraps one engine core's step function and the calls it times."""

    def __init__(self, core: Any, interval_s: float, clock=time.perf_counter):
        self._clock = clock
        self._interval = interval_s
        self._acc = {name: _Acc() for name in _ITEMS}
        self._start = clock()
        scheduler = core.scheduler
        self._wrap(scheduler, "schedule")
        self._wrap(scheduler, "update_from_output")
        connector = getattr(scheduler, "connector", None)
        if connector is not None and hasattr(connector, "build_connector_meta"):
            self._wrap(connector, "build_connector_meta")
        executor = core.model_executor
        for name in ("execute_model", "sample_tokens"):
            if hasattr(executor, name):
                setattr(executor, name, self._timing_futures(getattr(executor, name)))
        core.step_fn = self._timed_step(core.step_fn)

    def _wrap(self, obj: Any, name: str) -> None:
        fn = getattr(obj, name)
        acc = self._acc[name]
        clock = self._clock

        def timed(*args, **kwargs):
            t0 = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                acc.add(clock() - t0)

        setattr(obj, name, timed)

    def _timing_futures(self, fn):
        acc = self._acc["future_wait"]
        clock = self._clock

        def call(*args, **kwargs):
            out = fn(*args, **kwargs)
            if isinstance(out, Future):
                result = out.result

                def timed_result(*rargs, **rkwargs):
                    t0 = clock()
                    try:
                        return result(*rargs, **rkwargs)
                    finally:
                        acc.add(clock() - t0)

                out.result = timed_result  # type: ignore[method-assign]
            return out

        return call

    def _timed_step(self, step_fn):
        acc = self._acc["step"]
        clock = self._clock

        def step():
            t0 = clock()
            try:
                return step_fn()
            finally:
                now = clock()
                acc.add(now - t0)
                if now - self._start >= self._interval:
                    self._log(now)

        return step

    def _log(self, now: float) -> None:
        wall = now - self._start
        a = self._acc
        parts = [f"wall={wall:.3f}s"]
        for name in _ITEMS:
            x = a[name]
            mean = x.total / x.count if x.count else 0.0
            parts.append(
                f"{name}: n={x.count} sum={x.total * 1e3:.1f}ms "
                f"mean={mean * 1e3:.3f}ms max={x.max * 1e3:.3f}ms"
            )
        host = a["step"].total - a["future_wait"].total
        outside = wall - a["step"].total
        steps = a["update_from_output"].count
        parts.append(f"step_minus_waits={host * 1e3:.1f}ms")
        parts.append(f"outside_step={outside * 1e3:.1f}ms")
        if steps:
            parts.append(f"wall_per_output_step={wall / steps * 1e3:.3f}ms")
        logger.info("Engine step timing | %s", " | ".join(parts))
        # The wrappers hold these accumulators; reset them in place.
        for x in a.values():
            x.reset()
        self._start = now


def patch_engine_core_for_step_timing(vllm_config: Any) -> None:
    """Time every engine core's host work when the interval is set.

    Install it after every patch that replaces ``EngineCore.step_fn``: this
    wrapper's ``__init__`` must run last, so it wraps the step function the
    others installed. Idempotent."""
    interval = envs.TPU_ENGINE_STEP_TIMING_LOG_INTERVAL
    if interval <= 0:
        return
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_step_timing_patch", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        EngineStepTiming(self, interval)
        logger.info(
            "Engine step timing on: one line every %.1f s (schedule, "
            "build_connector_meta, update_from_output, waits on device results).",
            interval,
        )

    EngineCore.__init__ = __init__
    EngineCore._tpu_step_timing_patch = True
