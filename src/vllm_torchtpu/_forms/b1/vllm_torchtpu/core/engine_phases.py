# SPDX-License-Identifier: Apache-2.0
"""Per-step host time of the engine core's batch-queue loop (VLLM_TPU_ENGINE_PHASES=N).

A pipeline engine keeps several steps in flight and blocks on the oldest one's
output only when its queue is full, so the time between two dispatches is
either the engine's own work (scheduling, dispatch, output handling) or that
wait. This module charges the engine core's main-thread time to:

- ``loop``: from the end of the previous ``step_with_batch_queue`` call to the
  start of the next (input queue processing, request adds, aborts);
- ``pre_schedule``: from the call's start to ``Scheduler.schedule``'s base
  body (a scheduler subclass's own ordering before it calls the base);
- ``schedule``: the base ``Scheduler.schedule``;
- ``post_schedule``: from there to the executor call (the rest of the
  subclass's schedule, grammar bitmask);
- ``execute_model`` and ``sample_tokens``: the executor calls that send the
  step to the workers (non-blocking: pickling and the message-queue write);
- ``wait``: from the last of those to ``Scheduler.update_from_output``, which
  holds the blocking wait for the oldest step's output;
- ``update_from_output``: the scheduler's output handling;
- ``post_update``: the rest of the call after it.

Every N calls the engine logs ``ENGINEPHASES steps=.. calls_with_output=..``
with p50 / p90 / mean-per-call microseconds per phase, the same form as the
workers' HOSTPHASES lines. Host-only and log-only: nothing the engine decides
changes. Engine-core process only; 0 (the default) patches nothing.
"""

from __future__ import annotations

import functools
import time

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

EVERY = envs.VLLM_TPU_ENGINE_PHASES
_PATCH_FLAG = "_tpu_engine_phases_patch"


class _Phases:
    """Marks on the engine core's main thread; ``mark(name)`` charges the time
    since the previous mark to ``name``."""

    def __init__(self, every: int):
        self.every = every
        self.last: int | None = None
        self.samples: dict[str, list[int]] = {}
        self.calls = 0
        self.outputs = 0
        self.in_step = False

    def mark(self, name: str) -> None:
        now = time.perf_counter_ns()
        if self.last is not None:
            self.samples.setdefault(name, []).append(now - self.last)
        self.last = now

    def step_begin(self) -> None:
        self.mark("loop")
        self.in_step = True

    def step_end(self) -> None:
        self.mark("post_update" if self.outputs_this_call else "post_dispatch")
        self.in_step = False
        self.calls += 1
        if self.calls % self.every == 0:
            self.report()

    outputs_this_call = False

    def report(self) -> None:
        parts = []
        total = 0.0
        for name, values in self.samples.items():
            v = np.asarray(values, dtype=np.float64) / 1e3
            mean = float(v.sum()) / self.every
            total += mean
            p50, p90 = np.percentile(v, 50), np.percentile(v, 90)
            parts.append(f"{name}={p50:.0f}/{p90:.0f}/{mean:.0f}")
        logger.info(
            "ENGINEPHASES steps=%d calls_with_output=%d per-call host us "
            "(p50/p90/mean-per-call) total_mean=%.0f %s",
            self.calls,
            self.outputs,
            total,
            " ".join(parts),
        )
        self.samples.clear()
        self.outputs = 0


_STATE: _Phases | None = None


def patch_engine_phases() -> None:
    """engine_core stage; a no-op unless VLLM_TPU_ENGINE_PHASES > 0."""
    global _STATE
    if EVERY <= 0:
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.executor.abstract import Executor

    if getattr(EngineCore.step_with_batch_queue, _PATCH_FLAG, False):
        return
    state = _STATE = _Phases(EVERY)

    def wrap(cls, name, before, after):
        orig = getattr(cls, name)

        @functools.wraps(orig)
        def wrapper(*args, **kwargs):
            if state.in_step and before:
                state.mark(before)
            try:
                return orig(*args, **kwargs)
            finally:
                if state.in_step and after:
                    state.mark(after)

        setattr(wrapper, _PATCH_FLAG, True)
        setattr(cls, name, wrapper)

    orig_step = EngineCore.step_with_batch_queue

    @functools.wraps(orig_step)
    def step_with_batch_queue(self, *args, **kwargs):
        state.step_begin()
        state.outputs_this_call = False
        try:
            return orig_step(self, *args, **kwargs)
        finally:
            state.step_end()

    setattr(step_with_batch_queue, _PATCH_FLAG, True)
    EngineCore.step_with_batch_queue = step_with_batch_queue

    wrap(Scheduler, "schedule", "pre_schedule", "schedule")

    orig_update = Scheduler.update_from_output

    @functools.wraps(orig_update)
    def update_from_output(self, *args, **kwargs):
        if state.in_step:
            state.mark("wait")
            state.outputs_this_call = True
            state.outputs += 1
        try:
            return orig_update(self, *args, **kwargs)
        finally:
            if state.in_step:
                state.mark("update_from_output")

    setattr(update_from_output, _PATCH_FLAG, True)
    Scheduler.update_from_output = update_from_output

    # Executor subclasses (MultiprocExecutor, pipeline wrappers) resolve these
    # through the class they were defined on; patch every subclass that
    # defines its own.
    seen = set()
    stack = [Executor]
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        for name, before in (
            ("execute_model", "post_schedule"),
            ("sample_tokens", None),
        ):
            if name in cls.__dict__ and (cls, name) not in seen:
                seen.add((cls, name))
                wrap(cls, name, before, name)
    logger.info(
        "VLLM_TPU_ENGINE_PHASES: engine core loop phases logged every %d calls "
        "(executor classes patched: %s)",
        EVERY,
        sorted({c.__name__ for c, _ in seen}),
    )
