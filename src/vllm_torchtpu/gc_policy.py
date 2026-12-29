# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""Keep CPython's cyclic collector out of a data-parallel decode step.

Every DP rank's step waits on the others at a per-step collective, so a pause
on one rank is paid by all of them: at DP32 a single rank's generation-1
collection of 15-34 ms lengthens that step on all 32 ranks, and with 32 ranks
drawing independently such a collection lands in about a third of the steps
(run 8x3wdpfv, DSv4.1-Flash C768).

After warmup the heap is static, so ``arm()`` freezes it out of the collector's
reach and turns automatic collection off; the cycles a step does create are
reclaimed by explicit collections placed where every rank is at the same point,
so the slice pays the pause once instead of once per rank.

Those collections are generational. What serving keeps alive past warmup (each
request's state, caches filled on first use) is scanned by every full
collection: 27-42 ms on DSv4.1-Flash DP8 at c32 (job j-148c97f8), while it
freed 20-2,000 objects each time, and every one of them stalled all eight
ranks' device queues for ~36 ms. A cadence collection therefore scans only the
objects allocated since the previous one; what survives it moves to the oldest
generation, which a full collection examines every ``full_every``-th time.

The policy belongs in **both** of a rank's processes. The model runner is one;
its cadence is the DP-coordinated step. The other is the engine core, whose
scheduler holds every request's block tables and allocates freely each step: a
collection there costs 25-33 ms, runs jax's ``_xla_gc_callback`` on top of the
scan, and lands inside ``Scheduler.schedule`` (run 2vajbn6k, job j-5d0028e8,
80 of 101 sampled stacks). vLLM already freezes the engine core's startup heap,
but the request state is built later and automatic collection stays on.

The engine core's cadence is vLLM's own DP ``step_counter``, not a local count
of loop iterations: an idle rank runs loop iterations its peers do not (one per
input message), so a local count drifts apart between ranks and each rank would
collect on a different step, 32 pauses per cadence instead of one. The counter
vLLM synchronizes its DP state on is identical on every rank and restarts with
each wave, and a wave's end, when every rank goes idle together, is where most
of the engine core's collections land.
"""

import functools
import gc
import time
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class StepGCPolicy:
    """Freeze the post-warmup heap; collect on a step cadence, not on demand."""

    def __init__(
        self, collect_every: int, name: str = "runner", full_every: int = 1
    ) -> None:
        if collect_every < 0:
            raise ValueError(f"collect_every must not be negative: {collect_every}")
        if full_every < 1:
            raise ValueError(f"full_every must be positive: {full_every}")
        self.collect_every = collect_every
        self.full_every = full_every
        self.name = name
        self.armed = False
        self.steps = 0
        self.collections = 0
        self.collect_ns = 0

    def arm(self) -> None:
        """Called once warmup is complete; everything alive now is permanent."""
        if self.armed:
            raise RuntimeError("gc policy already armed")
        gc.collect()
        gc.freeze()
        gc.disable()
        self.armed = True
        logger.info(
            "gc policy (%s): froze %d objects, automatic collection off, "
            "explicit collection every %d coordinated steps, full every %d",
            self.name,
            gc.get_freeze_count(),
            self.collect_every,
            self.full_every,
        )

    def step(self) -> None:
        """Called once per DP-coordinated step, before the step's collective."""
        if not self.armed:
            return
        self.steps += 1
        if self.collect_every and self.steps % self.collect_every == 0:
            self.collect(f"step {self.steps}")

    def lockstep(self, step_counter: int, running: bool) -> None:
        """Called once per DP engine-core iteration with vLLM's step counter.

        ``step_counter`` is the same on every DP rank and ``running`` is False
        only on the iteration where every rank ends the wave together.
        """
        if not self.armed:
            return
        self.steps += 1
        if not running:
            # Every rank is idle here, so a full collection costs no step.
            self.collect("wave end", full=True)
        elif self.collect_every and step_counter % self.collect_every == 0:
            self.collect(f"wave step {step_counter}")

    def collect(self, at: str, full: bool = False) -> None:
        # Counted the same on every rank, so full collections stay aligned.
        self.collections += 1
        full = full or self.collections % self.full_every == 0
        generation = 2 if full else 1
        started = time.perf_counter_ns()
        collected = gc.collect(generation)
        elapsed = time.perf_counter_ns() - started
        self.collect_ns += elapsed
        logger.info(
            "gc policy (%s): %s, explicit %s collection %d freed %d objects in "
            "%.1f ms (%.3f ms/step amortized)",
            self.name,
            at,
            "full" if full else "young",
            self.collections,
            collected,
            elapsed / 1e6,
            self.collect_ns / 1e6 / max(self.steps, 1),
        )


_POLICY: StepGCPolicy | None = None
_ENGINE_POLICY: StepGCPolicy | None = None


def _make(
    mode: str, collect_every: int, name: str, full_every: int = 1
) -> StepGCPolicy | None:
    if mode == "default":
        return None
    if mode != "freeze":
        raise ValueError(f"Unknown TPU_GC_POLICY: {mode}")
    return StepGCPolicy(collect_every, name, full_every)


_TRACE_MIN_NS = 2_000_000
_TRACE_INSTALLED: set[str] = set()


def _mark_installed(fn: Any) -> None:
    """Tag a wrapper so a second install recognises it."""
    fn._tpu_gc_policy = True


def install_trace(name: str) -> None:
    """Log cyclic collections of 2 ms or more with ``gc.callbacks``.

    One line per collection: generation, duration, the wall clock in ns at its
    start (``time.time_ns``, the clock the step records use), objects collected.
    A stall in the step records that coincides with a line here is a collection
    pause; one that does not is something else. Idempotent per process name.
    """
    if name in _TRACE_INSTALLED:
        return
    _TRACE_INSTALLED.add(name)
    started = {"perf": 0, "wall": 0}

    def callback(phase: str, info: dict) -> None:
        if phase == "start":
            started["perf"] = time.perf_counter_ns()
            started["wall"] = time.time_ns()
            return
        elapsed = time.perf_counter_ns() - started["perf"]
        if elapsed < _TRACE_MIN_NS:
            return
        logger.info(
            "gc trace (%s): generation %d collection %.1f ms at wall %d ns, "
            "collected %d, uncollectable %d",
            name,
            info.get("generation", -1),
            elapsed / 1e6,
            started["wall"],
            info.get("collected", 0),
            info.get("uncollectable", 0),
        )

    gc.callbacks.append(callback)
    logger.info(
        "gc trace (%s): logging collections of %d ms or more",
        name,
        _TRACE_MIN_NS // 1_000_000,
    )


def install(mode: str, collect_every: int, full_every: int = 1) -> StepGCPolicy | None:
    """Create the policy named by ``TPU_GC_POLICY``, or none for 'default'."""
    global _POLICY
    _POLICY = _make(mode, collect_every, "runner", full_every)
    return _POLICY


def arm_after_warmup() -> None:
    from vllm_torchtpu import envs

    if envs.TPU_GC_TRACE:
        install_trace("runner")
    policy = install(
        envs.TPU_GC_POLICY, envs.TPU_GC_COLLECT_EVERY, envs.TPU_GC_FULL_EVERY
    )
    if policy is not None:
        policy.arm()


def on_coordinated_step() -> None:
    if _POLICY is not None:
        _POLICY.step()


def install_engine_core() -> None:
    """Apply the policy in the engine-core process, keyed to its DP lockstep.

    Arming waits for the busy loop's first iteration, after the block pool and
    the scheduler exist. A DP engine core collects on vLLM's DP step counter
    (``_has_global_unfinished_reqs``, called once per iteration on every rank);
    any other engine core collects on its own iteration count.
    """
    global _ENGINE_POLICY
    from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc

    from vllm_torchtpu import envs

    if envs.TPU_GC_TRACE:
        install_trace("engine core")
    if getattr(EngineCoreProc._process_engine_step, "_tpu_gc_policy", False):
        return
    policy = _make(
        envs.TPU_GC_POLICY,
        envs.TPU_GC_COLLECT_EVERY,
        "engine core",
        envs.TPU_GC_FULL_EVERY,
    )
    if policy is None:
        return
    _ENGINE_POLICY = policy

    sync = getattr(DPEngineCoreProc, "_has_global_unfinished_reqs", None)
    has_lockstep = sync is not None
    if not has_lockstep:
        logger.warning(
            "gc policy (engine core): this vLLM has no "
            "DPEngineCoreProc._has_global_unfinished_reqs; DP ranks will count "
            "their own iterations and may collect on different steps"
        )

    original_step = EngineCoreProc._process_engine_step

    @functools.wraps(original_step)
    def process_engine_step(self, *args, **kwargs):
        if not policy.armed:
            policy.arm()
        if not (has_lockstep and isinstance(self, DPEngineCoreProc)):
            policy.step()
        return original_step(self, *args, **kwargs)

    _mark_installed(process_engine_step)
    EngineCoreProc._process_engine_step = process_engine_step

    if has_lockstep:

        @functools.wraps(sync)
        def has_global_unfinished_reqs(self, *args, **kwargs):
            running = sync(self, *args, **kwargs)
            policy.lockstep(self.step_counter, running)
            return running

        _mark_installed(has_global_unfinished_reqs)
        DPEngineCoreProc._has_global_unfinished_reqs = has_global_unfinished_reqs
