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
"""Lockstep generation-2 garbage-collection policy for TPU worker processes.

Controlled by ``VLLM_TPU_GC_WORKER=<N>`` (default 0, off) and
``VLLM_TPU_GC_WORKER_LOG=1`` (default off, counters/logging only).

Without coordination, each TP worker triggers automatic CPython generation-2
collections on independent steps, causing every rank to stall the others at
the next collective. With ``VLLM_TPU_GC_WORKER=<N>`` enabled:

* At the end of warmup (right after ``freeze_gc_heap()``), freezes any
  remaining objects and raises the generation-2 threshold (default 1000) so
  unscheduled generation-2 collections become rare.
* Untracks pure-int ``output_token_ids`` and ``prompt_token_ids`` lists of
  newly admitted requests from CPython's cyclic GC so large token buffers are
  not traversed on every scan.
* Runs one lockstep ``gc.collect(2)`` every ``N`` steps from
  ``TPUModelRunner.execute_model``'s ``async_scheduling`` branch (just before
  ``_modify_prev_results()``) on the main thread so all ranks collect on the
  exact same step and their pauses overlap.

Requires ``scheduler_config.async_scheduling``; under synchronous scheduling,
``start()`` logs a warning and returns ``None`` without installing callbacks or
changing GC policy. ``VLLM_TPU_GC_WORKER_LOG=1`` installs only the GC callback
counters and periodic per-rank stats lines without modifying GC policy.
Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import ctypes
import gc
import os
import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

DEFAULT_GEN2_THRESHOLD = 1000
STATS_EVERY = 2000
_MAIN = threading.main_thread()

_GC_UNTRACK: Any = None
try:
    _untrack_fn = ctypes.pythonapi.PyObject_GC_UnTrack
    _untrack_fn.argtypes = [ctypes.py_object]
    _untrack_fn.restype = None
    _GC_UNTRACK = _untrack_fn
except AttributeError:
    _GC_UNTRACK = None


def period_steps() -> int:
    return envs.VLLM_TPU_GC_WORKER


def is_policy_on() -> bool:
    return period_steps() > 0


def is_log_on() -> bool:
    return is_policy_on() or bool(envs.VLLM_TPU_GC_WORKER_LOG)


def untrack_int_list(values: list[Any]) -> bool:
    """Remove a plain list of ints from CPython's cyclic garbage collector.

    Returns True if ``values`` was untracked, False if skipped (e.g. contains
    non-int items, already untracked, or non-CPython runtime).
    """
    if (
        _GC_UNTRACK is None
        or type(values) is not list
        or not gc.is_tracked(values)
        or not all(type(x) is int for x in values)
    ):
        return False
    _GC_UNTRACK(values)
    return True


class _WorkerGC:
    """Per-worker GC state; stays empty unless ``start`` ran."""

    def __init__(self) -> None:
        self.started = False
        self.policy = False
        self.period = 0
        self.rank = -1
        self.local_rank = -1
        self.tp_rank = -1
        self.threshold = 0
        self.steps = 0
        self.scheduled = 0
        self.in_scheduled = False
        self.untracked = 0
        # Per generation: passes, ns, max ns, passes on main thread, scheduled passes.
        self.n = [0, 0, 0]
        self.ns = [0, 0, 0]
        self.max_ns = [0, 0, 0]
        self.main = [0, 0, 0]
        self.sched = [0, 0, 0]
        self.start_ns = 0
        self.start_gen = -1


_W = _WorkerGC()


def _ranks(worker: Any) -> tuple[int, int, int]:
    rank = int(getattr(worker, "rank", -1))
    local_rank = int(getattr(worker, "local_rank", -1))
    try:
        from vllm.distributed import parallel_state

        tp_rank = int(parallel_state.get_tensor_model_parallel_rank())
    except Exception:
        tp_rank = -1
    return rank, local_rank, tp_rank


def start(worker: Any) -> str | None:
    """Engage worker GC policy or logging once at the end of warmup.

    Returns the logged engagement line, or ``None`` when both flags are off,
    already started, or ``async_scheduling`` is disabled.
    """
    if not is_log_on() or _W.started:
        return None
    policy = is_policy_on()
    period = period_steps()
    if not worker.scheduler_config.async_scheduling:
        logger.warning(
            "VLLM_TPU_GC_WORKER=%d / VLLM_TPU_GC_WORKER_LOG=%d requires "
            "async_scheduling; leaving GC policy and callbacks unchanged.",
            period,
            int(bool(envs.VLLM_TPU_GC_WORKER_LOG)),
        )
        return None
    _W.started = True
    _W.policy = policy
    _W.period = period
    _W.rank, _W.local_rank, _W.tp_rank = _ranks(worker)
    if policy:
        gc.freeze()
        _W.threshold = envs.VLLM_TPU_GC_GEN2_THRESHOLD or DEFAULT_GEN2_THRESHOLD
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, _W.threshold)
    gc.callbacks.append(_callback)
    thresholds = ",".join(str(t) for t in gc.get_threshold())
    line = (
        f"GCWORKER engaged rank={_W.rank} local_rank={_W.local_rank} "
        f"tp_rank={_W.tp_rank} pid={os.getpid()} policy={int(policy)} "
        f"period_steps={period} gen2_threshold={gc.get_threshold()[2]} "
        f"thresholds={thresholds} frozen={gc.get_freeze_count()}"
    )
    logger.info("%s", line)
    return line


def _callback(phase: str, info: dict[str, Any]) -> None:
    gen = info.get("generation", -1)
    if not 0 <= gen <= 2:
        return
    now = time.perf_counter_ns()
    if phase == "start":
        _W.start_ns, _W.start_gen = now, gen
        return
    if _W.start_gen != gen:
        return
    ns = now - _W.start_ns
    _W.start_gen = -1
    _W.n[gen] += 1
    _W.ns[gen] += ns
    _W.max_ns[gen] = max(_W.max_ns[gen], ns)
    _W.main[gen] += int(threading.current_thread() is _MAIN)
    _W.sched[gen] += int(_W.in_scheduled)


def untrack_new(requests: dict[str, Any], scheduler_output: Any) -> None:
    """Untrack pure-int token lists of newly admitted or resumed requests."""
    if not _W.policy:
        return
    ids = [r.req_id for r in scheduler_output.scheduled_new_reqs]
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    ids += list(getattr(cached, "resumed_req_ids", ()) or ())
    for req_id in ids:
        state = requests.get(req_id)
        if state is None:
            continue
        for values in (state.output_token_ids, state.prompt_token_ids):
            if untrack_int_list(values):
                _W.untracked += 1


def step_wait() -> None:
    """Advance worker step count and run lockstep gen-2 GC when due."""
    if not _W.started or threading.current_thread() is not _MAIN:
        return
    _W.steps += 1
    if _W.policy and _W.period > 0 and _W.steps % _W.period == 0:
        _W.in_scheduled = True
        try:
            gc.collect(2)
        finally:
            _W.in_scheduled = False
        _W.scheduled += 1
    if _W.steps % STATS_EVERY == 0:
        log_stats()


def log_stats() -> str:
    def gen(i: int) -> str:
        n = _W.n[i]
        return (
            f"g{i}={n}/{_W.ns[i] / 1e6:.1f}ms/max{_W.max_ns[i] / 1e6:.2f}"
            f"/main{_W.main[i]}/sched{_W.sched[i]}"
        )

    counts = ",".join(str(c) for c in gc.get_count())
    line = (
        f"GCWORKER rank={_W.rank} tp_rank={_W.tp_rank} pid={os.getpid()} "
        f"steps={_W.steps} policy={int(_W.policy)} scheduled={_W.scheduled} "
        f"auto_gen2={_W.n[2] - _W.sched[2]} untracked={_W.untracked} "
        f"{gen(0)} {gen(1)} {gen(2)} count={counts}"
    )
    logger.info("%s", line)
    return line


def _reset_for_tests() -> None:
    global _W
    if _callback in gc.callbacks:
        gc.callbacks.remove(_callback)
    _W = _WorkerGC()
