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
"""Defers finished-request KV block frees to the engine core's token wait.

Controlled by ``VLLM_TPU_DEFER_FIN=1`` (default off: nothing patched).

When a decode request finishes, ``Scheduler.update_from_output`` frees its KV
blocks across all cache groups and drops the last reference to the ``Request``
(deallocating its token lists) on the engine core's critical path between a
step's sampled tokens and the next dispatch. With this flag enabled, a
``_free_request_blocks`` call made inside ``update_from_output`` on the main
thread is queued with the request and worked off while the main thread is
blocked:

* one queued request per ``SpinCondition.wait()`` once the current wait has
  lasted ``OPEN_AFTER_NS``;
* all queued requests before the main thread blocks on an empty input queue;
* at the start of ``schedule()``, every entry queued ``MAX_LAG`` or more
  schedules ago and any entry whose request id has re-entered ``scheduler.requests``.

Frees outside ``update_from_output`` (preemptions, aborts) run immediately.
Host-only scheduling optimization; excluded from the compile cache key.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# A message-queue wait starts working off the queue once it has lasted this long.
OPEN_AFTER_NS = 2_000_000
# A queued free runs at the latest at the schedule() MAX_LAG schedules later.
MAX_LAG = 2
LOG_EVERY = 500

_PATCH_FLAG = "_tpu_defer_fin_patch"
_WAIT_START = "_tpu_defer_fin_wait_start_ns"
_MAIN = threading.main_thread()
# (scheduler, request, schedule count when queued)
PENDING: collections.deque[tuple[Any, Any, int]] = collections.deque()
_ORIG: dict[str, Any] = {}
_state: dict[str, int] = {"in_update": 0, "seq": 0}
stats: dict[str, int] = {
    "deferred": 0,
    "in_wait": 0,
    "idle": 0,
    "stale": 0,
    "readded": 0,
}


def enabled() -> bool:
    return bool(envs.VLLM_TPU_DEFER_FIN)


def _work_off(cause: str) -> None:
    sched, request, _ = PENDING.popleft()
    _ORIG["free"](sched, request)
    stats[cause] += 1
    del sched, request  # Request deallocates here when this was its last reference.


def flush_all(cause: str = "idle") -> None:
    while PENDING:
        _work_off(cause)


def flush_due(sched: Any) -> None:
    """Flush entries queued ``MAX_LAG`` schedules ago and re-added request ids."""
    while PENDING and _state["seq"] - PENDING[0][2] >= MAX_LAG:
        _work_off("stale")
    if PENDING and any(r.request_id in sched.requests for _, r, _ in PENDING):
        keep: collections.deque[tuple[Any, Any, int]] = collections.deque()
        while PENDING:
            item = PENDING.popleft()
            if item[1].request_id in sched.requests:
                _ORIG["free"](item[0], item[1])
                stats["readded"] += 1
            else:
                keep.append(item)
        PENDING.extend(keep)


def note_wait(cond: Any) -> None:
    """Work off one queued free once the main thread's wait lasts OPEN_AFTER_NS."""
    if threading.current_thread() is not _MAIN:
        return
    now = time.monotonic_ns()
    start = getattr(cond, _WAIT_START, 0)
    if not start:
        setattr(cond, _WAIT_START, now)
    elif PENDING and now - start >= OPEN_AFTER_NS:
        _work_off("in_wait")


def note_read(cond: Any) -> None:
    if threading.current_thread() is _MAIN:
        setattr(cond, _WAIT_START, 0)


def wrap_input_queue(q: Any) -> None:
    """Flush all queued frees before the main thread blocks on an empty queue."""
    if getattr(q.get, _PATCH_FLAG, False):
        return
    orig_get = q.get

    def get(block: bool = True, timeout: float | None = None) -> Any:
        if block and threading.current_thread() is _MAIN and PENDING and q.empty():
            flush_all("idle")
        return orig_get(block, timeout)

    setattr(get, _PATCH_FLAG, True)
    get.__dict__["__wrapped__"] = orig_get
    q.get = get


def make_free_request_blocks(orig: Any) -> Any:
    def _free_request_blocks(self: Any, request: Any) -> Any:
        if _state["in_update"] and threading.current_thread() is _MAIN:
            PENDING.append((self, request, _state["seq"]))
            stats["deferred"] += 1
            if stats["deferred"] % LOG_EVERY == 0:
                logger.info(
                    "DEFER_FIN deferred=%d in_wait=%d idle=%d stale=%d "
                    "readded=%d pending=%d",
                    stats["deferred"],
                    stats["in_wait"],
                    stats["idle"],
                    stats["stale"],
                    stats["readded"],
                    len(PENDING),
                )
            return None
        return orig(self, request)

    setattr(_free_request_blocks, _PATCH_FLAG, True)
    _free_request_blocks.__dict__["__wrapped__"] = orig
    return _free_request_blocks


def make_update_from_output(orig: Any) -> Any:
    def update_from_output(self: Any, *args: Any, **kwargs: Any) -> Any:
        _state["in_update"] += 1
        try:
            return orig(self, *args, **kwargs)
        finally:
            _state["in_update"] -= 1

    setattr(update_from_output, _PATCH_FLAG, True)
    update_from_output.__dict__["__wrapped__"] = orig
    return update_from_output


def make_schedule(orig: Any) -> Any:
    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        _state["seq"] += 1
        if PENDING:
            flush_due(self)
        return orig(self, *args, **kwargs)

    setattr(schedule, _PATCH_FLAG, True)
    schedule.__dict__["__wrapped__"] = orig
    return schedule


def patch_defer_fin() -> None:
    """Install the engine_core patch; a no-op unless VLLM_TPU_DEFER_FIN=1."""
    if not enabled():
        return
    from vllm.distributed.device_communicators import shm_broadcast
    from vllm.distributed.device_communicators.shm_broadcast import SpinCondition
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCoreProc

    if getattr(Scheduler._free_request_blocks, _PATCH_FLAG, False):
        return
    if getattr(shm_broadcast, "SPINLOOP_EXT_ENABLED", False):
        logger.warning(
            "VLLM_TPU_DEFER_FIN refused: VLLM_USE_SPINLOOP_EXT is on; "
            "finished requests are freed as before"
        )
        return
    _ORIG["free"] = Scheduler._free_request_blocks
    Scheduler._free_request_blocks = make_free_request_blocks(  # type: ignore[method-assign]
        Scheduler._free_request_blocks
    )
    Scheduler.update_from_output = make_update_from_output(  # type: ignore[method-assign]
        Scheduler.update_from_output
    )
    Scheduler.schedule = make_schedule(Scheduler.schedule)  # type: ignore[method-assign]

    orig_wait = SpinCondition.wait
    orig_record_read = SpinCondition.record_read

    def wait(self: Any, timeout_ms: Any = None) -> Any:
        note_wait(self)
        return orig_wait(self, timeout_ms)

    def record_read(self: Any) -> Any:
        note_read(self)
        return orig_record_read(self)

    for fn, orig in ((wait, orig_wait), (record_read, orig_record_read)):
        setattr(fn, _PATCH_FLAG, True)
        fn.__dict__["__wrapped__"] = orig
    SpinCondition.wait = wait  # type: ignore[method-assign]
    SpinCondition.record_read = record_read  # type: ignore[method-assign]

    init = EngineCoreProc.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        wrap_input_queue(self.input_queue)
        logger.info(
            "DEFER_FIN engaged: finished requests freed in the engine core's "
            "waits (after %.1f ms of a wait, at idle, or within %d schedules)",
            OPEN_AFTER_NS / 1e6,
            MAX_LAG,
        )

    setattr(__init__, _PATCH_FLAG, True)
    __init__.__dict__["__wrapped__"] = init
    EngineCoreProc.__init__ = __init__  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_DEFER_FIN=1: finished requests are freed in the engine "
        "core's waits (after %.1f ms of a wait, at idle, or within %d schedules)",
        OPEN_AFTER_NS / 1e6,
        MAX_LAG,
    )
