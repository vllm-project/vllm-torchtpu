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

Controlled by ``additional_config['tpu_defer_fin']`` (bool, default off).
Queues ``Scheduler._free_request_blocks`` calls made inside
``update_from_output`` and drains them during ``SpinCondition.wait``, before
idle, before ``reset_prefix_cache``, on KV allocation pressure, or within
``MAX_LAG`` schedules. Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any

from vllm_torchtpu.additional_config_flags import (
    DEFER_FIN_KEY,
    additional_config_bool,
)
from vllm_torchtpu.core import spin_wait
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TODO(https://github.com/vllm-project/vllm/issues/79386): Remove this module
# once vLLM supports wait-overlapped deferred block frees natively.

OPEN_AFTER_NS = 2_000_000
MAX_LAG = 2
LOG_EVERY = 500

_PATCH_FLAG = "_tpu_defer_fin_patch"
_WAIT_START = "_tpu_defer_fin_wait_start_ns"
_MAIN = threading.main_thread()
# (scheduler, request, schedule count when queued)
PENDING: collections.deque[tuple[Any, Any, int]] = collections.deque()
_PENDING_COUNTS: dict[str, int] = {}
_ORIG: dict[str, Any] = {}
_state: dict[str, int] = {"in_update": 0, "seq": 0}
stats: dict[str, int] = {
    "deferred": 0,
    "in_wait": 0,
    "idle": 0,
    "stale": 0,
    "readded": 0,
    "pressure": 0,
    "reset": 0,
}


def enabled(vllm_config: Any) -> bool:
    return additional_config_bool(vllm_config, DEFER_FIN_KEY)


def _pop_pending_count(req_id: str) -> None:
    count = _PENDING_COUNTS.get(req_id, 0)
    if count <= 1:
        _PENDING_COUNTS.pop(req_id, None)
    else:
        _PENDING_COUNTS[req_id] = count - 1


def _work_off(cause: str) -> None:
    sched, request, _ = PENDING.popleft()
    _pop_pending_count(request.request_id)
    _ORIG["free"](sched, request)
    stats[cause] += 1
    del sched, request  # Request deallocates here when this was its last reference.


def flush_all(cause: str = "idle") -> None:
    while PENDING:
        _work_off(cause)


def _flush_req_id(req_id: str) -> None:
    """Flush queued entries for ``req_id`` before a reused request allocates."""
    keep: collections.deque[tuple[Any, Any, int]] = collections.deque()
    while PENDING:
        item = PENDING.popleft()
        if item[1].request_id == req_id:
            _pop_pending_count(req_id)
            _ORIG["free"](item[0], item[1])
            stats["readded"] += 1
        else:
            keep.append(item)
    PENDING.extend(keep)


def flush_due(sched: Any) -> None:
    """Flush entries queued ``MAX_LAG`` schedules ago and re-added request ids."""
    while PENDING and _state["seq"] - PENDING[0][2] >= MAX_LAG:
        _work_off("stale")
    if PENDING and any(r.request_id in sched.requests for _, r, _ in PENDING):
        keep: collections.deque[tuple[Any, Any, int]] = collections.deque()
        while PENDING:
            item = PENDING.popleft()
            if item[1].request_id in sched.requests:
                _pop_pending_count(item[1].request_id)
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


def _on_idle(_engine: Any) -> None:
    if PENDING:
        flush_all("idle")


def make_free_request_blocks(orig: Any) -> Any:
    def _free_request_blocks(self: Any, request: Any) -> Any:
        if (
            _state["in_update"]
            and threading.current_thread() is _MAIN
            and self._request_blocks_can_be_freed(request)
        ):
            PENDING.append((self, request, _state["seq"]))
            _PENDING_COUNTS[request.request_id] = (
                _PENDING_COUNTS.get(request.request_id, 0) + 1
            )
            stats["deferred"] += 1
            if stats["deferred"] % LOG_EVERY == 0:
                logger.info(
                    "DEFER_FIN deferred=%d in_wait=%d idle=%d stale=%d "
                    "readded=%d pressure=%d reset=%d pending=%d",
                    stats["deferred"],
                    stats["in_wait"],
                    stats["idle"],
                    stats["stale"],
                    stats["readded"],
                    stats["pressure"],
                    stats["reset"],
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


def make_reset_prefix_cache(orig: Any) -> Any:
    def reset_prefix_cache(self: Any, *args: Any, **kwargs: Any) -> Any:
        if PENDING and threading.current_thread() is _MAIN:
            flush_all("reset")
        return orig(self, *args, **kwargs)

    setattr(reset_prefix_cache, _PATCH_FLAG, True)
    reset_prefix_cache.__dict__["__wrapped__"] = orig
    return reset_prefix_cache


def make_allocate_slots(orig: Any) -> Any:
    def allocate_slots(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _PENDING_COUNTS and threading.current_thread() is _MAIN:
            req = args[0] if args else kwargs.get("request")
            if req is not None and req.request_id in _PENDING_COUNTS:
                _flush_req_id(req.request_id)
        blocks = orig(self, *args, **kwargs)
        if blocks is None and PENDING and threading.current_thread() is _MAIN:
            flush_all("pressure")
            blocks = orig(self, *args, **kwargs)
        return blocks

    setattr(allocate_slots, _PATCH_FLAG, True)
    allocate_slots.__dict__["__wrapped__"] = orig
    return allocate_slots


def _install_scheduler_hooks(sched: Any) -> None:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

    if not getattr(Scheduler._free_request_blocks, _PATCH_FLAG, False):
        _ORIG["free"] = Scheduler._free_request_blocks
        wrapped_free = make_free_request_blocks(Scheduler._free_request_blocks)
        Scheduler._free_request_blocks = wrapped_free  # type: ignore[method-assign]
        wrapped_update = make_update_from_output(Scheduler.update_from_output)
        Scheduler.update_from_output = wrapped_update  # type: ignore[method-assign]
        wrapped_sched = make_schedule(Scheduler.schedule)
        Scheduler.schedule = wrapped_sched  # type: ignore[method-assign]
        wrapped_reset = make_reset_prefix_cache(Scheduler.reset_prefix_cache)
        Scheduler.reset_prefix_cache = wrapped_reset  # type: ignore[method-assign]
        wrapped_alloc = make_allocate_slots(KVCacheManager.allocate_slots)
        KVCacheManager.allocate_slots = wrapped_alloc  # type: ignore[method-assign]

    # Wrap instance-bound methods captured during Scheduler.__init__ (e.g. by
    # abort_on_preemption or raiden_pd) that would otherwise shadow class patches.
    if "update_from_output" in sched.__dict__:
        bound_update = sched.__dict__["update_from_output"]
        if not getattr(bound_update, _PATCH_FLAG, False):

            def inst_update(*args: Any, **kwargs: Any) -> Any:
                _state["in_update"] += 1
                try:
                    return bound_update(*args, **kwargs)
                finally:
                    _state["in_update"] -= 1

            setattr(inst_update, _PATCH_FLAG, True)
            inst_update.__dict__["__wrapped__"] = bound_update
            sched.update_from_output = inst_update
    if "reset_prefix_cache" in sched.__dict__:
        bound_reset = sched.__dict__["reset_prefix_cache"]
        if not getattr(bound_reset, _PATCH_FLAG, False):

            def inst_reset(*args: Any, **kwargs: Any) -> Any:
                if PENDING and threading.current_thread() is _MAIN:
                    flush_all("reset")
                return bound_reset(*args, **kwargs)

            setattr(inst_reset, _PATCH_FLAG, True)
            inst_reset.__dict__["__wrapped__"] = bound_reset
            sched.reset_prefix_cache = inst_reset
    if "schedule" in sched.__dict__:
        bound_sched = sched.__dict__["schedule"]
        if not getattr(bound_sched, _PATCH_FLAG, False):

            def inst_schedule(*args: Any, **kwargs: Any) -> Any:
                _state["seq"] += 1
                if PENDING:
                    flush_due(sched)
                return bound_sched(*args, **kwargs)

            setattr(inst_schedule, _PATCH_FLAG, True)
            inst_schedule.__dict__["__wrapped__"] = bound_sched
            sched.schedule = inst_schedule


def attach(engine: Any) -> None:
    """Engage deferred block frees for ``engine`` when configured and eligible."""
    if not enabled(engine.vllm_config):
        return
    if not spin_wait.is_multiproc_engine(engine) or engine.model_executor.uses_ray:
        logger.warning(
            "tpu_defer_fin not engaged: model_executor %s does not use "
            "SpinCondition; finished requests are freed as before",
            type(engine.model_executor).__name__,
        )
        return
    from vllm_torchtpu.core.experimental.prefill_wave_scheduler import (
        PrefillWaveScheduler,
    )
    from vllm_torchtpu.core.experimental.srpt_prefill_scheduler import (
        SrptPrefillScheduler,
    )

    if isinstance(engine.scheduler, (SrptPrefillScheduler, PrefillWaveScheduler)):
        logger.warning(
            "tpu_defer_fin not engaged: %s checks free KV blocks before "
            "super().schedule(); finished requests are freed as before",
            type(engine.scheduler).__name__,
        )
        return
    if not spin_wait.ensure_spin_wait_installed():
        return
    _install_scheduler_hooks(engine.scheduler)
    spin_wait.register_wait_hooks(
        on_wait=note_wait, on_read=note_read, on_idle=_on_idle
    )
    logger.info(
        "tpu_defer_fin engaged: finished requests are freed in engine-core "
        "waits (after %.1f ms, at idle/pressure/reset, or within %d schedules)",
        OPEN_AFTER_NS / 1e6,
        MAX_LAG,
    )


def patch_defer_fin() -> None:
    """Register the engine-core init hook; inert unless tpu_defer_fin is True."""
    spin_wait.register_wait_hooks(on_engine_init=attach)
