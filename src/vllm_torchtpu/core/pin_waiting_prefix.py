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
"""Pin the cached prefix of waiting requests (``VLLM_TPU_PIN_WAITING_PREFIX=1``).

Why: on a prefill-bound P/D leg the waiting queue grows with load. A request's
cached prefix is free (refcount 0) while it waits, so every block written for
the requests ahead of it can evict it. The longer the queue, the more queued
prefixes are evicted, the more each one costs to compute, and the longer the
queue becomes.

What: at the start of each ``Scheduler.schedule`` call,

1. requests that have left the waiting states (scheduled, so their own
   allocation now holds the blocks, or finished) give their pins back
   (``BlockPool.free_blocks``);
2. waiting requests not seen yet, in queue order, pin their current cached
   prefix (``coordinator.find_longest_cache_hit``, which leaves the
   prefix-cache stats alone, then ``BlockPool.touch``) while the pinned blocks
   stay under ``VLLM_TPU_PIN_WAITING_MAX_FRAC`` of the pool (0.35 by default).
   A request is tried once.

A pinned block is still cached, so the scheduler's own lookup finds it when the
request is scheduled and takes its own reference before the pin is released one
step later. Engine-core only; inert unless the flag is set.
"""

from __future__ import annotations

import time
from typing import Any, cast

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_TPU_PIN_WAITING_PREFIX"


def enabled() -> bool:
    return bool(envs.VLLM_TPU_PIN_WAITING_PREFIX)


class _Pins:
    def __init__(self, max_frac: float) -> None:
        self.max_frac = max_frac
        self.by_req: dict[str, list] = {}
        self.tried: set[str] = set()
        self.blocks = 0
        self.counts = dict.fromkeys(
            (
                "pinned_reqs",
                "pinned_blocks",
                "released_reqs",
                "zero_hit",
                "over_budget",
                "stall_released",
            ),
            0,
        )
        self.skip_pin_until_progress = False
        self.last_log = time.monotonic()

    def maybe_log(self) -> None:
        now = time.monotonic()
        if now - self.last_log < 60.0:
            return
        self.last_log = now
        logger.info(
            "pin-waiting: holding %d reqs / %d blocks; %s",
            len(self.by_req),
            self.blocks,
            " ".join(f"{k}={v}" for k, v in self.counts.items()),
        )


def _waiting(status) -> bool:
    from vllm.v1.request import RequestStatus

    return status in (
        RequestStatus.WAITING,
        RequestStatus.PREEMPTED,
        RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        RequestStatus.WAITING_FOR_REMOTE_KVS,
        RequestStatus.WAITING_FOR_STREAMING_REQ,
    )


def release_done(pins: _Pins, requests: dict, block_pool) -> None:
    """Give back the pins of requests no longer waiting."""
    for req_id in [
        r for r in pins.by_req if not (r in requests and _waiting(requests[r].status))
    ]:
        blocks = pins.by_req.pop(req_id)
        pins.blocks -= len(blocks)
        block_pool.free_blocks(blocks)
        pins.counts["released_reqs"] += 1
    # Forget requests that are gone, so the tried set stays bounded.
    if len(pins.tried) > 4 * max(1, len(requests)):
        pins.tried &= set(requests)


def keep_reserve(pins: _Pins, waiting, block_pool, reserve_frac: float) -> None:
    """Release pins, latest-queued first, until ``reserve_frac`` of the pool is free.

    Pins must never squeeze the requests being scheduled: a short pool preempts running
    requests, and a preempted P/D producer request that replays after its transfer was
    registered is fatal (conflicting replay after terminal Stage-3 producer registration
    when half the pool is pinned).
    """
    need = int(reserve_frac * block_pool.num_gpu_blocks)
    if block_pool.get_num_free_blocks() >= need or not pins.by_req:
        return
    order = [r.request_id for r in waiting if r.request_id in pins.by_req]
    order_set = set(order)
    rest = [rid for rid in pins.by_req if rid not in order_set]
    for rid in reversed(rest + order):
        if block_pool.get_num_free_blocks() >= need:
            break
        blocks = pins.by_req.pop(rid)
        pins.blocks -= len(blocks)
        block_pool.free_blocks(blocks)
        pins.counts["reserve_released"] = pins.counts.get("reserve_released", 0) + 1


def pin_new(pins: _Pins, waiting, manager, reserve_frac: float = 0.0) -> None:
    """Pin the cached prefix of waiting requests not tried yet, within budget."""
    pool = manager.block_pool
    budget = int(pins.max_frac * pool.num_gpu_blocks)
    need = int(reserve_frac * pool.num_gpu_blocks)
    for request in waiting:
        rid = request.request_id
        if rid in pins.tried:
            continue
        if pins.blocks >= budget or pool.get_num_free_blocks() < need:
            pins.counts["over_budget"] += 1
            return
        hashes = getattr(request, "block_hashes", None)
        if request.num_tokens <= 1 or not hashes or not manager.enable_caching:
            pins.tried.add(rid)
            pins.counts["zero_hit"] += 1
            continue
        max_hit_len = request.get_max_cache_hit_length()
        if max_hit_len <= 0:
            pins.tried.add(rid)
            pins.counts["zero_hit"] += 1
            continue
        groups, num_tokens, _ = manager.coordinator.find_longest_cache_hit(
            hashes, max_hit_len
        )
        blocks = [b for g in groups for b in g if not b.is_null]
        if not num_tokens or not blocks:
            pins.tried.add(rid)
            pins.counts["zero_hit"] += 1
            continue
        if pins.blocks + len(blocks) > budget:
            pins.counts["over_budget"] += 1
            continue
        free_needed = sum(1 for b in blocks if b.ref_cnt == 0)
        if pool.get_num_free_blocks() - free_needed < need:
            pins.counts["over_budget"] += 1
            return
        pins.tried.add(rid)
        pool.touch(blocks)
        pins.by_req[rid] = blocks
        pins.blocks += len(blocks)
        pins.counts["pinned_reqs"] += 1
        pins.counts["pinned_blocks"] += len(blocks)


def _run_pin_step(scheduler: Any, max_frac: float, reserve_frac: float) -> None:
    pins = scheduler.__dict__.get("_tpu_pin_waiting")
    if pins is None:
        pins = scheduler.__dict__["_tpu_pin_waiting"] = _Pins(max_frac)
    manager = scheduler.kv_cache_manager
    # Clear same-step unwritten block tracking from the previous step
    # before probing the cache (idempotent with orig_schedule's call).
    manager.new_step_starts()
    release_done(pins, scheduler.requests, manager.block_pool)
    if pins.skip_pin_until_progress:
        if getattr(scheduler, "running", None):
            pins.skip_pin_until_progress = False
        else:
            pins.maybe_log()
            return
    keep_reserve(pins, scheduler.waiting, manager.block_pool, reserve_frac)
    pin_new(pins, scheduler.waiting, manager, reserve_frac)
    pins.maybe_log()


def _release_on_idle_stall(scheduler: Any, output: Any) -> None:
    pins = scheduler.__dict__.get("_tpu_pin_waiting")
    if pins is None or not hasattr(output, "num_scheduled_tokens"):
        return
    if output.num_scheduled_tokens:
        pins.skip_pin_until_progress = False
        return
    running = getattr(scheduler, "running", None)
    if running is None or running or not scheduler.waiting or not pins.by_req:
        return
    pool = scheduler.kv_cache_manager.block_pool
    for blocks in pins.by_req.values():
        pool.free_blocks(blocks)
    pins.counts["stall_released"] = pins.counts.get("stall_released", 0) + len(
        pins.by_req
    )
    pins.by_req.clear()
    pins.blocks = 0
    pins.tried.clear()
    pins.skip_pin_until_progress = True


def maybe_run_before_schedule(scheduler: Any) -> None:
    """Run the pin step early (e.g. before SRPT hold selection) when patched."""
    from vllm.v1.core.sched.scheduler import Scheduler

    params = Scheduler.__dict__.get("_tpu_pin_waiting_params")
    if params is None:
        return
    max_frac, reserve_frac = params
    _run_pin_step(scheduler, max_frac, reserve_frac)
    scheduler.__dict__["_tpu_pin_waiting_ran"] = True


def patch_pin_waiting_prefix() -> None:
    """Install the hook. Idempotent; no-op unless VLLM_TPU_PIN_WAITING_PREFIX is set."""
    if not enabled():
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.__dict__.get("_tpu_pin_waiting_patch", False):
        return
    max_frac = float(envs.VLLM_TPU_PIN_WAITING_MAX_FRAC)
    # Free blocks (incl. evictable cached ones) kept for the requests being scheduled.
    reserve_frac = float(envs.VLLM_TPU_PIN_WAITING_RESERVE_FRAC)
    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        if not self.__dict__.pop("_tpu_pin_waiting_ran", False):
            _run_pin_step(self, max_frac, reserve_frac)
        out = orig_schedule(self, *args, **kwargs)
        _release_on_idle_stall(self, out)
        return out

    schedule_fn: Any = cast(Any, schedule)
    schedule_fn.__wrapped__ = orig_schedule
    scheduler_cls: Any = cast(Any, Scheduler)
    scheduler_cls.schedule = schedule
    scheduler_cls._tpu_pin_waiting_patch = True
    scheduler_cls._tpu_pin_waiting_params = (max_frac, reserve_frac)
    logger.info(
        "pin-waiting: on (max %.0f%% of the pool, keep %.0f%% free)",
        100 * max_frac,
        100 * reserve_frac,
    )
