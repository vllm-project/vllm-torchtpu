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
queue grows.

What: at the start of each ``Scheduler.schedule`` call,

1. requests that have left the waiting states (scheduled, so their own
   allocation now holds the blocks, or finished) give their pins back
   (``BlockPool.free_blocks``);
2. if fewer than ``VLLM_TPU_PIN_WAITING_RESERVE_FRAC`` (default 0.25) of the
   pool is free, pins are released latest-queued first until the reserve is
   restored;
3. waiting requests not seen yet, in queue order, pin their current cached
   prefix (``coordinator.find_longest_cache_hit``, which leaves the prefix-cache
   stats alone, then ``BlockPool.touch``) while pinned blocks stay under
   ``VLLM_TPU_PIN_WAITING_MAX_FRAC`` of the pool (0.35 by default) and the free
   reserve is respected. A request is tried once.

A pinned block is still cached, so the scheduler's own lookup finds it when the
request is scheduled and takes its own reference before the pin is released one
step later. Engine-core only; inert unless the flag is set.
"""

from __future__ import annotations

import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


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
            ),
            0,
        )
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
        RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
        RequestStatus.WAITING_FOR_STREAMING_REQ,
    )


def release_done(pins: _Pins, requests: dict, block_pool) -> None:
    """Give back the pins of requests no longer waiting."""
    done = [
        r for r in pins.by_req if not (r in requests and _waiting(requests[r].status))
    ]
    for req_id in done:
        blocks = pins.by_req.pop(req_id)
        pins.blocks -= len(blocks)
        block_pool.free_blocks(blocks)
        pins.counts["released_reqs"] += 1
    # Forget requests that are gone, so the tried set stays bounded.
    if len(pins.tried) > 4 * max(1, len(requests)):
        pins.tried &= set(requests)


def keep_reserve(pins: _Pins, waiting, block_pool, reserve_frac: float) -> None:
    """Release pins, latest-queued first, until the pool has ``reserve_frac``
    of its blocks free.

    Pins must never squeeze the requests being scheduled: a short pool preempts
    running requests, and a preempted P/D producer request that replays after
    its transfer was registered is fatal.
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


def _find_longest_cache_hit_bypassing_unwritten(manager, hashes, max_hit: int):
    pool_state = manager.block_pool.__dict__
    unwritten = pool_state.pop("_tpu_unwritten_block_ids", None)
    try:
        return manager.coordinator.find_longest_cache_hit(hashes, max_hit)
    finally:
        if unwritten is not None:
            pool_state["_tpu_unwritten_block_ids"] = unwritten


def pin_new(pins: _Pins, waiting, manager, reserve_frac: float = 0.0) -> None:
    """Pin the cached prefix of waiting requests not tried yet, in queue order,
    within budget."""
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
        if getattr(request, "num_computed_tokens", 0) > 0 or getattr(
            request, "skip_reading_prefix_cache", False
        ):
            pins.tried.add(rid)
            pins.counts["zero_hit"] += 1
            continue
        get_max_hit = getattr(request, "get_max_cache_hit_length", None)
        max_hit = get_max_hit() if callable(get_max_hit) else request.num_tokens - 1
        hashes = getattr(request, "block_hashes", None)
        if not hashes or not manager.enable_caching or max_hit <= 0:
            pins.tried.add(rid)
            pins.counts["zero_hit"] += 1
            continue
        groups, num_tokens, _ = _find_longest_cache_hit_bypassing_unwritten(
            manager, hashes, max_hit
        )
        blocks = [b for g in groups for b in g if not b.is_null]
        if not num_tokens or not blocks:
            pins.tried.add(rid)
            pins.counts["zero_hit"] += 1
            continue
        free_hits = sum(1 for b in blocks if b.ref_cnt == 0)
        if (
            pins.blocks + len(blocks) > budget
            or pool.get_num_free_blocks() - free_hits < need
        ):
            pins.counts["over_budget"] += 1
            continue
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
    release_done(pins, scheduler.requests, manager.block_pool)
    keep_reserve(pins, scheduler.waiting, manager.block_pool, reserve_frac)
    pin_new(pins, scheduler.waiting, manager, reserve_frac)
    pins.maybe_log()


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
    """Install the hook. Idempotent; a no-op unless VLLM_TPU_PIN_WAITING_PREFIX
    is set."""
    if not enabled():
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.__dict__.get("_tpu_pin_waiting_patch", False):
        return
    max_frac = envs.VLLM_TPU_PIN_WAITING_MAX_FRAC
    # Free blocks (incl. evictable cached ones) kept for requests being scheduled.
    reserve_frac = envs.VLLM_TPU_PIN_WAITING_RESERVE_FRAC
    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        if not self.__dict__.pop("_tpu_pin_waiting_ran", False):
            _run_pin_step(self, max_frac, reserve_frac)
        return orig_schedule(self, *args, **kwargs)

    schedule.__wrapped__ = orig_schedule
    Scheduler.schedule = schedule
    Scheduler._tpu_pin_waiting_patch = True
    Scheduler._tpu_pin_waiting_params = (max_frac, reserve_frac)
    logger.info(
        "pin-waiting: on (max %.0f%% of the pool, keep %.0f%% free)",
        100 * max_frac,
        100 * reserve_frac,
    )
