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
"""Progress guarantee for asynchronous KV loads (vLLM v0.31.1rc0 scheduler).

An asynchronous KV load is a connector load that completes in a later step,
for example a host-memory prefix hit of `TPUHostPrefixConnector` or a P/D
transfer on the decode instance. vLLM allocates the device blocks of the
loaded prefix when it starts the load. The request then waits, holding these
blocks, until the load completes and the scheduler can allocate the blocks of
its next chunk. A request in this state is not running, so vLLM never
preempts it.

The upstream scheduler admits a load only if the load fits in the free blocks
minus a reservation for every in-flight prefill (`_request_remaining_blocks`).
Two defects let loaded requests fill the pool so that none of them can
allocate its next chunk while no request runs. The engine then makes no
progress for good (measured on a DeepSeek-V4.1 prefill instance: 0 running,
98.5% of the KV pool held by 7 loaded requests).

1. The reservation is too small for sliding-window groups. For a
   recycling group (sliding window, chunked local attention) upstream caps
   the required blocks at `max_admission_blocks_per_request` and subtracts
   `len(req_to_blocks)`. That length also counts the null placeholders that
   stand for blocks outside the window. A loaded request with a long prefix
   has many placeholders, so its reservation in every sliding-window group is
   0, although its next chunk needs about (window + chunk) / block_size blocks
   per group. Example (CPU test): 592 loaded tokens, 4-token sliding-window
   pages: 148 entries, of which 2 are real blocks. The cap is 19 blocks, so
   upstream reserves max(19 - 148, 0) = 0, but the next 48-token chunk needs
   12 blocks in each of the two groups.
2. A load is admitted without room for its own next chunk. Only the other
   in-flight prefills are reserved.

This module installs three changes on `Scheduler`:

- `_request_remaining_blocks` counts only real blocks against the cap of a
  recycling group, so the reservation is an upper bound on what the request
  can still allocate (the cap bounds the real blocks it can hold at once).
- An asynchronous-load allocation is admitted only if the free blocks also
  cover the request's own first chunk after the load.
- A fallback for any remaining case: when a step schedules nothing, no request
  runs and the first loaded request could not allocate its chunk, the
  scheduler releases the device blocks of the youngest other loaded request
  whose load has completed. The released blocks stay in the prefix cache as
  evictable blocks and the host copy is unchanged, so the released request
  later gets a prefix hit again. The request goes to the front of the waiting
  queue with no computed tokens, like a preempted request.

Set `VLLM_TPU_ASYNC_LOAD_ADMISSION=0` to keep the upstream behavior.
"""

from __future__ import annotations

from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_INSTALLED_ATTR = "_tpu_async_load_admission"
# Consecutive steps in which no request runs and the first loaded request
# fails to allocate before a release. Two steps rule out a step in which a
# subclass (SrptPrefillScheduler) took its running chunks out of `running`.
_BLOCKED_STEPS_BEFORE_RELEASE = 2
# Scheduler attributes replaced by `install`, restored by `uninstall`.
_ORIGINALS: dict[str, Any] = {}


def _managers(scheduler: Scheduler) -> list[Any]:
    coordinator = scheduler.kv_cache_manager.coordinator
    return list(getattr(coordinator, "single_type_managers", ()))


def _recycling_reservation_correction(
    scheduler: Scheduler, request: Request, full_num_tokens: int
) -> int:
    """Blocks that upstream's reservation omits for recycling groups.

    For each group with an admission cap whose block list holds null
    placeholders, returns the difference between the real need,
    `max(min(required, cap) - real_blocks, 0)`, and upstream's value,
    `max(min(required, cap) - len(block_list), 0)`.
    """
    correction = 0
    rid = request.request_id
    for manager in _managers(scheduler):
        cap = getattr(manager, "max_admission_blocks_per_request", None)
        if cap is None:
            continue
        blocks = manager.req_to_blocks.get(rid)
        if not blocks:
            continue
        real = sum(1 for block in blocks if not block.is_null)
        if real == len(blocks):
            continue
        required = min(cdiv(full_num_tokens, manager.block_size), cap)
        correction += max(required - real, 0) - max(required - len(blocks), 0)
    return correction


def _own_chunk_extra_blocks(
    scheduler: Scheduler,
    request: Request,
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
    new_computed_blocks: Any,
    num_lookahead_tokens: int,
) -> int:
    """Blocks the request's first chunk after its load needs beyond the load.

    The load restores `local + external` tokens. After it completes, the
    scheduler rewinds the computed count by the sliding-window replay
    (`prefix_replay_tokens`) and schedules one chunk of at most
    `max_num_batched_tokens` tokens from there. The count is taken for a
    request that holds no blocks yet, which is the case at admission. The
    sliding-window groups are counted from the replay start, so the result is
    an upper bound.
    """
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    hit = num_local_computed_tokens + num_external_computed_tokens
    start = max(hit - scheduler.prefix_replay_tokens, num_local_computed_tokens)
    chunk_end = min(
        start + scheduler.scheduler_config.max_num_batched_tokens, request.num_tokens
    )
    chunk_end = max(chunk_end, hit)
    max_len = scheduler.max_model_len
    prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
    blocks = (
        new_computed_blocks.blocks
        if new_computed_blocks is not None
        else manager.empty_kv_cache_blocks.blocks
    )

    def need(num_tokens: int, computed: int) -> int:
        return coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(num_tokens, max_len),
            new_computed_blocks=blocks,
            num_encoder_tokens=0,
            total_computed_tokens=computed,
            num_local_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=min(num_tokens, max_len),
            prefill_end=prefill_end,
        )

    with_chunk = need(chunk_end + num_lookahead_tokens, start)
    load_only = need(hit, hit)
    return max(with_chunk - load_only, 0)


def _wrap_allocate_slots(scheduler: Scheduler) -> None:
    """Make an asynchronous-load allocation also reserve the request's chunk."""
    manager = scheduler.kv_cache_manager
    original = manager.allocate_slots

    def allocate_slots(request: Request, num_new_tokens: int, *args, **kwargs):
        num_external = kwargs.get("num_external_computed_tokens", 0)
        if (
            args
            or num_new_tokens != 0
            or not kwargs.get("delay_cache_blocks", False)
            or num_external <= 0
            or request.num_computed_tokens != 0
        ):
            return original(request, num_new_tokens, *args, **kwargs)
        extra = _own_chunk_extra_blocks(
            scheduler,
            request,
            kwargs.get("num_new_computed_tokens", 0),
            num_external,
            kwargs.get("new_computed_blocks"),
            scheduler.num_lookahead_tokens,
        )
        kwargs["reserved_blocks"] = kwargs.get("reserved_blocks", 0) + extra
        blocks = original(request, num_new_tokens, **kwargs)
        stats = scheduler._tpu_async_load_stats
        stats["admitted" if blocks is not None else "deferred"] += 1
        return blocks

    manager.allocate_slots = allocate_slots


def _load_completed(scheduler: Scheduler, request: Request) -> bool:
    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        return request.request_id in scheduler.finished_recving_kv_req_ids
    return request.num_computed_tokens > 0


def _blocked_head(scheduler: Scheduler) -> Request | None:
    """The first queued block holder, if the last step proved it blocked.

    The waiting pass promotes a completed load to WAITING / PREEMPTED (with
    its computed tokens) only when it visits the request, so a head in that
    state that the step did not schedule failed to allocate its chunk.
    """
    for request in scheduler.kv_holding_waiting:
        if (
            request.status
            in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
            )
            and request.num_computed_tokens > 0
        ):
            return request
        return None
    return None


def _release(scheduler: Scheduler, victim: Request) -> None:
    """Free a loaded, never-scheduled request's device blocks and requeue it."""
    if victim.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        # Caches the loaded blocks, so they stay findable after the free.
        scheduler._update_waiting_for_remote_kv(victim)
        victim.status = (
            RequestStatus.PREEMPTED if victim.num_preemptions else RequestStatus.WAITING
        )
    scheduler.kv_cache_manager.free(victim)
    victim.num_computed_tokens = 0
    scheduler._inflight_prefills.discard(victim)
    scheduler._set_kv_fetch_stage(victim, None)
    scheduler.kv_holding_waiting.remove_request(victim)
    scheduler.deferred_waiting.discard(victim)
    scheduler.waiting.prepend_request(victim)


def _release_for_blocked_head(scheduler: Scheduler) -> None:
    head_id, blocked_steps = scheduler._tpu_blocked_head
    if blocked_steps < _BLOCKED_STEPS_BEFORE_RELEASE:
        return
    scheduler._tpu_blocked_head = (None, 0)
    if scheduler.running:
        return
    head = _blocked_head(scheduler)
    if head is None or head.request_id != head_id:
        return
    candidates = [
        r
        for r in scheduler.kv_holding_waiting
        if r is not head and _load_completed(scheduler, r)
    ]
    if not candidates:
        return
    victim = candidates[-1]
    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    _release(scheduler, victim)
    scheduler._tpu_async_load_stats["released"] += 1
    logger.warning(
        "Async KV load admission: no request could run and %s could not "
        "allocate its next chunk (%d free blocks); released the loaded blocks "
        "of %s (%d free blocks now). Releases so far: %d.",
        head.request_id,
        free_before,
        victim.request_id,
        scheduler.kv_cache_manager.block_pool.get_num_free_blocks(),
        scheduler._tpu_async_load_stats["released"],
    )


def install() -> None:
    """Patch `Scheduler` in place; idempotent."""
    if getattr(Scheduler, _INSTALLED_ATTR, False):
        return
    original_init = Scheduler.__init__
    original_remaining = Scheduler._request_remaining_blocks
    original_schedule = Scheduler.schedule
    _ORIGINALS.update(
        __init__=original_init,
        _request_remaining_blocks=original_remaining,
        schedule=original_schedule,
    )

    def __init__(self, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        self._tpu_async_load_stats = {"admitted": 0, "deferred": 0, "released": 0}
        # (request id, consecutive steps it was proved blocked).
        self._tpu_blocked_head = (None, 0)
        _wrap_allocate_slots(self)

    def _request_remaining_blocks(self, request: Request) -> int:
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        return original_remaining(self, request) + _recycling_reservation_correction(
            self, request, full_num_tokens
        )

    def schedule(self, *args, **kwargs):
        _release_for_blocked_head(self)
        output = original_schedule(self, *args, **kwargs)
        head = None
        if output.total_num_scheduled_tokens == 0 and not self.running:
            head = _blocked_head(self)
        if head is None:
            self._tpu_blocked_head = (None, 0)
        else:
            last_id, steps = self._tpu_blocked_head
            steps = steps + 1 if last_id == head.request_id else 1
            self._tpu_blocked_head = (head.request_id, steps)
        return output

    Scheduler.__init__ = __init__
    Scheduler._request_remaining_blocks = _request_remaining_blocks
    Scheduler.schedule = schedule
    setattr(Scheduler, _INSTALLED_ATTR, True)
    logger.info("Applied TPU patch: asynchronous KV load admission.")


def uninstall() -> None:
    """Restore the upstream `Scheduler` methods (for tests)."""
    if not getattr(Scheduler, _INSTALLED_ATTR, False):
        return
    for name, value in _ORIGINALS.items():
        setattr(Scheduler, name, value)
    _ORIGINALS.clear()
    setattr(Scheduler, _INSTALLED_ATTR, False)


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    # The host prefix tier's loads fill the pool without it (module docstring).
    if envs.VLLM_TPU_ASYNC_LOAD_ADMISSION or envs.VLLM_TPU_HOST_PREFIX_TIER_BYTES:
        install()
