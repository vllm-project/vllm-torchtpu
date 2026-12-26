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
"""Refresh cached HBM prefix LRU positions on request arrival.

Under waiting-queue congestion, returning multi-turn requests can wait seconds
before ``Scheduler.schedule()`` admits them; plain LRU can evict their own
unreferenced cached HBM prefix blocks while they sit in ``waiting``.

When ``VLLM_TPU_ARRIVAL_TOUCH=1`` (default OFF), this engine-core patch wraps
``Scheduler.add_request`` to perform a non-pinning, zero-DMA, zero-RPC LRU
refresh:

1. Queries ``coordinator.find_longest_cache_hit`` (DCP-aware across both
   ``DCP=1`` and ``DCP>1``), capped to ``DraftSwaPrefixGuard``'s safe prefix
   when draft SWA capping is active.
2. Rotates linked unreferenced blocks (``ref_cnt == 0``) to the MRU tail of
   ``free_block_queue`` in tail-first order (so block 0 lands newest),
   compatible with both ``FreeKVCacheBlockQueue`` and
   ``SegmentedFreeBlockQueue`` (``reuse_aware_eviction``).
3. Notifies any write-back offloading connector implementing
   ``FreeQueueReorderNotifier`` whenever blocks move so write-back rescans its
   shifted eviction window.
4. When compact HBM draft SWA is active (``DraftHbmSlotDirectory``), refreshes
   already-resident trailing SWA draft slots to MRU without allocating or
   pinning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from vllm_torchtpu import envs
from vllm_torchtpu.core.eviction_aware_connector import FreeQueueReorderNotifier
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload.draft_swa import (
    draft_swa_first_block,
    get_draft_swa_prefix_guard,
)

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_arrival_touch_patch"
_STATE_ATTR = "_tpu_arrival_touch_stats"
_LOG_INTERVAL_S = 60.0


@runtime_checkable
class ArrivalLocalToucher(Protocol):
    """Zero-RPC connector hook to refresh local host DRAM and draft sidecar
    entries for an arriving request while it sits in the waiting queue."""

    def touch_local_on_arrival(
        self, request: Any, num_local_tokens: int
    ) -> tuple[int, int]: ...


@runtime_checkable
class QueuedPrefixToucher(Protocol):
    """Non-blocking connector hook to periodically refresh local and peer host
    DRAM LRU positions for queued requests waiting in the scheduler."""

    def touch_queued_prefix(
        self, request: Any, num_local_tokens: int
    ) -> tuple[int, int]: ...


@dataclass
class _ArrivalTouchStats:
    last_log: float
    requests: int = 0
    hit_requests: int = 0
    moved_blocks: int = 0
    draft_slots: int = 0
    host_dram_touched: int = 0
    draft_sidecar_touched: int = 0
    elapsed_s: float = 0.0


def enabled() -> bool:
    return bool(envs.VLLM_TPU_ARRIVAL_TOUCH)


def _is_linked_free_block(block: Any) -> bool:
    """True iff ``block`` is unreferenced, hashed, non-null, and linked in the
    free queue (sentinels keep both links non-None for every queued block)."""
    if block.ref_cnt != 0 or block.is_null or block.block_hash is None:
        return False
    return block.prev_free_block is not None and block.next_free_block is not None


def _requeue_tail(free_queue: Any, blocks: list[Any]) -> int:
    """Move ``blocks`` to the MRU tail of ``free_queue`` without changing ref_cnt."""
    if not blocks:
        return 0
    removed: list[Any] = []
    try:
        for block in blocks:
            free_queue.remove(block)
            removed.append(block)
    finally:
        if removed:
            free_queue.append_n(removed)
    return len(removed)


def _touch_hbm_prefix_with_matched(
    kv_cache_manager: Any,
    request: Any,
    *,
    connector: Any = None,
) -> tuple[int, int, int]:
    """Refresh cached HBM prefix blocks and return
    ``(moved, draft_slots, local_tokens)``."""
    if (
        kv_cache_manager is None
        or not kv_cache_manager.enable_caching
        or request.skip_reading_prefix_cache
        or request.num_computed_tokens > 0
    ):
        return 0, 0, -1
    block_hashes = request.block_hashes
    num_tokens = int(request.num_tokens)
    if not block_hashes or num_tokens <= 1:
        return 0, 0, -1
    block_pool = kv_cache_manager.block_pool
    coordinator = kv_cache_manager.coordinator
    if block_pool is None or coordinator is None:
        return 0, 0, -1

    hit_blocks, matched_tokens, _ = coordinator.find_longest_cache_hit(
        block_hashes, num_tokens - 1
    )
    moved = 0
    draft_touched = 0
    effective_local_tokens = 0
    if matched_tokens and hit_blocks:
        guard = get_draft_swa_prefix_guard(kv_cache_manager)
        max_group_blocks: int | None = None
        safe_tokens = int(matched_tokens)
        if guard is not None and guard.has_potential_missing():
            group0 = hit_blocks[0]
            if group0:
                safe_tokens = guard.safe_local_prefix_tokens(
                    group0,
                    num_tokens=guard.effective_request_tokens(request),
                    matched_tokens=int(matched_tokens),
                    count_stats=False,
                )
                if safe_tokens <= 0:
                    max_group_blocks = 0
                elif safe_tokens < int(matched_tokens):
                    max_group_blocks = safe_tokens // guard.logical_block_tokens
        effective_local_tokens = max(0, safe_tokens)

        sliced_groups = [
            group[:max_group_blocks] if max_group_blocks is not None else group
            for group in hit_blocks
        ]
        max_len = max((len(g) for g in sliced_groups), default=0)
        if max_len > 0:
            # Tail-first across positions so block 0 is appended last (newest MRU).
            seen_ids: set[int] = set()
            to_move: list[Any] = []
            for pos in range(max_len - 1, -1, -1):
                for group in sliced_groups:
                    if pos >= len(group):
                        continue
                    block = group[pos]
                    bid = block.block_id
                    if bid in seen_ids:
                        continue
                    if _is_linked_free_block(block):
                        seen_ids.add(bid)
                        to_move.append(block)

            moved = _requeue_tail(block_pool.free_block_queue, to_move)
            if moved > 0 and isinstance(connector, FreeQueueReorderNotifier):
                connector.mark_free_queue_reordered()

            if guard is not None and guard.hbm_slot_dir is not None:
                group0 = sliced_groups[0]
                if group0:
                    eff_tokens = guard.effective_request_tokens(request)
                    first_swa = draft_swa_first_block(
                        eff_tokens, guard.sliding_window, guard.logical_block_tokens
                    )
                    if first_swa < len(group0):
                        draft_touched = guard.hbm_slot_dir.touch_existing_blocks(
                            [b.block_id for b in group0[first_swa:]]
                        )

    return moved, draft_touched, effective_local_tokens


def touch_hbm_prefix(
    kv_cache_manager: Any,
    request: Any,
    *,
    connector: Any = None,
) -> tuple[int, int]:
    """Refresh cached HBM prefix blocks (and resident compact draft SWA tail
    slots) for an arriving ``request``, plus zero-RPC local host DRAM / draft
    sidecar entries when ``connector`` implements ``ArrivalLocalToucher``.

    Returns ``(moved_hbm_blocks, touched_draft_slots)``.
    """
    moved, draft_touched, local_tokens = _touch_hbm_prefix_with_matched(
        kv_cache_manager, request, connector=connector
    )
    if local_tokens >= 0 and isinstance(connector, ArrivalLocalToucher):
        connector.touch_local_on_arrival(request, local_tokens)
    return moved, draft_touched


def _maybe_log_stats(scheduler: Any) -> None:
    stats = scheduler.__dict__.get(_STATE_ATTR)
    if stats is None:
        return
    now = time.monotonic()
    if now - stats.last_log < _LOG_INTERVAL_S:
        return
    if stats.requests <= 0:
        stats.last_log = now
        return
    avg_us = (stats.elapsed_s / stats.requests) * 1e6
    logger.info(
        "arrival-touch (%.0fs): requests=%d hit_requests=%d moved_hbm_blocks=%d "
        "touched_draft_slots=%d host_dram_touched=%d draft_sidecar_touched=%d "
        "avg_us=%.1f",
        now - stats.last_log,
        stats.requests,
        stats.hit_requests,
        stats.moved_blocks,
        stats.draft_slots,
        stats.host_dram_touched,
        stats.draft_sidecar_touched,
        avg_us,
    )
    stats.last_log = now
    stats.requests = 0
    stats.hit_requests = 0
    stats.moved_blocks = 0
    stats.draft_slots = 0
    stats.host_dram_touched = 0
    stats.draft_sidecar_touched = 0
    stats.elapsed_s = 0.0


def install_arrival_touch() -> None:
    """Wrap ``Scheduler.add_request`` when ``VLLM_TPU_ARRIVAL_TOUCH=1``."""
    if not enabled():
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.add_request.__dict__.get(_PATCH_FLAG, False):
        return
    orig_add_request = Scheduler.add_request

    def _wrapped_add_request(self: Any, request: Any) -> Any:
        result = orig_add_request(self, request)
        if not enabled():
            return result
        t0 = time.perf_counter()
        moved, draft_touched, local_tokens = _touch_hbm_prefix_with_matched(
            self.kv_cache_manager,
            request,
            connector=self.connector,
        )
        host_dram_touched = 0
        sidecar_touched = 0
        if local_tokens >= 0 and isinstance(self.connector, ArrivalLocalToucher):
            try:
                host_dram_touched, sidecar_touched = (
                    self.connector.touch_local_on_arrival(request, local_tokens)
                )
            except Exception:
                logger.exception("arrival-touch: touch_local_on_arrival failed")
        dt = time.perf_counter() - t0
        stats = self.__dict__.get(_STATE_ATTR)
        if stats is None:
            stats = _ArrivalTouchStats(last_log=time.monotonic())
            self.__dict__[_STATE_ATTR] = stats
        stats.requests += 1
        if (
            moved > 0
            or draft_touched > 0
            or host_dram_touched > 0
            or sidecar_touched > 0
        ):
            stats.hit_requests += 1
            stats.moved_blocks += moved
            stats.draft_slots += draft_touched
            stats.host_dram_touched += host_dram_touched
            stats.draft_sidecar_touched += sidecar_touched
        stats.elapsed_s += dt
        _maybe_log_stats(self)
        return result

    _wrapped_add_request.__dict__[_PATCH_FLAG] = True
    Scheduler.add_request = _wrapped_add_request  # type: ignore[method-assign]
    logger.info("TPU arrival-touch enabled (VLLM_TPU_ARRIVAL_TOUCH=1)")
