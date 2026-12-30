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
"""A remote-KV request's blocks published to the prefix cache after the step
that first schedules it is sent.

When a request's remote KV load completes, vLLM's scheduler caches its
blocks (`Scheduler._update_waiting_for_remote_kv`, then `allocate_slots` for
its first step): it records the hash of every full block of every KV cache
group in the block pool, ~4k entries for a 131k-token DeepSeek-V4.1 request,
on the engine loop between taking a step's output and sending the next step,
which every data-parallel rank's workers wait for.

No lookup can use those entries before the step is sent: a block hashed
during a step counts as a miss until `KVCacheManager.new_step_starts`
(`vllm_torchtpu._patch_vllm_same_step_prefix_hits`), which the next
`schedule()` calls, or an admission in the wait before it
(`core/admit_off.py`). So `install` wraps the
KV cache coordinator's `cache_blocks`; once an executor calls `enable`, the
calls made for a request whose load just completed are kept, in order, and
run as they were made when the executor calls `flush` right after it sends
the step (a request freed by then is skipped: it holds no blocks), while the
engine core waits for the workers' output. The next
`schedule()` flushes first, before its `new_step_starts`, if no send did.
The pool ends in the same state; only when its hashes are recorded moves.
A coordinator with a prefix-cached group that can free blocks before the
flush (sliding window without bounded replay, chunked local) does not defer.
"""

from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_enabled = False
# Requests whose load completed in the current schedule(), by id.
_loaded: dict[str, Any] = {}
# (coordinator, request, num_computed_tokens) cache_blocks calls kept, in order.
_kept: list[tuple[Any, Any, int]] = []
_original_cache_blocks: Any = None
# id(coordinator) -> whether it may defer (`_defers`).
_verdicts: dict[int, bool] = {}


def install() -> None:
    """Wrap the scheduler and the coordinator; inert until `enable`."""
    global _original_cache_blocks
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler.schedule, "_tpu_loaded_block_caching", False):
        return
    _original_cache_blocks = KVCacheCoordinator.cache_blocks
    original_update = Scheduler._update_waiting_for_remote_kv
    original_schedule = Scheduler.schedule

    def cache_blocks(self, request, num_computed_tokens: int) -> None:
        if _enabled and request.request_id in _loaded and _defers(self):
            _kept.append((self, request, num_computed_tokens))
            return
        _original_cache_blocks(self, request, num_computed_tokens)

    def _update_waiting_for_remote_kv(self, request) -> None:
        # A failed load keeps vLLM's path: it may free the request's blocks.
        # Only schedule()'s `finally` below clears `_loaded`: this runs inside it.
        if _enabled and request.request_id not in self.failed_recving_kv_req_ids:
            _loaded[request.request_id] = request
        original_update(self, request)

    def schedule(self, *args, **kwargs):
        flush()
        try:
            return original_schedule(self, *args, **kwargs)
        finally:
            # allocate_slots for the loaded requests' first step ran inside.
            _loaded.clear()

    for wrapper in (cache_blocks, _update_waiting_for_remote_kv, schedule):
        wrapper._tpu_loaded_block_caching = True  # type: ignore[attr-defined]
    KVCacheCoordinator.cache_blocks = cache_blocks  # type: ignore[method-assign]
    Scheduler._update_waiting_for_remote_kv = _update_waiting_for_remote_kv  # type: ignore[method-assign]
    Scheduler.schedule = schedule  # type: ignore[method-assign]


def _defers(coordinator: Any) -> bool:
    """Whether no group that caches can free a block before the flush.

    The first step's `allocate_slots` drops the blocks a sliding-window,
    chunked-local or similar group no longer attends to; one dropped before
    its hash is recorded would never enter the prefix cache. Only groups
    whose manager frees blocks as full attention does (never) may defer.
    """
    verdict = _verdicts.get(id(coordinator))
    if verdict is None:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        frees = [
            type(manager).__name__
            for manager in coordinator.single_type_managers
            if manager.enable_caching
            and manager.kv_cache_spec.prefix_cacheable
            and not (
                isinstance(manager, FullAttentionManager)
                and type(manager).remove_skipped_blocks
                is FullAttentionManager.remove_skipped_blocks
                and type(manager).get_num_skipped_tokens
                is FullAttentionManager.get_num_skipped_tokens
            )
        ]
        verdict = not frees
        _verdicts[id(coordinator)] = verdict
        if frees:
            logger.warning(
                "VLLM_TPU_CACHE_LOADED_BLOCKS_AFTER_SEND does not defer: "
                "prefix-cached groups of %s may free blocks before the flush",
                ", ".join(sorted(set(frees))),
            )
    return verdict


def enable() -> None:
    """Start keeping loaded requests' caching; the caller must `flush`."""
    global _enabled
    _enabled = True
    logger.info(
        "Remote-KV requests' blocks are cached after the step that first "
        "schedules them is sent."
    )


def flush() -> None:
    """Run the kept cache_blocks calls; call once a step has been sent."""
    kept = list(_kept)
    _kept.clear()
    for coordinator, request, num_computed_tokens in kept:
        # A request freed since keeps no blocks to cache.
        if not request.is_finished():
            _original_cache_blocks(coordinator, request, num_computed_tokens)
