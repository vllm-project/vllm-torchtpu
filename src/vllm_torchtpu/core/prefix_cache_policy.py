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
"""Prefix-cache stale-checkpoint demotion for align-mode Mamba/GDN pools.

Opt-in host-only engine-core patch (``VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT=1``).
Does not alter what any cached block stores or computes; only moves superseded
hit-on Mamba checkpoints from the MRU tail to the evict-first head of the
cached segment in ``FreeKVCacheBlockQueue`` under memory pressure.

When a multi-turn request hits a GDN/Mamba checkpoint published by an earlier
turn and then publishes a newer checkpoint at a higher replay boundary, vLLM's
``MambaManager`` retires the hit-on checkpoint block and returns it to the MRU
tail of ``FreeKVCacheBlockQueue``, where it can outlive newer checkpoints.
Under this flag, any superseded hit-on checkpoint (a hashed block not published
by this request whose ``block_hash_num_tokens`` is strictly below this
request's lowest replay boundary) is instead inserted right after the hashless
head run of the free queue. It remains cached and hittable until evicted, and
if more than ``_MAX_WALK`` hashless blocks sit at the head (no memory pressure)
it keeps stock MRU placement. A hit-on checkpoint at or past the request's own
replay boundary is still the conversation's live checkpoint and keeps stock
placement.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Iterable, Sequence
from functools import wraps
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_DEMOTE_FLAG = "_tpu_prefix_demote_stale_checkpoint"
# Longest hashless run at the queue head walked before deciding the pool is not
# under pressure (falling back to stock MRU placement).
_MAX_WALK = 512
_LOG_EVERY_S = 60.0

STATS: dict[str, Any] = {
    "demoted": 0,
    "demote_calls": 0,
    "kept_live": 0,
    "logged_at": 0.0,
}


def _maybe_log(now: float) -> None:
    if now - STATS["logged_at"] >= _LOG_EVERY_S:
        STATS["logged_at"] = now
        logger.info(
            "prefix cache policy: demoted=%d (calls %d) kept_live=%d",
            STATS["demoted"],
            STATS["demote_calls"],
            STATS["kept_live"],
        )


def _link_after(queue: Any, anchor: Any, block: Any) -> None:
    nxt = anchor.next_free_block
    anchor.next_free_block = block
    block.prev_free_block = anchor
    block.next_free_block = nxt
    nxt.prev_free_block = block
    queue.num_free_blocks += 1


def evict_first_anchor(queue: Any, max_walk: int = _MAX_WALK) -> Any:
    """Return the node after which a cached block is the next cached block evicted.

    Walks past the hashless run at the head of ``queue``. Returns ``None`` if
    more than ``max_walk`` hashless blocks sit at the head (no memory pressure).
    """
    anchor = queue.fake_free_list_head
    node = anchor.next_free_block
    tail = queue.fake_free_list_tail
    walked = 0
    while node is not None and node is not tail and node.block_hash is None:
        anchor = node
        node = node.next_free_block
        walked += 1
        if walked > max_walk:
            return None
    return anchor


def free_evict_first(
    queue: Any, blocks: Iterable[Any], max_walk: int = _MAX_WALK
) -> list[Any]:
    """Decrement ``ref_cnt`` on ``blocks`` and enqueue newly freed cached blocks
    at the evict-first end of the cached segment (after the hashless head).

    Hashless blocks go to the head and every block falls back to stock MRU
    placement when the pool is not under pressure. Returns the blocks placed
    evict-first.
    """
    freed = []
    for block in blocks:
        block.ref_cnt -= 1
        if block.ref_cnt == 0 and not block.is_null:
            freed.append(block)
    demoted = []
    anchor: Any = None
    for block in freed:
        if block.block_hash is None:
            _link_after(queue, queue.fake_free_list_head, block)
            continue
        if anchor is None:
            anchor = evict_first_anchor(queue, max_walk)
            if anchor is None:
                anchor = False  # no pressure: plain MRU placement
        if anchor is False:
            _link_after(queue, queue.fake_free_list_tail.prev_free_block, block)
        else:
            _link_after(queue, anchor, block)
            anchor = block  # preserve input order
            demoted.append(block)
    return demoted


def live_boundary(replay_boundaries: Sequence[int], block_size: int) -> int | None:
    """Lowest block-aligned position at which this request publishes a checkpoint."""
    if not replay_boundaries or block_size <= 0:
        return None
    return min(b // block_size * block_size for b in replay_boundaries)


def split_stale(
    own: dict[int, Any] | None,
    blocks: Sequence[Any],
    pool: Any = None,
    live_from: int | None = None,
) -> tuple[list[Any], list[Any], int]:
    """Split retiring Mamba blocks into ``(keep, stale, live_count)``.

    ``own`` maps ``block_id -> block`` for checkpoints published by this
    request. A hashed non-null block belonging to ``pool`` that this request did
    not publish came from a prefix hit; it is stale only when its covered token
    count (``block_hash_num_tokens``) is strictly below ``live_from``.
    """
    keep, stale, live = [], [], 0
    for block in blocks:
        owned = own.get(block.block_id) if own else None
        is_own = owned is block
        block_pool = getattr(block, "pool", None)
        if isinstance(block_pool, weakref.ReferenceType):
            block_pool = block_pool()
        foreign = pool is not None and block_pool not in (None, pool)
        if (
            not is_own
            and not foreign
            and block.block_hash is not None
            and not block.is_null
        ):
            position = getattr(block, "block_hash_num_tokens", None)
            if live_from is not None and position is not None and position < live_from:
                stale.append(block)
                continue
            live += 1
        keep.append(block)
    return keep, stale, live


def _own(manager: Any) -> dict[str, dict[int, Any]]:
    """Checkpoints published by each request: ``req_id -> {block_id: block}``."""
    return manager.__dict__.setdefault("_tpu_demote_own_checkpoints", {})


def _live_from(manager: Any) -> dict[str, int | None]:
    """Per request: lowest block-aligned replay boundary it publishes."""
    return manager.__dict__.setdefault("_tpu_live_from", {})


def set_hash(block: Any, block_hash: Any, num_tokens: int | None = None) -> None:
    """Assign a hash to a probe ``KVCacheBlock`` across vLLM API variants."""
    setter = getattr(block, "set_block_hash", None)
    if callable(setter):
        if num_tokens is None:
            setter(block_hash)
        else:
            setter(block_hash, num_tokens=num_tokens)
    else:
        block.block_hash = block_hash


def queue_contract_ok() -> bool:
    """Verify ``FreeKVCacheBlockQueue`` linked-list contract before patching."""
    try:
        from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

        free, cached, stale = (KVCacheBlock(block_id=i) for i in (1, 2, 3))
        set_hash(cached, b"cached")
        set_hash(stale, b"stale")
        stale.ref_cnt = 1
        queue = FreeKVCacheBlockQueue([free, cached])
        if free_evict_first(queue, [stale]) != [stale]:
            return False
        order = [queue.popleft() for _ in range(queue.num_free_blocks)]
        return order == [free, stale, cached]
    except Exception:  # noqa: BLE001
        logger.exception("prefix cache policy: free-queue contract check failed")
        return False


def _release_with_demote(manager: Any, request_id: str, blocks: list[Any]) -> None:
    keep, stale, live = split_stale(
        _own(manager).get(request_id),
        blocks,
        manager.block_pool,
        _live_from(manager).get(request_id),
    )
    STATS["kept_live"] += live
    if keep:
        manager.block_pool.free_blocks(keep)
    if stale:
        STATS["demote_calls"] += 1
        STATS["demoted"] += len(
            free_evict_first(manager.block_pool.free_block_queue, stale)
        )
        _maybe_log(time.monotonic())


def patch_demote_stale_checkpoints() -> None:
    """Install the stale-checkpoint demotion patch on ``MambaManager``."""
    if not envs.VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT:
        return
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.single_type_kv_cache_manager import (
        MambaManager,
        SingleTypeKVCacheManager,
    )

    if getattr(MambaManager.cache_blocks, _DEMOTE_FLAG, False):
        return
    if not queue_contract_ok():
        logger.warning(
            "VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT ignored (free-queue contract)."
        )
        return

    original_cache_blocks = MambaManager.cache_blocks
    original_remove_range = MambaManager._remove_blocks_in_range
    original_remove_skipped = MambaManager.remove_skipped_blocks
    original_pop = MambaManager.pop_blocks_for_free

    @wraps(original_cache_blocks)
    def cache_blocks(
        self,
        request: Any,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if getattr(self, "mamba_cache_mode", None) != "align":
            return original_cache_blocks(
                self,
                request,
                num_tokens,
                retention_interval,
                replay_boundaries=replay_boundaries,
            )
        request_id = request.request_id
        _live_from(self)[request_id] = live_boundary(replay_boundaries, self.block_size)
        before = self.num_cached_block.get(request_id, 0)
        original_cache_blocks(
            self,
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )
        after = self.num_cached_block.get(request_id, 0)
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return
        own = _own(self).setdefault(request_id, {})
        for idx in range(before, min(after, len(blocks))):
            block = blocks[idx]
            if not block.is_null and block.block_hash is not None:
                own[block.block_id] = block
        checkpoint = self._checkpoints.get(request_id)
        if checkpoint is not None and 0 <= checkpoint[1] < len(blocks):
            block = blocks[checkpoint[1]]
            if not block.is_null and block.block_hash is not None:
                own.setdefault(block.block_id, block)

    # Mirrors MambaManager._remove_blocks_in_range in
    # vllm.v1.core.single_type_kv_cache_manager (vLLM 0.19.x). Cannot wrap the
    # upstream method because it calls self.block_pool.free_blocks(removed)
    # inline before returning; identical except release goes through
    # _release_with_demote.
    @wraps(original_remove_range)
    def _remove_blocks_in_range(
        self, request_id: str, first_block: int, last_block: int
    ) -> None:
        if self.mamba_cache_mode != "align":
            return original_remove_range(self, request_id, first_block, last_block)
        blocks = self.req_to_blocks.get(request_id, [])
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))
        if first_block >= last_block:
            return
        removed = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i].is_null:
                continue
            removed.append(blocks[i])
            blocks[i] = self._null_block
        if removed:
            _release_with_demote(self, request_id, removed)
        self._num_retired_blocks[request_id] = last_block

    # Mirrors MambaManager.remove_skipped_blocks in
    # vllm.v1.core.single_type_kv_cache_manager (vLLM 0.19.x) for
    # mamba_cache_mode == "align". Cannot wrap the upstream method because it
    # frees blocks[last] inline; identical except release goes through
    # _release_with_demote.
    @wraps(original_remove_skipped)
    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if self.mamba_cache_mode != "align":
            return original_remove_skipped(
                self, request_id, processed_computed_tokens, num_prompt_tokens
            )
        SingleTypeKVCacheManager.remove_skipped_blocks(
            self, request_id, processed_computed_tokens, num_prompt_tokens
        )
        last = self.last_state_block_idx.get(request_id)
        if (
            last is not None
            and last < cdiv(processed_computed_tokens, self.block_size) - 1
        ):
            blocks = self.req_to_blocks[request_id]
            if blocks[last] != self._null_block:
                block = blocks[last]
                blocks[last] = self._null_block
                _release_with_demote(self, request_id, [block])

    @wraps(original_pop)
    def pop_blocks_for_free(self, request_id: str) -> Any:
        _live_from(self).pop(request_id, None)
        _own(self).pop(request_id, None)
        return original_pop(self, request_id)

    for fn in (
        cache_blocks,
        _remove_blocks_in_range,
        remove_skipped_blocks,
        pop_blocks_for_free,
    ):
        setattr(fn, _DEMOTE_FLAG, True)
    MambaManager.cache_blocks = cache_blocks
    MambaManager._remove_blocks_in_range = _remove_blocks_in_range
    MambaManager.remove_skipped_blocks = remove_skipped_blocks
    MambaManager.pop_blocks_for_free = pop_blocks_for_free
    logger.info(
        "Applied TPU patch: stale (hit-on) Mamba checkpoints freed evict-first."
    )
