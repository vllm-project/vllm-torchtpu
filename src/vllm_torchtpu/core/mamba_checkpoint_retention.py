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
"""Lifetime of Mamba "align" prefix-cache checkpoints (engine core).

A hybrid prefix hit needs both the attention KV of the prefix and a Mamba
(GDN, short-conv) state block saved exactly at the hit boundary. The pinned
vLLM release manages the two very differently, and two things follow:

1. A request publishes its prompt checkpoint (the replay boundary) while it
   prefills, and ``MambaManager.remove_skipped_blocks`` frees that block as
   soon as the state column moves past it, i.e. at decode start. The
   checkpoint enters the LRU free queue long before the request's KV does
   (on finish), so under pressure it is evicted first, and all of that
   session's still-resident KV becomes unusable for the next turn.
2. ``KVCacheCoordinator.free`` frees group by group, so whatever group comes
   first (the GDN groups for Qwen4Exp) lands at the evict-first end of the
   queue, and one group's whole range is evicted before any block of the
   next. A hit needs every group, so evicting the first few blocks strands
   the rest.

This patch:

- Pins every checkpoint a request publishes until the request is freed,
  instead of releasing it when the state column moves on.
- Frees a request's blocks position by position across groups, tail first,
  with the Mamba state blocks after all attention blocks and the pinned
  checkpoints last. A session is then evicted from its useless tail
  (output KV past the last checkpoint) toward its head, and a checkpoint
  never leaves before the KV it needs.

``VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1`` extends the pin to every hashed state
block leaving a request's table, the checkpoint it resumed from included, and
frees the pinned blocks older boundary first. Without it the resumed checkpoint
goes to the free queue as soon as the state column passes it (on a producer at
the latest when the request finishes, ``Scheduler._connector_finished``), ahead
of the KV it serves; a turn that ends in the previous turn's block publishes no
checkpoint of its own, so that early one is the chain's only checkpoint.

``VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED=1`` (with the pin) records, at a
request's free, the checkpoints it resumed from and passed with a newer one of
its own as superseded (``is_superseded``): the next turn of the conversation
resumes from the newer one, so the victim host tier does not spend a checkpoint
entry on them. A checkpoint the request published below its own newest is a
shared-prefix junction: it is remembered and never marked. A resumed checkpoint
the request did not pass is unmarked.

Either ``VLLM_TPU_MAMBA_CHECKPOINT_RETENTION=1`` or
``VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1`` enables the patch (both default off).
"""

from collections import OrderedDict
from collections.abc import Sequence
from functools import wraps
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_mamba_checkpoint_retention_patch"
# VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT, read when the patch is installed.
_pin_hit_checkpoint = False
# VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED: state block hashes (with group id)
# marked superseded, and junction checkpoint hashes, oldest first, each capped.
_skip_superseded = False
_superseded: OrderedDict[object, None] = OrderedDict()
_junctions: OrderedDict[object, None] = OrderedDict()
_MARK_CAP = 1 << 20


def _remember(marks: OrderedDict[object, None], block_hash: object) -> None:
    marks[block_hash] = None
    marks.move_to_end(block_hash)
    while len(marks) > _MARK_CAP:
        marks.popitem(last=False)


def is_superseded(block_hash: object) -> bool:
    """Return whether a state block hash was passed by a request's newer checkpoint."""
    return block_hash in _superseded


def take_superseded(block_hash: object) -> bool:
    """Return ``is_superseded(block_hash)`` and consume the mark on eviction."""
    return _superseded.pop(block_hash, False) is None


def _mark_superseded(taken: list[Any], own: dict[int, Any]) -> None:
    """Mark a freed request's resumed checkpoints passed by its own newest one."""

    def boundary(block: Any) -> int:
        return block.block_hash_num_tokens or 0

    mine = [
        block
        for block in taken
        if block.block_hash is not None and own.get(block.block_id) is block
    ]
    mine_ids = {id(block) for block in mine}
    newest = max((boundary(block) for block in mine), default=0)
    for block in mine:
        if boundary(block) < newest:
            _remember(_junctions, block.block_hash)
        else:
            _superseded.pop(block.block_hash, None)
    for block in taken:
        if block.block_hash is None or id(block) in mine_ids:
            continue
        if boundary(block) < newest and block.block_hash not in _junctions:
            _remember(_superseded, block.block_hash)
        elif boundary(block) >= newest:
            _superseded.pop(block.block_hash, None)


def _own(manager) -> dict[str, dict[int, Any]]:
    """Checkpoints a request published itself: block id -> block."""
    return manager.__dict__.setdefault("_tpu_own_checkpoints", {})


def _pinned(manager) -> dict[str, list]:
    """Checkpoints dropped from the block table and still held: the request's
    own, or with VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT every hashed state block."""
    return manager.__dict__.setdefault("_tpu_pinned_checkpoints", {})


def _release(manager, request_id: str, blocks: list) -> None:
    """Free blocks leaving a request's table, keeping its own checkpoints
    (with VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT, every hashed block)."""
    own = _own(manager).get(request_id)
    freed = []
    for block in blocks:
        entry = own.get(block.block_id) if own else None
        if block.block_hash is not None and (_pin_hit_checkpoint or entry is block):
            _pinned(manager).setdefault(request_id, []).append(block)
        else:
            freed.append(block)
    if freed:
        manager.block_pool.free_blocks(freed)


def _take_pinned(manager, request_id: str) -> list:
    _own(manager).pop(request_id, None)
    return _pinned(manager).pop(request_id, [])


def _tail_first(lists: Sequence[list]) -> list:
    """Position-major across groups, highest position first."""
    order = []
    for pos in range(max((len(b) for b in lists), default=0) - 1, -1, -1):
        order.extend(b[pos] for b in lists if pos < len(b))
    return order


def _head_first(lists: Sequence[list]) -> list:
    order = []
    for pos in range(max((len(b) for b in lists), default=0)):
        order.extend(b[pos] for b in lists if pos < len(b))
    return order


def _eviction_order(coordinator, request_id: str) -> list:
    """Pop the request's blocks in eviction order (first = evicted first)."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    attention, state, pinned = [], [], []
    for manager in coordinator.single_type_managers:
        if isinstance(manager, MambaManager):
            own = dict(_own(manager).get(request_id) or {})
            taken = _take_pinned(manager, request_id)
            if _pin_hit_checkpoint and _skip_superseded:
                _mark_superseded(taken, own)
            if _pin_hit_checkpoint:
                # Resumed and published checkpoints together, older boundary
                # first; a block that lost its hash sorts first.
                taken.sort(key=lambda b: b.block_hash_num_tokens or 0)
            pinned.append(taken)
            state.append(manager.pop_blocks_for_free(request_id))
        else:
            attention.append(manager.pop_blocks_for_free(request_id))
    # Pinned checkpoints are in publication order: the newest goes last.
    return _tail_first(attention) + _tail_first(state) + _head_first(pinned)


def _has_align_mamba(coordinator) -> bool:
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    return any(
        isinstance(m, MambaManager) and m.mamba_cache_mode == "align"
        for m in coordinator.single_type_managers
    )


def patch_mamba_checkpoint_retention() -> None:
    if not (
        envs.VLLM_TPU_MAMBA_CHECKPOINT_RETENTION
        or envs.VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT
    ):
        return
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.single_type_kv_cache_manager import (
        MambaManager,
        SingleTypeKVCacheManager,
    )

    if getattr(MambaManager.cache_blocks, _PATCH_FLAG, False):
        return
    global _pin_hit_checkpoint, _skip_superseded
    _pin_hit_checkpoint = envs.VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT
    _skip_superseded = bool(envs.VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED)

    original_cache_blocks = MambaManager.cache_blocks
    original_remove_range = MambaManager._remove_blocks_in_range
    original_remove_skipped = MambaManager.remove_skipped_blocks
    original_pop = MambaManager.pop_blocks_for_free
    original_free = KVCacheCoordinator.free
    original_coordinator_pop = KVCacheCoordinator.pop_blocks_for_free

    @wraps(original_cache_blocks)
    def cache_blocks(
        self,
        request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if self.mamba_cache_mode != "align":
            return original_cache_blocks(
                self,
                request,
                num_tokens,
                retention_interval,
                replay_boundaries=replay_boundaries,
            )
        request_id = request.request_id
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
            if block.is_null or block.block_hash is None:
                continue
            own[block.block_id] = block
        checkpoint = self._checkpoints.get(request_id)
        if checkpoint is not None and 0 <= checkpoint[1] < len(blocks):
            block = blocks[checkpoint[1]]
            if not block.is_null and block.block_hash is not None:
                own.setdefault(block.block_id, block)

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
            _release(self, request_id, removed)
        self._num_retired_blocks[request_id] = last_block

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
        # Upstream: the block written two steps ago seeded the previous one
        # and is no longer the running state.
        last = self.last_state_block_idx.get(request_id)
        if (
            last is not None
            and last < cdiv(processed_computed_tokens, self.block_size) - 1
        ):
            blocks = self.req_to_blocks[request_id]
            if blocks[last] != self._null_block:
                block = blocks[last]
                blocks[last] = self._null_block
                _release(self, request_id, [block])

    @wraps(original_pop)
    def pop_blocks_for_free(self, request_id: str):
        pinned = _take_pinned(self, request_id)
        return original_pop(self, request_id) + pinned

    @wraps(original_free)
    def free(self, request_id: str) -> None:
        if not _has_align_mamba(self):
            return original_free(self, request_id)
        self.block_pool.free_blocks(_eviction_order(self, request_id))

    @wraps(original_coordinator_pop)
    def coordinator_pop_blocks_for_free(self, request_id: str):
        if not _has_align_mamba(self):
            return original_coordinator_pop(self, request_id)
        # Callers free the returned list reversed.
        return _eviction_order(self, request_id)[::-1]

    for fn in (
        cache_blocks,
        _remove_blocks_in_range,
        remove_skipped_blocks,
        pop_blocks_for_free,
        free,
        coordinator_pop_blocks_for_free,
    ):
        setattr(fn, _PATCH_FLAG, True)
    MambaManager.cache_blocks = cache_blocks
    MambaManager._remove_blocks_in_range = _remove_blocks_in_range
    MambaManager.remove_skipped_blocks = remove_skipped_blocks
    MambaManager.pop_blocks_for_free = pop_blocks_for_free
    KVCacheCoordinator.free = free
    KVCacheCoordinator.pop_blocks_for_free = coordinator_pop_blocks_for_free
    logger.info(
        "Applied TPU patch: Mamba align checkpoints pinned until request free, "
        "freed after their KV (resumed checkpoints: %s).",
        (
            "pinned, superseded ones kept out of the host tier"
            if _skip_superseded
            else "pinned"
        )
        if _pin_hit_checkpoint
        else "freed when passed",
    )
