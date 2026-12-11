# SPDX-License-Identifier: Apache-2.0
"""Lifetime of Mamba "align" prefix-cache checkpoints (engine core).

A hybrid prefix hit needs both the attention KV of the prefix and a Mamba
(GDN, short-conv) state block saved exactly at the hit boundary. The pinned
vLLM release manages the two very differently, and three things follow:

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
3. With ``prefix_cache_retention_interval=0``, no state reached during
   decode is ever hashed. The next turn of a conversation, whose prompt
   starts with this request's prompt and output, can only resume at this
   request's prompt end and recomputes the whole output.

This patch:

- Pins every checkpoint a request publishes until the request is freed,
  instead of releasing it when the state column moves on.
- Frees a request's blocks position by position across groups, tail first,
  with the Mamba state blocks after all attention blocks and the pinned
  checkpoints last. A session is then evicted from its useless tail
  (output KV past the last checkpoint) toward its head, and a checkpoint
  never leaves before the KV it needs.
- Without speculative decoding, also publishes the latest block boundary
  reached during decode (the newest one only: publishing it drops the
  previous decode checkpoint of the same request, hash and block). A
  decode step processes exactly one token, so the state block of column
  ``i`` holds the state after exactly ``(i + 1) * block_size`` tokens once
  the request has moved to column ``i + 1``: the step that processed token
  ``(i + 1) * block_size - 1`` was the last to write it. With MTP the last
  write into a column is the first position of a verify window, not the
  column's last token, so no exact decode-boundary state exists and decode
  checkpoints stay off.

``VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1`` extends the pin to every hashed state
block leaving a request's table, the checkpoint it resumed from included, and
frees the pinned blocks older boundary first. Without it the resumed checkpoint
goes to the free queue as soon as the state column passes it (on a producer at
the latest when the request finishes, ``Scheduler._connector_finished``), ahead
of the KV it serves; a turn that ends in the previous turn's block publishes no
checkpoint of its own, so that early one is the chain's only checkpoint.

``VLLM_TPU_OFFLOAD_SKIP_SUPERSEDED_CHECKPOINTS=1`` (with the pin) records, at a
request's free, the checkpoints it resumed from and passed with a newer one of its
own as superseded (``is_superseded``): the next turn of the conversation resumes
from the newer one, so the victim host tier does not spend a checkpoint entry on
them. A checkpoint the request published below its own newest is a shared-prefix
junction: it is remembered and never marked. A resumed checkpoint the request did
not pass is unmarked.

``VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST=1`` (with the pin and the superseded marks)
also puts a superseded checkpoint at the evict-first end of the free queue when its
last holder frees it, instead of beside the request's newest checkpoint at the most
recently used end: allocations take it before any other cached block, and the victim
tier does not store it, so its IDs go back to the cache within a few allocations. It
keeps its hash until then, so a request that still resumes from it in that window
hits. The free queue's ``append`` / ``append_n`` (every free path ends there, the
LIFO free patch's included) move the block after the append.

``VLLM_TPU_MAMBA_CHECKPOINT_RETENTION=0`` disables the whole patch;
``VLLM_TPU_MAMBA_DECODE_CHECKPOINT=0`` disables only the decode checkpoints.
"""

from collections import OrderedDict
from collections.abc import Sequence
from functools import wraps

from vllm.logger import init_logger

from vllm_torchtpu import envs

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_mamba_checkpoint_retention_patch"
# VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT, read when the patch is installed.
_pin_hit_checkpoint = False
# VLLM_TPU_OFFLOAD_SKIP_SUPERSEDED_CHECKPOINTS: state block hashes (with group id)
# marked superseded, and junction checkpoint hashes, oldest first, each capped.
_skip_superseded = False
_superseded: "OrderedDict[object, None]" = OrderedDict()
_junctions: "OrderedDict[object, None]" = OrderedDict()
_MARK_CAP = 1 << 20
# VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST: blocks moved to the evict-first end.
superseded_fronted = 0


def _remember(marks: OrderedDict, block_hash) -> None:
    marks[block_hash] = None
    marks.move_to_end(block_hash)
    while len(marks) > _MARK_CAP:
        marks.popitem(last=False)


def is_superseded(block_hash) -> bool:
    """Whether a state block with this hash (with group id) was passed by a newer
    checkpoint of the request that resumed from it."""
    return block_hash in _superseded


def take_superseded(block_hash) -> bool:
    """``is_superseded``, forgetting the mark: the caller stores nothing for the
    evicted block, whose hash leaves HBM with it."""
    return _superseded.pop(block_hash, False) is None


def _mark_superseded(taken: list, own: dict) -> None:
    """Marks a freed request's resumed checkpoints that its own newest passed."""
    def boundary(b):
        return b.block_hash_num_tokens or 0

    mine = [b for b in taken if b.block_hash is not None and own.get(b.block_id, (None,))[0] is b]
    newest = max((boundary(b) for b in mine), default=0)
    for b in mine:
        if boundary(b) < newest:
            _remember(_junctions, b.block_hash)
        else:
            _superseded.pop(b.block_hash, None)
    for b in taken:
        if b.block_hash is None or any(b is m for m in mine):
            continue
        if boundary(b) < newest and b.block_hash not in _junctions:
            _remember(_superseded, b.block_hash)
        elif boundary(b) >= newest:
            _superseded.pop(b.block_hash, None)


def front_superseded(queue, blocks) -> int:
    """Moves the superseded checkpoints among ``blocks`` that ``queue`` now holds (reference count 0,
    hash kept) to its evict-first end; returns how many moved."""
    global superseded_fronted
    if not _superseded:
        return 0
    front = [
        b
        for b in blocks
        if b.ref_cnt == 0 and not b.is_null and b.block_hash is not None and b.block_hash in _superseded
    ]
    if not front:
        return 0
    from vllm_torchtpu.offload import load_fence

    # Blocks already in the queue move within it: they keep their free stamps.
    with load_fence.requeue():
        for b in front:
            queue.remove(b)
        queue.prepend_n(front)
    superseded_fronted += len(front)
    return len(front)


def _patch_superseded_evict_first() -> None:
    """Wraps FreeKVCacheBlockQueue.append and append_n (VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST). Idempotent."""
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    if FreeKVCacheBlockQueue.__dict__.get("_q38_superseded_front", False):
        return
    orig_append = FreeKVCacheBlockQueue.append
    orig_append_n = FreeKVCacheBlockQueue.append_n

    def append(self, block):
        out = orig_append(self, block)
        front_superseded(self, (block,))
        return out

    def append_n(self, blocks):
        out = orig_append_n(self, blocks)
        front_superseded(self, blocks)
        return out

    FreeKVCacheBlockQueue.append = append
    FreeKVCacheBlockQueue.append_n = append_n
    FreeKVCacheBlockQueue._q38_superseded_front = True


def _own(manager) -> dict[str, dict[int, tuple[object, bool]]]:
    """Checkpoints a request published itself: block id -> (block, decode)."""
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
        if block.block_hash is not None and (
            _pin_hit_checkpoint or (entry is not None and entry[0] is block)
        ):
            _pinned(manager).setdefault(request_id, []).append(block)
        else:
            freed.append(block)
    if freed:
        manager.block_pool.free_blocks(freed)


def _take_pinned(manager, request_id: str) -> list:
    _own(manager).pop(request_id, None)
    return _pinned(manager).pop(request_id, [])


def _drop_superseded(manager, request_id: str, keep: list) -> None:
    """Retire this request's older decode checkpoints: hash and block."""
    own = _own(manager).get(request_id)
    if not own:
        return
    pinned = _pinned(manager).get(request_id, [])
    for block_id, (block, decode) in list(own.items()):
        if not decode or any(block is k for k in keep):
            continue
        del own[block_id]
        manager.block_pool._maybe_evict_cached_block(block)
        if any(block is p for p in pinned):
            pinned[:] = [p for p in pinned if p is not block]
            # Hashless now, so it goes to the reuse-first end of the queue.
            manager.block_pool.free_blocks([block])
        # A block still in the table is freed with it, hashless.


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
    if not envs.VLLM_TPU_MAMBA_CHECKPOINT_RETENTION:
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
    _skip_superseded = bool(envs.VLLM_TPU_OFFLOAD_SKIP_SUPERSEDED_CHECKPOINTS)
    evict_first = bool(envs.VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST)
    if evict_first and not (_pin_hit_checkpoint and _skip_superseded):
        raise ValueError(
            "VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST=1 needs VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1 and "
            "VLLM_TPU_OFFLOAD_SKIP_SUPERSEDED_CHECKPOINTS=1 (they mark the superseded checkpoints)"
        )
    if evict_first:
        _patch_superseded_evict_first()

    original_cache_blocks = MambaManager.cache_blocks
    original_remove_range = MambaManager._remove_blocks_in_range
    original_remove_skipped = MambaManager.remove_skipped_blocks
    original_pop = MambaManager.pop_blocks_for_free
    original_free = KVCacheCoordinator.free
    original_coordinator_pop = KVCacheCoordinator.pop_blocks_for_free
    decode_checkpoints = envs.VLLM_TPU_MAMBA_DECODE_CHECKPOINT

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
        decode_boundary = None
        if (
            decode_checkpoints
            and self.num_speculative_blocks == 0
            # Dense retention (None) already caches every boundary.
            and retention_interval is not None
            # Decode only: one token per step, so the column the state just
            # left was last written by the step ending on its last token.
            and request.num_computed_tokens >= request.num_prompt_tokens
        ):
            boundary = num_tokens // self.block_size * self.block_size
            if boundary >= request.num_prompt_tokens and boundary > 0:
                decode_boundary = boundary
                replay_boundaries = (*replay_boundaries, boundary)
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
        published_decode = []
        for idx in range(before, min(after, len(blocks))):
            block = blocks[idx]
            if block.is_null or block.block_hash is None:
                continue
            decode = (
                decode_boundary is not None
                and (idx + 1) * self.block_size == decode_boundary
            )
            own[block.block_id] = (block, decode)
            if decode:
                published_decode.append(block)
        checkpoint = self._checkpoints.get(request_id)
        if checkpoint is not None and 0 <= checkpoint[1] < len(blocks):
            block = blocks[checkpoint[1]]
            if not block.is_null and block.block_hash is not None:
                own.setdefault(block.block_id, (block, False))
        if published_decode:
            _drop_superseded(self, request_id, published_decode)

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
        "freed after their KV (decode checkpoints: %s; resumed checkpoints: %s).",
        "on (no spec decode)" if decode_checkpoints else "off",
        (
            "pinned, superseded ones kept out of the host tier"
            + (" and evicted first" if evict_first else "")
            if _pin_hit_checkpoint and _skip_superseded
            else "pinned"
        )
        if _pin_hit_checkpoint
        else "freed when passed",
    )
