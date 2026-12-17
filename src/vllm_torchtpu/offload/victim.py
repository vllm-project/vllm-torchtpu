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
"""Victim host-tier policy: store a cached block to the host tier when HBM evicts it for
reuse.

``VLLM_TPU_OFFLOAD_TIER_POLICY`` selects the policy of the store-backed offload
connector:

* ``write_through`` (default): every computed block is stored as it is computed. The
  host tier then holds a copy of the most recent blocks, mostly the same set HBM holds
  (inclusive), so it adds little effective capacity over HBM.
* ``victim``: nothing is stored on compute. A cached block is stored when
  ``BlockPool.get_new_blocks`` evicts it to hand its ID to a new owner, so the host
  tier holds what HBM no longer holds (exclusive on the store side; a host hit keeps
  its host copy, "keep-on-load").

Mechanism (engine-core process only; the scheduler and the block pool live there):

* ``patch_block_pool_victims`` (registered in ``patch_registry.PATCHES`` at
  ``_ENGINE``) wraps two ``BlockPool`` methods and three ``FreeKVCacheBlockQueue``
  methods at class level. They are inert unless a ``VictimTap`` is active.
  - ``get_new_blocks`` marks the allocation window, and ``_maybe_evict_cached_block``
    records a hashed block evicted *inside* that window. Other evictions (superseded
    checkpoints, failed-load invalidation via ``evict_blocks``, transient Mamba
    checkpoints) call ``_maybe_evict_cached_block`` outside an allocation and reach
    the free-queue head hashless.
  - ``FreeKVCacheBlockQueue.append`` / ``append_n`` / ``prepend_n`` stamp the
    scheduler step at which a block entered the free queue, i.e. its reference count
    reached 0, whichever free path put it there (``_patch_free_queue_stamps``).
* The scheduler connector (``TPURaidenOffloadingScheduler``) takes the recorded victims
  in its ``build_connector_meta``, keeps those whose stamp is at least ``min_age``
  steps old (young-block guard: a block freed recently may still be written by a batch
  in flight), stores them, and drains the store synchronously before the step's
  metadata ships, i.e. before the new owner's forward pass can write the block
  (``select_victims``).
* ``VLLM_TPU_OFFLOAD_YOUNG_GUARD`` picks what ``min_age`` counts. ``passes``
  (default): connector passes built since the free, ``pipeline_parallel_size + 2``
  of them. ``written``: passes whose model output the engine has taken
  (``Scheduler.update_from_output``, ``patch_scheduler_outputs``); a block is old
  once the pass it was freed in (or the next one, for a free between passes) is
  among them. The last pipeline stage replies with a pass's tokens only after the
  copy gate (``AsyncTPUCopyState.copy_ready_event``, re-armed behind the drafter),
  the gate a register-ahead Stage-3 consumer's pull waits on; the gate's event
  covers every write the stage dispatched before it, and each earlier stage hands
  a pass on only after its own fence (``pp_ring.end_forward``). So the output of
  pass N follows every stage's writes of passes up to N, at any number of passes
  in flight and whether or not a pass carries tokens. A young block is skipped,
  never waited on.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

POLICY_ENV = "VLLM_TPU_OFFLOAD_TIER_POLICY"
POLICIES = ("write_through", "victim")


def host_tier_policy() -> str:
    """The configured host-tier policy; refuses unknown values."""
    from vllm_torchtpu import envs as tpu_envs

    return str(tpu_envs.VLLM_TPU_OFFLOAD_TIER_POLICY).lower()


@dataclass(frozen=True)
class Victim:
    """A hashed block evicted for reuse: its ID (the store's source), primary hash,
    when it was freed."""

    block_id: int
    block_hash: Any  # vllm BlockHashWithGroupId
    freed_step: int | None
    extra_hashes: int = 0


@dataclass
class VictimTap:
    """Collects victims and free stamps between two ``build_connector_meta`` calls."""

    step: int = 0
    freed_at: dict[int, int] = field(default_factory=dict)
    pending: list[Victim] = field(default_factory=list)
    # Written guard only: passes whose model output the engine has taken (every
    # pass below ``done``), and the passes built and not yet taken, oldest first,
    # as (scheduler output, pass).
    done: int = 0
    outstanding: deque = field(default_factory=deque)

    def tag(self, scheduler_output) -> None:
        """Records ``scheduler_output`` as the scheduler output of pass ``step``."""
        self.outstanding.append((scheduler_output, self.step))

    def on_output(self, scheduler_output) -> None:
        """Marks the pass of ``scheduler_output`` and every earlier one done: the
        engine took its model output. An output this tap did not tag changes
        nothing."""
        for i, (tagged, n) in enumerate(self.outstanding):
            if tagged is scheduler_output:
                for _ in range(i + 1):
                    self.outstanding.popleft()
                self.done = max(self.done, n + 1)
                return

    def on_freed(self, block_ids) -> None:
        for block_id in block_ids:
            self.freed_at[block_id] = self.step

    def on_evict(self, pool, block) -> None:
        extra = len(pool.cached_block_hashes_by_block.get(block.block_id, ()))
        self.pending.append(
            Victim(
                block.block_id,
                block.block_hash,
                self.freed_at.pop(block.block_id, None),
                extra,
            )
        )

    def take(self) -> list[Victim]:
        out, self.pending = self.pending, []
        return out

    def advance(self) -> None:
        self.step += 1


_TAP: VictimTap | None = None
_IN_ALLOC = 0


def activate(tap: VictimTap) -> None:
    global _TAP
    if _TAP is not None and _TAP is not tap:
        raise RuntimeError("a victim tap is already active in this process")
    _TAP = tap


def deactivate(tap: VictimTap | None = None) -> None:
    global _TAP
    if tap is None or _TAP is tap:
        _TAP = None


def active_tap() -> VictimTap | None:
    return _TAP


def patch_block_pool_victims() -> None:
    """Install the (inert unless a tap is active) BlockPool hooks. Idempotent.

    Registered in ``patch_registry.PATCHES`` at ``_ENGINE``. Free steps are
    stamped on ``FreeKVCacheBlockQueue`` (``_patch_free_queue_stamps``), where
    every free path ends, so any later replacement of ``BlockPool.free_blocks``
    cannot drop them.
    """
    from vllm.v1.core.block_pool import BlockPool

    if BlockPool.__dict__.get("_tpu_victim_patch", False):
        return
    orig_get = BlockPool.get_new_blocks
    orig_evict = BlockPool._maybe_evict_cached_block

    def get_new_blocks(self, num_blocks):
        global _IN_ALLOC
        if _TAP is None:
            return orig_get(self, num_blocks)
        _IN_ALLOC += 1
        try:
            return orig_get(self, num_blocks)
        finally:
            _IN_ALLOC -= 1

    def _maybe_evict_cached_block(self, block):
        if _TAP is not None and _IN_ALLOC and block.block_hash is not None:
            _TAP.on_evict(self, block)
        return orig_evict(self, block)

    BlockPool.get_new_blocks = get_new_blocks
    BlockPool._maybe_evict_cached_block = _maybe_evict_cached_block
    BlockPool._tpu_victim_patch = True
    _patch_free_queue_stamps()


def _patch_free_queue_stamps() -> None:
    """Stamp a block's free step where every free path ends: entering the free queue.

    Every free path puts released blocks onto ``FreeKVCacheBlockQueue``, so
    stamping here survives any replacement of ``BlockPool.free_blocks``.
    Idempotent; inert unless a tap is active.
    """
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    if FreeKVCacheBlockQueue.__dict__.get("_tpu_victim_stamp", False):
        return
    for name in ("append", "append_n", "prepend_n"):
        orig = FreeKVCacheBlockQueue.__dict__.get(name)
        if orig is None:
            raise RuntimeError(
                f"FreeKVCacheBlockQueue.{name} not found; cannot install "
                "victim free-queue stamp"
            )

        def wrapped(self, arg, _orig=orig, _many=name != "append"):
            out = _orig(self, arg)
            if _TAP is not None:
                _TAP.on_freed(
                    b.block_id for b in (arg if _many else (arg,)) if not b.is_null
                )
            return out

        setattr(FreeKVCacheBlockQueue, name, wrapped)
    FreeKVCacheBlockQueue._tpu_victim_stamp = True


def patch_scheduler_outputs() -> None:
    """Tells the active tap each time the engine takes a pass's model output
    (written guard). The engine calls ``Scheduler.update_from_output`` once per
    scheduled pass, in pass order, with the pass's own scheduler output, after
    every worker's reply for it. Idempotent; inert unless a tap is active."""
    from vllm.v1.core.sched.scheduler import Scheduler

    if Scheduler.__dict__.get("_tpu_victim_output_patch", False):
        return
    orig = Scheduler.update_from_output

    def update_from_output(self, scheduler_output, *args, **kwargs):
        if _TAP is not None:
            _TAP.on_output(scheduler_output)
        return orig(self, scheduler_output, *args, **kwargs)

    Scheduler.update_from_output = update_from_output
    Scheduler._tpu_victim_output_patch = True


def select_victims(
    victims: list[Victim], step: int, min_age: int, offload_groups: set[int]
) -> tuple[list[tuple[Any, int]], Counter]:
    """(offload key, device block id) for each victim worth storing, and counts of the
    rest.

    if Scheduler.__dict__.get("_tpu_victim_output_patch", False):
        return
    orig = Scheduler.update_from_output

    def update_from_output(self, scheduler_output, *args, **kwargs):
        if _TAP is not None:
            _TAP.on_output(scheduler_output)
        return orig(self, scheduler_output, *args, **kwargs)

    Scheduler.update_from_output = update_from_output
    Scheduler._tpu_victim_output_patch = True


def select_victims(
    victims: list[Victim],
    step: int,
    min_age: int,
    offload_groups: set[int],
    skip: Callable[[Any], bool] | None = None,
) -> tuple[list[tuple[Any, int]], Counter]:
    """Return ``(offload key, device block id)`` victims to store and skip counts.

    Args:
        victims: Evicted blocks captured since the previous connector pass.
        step: Reference pass count the free stamp ages against.
        min_age: Minimum age (in passes) required before storing a victim.
        offload_groups: KV cache group IDs managed by the offload connector.
        skip: Optional predicate on each victim's primary ``BlockHashWithGroupId``
            (``VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED``) that drops superseded
            checkpoints before the young-block guard and increments
            ``victim_superseded``.

    Returns:
        A pair ``(keep, counts)`` of deduplicated ``(offload_key, block_id)``
        entries to admit and cumulative telemetry counters.
    """
    from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id
    from vllm.v1.kv_offload.base import make_offload_key

    keep: list[tuple[Any, int]] = []
    seen: set[Any] = set()
    counts: Counter = Counter()
    for v in victims:
        counts["victim_seen"] += 1
        counts["victim_extra_hashes"] += v.extra_hashes
        group = get_group_id(v.block_hash)
        if group not in offload_groups:
            counts["victim_not_offloaded"] += 1
            continue
        if skip is not None and skip(v.block_hash):
            counts["victim_superseded"] += 1
            continue
        if v.freed_step is None:
            counts["victim_unstamped"] += 1
            continue
        if step - v.freed_step < min_age:
            counts["victim_young"] += 1
            continue
        key = make_offload_key(get_block_hash(v.block_hash), group)
        if key in seen:
            counts["victim_duplicate"] += 1
            continue
        seen.add(key)
        keep.append((key, v.block_id))
    return keep, counts
