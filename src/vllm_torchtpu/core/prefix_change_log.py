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
"""Prefix-cache epoch and change log for PrefixAwareScheduler's memo.

Two patch-registry wrapper layers on top of the same-step prefix-hit patch
(``install_epoch``, then ``install``). They act only on a block pool that
``enable_epoch`` and ``enable`` opted in: its epoch then moves on every
prefix-cache mutation, and every event that can change a
``BlockPool.get_cached_block`` answer appends ``(epoch, block hash)`` to its
log. Kept out of ``vllm_torchtpu/__init__.py``, whose code hash Dynamo
traces.
"""

import functools
from bisect import bisect_right
from operator import itemgetter
from typing import Literal

from vllm.v1.core.kv_cache_utils import get_block_hash

LOG = "_tpu_prefix_change_log"
BASE = "_tpu_prefix_change_log_base"
EPOCH = "_tpu_prefix_cache_epoch"
UNWRITTEN = "_tpu_unwritten_block_ids"
_MARK = "_tpu_prefix_change_log_patch"
_EPOCH_MARK = "_tpu_prefix_cache_epoch_patch"


def _log_block_keys(pool, log, epoch, block, extra_key=None) -> None:
    if extra_key is not None:
        log.append((epoch, get_block_hash(extra_key)))
    key = block.block_hash
    if key is not None and key is not extra_key:
        log.append((epoch, get_block_hash(key)))
    for key in pool.cached_block_hashes_by_block.get(block.block_id, ()):
        if key is not extra_key:
            log.append((epoch, get_block_hash(key)))


def log_unwritten_clear(pool) -> None:
    """Log keys whose answer flips when the unwritten set is cleared at
    ``KVCacheManager.new_step_starts`` (where the epoch moves by exactly one)."""
    d = pool.__dict__
    log = d.get(LOG)
    unwritten = d.get(UNWRITTEN)
    if log is None or not unwritten:
        return
    epoch = d.get(EPOCH, 0) + 1
    blocks = pool.blocks
    for block_id in unwritten:
        _log_block_keys(pool, log, epoch, blocks[block_id])


def _bump_epoch(d) -> None:
    """Moves the epoch of a pool that counts mutations (see ``enable_epoch``)."""
    if EPOCH in d:
        d[EPOCH] += 1


def install_epoch() -> Literal[False] | None:
    """Wraps BlockPool/KVCacheManager to move the epoch of opted-in pools on
    every prefix-cache mutation. Returns False until the same-step patch, which
    it must wrap, is in place.
    """
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(BlockPool._remove_cached_block_hashes, _EPOCH_MARK, False):
        return None
    if not getattr(
        BlockPool.get_cached_block, "_tpu_same_step_prefix_hit_patch", False
    ):
        return False

    original_insert_block_hash = BlockPool._insert_block_hash
    original_remove_cached_block_hashes = BlockPool._remove_cached_block_hashes
    original_reset_prefix_cache = BlockPool.reset_prefix_cache
    original_new_step_starts = KVCacheManager.new_step_starts

    @functools.wraps(original_insert_block_hash)
    def _insert_block_hash(self, block_hash_with_group_id, block, num_tokens):
        original_insert_block_hash(self, block_hash_with_group_id, block, num_tokens)
        _bump_epoch(self.__dict__)

    @functools.wraps(original_remove_cached_block_hashes)
    def _remove_cached_block_hashes(self, *args, **kwargs):
        evicted_hashes = original_remove_cached_block_hashes(self, *args, **kwargs)
        if evicted_hashes:
            _bump_epoch(self.__dict__)
        return evicted_hashes

    @functools.wraps(original_reset_prefix_cache)
    def reset_prefix_cache(self):
        res = original_reset_prefix_cache(self)
        _bump_epoch(self.__dict__)
        return res

    # The same-step patch clears the unwritten set in new_step_starts; the
    # epoch moves first, so a lookup made before the clear is not reused.
    @functools.wraps(original_new_step_starts)
    def new_step_starts(self, *args, **kwargs):
        d = self.block_pool.__dict__
        if d.get(UNWRITTEN):
            _bump_epoch(d)
        return original_new_step_starts(self, *args, **kwargs)

    for wrapper in (
        _insert_block_hash,
        _remove_cached_block_hashes,
        reset_prefix_cache,
        new_step_starts,
    ):
        setattr(wrapper, _EPOCH_MARK, True)
    BlockPool._insert_block_hash = _insert_block_hash
    BlockPool._remove_cached_block_hashes = _remove_cached_block_hashes
    BlockPool.reset_prefix_cache = reset_prefix_cache
    KVCacheManager.new_step_starts = new_step_starts
    return None


def epoch_installed() -> bool:
    """Whether ``install_epoch`` has run in this process."""
    from vllm.v1.core.block_pool import BlockPool

    return bool(getattr(BlockPool._remove_cached_block_hashes, _EPOCH_MARK, False))


def installed() -> bool:
    """Whether ``install`` has run in this process."""
    from vllm.v1.core.block_pool import BlockPool

    return bool(getattr(BlockPool._insert_block_hash, _MARK, False))


def install() -> Literal[False] | None:
    """Wraps BlockPool/KVCacheManager to keep the change log of opted-in
    pools. Returns False until the same-step patch and ``install_epoch`` are in
    place.
    """
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    if getattr(BlockPool._insert_block_hash, _MARK, False):
        return None
    if not getattr(
        BlockPool.get_cached_block, "_tpu_same_step_prefix_hit_patch", False
    ):
        return False
    for fn in (
        BlockPool._insert_block_hash,
        BlockPool._remove_cached_block_hashes,
        BlockPool.reset_prefix_cache,
        KVCacheManager.new_step_starts,
    ):
        if not getattr(fn, _EPOCH_MARK, False):
            return False

    inner_insert = BlockPool._insert_block_hash
    inner_remove = BlockPool._remove_cached_block_hashes
    inner_reset = BlockPool.reset_prefix_cache
    inner_new_step_starts = KVCacheManager.new_step_starts

    @functools.wraps(inner_insert)
    def _insert_block_hash(self, block_hash_with_group_id, block, num_tokens):
        inner_insert(self, block_hash_with_group_id, block, num_tokens)
        d = self.__dict__
        log = d.get(LOG)
        if log is not None:
            _log_block_keys(self, log, d.get(EPOCH, 0), block, block_hash_with_group_id)

    @functools.wraps(inner_remove)
    def _remove_cached_block_hashes(self, *args, **kwargs):
        evicted = inner_remove(self, *args, **kwargs)
        if evicted:
            d = self.__dict__
            log = d.get(LOG)
            if log is not None:
                epoch = d.get(EPOCH, 0)
                for key in evicted:
                    log.append((epoch, get_block_hash(key)))
        return evicted

    @functools.wraps(inner_reset)
    def reset_prefix_cache(self):
        res = inner_reset(self)
        d = self.__dict__
        log = d.get(LOG)
        if log is not None:
            log.clear()
            d[BASE] = d.get(EPOCH, 0)
        return res

    @functools.wraps(inner_new_step_starts)
    def new_step_starts(self, *args, **kwargs):
        log_unwritten_clear(self.block_pool)
        return inner_new_step_starts(self, *args, **kwargs)

    for wrapper in (
        _insert_block_hash,
        _remove_cached_block_hashes,
        reset_prefix_cache,
        new_step_starts,
    ):
        setattr(wrapper, _MARK, True)
        setattr(wrapper, _EPOCH_MARK, True)
    BlockPool._insert_block_hash = _insert_block_hash
    BlockPool._remove_cached_block_hashes = _remove_cached_block_hashes
    BlockPool.reset_prefix_cache = reset_prefix_cache
    KVCacheManager.new_step_starts = new_step_starts
    return None


def enable_epoch(pool) -> bool:
    """Starts counting prefix-cache mutations on ``pool``; False, leaving it
    alone, when ``install_epoch`` has not run.
    """
    if not epoch_installed():
        return False
    pool.__dict__.setdefault(EPOCH, 0)
    return True


def enable(pool) -> bool:
    """Starts the change log on ``pool``; False, leaving it alone, unless its
    epoch counts and ``install`` has run.
    """
    d = pool.__dict__
    if EPOCH not in d or not installed():
        return False
    d.setdefault(LOG, [])
    d.setdefault(BASE, d[EPOCH])
    return True


def disable(pool) -> None:
    """Drop the change log of ``pool``; the wrappers stop logging there."""
    d = pool.__dict__
    d.pop(LOG, None)
    d.pop(BASE, None)


def trim(pool, cap: int) -> None:
    """Drop the older half of ``pool``'s change log once it holds more than
    ``cap`` entries; the base becomes the epoch of the last dropped entry."""
    d = pool.__dict__
    log = d.get(LOG)
    if log is not None and len(log) > cap:
        cut = len(log) // 2
        d[BASE] = log[cut - 1][0]
        del log[:cut]


def unchanged_since(pool, probes, epoch: int) -> bool:
    """Whether no hash in ``probes`` was logged after ``epoch``. False when
    ``pool`` keeps no change log or its log no longer reaches ``epoch``."""
    d = pool.__dict__
    log = d.get(LOG)
    if log is None or epoch < d.get(BASE, 0):
        return False
    start = bisect_right(log, epoch, key=itemgetter(0))
    return all(log[i][1] not in probes for i in range(start, len(log)))


def record_probes(pool, fn, *args):
    """Runs ``fn(*args)`` and returns ``(result, frozenset of the hashes passed
    to pool.get_cached_block)``.
    """
    inner = pool.get_cached_block
    rec = []

    def get_cached_block(block_hash, kv_cache_group_ids):
        rec.append(block_hash)
        return inner(block_hash, kv_cache_group_ids)

    d = pool.__dict__
    d["get_cached_block"] = get_cached_block
    try:
        result = fn(*args)
    finally:
        d.pop("get_cached_block", None)
    return result, frozenset(rec)
