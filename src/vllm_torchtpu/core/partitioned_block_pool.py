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
"""Request-owned KV blocks: a block pool split into one partition per rank.

Default off. A model that keeps each request's KV on one rank of its TP group
("request DP" attention) asks for ``additional_config["kv_rank_partitions"]
= P``. The engine then sees ``P`` times the per-device block count; block
``b`` lives on rank ``b // blocks_per_rank`` at local page
``b % blocks_per_rank``, and every block of a request comes from one
partition, its owner. The owner is chosen when the request first looks up
or allocates: the partition with the fewest requests (a decode step's rows
per rank, which pad every rank's slots), then the most free blocks, below
the per-rank request cap.

Admission is per partition: while a request allocates, the pool's free count
is its partition's, so vLLM's ``allocate_slots`` refuses a request that does
not fit its owner. Prefix-cache hits count only blocks of the request's
owner (a cached block of another partition is unusable).

``num_gpu_blocks`` need not divide by ``P``: blocks past ``P *
(num_gpu_blocks // P)`` are never handed out (the ranks hold ``num_gpu_blocks
// P`` pages each, `worker.tpu_worker._rank_share`).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

CONFIG_KEY = "kv_rank_partitions"


def max_requests_per_partition(max_num_seqs: int, partitions: int) -> int:
    """The per-rank request cap: an even share of ``max_num_seqs`` plus 2 of
    slack for an uneven mix. The model's per-owner step metadata and the SMEM
    page-table bound use the same cap."""
    return max_num_seqs // partitions + 2


def partitions_from_config(vllm_config) -> int:
    extra = getattr(vllm_config, "additional_config", None) or {}
    return int(extra.get(CONFIG_KEY, 0) or 0)


class _PartitionedQueue:
    """The pool's ``free_block_queue``: one queue per partition; pops and the
    free count follow the pool's current partition, frees go home."""

    def __init__(self, pool: PartitionedBlockPool, queues: list[FreeKVCacheBlockQueue]):
        self._pool = pool
        self.queues = queues

    def _home(self, block: KVCacheBlock) -> FreeKVCacheBlockQueue:
        return self.queues[self._pool.partition_of(block.block_id)]

    def _current(self) -> FreeKVCacheBlockQueue:
        p = self._pool.current
        if p is None:
            raise RuntimeError("partitioned block pool: allocation outside a request")
        return self.queues[p]

    @property
    def num_free_blocks(self) -> int:
        p = self._pool.current
        if p is None:
            return sum(q.num_free_blocks for q in self.queues)
        return self.queues[p].num_free_blocks

    def popleft(self) -> KVCacheBlock:
        return self._current().popleft()

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        return self._current().popleft_n(n)

    def remove(self, block: KVCacheBlock) -> None:
        self._home(block).remove(block)

    def append(self, block: KVCacheBlock) -> None:
        self._home(block).append(block)

    def _by_home(self, blocks: Iterable[KVCacheBlock]) -> dict[int, list[KVCacheBlock]]:
        out: dict[int, list[KVCacheBlock]] = {}
        for b in blocks:
            out.setdefault(self._pool.partition_of(b.block_id), []).append(b)
        return out

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        for p, bs in self._by_home(blocks).items():
            self.queues[p].prepend_n(bs)

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        for p, bs in self._by_home(blocks).items():
            self.queues[p].append_n(bs)

    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        return [b for q in self.queues for b in q.get_all_free_blocks()]


class PartitionedBlockPool(BlockPool):
    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        *args,
        partitions: int,
        max_requests_per_partition: int = 0,
        **kwargs,
    ):
        super().__init__(num_gpu_blocks, enable_caching, hash_block_size, *args, **kwargs)
        self.partitions = partitions
        self.blocks_per_partition = num_gpu_blocks // partitions
        self.max_requests_per_partition = max_requests_per_partition
        n = self.blocks_per_partition
        # Block 0 is the null block (partition 0, popped by the base class).
        queues = [
            FreeKVCacheBlockQueue(
                [b for b in self.blocks[p * n : (p + 1) * n] if not b.is_null]
            )
            for p in range(partitions)
        ]
        self.free_block_queue = _PartitionedQueue(self, queues)  # type: ignore[assignment]
        self.current: int | None = None
        self.owner: dict[str, int] = {}
        self.requests = [0] * partitions
        # Rows a step may give one partition (`take_step_tokens`; 0 = no cap)
        # and the rows a decode request takes (1 + speculative tokens).
        self.step_token_cap = 0
        self.decode_rows = 1
        self._step_tokens = [0] * partitions

    def set_step_token_cap(self, max_num_batched_tokens: int, decode_rows: int) -> None:
        """Cap each partition's rows per step at ``max_num_batched_tokens //
        P``: the runner pads a step to ``P * max(rows per owner)``
        (`sequence_layout._rank_owned_tokens`), which then stays within the
        step budget (and so within the compiled token buckets). A prefill
        chunk on one owner would otherwise pad to ``P`` times its rows."""
        self.step_token_cap = max(0, int(max_num_batched_tokens)) // self.partitions
        self.decode_rows = max(1, int(decode_rows))

    def begin_step(self) -> None:
        self._step_tokens = [0] * self.partitions

    def take_step_tokens(self, request_id: str, num_new_tokens: int) -> int:
        """The rows of ``num_new_tokens`` the request's owner can still take
        this step (`set_step_token_cap`). Decode-sized requests always get
        theirs (a reserve of one decode step per request slot is kept out of
        the prefill share); prefill chunks are cut to what is left, possibly
        0 (the scheduler then skips the request this step)."""
        cap = self.step_token_cap
        if cap <= 0 or num_new_tokens <= 0:
            return num_new_tokens
        p = self.assign(request_id)
        used = self._step_tokens[p]
        if num_new_tokens > self.decode_rows:
            slots = self.max_requests_per_partition or 1
            reserve = min(slots * self.decode_rows, cap // 2)
            num_new_tokens = max(0, min(num_new_tokens, cap - reserve - used))
        self._step_tokens[p] = used + num_new_tokens
        return num_new_tokens

    def partition_of(self, block_id: int) -> int:
        return min(block_id // self.blocks_per_partition, self.partitions - 1)

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        """A hit only on the current owner's blocks (any block outside a
        request)."""
        if self.current is None:
            return super().get_cached_block(block_hash, kv_cache_group_ids)
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        out = []
        for gid in kv_cache_group_ids:
            blocks = self.cached_block_hash_to_block._cache.get(
                make_block_hash_with_group_id(block_hash, gid)
            )
            if blocks is None:
                return None
            cands = blocks.values() if isinstance(blocks, dict) else (blocks,)
            mine = next(
                (b for b in cands if self.partition_of(b.block_id) == self.current), None
            )
            if mine is None:
                return None
            out.append(mine)
        return out

    def assign(self, request_id: str) -> int:
        """The request's owner partition (chosen on first call)."""
        p = self.owner.get(request_id)
        if p is not None:
            return p
        cap = self.max_requests_per_partition or None
        queues = self.free_block_queue.queues

        def key(i: int):
            full = cap is not None and self.requests[i] >= cap
            return (full, self.requests[i], -queues[i].num_free_blocks, i)

        p = min(range(self.partitions), key=key)
        self.owner[request_id] = p
        self.requests[p] += 1
        return p

    def release(self, request_id: str) -> None:
        p = self.owner.pop(request_id, None)
        if p is not None:
            self.requests[p] -= 1

    @contextlib.contextmanager
    def for_request(self, request_id: str) -> Iterator[int]:
        prev = self.current
        self.current = self.assign(request_id)
        try:
            yield self.current
        finally:
            self.current = prev


def pool_of(manager) -> PartitionedBlockPool | None:
    """``manager``'s partitioned block pool, or None."""
    return _pool_of(manager)


def _pool_of(manager) -> PartitionedBlockPool | None:
    pool = getattr(manager, "block_pool", None)
    return pool if isinstance(pool, PartitionedBlockPool) else None


def install(kv_cache_manager, partitions: int, max_requests_per_partition: int = 0) -> None:
    """Swap ``kv_cache_manager``'s block pool for a partitioned one (before
    any allocation) and route its per-request calls through the owner."""
    old = kv_cache_manager.block_pool
    pool = PartitionedBlockPool(
        old.num_gpu_blocks,
        old.enable_caching,
        old.hash_block_size,
        enable_kv_cache_events=old.enable_kv_cache_events,
        metrics_collector=old.metrics_collector,
        partitions=partitions,
        max_requests_per_partition=max_requests_per_partition,
    )
    kv_cache_manager.block_pool = pool
    coordinator = getattr(kv_cache_manager, "coordinator", None)
    if coordinator is not None:
        coordinator.block_pool = pool
        for m in getattr(coordinator, "single_type_managers", ()):
            m.block_pool = pool
            m._null_block = pool.null_block
    allocate, free = kv_cache_manager.allocate_slots, kv_cache_manager.free
    lookups = {
        name: getattr(kv_cache_manager, name)
        for name in ("get_computed_blocks", "get_computed_blocks_for_connector")
        if hasattr(kv_cache_manager, name)
    }

    def _scoped(fn):
        def call(request, *args, **kwargs):
            with pool.for_request(request.request_id):
                return fn(request, *args, **kwargs)

        return call

    for name, fn in lookups.items():
        setattr(kv_cache_manager, name, _scoped(fn))

    def allocate_slots(request, *args, **kwargs):
        with pool.for_request(request.request_id):
            return allocate(request, *args, **kwargs)

    def free_request(request, *args, **kwargs):
        try:
            return free(request, *args, **kwargs)
        finally:
            pool.release(request.request_id)

    kv_cache_manager.allocate_slots = allocate_slots
    kv_cache_manager.free = free_request
