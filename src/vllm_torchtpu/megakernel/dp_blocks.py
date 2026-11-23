# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Per-DP-group KV block regions for the K3 decoder under attention DP.

Under ``attention_dp`` (the decode role's loader config) the decode ranks form
DP groups of ``32 / dp`` ranks, and a request's MLA pages live only on its
group's ranks. Every rank holds a block id's row of its pools, so with one id
space the other groups' copies of a page would sit idle; instead the
scheduler's id space is larger than the pools (``N`` physical blocks):

* ids ``[0, S)``: shared blocks, the same row on every rank (the null block
  and the KDA state blocks, which every rank's importer reads);
* ids ``g N + [S, N)``: MLA pages of DP group ``g`` at physical row
  ``id % N`` on group ``g``'s ranks only.

A request takes its group with its first blocks: of the groups below
``max_num_seqs / dp`` requests, one with the fewest; between equals, the one
holding its longer prefix hit, then the one with more free blocks. A prefix
lookup reads the group the request would take, so a hit only reuses pages of
that group. The KV transfer writes every destination block on every rank, so
while a request's pages load the scheduler also holds the other groups' ids of
the same rows ("twins"); a load takes first the rows whose twins cache no page.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator, Sequence
from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_cache_coordinator, kv_cache_manager
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    make_block_hash_with_group_id,
)

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

SHARED = 0


def physical_block_ids(block_ids, num_physical: int) -> list[int]:
    """The pools' rows of scheduler block ids (``id % num_physical``)."""
    return [int(b) % num_physical for b in block_ids]


def candidate_groups(active: Sequence[int], cap: int) -> list[int]:
    """The DP groups a new request may take: those with the fewest requests
    of the groups below ``cap`` (of every group when none is)."""
    below = [g for g, n in enumerate(active) if n < cap] or list(range(len(active)))
    fewest = min(active[g] for g in below)
    return [g for g in below if active[g] == fewest]


def choose_group(
    candidates: Sequence[int], hits: Sequence[int], free: Sequence[int]
) -> int:
    """Of ``candidates``, the DP group with the longest prefix hit, then the
    most free blocks."""
    return max(candidates, key=lambda g: (hits[g], free[g], -g))


class _RegionQueues:
    """A :class:`GroupedBlockPool`'s free queues as the one queue
    :class:`BlockPool` frees to and allocates from: a block returns to its
    region's queue, and ``popleft_n`` takes ``staged`` blocks, else the head
    of ``region``."""

    def __init__(self, pool: GroupedBlockPool) -> None:
        self._pool = pool
        self.region = SHARED
        self.staged: list[KVCacheBlock] | None = None

    @property
    def num_free_blocks(self) -> int:
        return sum(queue.num_free_blocks for queue in self._pool.queues)

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        if self.staged is not None:
            assert len(self.staged) == n
            for block in self.staged:
                self.remove(block)
            return self.staged
        queue = self._pool.queues[self.region]
        if n > queue.num_free_blocks:
            raise ValueError(f"Cannot get {n} free blocks from region {self.region}")
        return queue.popleft_n(n)

    def remove(self, block: KVCacheBlock) -> None:
        self._pool.queues[self._pool.region_of(block.block_id)].remove(block)

    def _by_region(self, blocks) -> dict[int, list[KVCacheBlock]]:
        regions: dict[int, list[KVCacheBlock]] = {}
        for block in blocks:
            regions.setdefault(self._pool.region_of(block.block_id), []).append(block)
        return regions

    def prepend_n(self, blocks) -> None:
        for region, part in self._by_region(blocks).items():
            self._pool.queues[region].prepend_n(part)

    def append_n(self, blocks) -> None:
        for region, part in self._by_region(blocks).items():
            self._pool.queues[region].append_n(part)


class GroupedBlockPool(BlockPool):
    """A :class:`BlockPool` over ``groups * N`` ids: a shared region and one
    MLA region per DP group (see the module docstring)."""

    def __init__(
        self, num_gpu_blocks: int, *args: Any, groups: int, shared: int, **kwargs: Any
    ) -> None:
        physical = int(num_gpu_blocks)
        if not 1 < shared < physical:
            raise ValueError(
                f"K3 DP blocks: {shared} shared blocks do not fit {physical} blocks"
            )
        super().__init__(groups * physical, *args, **kwargs)
        self.physical, self.shared, self.groups = physical, int(shared), int(groups)
        blocks = self.blocks
        self.queues = [FreeKVCacheBlockQueue(blocks[1:shared])] + [
            FreeKVCacheBlockQueue(blocks[g * physical + shared : (g + 1) * physical])
            for g in range(groups)
        ]
        self._queue = _RegionQueues(self)
        self.free_block_queue = self._queue  # type: ignore[assignment]
        self.num_gpu_blocks = shared + groups * (physical - shared)
        # The KV cache groups holding MLA pages; the DP group whose region
        # lookups read and MLA allocations take (its coordinator sets it
        # around them), and where they collect the twins of paired rows.
        self.mla_group_ids: set[int] = set()
        self.group: int | None = None
        self.twins: list[KVCacheBlock] | None = None

    def region_of(self, block_id: int) -> int:
        if block_id < self.shared:
            return SHARED
        group, row = divmod(block_id, self.physical)
        if row < self.shared:
            raise ValueError(f"K3 DP blocks: id {block_id} is in no region")
        return 1 + group

    def free_in(self, region: int) -> int:
        return self.queues[region].num_free_blocks

    def _group_region(self) -> int:
        if self.group is None:
            raise RuntimeError("K3 DP blocks: MLA pages used outside a DP group")
        return 1 + self.group

    def _twin(self, block: KVCacheBlock, group: int) -> KVCacheBlock:
        return self.blocks[group * self.physical + block.block_id % self.physical]

    def _paired(self, group: int) -> Iterator[tuple[KVCacheBlock, bool]]:
        """Free blocks of ``group``'s region whose rows are free in every
        other group too (paired), in the region's free order, each with
        whether a twin caches a page."""
        blocks = self.blocks
        offsets = [
            (other - group) * self.physical
            for other in range(self.groups)
            if other != group
        ]
        queue = self.queues[1 + group]
        tail = queue.fake_free_list_tail
        block = queue.fake_free_list_head.next_free_block
        while block is not tail:
            following = block.next_free_block
            block_id = block.block_id
            cached = False
            for offset in offsets:
                twin = blocks[block_id + offset]
                if twin.ref_cnt:
                    break
                cached = cached or twin.block_hash is not None
            else:
                yield block, cached
            block = following

    def count_pairs(
        self, group: int, limit: int, hit: Sequence[KVCacheBlock] = ()
    ) -> int:
        """The paired blocks (at most ``limit``) left to a request of
        ``group`` once it holds its prefix ``hit``."""
        taken = {block.block_id for block in hit}
        count = 0
        for block, _ in self._paired(group):
            if count >= limit:
                break
            count += block.block_id not in taken
        return count

    def _pairs_to_load(self, group: int, num_blocks: int) -> list[KVCacheBlock]:
        """Up to ``num_blocks`` paired blocks of ``group`` for a KV load,
        which overwrites their rows in every group: first those whose twins
        cache no page."""
        spare: list[KVCacheBlock] = []
        cached: list[KVCacheBlock] = []
        for block, twin_cached in self._paired(group):
            if not twin_cached:
                spare.append(block)
                if len(spare) == num_blocks:
                    break
            elif len(cached) < num_blocks:
                cached.append(block)
        return (spare + cached)[:num_blocks]

    def _get_new_blocks(
        self, num_blocks: int, region: int, staged: list[KVCacheBlock] | None = None
    ) -> list[KVCacheBlock]:
        """:meth:`get_new_blocks` from ``region``, or of the free ``staged``."""
        queue = self._queue
        queue.region, queue.staged = region, staged
        try:
            return self.get_new_blocks(num_blocks)
        finally:
            queue.region, queue.staged = SHARED, None

    def get_new_group_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """``num_blocks`` new blocks of the current DP group's region; while
        ``twins`` collects, of rows free in every group, the other groups'
        blocks of those rows allocated too."""
        region = self._group_region()
        if self.twins is None:
            return self._get_new_blocks(num_blocks, region)
        chosen = self._pairs_to_load(region - 1, num_blocks)
        if len(chosen) < num_blocks:
            raise ValueError(
                f"Cannot get {num_blocks} paired blocks for DP group {region - 1}"
            )
        twins = [
            self._twin(block, group)
            for block in chosen
            for group in range(self.groups)
            if group != region - 1
        ]
        self.twins.extend(self._get_new_blocks(len(twins), region, twins))
        return self._get_new_blocks(num_blocks, region, chosen)

    def get_cached_block(self, block_hash, kv_cache_group_ids):
        unwritten = self.__dict__.get("_tpu_unwritten_block_ids") or ()
        cache = self.cached_block_hash_to_block._cache
        found = []
        for group_id in kv_cache_group_ids:
            entry = cache.get(make_block_hash_with_group_id(block_hash, group_id))
            if entry is None:
                return None
            candidates = entry.values() if isinstance(entry, dict) else (entry,)
            region = self._group_region() if group_id in self.mla_group_ids else SHARED
            block = next(
                (
                    b
                    for b in candidates
                    if self.region_of(b.block_id) == region
                    and b.block_id not in unwritten
                ),
                None,
            )
            if block is None:
                return None
            found.append(block)
        return found


class _GroupView:
    """The MLA manager's view of the pool: it allocates from the current DP
    group's region."""

    def __init__(self, pool: GroupedBlockPool) -> None:
        self._pool = pool

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)

    # vLLM resets each distinct pool of the managers once.
    def __eq__(self, other: object) -> bool:
        return other is self or other is self._pool

    def __hash__(self) -> int:
        return hash(self._pool)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        return self._pool.get_new_group_blocks(num_blocks)


def _state_blocks_per_request(kv_cache_config: Any) -> int:
    """The most shared blocks a request holds at once: vLLM's ``align`` mode
    keeps at most ``2 + num_speculative_blocks + num_prefill_checkpoint_blocks``
    per KDA (Mamba) group (``MambaSpec.max_memory_usage_bytes``)."""
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

    total = 0
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        if isinstance(spec, MambaSpec):
            total += (
                2 + spec.num_speculative_blocks + spec.num_prefill_checkpoint_blocks
            )
    return total


@contextlib.contextmanager
def _bound(module: Any, name: str, value: Any):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


class AttentionDpKVCacheCoordinator(HybridKVCacheCoordinator):
    """The decode scheduler's KV cache coordinator under attention DP: it
    places each request in a DP group and allocates its MLA pages from that
    group's region of a :class:`GroupedBlockPool` (see the module
    docstring)."""

    def __init__(
        self,
        kv_cache_config: Any,
        *args: Any,
        groups: int,
        max_num_seqs: int,
        shared: int | None = None,
        **kwargs: Any,
    ) -> None:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        if max_num_seqs < groups:
            raise ValueError(
                f"K3 DP blocks: {groups} DP groups need --max-num-seqs >= {groups}, "
                f"got {max_num_seqs}"
            )
        if shared is None:
            shared = _state_blocks_per_request(kv_cache_config) * max_num_seqs + 1
        pool_cls = functools.partial(GroupedBlockPool, groups=groups, shared=shared)
        # vLLM builds the pool by this name; everything it derives from the
        # pool while constructing must see the grouped one.
        with _bound(kv_cache_coordinator, "BlockPool", pool_cls):
            super().__init__(kv_cache_config, *args, **kwargs)
        pool = self.block_pool
        managers = self.single_type_managers
        mla = [i for i, m in enumerate(managers) if isinstance(m, FullAttentionManager)]
        if len(mla) != 1:
            raise RuntimeError(
                f"K3 DP blocks: expected one MLA KV cache group, got {mla}"
            )
        (self._mla,) = mla
        pool.mla_group_ids = {managers[self._mla].kv_cache_group_id}
        managers[self._mla].block_pool = _GroupView(pool)
        self._cap = max_num_seqs // groups
        # Requests holding blocks: their DP groups and each group's count;
        # the twins held while a request's pages load, and the requests
        # whose load vLLM reports done by their first ``cache_blocks``.
        self._group: dict[str, int] = {}
        self._active = [0] * groups
        self._twins: dict[str, list[KVCacheBlock]] = {}
        self._loading: set[str] = set()
        logger.info(
            "K3 DP blocks: %d DP groups over %d physical blocks: %d shared, %d MLA "
            "per group (%d scheduler ids), at most %d requests per group",
            pool.groups,
            pool.physical,
            pool.shared,
            pool.physical - pool.shared,
            pool.num_gpu_blocks,
            self._cap,
        )

    # ------------------------------------------------------------ placement
    def _free(self) -> list[int]:
        pool = self.block_pool
        return [pool.free_in(1 + g) for g in range(pool.groups)]

    def _new_group(self, hit: Sequence[KVCacheBlock]) -> int:
        """A request's DP group before it holds blocks: its prefix hit's,
        else the one its lookup read."""
        pool = self.block_pool
        regions = {pool.region_of(b.block_id) for b in hit if not b.is_null}
        if len(regions) > 1:
            raise RuntimeError(f"K3 DP blocks: a prefix hit spans regions {regions}")
        if regions:
            return regions.pop() - 1
        candidates = candidate_groups(self._active, self._cap)
        return choose_group(candidates, [0] * pool.groups, self._free())

    def _bind(self, request_id: str, hit: Sequence[KVCacheBlock]) -> int:
        group = self._group.get(request_id)
        if group is None:
            group = self._group[request_id] = self._new_group(hit)
            self._active[group] += 1
        return group

    def _release(self, request_id: str) -> list[KVCacheBlock]:
        """Forget ``request_id``'s group; returns its twins (not yet freed)."""
        group = self._group.pop(request_id, None)
        if group is not None:
            self._active[group] -= 1
        self._loading.discard(request_id)
        return self._twins.pop(request_id, [])

    # ------------------------------------------------------------ lookups
    def _lookup_group(self, block_hashes, max_cache_hit_length):
        """The DP group a new request's prefix lookup reads, and that group's
        per-group lookup when candidates were compared."""
        pool = self.block_pool
        candidates = candidate_groups(self._active, self._cap)
        hits = [0] * pool.groups
        found = {}
        if len(candidates) > 1:
            for group in candidates:
                pool.group = group
                try:
                    found[group] = super().find_longest_cache_hit_per_group(
                        block_hashes, max_cache_hit_length
                    )
                finally:
                    pool.group = None
                hits[group] = found[group][1][self._mla]
        group = choose_group(candidates, hits, self._free())
        return group, found.get(group)

    def find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
        pool = self.block_pool
        pool.group, _ = self._lookup_group(block_hashes, max_cache_hit_length)
        try:
            return super().find_longest_cache_hit(block_hashes, max_cache_hit_length)
        finally:
            pool.group = None

    def find_longest_cache_hit_per_group(self, block_hashes, max_cache_hit_length):
        pool = self.block_pool
        pool.group, found = self._lookup_group(block_hashes, max_cache_hit_length)
        try:
            return found or super().find_longest_cache_hit_per_group(
                block_hashes, max_cache_hit_length
            )
        finally:
            pool.group = None

    # ------------------------------------------------------------ allocation
    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        num_encoder_tokens,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        total = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            num_encoder_tokens,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        group = self._group.get(request_id)
        if group is not None and total == 0:
            return 0
        pool = self.block_pool
        manager = self.single_type_managers[self._mla]
        first = group is None
        if first:
            group = self._new_group(new_computed_blocks[self._mla])
        mla = manager.get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks[self._mla],
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=0 if self.retention_interval != 0 else prefill_end,
        )
        pairs = 0
        if first and total_computed_tokens > num_local_computed_tokens:
            pairs = cdiv(total_computed_tokens, manager.block_size) - (
                num_local_computed_tokens // manager.block_size
            )
        if (
            (first and self._active[group] >= self._cap)
            or mla > pool.free_in(1 + group)
            or total - mla > pool.free_in(SHARED)
            or (
                pairs
                and pool.count_pairs(group, pairs, new_computed_blocks[self._mla])
                < pairs
            )
        ):
            return pool.num_gpu_blocks + 1
        return total + pairs * (pool.groups - 1)

    def allocate_new_computed_blocks(
        self,
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
        skip_zeroing_group_ids=(),
    ):
        pool = self.block_pool
        twins: list[KVCacheBlock] | None = (
            [] if num_external_computed_tokens > 0 else None
        )
        pool.group = self._bind(request_id, new_computed_blocks[self._mla])
        pool.twins = twins
        try:
            super().allocate_new_computed_blocks(
                request_id,
                new_computed_blocks,
                num_local_computed_tokens,
                num_external_computed_tokens,
                skip_zeroing_group_ids,
            )
        finally:
            pool.group = pool.twins = None
        if twins:
            self._twins.setdefault(request_id, []).extend(twins)
            if skip_zeroing_group_ids:
                # An async load: vLLM defers the request's first cache_blocks
                # to its completion.
                self._loading.add(request_id)

    def allocate_new_blocks(
        self, request_id, num_tokens, num_tokens_main_model, num_encoder_tokens=0
    ):
        pool = self.block_pool
        pool.group = self._bind(request_id, ())
        try:
            return super().allocate_new_blocks(
                request_id, num_tokens, num_tokens_main_model, num_encoder_tokens
            )
        finally:
            pool.group = None

    def cache_blocks(self, request, num_computed_tokens):
        super().cache_blocks(request, num_computed_tokens)
        if request.request_id in self._loading:
            self._loading.discard(request.request_id)
            self.block_pool.free_blocks(self._twins.pop(request.request_id, []))

    def free(self, request_id):
        super().free(request_id)
        twins = self._release(request_id)
        if twins:
            self.block_pool.free_blocks(twins)

    def pop_blocks_for_free(self, request_id):
        blocks = super().pop_blocks_for_free(request_id)
        # Freed in reverse order: the twins go after the request's blocks.
        return self._release(request_id)[::-1] + blocks


@contextlib.contextmanager
def attention_dp_coordinator(kv_cache_config: Any, **settings: Any):
    """While open, a KV cache manager built over ``kv_cache_config`` gets an
    :class:`AttentionDpKVCacheCoordinator` with ``settings``."""

    # A class, not a partial: a module importing the name meanwhile keeps a
    # valid ``isinstance`` target.
    class _Coordinator(AttentionDpKVCacheCoordinator):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs, **settings)

    factory = kv_cache_manager.get_kv_cache_coordinator

    def _coordinator(*args, **kwargs):
        config = kwargs.get("kv_cache_config") or args[0]
        if config is not kv_cache_config:
            return factory(*args, **kwargs)
        # The factory builds a hybrid model's coordinator by this name.
        with _bound(kv_cache_coordinator, "HybridKVCacheCoordinator", _Coordinator):
            return factory(*args, **kwargs)

    with _bound(kv_cache_manager, "get_kv_cache_coordinator", _coordinator):
        yield


def install() -> None:
    """Engine patch: a decode scheduler under attention DP builds its KV
    cache manager over an :class:`AttentionDpKVCacheCoordinator`."""
    from vllm.v1.core.sched.scheduler import Scheduler

    original_init = Scheduler.__init__
    if getattr(original_init, "_tpu_attention_dp_patch", False):
        return

    @functools.wraps(original_init)
    def _scheduler_init(self, vllm_config, *args, **kwargs):
        from vllm_torchtpu.megakernel import backend

        dp = backend.attention_dp(vllm_config)
        if dp == 1:
            return original_init(self, vllm_config, *args, **kwargs)
        # vLLM's coordinator factory takes no engine config: the scheduler's
        # own KV cache manager gets the coordinator for this engine's groups.
        with attention_dp_coordinator(
            kwargs.get("kv_cache_config") or args[0],
            groups=dp,
            max_num_seqs=int(vllm_config.scheduler_config.max_num_seqs),
            shared=backend.shared_blocks(vllm_config),
        ):
            original_init(self, vllm_config, *args, **kwargs)
        if not isinstance(
            self.kv_cache_manager.coordinator, AttentionDpKVCacheCoordinator
        ):
            raise ValueError(
                "the K3 decoder under attention DP needs its hybrid KV cache "
                "with prefix caching (--enable-prefix-caching)"
            )

    _scheduler_init._tpu_attention_dp_patch = True  # type: ignore[attr-defined]
    Scheduler.__init__ = _scheduler_init
    logger.info("Applied K3 DP block regions patch to the decode scheduler")
