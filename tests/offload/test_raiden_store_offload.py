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
"""Unit tests for the Raiden KV offload subsystem.

Tests scheduler and store components using a FakeKVCacheStore without requiring
physical TPU hardware or native C++ wheels:

1. Registration & Lifecycle:
   - Registration gate: Blocks operations until all worker ranks register.
   - Sub-hash expansion: OffloadKey maps to device_block_size_factor
     physical sub-hashes.
   - Atomic admission & cleanup: insert on submit, a post-admission lookup
     classifying the pinned batch, and a terminal release of exactly the pins
     no transfer spent.
   - Pin lifecycle: lookup and insert hand out pins, a landed save or local
     load spends one, and a peer read neither takes nor spends one.
   - Load lifecycle: Pins acquired in prepare_load, spent on polled completion.
   - LRU touch: Refreshes MRU priority via lookup+release.

2. Resilience & Fault Tolerance:
   - Store retry: Re-issues failed saves (suppressed during memory reclamation drains).
   - Drain synchronization: Reclaims HBM blocks safely and poisons timed-out jobs.
   - Sub-hash classification: Dispatches DMA only for newly admitted HBM entries.
   - Pin race recovery: Recovers gracefully if an entry is evicted during prepare_load.
   - Candidate safety: lookup never resurrects a displaced entry out of the
     eviction-candidate list, so touch() cannot either.

3. Distributed Cross-Node Sharing:
   - Tiered lookup: Queries global registry on local misses; degrades safely on outages.
   - Hybrid loading: Partitions requests into local DMA and remote RDMA concurrently.
   - Peer reads: Borrow nothing locally — no landing slot, no pin, and no
     directory entry once the bytes land.
   - Compatibility namespace: Generates deterministic 16-byte hashes to isolate entries.

4. Storage Tier:
   - SHARED_STORAGE answers: hits read back with read_remote, in the same call
     as a peer's blocks, holding no pin; touch and prepare_load never take them
     for pinned host-pool hits.
   - Settings: extra-config and env sources, and the fail-fast checks.
   - Plumbing: BackendConfigs reach the store and every worker, and nothing
     new is passed while the tier is off.

5. Diverged Hybrid Hits:
   - A full-attention local hit deeper than the Mamba one: the store's hit
     ends where it holds the recurrent state, and is 0 without it.
5. Lazy Offload:
   - Eviction-queue scan: only whole cached blocks within the window are
     stored, under the key a later request looks up; the request path offers
     nothing.
   - Job lifecycle without a request: fence, launch, completion echo, and the
     memory-reuse flush (cancel before launch, drain after).
   - Touch order: a request's keys are released tail first.
"""

import contextlib
import enum
import os
import random
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadKey,
    ReqContext,
    make_offload_key,
)


def _key(n: int) -> bytes:
    return b"hash_%04d" % n


def _group_key(n: int, group_idx: int) -> OffloadKey:
    # A key as the offloading scheduler builds it: block hash + KV cache group.
    return make_offload_key(b"hash_%04d" % n, group_idx)


def _ctx(req_id: str = "req") -> ReqContext:
    return ReqContext(req_id=req_id)


class FakeBlockStatus(enum.Enum):
    INIT = 0
    REMOTE = 1
    HOST = 2
    HBM = 3
    HOST_AND_HBM = 4
    SHARED_STORAGE = 5


@dataclass(frozen=True)
class FakeRaidenId:
    """A peer's id. Compares by value, as Raiden's RaidenId does."""

    job_name: str = "peer"
    job_replica_id: str = ""
    data_name: str = ""
    data_replica_idx: int = 0


class FakeRaidenBlockId:
    def __init__(
        self,
        raiden_id=None,
        host_block_id=-1,
        status=FakeBlockStatus.INIT,
        device_block_id=-1,
    ):
        self.raiden_id = raiden_id
        self.host_block_id = host_block_id
        self.device_block_id = device_block_id
        self.status = status


FAKE_STORE_TYPES = SimpleNamespace(
    BlockStatus=FakeBlockStatus, RaidenBlockId=FakeRaidenBlockId
)


@dataclass
class _Entry:
    status: FakeBlockStatus
    device_block_id: int = -1
    pin_count: int = 0
    # Mirrors Raiden's eviction-candidate list: a displaced entry that still
    # physically exists (and holds its host block) but is invisible to
    # lookup. A same-hash insert reclaims it; nothing else brings it back.
    is_candidate: bool = False


@dataclass
class _Call:
    name: str
    args: tuple


class FakeKVCacheStore:
    """In-memory stand-in for tpu_sync's KVCacheStore python wrapper."""

    def __init__(self):
        self.entries: dict[bytes, _Entry] = {}
        self.calls: list[_Call] = []
        self.fail_insert = False
        self.fail_save = False
        self.fail_load = False
        self.fail_read_remote = False
        self.raiden_id = object()
        # Global registry entries: maps sub-hash -> peer REMOTE slice.
        # Queried on local miss when enable_global=True. registry_down simulates
        # graceful degradation during registry outages (falls back to local).
        self.global_entries: dict[bytes, FakeRaidenBlockId] = {}
        self.registry_down = False
        # Set by set_eviction_callback(); fired by simulate_evict().
        self.eviction_callback = None
        # Storage tier behind the host pool: sub-hashes whose files exist.
        # Empty means the store has no storage tier.
        self.storage_entries: set[bytes] = set()
        # With a storage tier, a failed save also drops the entry's pin,
        # which is what makes raiden refuse the caller's retry.
        self.failed_save_drops_pin = False
        # Refuse to launch a read_remote call that includes storage slices;
        # a call with only peer slices is unaffected.
        self.fail_storage_read = False
        # Peers whose read_remote launch is refused.
        self.fail_read_remote_peers: set[object] = set()
        # Queued terminal outcomes drained asynchronously by poll methods.
        self._save_done: list[bytes] = []
        self._save_failed: list[bytes] = []
        self._load_done: list[bytes] = []
        self._load_failed: list[bytes] = []
        self._remote_done: list[bytes] = []
        self._remote_failed: list[bytes] = []
        self._saving: list[bytes] = []
        self._loading: list[bytes] = []
        self._remote_reading: list[bytes] = []
        self._remote_device_ids: dict[bytes, int] = {}
        # The in-flight read_remote hashes whose source is the storage tier.
        self._storage_reading: set[bytes] = set()

    # -- store surface used by the manager -----------------------------

    def lookup(self, block_hashes, enable_global=False, pin_found=True):
        # Mirrors Raiden: every locally cached hit is PINNED as it is found, so
        # the answer cannot be evicted before the caller uses it, unless the
        # caller opts out with pin_found=False. Registry-only hits name a
        # peer's block and are never pinned. Candidates are peeked, never
        # pinned, so a lookup cannot resurrect one.
        self.calls.append(
            _Call("lookup", (list(block_hashes), enable_global, pin_found))
        )
        block_hashes = list(block_hashes)
        out = []
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.is_candidate:
                # Candidates are invisible to lookup (Peek semantics).
                entry = None
            if entry is None:
                if enable_global and not self.registry_down:
                    remote = self.global_entries.get(h)
                    if remote is not None:
                        out.append((h, remote))
                        continue
                break
            if pin_found:
                entry.pin_count += 1
            out.append(
                (
                    h,
                    SimpleNamespace(
                        status=entry.status,
                        device_block_id=entry.device_block_id,
                        host_block_id=-1,
                    ),
                )
            )
        # Past the first hash the host pool (and registry) cannot answer, the
        # storage tier answers for the rest, again up to its own first miss.
        # It is asked whether or not enable_global is set, and its
        # SHARED_STORAGE hits are never pinned.
        for h in block_hashes[len(out) :]:
            if h not in self.storage_entries:
                break
            out.append(
                (
                    h,
                    SimpleNamespace(
                        status=FakeBlockStatus.SHARED_STORAGE,
                        device_block_id=-1,
                        host_block_id=-1,
                    ),
                )
            )
        return out

    def release(self, block_hashes) -> None:
        self.calls.append(_Call("release", (list(block_hashes),)))
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.pin_count > 0:
                entry.pin_count -= 1

    def insert(self, block_hashes, slices, on_host) -> bool:
        self.calls.append(_Call("insert", (list(block_hashes), list(slices), on_host)))
        if self.fail_insert:
            return False
        for h, s in zip(block_hashes, slices):
            entry = self.entries.get(h)
            if entry is not None and entry.is_candidate:
                # Mirrors Raiden's ReclaimStaleCandidate: a same-hash
                # re-admission erases the stale candidate (host block
                # returned, registry unregistered) and inserts fresh.
                del self.entries[h]
                entry = None
            if entry is None:
                self.entries[h] = _Entry(
                    status=s.status, device_block_id=s.device_block_id, pin_count=1
                )
            else:
                entry.pin_count += 1
        return True

    def save(self, block_hashes, dst_raiden_id=None) -> bool:
        self.calls.append(_Call("save", (list(block_hashes), dst_raiden_id)))
        if self.fail_save:
            return False
        # Mirror Raiden C++ preconditions: hashes must exist in HBM status
        # and be pinned.
        for h in block_hashes:
            entry = self.entries.get(h)
            if (
                entry is None
                or entry.status != FakeBlockStatus.HBM
                or entry.pin_count <= 0
                or h in self._saving
            ):
                return False
        self._saving.extend(block_hashes)
        return True

    def load(self, block_hashes, device_block_ids, slices=None) -> bool:
        self.calls.append(_Call("load", (list(block_hashes), list(device_block_ids))))
        if self.fail_load:
            return False
        # Mirror Raiden C++ preconditions for a local source: the entry must be
        # resident and pinned, and the successful load spends that pin.
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is None or entry.pin_count <= 0 or h in self._loading:
                return False
        self._loading.extend(block_hashes)
        return True

    def read_remote(self, block_hashes, slices, device_block_ids):
        self.calls.append(
            _Call(
                "read_remote",
                (list(block_hashes), list(slices), list(device_block_ids)),
            )
        )
        if self.fail_read_remote:
            return False
        # Mirror Raiden: a peer or storage read consults nothing locally and
        # needs no pin. It only needs a REMOTE or SHARED_STORAGE slice naming
        # the source, and one destination device block per hash. One call may
        # mix storage slices with REMOTE slices, but the REMOTE ones must all
        # name the same peer (RaidenId compares by value).
        if len(slices) != len(block_hashes) or len(device_block_ids) != len(
            block_hashes
        ):
            return False
        readable = (FakeBlockStatus.REMOTE, FakeBlockStatus.SHARED_STORAGE)
        if any(sl is None or sl.status not in readable for sl in slices):
            return False
        peers = {sl.raiden_id for sl in slices if sl.status == FakeBlockStatus.REMOTE}
        if len(peers) > 1 or peers & self.fail_read_remote_peers:
            return False
        storage = {
            h
            for h, sl in zip(block_hashes, slices)
            if sl.status == FakeBlockStatus.SHARED_STORAGE
        }
        if storage and self.fail_storage_read:
            return False
        for h in block_hashes:
            if h in self._remote_reading:
                return False
        self._remote_reading.extend(block_hashes)
        for h, d in zip(block_hashes, device_block_ids):
            self._remote_device_ids[h] = d
        self._storage_reading.update(storage)
        return True

    def poll_save_status(self):
        # Mirrors Raiden's five-element save poll: (done, failed, pending,
        # existing, unregistered). The last two annotate REMOTE save failures
        # and stay empty here, because this connector only saves locally.
        done, self._save_done = self._save_done, []
        failed, self._save_failed = self._save_failed, []
        return done, failed, list(self._saving), [], []

    def poll_load_status(self):
        done, self._load_done = self._load_done, []
        failed, self._load_failed = self._load_failed, []
        return done, failed, list(self._loading)

    def poll_remote_read_status(self):
        done, self._remote_done = self._remote_done, []
        failed, self._remote_failed = self._remote_failed, []
        return done, failed, list(self._remote_reading)

    # -- test controls --------------------------------------------------

    def complete_save(self, block_hashes, success=True) -> None:
        # A save that lands spends one pin per hash; a failed one spends none,
        # which is what makes the caller's retry legal. Unless the store has
        # a storage tier (failed_save_drops_pin): then raiden drops the pin of
        # a failed save too, and the retry is refused.
        for h in block_hashes:
            self._saving.remove(h)
            if success:
                entry = self.entries[h]
                entry.status = FakeBlockStatus.HOST_AND_HBM
                entry.pin_count -= 1
                self._save_done.append(h)
            else:
                if self.failed_save_drops_pin:
                    self.entries[h].pin_count -= 1
                self._save_failed.append(h)

    def complete_load(self, block_hashes, success=True) -> None:
        # Same contract as a save: only a landed load spends the pin.
        for h in block_hashes:
            self._loading.remove(h)
            if success:
                self.entries[h].pin_count -= 1
                self._load_done.append(h)
            else:
                self._load_failed.append(h)

    def complete_remote_read(self, block_hashes, success=True) -> None:
        # The bytes land in the destination device blocks. A peer read records
        # nothing locally either way. A storage read that lands also publishes
        # the block into the host pool, unpinned and under this store's own
        # id, unless the hash is already there (raiden admits per block and
        # declines duplicates).
        for h in block_hashes:
            self._remote_reading.remove(h)
            from_storage = h in self._storage_reading
            self._storage_reading.discard(h)
            if success and from_storage and h not in self.entries:
                self.entries[h] = _Entry(
                    status=FakeBlockStatus.HOST_AND_HBM,
                    device_block_id=self._remote_device_ids[h],
                )
            (self._remote_done if success else self._remote_failed).append(h)

    def calls_named(self, name: str) -> list[_Call]:
        return [c for c in self.calls if c.name == name]

    def set_eviction_callback(self, callback) -> None:
        self.calls.append(_Call("set_eviction_callback", (callback,)))
        self.eviction_callback = callback

    def simulate_evict(self, block_hashes: list[bytes]) -> None:
        """Fire the registered callback, as the C++ host LRU sweep would."""
        if self.eviction_callback is not None:
            self.eviction_callback(block_hashes)

    def pinned_hashes(self) -> dict[bytes, int]:
        """Sub-hashes the store still holds a pin for, and how many."""
        return {h: e.pin_count for h, e in self.entries.items() if e.pin_count}


def make_manager(
    store, *, device_block_size_factor=4, num_blocks=8, world_size=2, **kwargs
):
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

    return RaidenOffloadingManager(
        kernel_physical_blocks_capacity=num_blocks * device_block_size_factor,
        offload_logical_blocks_capacity=num_blocks,
        device_block_size_factor=device_block_size_factor,
        world_size=world_size,
        raiden_controller_port=0,
        raiden_job_name="test",
        store=store,
        store_types=FAKE_STORE_TYPES,
        **kwargs,
    )


def make_global_manager(store, **kwargs):
    """Manager with the global registry enabled."""
    # Set PYTHONHASHSEED to satisfy registry requirement for cross-replica hash parity.
    with patch.dict(os.environ, {"PYTHONHASHSEED": "0"}):
        return make_manager(
            store,
            global_registry_address="registry:50051",
            store_server_ip="10.0.0.1",
            **kwargs,
        )


def sub_hashes(
    key: bytes,
    device_block_size_factor: int = 4,
    key_namespace: bytes = b"",
    ns: bytes = b"",
) -> list[bytes]:
    prefix = key_namespace or ns
    return [
        prefix + key + i.to_bytes(4, "big") for i in range(device_block_size_factor)
    ]


def seed_host_entries(store, key: bytes, device_block_size_factor: int = 4) -> None:
    for sub_hash in sub_hashes(key, device_block_size_factor):
        store.entries[sub_hash] = _Entry(status=FakeBlockStatus.HOST)


def displace_entries(store, key: bytes, device_block_size_factor: int = 4) -> None:
    """Move `key`'s entries to the eviction-candidate list: invisible to
    lookup but still physically present (holding their host blocks), exactly
    as a store admission's displacement leaves them until the GC or a
    same-hash re-admission collects them."""
    for sub_hash in sub_hashes(key, device_block_size_factor):
        store.entries[sub_hash].is_candidate = True


def seed_global_entries(
    store,
    key: bytes,
    device_block_size_factor: int = 4,
    key_namespace: bytes = b"",
    ns: bytes = b"",
    raiden_id: object | None = None,
) -> None:
    """Publish a peer's REMOTE slices for `key` in the fake registry: one peer
    owns the whole key, `raiden_id` or else a peer of its own."""
    prefix = key_namespace or ns
    peer = raiden_id if raiden_id is not None else object()
    for i, sub_hash in enumerate(sub_hashes(key, device_block_size_factor, prefix)):
        store.global_entries[sub_hash] = FakeRaidenBlockId(
            raiden_id=peer, host_block_id=100 + i, status=FakeBlockStatus.REMOTE
        )


def seed_storage_entries(store, key: bytes, device_block_size_factor: int = 4) -> None:
    """Put `key`'s sub-hashes in the fake storage tier."""
    store.storage_entries.update(sub_hashes(key, device_block_size_factor))


class LruFakeKVCacheStore(FakeKVCacheStore):
    """FakeKVCacheStore with the host pool's LRU order and a capacity.

    Mirrors Raiden: an insert lands at the Most Recently Used end, releasing a
    pin puts the entry back at that end, a probe (`pin_found=False`) leaves
    the order alone, and an insert past capacity displaces the least recently
    used unpinned entries to the eviction-candidate list.
    """

    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity
        # Sub-hashes in LRU order: first = least recently used.
        self.order: dict[bytes, None] = {}

    def release(self, block_hashes) -> None:
        super().release(block_hashes)
        for h in block_hashes:
            if h in self.order:
                del self.order[h]
                self.order[h] = None

    def insert(self, block_hashes, slices, on_host) -> bool:
        if not super().insert(block_hashes, slices, on_host):
            return False
        for h in block_hashes:
            self.order.pop(h, None)
            self.order[h] = None
        while len(self.order) > self.capacity:
            victim = next(
                (h for h in self.order if self.entries[h].pin_count == 0), None
            )
            if victim is None:
                break
            del self.order[victim]
            self.entries[victim].is_candidate = True
        return True


class TestConstructionGuards(unittest.TestCase):
    def test_spec_allows_kv_cache_events(self):
        # The manager now emits offloading events via take_events(), so
        # enable_kv_cache_events is supported.
        from vllm_torchtpu.offload.raiden_store import TPURaidenStoreOffloadingSpec

        vllm_config = MagicMock()
        vllm_config.kv_events_config.enable_kv_cache_events = True
        vllm_config.model_config.is_hybrid = False
        kv_cache_config = MagicMock()
        kv_cache_config.kv_cache_groups = []
        config = MagicMock()
        config.cache.blocks_per_chunk = 1
        config.parallel.dcp_size = 1
        config.parallel.pcp_size = 1
        config.parallel.world_size = 1
        config.parallel.pp_size = 1
        config.extra_config = {"cpu_bytes_to_use": 1024 * 1024}
        config.worker_kv_bytes_per_block = 1024
        config.groups = []
        with (
            patch(
                "vllm_torchtpu.offload.raiden_store.resolve_kernel_geometry",
                return_value=(16, (1, 1), None, 16),
            ),
            patch(
                "vllm_torchtpu.offload.raiden_store.resolve_block_major_contract",
                return_value=None,
            ),
            patch(
                "vllm_torchtpu.offload.raiden_store.derive_offload_namespace",
                return_value=b"test_ns",
            ),
        ):
            spec = TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.key_namespace, b"test_ns")

    def test_registry_requires_pythonhashseed(self):
        # Require PYTHONHASHSEED to prevent hash mismatch across distributed replicas.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
        with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
            make_manager(
                FakeKVCacheStore(),
                global_registry_address="registry:50051",
                store_server_ip="10.0.0.1",
            )


class TestEvictionEvents(unittest.TestCase):
    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store, device_block_size_factor=4)

    def test_eviction_callback_registered_and_unregistered(self):
        self.assertEqual(self.store.eviction_callback, self.manager._on_eviction)
        self.manager.shutdown()
        self.assertIsNone(self.store.eviction_callback)

    def test_sub_hash_to_offload_key(self):
        key = OffloadKey(_key(1) + (0).to_bytes(4, "big"))
        sub_hashes_list = self.manager._sub_hashes(key)
        self.assertEqual(len(sub_hashes_list), 4)
        for i, sh in enumerate(sub_hashes_list):
            parsed = self.manager._sub_hash_to_offload_key(sh)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            parsed_key, sub_idx = parsed
            self.assertEqual(parsed_key, key)
            self.assertEqual(sub_idx, i)

        # Invalid sub_hashes
        self.assertIsNone(self.manager._sub_hash_to_offload_key(b"short"))
        # Invalid prefix when namespace is set
        ns_mgr = make_manager(FakeKVCacheStore(), key_namespace=b"1234567890abcdef")
        self.assertIsNone(
            ns_mgr._sub_hash_to_offload_key(
                b"wrongprefix1234" + key + (0).to_bytes(4, "big")
            )
        )
        # Invalid sub_idx >= factor
        invalid_sub_idx = self.manager._key_namespace + key + (10).to_bytes(4, "big")
        self.assertIsNone(self.manager._sub_hash_to_offload_key(invalid_sub_idx))

    def test_eviction_emits_event_on_first_sub_hash_and_deduplicates(self):
        key1 = OffloadKey(_key(1) + (0).to_bytes(4, "big"))
        sub_hashes1 = self.manager._sub_hashes(key1)

        # Evict first sub-block of key1
        self.store.simulate_evict([sub_hashes1[0]])
        events = self.manager.take_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].keys, [key1])
        self.assertTrue(events[0].removed)
        self.assertEqual(events[0].medium, Medium.CPU)
        self.assertEqual(events[0].locality, Locality.LOCAL)

        # Subsequent take_events is empty
        self.assertEqual(self.manager.take_events(), [])

        # Evicting remaining sub-blocks does not re-emit the event
        self.store.simulate_evict(sub_hashes1[1:])
        self.assertEqual(self.manager.take_events(), [])

    def test_eviction_multiple_keys(self):
        key1 = OffloadKey(_key(1) + (0).to_bytes(4, "big"))
        key2 = OffloadKey(_key(2) + (0).to_bytes(4, "big"))
        sh1 = self.manager._sub_hashes(key1)
        sh2 = self.manager._sub_hashes(key2)

        # Evict all sub-blocks of both keys in one call
        self.store.simulate_evict(sh1 + sh2)
        events = self.manager.take_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(set(events[0].keys), {key1, key2})
        self.assertEqual(self.manager.take_events(), [])

    def test_eviction_cleared_on_re_store(self):
        key1 = OffloadKey(_key(1) + (0).to_bytes(4, "big"))
        sh1 = self.manager._sub_hashes(key1)

        # Partially evict sub-block 0
        self.store.simulate_evict([sh1[0]])
        events = self.manager.take_events()
        self.assertEqual(len(events), 1)

        # Re-store key1
        self.manager.submit_store_job(1, [key1], [10])

        # Key can be evicted and reported again in the future
        self.store.simulate_evict([sh1[0]])
        events2 = self.manager.take_events()
        self.assertEqual(len(events2), 1)
        self.assertEqual(events2[0].keys, [key1])

    def test_eviction_ignores_unparseable_hashes(self):
        # The host cache is shared, so the callback also sees hashes this
        # manager never wrote (other namespaces, other sub-block factors).
        # They must be dropped, not turned into bogus BlockRemoved events.
        key = OffloadKey(_key(1) + (0).to_bytes(4, "big"))
        self.store.simulate_evict(
            [
                b"short",
                self.manager._key_namespace + key + (99).to_bytes(4, "big"),
            ]
        )
        self.assertEqual(self.manager.take_events(), [])

    def test_manager_tolerates_store_without_eviction_callback(self):
        # Older Raiden wheels predate set_eviction_callback(); the manager
        # must still build and simply report no events.
        class _LegacyStore(FakeKVCacheStore):
            def __getattribute__(self, name):
                if name == "set_eviction_callback":
                    raise AttributeError(name)
                return super().__getattribute__(name)

        manager = make_manager(_LegacyStore(), device_block_size_factor=4)
        self.assertFalse(manager._supports_eviction_callback)
        self.assertEqual(manager.take_events(), [])
        manager.shutdown()

    def test_shutdown_tolerates_non_optional_eviction_callback_binding(self):
        # pybind11 bindings typed as non-optional std::function<void(...)>
        # reject None with TypeError; shutdown must fall back to a stateless
        # no-op callback so manager teardown succeeds and late evictions drop.
        class _StrictCallableStore(FakeKVCacheStore):
            def set_eviction_callback(self, callback) -> None:
                if callback is None:
                    raise TypeError(
                        "set_eviction_callback(): incompatible function arguments"
                    )
                super().set_eviction_callback(callback)

        store = _StrictCallableStore()
        manager = make_manager(store, device_block_size_factor=4)
        key = OffloadKey(_key(1) + (0).to_bytes(4, "big"))
        sh = manager._sub_hashes(key)
        manager.shutdown()
        self.assertTrue(callable(store.eviction_callback))
        self.assertIsNot(store.eviction_callback, manager._on_eviction)
        store.simulate_evict(sh)
        self.assertEqual(manager.take_events(), [])


class TestLookup(unittest.TestCase):
    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)

    def test_hit_requires_every_sub_hash(self):
        seed_host_entries(self.store, _key(0))
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)
        # Partial sub-block availability results in a lookup MISS.
        del self.store.entries[sub_hashes(_key(0))[2]]
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.MISS)

    def test_hbm_status_with_live_job_is_hit_pending(self):
        # A save really is in flight for these sub-hashes: come back later.
        for h in sub_hashes(_key(0)):
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HBM)
            self.manager._hash_to_admission[h] = object()
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT_PENDING)

    def test_hbm_status_without_live_job_is_miss(self):
        # Same HBM status, but no job owns these sub-hashes: this is the
        # residue of a save that failed and exhausted its retries. The store
        # has no removal API, so the entry persists, and a host pool that can
        # no longer accept writes never reclaims it. Answering HIT_PENDING
        # parks the request on a save that will never complete and the
        # scheduler defers it forever (design notes 5.6). It must miss.
        for h in sub_hashes(_key(0)):
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HBM)
        self.assertFalse(self.manager._hash_to_admission)
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.MISS)

    def test_remote_status_is_miss_without_registry(self):
        for h in sub_hashes(_key(0)):
            self.store.entries[h] = _Entry(status=FakeBlockStatus.REMOTE)
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.MISS)


class TestStoreJobLifecycle(unittest.TestCase):
    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)

    def _admit(self, keys, device_blocks):
        out = self.manager.prepare_store(keys, _ctx())
        self.assertEqual(out.keys_to_store, keys)
        self.manager.submit_store_job(7, keys, device_blocks)

    def test_submit_expands_sub_hashes_and_device_blocks(self):
        self._admit([_key(0), _key(1)], [5, 9])

        (call,) = self.store.calls_named("insert")
        hashes, slices, on_host = call.args
        self.assertEqual(hashes, sub_hashes(_key(0)) + sub_hashes(_key(1)))
        self.assertFalse(on_host)
        self.assertEqual(
            [s.device_block_id for s in slices], [20, 21, 22, 23, 36, 37, 38, 39]
        )
        self.assertTrue(all(s.status == FakeBlockStatus.HBM for s in slices))
        (save_call,) = self.store.calls_named("save")
        self.assertEqual(save_call.args[0], hashes)

    def test_success_spends_every_pin_and_marks_stored(self):
        self._admit([_key(0)], [5])
        self.assertTrue(self.manager.has_pending_work())
        self.assertEqual(self.manager.poll_finished_jobs(), [])

        releases_before = len(self.store.calls_named("release"))
        self.store.complete_save(sub_hashes(_key(0)))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(finished_job.job_id, 7)
        # Every sub-hash was saved, and each save spent the pin its admission
        # took, so the job ends owing nothing back.
        self.assertEqual(len(self.store.calls_named("release")), releases_before)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertFalse(self.manager.has_pending_work())
        # Promoted to HIT and excluded from subsequent prepare_store calls.
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)
        out = self.manager.prepare_store([_key(0), _key(1)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(1)])

    def test_partial_batch_failure_retries_then_cleans_exact_batch(self):
        self._admit([_key(0), _key(1)], [5, 9])
        batch = sub_hashes(_key(0)) + sub_hashes(_key(1))
        # Failed sub-blocks are retried once; committed entries are not re-saved.
        self.store.complete_save(batch[:1], success=False)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_save(batch[1:], success=True)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        retry = self.store.calls_named("save")[-1]
        self.assertEqual(retry.args[0], batch[:1])
        # Terminal failure upon retry exhaustion triggers exact-batch rollback.
        self.store.complete_save(batch[:1], success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        # The saves that landed already spent their pins; the terminal cleanup
        # gives back exactly the one the sub-hash that never saved still holds.
        release_call = self.store.calls_named("release")[-1]
        self.assertEqual(release_call.args[0], batch[:1])
        self.assertEqual(self.store.pinned_hashes(), {})
        # The store offers no way to remove a directory entry, so the sub-hash
        # whose save failed stays behind as an unpinned HBM entry — evictable,
        # but visible until the store reclaims it. Key 0 must read MISS, not
        # HIT_PENDING: no job owns that sub-hash any more, so "pending" would
        # park the request on a save that will never complete and the
        # scheduler would defer it forever (design notes 5.6). Key 1 is fully
        # host-resident (HIT, skipped by the directory probe).
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(_key(1), _ctx()), LookupResult.HIT)
        out = self.manager.prepare_store([_key(0), _key(1)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(0)])

    def test_save_retry_succeeds_and_marks_stored(self):
        self._admit([_key(0)], [5])
        batch = sub_hashes(_key(0))
        self.store.complete_save(batch, success=False)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        retry = self.store.calls_named("save")[-1]
        self.assertEqual(retry.args[0], batch)
        self.store.complete_save(batch, success=True)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)

    def test_mixed_terminal_hashes_in_one_poll_finalize_once(self):
        self._admit([_key(0)], [5])
        batch = sub_hashes(_key(0))
        # Mixed batch outcomes in a single poll trigger a retry followed by cleanup.
        self.store.complete_save(batch[:1], success=False)
        self.store.complete_save(batch[1:], success=True)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_save(batch[:1], success=False)
        finished = self.manager.poll_finished_jobs()
        self.assertEqual(len(finished), 1)
        self.assertFalse(finished[0].success)
        # Only the sub-hash whose save never landed still owes its pin back.
        self.assertEqual(self.store.calls_named("release")[-1].args[0], batch[:1])
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertFalse(self.manager.has_pending_work())

    def test_rejected_admission_is_immediate_terminal_failure(self):
        self.store.fail_insert = True
        self._admit([_key(0)], [5])
        self.assertEqual(self.store.calls_named("save"), [])
        # A rejected insert pins nothing, so there is nothing to give back.
        self.assertEqual(self.store.calls_named("release"), [])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertFalse(self.manager.has_pending_work())

    def test_failed_save_launch_reverts_admission(self):
        self.store.fail_save = True
        self._admit([_key(0)], [5])
        # Nothing transferred, so the whole admitted batch is given back.
        release_call = self.store.calls_named("release")[-1]
        self.assertEqual(release_call.args[0], sub_hashes(_key(0)))
        self.assertEqual(self.store.pinned_hashes(), {})
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)

    def test_inflight_keys_report_hit_pending_and_skip_restore(self):
        self._admit([_key(0)], [5])
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT_PENDING)
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [])

    def test_cancel_clears_inflight_tracking(self):
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(0)])
        self.manager.on_store_job_cancelled([_key(0)])
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(0)])


class TestLoadJobLifecycle(unittest.TestCase):
    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)
        seed_host_entries(self.store, _key(0))
        seed_host_entries(self.store, _key(1))

    def test_load_success_releases_only_from_finalizer(self):
        self.manager.prepare_load([_key(0), _key(1)], _ctx("r1"))
        batch = sub_hashes(_key(0)) + sub_hashes(_key(1))
        for h in batch:
            self.assertEqual(self.store.entries[h].pin_count, 1)

        self.manager.submit_load_job(3, [_key(0), _key(1)], [10, 11], "r1")
        (load,) = self.store.calls_named("load")
        self.assertEqual(load.args[0], batch)
        self.assertEqual(load.args[1], [40, 41, 42, 43, 44, 45, 46, 47])

        # complete_load is a no-op; unpinning is driven by polled DMA completion.
        self.manager.complete_load([_key(0), _key(1)], _ctx("r1"))
        self.assertEqual(self.store.entries[batch[0]].pin_count, 1)

        self.store.complete_load(batch)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(finished_job.req_id, "r1")
        self.assertEqual(finished_job.failed_device_block_ids, [])
        for h in batch:
            self.assertEqual(self.store.entries[h].pin_count, 0)

    def test_load_failure_reports_dst_device_blocks_and_keeps_host(self):
        self.manager.prepare_load([_key(0)], _ctx("r1"))
        self.manager.submit_load_job(3, [_key(0)], [10], "r1")
        self.store.complete_load(sub_hashes(_key(0)), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.req_id, "r1")
        self.assertEqual(finished_job.failed_device_block_ids, [10])
        # Pre-existing HOST entries remain intact and unpinned upon failure.
        for h in sub_hashes(_key(0)):
            self.assertEqual(self.store.entries[h].status, FakeBlockStatus.HOST)
            self.assertEqual(self.store.entries[h].pin_count, 0)

    def test_failed_load_launch_is_immediate_terminal(self):
        self.store.fail_load = True
        self.manager.prepare_load([_key(0)], _ctx("r1"))
        self.manager.submit_load_job(3, [_key(0)], [10], "r1")
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [10])
        for h in sub_hashes(_key(0)):
            self.assertEqual(self.store.entries[h].pin_count, 0)

    def test_prepare_load_pin_failure_fails_job_cleanly(self):
        # Losing the lookup-to-pin race against eviction fails the job cleanly
        # without raising.
        spec = self.manager.prepare_load([_key(9)], _ctx("r1"))
        self.assertFalse(spec.pinned)
        self.manager.submit_load_job(3, [_key(9)], [10], "r1", pinned=spec.pinned)
        self.assertEqual(self.store.calls_named("load"), [])
        self.assertEqual(self.store.calls_named("release"), [])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [10])

    def test_request_is_not_offered_a_load_it_could_not_pin_again(self):
        # Key 5 is gone by the time prepare_load runs: r1 is not offered it
        # again, while other requests still hit what is resident.
        self.manager.on_new_request(_ctx("r1"))
        self.assertEqual(self.manager.lookup(_key(0), _ctx("r1")), LookupResult.HIT)
        spec = self.manager.prepare_load([_key(0), _key(5)], _ctx("r1"))
        self.assertFalse(spec.pinned)
        self.assertEqual(self.manager._unloadable, {"r1": {_key(5)}})
        self.assertEqual(self.manager.lookup(_key(0), _ctx("r2")), LookupResult.HIT)
        self.manager.on_request_finished(_ctx("r1"))
        self.assertEqual(self.manager._unloadable, {})
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_pin_failure_keeps_the_resident_prefix_of_its_group(self):
        # Keys 0-2 of a prefix group are resident, key 3 is gone: on the retry
        # r1 reloads keys 0-2 and recomputes only from key 3.
        keys = [_group_key(n, group_idx=0) for n in range(4)]
        for key in keys[:3]:
            seed_host_entries(self.store, key)
        self.manager.on_new_request(_ctx("r1"))
        spec = self.manager.prepare_load(keys, _ctx("r1"))
        self.assertFalse(spec.pinned)
        for key in keys[:3]:
            self.assertEqual(self.manager.lookup(key, _ctx("r1")), LookupResult.HIT)
        self.assertEqual(self.manager._unloadable, {"r1": {keys[3]}})
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_pin_failure_before_a_checked_window_marks_the_window(self):
        # A sliding-window group (1) loads one chunk (key 4) before the window
        # its lookup checked (keys 5-6). With key 4 gone, recording key 4 alone
        # would leave the window a hit and the same load offered again.
        other = _group_key(0, group_idx=0)
        lead, *window = [_group_key(n, group_idx=1) for n in (4, 5, 6)]
        for key in (other, *window):
            seed_host_entries(self.store, key)
        self.manager.on_new_request(_ctx("r1"))
        spec = self.manager.prepare_load([other, lead, *window], _ctx("r1"))
        self.assertFalse(spec.pinned)
        self.assertEqual(self.manager.lookup(other, _ctx("r1")), LookupResult.HIT)
        for key in window:
            self.assertEqual(self.manager.lookup(key, _ctx("r1")), LookupResult.MISS)
            self.assertEqual(self.manager.lookup(key, _ctx("r2")), LookupResult.HIT)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_pin_failure_records_nothing_for_an_unknown_request(self):
        self.manager.prepare_load([_key(0), _key(5)], _ctx("r1"))
        self.assertEqual(self.manager._unloadable, {})

    def test_request_is_not_offered_a_load_whose_launch_failed_again(self):
        # load() refuses the launch; the HOST entries stay intact, so without
        # a record r1's next lookup would offer the same load again.
        self.manager.on_new_request(_ctx("r1"))
        self.store.fail_load = True
        self.manager.prepare_load([_key(0), _key(1)], _ctx("r1"))
        self.manager.submit_load_job(3, [_key(0), _key(1)], [10, 11], "r1")
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(self.manager.lookup(_key(0), _ctx("r1")), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(_key(1), _ctx("r1")), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(_key(0), _ctx("r2")), LookupResult.HIT)
        self.manager.on_request_finished(_ctx("r1"))
        self.assertEqual(self.manager.lookup(_key(0), _ctx("r1")), LookupResult.HIT)

    def test_request_is_not_offered_the_failed_part_of_a_polled_load_again(self):
        # Only the second key's transfer fails. The first precedes it in the
        # same KV cache group, so r1 may still load it.
        keys = [_group_key(n, group_idx=0) for n in range(2)]
        for key in keys:
            seed_host_entries(self.store, key)
        self.manager.on_new_request(_ctx("r1"))
        self.manager.prepare_load(keys, _ctx("r1"))
        self.manager.submit_load_job(3, keys, [10, 11], "r1")
        self.store.complete_load(sub_hashes(keys[0]))
        self.store.complete_load(sub_hashes(keys[1]), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(self.manager.lookup(keys[0], _ctx("r1")), LookupResult.HIT)
        self.assertEqual(self.manager.lookup(keys[1], _ctx("r1")), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(keys[1], _ctx("r2")), LookupResult.HIT)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_failed_transfer_marks_the_rest_of_its_group(self):
        # Only the transfer of key 4 (the chunk a sliding-window group loads
        # before its checked window, keys 5-6) fails. The window is recorded
        # with it; group 0, whose transfer landed, stays loadable.
        other = _group_key(0, group_idx=0)
        lead, *window = [_group_key(n, group_idx=1) for n in (4, 5, 6)]
        keys = [other, lead, *window]
        for key in keys:
            seed_host_entries(self.store, key)
        self.manager.on_new_request(_ctx("r1"))
        self.manager.prepare_load(keys, _ctx("r1"))
        self.manager.submit_load_job(3, keys, [10, 11, 12, 13], "r1")
        for key in keys:
            self.store.complete_load(sub_hashes(key), success=key != lead)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(self.manager.lookup(other, _ctx("r1")), LookupResult.HIT)
        self.assertEqual(self.manager._unloadable, {"r1": {lead, *window}})
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_load_failing_after_its_request_finished_records_nothing(self):
        # vLLM signals on_request_finished while a load may still be in
        # flight; its later failure must not leave a record nobody clears.
        self.manager.on_new_request(_ctx("r1"))
        self.manager.prepare_load([_key(0)], _ctx("r1"))
        self.manager.submit_load_job(3, [_key(0)], [10], "r1")
        self.manager.on_request_finished(_ctx("r1"))
        self.store.complete_load(sub_hashes(_key(0)), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(self.manager._unloadable, {})


class TestTouchAndMisc(unittest.TestCase):
    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)

    def test_reset_cache_raises(self):
        # External cache reset is unsupported; verify that calling reset_cache raises
        # NotImplementedError.
        with self.assertRaises(NotImplementedError):
            self.manager.reset_cache()

    def test_connector_reset_cache_reports_failure(self):
        # The connector-level override must return False (not raise) so the
        # scheduler's reset_connector_cache surfaces {"success": false}
        # through /reset_prefix_cache instead of an opaque 500.
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

        self.assertIs(TPURaidenOffloadingConnector.reset_cache(MagicMock()), False)

    def test_touch_refreshes_resident_keys_only(self):
        seed_host_entries(self.store, _key(0))
        # The directory decides: the lookup pins whatever it finds and the
        # release hands it straight back, which is the touch. An absent key
        # matches nothing, so nothing is pinned or released for it.
        self.manager.touch([_key(0), _key(1)], _ctx())
        (release,) = self.store.calls_named("release")
        self.assertEqual(release.args[0], sub_hashes(_key(0)))
        self.assertEqual(self.store.pinned_hashes(), {})
        self.store.calls.clear()

        # A key made resident by a full store job is touchable the same way.
        out = self.manager.prepare_store([_key(2)], _ctx())
        self.manager.submit_store_job(1, out.keys_to_store, [5])
        self.store.complete_save(sub_hashes(_key(2)))
        self.manager.poll_finished_jobs()
        self.store.calls.clear()

        self.manager.touch([_key(2), _key(1)], _ctx())
        (release,) = self.store.calls_named("release")
        self.assertEqual(release.args[0], sub_hashes(_key(2)))
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_probes_do_not_reorder_lru(self):
        # lookup/prepare_store only read the directory to decide what to do.
        # Pinning a hit and releasing it would leave the entry at the Most
        # Recently Used position, silently reordering eviction -- so they ask
        # for no pin at all. Moving an entry is touch's job, and only touch's.
        seed_host_entries(self.store, _key(0))
        self.store.calls.clear()

        self.manager.lookup(_key(0), _ctx())
        self.manager.prepare_store([_key(0)], _ctx())
        for call in self.store.calls_named("lookup"):
            pin_found = call.args[2]
            self.assertFalse(pin_found, f"a probe must not take a pin: {call.args!r}")
        self.assertEqual(self.store.pinned_hashes(), {})

        # touch, by contrast, deliberately does take one and give it back.
        self.store.calls.clear()
        self.manager.touch([_key(0)], _ctx())
        (probe,) = self.store.calls_named("lookup")
        self.assertTrue(probe.args[2])
        self.assertEqual(len(self.store.calls_named("release")), 1)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_touch_never_resurrects_displaced_entries(self):
        # A displaced entry sits in Raiden's eviction-candidate list: invisible
        # to lookup, and a lookup pins only what it can see, so a touch cannot
        # pull one back into the active set past capacity — on any call,
        # because nothing caches the key as "stored".
        seed_host_entries(self.store, _key(0))
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)
        displace_entries(self.store, _key(0))
        self.store.calls.clear()

        self.manager.touch([_key(0)], _ctx())
        # The candidates were left untouched (not resurrected, not pinned).
        for h in sub_hashes(_key(0)):
            self.assertTrue(self.store.entries[h].is_candidate)
        self.assertEqual(self.store.pinned_hashes(), {})
        # Still true on a repeat touch: probe again, still see nothing.
        self.store.calls.clear()
        self.manager.touch([_key(0)], _ctx())
        self.assertEqual(len(self.store.calls_named("lookup")), 1)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_refresh_resident_releases_whole_keys_in_the_given_order(self):
        # Eviction order in, eviction order out: unlike touch (which releases
        # a request's keys tail first), the last key given ends up most recent.
        for n in (0, 1, 2):
            seed_host_entries(self.store, _key(n))
        self.store.calls.clear()

        refreshed = self.manager.refresh_resident([_key(0), _key(1), _key(2)])

        self.assertEqual(refreshed, 3)
        released = [call.args[0] for call in self.store.calls_named("release")]
        self.assertEqual(released, [sub_hashes(_key(n)) for n in (0, 1, 2)])
        # A refresh is a pinned lookup handed straight back: nothing stays pinned.
        self.assertTrue(all(call.args[2] for call in self.store.calls_named("lookup")))
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_refresh_resident_counts_whole_keys_and_skips_saves_in_flight(self):
        seed_host_entries(self.store, _key(0))
        # _key(1): only its first two sub-hashes are resident.
        for sub_hash in sub_hashes(_key(1))[:2]:
            self.store.entries[sub_hash] = _Entry(status=FakeBlockStatus.HOST)
        # _key(2): absent. _key(3): a save in flight.
        out = self.manager.prepare_evicting_store([_key(3)])
        self.assertEqual(out.keys_to_store, [_key(3)])
        self.store.calls.clear()

        refreshed = self.manager.refresh_resident([_key(0), _key(1), _key(2), _key(3)])

        self.assertEqual(refreshed, 1)
        looked_up = [call.args[0] for call in self.store.calls_named("lookup")]
        self.assertEqual(
            looked_up, [sub_hashes(_key(0)), sub_hashes(_key(1)), sub_hashes(_key(2))]
        )
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_refresh_resident_moves_entries_to_the_mru_end(self):
        store = LruFakeKVCacheStore(capacity=8)
        manager = make_manager(store)
        for job_id, n in enumerate((0, 1)):
            out = manager.prepare_evicting_store([_key(n)])
            manager.submit_store_job(job_id, out.keys_to_store, [job_id + 1])
            store.complete_save(sub_hashes(_key(n)))
            manager.poll_finished_jobs()
        self.assertEqual(list(store.order), sub_hashes(_key(0)) + sub_hashes(_key(1)))

        manager.refresh_resident([_key(0)])

        self.assertEqual(list(store.order), sub_hashes(_key(1)) + sub_hashes(_key(0)))
        self.assertEqual(store.pinned_hashes(), {})

    def test_drain_jobs_blocks_until_terminal(self):
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.manager.submit_store_job(4, out.keys_to_store, [5])

        # Simulate concurrent DMA completion arriving before drain.
        self.store.complete_save(sub_hashes(_key(0)))
        drained = self.manager.drain_jobs({4})
        self.assertEqual([fj.job_id for fj in drained], [4])
        self.assertFalse(self.manager.is_job_launched(4))
        # Ensure completed jobs are not double-reported.
        self.assertEqual(self.manager.poll_finished_jobs(), [])


class TestSchedulerFenceFlow(unittest.TestCase):
    """TPURaidenOffloadingScheduler park/fence/cancel logic, with the stock
    base-class methods patched out."""

    def _make_scheduler(self, manager, num_workers=2):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched.config = SimpleNamespace(num_workers=num_workers)
        sched._raiden_manager = manager
        sched._fence_pending = {}
        return sched

    def _stock_meta(self, store_jobs=None, load_jobs=None, jobs_to_flush=None):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )

        return OffloadingConnectorMetadata(
            load_jobs=load_jobs or {},
            store_jobs=store_jobs or {},
            jobs_to_flush=jobs_to_flush or set(),
        )

    def _store_job(self, keys, device_block_ids, req_id="r1"):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            TransferJob,
        )

        from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

        return TransferJob(
            req_id=req_id,
            src_spec=GPULoadStoreSpec(
                device_block_ids, group_sizes=[len(device_block_ids)], block_indices=[0]
            ),
            dst_spec=RaidenLoadStoreSpec(keys),
        )

    def _load_job(self, keys, device_block_ids, req_id="r1"):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            TransferJob,
        )

        from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

        return TransferJob(
            req_id=req_id,
            src_spec=RaidenLoadStoreSpec(keys),
            dst_spec=GPULoadStoreSpec(
                device_block_ids, group_sizes=[len(device_block_ids)], block_indices=[0]
            ),
        )

    def _build_meta(self, sched, stock_meta):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            OffloadingConnectorScheduler,
        )

        with patch.object(
            OffloadingConnectorScheduler,
            "build_connector_meta",
            return_value=stock_meta,
        ):
            return sched.build_connector_meta(MagicMock())

    def _ack(self, sched, job_ids, count=1):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
        )

        output = SimpleNamespace(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                fenced_jobs={jid: count for jid in job_ids}
            )
        )
        with patch.object(OffloadingConnectorScheduler, "update_connector_output"):
            sched.update_connector_output(output)

    def test_a_restore_onto_the_null_block_is_refused_under_the_megakernel(self):
        """With TPU_MK_ENGINE the offload restore refuses device block 0 (the
        pools' zero page the decode megakernel reads) before it submits the
        load; without it the load is submitted as before."""
        from vllm_torchtpu import mk_envs

        manager = make_manager(FakeKVCacheStore())
        manager.submit_load_job = MagicMock()
        sched = self._make_scheduler(manager)
        with patch.object(mk_envs, "TPU_MK_ENGINE", True, create=True):
            with self.assertRaisesRegex(
                AssertionError, "the offload restore writes block 0"
            ):
                self._build_meta(
                    sched,
                    self._stock_meta(
                        load_jobs={3: self._load_job([_key(0), _key(1)], [7, 0])}
                    ),
                )
            manager.submit_load_job.assert_not_called()
            self._build_meta(
                sched, self._stock_meta(load_jobs={4: self._load_job([_key(0)], [7])})
            )
            self.assertEqual(manager.submit_load_job.call_count, 1)
        with patch.object(mk_envs, "TPU_MK_ENGINE", False, create=True):
            self._build_meta(
                sched, self._stock_meta(load_jobs={5: self._load_job([_key(0)], [0])})
            )
        self.assertEqual(manager.submit_load_job.call_count, 2)

    def test_store_jobs_parked_until_all_ranks_fence(self):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)

        meta = self._build_meta(
            sched, self._stock_meta(store_jobs={7: self._store_job([_key(0)], [5])})
        )

        # Shipped metadata: parked jobs, fence requests, and no echoes yet.
        self.assertEqual(meta.store_jobs, {})
        self.assertEqual(meta.load_jobs, {})
        self.assertEqual(meta.fence_job_ids, {7})
        self.assertEqual(meta.finished_store_job_ids, [])
        self.assertEqual(store.calls_named("insert"), [])

        # First rank acknowledges fence: store job remains parked.
        self._ack(sched, [7])
        self.assertEqual(store.calls_named("insert"), [])
        # All ranks acknowledge fence: store job is admitted and launched.
        self._ack(sched, [7])
        self.assertEqual(len(store.calls_named("insert")), 1)
        self.assertEqual(len(store.calls_named("save")), 1)
        self.assertNotIn(7, sched._fence_pending)

    def test_load_jobs_submit_immediately(self):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        manager.prepare_load([_key(0)], _ctx("r1"))
        sched = self._make_scheduler(manager)

        meta = self._build_meta(
            sched, self._stock_meta(load_jobs={3: self._load_job([_key(0)], [10])})
        )
        self.assertEqual(meta.load_jobs, {})
        (load,) = store.calls_named("load")
        self.assertEqual(load.args[1], [40, 41, 42, 43])

        # Job completion is echoed in the subsequent step's metadata.
        store.complete_load(sub_hashes(_key(0)))
        meta2 = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta2.finished_load_jobs, {3: "r1"})
        self.assertEqual(meta2.failed_load_req_ids, set())

    def test_failed_load_is_reported_by_request(self):
        # Block ids are only unique within a KV cache group, so a failed load
        # must reach the scheduler as its request id; the request still
        # finishes so it leaves WAITING_FOR_REMOTE_KVS, then recomputes or
        # fails per kv_load_failure_policy.
        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        manager.prepare_load([_key(0)], _ctx("r1"))
        sched = self._make_scheduler(manager)
        self._build_meta(
            sched, self._stock_meta(load_jobs={3: self._load_job([_key(0)], [10])})
        )

        store.complete_load(sub_hashes(_key(0)), success=False)
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {3: "r1"})
        self.assertEqual(meta.failed_load_req_ids, {"r1"})

    def test_flush_cancels_fence_pending_store(self):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)
        self._build_meta(
            sched, self._stock_meta(store_jobs={7: self._store_job([_key(0)], [5])})
        )

        # Cancel parked store before rank acknowledgements
        # when source blocks are reclaimed.
        meta = self._build_meta(sched, self._stock_meta(jobs_to_flush={7}))
        self.assertIn(7, meta.finished_store_job_ids)
        self.assertNotIn(7, sched._fence_pending)
        self.assertEqual(store.calls_named("insert"), [])
        # Cancelled keys become admittable again.
        out = manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(0)])

    def test_same_step_flush_ships_no_fence(self):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)

        # Created and flushed in same step: cancelled immediately without shipping
        # redundant fence requests.
        meta = self._build_meta(
            sched,
            self._stock_meta(
                store_jobs={7: self._store_job([_key(0)], [5])}, jobs_to_flush={7}
            ),
        )
        self.assertEqual(meta.fence_job_ids, set())
        self.assertIn(7, meta.finished_store_job_ids)
        self.assertNotIn(7, sched._fence_pending)

    def test_flush_drains_launched_store(self):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)
        self._build_meta(
            sched, self._stock_meta(store_jobs={7: self._store_job([_key(0)], [5])})
        )
        self._ack(sched, [7], count=2)
        self.assertTrue(manager.is_job_launched(7))

        # Queue DMA completion to be observed during drain.
        store.complete_save(sub_hashes(_key(0)))
        meta = self._build_meta(sched, self._stock_meta(jobs_to_flush={7}))
        self.assertIn(7, meta.finished_store_job_ids)
        self.assertFalse(manager.is_job_launched(7))


class _FakeFinishedRequest:
    """Request stand-in for the finished-request store path."""

    def __init__(
        self, req_id, num_tokens, num_computed_tokens, status, num_prompt_tokens=None
    ):
        self.request_id = req_id
        self.num_tokens = num_tokens
        self.num_computed_tokens = num_computed_tokens
        self.num_prompt_tokens = (
            num_tokens if num_prompt_tokens is None else num_prompt_tokens
        )
        self.status = status
        self.kv_transfer_params = None

    def is_finished(self):
        return True

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return None


class TestFinishedRequestStoreBuild(unittest.TestCase):
    """_build_store_jobs on aborted/finished requests, against the real
    upstream state machine (config, RequestOffloadState, req_status).

    An aborted request's offload_keys cover every full token block (hashes
    exist as soon as tokens are known) while block_ids only cover what got
    allocated before the abort. The connector relies on upstream bounding
    the stored chunks to blocks that were allocated AND computed
    (FINISHED_ABORTED caps at num_computed_tokens, storable_chunks caps at
    allocated blocks); these tests pin that contract so a vLLM bump that
    regresses it fails here instead of crashing an eval pod mid-abort.
    """

    TPC = 4  # tokens_per_chunk (= tokens_per_block, blocks_per_chunk=1)

    def _make_sched(self, manager):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            GroupOffloadConfig,
            SchedulerOffloadConfig,
        )

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        class _TestTPURaidenOffloadingScheduler(TPURaidenOffloadingScheduler):
            def __getattr__(self, name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return None

        sched = object.__new__(_TestTPURaidenOffloadingScheduler)
        sched.config = SchedulerOffloadConfig(
            kv_group_configs=(
                GroupOffloadConfig(
                    group_idx=0,
                    tokens_per_block=self.TPC,
                    tokens_per_chunk=self.TPC,
                    hashes_per_chunk=1,
                    kv_event_group_spec=MagicMock(),
                    sliding_window_size_in_chunks=None,
                    kv_cache_spec=MagicMock(),
                    manager_cls=MagicMock(),
                ),
            ),
            blocks_per_chunk=1,
            tokens_per_hash=self.TPC,
            num_workers=2,
            offload_prompt_only=False,
            supports_partial_tail=False,
        )
        sched.manager = manager
        sched._raiden_manager = manager
        sched._fence_pending = {}
        sched._req_status = {}
        sched._jobs = {}
        sched._job_counter = 0
        sched._block_id_to_pending_jobs = {}
        sched._current_batch_allocated_block_ids = set()
        sched._current_batch_jobs_to_flush = set()
        sched._connector_stats = MagicMock()
        sched._events_tracker = MagicMock()
        return sched

    def _track(self, sched, req, keys, block_ids):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            RequestOffloadState,  # noqa: E501
        )
        from vllm.v1.kv_offload.base import RequestOffloadingContext

        req_status = RequestOffloadState(
            config=sched.config,
            req=req,
            req_context=_ctx(req.request_id),
            offloading_context=RequestOffloadingContext(),
        )
        req_status.group_states[0].offload_keys.extend(keys)
        req_status.group_states[0].block_ids.extend(block_ids)
        sched._req_status[req.request_id] = req_status
        return req_status

    def _add_pending_store_job(self, sched, req_status, job_id=99):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            TransferJobStatus,  # noqa: E501
        )

        req_status.transfer_jobs.add(job_id)
        sched._jobs[job_id] = TransferJobStatus(
            req_id=req_status.req.request_id, pending_count=2, keys=set(), is_store=True
        )

    def _sched_output(self, req_id):
        from vllm.v1.core.sched.output import SchedulerOutput

        output = SchedulerOutput.make_empty()
        output.finished_req_ids = {req_id}
        return output

    def _aborted_setup(self, num_tokens=32, num_computed_tokens=12, num_blocks=3):
        from vllm.v1.request import RequestStatus

        store = FakeKVCacheStore()
        sched = self._make_sched(make_manager(store))
        req = _FakeFinishedRequest(
            "r1", num_tokens, num_computed_tokens, RequestStatus.FINISHED_ABORTED
        )
        keys = [_key(i) for i in range(num_tokens // self.TPC)]
        req_status = self._track(sched, req, keys, list(range(1, num_blocks + 1)))
        self._add_pending_store_job(sched, req_status)
        return sched, keys

    def test_aborted_request_stores_only_allocated_computed_chunks(self):
        # 8 chunks of hashes, 3 blocks allocated, 12 tokens computed: store chunks 0-2.
        sched, keys = self._aborted_setup()
        jobs = sched._build_store_jobs(self._sched_output("r1"))
        (job,) = jobs.values()
        self.assertEqual(job.dst_spec.keys, keys[:3])
        self.assertEqual(job.src_spec.block_ids.tolist(), [1, 2, 3])

    def test_aborted_request_caps_at_computed_tokens(self):
        # 3 blocks allocated but only 10 tokens computed:
        # unwritten third block is omitted.
        sched, keys = self._aborted_setup(num_computed_tokens=10)
        jobs = sched._build_store_jobs(self._sched_output("r1"))
        (job,) = jobs.values()
        self.assertEqual(job.dst_spec.keys, keys[:2])
        self.assertEqual(job.src_spec.block_ids.tolist(), [1, 2])

    def test_waiting_abort_with_no_blocks_builds_no_job(self):
        # Request aborted from waiting queue before block allocation: no store issued.
        from vllm.v1.request import RequestStatus

        store = FakeKVCacheStore()
        sched = self._make_sched(make_manager(store))
        req = _FakeFinishedRequest("r1", 32, 0, RequestStatus.FINISHED_ABORTED)
        self._track(sched, req, [_key(i) for i in range(8)], [])
        jobs = sched._build_store_jobs(self._sched_output("r1"))
        self.assertEqual(jobs, {})
        # _build_store_jobs no longer cleans up request state; that is
        # deferred to build_connector_meta, which drops finished requests
        # with no outstanding transfer jobs.
        self.assertIn("r1", sched._req_status)

    def test_normally_finished_request_keys_untouched(self):
        # Normal completion: an 8-token prompt and one output token, computed =
        # num_tokens - 1, both chunks backed by blocks. Upstream caps a finished
        # request at num_computed_tokens, so the prompt must be fully computed.
        from vllm.v1.request import RequestStatus

        store = FakeKVCacheStore()
        sched = self._make_sched(make_manager(store))
        req = _FakeFinishedRequest(
            "r1", 9, 8, RequestStatus.FINISHED_STOPPED, num_prompt_tokens=8
        )
        keys = [_key(0), _key(1)]
        self._track(sched, req, keys, [1, 2])
        jobs = sched._build_store_jobs(self._sched_output("r1"))
        (job,) = jobs.values()
        self.assertEqual(job.dst_spec.keys, keys)
        self.assertEqual(job.src_spec.block_ids.tolist(), [1, 2])


class TestWorkerSideConnector(unittest.TestCase):
    def _make_worker_connector(self):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

        conn = object.__new__(TPURaidenOffloadingConnector)
        conn.connector_worker = MagicMock()
        conn._fenced_jobs = {}
        conn._completed_jobs = {}
        conn._pool_sync_tensors = []
        conn._pending_fences = []
        return conn

    def _meta(self, **kwargs):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingConnectorMetadata,
        )

        return RaidenOffloadingConnectorMetadata(load_jobs={}, store_jobs={}, **kwargs)

    def test_fence_acks_only_after_event_retires(self):
        conn = self._make_worker_connector()
        conn._pool_sync_tensors = [MagicMock()]
        conn._connector_metadata = self._meta(fence_job_ids={7, 8})
        event = object()
        order = []

        # While the event is in flight, retain the fence as pending without
        # acknowledging store jobs. Verify that pool writes are enqueued before
        # recording the event to guarantee ordering in the stream.
        with (
            patch(
                "vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes",
                side_effect=lambda pools: order.append("enqueue"),
            ) as enq,
            patch(
                "vllm_torchtpu.offload.raiden_connector._record_fence_event",
                side_effect=lambda: order.append("record") or event,
            ) as rec,
            patch(
                "vllm_torchtpu.offload.raiden_connector._event_is_retired",
                return_value=False,
            ),
        ):
            sending, recving = conn.get_finished(set())
        enq.assert_called_once_with(conn._pool_sync_tensors)
        rec.assert_called_once_with()
        self.assertEqual(order, ["enqueue", "record"])
        self.assertEqual(conn._fenced_jobs, {})
        self.assertEqual(conn._pending_fences, [({7, 8}, event)])
        self.assertEqual((sending, recving), (set(), set()))

        # Once the event retires on-device, acknowledge the fenced jobs and
        # clear the pending fence state.
        conn._connector_metadata = self._meta()
        with patch(
            "vllm_torchtpu.offload.raiden_connector._event_is_retired",
            return_value=True,
        ):
            conn.get_finished(set())
        self.assertEqual(conn._fenced_jobs, {7: 1, 8: 1})
        self.assertEqual(conn._pending_fences, [])

    def test_event_retirement_propagates_execution_errors(self):
        from vllm_torchtpu.offload.raiden_connector import _event_is_retired

        event = MagicMock()

        # In-flight execution: return False without issuing a blocking synchronization.
        event.query.return_value = False
        self.assertFalse(_event_is_retired(event))
        event.synchronize.assert_not_called()

        # Successful completion: synchronize returns immediately on the ready event
        # to surface deferred errors.
        event.query.return_value = True
        self.assertTrue(_event_is_retired(event))
        event.synchronize.assert_called_once_with()

        # Asynchronous execution failure: propagate runtime exceptions rather than
        # falsely acknowledging the fence.
        event.synchronize.side_effect = RuntimeError("async failure")
        with self.assertRaises(RuntimeError):
            _event_is_retired(event)

    def test_fence_requires_registered_pool_tensors(self):
        # Enqueueing a save fence before KV cache pools are registered violates
        # memory ordering preconditions and must raise AssertionError.
        conn = self._make_worker_connector()
        conn._connector_metadata = self._meta(fence_job_ids={7})

        with self.assertRaises(AssertionError):
            conn.get_finished(set())
        self.assertEqual(conn._fenced_jobs, {})
        self.assertEqual(conn._pending_fences, [])

    def test_enqueue_pool_writes_is_non_blocking(self):
        # Pool writes must be synchronized with wait=False to avoid host-side
        # thread stalls that drain the scheduler's dispatch pipeline.
        from vllm_torchtpu.offload.raiden_connector import _enqueue_pool_writes

        fake_sync = MagicMock()
        modules = {
            "torch_tpu": MagicMock(),
            "torch_tpu._internal": MagicMock(sync=fake_sync),
            "torch_tpu._internal.sync": fake_sync,
        }
        pools = [object(), object()]
        with patch.dict(sys.modules, modules):
            _enqueue_pool_writes(pools)
        fake_sync.synchronize.assert_called_once_with(pools, wait=False)

    def test_echoes_completions_and_finished_recving(self):
        conn = self._make_worker_connector()
        conn._connector_metadata = self._meta(
            finished_store_job_ids=[1, 2],
            finished_load_jobs={3: "req-a"},
        )
        sending, recving = conn.get_finished(set())
        self.assertEqual(sending, set())
        self.assertEqual(recving, {"req-a"})
        self.assertEqual(conn._completed_jobs, {1: 1, 2: 1, 3: 1})

    def test_failed_load_reported_as_failed_recving(self):
        # vLLM rejects block-level load failures on multi-group KV layouts
        # (DeepSeek-V4, hybrid Mamba), so failures travel by request id.
        conn = self._make_worker_connector()
        conn._connector_metadata = self._meta(
            finished_load_jobs={3: "req-a", 4: "req-b"},
            failed_load_req_ids={"req-b"},
        )
        results = conn.get_transfer_results(set())
        self.assertEqual(results.finished_sending, set())
        # The failed request still finishes, which releases it from
        # WAITING_FOR_REMOTE_KVS.
        self.assertEqual(results.finished_recving, {"req-a", "req-b"})
        self.assertEqual(results.failed_recving, {"req-b"})
        self.assertEqual(conn._completed_jobs, {3: 1, 4: 1})
        self.assertEqual(conn.get_block_ids_with_load_errors(), set())

    def test_get_finished_refuses_to_report_a_failed_load(self):
        # get_finished() has no failure channel: returning req-b as finished
        # would pass its failed load as a good one.
        conn = self._make_worker_connector()
        conn._connector_metadata = self._meta(
            finished_load_jobs={3: "req-a", 4: "req-b"},
            failed_load_req_ids={"req-b"},
        )
        with self.assertRaisesRegex(RuntimeError, "get_transfer_results"):
            conn.get_finished(set())

    def test_build_connector_worker_meta_drains_state(self):
        conn = self._make_worker_connector()
        self.assertIsNone(conn.build_connector_worker_meta())
        conn._fenced_jobs = {7: 1}
        conn._completed_jobs = {3: 1}
        meta = conn.build_connector_worker_meta()
        self.assertEqual(meta.fenced_jobs, {7: 1})
        self.assertEqual(meta.completed_jobs, {3: 1})
        self.assertIsNone(conn.build_connector_worker_meta())

    def test_worker_metadata_aggregation_sums_both_channels(self):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
        )

        a = RaidenOffloadingWorkerMetadata(completed_jobs={3: 1}, fenced_jobs={7: 1})
        b = RaidenOffloadingWorkerMetadata(
            completed_jobs={3: 1, 4: 1}, fenced_jobs={7: 1}
        )
        merged = a.aggregate(b)
        self.assertEqual(merged.completed_jobs, {3: 2, 4: 1})
        self.assertEqual(merged.fenced_jobs, {7: 2})


class TestFailureHardening(unittest.TestCase):
    """Drain-suppressed retries and failure handling."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)

    def test_drain_suppresses_save_retry(self):
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.manager.submit_store_job(4, out.keys_to_store, [5])
        # Drain disables retries to prevent re-reading reclaimed source blocks.
        self.store.complete_save(sub_hashes(_key(0)), success=False)
        drained = self.manager.drain_jobs({4})
        self.assertEqual([(fj.job_id, fj.success) for fj in drained], [(4, False)])
        self.assertEqual(len(self.store.calls_named("save")), 1)
        # The save never landed, so the job gives its whole admitted batch back.
        self.assertEqual(
            self.store.calls_named("release")[-1].args[0], sub_hashes(_key(0))
        )
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_failed_load_reports_failure(self):
        seed_host_entries(self.store, _key(0))
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)
        self.manager.prepare_load([_key(0)], _ctx("r1"))
        self.manager.submit_load_job(3, [_key(0)], [10], "r1")
        self.store.complete_load(sub_hashes(_key(0)), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [10])

    def test_failed_save_launch_reports_failure(self):
        self.store.fail_save = True
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.manager.submit_store_job(4, out.keys_to_store, [5])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.job_id, 4)

    def test_failed_load_launch_reports_failure(self):
        seed_host_entries(self.store, _key(0))
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)
        self.store.fail_load = True
        self.manager.prepare_load([_key(0)], _ctx("r1"))
        self.manager.submit_load_job(3, [_key(0)], [10], "r1")
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [10])

    def test_drain_timeout_poisons_inflight_job(self):
        import vllm_torchtpu.offload.raiden_store as rs

        out = self.manager.prepare_store([_key(0)], _ctx())
        self.manager.submit_store_job(4, out.keys_to_store, [5])
        # Timed-out drain poisons in-flight jobs to prevent committing corrupted bytes.
        with patch.object(rs, "_DRAIN_TIMEOUT_S", 0.01):
            self.assertEqual(self.manager.drain_jobs({4}), [])
            # Subsequent drains on already-poisoned jobs return immediately.
            self.assertEqual(self.manager.drain_jobs({4}), [])
        self.assertTrue(self.manager.is_job_launched(4))

        # Poisoned jobs finalize as terminal failures even if hardware reports success.
        releases_before = len(self.store.calls_named("release"))
        self.store.complete_save(sub_hashes(_key(0)))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.job_id, 4)
        # The hardware save landed and spent every pin, so a poisoned job that
        # reports failure still has nothing to give back.
        self.assertEqual(len(self.store.calls_named("release")), releases_before)
        self.assertEqual(self.store.pinned_hashes(), {})
        # Verify poisoned job finalizes exactly once.
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.assertFalse(self.manager.has_pending_work())


class TestMixedBatchesAndRecovery(unittest.TestCase):
    """Sub-hash classification at submit time: pre-existing HOST entries
    (recovered across a restart, or committed by a partially failed earlier
    save) are locked but never re-saved — raiden's save() rejects the whole
    launch if any hash is not HBM status."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)

    def test_mixed_batch_saves_only_new_sub_hashes(self):
        batch = sub_hashes(_key(0))
        # Simulate partial residency where subset of sub-blocks already committed.
        for h in batch[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(0)])
        self.manager.submit_store_job(7, [_key(0)], [5])
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], batch[2:])
        self.store.complete_save(batch[2:])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        # The saved sub-hashes spent their pins; cleanup gives back exactly
        # the pre-existing HOST entries the admission pinned in place.
        self.assertEqual(self.store.calls_named("release")[-1].args[0], batch[:2])
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(self.manager.lookup(_key(0), _ctx()), LookupResult.HIT)

    def test_all_host_batch_finishes_without_save(self):
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(0)])
        # The whole batch becomes host-resident between the offer and the
        # submit (recovered across a restart, or committed by a partially
        # failed earlier save); submit pins it in place and finishes without
        # issuing a DMA save.
        seed_host_entries(self.store, _key(0))
        self.manager.submit_store_job(7, out.keys_to_store, [5])
        self.assertEqual(self.store.calls_named("save"), [])
        self.assertEqual(
            self.store.calls_named("release")[-1].args[0], sub_hashes(_key(0))
        )
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertFalse(self.manager.has_pending_work())
        # The directory probe sees them host-resident, so a second offer of
        # the same key is skipped.
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [])


class TestPostAdmissionClassification(unittest.TestCase):
    """A post-admission lookup decides which sub-hashes of the pinned batch
    this admission inserted (and must save), and displaced keys are
    rediscovered by directory probes rather than eviction events."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)

    def _store_key(self, key, device_block, job_id):
        out = self.manager.prepare_store([key], _ctx())
        self.manager.submit_store_job(job_id, out.keys_to_store, [device_block])

    def test_lookup_classification_saves_only_new_sub_hashes(self):
        batch = sub_hashes(_key(0))
        for h in batch[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        self._store_key(_key(0), 5, 7)
        (call,) = self.store.calls_named("insert")
        self.assertEqual(call.args[0], batch)
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], batch[2:])

        self.store.complete_save(batch[2:])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)

    def test_remote_sub_hashes_are_resident_and_not_saved(self):
        batch = sub_hashes(_key(0))
        for h in batch[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.REMOTE)
        self._store_key(_key(0), 5, 7)
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], batch[2:])

    def test_fully_remote_key_is_not_offered(self):
        for h in sub_hashes(_key(0)):
            self.store.entries[h] = _Entry(status=FakeBlockStatus.REMOTE)
        out = self.manager.prepare_store([_key(0)], _ctx())
        self.assertEqual(out.keys_to_store, [])

    def test_foreign_hbm_binding_fails_closed(self):
        batch = sub_hashes(_key(0))
        # An HBM entry bound to a device block this job did not supply breaks
        # the connector's invariants; the job must fail, not guess.
        self.store.entries[batch[0]] = _Entry(
            status=FakeBlockStatus.HBM, device_block_id=99
        )
        self._store_key(_key(0), 5, 7)
        self.assertEqual(self.store.calls_named("save"), [])
        self.assertEqual(self.store.calls_named("release")[-1].args[0], batch)
        self.assertEqual(self.store.pinned_hashes(), {})
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertFalse(self.manager.has_pending_work())

    def test_displaced_key_rediscovered_by_directory_probe(self):
        seed_host_entries(self.store, _key(1))
        self.assertEqual(
            self.manager.prepare_store([_key(1)], _ctx()).keys_to_store, []
        )
        # Displacement moves the entries to the candidate list, invisible to
        # lookup. No event is emitted; the next prepare_store probe simply
        # re-offers the key.
        displace_entries(self.store, _key(1))
        self.assertEqual(list(self.manager.take_events()), [])
        out = self.manager.prepare_store([_key(1)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(1)])

    def test_candidate_readmission_stores_cleanly(self):
        # The dangerous window: key 1's old entries still sit in the
        # eviction-candidate list when the key is re-offered and re-admitted.
        # Raiden's reclaim erases the stale candidates so the admission
        # inserts fresh HBM entries, and the full batch is saved.
        batch = sub_hashes(_key(1))
        seed_host_entries(self.store, _key(1))
        displace_entries(self.store, _key(1))

        out = self.manager.prepare_store([_key(1)], _ctx())
        self.assertEqual(out.keys_to_store, [_key(1)])
        self.manager.submit_store_job(7, [_key(1)], [5])
        # Reclaimed and re-inserted: fresh pinned HBM entries, old
        # candidates gone.
        for i, h in enumerate(batch):
            entry = self.store.entries[h]
            self.assertFalse(entry.is_candidate)
            self.assertEqual(entry.status, FakeBlockStatus.HBM)
            self.assertEqual(entry.device_block_id, 20 + i)
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], batch)

        self.store.complete_save(batch)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.manager.lookup(_key(1), _ctx()), LookupResult.HIT)


class TestRemoteReadFlow(unittest.TestCase):
    """Cross-instance receiver flow against the fake registry."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_global_manager(self.store)

    def test_remote_hit_requires_global_enabled(self):
        seed_global_entries(self.store, _key(1))
        local_manager = make_manager(self.store)
        self.assertEqual(local_manager.lookup(_key(1), _ctx()), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(_key(1), _ctx()), LookupResult.HIT)

    def test_on_schedule_end_drops_unconsumed_remote_slices(self):
        # A remote HIT whose request never reaches prepare_load (aborted, or
        # declined by the scheduler) must not leave its peer slices stashed
        # past the step: they would accumulate forever and a stale slice
        # could later be handed to read_remote.
        from vllm.v1.kv_offload.base import ScheduleEndContext

        key = _key(1)
        seed_global_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.assertTrue(self.manager._remote_slices)

        self.manager.on_schedule_end(
            ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
        )
        self.assertEqual(self.manager._remote_slices, {})

        # A retried request re-runs lookup and repopulates the stash.
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.assertTrue(self.manager._remote_slices)

    def test_registry_down_degrades_to_local_only(self):
        seed_global_entries(self.store, _key(1))
        seed_host_entries(self.store, _key(2))
        self.store.registry_down = True
        self.assertEqual(self.manager.lookup(_key(1), _ctx()), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(_key(2), _ctx()), LookupResult.HIT)

    def test_receiver_flow_end_to_end(self):
        key = _key(1)
        seed_global_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)

        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        # A peer read borrows nothing here: no admission, no local entry, no
        # pin. The peer slice is simply carried to the submit.
        self.assertEqual(self.store.calls_named("insert"), [])
        for h in sub_hashes(key):
            self.assertNotIn(h, self.store.entries)

        self.manager.submit_load_job(7, [key], [5], "req")
        # Pure remote prefix dispatches read_remote directly without local load.
        self.assertEqual(self.store.calls_named("load"), [])
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], sub_hashes(key))
        self.assertEqual(rr.args[2], [20, 21, 22, 23])
        self.assertTrue(all(sl.status == FakeBlockStatus.REMOTE for sl in rr.args[1]))
        self.assertTrue(self.manager.has_pending_work())
        self.assertEqual(self.manager.poll_finished_jobs(), [])

        # Concurrent lookup for in-flight fetch returns HIT_PENDING
        # without duplicate read.
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT_PENDING)

        self.store.complete_remote_read(sub_hashes(key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(finished_job.req_id, "req")
        # The bytes landed in the destination device blocks and nowhere else:
        # a peer read leaves no local entry and nothing pinned, so the key is
        # still found only through the registry.
        for h in sub_hashes(key):
            self.assertNotIn(h, self.store.entries)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.assertFalse(self.manager.has_pending_work())

    def test_mixed_local_and_remote_job(self):
        local_key, remote_key = _key(1), _key(2)
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, remote_key)
        self.assertEqual(self.manager.lookup(local_key, _ctx()), LookupResult.HIT)
        self.assertEqual(self.manager.lookup(remote_key, _ctx()), LookupResult.HIT)
        spec = self.manager.prepare_load([local_key, remote_key], _ctx())
        self.assertTrue(spec.pinned)

        self.manager.submit_load_job(7, [local_key, remote_key], [5, 6], "req")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (sub_hashes(local_key), [20, 21, 22, 23]))
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], sub_hashes(remote_key))
        self.assertEqual(rr.args[2], [24, 25, 26, 27])

        # Mixed local and remote fetches wait until all sub-hashes resolve.
        self.store.complete_load(sub_hashes(local_key))
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(sub_hashes(remote_key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)

    def test_remote_reads_group_interleaved_sub_hashes_by_peer(self):
        local_key, remote_key = _key(1), _key(2)
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, remote_key)
        remote_hashes = sub_hashes(remote_key)
        # Each slice carries its own id object; equal ids name the same peer.
        for i, sub_hash in enumerate(remote_hashes):
            self.store.global_entries[sub_hash].raiden_id = FakeRaidenId(
                data_replica_idx=i % 2
            )
        for key in (local_key, remote_key):
            self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load([local_key, remote_key], _ctx())
        self.manager.submit_load_job(7, [local_key, remote_key], [5, 6], "req")

        first, second = self.store.calls_named("read_remote")
        self.assertEqual(first.args[0], remote_hashes[::2])
        self.assertEqual(first.args[2], [24, 26])
        self.assertEqual(second.args[0], remote_hashes[1::2])
        self.assertEqual(second.args[2], [25, 27])
        self.assertEqual(
            self.manager.lookup(remote_key, _ctx()), LookupResult.HIT_PENDING
        )

        self.store.complete_remote_read(second.args[0])
        self.store.complete_load(sub_hashes(local_key))
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(first.args[0])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(self.manager._hash_to_admission, {})
        self.assertFalse(self.manager.has_pending_work())

    def test_later_peer_launch_failure_waits_for_started_transfers(self):
        keys = [_key(i) for i in range(1, 5)]
        seed_host_entries(self.store, keys[0])
        peers = [FakeRaidenId(job_replica_id=str(i)) for i in range(3)]
        for key, peer in zip(keys[1:], peers):
            seed_global_entries(self.store, key, raiden_id=peer)
        for key in keys:
            self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load(keys, _ctx())
        self.store.fail_read_remote_peers.add(peers[1])
        self.manager.submit_load_job(7, keys, [5, 6, 7, 8], "req")

        # The first peer's read launched; the second peer's was refused, so
        # the third peer's was never tried.
        self.assertEqual(len(self.store.calls_named("read_remote")), 2)
        self.assertEqual(self.store._remote_reading, sub_hashes(keys[1]))
        self.assertEqual(
            self.manager._admissions[7].pending,
            set(sub_hashes(keys[0]) + sub_hashes(keys[1])),
        )
        self.assertEqual(
            set(self.manager._admissions[7].failed_sub_hashes),
            set(sub_hashes(keys[2]) + sub_hashes(keys[3])),
        )
        # The open job holds the keys it never read too.
        for key in keys[1:]:
            self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT_PENDING)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_load(sub_hashes(keys[0]))
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(sub_hashes(keys[1]))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5, 6, 7, 8])
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(self.manager._hash_to_admission, {})
        self.assertFalse(self.manager.has_pending_work())
        self.assertEqual(self.manager.poll_finished_jobs(), [])

    def test_remote_failure_waits_for_other_peer(self):
        keys = [_key(1), _key(2)]
        for i, key in enumerate(keys):
            seed_global_entries(
                self.store, key, raiden_id=FakeRaidenId(job_replica_id=str(i))
            )
            self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load(keys, _ctx())
        self.manager.submit_load_job(7, keys, [5, 6], "req")

        self.store.complete_remote_read(sub_hashes(keys[0]), success=False)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.assertTrue(self.manager.has_pending_work())
        self.store.complete_remote_read(sub_hashes(keys[1]))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5, 6])
        self.assertEqual(self.manager._hash_to_admission, {})
        self.assertFalse(self.manager.has_pending_work())

    def test_remote_failure_leaves_nothing_behind(self):
        key = _key(1)
        seed_global_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx())
        self.manager.submit_load_job(7, [key], [5], "req")

        self.store.complete_remote_read(sub_hashes(key), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5])
        # A peer read records nothing locally either way, and the registry
        # still names the owner, so the next lookup finds it again.
        for h in sub_hashes(key):
            self.assertNotIn(h, self.store.entries)
            self.assertIn(h, self.store.global_entries)

    def test_vanished_sub_block_fails_job_cleanly(self):
        # A sub-hash that is neither resident nor a peer's — evicted since the
        # lookup that reported the hit — fails the whole job before any
        # transfer, and the pins taken for the rest are handed back.
        local_key, remote_key = _key(1), _key(2)
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, remote_key)
        self.manager.lookup(local_key, _ctx())
        self.manager.lookup(remote_key, _ctx())
        for h in sub_hashes(remote_key):
            self.manager._remote_slices.pop(h)
        spec = self.manager.prepare_load([local_key, remote_key], _ctx())
        self.assertFalse(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.manager.submit_load_job(
            7, [local_key, remote_key], [5, 6], "req", pinned=spec.pinned
        )
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5, 6])
        self.assertEqual(self.store.calls_named("read_remote"), [])

    def test_read_remote_launch_failure_after_local_load(self):
        local_key, remote_key = _key(1), _key(2)
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, remote_key)
        self.manager.lookup(local_key, _ctx())
        self.manager.lookup(remote_key, _ctx())
        self.manager.prepare_load([local_key, remote_key], _ctx())
        self.store.fail_read_remote = True
        self.manager.submit_load_job(7, [local_key, remote_key], [5, 6], "req")
        # Local load in-flight delays failure cleanup until transfer resolves.
        self.assertTrue(self.manager.has_pending_work())
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_load(sub_hashes(local_key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5, 6])
        # The peer read left nothing local to clean up, and the HOST entries
        # the local load spent its pins on are untouched.
        for h in sub_hashes(remote_key):
            self.assertNotIn(h, self.store.entries)
        for h in sub_hashes(local_key):
            self.assertEqual(self.store.entries[h].status, FakeBlockStatus.HOST)
            self.assertEqual(self.store.entries[h].pin_count, 0)
        self.assertEqual(self.manager.lookup(local_key, _ctx()), LookupResult.HIT)

    def test_read_remote_launch_failure_cleans_up(self):
        key = _key(1)
        seed_global_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx())
        self.store.fail_read_remote = True
        self.manager.submit_load_job(7, [key], [5], "req")
        # Immediate terminal failure; a peer read left nothing local behind.
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5])
        for h in sub_hashes(key):
            self.assertNotIn(h, self.store.entries)
            self.assertIn(h, self.store.global_entries)

    def test_request_is_not_offered_a_peer_read_whose_launch_failed_again(self):
        # The registry still names the peer after a failed launch.
        key = _key(1)
        seed_global_entries(self.store, key)
        self.manager.on_new_request(_ctx("r1"))
        self.assertEqual(self.manager.lookup(key, _ctx("r1")), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx("r1"))
        self.store.fail_read_remote = True
        self.manager.submit_load_job(7, [key], [5], "r1")
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(self.manager.lookup(key, _ctx("r1")), LookupResult.MISS)
        self.assertEqual(self.manager.lookup(key, _ctx("r2")), LookupResult.HIT)

    def test_mixed_job_marks_only_the_peer_keys_whose_read_failed(self):
        # The local key precedes the failed peer key in the same KV cache
        # group, so it stays loadable.
        local_key, remote_key = (_group_key(n, group_idx=0) for n in (1, 2))
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, remote_key)
        self.manager.on_new_request(_ctx("r1"))
        self.manager.lookup(local_key, _ctx("r1"))
        self.manager.lookup(remote_key, _ctx("r1"))
        self.manager.prepare_load([local_key, remote_key], _ctx("r1"))
        self.manager.submit_load_job(7, [local_key, remote_key], [5, 6], "r1")
        self.store.complete_load(sub_hashes(local_key))
        self.store.complete_remote_read(sub_hashes(remote_key), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(self.manager.lookup(local_key, _ctx("r1")), LookupResult.HIT)
        self.assertEqual(self.manager.lookup(remote_key, _ctx("r1")), LookupResult.MISS)

    def _store_during_peer_read(self, read_first):
        # Request B reads `key` from a peer. Request A then stores the same
        # key: a peer read leaves no local entry, so A's prepare_store offers
        # it. Whatever order the two transfers land in, B's load must finish.
        key, other = _key(1), _key(2)
        seed_global_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx("B")), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx("B"))
        self.manager.submit_load_job(7, [key], [5], "B")
        out = self.manager.prepare_store([key, other], _ctx("A"))
        self.assertEqual(out.keys_to_store, [key, other])
        self.manager.submit_store_job(8, [key, other], [6, 9])
        # Only the key no load holds is admitted and saved.
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], sub_hashes(other))
        for h in sub_hashes(key):
            self.assertNotIn(h, self.store.entries)

        landings = [
            lambda: self.store.complete_remote_read(sub_hashes(key)),
            lambda: self.store.complete_save(sub_hashes(other)),
        ]
        finished = {}
        for land in landings if read_first else landings[::-1]:
            land()
            for job in self.manager.poll_finished_jobs():
                finished[job.job_id] = job
        self.assertEqual(sorted(finished), [7, 8])
        self.assertTrue(finished[7].success)
        self.assertEqual(finished[7].req_id, "B")
        self.assertTrue(finished[8].success)
        self.assertFalse(self.manager.has_pending_work())
        self.assertEqual(self.manager._inflight_store_keys, set())
        self.assertEqual(self.manager._hash_to_admission, {})

    def test_store_of_key_under_peer_read_read_lands_first(self):
        self._store_during_peer_read(read_first=True)

    def test_store_of_key_under_peer_read_save_lands_first(self):
        self._store_during_peer_read(read_first=False)

    def test_store_of_only_keys_under_peer_read_finishes_without_save(self):
        key = _key(1)
        seed_global_entries(self.store, key)
        self.manager.lookup(key, _ctx("B"))
        self.manager.prepare_load([key], _ctx("B"))
        self.manager.submit_load_job(7, [key], [5], "B")
        self.manager.prepare_store([key], _ctx("A"))
        self.manager.submit_store_job(8, [key], [6])
        self.assertEqual(self.store.calls_named("insert"), [])
        self.assertEqual(self.store.calls_named("save"), [])
        (store_job,) = self.manager.poll_finished_jobs()
        self.assertEqual((store_job.job_id, store_job.success), (8, True))
        self.store.complete_remote_read(sub_hashes(key))
        (load_job,) = self.manager.poll_finished_jobs()
        self.assertEqual((load_job.job_id, load_job.success), (7, True))

    def test_stale_stash_degenerates_to_local_load(self):
        # Keys promoted to local before prepare_load are routed to load() instead of
        # read_remote().
        key = _key(1)
        seed_global_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        # Concurrent fetch promoted key to HOST status.
        for h in sub_hashes(key):
            self.store.global_entries.pop(h)
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        self.manager.submit_load_job(7, [key], [5], "req")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (sub_hashes(key), [20, 21, 22, 23]))
        self.assertEqual(self.store.calls_named("read_remote"), [])


class TestRemoteLanding(unittest.TestCase):
    """A peer read reserves no local capacity and admits nothing, so it can
    neither displace a local entry nor emit an offloading event."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_global_manager(self.store)
        seed_global_entries(self.store, _key(2))
        self.assertEqual(self.manager.lookup(_key(2), _ctx()), LookupResult.HIT)

    def test_peer_read_admits_nothing_locally(self):
        seed_host_entries(self.store, _key(3))
        resident_before = dict(self.store.entries)
        spec = self.manager.prepare_load([_key(2)], _ctx("r1"))
        self.assertTrue(spec.pinned)
        self.assertEqual(self.store.calls_named("insert"), [])
        self.manager.submit_load_job(7, [_key(2)], [5], "r1")
        self.assertEqual(list(self.manager.take_events()), [])
        self.store.complete_remote_read(sub_hashes(_key(2)))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        # Nothing admitted, nothing displaced, nothing pinned.
        self.assertEqual(set(self.store.entries), set(resident_before))
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(list(self.manager.take_events()), [])


class TestStorageTierLookups(unittest.TestCase):
    """A store with a storage tier answers past the first host-pool miss from
    storage. Those SHARED_STORAGE hits hold no pin: they are read back with
    read_remote like a peer's block, and never pass for host-pool hits."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        # No global registry: the storage tier answers regardless.
        self.manager = make_manager(self.store)

    def test_storage_only_key_is_hit_and_read_from_storage(self):
        key = _key(0)
        batch = sub_hashes(key)
        seed_storage_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {})

        self.manager.submit_load_job(7, [key], [5], "req")
        self.assertEqual(self.store.calls_named("load"), [])
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], batch)
        self.assertEqual(
            [sl.status for sl in rr.args[1]], [FakeBlockStatus.SHARED_STORAGE] * 4
        )
        self.assertEqual(rr.args[2], [20, 21, 22, 23])
        self.store.complete_remote_read(batch)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        # A storage read held no pin, so nothing is released or left pinned.
        self.assertEqual(self.store.calls_named("release"), [])
        self.assertEqual(self.store.pinned_hashes(), {})

        # Raiden published the recalled blocks into host DRAM: the next load
        # of the key is a local one.
        self.store.calls.clear()
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx())
        self.manager.submit_load_job(8, [key], [6], "req2")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (batch, [24, 25, 26, 27]))
        self.assertEqual(self.store.calls_named("read_remote"), [])

    def test_host_prefix_with_storage_remainder_is_one_job(self):
        key = _key(0)
        batch = sub_hashes(key)
        for h in batch[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        seed_storage_entries(self.store, key)
        # Every sub-hash is answered, two by the host pool, two by storage.
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {h: 1 for h in batch[:2]})

        self.manager.submit_load_job(7, [key], [5], "req")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (batch[:2], [20, 21]))
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], batch[2:])
        self.assertEqual(rr.args[2], [22, 23])
        self.store.complete_load(batch[:2])
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(batch[2:])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_lookup_is_pending_while_storage_read_in_flight(self):
        key = _key(0)
        seed_storage_entries(self.store, key)
        self.manager.lookup(key, _ctx())
        self.manager.prepare_load([key], _ctx())
        self.manager.submit_load_job(7, [key], [5], "req")
        # A second request must not launch a racing read of the same hashes.
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT_PENDING)
        self.store.complete_remote_read(sub_hashes(key))
        self.manager.poll_finished_jobs()
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)

    def test_store_of_key_under_storage_read_is_left_to_the_read(self):
        # prepare_store re-offers a storage-only key on purpose, so a store can
        # reach a key whose storage read is still in flight. The read keeps its
        # completions, and on landing publishes the key into the host pool.
        key, other = _key(0), _key(1)
        seed_storage_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx("B")), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx("B"))
        self.manager.submit_load_job(7, [key], [5], "B")
        out = self.manager.prepare_store([key, other], _ctx("A"))
        self.assertEqual(out.keys_to_store, [key, other])
        self.manager.submit_store_job(8, [key, other], [6, 9])
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], sub_hashes(other))

        self.store.complete_remote_read(sub_hashes(key))
        self.store.complete_save(sub_hashes(other))
        finished = {job.job_id: job for job in self.manager.poll_finished_jobs()}
        self.assertEqual(sorted(finished), [7, 8])
        self.assertTrue(finished[7].success)
        self.assertEqual(finished[7].req_id, "B")
        self.assertTrue(finished[8].success)
        self.assertFalse(self.manager.has_pending_work())
        self.assertEqual(self.manager._hash_to_admission, {})
        for h in sub_hashes(key):
            self.assertEqual(self.store.entries[h].status, FakeBlockStatus.HOST_AND_HBM)

    def test_storage_read_failure_fails_job_holding_nothing(self):
        key = _key(0)
        seed_storage_entries(self.store, key)
        self.manager.lookup(key, _ctx())
        self.manager.prepare_load([key], _ctx())
        self.manager.submit_load_job(7, [key], [5], "req")
        self.store.complete_remote_read(sub_hashes(key), success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5])
        self.assertEqual(self.store.calls_named("release"), [])
        self.assertEqual(self.store.entries, {})
        self.assertFalse(self.manager.has_pending_work())

    def test_storage_read_launch_failure_waits_for_local_load(self):
        # The local load launched; the storage read did not. The job stays
        # open until the local load resolves, then fails once, owing nothing.
        self.store.fail_storage_read = True
        key = _key(0)
        batch = sub_hashes(key)
        for h in batch[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        seed_storage_entries(self.store, key)
        self.manager.lookup(key, _ctx())
        self.manager.prepare_load([key], _ctx())
        self.manager.submit_load_job(7, [key], [5], "req")
        self.assertEqual(len(self.store.calls_named("load")), 1)
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.assertTrue(self.manager.is_job_launched(7))
        self.store.complete_load(batch[:2])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5])
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_storage_only_key_is_still_offered_for_store(self):
        # A key still storage-only at store time was recomputed (its read
        # failed, or its recall found no host room); storing it again puts it
        # back in host DRAM and rewrites its files.
        key = _key(0)
        seed_storage_entries(self.store, key)
        out = self.manager.prepare_store([key], _ctx())
        self.assertEqual(out.keys_to_store, [key])
        self.manager.submit_store_job(7, [key], [5])
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], sub_hashes(key))
        self.store.complete_save(sub_hashes(key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_host_prefix_with_storage_remainder_stores_the_remainder(self):
        key = _key(0)
        batch = sub_hashes(key)
        for h in batch[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        seed_storage_entries(self.store, key)
        out = self.manager.prepare_store([key], _ctx())
        self.assertEqual(out.keys_to_store, [key])
        self.manager.submit_store_job(7, [key], [5])
        (save,) = self.store.calls_named("save")
        self.assertEqual(save.args[0], batch[2:])

    def test_touch_does_not_release_storage_hits(self):
        # h0 has left the host pool; h1 is still there, pinned by an
        # in-flight job; storage has all four. The store answers h0..h3 from
        # storage without asking the host pool about h1, so releasing what
        # the lookup returned would take the job's pin on h1.
        key = _key(0)
        batch = sub_hashes(key)
        self.store.entries[batch[1]] = _Entry(status=FakeBlockStatus.HOST, pin_count=1)
        seed_storage_entries(self.store, key)
        self.manager.touch([key], _ctx())
        self.assertEqual(self.store.calls_named("release"), [])
        self.assertEqual(self.store.pinned_hashes(), {batch[1]: 1})

    def test_touch_releases_only_host_pool_hits(self):
        key = _key(0)
        batch = sub_hashes(key)
        self.store.entries[batch[0]] = _Entry(status=FakeBlockStatus.HOST)
        self.store.entries[batch[2]] = _Entry(status=FakeBlockStatus.HOST, pin_count=1)
        seed_storage_entries(self.store, key)
        self.manager.touch([key], _ctx())
        (release,) = self.store.calls_named("release")
        self.assertEqual(release.args[0], batch[:1])
        self.assertEqual(self.store.pinned_hashes(), {batch[2]: 1})

    def test_prepare_load_reads_evicted_tail_from_storage(self):
        # lookup() found the key whole in the host pool; by prepare_load its
        # tail has been evicted and survives only in storage. The stash has
        # nothing for it, but prepare_load's own lookup found it in storage,
        # so the tail is read from there instead of failing the job.
        key = _key(0)
        batch = sub_hashes(key)
        seed_host_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        for h in batch[2:]:
            del self.store.entries[h]
        seed_storage_entries(self.store, key)
        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {h: 1 for h in batch[:2]})
        self.manager.submit_load_job(3, [key], [10], "req")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (batch[:2], [40, 41]))
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], batch[2:])
        self.assertEqual(rr.args[2], [42, 43])
        self.store.complete_load(batch[:2])
        self.store.complete_remote_read(batch[2:])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_prepare_load_gap_in_every_tier_fails_cleanly(self):
        # The tail left the host pool and storage has only part of it: the
        # sub-hash neither tier holds fails the job before any transfer,
        # holding nothing.
        key = _key(0)
        batch = sub_hashes(key)
        seed_host_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        for h in batch[2:]:
            del self.store.entries[h]
        self.store.storage_entries.add(batch[2])
        spec = self.manager.prepare_load([key], _ctx())
        self.assertFalse(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.manager.submit_load_job(3, [key], [10], "req", pinned=spec.pinned)
        self.assertEqual(self.store.calls_named("load"), [])
        self.assertEqual(self.store.calls_named("read_remote"), [])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [10])

    def test_failed_save_is_terminal(self):
        # With a storage tier raiden drops a failed save's pin, so it refuses
        # the retry's save() and the job fails at once, owing nothing back.
        self.store.failed_save_drops_pin = True
        key = _key(0)
        batch = sub_hashes(key)
        out = self.manager.prepare_store([key], _ctx())
        self.manager.submit_store_job(7, out.keys_to_store, [5])
        self.store.complete_save(batch, success=False)
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        retry = self.store.calls_named("save")[-1]
        self.assertEqual(retry.args[0], batch)
        self.assertEqual(len(self.store.calls_named("save")), 2)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertFalse(self.manager.has_pending_work())
        self.assertEqual(self.manager.prepare_store([key], _ctx()).keys_to_store, [key])


class TestLocalOnlyLookup(unittest.TestCase):
    """`lookup(..., local_only=True)` answers as the scheduler's tier-warmth
    probe does.

    It does not ask the global registry, so a peer's block is a miss. It counts
    a storage-tier block, which the store answers for in the same lookup and a
    load would read. It stashes nothing for a `prepare_load` that the probe
    never makes.
    """

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_global_manager(self.store)

    def _probe_enable_global_flags(self) -> list[bool]:
        return [call.args[1] for call in self.store.calls_named("lookup")]

    def test_peer_block_is_miss_and_registry_is_not_asked(self):
        key = _key(1)
        seed_global_entries(self.store, key)
        self.assertEqual(
            self.manager.lookup(key, _ctx(), local_only=True), LookupResult.MISS
        )
        self.assertEqual(self._probe_enable_global_flags(), [False])
        self.assertEqual(self.manager._remote_slices, {})
        # The default lookup of the same key still reaches the peer.
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.assertEqual(self._probe_enable_global_flags(), [False, True])
        self.assertTrue(self.manager._remote_slices)

    def test_storage_tier_block_is_hit_and_stashes_nothing(self):
        key = _key(2)
        seed_storage_entries(self.store, key)
        self.assertEqual(
            self.manager.lookup(key, _ctx(), local_only=True), LookupResult.HIT
        )
        self.assertEqual(self._probe_enable_global_flags(), [False])
        self.assertEqual(self.manager._remote_slices, {})
        self.assertEqual(self.store.pinned_hashes(), {})
        # The default lookup of the same key stashes the storage slices for
        # the load it prepares.
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.assertTrue(self.manager._remote_slices)

    def test_host_prefix_with_storage_remainder_is_hit(self):
        key = _key(3)
        for h in sub_hashes(key)[:2]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        seed_storage_entries(self.store, key)
        self.assertEqual(
            self.manager.lookup(key, _ctx(), local_only=True), LookupResult.HIT
        )
        self.assertEqual(self.manager._remote_slices, {})

    def test_storage_block_with_a_read_in_flight_is_hit_pending(self):
        key = _key(5)
        seed_storage_entries(self.store, key)
        self.manager._hash_to_admission[sub_hashes(key)[0]] = object()
        self.assertEqual(
            self.manager.lookup(key, _ctx(), local_only=True),
            LookupResult.HIT_PENDING,
        )

    def test_host_pool_hit_needs_no_req_context_and_takes_no_pin(self):
        key = _key(4)
        seed_host_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, local_only=True), LookupResult.HIT)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(self.manager._remote_slices, {})


class TestProbeWarmChunks(unittest.TestCase):
    """`probe_warm_chunks(keys)` is the scheduler's tier-warmth probe for a run
    of chunk keys: the leading keys a load could serve now or soon, from one
    store call per run instead of one per key, never asking the registry,
    pinning or stashing.
    """

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_global_manager(self.store)

    def _lookups(self):
        return self.store.calls_named("lookup")

    def _assert_probe_only(self):
        self.assertTrue(all(call.args[1] is False for call in self._lookups()))
        self.assertTrue(all(call.args[2] is False for call in self._lookups()))
        self.assertEqual(self.manager._remote_slices, {})
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_host_then_storage_run_is_one_store_call(self):
        keys = [_key(i) for i in range(6)]
        for key in keys[:2]:
            seed_host_entries(self.store, key)
        for key in keys[2:5]:
            seed_storage_entries(self.store, key)
        self.assertEqual(self.manager.probe_warm_chunks(keys), 5)
        self.assertEqual(len(self._lookups()), 1)
        self.assertEqual(
            self._lookups()[0].args[0], [h for k in keys for h in sub_hashes(k)]
        )
        self._assert_probe_only()

    def test_storage_only_session_is_counted(self):
        keys = [_key(i) for i in range(4)]
        for key in keys:
            seed_storage_entries(self.store, key)
        self.assertEqual(self.manager.probe_warm_chunks(keys), 4)
        self.assertEqual(len(self._lookups()), 1)
        self._assert_probe_only()

    def test_stops_at_the_first_missing_or_partial_key(self):
        keys = [_key(i) for i in range(4)]
        seed_host_entries(self.store, keys[0])
        seed_host_entries(self.store, keys[1])
        # Key 2 lacks one sub-hash; key 3 is whole but comes after it.
        seed_host_entries(self.store, keys[2])
        del self.store.entries[sub_hashes(keys[2])[3]]
        seed_host_entries(self.store, keys[3])
        self.assertEqual(self.manager.probe_warm_chunks(keys), 2)

    def test_keys_with_a_save_in_flight_count_without_a_store_call(self):
        keys = [_key(i) for i in range(4)]
        seed_host_entries(self.store, keys[0])
        self.manager._inflight_store_keys.update(keys[1:3])
        seed_host_entries(self.store, keys[3])
        self.assertEqual(self.manager.probe_warm_chunks(keys), 4)
        # Keys 0 and 3 are asked about, one store call each; keys 1-2 are not.
        self.assertEqual(
            [call.args[0] for call in self._lookups()],
            [sub_hashes(keys[0]), sub_hashes(keys[3])],
        )

    def test_hbm_entries_count_only_with_a_save_in_flight(self):
        keys = [_key(0), _key(1)]
        for key in keys:
            for h in sub_hashes(key):
                self.store.entries[h] = _Entry(status=FakeBlockStatus.HBM)
        for h in sub_hashes(keys[0]):
            self.manager._hash_to_admission[h] = object()
        # Key 0: a save in flight (HIT_PENDING). Key 1: residue of a failed
        # save (MISS), which ends the count.
        self.assertEqual(self.manager.probe_warm_chunks(keys), 1)

    def test_peer_blocks_do_not_count(self):
        keys = [_key(0), _key(1)]
        seed_host_entries(self.store, keys[0])
        seed_global_entries(self.store, keys[1])
        self.assertEqual(self.manager.probe_warm_chunks(keys), 1)
        self._assert_probe_only()

    def test_empty_run_asks_nothing(self):
        self.assertEqual(self.manager.probe_warm_chunks([]), 0)
        self.assertEqual(self._lookups(), [])

    def test_matches_per_key_local_only_lookups(self):
        # Random tier layouts: the probe counts the same leading keys as
        # per-key local-only lookups, except a host-pool block past a
        # storage-tier miss (storage files pruned while the host pool kept
        # the block), which the layouts here never produce.
        rng = random.Random(1234)
        for trial in range(200):
            store = FakeKVCacheStore()
            manager = make_global_manager(store)
            keys = [b"t%03d_" % trial + _key(i) for i in range(8)]
            for key in keys:
                tier = rng.choice(
                    ["host", "host", "storage", "both", "none", "inflight"]
                )
                if tier in ("host", "both"):
                    seed_host_entries(store, key)
                if tier in ("storage", "both", "host"):
                    # Every completed save is also written to the storage tier.
                    seed_storage_entries(store, key)
                if tier == "inflight":
                    manager._inflight_store_keys.add(key)
            expected = 0
            for key in keys:
                if manager.lookup(key, local_only=True) not in (
                    LookupResult.HIT,
                    LookupResult.HIT_PENDING,
                ):
                    break
                expected += 1
            self.assertEqual(manager.probe_warm_chunks(keys), expected, trial)
            self.assertEqual(manager._remote_slices, {})


class TestStorageTierRemoteReads(unittest.TestCase):
    """prepare_load when the storage tier also holds blocks the registry
    names on a peer."""

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_global_manager(self.store)

    def test_stored_remote_key_is_read_from_peer(self):
        key = _key(1)
        seed_global_entries(self.store, key)
        seed_storage_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.store.calls.clear()

        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        # One lookup: the storage run is taken from the stash in one pass,
        # not re-checked against storage once per sub-hash.
        self.assertEqual(len(self.store.calls_named("lookup")), 1)
        self.assertEqual(self.store.pinned_hashes(), {})

        self.manager.submit_load_job(7, [key], [5], "req")
        self.assertEqual(self.store.calls_named("load"), [])
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], sub_hashes(key))
        self.assertEqual(rr.args[2], [20, 21, 22, 23])
        self.store.complete_remote_read(sub_hashes(key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_mixed_local_and_stored_remote_job(self):
        local_key, remote_key = _key(1), _key(2)
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, remote_key)
        seed_storage_entries(self.store, remote_key)
        self.assertEqual(self.manager.lookup(local_key, _ctx()), LookupResult.HIT)
        self.assertEqual(self.manager.lookup(remote_key, _ctx()), LookupResult.HIT)
        spec = self.manager.prepare_load([local_key, remote_key], _ctx())
        self.assertTrue(spec.pinned)
        # Only the host-pool hits are pinned.
        self.assertEqual(
            self.store.pinned_hashes(), {h: 1 for h in sub_hashes(local_key)}
        )

        self.manager.submit_load_job(7, [local_key, remote_key], [5, 6], "req")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (sub_hashes(local_key), [20, 21, 22, 23]))
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], sub_hashes(remote_key))
        self.assertEqual(rr.args[2], [24, 25, 26, 27])
        self.store.complete_load(sub_hashes(local_key))
        self.store.complete_remote_read(sub_hashes(remote_key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_storage_run_resumes_at_first_unstashed_sub_hash(self):
        # h0 is a peer's; h1..h3 are resident here; storage has all four.
        # Past the host-pool miss on h0 the store answers h0..h3 from
        # storage. The walk takes h0 from the stash, finds no stash entry for
        # h1, and looks it up again, which finds h1..h3 in the host pool.
        key = _key(1)
        batch = sub_hashes(key)
        seed_global_entries(self.store, key)
        for h in batch[1:]:
            self.store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
        seed_storage_entries(self.store, key)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)

        spec = self.manager.prepare_load([key], _ctx())
        self.assertTrue(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {h: 1 for h in batch[1:]})
        self.manager.submit_load_job(7, [key], [5], "req")
        (ld,) = self.store.calls_named("load")
        self.assertEqual(ld.args, (batch[1:], [21, 22, 23]))
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], batch[:1])
        self.assertEqual(rr.args[2], [20])

    def test_peer_and_storage_reads_share_one_call(self):
        # One job: a peer's key and a storage-only key. The store takes a
        # peer's slices and storage slices in the same read_remote call.
        peer_key, storage_key = _key(1), _key(2)
        seed_global_entries(self.store, peer_key)
        seed_storage_entries(self.store, storage_key)
        self.assertEqual(self.manager.lookup(peer_key, _ctx()), LookupResult.HIT)
        self.assertEqual(self.manager.lookup(storage_key, _ctx()), LookupResult.HIT)
        spec = self.manager.prepare_load([peer_key, storage_key], _ctx())
        self.assertTrue(spec.pinned)
        self.assertEqual(self.store.pinned_hashes(), {})

        self.manager.submit_load_job(7, [peer_key, storage_key], [5, 6], "req")
        self.assertEqual(self.store.calls_named("load"), [])
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], sub_hashes(peer_key) + sub_hashes(storage_key))
        self.assertEqual(
            [sl.status for sl in rr.args[1]],
            [FakeBlockStatus.REMOTE] * 4 + [FakeBlockStatus.SHARED_STORAGE] * 4,
        )
        self.assertEqual(rr.args[2], [20, 21, 22, 23, 24, 25, 26, 27])
        self.store.complete_remote_read(sub_hashes(peer_key))
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(sub_hashes(storage_key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.calls_named("release"), [])
        self.assertEqual(self.store.pinned_hashes(), {})
        # Only the storage blocks were published locally.
        self.assertEqual(set(self.store.entries), set(sub_hashes(storage_key)))

    def test_storage_failure_in_shared_call_fails_job_once(self):
        peer_key, storage_key = _key(1), _key(2)
        seed_global_entries(self.store, peer_key)
        seed_storage_entries(self.store, storage_key)
        self.manager.lookup(peer_key, _ctx())
        self.manager.lookup(storage_key, _ctx())
        self.manager.prepare_load([peer_key, storage_key], _ctx())
        self.manager.submit_load_job(7, [peer_key, storage_key], [5, 6], "req")
        self.store.complete_remote_read(sub_hashes(storage_key), success=False)
        # The peer blocks are still in flight, so the job cannot end yet.
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(sub_hashes(peer_key))
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertFalse(finished_job.success)
        self.assertEqual(finished_job.failed_device_block_ids, [5, 6])
        self.assertEqual(self.store.calls_named("release"), [])
        self.assertEqual(self.store.entries, {})

    def test_two_peers_and_storage_in_one_job_read_per_peer(self):
        # The store takes one peer per read_remote call, plus any storage
        # slices: a job with blocks on two peers and in storage makes two
        # calls, the storage slices going with the first peer's.
        local_key, key_a, storage_key, key_b = (_key(n) for n in range(4))
        seed_host_entries(self.store, local_key)
        seed_global_entries(self.store, key_a)
        seed_storage_entries(self.store, storage_key)
        seed_global_entries(self.store, key_b)
        keys = [local_key, key_a, storage_key, key_b]
        for key in keys:
            self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load(keys, _ctx())
        self.manager.submit_load_job(7, keys, [4, 5, 6, 7], "req")

        first, second = self.store.calls_named("read_remote")
        self.assertEqual(first.args[0], sub_hashes(key_a) + sub_hashes(storage_key))
        self.assertEqual(first.args[2], list(range(20, 28)))
        self.assertEqual(second.args[0], sub_hashes(key_b))
        self.assertEqual(second.args[2], list(range(28, 32)))
        self.store.complete_load(sub_hashes(local_key))
        self.store.complete_remote_read(first.args[0])
        self.assertEqual(self.manager.poll_finished_jobs(), [])
        self.store.complete_remote_read(second.args[0])
        (finished_job,) = self.manager.poll_finished_jobs()
        self.assertTrue(finished_job.success)
        self.assertEqual(self.store.pinned_hashes(), {})
        self.assertEqual(self.manager._hash_to_admission, {})
        self.assertFalse(self.manager.has_pending_work())


class TestNamespace(unittest.TestCase):
    """Compatibility-namespaced keys flow through every store surface."""

    NS = b"NS16bytes--------"[:16]

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_global_manager(self.store, key_namespace=self.NS)

    def test_namespace_prefixes_every_sub_hash(self):
        key = _key(1)
        self.manager.prepare_store([key], _ctx())
        self.manager.submit_store_job(1, [key], [3])
        (ial,) = self.store.calls_named("insert")
        self.assertEqual(ial.args[0], sub_hashes(key, ns=self.NS))
        (sv,) = self.store.calls_named("save")
        self.assertEqual(sv.args[0], sub_hashes(key, ns=self.NS))

    def test_namespaced_remote_flow(self):
        key = _key(1)
        seed_global_entries(self.store, key, ns=self.NS)
        self.assertEqual(self.manager.lookup(key, _ctx()), LookupResult.HIT)
        self.manager.prepare_load([key], _ctx())
        self.manager.submit_load_job(7, [key], [5], "req")
        (rr,) = self.store.calls_named("read_remote")
        self.assertEqual(rr.args[0], sub_hashes(key, ns=self.NS))
        self.assertEqual(rr.args[2], [20, 21, 22, 23])

    def test_derive_offload_namespace_config_sensitivity(self):
        from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

        def cfg(model="m", revision="r", quant=None, algo="sha256"):
            c = MagicMock()
            c.model_config.model = model
            c.model_config.revision = revision
            c.model_config.quantization = quant
            c.cache_config.prefix_caching_hash_algo = algo
            return c

        kwargs = dict(
            kernel_block_size=256,
            per_block_shape=(256, 8, 2, 128),
            kv_dtype="bfloat16",
            device_block_size=1280,
            world_size=4,
            num_kv_cache_groups=1,
            num_kv_cache_tensors=64,
        )
        ns = derive_offload_namespace(cfg(), **kwargs)
        self.assertEqual(len(ns), 16)
        self.assertEqual(ns, derive_offload_namespace(cfg(), **kwargs))
        # Compatibility namespace prevents cache collisions across
        # incompatible engine configurations.
        self.assertNotEqual(ns, derive_offload_namespace(cfg(model="o"), **kwargs))
        self.assertNotEqual(ns, derive_offload_namespace(cfg(quant="fp8"), **kwargs))
        self.assertNotEqual(
            ns, derive_offload_namespace(cfg(algo="sha256_cbor"), **kwargs)
        )
        self.assertNotEqual(
            ns, derive_offload_namespace(cfg(), **{**kwargs, "world_size": 8})
        )
        # Context parallelism geometry is included in namespace only when CP is active.
        self.assertEqual(ns, derive_offload_namespace(cfg(), **kwargs, cp_geometry=()))
        pcp_ns = derive_offload_namespace(cfg(), **kwargs, cp_geometry=(8, 1, 1))
        self.assertNotEqual(ns, pcp_ns)
        self.assertNotEqual(
            pcp_ns, derive_offload_namespace(cfg(), **kwargs, cp_geometry=(8, 1, 16))
        )

    def test_namespace_is_salted_only_when_a_group_is_not_offloaded(self):
        from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

        c = MagicMock()
        c.model_config.model = "m"
        c.model_config.revision = "r"
        c.model_config.quantization = None
        c.cache_config.prefix_caching_hash_algo = "sha256"
        kwargs = dict(
            kernel_block_size=256,
            per_block_shape=(256, 8, 2, 128),
            kv_dtype="bfloat16",
            device_block_size=1280,
            world_size=4,
            num_kv_cache_groups=5,
            num_kv_cache_tensors=64,
        )
        ns = derive_offload_namespace(c, **kwargs)
        # Offloading every group keeps existing namespaces unchanged.
        every = derive_offload_namespace(
            c, **kwargs, offloaded_group_ids=(0, 1, 2, 3, 4)
        )
        self.assertEqual(ns, every)
        # Skipping a group (the DSv4 HCA state) moves to a new namespace.
        skipped = derive_offload_namespace(
            c, **kwargs, offloaded_group_ids=(0, 1, 2, 4)
        )
        self.assertNotEqual(ns, skipped)
        self.assertNotEqual(
            skipped,
            derive_offload_namespace(c, **kwargs, offloaded_group_ids=(0, 1, 2, 3)),
        )


class TestHybridGeometry(unittest.TestCase):
    """resolve_kernel_geometry on hybrid unified-pool group structures."""

    def _resolve(self, groups, unified=True):
        from vllm_torchtpu.offload import raiden_store as rs

        kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=s) for s in groups]
        )
        backend = MagicMock()
        backend.get_kv_cache_shape.return_value = (1, 256, 8, 2, 128)
        backend.is_ssm.return_value = False
        with (
            patch.object(rs, "_all_ranks_leaf_kv_cache_specs", tuple(groups)),
            patch(
                "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
                "_find_non_ssm_backend",
                return_value=backend,
            ),
            patch("vllm.v1.worker.utils.select_common_block_size", return_value=256),
            patch(
                "vllm_torchtpu.platforms.tpu_block_size_utils."
                "unified_kv_layout_enabled",
                return_value=unified,
            ),
        ):
            return rs.resolve_kernel_geometry(MagicMock(), kv_cache_config)

    def _attn_spec(self, page=1310720):
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        spec = MagicMock(spec=FullAttentionSpec)
        spec.block_size = 1280
        spec.num_kv_heads = 8
        spec.head_size = 128
        spec.dtype = "bfloat16"
        spec.page_size_bytes = page
        return spec

    def _mamba_spec(self, page=1310720):
        from vllm.v1.kv_cache_interface import MambaSpec

        spec = MagicMock(spec=MambaSpec)
        spec.page_size_bytes = page
        return spec

    def test_hybrid_uses_attention_geometry_with_mamba_group_first(self):
        # In hybrid models, group 0 may be Mamba; verify attention spec resolution.
        kernel, shape, dtype, device_block = self._resolve(
            [self._mamba_spec(), self._attn_spec()]
        )
        self.assertEqual((kernel, device_block), (256, 1280))
        self.assertEqual(shape, (256, 8, 2, 128))
        self.assertEqual(dtype, "bfloat16")

    def test_hybrid_requires_unified_pool(self):
        with self.assertRaises(AssertionError):
            self._resolve([self._mamba_spec(), self._attn_spec()], unified=False)

    def test_hybrid_rejects_mismatched_page_sizes(self):
        with self.assertRaises(AssertionError):
            self._resolve([self._mamba_spec(page=999), self._attn_spec()])

    def test_dense_rejects_non_full_attention(self):
        with self.assertRaises(AssertionError):
            self._resolve([self._mamba_spec()])

    def test_plain_attention_layer_shapes_behind_mla_first_backend(self):
        # A model-owned MLA cache registers first; a drafter adds a plain
        # `Attention` layer. The per-block shape takes the drafter's backend.
        from vllm.model_executor.layers.attention import Attention
        from vllm.model_executor.layers.attention_layer_base import (
            AttentionLayerBase,
        )

        from vllm_torchtpu.offload import raiden_store as rs

        mla_backend = MagicMock()
        mla_backend.get_kv_cache_shape.return_value = (1, 64, 1, 576)
        mla_backend.is_ssm.return_value = False
        dense_backend = MagicMock()
        dense_backend.get_kv_cache_shape.return_value = (1, 256, 8, 2, 128)
        dense_backend.is_ssm.return_value = False
        owned = MagicMock(spec=AttentionLayerBase)
        owned.get_attn_backend.return_value = mla_backend
        drafter = MagicMock(spec=Attention)
        drafter.get_attn_backend.return_value = dense_backend
        vllm_config = MagicMock()
        vllm_config.compilation_config.static_forward_context = {
            "target.cache": owned,
            "draft.attn": drafter,
        }
        kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=self._attn_spec())]
        )
        with (
            patch(
                "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
                "_find_non_ssm_backend",
                return_value=mla_backend,
            ),
            patch("vllm.v1.worker.utils.select_common_block_size", return_value=256),
        ):
            spec, kernel, shape = rs.resolve_attention_geometry(
                vllm_config, kv_cache_config
            )

        self.assertEqual(kernel, 256)
        self.assertEqual(shape, (256, 8, 2, 128))
        mla_backend.get_kv_cache_shape.assert_not_called()

    def test_scheduler_process_falls_back_to_attn_selector(self):
        # In EngineCore process, resolve attention backend via selector fallback.
        from contextlib import nullcontext

        from vllm_torchtpu.offload import raiden_store as rs

        kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=self._attn_spec())]
        )
        backend = MagicMock()
        backend.get_kv_cache_shape.return_value = (1, 256, 8, 2, 128)
        backend.is_ssm.return_value = False
        with (
            patch.object(rs, "_all_ranks_leaf_kv_cache_specs", (self._attn_spec(),)),
            patch(
                "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
                "_find_non_ssm_backend",
                return_value=None,
            ),
            patch(
                "vllm.v1.attention.selector.get_attn_backend", return_value=backend
            ) as selector,
            patch("vllm.config.set_current_vllm_config", return_value=nullcontext()),
            patch("vllm.v1.worker.utils.select_common_block_size", return_value=256),
        ):
            kernel, shape, dtype, device_block = rs.resolve_kernel_geometry(
                MagicMock(), kv_cache_config
            )
        self.assertEqual((kernel, device_block), (256, 1280))
        self.assertEqual(shape, (256, 8, 2, 128))
        selector.assert_called_once()


@contextlib.contextmanager
def _full_attention_backend_patches(backend=None, dense_backend=None):
    """Resolve the TPU full-attention backend without a platform.

    `dense_backend` stands for the runner's plain `Attention` backend
    (`TpuPlatform._find_dense_attention_backend`) in a worker; None is the
    engine core, which selects `backend` as a drafter's K/V layer selects it.
    """
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

    with (
        patch(
            "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
            "_find_dense_attention_backend",
            return_value=dense_backend,
        ),
        patch(
            "vllm.v1.attention.selector.get_attn_backend",
            return_value=backend or PallasAttentionBackend,
        ) as selector,
        patch(
            "vllm.config.set_current_vllm_config",
            return_value=contextlib.nullcontext(),
        ),
    ):
        yield selector


class TestMultiShapesGeometry(unittest.TestCase):
    """Per-array geometry for multi-shape KV layouts (MLA + drafter K/V)."""

    @staticmethod
    def _mla(block_size=256, head_size=576, dtype=torch.bfloat16):
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        return MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=head_size, dtype=dtype
        )

    @staticmethod
    def _full(
        block_size=256,
        num_kv_heads=8,
        head_size=128,
        head_size_v=None,
        dtype=torch.float16,
        page_size_padded=None,
    ):
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            head_size_v=head_size if head_size_v is None else head_size_v,
            dtype=dtype,
            page_size_padded=page_size_padded,
        )

    @staticmethod
    def _resolve(*group_specs, recorded=None, through_kernel_geometry=False):
        """Resolve `group_specs` as one worker's groups; the recorded
        per-layer specs default to that worker's. `through_kernel_geometry`
        goes through `resolve_kernel_geometry`, which decides the path."""
        from vllm_torchtpu.offload import raiden_store as rs

        resolve = (
            rs.resolve_kernel_geometry
            if through_kernel_geometry
            else rs._resolve_multi_shapes_kv_geometry
        )

        kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=s) for s in group_specs]
        )
        if recorded is None:
            recorded = tuple(
                leaf for s in group_specs for leaf in rs.iter_leaf_kv_cache_specs(s)
            )
        with (
            patch.object(rs, "_all_ranks_leaf_kv_cache_specs", recorded),
            _full_attention_backend_patches(),
        ):
            return resolve(MagicMock(), kv_cache_config)

    @staticmethod
    def _leaf_shape(leaf, backend=None):
        from vllm_torchtpu.offload.raiden_store import multi_shapes_leaf_block_shape

        with _full_attention_backend_patches(backend):
            return multi_shapes_leaf_block_shape(MagicMock(), leaf)

    def test_leaf_block_shapes(self):
        from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

        mla = self._mla()
        self.assertEqual(self._leaf_shape(mla), (mla.num_states, 1, 576))
        # The backend page (8 KV heads x K/V packed two per fp16 sublane)
        # and the page bytes.
        self.assertEqual(self._leaf_shape(self._full()), (256, 8, 2, 128, 1048576))
        swa_mla = SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            sliding_window=128,
        )
        self.assertIsNone(self._leaf_shape(swa_mla))

    def test_full_attention_leaf_hashes_the_padded_backend_page(self):
        # fp8 packs four values per sublane, so one KV head's K and V (two
        # rows) are padded to four: the page is twice the logical bytes.
        fp8 = self._full(block_size=128, num_kv_heads=1, dtype=torch.float8_e4m3fn)
        self.assertEqual(fp8.page_size_bytes, 32768)
        self.assertEqual(self._leaf_shape(fp8), (128, 1, 4, 128, 32768))
        # The runner pads every attention spec to the largest page; the
        # padded page size is part of the geometry too.
        padded = self._full(
            block_size=128,
            num_kv_heads=1,
            dtype=torch.float8_e4m3fn,
            page_size_padded=65536,
        )
        self.assertEqual(self._leaf_shape(padded), (128, 1, 4, 128, 65536))

    def test_full_attention_leaf_follows_the_backend_page_layout(self):
        # A backend whose page is head-major (LBHNC batched RPA) gives a
        # different geometry for the same spec.
        backend = MagicMock()
        backend.is_ssm.return_value = False
        backend.get_kv_cache_shape.return_value = (1, 8, 256, 2, 128)
        self.assertEqual(
            self._leaf_shape(self._full(), backend=backend),
            (8, 256, 2, 128, 1048576),
        )

    def test_mixed_mla_and_full_attention(self):
        # MLA latents next to indexer keys (two MLA geometries) make the
        # layout multi-shape; the drafter K/V leaf joins its shape set.
        mla, indexer = self._mla(), self._mla(head_size=128)
        block_size, shapes, dtypes, device_block = self._resolve(
            mla, indexer, self._full(), through_kernel_geometry=True
        )
        self.assertEqual((block_size, device_block), (256, 256))
        self.assertEqual(
            shapes,
            {
                (mla.num_states, 1, 576),
                (indexer.num_states, 1, 128),
                (256, 8, 2, 128, 1048576),
            },
        )
        self.assertEqual(dtypes, {torch.bfloat16, torch.float16})

    def test_one_mla_geometry_with_a_drafter_is_not_multi_shape(self):
        # The limit of `has_multi_shapes_kv_caches`: it counts MLA-family
        # geometries only, so one MLA geometry and a drafter K/V leaf
        # (DeepSeek-V3 + EAGLE) stay on the single-shape path, as on main.
        from vllm_torchtpu.offload import raiden_store as rs

        with patch.object(
            rs, "_all_ranks_leaf_kv_cache_specs", (self._mla(), self._full())
        ):
            self.assertFalse(rs.has_multi_shapes_kv_caches())

    def test_full_attention_leaves_come_from_the_recorded_specs(self):
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

        # The scheduler's config keeps the group's first leaf (MLA); the
        # drafter K/V leaf reaches the geometry from the recorded specs.
        mla, indexer, full = self._mla(), self._mla(head_size=128), self._full()
        group = UniformTypeKVCacheSpecs(
            block_size=256,
            kv_cache_specs={"attn": mla, "indexer": indexer, "draft": full},
        )
        recorded = (mla, indexer, full) * 4
        worker = self._resolve(group, recorded=recorded, through_kernel_geometry=True)
        scheduler = self._resolve(mla, recorded=recorded, through_kernel_geometry=True)
        self.assertIn((256, 8, 2, 128, 1048576), worker[1])
        # The scheduler misses the indexer leaf (#3688), not the drafter's.
        self.assertEqual(scheduler[1], worker[1] - {(indexer.num_states, 1, 128)})
        # A drafter with other KV heads changes the scheduler's geometry.
        other = self._resolve(
            mla,
            recorded=(mla, indexer, self._full(num_kv_heads=4)),
            through_kernel_geometry=True,
        )
        self.assertNotEqual(other[1], scheduler[1])

    def test_worker_hashes_the_runner_backend_page(self):
        # In a worker whose first attention layer is MLA,
        # `_find_non_ssm_backend` (first in layer order) is the MLA backend,
        # while the runner lays out the drafter's K/V with the backend of the
        # first plain `Attention` layer. The hash takes the runner's; the
        # selector is for the engine core only.
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasMLAttentionBackend,
        )
        from vllm_torchtpu.offload.raiden_store import multi_shapes_leaf_block_shape

        fp8 = self._full(block_size=128, num_kv_heads=1, dtype=torch.float8_e4m3fn)
        draft_layer = MagicMock()
        draft_layer.get_attn_backend.return_value = PallasAttentionBackend
        with (
            patch(
                "vllm_torchtpu.platforms.tpu_platform.TpuPlatform."
                "_find_non_ssm_backends",
                return_value=[PallasMLAttentionBackend],
            ),
            patch(
                "vllm.config.get_layers_from_vllm_config",
                return_value={"draft.layers.0.attn": draft_layer},
            ),
            patch(
                "vllm.v1.attention.selector.get_attn_backend",
                side_effect=AssertionError("selector used in a worker"),
            ),
            patch(
                "vllm.config.set_current_vllm_config",
                return_value=contextlib.nullcontext(),
            ),
        ):
            shape = multi_shapes_leaf_block_shape(MagicMock(), fp8)
        mla_page = PallasMLAttentionBackend.get_kv_cache_shape(
            1, 128, 1, 128, torch.float8_e4m3fn
        )[1:]
        self.assertNotEqual(tuple(mla_page), shape[:-1])
        self.assertEqual(shape, (128, 1, 4, 128, 32768))

    def test_engine_core_selects_the_kv_leaf_backend_as_its_layer(self):
        # Without a model, the K/V leaf's backend is selected as a drafter's
        # plain `Attention` layer selects it: not MLA, its own head size and
        # sliding window.
        import dataclasses

        from vllm_torchtpu.offload.raiden_store import multi_shapes_leaf_block_shape

        swa = dataclasses.replace(self._full(head_size=64), sliding_window=4096)
        with _full_attention_backend_patches() as selector:
            multi_shapes_leaf_block_shape(MagicMock(), swa)
        kwargs = selector.call_args.kwargs
        self.assertEqual(
            (kwargs["head_size"], kwargs["use_mla"], kwargs["has_sliding_window"]),
            (64, False, True),
        )

    def test_mla_only_layout_resolves_as_before(self):
        mla_a, mla_b = self._mla(head_size=576), self._mla(head_size=512)
        block_size, shapes, dtypes, device_block = self._resolve(mla_a, mla_b)
        self.assertEqual((block_size, device_block), (256, 256))
        self.assertEqual(
            shapes, {(mla_a.num_states, 1, 576), (mla_b.num_states, 1, 512)}
        )
        self.assertEqual(dtypes, {torch.bfloat16})

    def test_rejects_unequal_kv_widths(self):
        with self.assertRaisesRegex(NotImplementedError, "equal K/V widths"):
            self._resolve(self._mla(), self._full(head_size_v=64))

    def test_rejects_non_full_attention_leaf(self):
        from vllm.v1.kv_cache_interface import SlidingWindowSpec

        swa = SlidingWindowSpec(
            block_size=256,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.bfloat16,
            sliding_window=128,
        )
        with self.assertRaisesRegex(NotImplementedError, "SlidingWindowSpec"):
            self._resolve(self._mla(), swa)

    def test_rejects_anchors_with_different_block_sizes(self):
        with self.assertRaisesRegex(ValueError, "disagree on block size"):
            self._resolve(self._mla(block_size=256), self._full(block_size=128))

    def test_rejects_layout_without_full_attention_anchor(self):
        from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

        swa_mla = SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            sliding_window=128,
        )
        with self.assertRaisesRegex(ValueError, "no full-attention layer"):
            self._resolve(swa_mla)


class TestMultiShapesFullAttentionLeaf(unittest.TestCase):
    """TPURaidenStoreOffloadingSpec and RaidenStoreOffloadingWorker over a
    multi-shape group holding MLA caches and a drafter's FullAttentionSpec
    K/V layers, planned as vLLM plans the KV cache and allocated as the TPU
    runner allocates it."""

    BLOCK_SIZE = 128
    NUM_BLOCKS = 4
    DTYPE = torch.bfloat16
    # Pages of the MLA latent (576), the indexer keys (128) and the drafter
    # K/V layer, padded as the TPU backends pad them.
    PAGES = (163840, 32768, 65536)

    def _worker_config(self, draft_layers=1):
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            MLAAttentionSpec,
            UniformTypeKVCacheSpecs,
        )

        from tests.offload.test_multi_shapes_kv import NUM_BLOCKS, _config
        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasMLAttentionBackend,
        )

        assert self.NUM_BLOCKS == NUM_BLOCKS
        block, dtype = self.BLOCK_SIZE, self.DTYPE

        def mla(head_size):
            # Page padded as the TPU runner pads MLA pages.
            return MLAAttentionSpec(
                block_size=block,
                num_kv_heads=1,
                head_size=head_size,
                dtype=dtype,
                page_size_padded=PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
                    block, 1, head_size, dtype
                ),
            )

        leaves = {"layers.0.attn": mla(576), "layers.0.indexer": mla(128)}
        for i in range(draft_layers):
            leaves[f"draft.layers.{i}.attn"] = FullAttentionSpec(
                block_size=block,
                num_kv_heads=1,
                head_size=128,
                dtype=dtype,
                page_size_padded=PallasAttentionBackend.get_kv_cache_page_size_bytes(
                    block, 1, 128, dtype
                ),
            )
        pages = tuple(leaf.page_size_bytes for leaf in leaves.values())
        assert pages == self.PAGES + self.PAGES[-1:] * (draft_layers - 1)
        return _config(
            [
                (
                    ",".join(leaves),
                    UniformTypeKVCacheSpecs(block_size=block, kv_cache_specs=leaves),
                )
            ]
        )

    def _spec(
        self, kv_cache_config, recorded_configs, world_size=4, speculative_config=None
    ):
        from vllm_torchtpu.offload import raiden_store as rs

        with (
            patch.object(rs, "_all_ranks_leaf_kv_cache_specs", None),
            _full_attention_backend_patches(),
        ):
            rs.record_all_ranks_leaf_kv_cache_specs(recorded_configs)
            return _build_spec(
                {"cpu_bytes_to_use": 1 << 30},
                tp_size=world_size,
                kv_cache_config=kv_cache_config,
                worker_kv_bytes_per_block=rs._worker_kv_bytes_per_block(
                    kv_cache_config
                ),
                tokens_per_block=self.BLOCK_SIZE,
                patch_geometry=False,
                speculative_config=speculative_config,
            )

    def test_vllm_planned_tensors_hold_every_leaf_page(self):
        from vllm_torchtpu.offload import raiden_store as rs

        worker_config = self._worker_config()
        self.assertEqual(
            {t.size for t in worker_config.kv_cache_tensors},
            {self.NUM_BLOCKS * sum(self.PAGES)},
        )
        self.assertEqual(rs._worker_kv_bytes_per_block(worker_config), 262144)

    def test_spec_builds_in_scheduler_and_workers(self):
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config

        worker_config = self._worker_config()
        scheduler_config = generate_scheduler_kv_cache_config([worker_config])
        # The worker config's own bytes (all three pages), not the first
        # leaf's: 1 GiB / (4 ranks x 262144 bytes).
        capacity = (1 << 30) // (4 * 262144)
        namespaces = {}
        for name, kv_cache_config in (
            ("worker", worker_config),
            ("scheduler", scheduler_config),
        ):
            spec = self._spec(kv_cache_config, [worker_config] * 4)
            self.assertEqual(spec.device_block_size_factor, 1)
            self.assertEqual(spec.offload_logical_blocks_capacity, capacity)
            self.assertEqual(spec.kernel_physical_blocks_capacity, capacity)
            namespaces[name] = spec.key_namespace
        self.assertEqual(capacity, 1024)
        self.assertEqual(len(namespaces["scheduler"]), 16)

    def test_drafter_geometry_reaches_the_scheduler_namespace(self):
        import dataclasses

        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
        from vllm.v1.kv_cache_interface import KVCacheGroupSpec

        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

        worker_config = self._worker_config()
        scheduler_config = generate_scheduler_kv_cache_config([worker_config])
        group = worker_config.kv_cache_groups[0]
        leaves = dict(group.kv_cache_spec.kv_cache_specs)
        draft = leaves["draft.layers.0.attn"]
        # A drafter with twice the KV heads (pages padded as the backend
        # pads them): the scheduler's config, the group's first MLA leaf and
        # the tensors, is unchanged.
        leaves["draft.layers.0.attn"] = dataclasses.replace(
            draft,
            num_kv_heads=2,
            page_size_padded=PallasAttentionBackend.get_kv_cache_page_size_bytes(
                self.BLOCK_SIZE, 2, 128, self.DTYPE
            ),
        )
        other_worker = dataclasses.replace(
            worker_config,
            kv_cache_groups=[
                KVCacheGroupSpec(
                    group.layer_names,
                    dataclasses.replace(group.kv_cache_spec, kv_cache_specs=leaves),
                )
            ],
        )
        self.assertEqual(
            generate_scheduler_kv_cache_config([other_worker]), scheduler_config
        )
        before = self._spec(scheduler_config, [worker_config] * 4)
        after = self._spec(scheduler_config, [other_worker] * 4)
        self.assertNotEqual(before.key_namespace, after.key_namespace)

    def _register(self, worker_config, dense_backend=None, arrays=()):
        """Allocate `worker_config` as the TPU runner does (`arrays` replaces
        the arrays of some layers by name), register it with the connector
        and build the worker; returns the canonical caches, the runner's
        arrays and the registered tensors."""
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        from vllm_torchtpu.layers.adapter.attention import (
            PallasAttentionBackend,
            PallasMLAttentionBackend,
        )
        from vllm_torchtpu.offload import raiden_store as rs
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
        )

        leaves = worker_config.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
        kv_caches = {}
        for name, leaf in leaves.items():
            backend = (
                PallasMLAttentionBackend
                if isinstance(leaf, MLAAttentionSpec)
                else PallasAttentionBackend
            )
            shape = backend.get_kv_cache_shape(
                self.NUM_BLOCKS,
                leaf.block_size,
                leaf.num_kv_heads,
                leaf.head_size,
                leaf.dtype,
            )
            kv_caches[name] = torch.zeros(shape, dtype=leaf.dtype)

        kv_caches.update(arrays)

        captured = []
        connector = SimpleNamespace(
            connector_worker=SimpleNamespace(
                kv_cache_config=worker_config, _init_worker=captured.append
            ),
            _vllm_config=MagicMock(),
        )
        registered = []
        with (
            patch.object(
                rs.RaidenStoreOffloadingWorker,
                "_init_registration",
                lambda self, tensors, *args: registered.append(tensors),
            ),
            patch.object(rs, "_all_ranks_leaf_kv_cache_specs", None),
            _full_attention_backend_patches(dense_backend=dense_backend),
        ):
            rs.record_all_ranks_leaf_kv_cache_specs([worker_config] * 4)
            TPURaidenOffloadingConnector.register_kv_caches(connector, kv_caches)
            (canonical,) = captured
            rs.RaidenStoreOffloadingWorker(
                canonical,
                vllm_config=MagicMock(),
                kv_cache_config=worker_config,
                host_blocks_to_allocate=8,
                controller_address="127.0.0.1:1",
                rank=0,
            )
        return canonical, kv_caches, registered

    def test_worker_registers_each_array_including_the_full_attention_leaf(self):
        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

        canonical, kv_caches, registered = self._register(
            self._worker_config(), dense_backend=PallasAttentionBackend
        )
        (device_tensors,) = registered
        self.assertEqual(
            [tuple(t.shape) for t in device_tensors],
            [(self.NUM_BLOCKS, page) for page in self.PAGES],
        )
        self.assertEqual(
            [t.untyped_storage().data_ptr() for t in device_tensors],
            [cache.untyped_storage().data_ptr() for cache in kv_caches.values()],
        )
        self.assertEqual(sum(t.page_size_bytes for t in canonical.tensors), 262144)

    def test_worker_rejects_a_kv_page_no_array_holds(self):
        # A hashed K/V page from a backend other than the one that allocated
        # the arrays (here twice the bytes) does not match the layer's array.
        backend = MagicMock()
        backend.is_ssm.return_value = False
        backend.get_kv_cache_shape.return_value = (1, 128, 1, 4, 128)
        with self.assertRaisesRegex(
            AssertionError, "'draft.layers.0.attn' has a 65536-byte array page"
        ):
            self._register(self._worker_config(), dense_backend=backend)

    def test_worker_rejects_a_kv_page_only_another_layer_holds(self):
        # The hashed drafter page (5 rows: 163840 bytes) is the bytes of the
        # MLA latent array, not of the drafter's own 65536-byte array.
        backend = MagicMock()
        backend.is_ssm.return_value = False
        backend.get_kv_cache_shape.return_value = (1, 128, 1, 5, 128)
        self.assertEqual(128 * 5 * 128 * self.DTYPE.itemsize, self.PAGES[0])
        with self.assertRaisesRegex(
            AssertionError,
            "'draft.layers.0.attn' has a 65536-byte array page, not the "
            "163840-byte page",
        ):
            self._register(self._worker_config(), dense_backend=backend)

    def test_worker_checks_each_kv_layer_against_its_own_array(self):
        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackend

        # Two drafter layers: both arrays hold the hashed 65536-byte page.
        config = self._worker_config(draft_layers=2)
        self._register(config, dense_backend=PallasAttentionBackend)
        # Layer 0's array has the indexer's page; layer 1's array still has
        # the hashed bytes, which must not stand in for layer 0's.
        wrong = torch.zeros(self.NUM_BLOCKS, self.PAGES[1], dtype=torch.int8)
        with self.assertRaisesRegex(
            AssertionError,
            "'draft.layers.0.attn' has a 32768-byte array page, not the "
            "65536-byte page",
        ):
            self._register(
                config,
                dense_backend=PallasAttentionBackend,
                arrays={"draft.layers.0.attn": wrong},
            )

    def test_drafter_depth_reaches_the_namespace(self):
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config

        from vllm_torchtpu.offload import raiden_store as rs

        # Two drafters of one K/V geometry and different depths have the
        # same shape set and tensor count; the per-geometry leaf counts tell
        # them apart.
        one, two = self._worker_config(), self._worker_config(draft_layers=2)
        self.assertEqual(len(one.kv_cache_tensors), len(two.kv_cache_tensors))
        shapes, counts = [], []
        for config in (one, two):
            with (
                patch.object(rs, "_all_ranks_leaf_kv_cache_specs", None),
                _full_attention_backend_patches(),
            ):
                rs.record_all_ranks_leaf_kv_cache_specs([config] * 4)
                shapes.append(rs.resolve_kernel_geometry(MagicMock(), config)[1])
                counts.append(rs.multi_shapes_kv_leaf_counts(MagicMock()))
        self.assertEqual(shapes[0], shapes[1])
        # One count per rank and drafter layer.
        self.assertEqual([c for _, c in counts[0]], [4])
        self.assertEqual([c for _, c in counts[1]], [8])
        namespaces = [
            self._spec(generate_scheduler_kv_cache_config([c]), [c] * 4).key_namespace
            for c in (one, two)
        ]
        self.assertNotEqual(namespaces[0], namespaces[1])

    def test_drafter_model_reaches_the_namespace(self):
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config

        worker_config = self._worker_config()
        scheduler_config = generate_scheduler_kv_cache_config([worker_config])

        def namespace(model, revision=None):
            drafter = SimpleNamespace(model=model, revision=revision)
            return self._spec(
                scheduler_config, [worker_config] * 4, speculative_config=drafter
            ).key_namespace

        base = namespace("org/draft-a")
        self.assertEqual(base, namespace("org/draft-a"))
        self.assertNotEqual(base, namespace("org/draft-b"))
        self.assertNotEqual(base, namespace("org/draft-a", revision="v2"))
        self.assertNotEqual(
            base, self._spec(scheduler_config, [worker_config] * 4).key_namespace
        )


class TestRaidenStoreWorkerStub(unittest.TestCase):
    def test_submit_paths_fail_loudly(self):
        from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

        worker = object.__new__(RaidenStoreOffloadingWorker)
        with self.assertRaises(AssertionError):
            worker.submit_store(1, MagicMock(), MagicMock())
        with self.assertRaises(AssertionError):
            worker.submit_load(1, MagicMock(), MagicMock())
        self.assertEqual(worker.get_finished(), [])
        self.assertIsNone(worker.wait({1, 2}))

    def test_default_controller_port_outside_linux_ephemeral_range(self):
        from vllm_torchtpu.offload.raiden_store import (
            _DEFAULT_CONTROLLER_PORT,
            _DEFAULT_EPHEMERAL_PORT_RANGE,
        )

        ephemeral_low, _ = _DEFAULT_EPHEMERAL_PORT_RANGE
        self.assertGreaterEqual(_DEFAULT_CONTROLLER_PORT, 1024)
        self.assertLess(_DEFAULT_CONTROLLER_PORT, ephemeral_low)

    def test_controller_reachable_rejects_tcp_loopback_self_connect(self):
        from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

        worker = object.__new__(RaidenStoreOffloadingWorker)
        worker._controller_address = "127.0.0.1:48800"

        self_connected_sock = MagicMock()
        self_connected_sock.__enter__.return_value = self_connected_sock
        self_connected_sock.getsockname.return_value = ("127.0.0.1", 48800)
        self_connected_sock.getpeername.return_value = ("127.0.0.1", 48800)

        with patch(
            "vllm_torchtpu.offload.raiden_store.socket.create_connection",
            return_value=self_connected_sock,
        ):
            self.assertFalse(worker._controller_reachable())

    def test_controller_reachable_accepts_listening_server(self):
        import socket

        from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

        worker = object.__new__(RaidenStoreOffloadingWorker)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            port = server.getsockname()[1]
            for address in (f"127.0.0.1:{port}", f"[127.0.0.1]:{port}"):
                worker._controller_address = address
                self.assertTrue(worker._controller_reachable())

        # Once the server closes, probing returns False.
        self.assertFalse(worker._controller_reachable())

    def test_register_loop_retries_past_self_connect_until_server_listens(self):
        import threading

        from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

        worker = object.__new__(RaidenStoreOffloadingWorker)
        worker._device_tensors = []
        worker._host_blocks_to_allocate = 4
        worker._controller_address = "127.0.0.1:28800"
        worker._rank = 0
        worker._mgr = None
        worker._backend_configs = []
        worker._stop_registration = threading.Event()

        self_connected_sock = MagicMock()
        self_connected_sock.__enter__.return_value = self_connected_sock
        self_connected_sock.getsockname.return_value = ("127.0.0.1", 28800)
        self_connected_sock.getpeername.return_value = ("127.0.0.1", 28800)

        server_connected_sock = MagicMock()
        server_connected_sock.__enter__.return_value = server_connected_sock
        server_connected_sock.getsockname.return_value = ("127.0.0.1", 50123)
        server_connected_sock.getpeername.return_value = ("127.0.0.1", 28800)

        kcm_calls: list[dict[str, object]] = []

        def fake_kv_cache_manager(**kwargs: object) -> str:
            kcm_calls.append(kwargs)
            return "registered-manager"

        with (
            patch(
                "vllm_torchtpu.offload.raiden_store.socket.create_connection",
                side_effect=[self_connected_sock, server_connected_sock],
            ) as create_conn,
            patch.object(worker._stop_registration, "wait", return_value=False),
            _fake_tpu_sync(
                FAKE_STORAGE_IMPL, kv_cache_manager_cls=fake_kv_cache_manager
            ),
        ):
            worker._register_loop()

        self.assertEqual(create_conn.call_count, 2)
        self.assertEqual(len(kcm_calls), 1)
        self.assertEqual(worker._mgr, "registered-manager")

    def test_get_ephemeral_port_range_parses_procfs_and_falls_back(self):
        from vllm_torchtpu.offload.raiden_store import (
            _DEFAULT_EPHEMERAL_PORT_RANGE,
            _get_ephemeral_port_range,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            proc_file = os.path.join(tmpdir, "ip_local_port_range")
            with open(proc_file, "w", encoding="utf-8") as fh:
                fh.write("40000\t65000\n")
            self.assertEqual(_get_ephemeral_port_range(proc_file), (40000, 65000))

            with open(proc_file, "w", encoding="utf-8") as fh:
                fh.write("65000\t40000\n")
            self.assertEqual(
                _get_ephemeral_port_range(proc_file), _DEFAULT_EPHEMERAL_PORT_RANGE
            )

            with open(proc_file, "w", encoding="utf-8") as fh:
                fh.write("invalid\n")
            self.assertEqual(
                _get_ephemeral_port_range(proc_file), _DEFAULT_EPHEMERAL_PORT_RANGE
            )

            missing_file = os.path.join(tmpdir, "nonexistent")
            self.assertEqual(
                _get_ephemeral_port_range(missing_file), _DEFAULT_EPHEMERAL_PORT_RANGE
            )

    def test_spec_warns_when_controller_port_in_ephemeral_range(self):
        from vllm_torchtpu.offload import raiden_store as rs

        with (
            patch.object(rs, "_get_ephemeral_port_range", return_value=(32768, 60999)),
            patch.object(rs.logger, "warning") as warning,
        ):
            default_spec = _build_spec({})
            self.assertEqual(default_spec.raiden_controller_port, 27800)
            warning.assert_not_called()

            ephemeral_spec = _build_spec({"raiden_controller_port": 48800})
            self.assertEqual(ephemeral_spec.raiden_controller_port, 48800)
            warning.assert_called_once()
            rendered = warning.call_args.args[0] % warning.call_args.args[1:]
            self.assertIn("48800", rendered)
            self.assertIn("32768..60999", rendered)
            self.assertIn("raiden_controller_port", rendered)

            warning.reset_mock()
            dp_offset_spec = _build_spec(
                {"raiden_controller_port": 32766}, dp_rank_local=2
            )
            self.assertEqual(dp_offset_spec.raiden_controller_port, 32768)
            warning.assert_called_once()
            dp_rendered = warning.call_args.args[0] % warning.call_args.args[1:]
            self.assertIn("base=32766 + dp_rank_local=2", dp_rendered)


# -- storage tier: settings, backend configs, and plumbing ---------------------


def _isolate_storage_env(test: unittest.TestCase) -> None:
    """Run `test` with no storage-tier variables and a seeded hash."""
    prefixes = ("RAIDEN_STORAGE_", "EXPERIMENTAL_RAIDEN_STORAGE_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env["PYTHONHASHSEED"] = "0"
    patcher = patch.dict(os.environ, env, clear=True)
    patcher.start()
    test.addCleanup(patcher.stop)


def _storage_config(**overrides):
    from vllm_torchtpu.offload.raiden_store import RaidenStorageConfig

    fields = {
        "storage_type": "posix",
        "root_dir": "/mnt/kv",
        "model_name": "org/model",
        "capacity_bytes": 1 << 30,
    }
    fields.update(overrides)
    return RaidenStorageConfig(**fields)


class _FakeParallelismConfig:
    """Stand-in for raiden's ParallelismConfig binding, same defaults."""

    def __init__(self):
        self.tp_size = -1
        self.tp_rank = -1
        self.pcp_size = -1
        self.pcp_rank = -1
        self.pp_size = -1
        self.pp_rank = -1


class _FakeBackendConfig:
    """Stand-in for raiden's BackendConfig binding; records its properties."""

    def __init__(self):
        self.type = ""
        self.parallelism = _FakeParallelismConfig()
        self.properties: dict[str, str] = {}

    def set_property(self, key: str, value: str) -> None:
        # The binding takes strings only.
        assert isinstance(value, str), (key, value)
        self.properties[key] = value


FAKE_STORAGE_IMPL = SimpleNamespace(
    BackendConfig=_FakeBackendConfig, ParallelismConfig=_FakeParallelismConfig
)


def _fake_tpu_sync(impl, kv_cache_manager_cls=None):
    """Patch sys.modules so tpu_sync.api.torch.kv_cache_manager is a stub
    whose _torch_impl() returns `impl`. The packages are real modules linked
    by attribute, so `from tpu_sync.api.torch import kv_cache_manager` finds
    the stub too."""
    kcm = types.ModuleType("tpu_sync.api.torch.kv_cache_manager")
    kcm._torch_impl = lambda: impl
    if kv_cache_manager_cls is not None:
        kcm.KVCacheManager = kv_cache_manager_cls
    modules = {
        name: types.ModuleType(name)
        for name in ("tpu_sync", "tpu_sync.api", "tpu_sync.api.torch")
    }
    modules["tpu_sync"].api = modules["tpu_sync.api"]
    modules["tpu_sync.api"].torch = modules["tpu_sync.api.torch"]
    modules["tpu_sync.api.torch"].kv_cache_manager = kcm
    modules[kcm.__name__] = kcm
    return patch.dict(sys.modules, modules)


def _worker_config(bytes_per_block, *, num_blocks=1):
    """A per-worker KV cache config as the all-ranks recorder reads it."""
    return SimpleNamespace(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=None,
        kv_cache_tensors=[SimpleNamespace(size=bytes_per_block * num_blocks)],
    )


def _build_spec(
    extra_config,
    *,
    tp_size=4,
    pp_size=1,
    pcp_size=1,
    dp_rank=None,
    dp_rank_local=0,
    dp_index=None,
    groups=None,
    kv_cache_groups=None,
    kv_cache_config=None,
    worker_kv_bytes_per_block=4096,
    tokens_per_block=64,
    patch_geometry=True,
    speculative_config=None,
):
    """A real TPURaidenStoreOffloadingSpec over stub configs. With
    `patch_geometry`, kernel geometry, the block-major contract, and the
    namespace are patched out; without it they are resolved from
    `kv_cache_config`. Under pipeline parallelism the spec needs the recorded
    all-ranks bytes, so every worker is recorded at the stub's 4096 bytes per
    block."""
    from vllm_torchtpu.offload import raiden_store as rs

    if pp_size == 1:
        rs._all_ranks_kv_bytes_per_block = None
    elif rs.all_ranks_kv_bytes_per_block() is None:
        rs.record_all_ranks_kv_bytes_per_block(
            [_worker_config(4096)] * (tp_size * pp_size * pcp_size)
        )
    config = SimpleNamespace(
        extra_config={"cpu_bytes_to_use": 1 << 20, **extra_config},
        enable_kv_cache_events=False,
        groups=groups
        or [SimpleNamespace(group_id=0, tokens_per_block=tokens_per_block)],
        cache=SimpleNamespace(tokens_per_hash=tokens_per_block, blocks_per_chunk=1),
        parallel=SimpleNamespace(
            tp_size=tp_size,
            pp_size=pp_size,
            pcp_size=pcp_size,
            dcp_size=1,
            world_size=tp_size * pp_size * pcp_size,
        ),
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        engine_id="engine",
    )
    vllm_config = MagicMock()
    vllm_config.kv_events_config.enable_kv_cache_events = False
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.model = "org/model"
    vllm_config.model_config.revision = None
    vllm_config.model_config.quantization = None
    vllm_config.cache_config.prefix_caching_hash_algo = "sha256"
    vllm_config.speculative_config = speculative_config
    vllm_config.parallel_config.data_parallel_rank = (
        (0 if dp_rank_local is None else dp_rank_local) if dp_rank is None else dp_rank
    )
    vllm_config.parallel_config.data_parallel_rank_local = dp_rank_local
    vllm_config.parallel_config.data_parallel_index = (
        vllm_config.parallel_config.data_parallel_rank if dp_index is None else dp_index
    )
    if kv_cache_config is None:
        kv_cache_config = SimpleNamespace(
            kv_cache_groups=kv_cache_groups
            or [SimpleNamespace(kv_cache_spec=object())],
            kv_cache_tensors=[object()],
        )
    with contextlib.ExitStack() as stack:
        if patch_geometry:
            stack.enter_context(
                patch.object(
                    rs,
                    "resolve_kernel_geometry",
                    return_value=(16, (16, 2, 2, 8), "bfloat16", 64),
                )
            )
            stack.enter_context(
                patch.object(rs, "resolve_block_major_contract", return_value=None)
            )
            stack.enter_context(
                patch.object(rs, "derive_offload_namespace", return_value=b"\0" * 16)
            )
        return rs.TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)


class TestOffloadedGroupSubset(unittest.TestCase):
    """vLLM offloads only the prefix-cacheable groups, so the spec's group
    configs can skip a KV cache group; each is checked against its own."""

    def test_groups_are_matched_by_group_id(self):
        import torch
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        def group(block_size):
            spec = FullAttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.uint8
            )
            return SimpleNamespace(kv_cache_spec=spec)

        spec = _build_spec(
            {"cpu_bytes_to_use": 1 << 20},
            groups=[
                SimpleNamespace(group_id=0, tokens_per_block=64),
                SimpleNamespace(group_id=2, tokens_per_block=16),
            ],
            kv_cache_groups=[group(64), group(32), group(16)],
        )
        self.assertIsNotNone(spec)


class TestAllRanksKvBytesPerBlock(unittest.TestCase):
    """Host capacity is sized from the bytes behind one block on every rank:
    the recorded sum over the per-worker configs, or one worker's bytes times
    the world size when nothing is recorded on a single stage."""

    def setUp(self):
        from vllm_torchtpu.offload import raiden_store as rs

        patcher = patch.object(rs, "_all_ranks_kv_bytes_per_block", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_records_the_sum_over_unequal_workers(self):
        from vllm_torchtpu.offload import raiden_store as rs

        total = rs.record_all_ranks_kv_bytes_per_block(
            [_worker_config(1024), _worker_config(3072, num_blocks=2)]
        )
        self.assertEqual(total, 4096)
        self.assertEqual(rs.all_ranks_kv_bytes_per_block(), 4096)

    def test_falls_back_to_groups_without_tensors(self):
        from vllm_torchtpu.offload import raiden_store as rs

        group = SimpleNamespace(
            kv_cache_spec=SimpleNamespace(page_size_bytes=256), layer_names=["a", "b"]
        )
        cfg = SimpleNamespace(
            num_blocks=4,
            hisparse_host_num_blocks=None,
            kv_cache_tensors=[],
            kv_cache_groups=[group],
            prefix_cacheable_group_ids=(0,),
        )
        self.assertEqual(rs.record_all_ranks_kv_bytes_per_block([cfg]), 512)

    def test_capacity_uses_the_recorded_sum(self):
        from vllm_torchtpu.offload import raiden_store as rs

        # Two stages of 4 ranks: one stage holds twice the bytes per block.
        rs.record_all_ranks_kv_bytes_per_block(
            [_worker_config(4096)] * 4 + [_worker_config(8192)] * 4
        )
        spec = _build_spec({"cpu_bytes_to_use": 1 << 20}, pp_size=2)
        self.assertEqual(spec.offload_logical_blocks_capacity, (1 << 20) // 49152)

    def test_single_stage_without_a_record_uses_the_world_size(self):
        spec = _build_spec({"cpu_bytes_to_use": 1 << 20})
        self.assertEqual(spec.offload_logical_blocks_capacity, (1 << 20) // (4096 * 4))

    def test_pipeline_parallel_without_a_record_stops_construction(self):
        from vllm_torchtpu.offload import raiden_store as rs

        with (
            patch.object(rs, "record_all_ranks_kv_bytes_per_block"),
            self.assertRaisesRegex(ValueError, "not recorded"),
        ):
            _build_spec({"cpu_bytes_to_use": 1 << 20}, pp_size=2)


class TestStorageConfig(unittest.TestCase):
    """resolve_storage_config: where the settings come from, and the checks
    that stop engine startup rather than let every save fail."""

    def setUp(self):
        _isolate_storage_env(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def _resolve(self, extra_config=None, *, pp_size=1):
        from vllm_torchtpu.offload.raiden_store import resolve_storage_config

        return resolve_storage_config(
            extra_config or {}, model_name="org/model", pp_size=pp_size
        )

    def test_off_without_a_path(self):
        # Nothing else is read or checked while the tier is off, so DRAM-only
        # deployments, pipeline parallel ones included, are unaffected.
        os.environ.update(
            RAIDEN_STORAGE_TYPE="s3",
            RAIDEN_STORAGE_CAPACITY_GB="x",
            RAIDEN_STORAGE_PROPERTIES="tp_size=2",
            EXPERIMENTAL_RAIDEN_STORAGE_SKIP_PARALLELISM_CHECK="maybe",
        )
        del os.environ["PYTHONHASHSEED"]
        self.assertIsNone(self._resolve(pp_size=2))

    def test_env_turns_it_on(self):
        os.environ["RAIDEN_STORAGE_PATH"] = self.root
        self.assertEqual(
            self._resolve(), _storage_config(root_dir=self.root, capacity_bytes=0)
        )

    def test_extra_config_wins_over_env(self):
        env_root = os.path.join(self.root, "env")
        cfg_root = os.path.join(self.root, "cfg")
        os.environ.update(RAIDEN_STORAGE_PATH=env_root, RAIDEN_STORAGE_CAPACITY_GB="2")
        cfg = self._resolve(
            {
                "raiden_storage_path": cfg_root,
                "raiden_storage_capacity_gb": 1.5,
                "raiden_storage_model_name": "shared-model",
            }
        )
        self.assertEqual(
            cfg,
            _storage_config(
                root_dir=cfg_root, model_name="shared-model", capacity_bytes=3 << 29
            ),
        )
        self.assertTrue(os.path.isdir(cfg_root))
        self.assertFalse(os.path.exists(env_root))

    def test_empty_extra_config_value_falls_back_to_env(self):
        os.environ.update(RAIDEN_STORAGE_PATH=self.root, RAIDEN_STORAGE_TYPE="POSIX")
        cfg = self._resolve({"raiden_storage_path": "", "raiden_storage_type": None})
        self.assertEqual(cfg.root_dir, self.root)
        self.assertEqual(cfg.storage_type, "posix")

    def test_creates_missing_directories(self):
        nested = os.path.join(self.root, "a", "b")
        cfg = self._resolve({"raiden_storage_path": nested + "/"})
        self.assertEqual(cfg.root_dir, nested)
        self.assertTrue(os.path.isdir(nested))

    def test_metadata_cache_is_set_through_properties(self):
        # The store's metadata cache is tuned with ordinary properties, passed
        # on unread like the rest; raiden checks the values.
        os.environ.update(
            RAIDEN_STORAGE_PATH=self.root,
            RAIDEN_STORAGE_PROPERTIES="metadata_cache_max_entries=-1",
        )
        cfg = self._resolve(
            {"raiden_storage_properties": {"metadata_cache_ttl_secs": 300}}
        )
        self.assertEqual(
            cfg.properties,
            (("metadata_cache_max_entries", "-1"), ("metadata_cache_ttl_secs", "300")),
        )

    def test_properties_merge_key_by_key(self):
        os.environ.update(
            RAIDEN_STORAGE_PATH=self.root,
            RAIDEN_STORAGE_PROPERTIES=(
                " direct_io=true, storage_io_thread_pool_size=32,"
            ),
        )
        cfg = self._resolve(
            {
                "raiden_storage_properties": {
                    "storage_io_thread_pool_size": 64,
                    "lookup_batch_size": 16,
                    # Empty, so the env value stays.
                    "direct_io": None,
                    # Unknown keys pass through: raiden reads what it knows.
                    "future_knob": "x",
                }
            }
        )
        self.assertEqual(
            cfg.properties,
            (
                ("direct_io", "true"),
                ("future_knob", "x"),
                ("lookup_batch_size", "16"),
                ("storage_io_thread_pool_size", "64"),
            ),
        )

    def test_property_values_become_raiden_strings(self):
        cfg = self._resolve(
            {
                "raiden_storage_path": self.root,
                "raiden_storage_properties": {
                    "direct_io": False,
                    "ratio": 0.5,
                    "blank": " ",
                },
            }
        )
        self.assertEqual(cfg.properties, (("direct_io", "false"), ("ratio", "0.5")))
        # Extra config takes the env var's string form too.
        cfg = self._resolve(
            {
                "raiden_storage_path": self.root,
                "raiden_storage_properties": "direct_io=true",
            }
        )
        self.assertEqual(cfg.properties, (("direct_io", "true"),))

    def test_env_property_the_connector_sets_is_refused(self):
        os.environ.update(
            RAIDEN_STORAGE_PATH=self.root,
            RAIDEN_STORAGE_PROPERTIES="capacity_bytes=5",
        )
        with self.assertRaisesRegex(
            ValueError, "capacity_bytes.*RAIDEN_STORAGE_CAPACITY_GB"
        ):
            self._resolve()

    def test_rejects_bad_settings(self):
        properties = "raiden_storage_properties"
        cases = {
            "unsupported type": ({"raiden_storage_type": "s3"}, {}, "not supported"),
            "relative path": ({"raiden_storage_path": "kv"}, {}, "absolute"),
            "pipeline parallel": ({}, {"pp_size": 2}, "pp_size=2"),
            "skip flag not a boolean": (
                {"experimental_raiden_storage_skip_parallelism_check": "maybe"},
                {},
                "must be true or false",
            ),
            "capacity not a number": (
                {"raiden_storage_capacity_gb": "x"},
                {},
                "positive",
            ),
            "zero capacity": ({"raiden_storage_capacity_gb": "0"}, {}, "positive"),
            "negative capacity": ({"raiden_storage_capacity_gb": "-1"}, {}, "positive"),
            "infinite capacity": (
                {"raiden_storage_capacity_gb": "inf"},
                {},
                "positive",
            ),
            "property without a value": (
                {properties: "direct_io"},
                {},
                "not key=value",
            ),
            "repeated property": ({properties: "a=1,a=2"}, {}, "repeated key 'a'"),
            "empty property key": ({properties: "=1"}, {}, "empty or repeated key"),
            "property the connector sets": (
                {properties: {"root_dir": "/x"}},
                {},
                "'root_dir' is set by the connector, from raiden_storage_path",
            ),
            "TP size property": (
                {properties: {"tp_size": 2}},
                {},
                "parallel config",
            ),
            "PCP size property": (
                {properties: {"pcp_size": 2}},
                {},
                "parallel config",
            ),
            "PP size property": (
                {properties: {"pp_size": 2}},
                {},
                "parallel config",
            ),
            "nested property value": (
                {properties: {"a": {"b": 1}}},
                {},
                "string, number or boolean",
            ),
            "properties not a mapping": (
                {properties: ["direct_io=true"]},
                {},
                "mapping or a string",
            ),
        }
        for name, (extra, kwargs, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self._resolve({"raiden_storage_path": self.root, **extra}, **kwargs)

    def test_pipeline_parallel_needs_the_experimental_flag(self):
        from vllm_torchtpu.offload import raiden_store as rs

        flag = "experimental_raiden_storage_skip_parallelism_check"
        env_flag = flag.upper()
        on = {"raiden_storage_path": self.root}
        # The refusal names the way out.
        with self.assertRaisesRegex(ValueError, f"pp_size=2.*{env_flag}"):
            self._resolve(on, pp_size=2)
        # Either source turns it into a warning; a set extra-config value wins.
        cases = {
            "extra config": ({flag: True}, {}),
            "extra config string": ({flag: "yes"}, {}),
            "env": ({}, {env_flag: "1"}),
            "empty extra config value": ({flag: ""}, {env_flag: "on"}),
        }
        for name, (extra, env) in cases.items():
            with (
                self.subTest(name),
                patch.dict(os.environ, env),
                patch.object(rs.logger, "warning") as warning,
            ):
                self.assertIsNotNone(self._resolve({**on, **extra}, pp_size=2))
                warning.assert_called_once()
                self.assertIn("pp_size=2", warning.call_args.args[1])
        with (
            patch.dict(os.environ, {env_flag: "true"}),
            self.assertRaisesRegex(ValueError, "pp_size=2"),
        ):
            self._resolve({**on, flag: False}, pp_size=2)
        # Without pipeline parallelism the flag changes nothing.
        with patch.object(rs.logger, "warning") as warning:
            self.assertEqual(self._resolve({**on, flag: True}), self._resolve(on))
            warning.assert_not_called()
        # A misspelled variable stops startup, as for every env_bool flag.
        with (
            patch.dict(os.environ, {env_flag: "maybe"}),
            self.assertRaisesRegex(ValueError, env_flag),
        ):
            self._resolve(on)

    def test_requires_pythonhashseed(self):
        del os.environ["PYTHONHASHSEED"]
        with self.assertRaisesRegex(ValueError, "PYTHONHASHSEED"):
            self._resolve({"raiden_storage_path": self.root})

    def test_rejects_uncreatable_directory(self):
        blocker = os.path.join(self.root, "file")
        with open(blocker, "w"):
            pass
        with self.assertRaisesRegex(ValueError, "cannot create"):
            self._resolve({"raiden_storage_path": os.path.join(blocker, "kv")})

    def test_rejects_unwritable_directory(self):
        # Patched rather than chmod-ed: permissions do not stop root.
        with (
            patch.object(os, "access", return_value=False),
            self.assertRaisesRegex(ValueError, "not writable"),
        ):
            self._resolve({"raiden_storage_path": self.root})


class TestStorageBackendConfigs(unittest.TestCase):
    """What the store and each worker are told about the storage tier."""

    def test_store_config(self):
        from vllm_torchtpu.offload import raiden_store as rs

        cfg = rs.build_store_storage_backend_config(
            FAKE_STORAGE_IMPL, _storage_config(), rs.StorageRankCoords(0, 4)
        )
        self.assertEqual(cfg.type, "posix")
        # The store finds a block by its shard files, whose paths come from the
        # declared parallelism axes. The store holds no shard, so it sets sizes
        # only, leaving ranks at -1.
        self.assertEqual(
            (
                cfg.parallelism.tp_size,
                cfg.parallelism.tp_rank,
                cfg.parallelism.pcp_size,
                cfg.parallelism.pp_size,
            ),
            (4, -1, -1, -1),
        )
        self.assertEqual(
            cfg.properties,
            {
                "root_dir": "/mnt/kv",
                "model_name": "org/model",
                "capacity_bytes": str(1 << 30),
            },
        )

    def test_pass_through_properties_reach_store_and_workers(self):
        from vllm_torchtpu.offload import raiden_store as rs

        properties = {
            "direct_io": "true",
            # Only the store builds the metadata cache; workers check these
            # values when they build their backend, then ignore them.
            "metadata_cache_max_entries": "1024",
            "metadata_cache_ttl_secs": "-1",
        }
        storage = _storage_config(properties=tuple(sorted(properties.items())))
        store = rs.build_store_storage_backend_config(
            FAKE_STORAGE_IMPL, storage, rs.StorageRankCoords(0, 4)
        )
        worker = rs.build_worker_storage_backend_config(
            FAKE_STORAGE_IMPL, storage, rs.StorageRankCoords(1, 4)
        )
        for cfg in (store, worker):
            for key, value in properties.items():
                self.assertEqual(cfg.properties[key], value)

    def test_worker_config(self):
        from vllm_torchtpu.offload import raiden_store as rs

        cfg = rs.build_worker_storage_backend_config(
            FAKE_STORAGE_IMPL, _storage_config(), rs.StorageRankCoords(2, 4)
        )
        self.assertEqual(cfg.type, "posix")
        self.assertEqual(
            (
                cfg.parallelism.tp_rank,
                cfg.parallelism.tp_size,
                cfg.parallelism.pcp_rank,
                cfg.parallelism.pcp_size,
                cfg.parallelism.pp_rank,
                cfg.parallelism.pp_size,
            ),
            (2, 4, -1, -1, -1, -1),
        )
        self.assertEqual(
            cfg.properties,
            {
                "root_dir": "/mnt/kv",
                "model_name": "org/model",
                "capacity_bytes": str(1 << 30),
            },
        )

    def test_unset_capacity_is_not_sent(self):
        from vllm_torchtpu.offload import raiden_store as rs

        cfg = rs.build_store_storage_backend_config(
            FAKE_STORAGE_IMPL,
            _storage_config(capacity_bytes=0),
            rs.StorageRankCoords(0, 1),
        )
        self.assertNotIn("capacity_bytes", cfg.properties)

    def test_tpu_sync_without_backend_config_fails(self):
        from vllm_torchtpu.offload import raiden_store as rs

        with self.assertRaisesRegex(RuntimeError, "BackendConfig"):
            rs.build_worker_storage_backend_config(
                SimpleNamespace(), _storage_config(), rs.StorageRankCoords(0, 1)
            )

    def test_rank_coords_are_checked(self):
        from vllm_torchtpu.offload.raiden_store import StorageRankCoords

        cases = (
            {"tp_rank": -1, "tp_size": 4},
            {"tp_rank": 4, "tp_size": 4},
            {"tp_rank": 0, "tp_size": 0},
            {"tp_rank": 0, "tp_size": 1, "pcp_rank": 2, "pcp_size": 2},
            {"tp_rank": 0, "tp_size": 1, "pcp_rank": -1, "pcp_size": 2},
            {"tp_rank": 0, "tp_size": 1, "pcp_rank": 0, "pcp_size": 0},
            {"tp_rank": 0, "tp_size": 1, "pp_rank": 2, "pp_size": 2},
            {"tp_rank": 0, "tp_size": 1, "pp_rank": -1, "pp_size": 2},
            {"tp_rank": 0, "tp_size": 1, "pp_rank": 0, "pp_size": 0},
        )
        for kwargs in cases:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                StorageRankCoords(**kwargs)

    def test_pcp_ranks_get_their_own_shard_files(self):
        from vllm_torchtpu.offload import raiden_store as rs

        # PP -> PCP -> TP major order.
        coords = rs.StorageRankCoords(
            tp_rank=1, tp_size=2, pcp_rank=3, pcp_size=4, pp_rank=1, pp_size=2
        )
        self.assertEqual((coords.storage_rank, coords.storage_size), (15, 16))
        # The shard a rank writes is its index among the engine's workers.
        self.assertEqual(coords.engine_rank, coords.storage_rank)
        # Every (PP, PCP, TP) tuple gets a distinct engine rank, and the
        # ranks fill [0, world_size).
        ranks = sorted(
            rs.StorageRankCoords(
                tp, 2, pcp_rank=pcp, pcp_size=4, pp_rank=pp, pp_size=2
            ).engine_rank
            for pp in range(2)
            for pcp in range(4)
            for tp in range(2)
        )
        self.assertEqual(ranks, list(range(16)))
        # PCP=8, TP=1: PCP is declared alongside TP=1 (pcp8_r5_tp1_r0).
        worker = rs.build_worker_storage_backend_config(
            FAKE_STORAGE_IMPL,
            _storage_config(),
            rs.StorageRankCoords(0, 1, pcp_rank=5, pcp_size=8),
        )
        self.assertEqual(
            (
                worker.parallelism.tp_rank,
                worker.parallelism.tp_size,
                worker.parallelism.pcp_rank,
                worker.parallelism.pcp_size,
                worker.parallelism.pp_rank,
                worker.parallelism.pp_size,
            ),
            (0, 1, 5, 8, -1, -1),
        )
        store = rs.build_store_storage_backend_config(
            FAKE_STORAGE_IMPL,
            _storage_config(),
            rs.StorageRankCoords(0, 1, pcp_size=8),
        )
        self.assertEqual(
            (
                store.parallelism.tp_size,
                store.parallelism.pcp_size,
                store.parallelism.pp_size,
            ),
            (1, 8, -1),
        )

    def test_worker_coords_come_from_tp_and_pcp_groups(self):
        from vllm_torchtpu.offload import raiden_store as rs

        with (
            patch(
                "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
                return_value=3,
            ),
            patch(
                "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
                return_value=4,
            ),
            patch("vllm_torchtpu.distributed.pcp.get_pcp_rank", return_value=1),
            patch("vllm_torchtpu.distributed.pcp.get_pcp_world_size", return_value=2),
            patch(
                "vllm.distributed.parallel_state.get_pp_group",
                return_value=SimpleNamespace(rank_in_group=1, world_size=2),
            ),
        ):
            coords = rs.worker_storage_rank_coords()
        self.assertEqual(
            coords,
            rs.StorageRankCoords(
                tp_rank=3, tp_size=4, pcp_rank=1, pcp_size=2, pp_rank=1, pp_size=2
            ),
        )


def _get_manager_and_worker(
    spec,
    *,
    tp_rank=2,
    tp_world_size=4,
    pcp_rank=0,
    pcp_world_size=1,
    pp_rank=0,
    pp_world_size=1,
):
    """Build the spec's manager and worker over stubbed parallel groups and
    return the kwargs each was constructed with."""
    with (
        _fake_tpu_sync(FAKE_STORAGE_IMPL),
        patch(
            "vllm_torchtpu.offload.raiden_store.RaidenOffloadingManager"
        ) as manager_cls,
        patch(
            "vllm_torchtpu.offload.raiden_store.RaidenStoreOffloadingWorker"
        ) as worker_cls,
        # World rank 6 is TP rank 2 of the second data parallel replica.
        # The worker must not register under it (see TestWorkerNodeId).
        patch(
            "vllm.distributed.parallel_state.get_world_group",
            return_value=SimpleNamespace(rank_in_group=6),
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
            return_value=tp_world_size,
        ),
        patch("vllm_torchtpu.distributed.pcp.get_pcp_rank", return_value=pcp_rank),
        patch(
            "vllm_torchtpu.distributed.pcp.get_pcp_world_size",
            return_value=pcp_world_size,
        ),
        patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=SimpleNamespace(
                rank_in_group=pp_rank, world_size=pp_world_size
            ),
        ),
    ):
        spec.get_manager()
        spec.get_worker(MagicMock())
    return manager_cls.call_args.kwargs, worker_cls.call_args.kwargs


class TestStorageSpec(unittest.TestCase):
    """The spec resolves the tier when it is built, in the scheduler and in
    every worker, and hands the store and each worker its own config."""

    def setUp(self):
        _isolate_storage_env(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def _get_manager_and_worker(self, spec, **kwargs):
        return _get_manager_and_worker(spec, **kwargs)

    def test_off_passes_no_configs(self):
        spec = _build_spec({})
        self.assertIsNone(spec.storage_config)
        self.assertEqual(spec.dp_rank, 0)
        manager_kwargs, worker_kwargs = self._get_manager_and_worker(spec)
        self.assertEqual(manager_kwargs["secondary_backend_configs"], [])
        self.assertEqual(manager_kwargs["dp_rank"], 0)
        self.assertEqual(worker_kwargs["backend_configs"], [])

    def test_global_dp_rank_forwarded_to_manager(self):
        from vllm_torchtpu.offload import raiden_store as rs

        # Multi-host DP: port offsets by local DP rank while KVCacheStore
        # telemetry and RaidenId suffix use the global DP rank.
        spec = _build_spec({}, dp_rank=3, dp_rank_local=1)
        self.assertEqual(spec.dp_rank, 3)
        manager_kwargs, _ = self._get_manager_and_worker(spec)
        self.assertEqual(manager_kwargs["dp_rank"], 3)
        self.assertEqual(
            manager_kwargs["raiden_controller_port"],
            rs._DEFAULT_CONTROLLER_PORT + 1,
        )
        self.assertEqual(manager_kwargs["raiden_job_name"], "vllm-offload-engine-dp3")

        # Unset local DP rank falls back to global DP rank for port offset.
        fallback_spec = _build_spec({}, dp_rank=3, dp_rank_local=None)
        self.assertEqual(
            fallback_spec.raiden_controller_port,
            rs._DEFAULT_CONTROLLER_PORT + 3,
        )

    def test_on_configures_store_and_worker(self):
        spec = _build_spec(
            {
                "raiden_storage_path": self.root,
                "raiden_storage_properties": {"direct_io": True},
            }
        )
        self.assertEqual(
            spec.storage_config,
            _storage_config(
                root_dir=self.root,
                capacity_bytes=0,
                properties=(("direct_io", "true"),),
            ),
        )
        manager_kwargs, worker_kwargs = self._get_manager_and_worker(spec)
        (store_cfg,) = manager_kwargs["secondary_backend_configs"]
        self.assertEqual(store_cfg.properties["root_dir"], self.root)
        self.assertEqual(store_cfg.parallelism.tp_size, 4)
        self.assertEqual(store_cfg.parallelism.pcp_size, -1)
        self.assertEqual(store_cfg.parallelism.pp_size, -1)
        self.assertNotIn("tp_size", store_cfg.properties)
        self.assertEqual(store_cfg.properties["direct_io"], "true")
        # The worker registers under its engine-local rank -- its TP rank
        # here, not its world rank -- and writes as its TP rank.
        self.assertEqual(worker_kwargs["rank"], 2)
        (worker_cfg,) = worker_kwargs["backend_configs"]
        self.assertEqual(
            (worker_cfg.parallelism.tp_rank, worker_cfg.parallelism.tp_size), (2, 4)
        )
        self.assertEqual(worker_cfg.properties["direct_io"], "true")

    def test_pcp_without_tp_writes_one_file_per_pcp_rank(self):
        # PCP=8, TP=1, the interleaved layout: each PCP rank holds a different
        # token chunk of every block, so each writes a file of its own.
        spec = _build_spec({"raiden_storage_path": self.root}, tp_size=1, pcp_size=8)
        manager_kwargs, worker_kwargs = self._get_manager_and_worker(
            spec, tp_rank=0, tp_world_size=1, pcp_rank=5, pcp_world_size=8
        )
        (store_cfg,) = manager_kwargs["secondary_backend_configs"]
        self.assertEqual(
            (store_cfg.parallelism.tp_size, store_cfg.parallelism.pcp_size), (1, 8)
        )
        (worker_cfg,) = worker_kwargs["backend_configs"]
        self.assertEqual(
            (
                worker_cfg.parallelism.tp_rank,
                worker_cfg.parallelism.tp_size,
                worker_cfg.parallelism.pcp_rank,
                worker_cfg.parallelism.pcp_size,
            ),
            (0, 1, 5, 8),
        )

    def test_worker_groups_must_match_config(self):
        spec = _build_spec({"raiden_storage_path": self.root})
        with self.assertRaisesRegex(AssertionError, "worker group sizes TP=2"):
            self._get_manager_and_worker(spec, tp_rank=0, tp_world_size=2)
        spec = _build_spec({"raiden_storage_path": self.root}, tp_size=1, pcp_size=8)
        with self.assertRaisesRegex(AssertionError, "PCP=4, PP=1 != configured"):
            self._get_manager_and_worker(
                spec, tp_rank=0, tp_world_size=1, pcp_rank=0, pcp_world_size=4
            )
        # The node id the worker registers under comes from the same groups,
        # so the check holds without a storage tier too.
        spec = _build_spec({})
        with self.assertRaisesRegex(AssertionError, "worker group sizes TP=2"):
            self._get_manager_and_worker(spec, tp_rank=0, tp_world_size=2)

    def test_bad_setting_stops_construction(self):
        with self.assertRaisesRegex(ValueError, "pp_size=2"):
            _build_spec({"raiden_storage_path": self.root}, pp_size=2)

    def test_experimental_flag_lets_pipeline_parallel_start(self):
        from vllm_torchtpu.offload import raiden_store as rs

        with patch.object(rs.logger, "warning") as warning:
            spec = _build_spec(
                {
                    "raiden_storage_path": self.root,
                    "experimental_raiden_storage_skip_parallelism_check": True,
                },
                pp_size=2,
            )
        self.assertEqual(spec.storage_config.root_dir, self.root)
        warning.assert_called_once()
        manager_kwargs, worker_kwargs = self._get_manager_and_worker(
            spec, pp_rank=1, pp_world_size=2
        )
        (store_cfg,) = manager_kwargs["secondary_backend_configs"]
        self.assertEqual(
            (store_cfg.parallelism.tp_size, store_cfg.parallelism.pp_size), (4, 2)
        )
        (worker_cfg,) = worker_kwargs["backend_configs"]
        self.assertEqual(
            (
                worker_cfg.parallelism.tp_rank,
                worker_cfg.parallelism.tp_size,
                worker_cfg.parallelism.pp_rank,
                worker_cfg.parallelism.pp_size,
            ),
            (2, 4, 1, 2),
        )


class TestWorkerNodeId(unittest.TestCase):
    """The node id a worker registers with its engine's store under.

    It is the worker's index within the engine, [0, world_size), from its
    TP, PCP, and PP group ranks (PP -> PCP -> TP major, the order vLLM lays an
    engine's ranks out in). The store -- one per data-parallel replica --
    requires node ids to form that dense range once a global registry is
    configured, and pairs P2P transfers on them (this replica's worker k
    reads from the peer's worker k). The world group's rank is not that:
    under DP + EP it is the global `dp_rank * world_size + k`, which made
    every replica but the first fail KVCacheStore construction with "worker
    node ids must form the dense range [0, 1)".
    """

    def setUp(self):
        _isolate_storage_env(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def test_node_id_is_the_engine_local_rank_not_the_world_rank(self):
        # DP=8, TP=1, EP: the only worker of the second replica has world
        # rank 6 and must register as 0.
        spec = _build_spec({}, tp_size=1)
        _, worker_kwargs = _get_manager_and_worker(spec, tp_rank=0, tp_world_size=1)
        self.assertEqual(worker_kwargs["rank"], 0)
        # TP=4: TP rank 2 of the second replica (world rank 6) registers as 2.
        _, worker_kwargs = _get_manager_and_worker(_build_spec({}))
        self.assertEqual(worker_kwargs["rank"], 2)

    def test_node_id_orders_pp_pcp_tp_major(self):
        # TP=4, PCP=2: (pcp 1, tp 3) is worker 1 * 4 + 3.
        spec = _build_spec({}, tp_size=4, pcp_size=2)
        _, worker_kwargs = _get_manager_and_worker(
            spec, tp_rank=3, tp_world_size=4, pcp_rank=1, pcp_world_size=2
        )
        self.assertEqual(worker_kwargs["rank"], 7)
        # TP=4, PP=2: (pp 1, tp 2) is worker 1 * 4 + 2.
        spec = _build_spec({}, tp_size=4, pp_size=2)
        _, worker_kwargs = _get_manager_and_worker(
            spec, tp_rank=2, tp_world_size=4, pp_rank=1, pp_world_size=2
        )
        self.assertEqual(worker_kwargs["rank"], 6)

    def test_node_id_matches_the_storage_shard(self):
        # One identity for both: the shard file a worker writes is the one
        # a peer's worker of the same node id holds in host memory.
        spec = _build_spec({"raiden_storage_path": self.root}, tp_size=2, pcp_size=4)
        _, worker_kwargs = _get_manager_and_worker(
            spec, tp_rank=1, tp_world_size=2, pcp_rank=3, pcp_world_size=4
        )
        (worker_cfg,) = worker_kwargs["backend_configs"]
        self.assertEqual(worker_kwargs["rank"], 3 * 2 + 1)
        self.assertEqual(
            (worker_cfg.parallelism.pcp_rank, worker_cfg.parallelism.tp_rank), (3, 1)
        )


class TestStoragePlumbing(unittest.TestCase):
    """Storage configs reach raiden's KVCacheStore and KVCacheManager
    constructors, and neither gets a new argument while the tier is off."""

    def setUp(self):
        self.store_kwargs: list[dict] = []
        self.manager_kwargs: list[dict] = []
        store_kwargs, manager_kwargs = self.store_kwargs, self.manager_kwargs

        class RecordingKVCacheStore:
            def __init__(self, **kwargs):
                store_kwargs.append(kwargs)
                self.raiden_id = object()
                self.raiden_controller_address = "127.0.0.1:0"
                self.store_server_address = ""

        class RecordingKVCacheManager:
            def __init__(self, **kwargs):
                manager_kwargs.append(kwargs)

        impl = SimpleNamespace(
            KVCacheStore=RecordingKVCacheStore,
            RaidenId=lambda *args: args,
            BlockStatus=FakeBlockStatus,
            RaidenBlockId=FakeRaidenBlockId,
        )
        patcher = _fake_tpu_sync(impl, kv_cache_manager_cls=RecordingKVCacheManager)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_store_gets_storage_configs_only_when_set(self):
        make_manager(None)
        cfg = object()
        make_manager(None, secondary_backend_configs=[cfg])
        plain, tiered = self.store_kwargs
        self.assertNotIn("secondary_backend_configs", plain)
        self.assertEqual(tiered["secondary_backend_configs"], [cfg])

    def test_store_raiden_id_carries_dp_rank(self):
        make_manager(None)
        make_manager(None, dp_rank=2)
        plain, multi_dp = self.store_kwargs
        self.assertEqual(plain["raiden_id"], ("test", "0", "kv_cache", 0))
        self.assertEqual(multi_dp["raiden_id"], ("test", "0", "kv_cache", 2))
        self.assertNotIn("dp_rank", plain)
        self.assertNotIn("dp_rank", multi_dp)
        with self.assertRaisesRegex(ValueError, "dp_rank must be non-negative"):
            make_manager(None, dp_rank=-1)

    def _start_worker(self, **kwargs):
        import torch
        from vllm.v1.kv_offload.base import (
            CanonicalKVCacheRef,
            CanonicalKVCaches,
            CanonicalKVCacheTensor,
        )

        from vllm_torchtpu.offload.raiden_store import RaidenStoreOffloadingWorker

        # A kernel block is 16 x 2 x 2 x 8 bf16 values; a page holds four.
        page_bytes = 4 * 16 * 2 * 2 * 8 * 2
        kv_caches = CanonicalKVCaches(
            tensors=[
                CanonicalKVCacheTensor(
                    tensor=torch.zeros(2, page_bytes, dtype=torch.int8),
                    page_size_bytes=page_bytes,
                )
            ],
            group_data_refs=[
                [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_bytes)]
            ],
        )
        with (
            patch(
                "vllm_torchtpu.offload.raiden_store.resolve_kernel_geometry",
                return_value=(16, (16, 2, 2, 8), torch.bfloat16, 64),
            ),
            patch.object(
                RaidenStoreOffloadingWorker, "_controller_reachable", return_value=True
            ),
        ):
            worker = RaidenStoreOffloadingWorker(
                kv_caches,
                vllm_config=MagicMock(),
                kv_cache_config=MagicMock(),
                host_blocks_to_allocate=8,
                controller_address="127.0.0.1:1",
                rank=0,
                **kwargs,
            )
            # Registration runs on the worker's background thread.
            worker._register_thread.join(timeout=10.0)
        self.addCleanup(worker.shutdown)
        self.assertFalse(worker._register_thread.is_alive())

    def test_worker_registers_storage_backend_only_when_set(self):
        self._start_worker()
        cfg = object()
        self._start_worker(backend_configs=[cfg])
        plain, tiered = self.manager_kwargs
        self.assertNotIn("backend_configs", plain)
        self.assertEqual(tiered["backend_configs"], [cfg])


class TestDivergedHybridHitLookup(unittest.TestCase):
    """The offload child's lookup on a diverged hybrid hit.

    With TPU_RAIDEN_PREFIX_AWARE_LOAD=1 the connector reports
    supports_divergent_local_hybrid_hits, so the scheduler may start from a
    full-attention local hit deeper than the Mamba one. That is safe because
    the lookup treats a Mamba group as a one-chunk window: a host hit ends
    where the store holds the recurrent state, and without it the answer is
    0, which makes the scheduler fall back to the common boundary. These run
    the real lookup (upstream OffloadingConnectorScheduler, not patched) and
    the real RaidenOffloadingManager over the fake store.
    """

    BLOCK = 16
    # Five full blocks; the last prompt token is always recomputed.
    PROMPT = 5 * BLOCK + 1
    # Full-attention local hit: chunk 0. The Mamba state for it is absent.
    LOCAL = BLOCK
    ATTN, MAMBA = 0, 1

    def setUp(self):
        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)
        self.scheduler = _make_real_scheduler(
            self.manager, block_size=self.BLOCK, hybrid=True
        )
        self.request = _make_hashed_request("req", self.PROMPT, self.BLOCK)
        self.scheduler.on_new_request(self.request)

    def _key(self, group: int, chunk: int):
        from vllm.v1.kv_offload.base import make_offload_key

        return make_offload_key(self.request.block_hashes[chunk], group)

    def _seed(self, group: int, *chunks: int) -> None:
        for chunk in chunks:
            seed_host_entries(self.store, self._key(group, chunk))

    def _hit(self) -> int | None:
        hit, _ = self.scheduler.get_num_new_matched_tokens(self.request, self.LOCAL)
        return hit

    def test_rejects_synchronous_loads(self):
        # Raiden loads land asynchronously, so a load upstream schedules as
        # synchronous would let the step's forward read blocks still in flight.
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        spec, vllm_config, kv_cache_config = _make_scheduler_args(
            self.manager, block_size=self.BLOCK, hybrid=True
        )
        spec = SimpleNamespace(
            **{**vars(spec), "extra_config": {"sync_load_budget_bytes": 1}}
        )
        with self.assertRaisesRegex(ValueError, "sync_load_budget_bytes"):
            TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)

    def test_no_hit_without_the_recurrent_state(self):
        # Attention chunks 1-3 are on the host but no Mamba state is: loading
        # them would leave the request without the state at their end.
        self._seed(self.ATTN, 1, 2, 3)
        self.assertEqual(self._hit(), 0)

    def test_hit_ends_at_the_recurrent_state_and_loads_its_block(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        self._seed(self.ATTN, 1, 2, 3)
        self._seed(self.MAMBA, 3)
        self.assertEqual(self._hit(), 3 * self.BLOCK)

        # Block 0 of each group is the local hit. A Mamba group holds null
        # blocks below the boundary and a fresh block at its end.
        attn_blocks = [KVCacheBlock(block_id) for block_id in (10, 11, 12, 13)]
        mamba_blocks = [KVCacheBlock(0) for _ in range(3)] + [KVCacheBlock(23)]
        for block in mamba_blocks[:3]:
            block.is_null = True
        self.scheduler.update_state_after_alloc(
            self.request,
            KVCacheBlocks(blocks=(attn_blocks, mamba_blocks)),
            3 * self.BLOCK,
        )
        (job,) = self.scheduler._current_batch_load_jobs.values()
        self.assertEqual(list(job.dst_spec.block_ids), [11, 12, 13, 23])
        (status,) = self.scheduler._jobs.values()
        loaded = {self._key(self.ATTN, chunk) for chunk in (1, 2, 3)}
        self.assertEqual(set(status.keys), loaded | {self._key(self.MAMBA, 3)})
        # prepare_load pinned the Mamba state's host blocks for the transfer.
        for sub_hash in sub_hashes(self._key(self.MAMBA, 3)):
            self.assertEqual(self.store.entries[sub_hash].pin_count, 1)

    def test_hit_stops_at_an_earlier_recurrent_state(self):
        # The state is on the host at chunk 2 but not at chunk 3, so the hit
        # ends at chunk 2 although attention reaches chunk 3.
        self._seed(self.ATTN, 1, 2, 3)
        self._seed(self.MAMBA, 2)
        self.assertEqual(self._hit(), 2 * self.BLOCK)


class TestDenseDpIndex(unittest.TestCase):
    """Dense (non-MoE) DP>1: vLLM's EngineCore resets
    `data_parallel_rank` to 0 via `reconfigure_for_independent_dp_rank()`,
    so the spec must read the surviving `data_parallel_index`."""

    def setUp(self):
        _isolate_storage_env(self)

    def test_dp_index_reaches_raiden_id_and_job_name_suffix(self):
        from vllm_torchtpu.offload import raiden_store as rs

        spec = _build_spec({}, dp_rank=0, dp_rank_local=0, dp_index=2)
        self.assertEqual(spec.dp_rank, 2)
        # Job-name suffix and RaidenId follow data_parallel_index; port offset
        # still follows data_parallel_rank_local.
        self.assertEqual(spec.raiden_job_name, "vllm-offload-engine-dp2")
        self.assertEqual(spec.raiden_controller_port, rs._DEFAULT_CONTROLLER_PORT)

        manager_kwargs, _ = _get_manager_and_worker(spec)
        self.assertEqual(manager_kwargs["dp_rank"], 2)
        self.assertEqual(manager_kwargs["raiden_job_name"], "vllm-offload-engine-dp2")

        store_kwargs: list[dict] = []

        class RecordingKVCacheStore:
            def __init__(self, **kwargs):
                store_kwargs.append(kwargs)
                self.raiden_id = object()
                self.raiden_controller_address = "127.0.0.1:0"
                self.store_server_address = ""

        impl = SimpleNamespace(
            KVCacheStore=RecordingKVCacheStore,
            RaidenId=lambda *args: args,
            BlockStatus=FakeBlockStatus,
            RaidenBlockId=FakeRaidenBlockId,
        )
        with _fake_tpu_sync(impl):
            # Replay the spec's exact manager kwargs into the real manager.
            rs.RaidenOffloadingManager(**manager_kwargs)
        (kwargs,) = store_kwargs
        job_name, _, _, data_replica_idx = kwargs["raiden_id"]
        self.assertEqual(data_replica_idx, 2)
        self.assertEqual(job_name, "vllm-offload-engine-dp2")


def _make_scheduler_args(manager, *, block_size: int = 16, hybrid: bool = False):
    """Arguments of TPURaidenOffloadingScheduler for a full-attention model,
    with a Mamba group as well if `hybrid`."""
    import torch
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.kv_offload.base import OffloadingKVEventsConfig

    attn = FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    groups = [KVCacheGroupSpec(["attn"], attn)]
    tokens_per_block = [block_size]
    spec_groups = [
        SimpleNamespace(
            group_id=0, tokens_per_block=block_size, sliding_window_size_in_chunks=None
        )
    ]
    if hybrid:
        mamba = MambaSpec(
            block_size=block_size,
            shapes=((2, 8),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
        )
        groups.append(KVCacheGroupSpec(["gdn"], mamba))
        tokens_per_block.append(block_size)
        spec_groups.append(
            SimpleNamespace(
                group_id=1, tokens_per_block=block_size, sliding_window_size_in_chunks=1
            )
        )

    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    # Only the fields the scheduler reads; the store spec's sizing and
    # control plane play no part in a lookup.
    spec = SimpleNamespace(
        config=SimpleNamespace(groups=spec_groups),
        blocks_per_chunk=1,
        tokens_per_block=tokens_per_block,
        tokens_per_hash=block_size,
        offload_prompt_only=False,
        extra_config={},
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda: manager,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None, enable_prefix_caching=True
        ),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
        parallel_config=SimpleNamespace(world_size=2, decode_context_parallel_size=1),
    )
    return spec, vllm_config, kv_cache_config


def _make_real_scheduler(manager, *, block_size: int = 16, hybrid: bool = False):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    return TPURaidenOffloadingScheduler(
        *_make_scheduler_args(manager, block_size=block_size, hybrid=hybrid)
    )


def _make_hashed_request(
    req_id: str, prompt_tokens: int, block_size: int = 16, first_token: int = 0
):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, 2)
    return Request(
        req_id,
        list(range(first_token, first_token + prompt_tokens)),
        params,
        None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


class TestHitSourcesBySource(unittest.TestCase):
    """Hit source attribution across HBM, host, P2P, and disk."""

    BLOCK = 16

    def test_mixed_host_p2p_disk_prefix_hit_split(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_global_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK)
        req = _make_hashed_request("req", 5 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)

        k = [make_offload_key(req.block_hashes[i], 0) for i in range(5)]
        # Chunk 0 is local HBM hit; chunk 1 is HOST; chunk 2 is P2P;
        # chunks 3 and 4 are SHARED_STORAGE (disk).
        seed_host_entries(store, k[1])
        seed_global_entries(store, k[2])
        seed_storage_entries(store, k[3])
        seed_storage_entries(store, k[4])

        ext_tokens, _ = sched.get_num_new_matched_tokens(req, self.BLOCK)
        self.assertEqual(ext_tokens, 4 * self.BLOCK)

        blocks = [KVCacheBlock(bid) for bid in (10, 11, 12, 13, 14)]
        sched.update_state_after_alloc(req, KVCacheBlocks(blocks=(blocks,)), ext_tokens)
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {
                CacheHitSource.HOST: self.BLOCK,
                CacheHitSource.P2P: self.BLOCK,
                CacheHitSource.DISK: 2 * self.BLOCK,
            },
        )

    def test_concurrent_promotion_to_host_before_prepare_load_updates_source(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_global_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK)
        req = _make_hashed_request("req", 2 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)

        k0 = make_offload_key(req.block_hashes[0], 0)
        seed_global_entries(store, k0)
        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, self.BLOCK)

        # Before prepare_load runs, a concurrent request lands k0 in host DRAM.
        seed_host_entries(store, k0)
        blocks = [KVCacheBlock(10), KVCacheBlock(11)]
        sched.update_state_after_alloc(req, KVCacheBlocks(blocks=(blocks,)), ext_tokens)
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {CacheHitSource.HOST: self.BLOCK},
        )

    def test_hybrid_hit_deduplicates_overlapping_groups(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK, hybrid=True)

        req = _make_hashed_request("req", 3 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)
        k_attn0 = make_offload_key(req.block_hashes[0], 0)
        k_attn1 = make_offload_key(req.block_hashes[1], 0)
        k_mamba1 = make_offload_key(req.block_hashes[1], 1)
        for key in (k_attn0, k_attn1, k_mamba1):
            seed_storage_entries(store, key)

        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, 2 * self.BLOCK)

        attn_blocks = [KVCacheBlock(10), KVCacheBlock(11)]
        mamba_null = KVCacheBlock(0)
        mamba_null.is_null = True
        mamba_blocks = [mamba_null, KVCacheBlock(21)]
        sched.update_state_after_alloc(
            req, KVCacheBlocks(blocks=(attn_blocks, mamba_blocks)), ext_tokens
        )
        # Hybrid Attention + Mamba over [0, 32) counts 32 tokens, not 48.
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {CacheHitSource.DISK: 2 * self.BLOCK},
        )

    def test_hybrid_hit_with_mixed_recurrent_state_counts_in_its_slowest_tier(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK, hybrid=True)
        req = _make_hashed_request("req", 3 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)

        # Attention chunks 0 and 1 are in host DRAM. The recurrent state at the
        # end of chunk 1 has three sub-blocks in host DRAM and one on disk.
        for chunk in (0, 1):
            seed_host_entries(store, make_offload_key(req.block_hashes[chunk], 0))
        *in_host, on_disk = sub_hashes(make_offload_key(req.block_hashes[1], 1))
        for sub_hash in in_host:
            store.entries[sub_hash] = _Entry(status=FakeBlockStatus.HOST)
        store.storage_entries.add(on_disk)

        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, 2 * self.BLOCK)
        mamba_null = KVCacheBlock(0)
        mamba_null.is_null = True
        sched.update_state_after_alloc(
            req,
            KVCacheBlocks(
                blocks=(
                    [KVCacheBlock(10), KVCacheBlock(11)],
                    [mamba_null, KVCacheBlock(21)],
                )
            ),
            ext_tokens,
        )
        # Restoring the state needs its disk sub-block, so the whole hit counts
        # as disk.
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {CacheHitSource.DISK: 2 * self.BLOCK},
        )

    def test_unpinned_load_reports_unspecified(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK)
        req = _make_hashed_request("req", 2 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)
        seed_host_entries(store, make_offload_key(req.block_hashes[0], 0))
        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, self.BLOCK)

        # The host pool evicts the key before prepare_load pins it.
        store.entries.clear()
        sched.update_state_after_alloc(
            req,
            KVCacheBlocks(blocks=([KVCacheBlock(10), KVCacheBlock(11)],)),
            ext_tokens,
        )
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {CacheHitSource.EXTERNAL_UNSPECIFIED: self.BLOCK},
        )

    def test_request_without_offload_hit_returns_empty_sources(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        store = FakeKVCacheStore()
        manager = make_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK)
        req = _make_hashed_request("req", 2 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)
        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, 0)

        sched.update_state_after_alloc(
            req, KVCacheBlocks(blocks=([KVCacheBlock(10), KVCacheBlock(11)],)), 0
        )
        self.assertEqual(sched.get_external_cache_hit_sources(req, 0), {})

    def test_two_requests_in_one_step_keep_their_own_sources(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK)
        num_tokens = 2 * self.BLOCK + 1
        host_req = _make_hashed_request("host_req", num_tokens, self.BLOCK)
        disk_req = _make_hashed_request(
            "disk_req", num_tokens, self.BLOCK, first_token=1000
        )
        seed_host_entries(store, make_offload_key(host_req.block_hashes[0], 0))
        seed_storage_entries(store, make_offload_key(disk_req.block_hashes[0], 0))

        # Both requests are admitted before the step's build_connector_meta.
        for req, block_ids in ((host_req, (10, 11)), (disk_req, (12, 13))):
            sched.on_new_request(req)
            ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
            self.assertEqual(ext_tokens, self.BLOCK)
            blocks = [KVCacheBlock(block_id) for block_id in block_ids]
            sched.update_state_after_alloc(
                req, KVCacheBlocks(blocks=(blocks,)), ext_tokens
            )
        self.assertEqual(
            sched.get_external_cache_hit_sources(host_req, self.BLOCK),
            {CacheHitSource.HOST: self.BLOCK},
        )
        self.assertEqual(
            sched.get_external_cache_hit_sources(disk_req, self.BLOCK),
            {CacheHitSource.DISK: self.BLOCK},
        )

    def test_mixed_sub_block_sources_within_single_key_preserve_host_tokens(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_global_manager(store)
        sched = _make_real_scheduler(manager, block_size=self.BLOCK)
        req = _make_hashed_request("mixed_sub_req", 2 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)

        # Single 16-token OffloadKey with factor=4 (4 tokens per sub-block):
        # s0, s1 (8 tokens) in HOST; s2 (4 tokens) in REMOTE (P2P);
        # s3 (4 tokens) in SHARED_STORAGE (DISK).
        k0 = make_offload_key(req.block_hashes[0], 0)
        s0, s1, s2, s3 = sub_hashes(k0)
        store.entries[s0] = _Entry(status=FakeBlockStatus.HOST)
        store.entries[s1] = _Entry(status=FakeBlockStatus.HOST)
        store.global_entries[s2] = FakeRaidenBlockId(
            raiden_id=object(), host_block_id=102, status=FakeBlockStatus.REMOTE
        )
        store.storage_entries.add(s3)

        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, self.BLOCK)

        sched.update_state_after_alloc(
            req,
            KVCacheBlocks(blocks=([KVCacheBlock(10), KVCacheBlock(11)],)),
            ext_tokens,
        )
        self.assertEqual(sched.get_external_cache_hit_sources(req, 0), {})
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {
                CacheHitSource.HOST: 8,
                CacheHitSource.P2P: 4,
                CacheHitSource.DISK: 4,
            },
        )

    def test_split_uses_group_ids_when_a_group_is_not_offloaded(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        store = FakeKVCacheStore()
        manager = make_manager(store)
        spec, vllm_config, kv_cache_config = _make_scheduler_args(
            manager, block_size=self.BLOCK
        )
        # vLLM offloads only the prefix-cacheable groups. With a group that is
        # not offloaded in front, the offloaded group has id 1 and is first in
        # the scheduler's group configs.
        groups = kv_cache_config.kv_cache_groups
        groups.insert(0, groups[0])
        spec.config.groups[0].group_id = 1
        sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
        req = _make_hashed_request("req", 2 * self.BLOCK + 1, self.BLOCK)
        sched.on_new_request(req)

        # Chunk 0 has three sub-blocks in host DRAM and one on disk.
        *in_host, on_disk = sub_hashes(make_offload_key(req.block_hashes[0], 1))
        for sub_hash in in_host:
            store.entries[sub_hash] = _Entry(status=FakeBlockStatus.HOST)
        store.storage_entries.add(on_disk)

        ext_tokens, _ = sched.get_num_new_matched_tokens(req, 0)
        self.assertEqual(ext_tokens, self.BLOCK)
        blocks = (
            [KVCacheBlock(20), KVCacheBlock(21)],
            [KVCacheBlock(10), KVCacheBlock(11)],
        )
        sched.update_state_after_alloc(req, KVCacheBlocks(blocks=blocks), ext_tokens)
        self.assertEqual(
            sched.get_external_cache_hit_sources(req, ext_tokens),
            {CacheHitSource.HOST: 12, CacheHitSource.DISK: 4},
        )

    def test_connectors_forward_the_hit_split_hooks_to_the_scheduler(self):
        """vLLM's scheduler calls the hooks on the connector it holds."""
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorBase_V1,
        )
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
            TPUMultiConnector,
        )
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
            TPURaidenOffloadingScheduler,
        )

        for through_multi_connector in (False, True):
            with self.subTest(through_multi_connector=through_multi_connector):
                store = FakeKVCacheStore()
                manager = make_manager(store)
                spec, vllm_config, kv_cache_config = _make_scheduler_args(
                    manager, block_size=self.BLOCK
                )
                # __init__ would create the Raiden store, so set only the two
                # attributes that the hooks read.
                offload = object.__new__(TPURaidenOffloadingConnector)
                offload._kv_cache_config = kv_cache_config
                offload.connector_scheduler = TPURaidenOffloadingScheduler(
                    spec, vllm_config, kv_cache_config
                )
                connector = offload
                if through_multi_connector:
                    # The first child has no hit, so the offload child is chosen.
                    no_hit = MagicMock(spec=KVConnectorBase_V1)
                    no_hit.get_num_new_matched_tokens.return_value = (0, False)
                    connector = object.__new__(TPUMultiConnector)
                    connector._connectors = [no_hit, offload]
                    connector._requests_to_connector = {}

                req = _make_hashed_request("req", 2 * self.BLOCK + 1, self.BLOCK)
                connector.on_new_request(req)
                host_key, disk_key = (
                    make_offload_key(block_hash, 0) for block_hash in req.block_hashes
                )
                seed_host_entries(store, host_key)
                seed_storage_entries(store, disk_key)
                ext_tokens, _ = connector.get_num_new_matched_tokens(req, 0)
                self.assertEqual(ext_tokens, 2 * self.BLOCK)

                blocks = [KVCacheBlock(block_id) for block_id in (10, 11, 12)]
                connector.update_state_after_alloc(
                    req, KVCacheBlocks(blocks=(blocks,)), ext_tokens
                )
                self.assertEqual(
                    connector.get_external_cache_hit_sources(req, ext_tokens),
                    {CacheHitSource.HOST: self.BLOCK, CacheHitSource.DISK: self.BLOCK},
                )


class TestPrepareLoadKeySources(unittest.TestCase):
    """prepare_load returns the tier of each sub-block of each key it accepts."""

    def test_load_from_the_host_pool_is_all_host(self):
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_manager(store)
        keys = [_key(0), _key(1)]
        for key in keys:
            seed_host_entries(store, key)

        spec = manager.prepare_load(keys, _ctx())

        all_host = ((CacheHitSource.HOST, 4),)
        self.assertEqual(spec.key_sources, {_key(0): all_host, _key(1): all_host})

    def test_key_sources_name_the_tier_of_each_sub_block(self):
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        store = FakeKVCacheStore()
        manager = make_global_manager(store)
        in_host, on_peer, on_disk, mixed = (_key(n) for n in range(4))
        seed_host_entries(store, in_host)
        seed_global_entries(store, on_peer)
        seed_storage_entries(store, on_disk)
        s0, s1, s2, s3 = sub_hashes(mixed)
        store.entries[s0] = _Entry(status=FakeBlockStatus.HOST)
        store.entries[s1] = _Entry(status=FakeBlockStatus.HOST)
        store.global_entries[s2] = FakeRaidenBlockId(
            raiden_id=object(), host_block_id=102, status=FakeBlockStatus.REMOTE
        )
        store.storage_entries.add(s3)
        keys = [in_host, on_peer, on_disk, mixed]
        for key in keys:
            self.assertEqual(manager.lookup(key, _ctx()), LookupResult.HIT)

        spec = manager.prepare_load(keys, _ctx())

        host, p2p, disk = CacheHitSource.HOST, CacheHitSource.P2P, CacheHitSource.DISK
        self.assertEqual(
            spec.key_sources,
            {
                in_host: ((host, 4),),
                on_peer: ((p2p, 4),),
                on_disk: ((disk, 4),),
                mixed: ((host, 2), (p2p, 1), (disk, 1)),
            },
        )


class TestLazyOffload(unittest.TestCase):
    """Lazy offload against the real upstream scheduler state machine: the
    scan of a real free-block queue, and full store-job lifecycles through
    the stock build_connector_meta / update_connector_output."""

    TPC = 4  # tokens per chunk = tokens per block (blocks_per_chunk=1)
    NUM_WORKERS = 2

    def _config(self, tokens_per_chunk=TPC, hashes_per_chunk=1, blocks_per_chunk=1):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            GroupOffloadConfig,
            SchedulerOffloadConfig,
        )

        return SchedulerOffloadConfig(
            kv_group_configs=(
                GroupOffloadConfig(
                    group_idx=0,
                    tokens_per_block=tokens_per_chunk,
                    tokens_per_chunk=tokens_per_chunk,
                    hashes_per_chunk=hashes_per_chunk,
                    kv_event_group_spec=MagicMock(),
                    sliding_window_size_in_chunks=None,
                ),
            ),
            blocks_per_chunk=blocks_per_chunk,
            tokens_per_hash=tokens_per_chunk // hashes_per_chunk,
            num_workers=self.NUM_WORKERS,
            offload_prompt_only=False,
            supports_partial_tail=False,
        )

    def _make(self, num_blocks=8, window=4, config=None, store=None):
        """A lazy scheduler over a real free queue of `num_blocks` blocks
        (block 0 is the null block, as in vLLM's BlockPool)."""
        from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingScheduler,
            _LazyOffload,
        )

        self.store = store if store is not None else FakeKVCacheStore()
        self.manager = make_manager(self.store, num_blocks=64)
        self.manager.disable_request_stores()
        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched.config = config or self._config()
        sched.manager = self.manager
        sched._raiden_manager = self.manager
        sched._fence_pending = {}
        sched._req_status = {}
        sched._jobs = {}
        sched._job_counter = 0
        sched._stale_job_threshold = 0
        sched._block_id_to_pending_jobs = {}
        sched._current_batch_allocated_block_ids = set()
        sched._current_batch_jobs_to_flush = set()
        sched._current_batch_load_jobs = {}
        sched._chunks_being_loaded = set()
        sched._sliding_window_groups = ()
        # The lookup state upstream's __init__ derives from the config.
        sched._lookup_groups = (0,)
        sched._mamba_align_size = None
        sched._partial_tail_block_size = 0
        sched._connector_stats = MagicMock()
        sched._events_tracker = MagicMock()
        sched._lazy = _LazyOffload(
            window_blocks=window,
            chunk_tokens={0: sched.config.kv_group_configs[0].tokens_per_chunk},
        )
        self.blocks = [KVCacheBlock(block_id=i) for i in range(num_blocks)]
        self.blocks[0].is_null = True
        self.queue = FreeKVCacheBlockQueue(self.blocks[1:])
        sched.bind_gpu_block_pool(
            SimpleNamespace(free_block_queue=self.queue, blocks=self.blocks)
        )
        return sched

    def _cache(self, block_id, name, num_tokens):
        """Give a free block a cached hash, as BlockPool does."""
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        self.blocks[block_id].set_block_hash(
            make_block_hash_with_group_id(name, 0), num_tokens=num_tokens
        )

    def _okey(self, name):
        from vllm.v1.kv_offload.base import make_offload_key

        return make_offload_key(name, 0)

    def _allocate(self, sched, block_id):
        """The allocator takes a free block this step."""
        self.queue.remove(self.blocks[block_id])
        self.blocks[block_id].ref_cnt = 1
        sched._current_batch_allocated_block_ids.add(block_id)

    def _step(self, sched):
        from vllm.v1.core.sched.output import SchedulerOutput

        return sched.build_connector_meta(SchedulerOutput.make_empty())

    def _worker_output(self, fenced=(), completed=()):
        from vllm.v1.outputs import KVConnectorOutput

        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
        )

        return KVConnectorOutput(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                completed_jobs={jid: self.NUM_WORKERS for jid in completed},
                fenced_jobs={jid: self.NUM_WORKERS for jid in fenced},
            )
        )

    def test_scan_stores_whole_cached_blocks_in_window_only(self):
        sched = self._make(num_blocks=8, window=4)
        # Free queue (eviction order): 1 uncached, 2 whole, 3 partial (a fine
        # prefix entry ending inside the block), 4 whole, 5 whole but past
        # the 4-block window.
        self._cache(2, b"h2", 2 * self.TPC)
        self._cache(3, b"h3", 2 * self.TPC + 1)
        self._cache(4, b"h4", 3 * self.TPC)
        self._cache(5, b"h5", 4 * self.TPC)

        meta = self._step(sched)

        parked = {
            tuple(p.device_block_ids): p.keys for p in sched._fence_pending.values()
        }
        self.assertEqual(parked, {(2,): [self._okey(b"h2")], (4,): [self._okey(b"h4")]})
        self.assertEqual(meta.fence_job_ids, set(sched._fence_pending))
        self.assertEqual(set(sched._block_id_to_pending_jobs), {2, 4})
        self.assertEqual(sched._lazy.stats["stored"], 2)
        # Nothing reaches the store before every rank fences.
        self.assertEqual(self.store.calls_named("insert"), [])

        # A second scan parks nothing new: both blocks have a job pending.
        self._step(sched)
        self.assertEqual(len(sched._fence_pending), 2)

    def test_scan_skips_blocks_the_tier_already_holds(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        self._cache(2, b"h2", 2 * self.TPC)
        seed_host_entries(self.store, self._okey(b"h1"))

        self._step(sched)

        (parked,) = sched._fence_pending.values()
        self.assertEqual(parked.device_block_ids, [2])

    def test_lazy_key_is_the_key_a_request_looks_up(self):
        # A block hashes at the scheduler block size, offload keys at
        # hashes_per_chunk hashes per chunk; both must name the same prefix.
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            RequestOffloadState,
        )
        from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize
        from vllm.v1.kv_offload.base import RequestOffloadingContext

        tokens_per_hash, scale = 1, 4
        config = self._config(tokens_per_chunk=scale, hashes_per_chunk=scale)
        sched = self._make(num_blocks=8, window=8, config=config)
        request_hashes = [b"r%03d" % i for i in range(3 * scale)]
        block_hashes = BlockHashListWithBlockSize(
            request_hashes, tokens_per_hash, scale * tokens_per_hash
        )
        for i in range(3):
            self._cache(i + 1, block_hashes[i], (i + 1) * scale)

        self._step(sched)

        req = SimpleNamespace(
            request_id="r1", block_hashes=request_hashes, kv_transfer_params=None
        )
        state = RequestOffloadState(
            config=config,
            req=req,
            req_context=_ctx("r1"),
            offloading_context=RequestOffloadingContext(),
        )
        state.update_offload_keys()
        stored = {
            p.device_block_ids[0]: p.keys[0] for p in sched._fence_pending.values()
        }
        self.assertEqual(
            [stored[block_id] for block_id in (1, 2, 3)],
            list(state.group_states[0].offload_keys),
        )

    def test_request_path_offers_nothing(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            RequestOffloadState,
        )
        from vllm.v1.kv_offload.base import RequestOffloadingContext
        from vllm.v1.request import RequestStatus

        sched = self._make()
        out = self.manager.prepare_store([_key(0)], _ctx())
        # Empty, not None: None would count as an allocation failure.
        self.assertIsNotNone(out)
        self.assertEqual(out.keys_to_store, [])
        self.assertNotIn(_key(0), self.manager._inflight_store_keys)

        # A finished request with two computed blocks: the stock path builds
        # no store job and moves its cursor past both chunks.
        req = _FakeFinishedRequest("r1", 8, 7, RequestStatus.FINISHED_STOPPED)
        state = RequestOffloadState(
            config=sched.config,
            req=req,
            req_context=_ctx("r1"),
            offloading_context=RequestOffloadingContext(),
        )
        state.group_states[0].offload_keys.extend([_key(0), _key(1)])
        state.group_states[0].block_ids.extend([1, 2])
        sched._req_status["r1"] = state
        jobs = sched._build_store_jobs(
            SimpleNamespace(num_scheduled_tokens={}, finished_req_ids={"r1"})
        )
        self.assertEqual(jobs, {})
        self.assertEqual(state.group_states[0].next_stored_chunk_idx, 2)

        # The eviction path still admits the key.
        out = self.manager.prepare_evicting_store([_key(0)])
        self.assertEqual(out.keys_to_store, [_key(0)])

    def _waiting_request(self, sched, num_chunks):
        """A request of `num_chunks` chunks whose keys all sit in the tier, as
        the scheduler's lookup sees it; returns it and its chunk keys."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            RequestOffloadState,
        )
        from vllm.v1.kv_offload.base import RequestOffloadingContext

        hashes = [b"q%03d" % i for i in range(num_chunks)]
        num_tokens = num_chunks * self.TPC + 1
        req = SimpleNamespace(
            request_id="q",
            block_hashes=hashes,
            kv_transfer_params=None,
            num_tokens=num_tokens,
            num_prompt_tokens=num_tokens,
            skip_reading_prefix_cache=False,
        )
        sched._req_status["q"] = RequestOffloadState(
            config=sched.config,
            req=req,
            req_context=_ctx("q"),
            offloading_context=RequestOffloadingContext(),
        )
        keys = [self._okey(h) for h in hashes]
        for key in keys:
            seed_host_entries(self.store, key)
        self.store.calls.clear()
        return req, keys

    def _refreshed(self):
        """The keys refreshed so far: a touch pins each resident key's
        sub-hashes and releases them, which moves them to the MRU end."""
        return [list(call.args[0]) for call in self.store.calls_named("release")]

    def test_lookup_refreshes_only_chunks_past_the_hbm_hit(self):
        sched = self._make()
        req, keys = self._waiting_request(sched, 4)

        # HBM serves the first two chunks; the tier serves the other two.
        hit, load_async = sched.get_num_new_matched_tokens(req, 2 * self.TPC)

        self.assertEqual((hit, load_async), (2 * self.TPC, True))
        # Only the tier-served chunks move, tail first (touch's order), and
        # nothing stays pinned.
        self.assertEqual(self._refreshed(), [sub_hashes(keys[3]), sub_hashes(keys[2])])
        self.assertEqual(self.store.pinned_hashes(), {})

    def test_lookup_after_a_full_hbm_hit_refreshes_nothing(self):
        sched = self._make()
        req, _ = self._waiting_request(sched, 4)

        hit, load_async = sched.get_num_new_matched_tokens(req, 4 * self.TPC)

        self.assertEqual((hit, load_async), (0, False))
        self.assertEqual(self._refreshed(), [])

    def test_lookup_without_an_hbm_hit_refreshes_every_chunk(self):
        sched = self._make()
        req, keys = self._waiting_request(sched, 4)

        hit, _ = sched.get_num_new_matched_tokens(req, 0)

        self.assertEqual(hit, 4 * self.TPC)
        self.assertEqual(self._refreshed(), [sub_hashes(key) for key in reversed(keys)])

    def test_eager_lookup_still_refreshes_every_chunk(self):
        # Without lazy offload the tier mirrors HBM: the stock touch keeps the
        # whole request warm, the prefix HBM serves included.
        sched = self._make()
        sched._lazy = None
        req, keys = self._waiting_request(sched, 4)

        hit, _ = sched.get_num_new_matched_tokens(req, 2 * self.TPC)

        self.assertEqual(hit, 2 * self.TPC)
        self.assertEqual(self._refreshed(), [sub_hashes(key) for key in reversed(keys)])

    def test_store_lifecycle_without_a_request(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        self._step(sched)
        (job_id,) = sched._fence_pending

        # Every rank fences: the store is admitted and launched.
        sched.update_connector_output(self._worker_output(fenced=[job_id]))
        self.assertTrue(self.manager.is_job_launched(job_id))
        self.store.complete_save(sub_hashes(self._okey(b"h1")))

        # The finished save is echoed to the workers.
        meta = self._step(sched)
        self.assertIn(job_id, meta.finished_store_job_ids)

        # Their echo retires the job; the stock path, which looks every job's
        # request up, never sees it.
        sched.update_connector_output(self._worker_output(completed=[job_id]))
        self.assertNotIn(job_id, sched._jobs)
        self.assertNotIn(job_id, sched._lazy.jobs)
        self.assertEqual(sched._block_id_to_pending_jobs, {})

        # The block is now in the tier: the next scan leaves it alone.
        self._step(sched)
        self.assertEqual(sched._fence_pending, {})
        self.assertEqual(sched._lazy.stats["stored"], 1)

    def test_reused_block_cancels_store_before_launch(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        self._step(sched)
        (job_id,) = sched._fence_pending

        self._allocate(sched, 1)
        meta = self._step(sched)

        self.assertIn(job_id, meta.finished_store_job_ids)
        self.assertEqual(sched._fence_pending, {})
        self.assertEqual(self.store.calls_named("insert"), [])
        self.assertEqual(sched._lazy.stats["cancelled"], 1)
        # The key can be offered again.
        self.assertNotIn(self._okey(b"h1"), self.manager._inflight_store_keys)
        # Late fence acks are ignored, the echo retires the job.
        sched.update_connector_output(self._worker_output(fenced=[job_id]))
        self.assertEqual(self.store.calls_named("insert"), [])
        sched.update_connector_output(self._worker_output(completed=[job_id]))
        self.assertEqual(sched._jobs, {})
        self.assertEqual(sched._block_id_to_pending_jobs, {})

    def test_reused_block_drains_store_in_flight(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        self._step(sched)
        (job_id,) = sched._fence_pending
        sched.update_connector_output(self._worker_output(fenced=[job_id]))
        self.assertTrue(self.manager.is_job_launched(job_id))

        # The DMA lands while the scheduler drains it, before the block is
        # handed to its new owner.
        self.store.complete_save(sub_hashes(self._okey(b"h1")))
        self._allocate(sched, 1)
        meta = self._step(sched)

        self.assertIn(job_id, meta.finished_store_job_ids)
        self.assertFalse(self.manager.is_job_launched(job_id))
        self.assertEqual(sched._lazy.stats["drained"], 1)

    def test_failed_store_is_not_retried_from_the_window(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        self._step(sched)
        (job_id,) = sched._fence_pending
        self.store.fail_save = True
        sched.update_connector_output(self._worker_output(fenced=[job_id]))

        meta = self._step(sched)

        self.assertIn(job_id, meta.finished_store_job_ids)
        self.assertEqual(sched._lazy.stats["failed"], 1)
        self.assertIn(self._okey(b"h1"), sched._lazy.failed_keys)
        sched.update_connector_output(self._worker_output(completed=[job_id]))
        # The block still waits in the window; it is not offered again.
        self._step(sched)
        self.assertEqual(sched._fence_pending, {})

    def test_other_jobs_pass_through_to_the_stock_path(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        self._step(sched)
        (job_id,) = sched._fence_pending
        meta = self._worker_output(completed=[job_id]).kv_connector_worker_meta
        meta.completed_jobs[99] = 1
        output = self._worker_output()
        output.kv_connector_worker_meta = meta

        passed = sched._complete_lazy_jobs(output, meta)

        self.assertEqual(passed.kv_connector_worker_meta.completed_jobs, {99: 1})
        self.assertNotIn(job_id, sched._jobs)
        # The caller's metadata is left as it was.
        self.assertEqual(meta.completed_jobs, {job_id: self.NUM_WORKERS, 99: 1})

    def test_init_checks_the_block_layout(self):
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingScheduler,
        )

        def init(tokens_per_chunk=4096, blocks_per_chunk=1, window=32):
            sched = object.__new__(TPURaidenOffloadingScheduler)
            sched.config = self._config(
                tokens_per_chunk=tokens_per_chunk, blocks_per_chunk=blocks_per_chunk
            )
            manager = make_manager(FakeKVCacheStore())
            sched._raiden_manager = manager
            lazy = sched._init_lazy_offload(
                SimpleNamespace(extra_config={"lazy_window_blocks": window}),
                SimpleNamespace(
                    parallel_config=SimpleNamespace(
                        decode_context_parallel_size=16,
                        prefill_context_parallel_size=1,
                    )
                ),
                SimpleNamespace(
                    kv_cache_groups=[
                        SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=256))
                    ]
                ),
            )
            return lazy, manager

        # DCP16 pages of 256 tokens: one 4096-token chunk per scheduler block.
        lazy, manager = init()
        self.assertEqual(lazy.window_blocks, 32)
        self.assertEqual(lazy.chunk_tokens, {0: 4096})
        self.assertEqual(manager.prepare_store([_key(0)], _ctx()).keys_to_store, [])
        # A chunk of the rank-local page (DCP left out) is not one block.
        with self.assertRaises(ValueError):
            init(tokens_per_chunk=256)
        with self.assertRaises(ValueError):
            init(tokens_per_chunk=2048, blocks_per_chunk=2)
        with self.assertRaises(ValueError):
            init(window=0)

    def test_connector_binds_the_pool_to_its_scheduler(self):
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
        )

        connector = object.__new__(TPURaidenOffloadingConnector)
        connector.connector_scheduler = MagicMock()
        pool = object()
        connector.bind_gpu_block_pool(pool)
        connector.connector_scheduler.bind_gpu_block_pool.assert_called_once_with(pool)

    def test_resident_block_is_not_refreshed_by_default(self):
        sched = self._make()
        self._cache(1, b"h1", self.TPC)
        seed_host_entries(self.store, self._okey(b"h1"))
        self.store.calls.clear()

        self._step(sched)

        self.assertEqual(sched._fence_pending, {})
        self.assertEqual(self.store.calls_named("release"), [])
        self.assertEqual(sched._lazy.stats["refreshed"], 0)

    def test_refresh_resident_follows_eviction_order_once_per_window_visit(self):
        # The window covers the whole free queue, so a re-freed block (appended
        # at the back) is back in the window.
        sched = self._make(num_blocks=5, window=8)
        sched._lazy.refresh_resident = True
        names = (b"h1", b"h2", b"h3")
        for block_id, name in enumerate(names, start=1):
            self._cache(block_id, name, self.TPC)
            seed_host_entries(self.store, self._okey(name))
        self.store.calls.clear()

        self._step(sched)

        # Nothing to store; every resident block is refreshed in scan order,
        # so the block HBM drops last is the tier's most recent.
        self.assertEqual(sched._fence_pending, {})
        self.assertEqual(
            self._refreshed(), [sub_hashes(self._okey(name)) for name in names]
        )
        self.assertEqual(sched._lazy.stats["refreshed"], 3)
        self.assertEqual(self.store.pinned_hashes(), {})

        # Blocks still waiting in the window are not refreshed again.
        self.store.calls.clear()
        self._step(sched)
        self.assertEqual(self._refreshed(), [])

        # A block HBM serves again leaves the window; when it comes back near
        # eviction it is a new visit, refreshed once more.
        self._allocate(sched, 2)
        self._step(sched)
        self.assertEqual(self._refreshed(), [])
        self.blocks[2].ref_cnt = 0
        self.queue.append(self.blocks[2])
        self._step(sched)
        self.assertEqual(self._refreshed(), [sub_hashes(self._okey(b"h2"))])
        self.assertEqual(sched._lazy.stats["refreshed"], 4)

    def test_enable_refresh_resident_needs_lazy_offload(self):
        sched = self._make()
        sched._enable_refresh_resident()
        self.assertTrue(sched._lazy.refresh_resident)

        # Without lazy offload the flag is a logged no-op, not an error: it is
        # often exported to every role of a deployment.
        sched._lazy = None
        sched._enable_refresh_resident()
        self.assertIsNone(sched._lazy)

    def _head_after_tier_churn(self, refresh: bool) -> LookupResult:
        """A long-lived conversation's head: the tier stores it once, HBM
        serves it for a long time while the tier stores other blocks, then HBM
        drops it again and the tier stores one more block. Returns what the
        tier answers when the conversation comes back."""
        store = LruFakeKVCacheStore(capacity=3 * 4)  # three keys
        sched = self._make(num_blocks=8, window=2, store=store)
        sched._lazy.refresh_resident = refresh
        job_ids = iter(range(100, 200))

        def tier_store(key, device_block_id):
            out = self.manager.prepare_evicting_store([key])
            self.assertEqual(out.keys_to_store, [key])
            self.manager.submit_store_job(next(job_ids), [key], [device_block_id])
            store.complete_save(sub_hashes(key))
            self.manager.poll_finished_jobs()

        head = self._okey(b"head")
        # HBM dropped the head once: the tier stored it.
        tier_store(head, 5)
        # The conversation came back; HBM serves its head from then on, while
        # the tier stores other conversations' blocks and fills up.
        tier_store(self._okey(b"other1"), 6)
        tier_store(self._okey(b"other2"), 7)
        # HBM is about to drop the head again: its block nears eviction.
        self._cache(1, b"head", self.TPC)
        self._step(sched)
        self.assertEqual(sched._fence_pending, {})  # the tier holds it already
        # The allocator takes the block, and the tier stores one more block.
        self._allocate(sched, 1)
        self._step(sched)
        tier_store(self._okey(b"other3"), 6)
        self.assertEqual(store.pinned_hashes(), {})
        return self.manager.lookup(head, _ctx("returning"))

    def test_long_lived_head_is_evicted_from_the_tier_without_refresh(self):
        # The head's copy kept the age of its first store, so the next store
        # displaced it right after HBM dropped its own: the chain is lost.
        self.assertEqual(self._head_after_tier_churn(refresh=False), LookupResult.MISS)

    def test_long_lived_head_survives_in_the_tier_with_refresh(self):
        self.assertEqual(self._head_after_tier_churn(refresh=True), LookupResult.HIT)

    def test_touch_releases_tail_first(self):
        manager = make_manager(FakeKVCacheStore())
        store = manager._store
        for n in range(3):
            seed_host_entries(store, _key(n))
        manager.touch([_key(0), _key(1), _key(2)], _ctx())
        released = [call.args[0] for call in store.calls_named("release")]
        # The prefix is released last, so it ends up most recently used.
        self.assertEqual(
            released, [sub_hashes(_key(2)), sub_hashes(_key(1)), sub_hashes(_key(0))]
        )


class TestLazyPartialBlocks(unittest.TestCase):
    """Partly filled last blocks in the lazy tier: the scan stores them under
    the hash of their valid tokens, and vLLM's partial-tail lookup and load
    serve them, on a request whose prompt continues the stored one."""

    TPC = 4  # tokens per block; one hash per token, so 4 hash boundaries

    def _make(self, partial=True, hashes_per_chunk=4):
        helper = TestLazyOffload()
        helper.TPC = self.TPC
        sched = helper._make(
            num_blocks=8,
            window=8,
            config=helper._config(
                tokens_per_chunk=self.TPC, hashes_per_chunk=hashes_per_chunk
            ),
        )
        self.helper, self.store, self.manager = helper, helper.store, helper.manager
        if partial:
            sched._enable_partial_blocks()
        return sched

    def _okey(self, name):
        return self.helper._okey(name)

    def _hashes(self, num_tokens):
        return [b"t%03d" % i for i in range(num_tokens)]

    def _cache_previous_turn(self):
        """HBM's free queue after a 10-token turn finished: its two whole
        blocks and its partly filled last block (2 of 4 tokens)."""
        hashes = self._hashes(10)
        self.helper._cache(1, hashes[3], 4)
        self.helper._cache(2, hashes[7], 8)
        self.helper._cache(3, hashes[9], 10)

    def _parked(self, sched):
        return {p.device_block_ids[0]: p.keys[0] for p in sched._fence_pending.values()}

    def _request(self, sched, num_tokens):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            RequestOffloadState,
        )
        from vllm.v1.kv_offload.base import RequestOffloadingContext

        req = SimpleNamespace(
            request_id="next",
            block_hashes=self._hashes(num_tokens),
            kv_transfer_params=None,
            num_tokens=num_tokens,
            num_prompt_tokens=num_tokens,
            skip_reading_prefix_cache=False,
        )
        sched._req_status["next"] = RequestOffloadState(
            config=sched.config,
            req=req,
            req_context=_ctx("next"),
            offloading_context=RequestOffloadingContext(),
        )
        return req

    def _store_previous_turn(self):
        """The tier after the scan's three stores of the previous turn landed."""
        hashes = self._hashes(10)
        for name in (hashes[3], hashes[7], hashes[9]):
            seed_host_entries(self.store, self._okey(name))
        self.store.calls.clear()

    def test_scan_stores_the_partial_block_under_its_valid_tokens_hash(self):
        sched = self._make()
        self._cache_previous_turn()

        self.helper._step(sched)

        hashes = self._hashes(10)
        self.assertEqual(
            self._parked(sched),
            {
                1: self._okey(hashes[3]),
                2: self._okey(hashes[7]),
                3: self._okey(hashes[9]),
            },
        )
        self.assertEqual(sched._lazy.stats["stored"], 3)
        self.assertEqual(sched._lazy.stats["partial"], 1)

    def test_switch_off_scan_skips_the_partial_block(self):
        sched = self._make(partial=False)
        self._cache_previous_turn()

        self.helper._step(sched)

        self.assertEqual(sorted(self._parked(sched)), [1, 2])
        self.assertEqual(sched._lazy.stats["partial"], 0)

    def test_scan_skips_a_partial_block_off_the_hash_boundaries(self):
        sched = self._make(hashes_per_chunk=2)
        self.helper._cache(1, b"odd", 5)
        self.helper._cache(2, b"even", 6)

        self.helper._step(sched)

        self.assertEqual(self._parked(sched), {2: self._okey(b"even")})

    def test_next_turn_loads_the_partial_block_as_its_tail(self):
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        sched = self._make()
        self._store_previous_turn()
        req = self._request(sched, 20)

        hit, load_async = sched.get_num_new_matched_tokens(req, 0)

        self.assertEqual((hit, load_async), (10, True))
        fresh = [KVCacheBlock(block_id=i) for i in (5, 6, 7)]
        sched.update_state_after_alloc(req, SimpleNamespace(blocks=(fresh,)), hit)
        ((job_id, job),) = sched._current_batch_load_jobs.items()
        hashes = self._hashes(10)
        self.assertEqual(
            list(job.src_spec.keys),
            [self._okey(hashes[3]), self._okey(hashes[7]), self._okey(hashes[9])],
        )
        self.assertEqual(job.dst_spec.block_ids.tolist(), [5, 6, 7])
        self.assertIsNone(sched._req_status["next"].partial_tail_boundary)

    def test_switch_off_next_turn_recomputes_the_partial_block(self):
        sched = self._make(partial=False)
        self._store_previous_turn()
        req = self._request(sched, 20)

        hit, _ = sched.get_num_new_matched_tokens(req, 0)

        self.assertEqual(hit, 8)

    def test_partial_tail_after_a_whole_hbm_hit_refreshes_only_its_key(self):
        sched = self._make()
        self._store_previous_turn()
        req = self._request(sched, 20)

        hit, _ = sched.get_num_new_matched_tokens(req, 8)

        self.assertEqual(hit, 2)
        released = [list(c.args[0]) for c in self.store.calls_named("release")]
        self.assertEqual(released, [sub_hashes(self._okey(self._hashes(10)[9]))])

    def test_partial_hit_never_covers_the_last_prompt_token(self):
        sched = self._make()
        self._store_previous_turn()
        req = self._request(sched, 10)

        hit, _ = sched.get_num_new_matched_tokens(req, 0)

        self.assertEqual(hit, 8)

    def test_enable_refuses_without_lazy_offload_or_with_draft_groups(self):
        sched = self._make(partial=False)
        draft = sched.config._replace(
            kv_group_configs=tuple(
                g._replace(is_eagle_group=True) for g in sched.config.kv_group_configs
            )
        )
        sched.config = draft
        with self.assertRaises(ValueError):
            sched._enable_partial_blocks()
        sched.config = draft._replace(
            kv_group_configs=tuple(
                g._replace(is_eagle_group=False) for g in draft.kv_group_configs
            )
        )
        sched._lazy = None
        with self.assertRaises(ValueError):
            sched._enable_partial_blocks()
        self.assertFalse(sched.config.supports_partial_tail)

    def test_enable_refuses_mixed_block_sizes(self):
        sched = self._make(partial=False)
        (group,) = sched.config.kv_group_configs
        sched.config = sched.config._replace(
            kv_group_configs=(
                group,
                group._replace(group_idx=1, tokens_per_block=2 * self.TPC),
            )
        )
        with self.assertRaisesRegex(ValueError, "one block size"):
            sched._enable_partial_blocks()
        self.assertFalse(sched.config.supports_partial_tail)

    def test_enable_turns_on_the_partial_tail_lookup(self):
        sched = self._make()
        self.assertTrue(sched.config.supports_partial_tail)
        self.assertEqual(sched._partial_tail_block_size, self.TPC)
        self.assertTrue(sched._lazy.partial_blocks)

    def test_enable_warns_when_every_hash_boundary_ends_a_block(self):
        from vllm_torchtpu.offload import raiden_connector

        with patch.object(raiden_connector.logger, "warning") as warning:
            self._make(hashes_per_chunk=4)
        warning.assert_not_called()
        with patch.object(raiden_connector.logger, "warning") as warning:
            sched = self._make(hashes_per_chunk=1)
        self.assertEqual(sched.config.tokens_per_hash, self.TPC)
        warning.assert_called_once()
        self.assertIn("no partial block can be stored", warning.call_args.args[0])

    def _init_scheduler(self, env):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingScheduler,
        )

        helper = TestLazyOffload()

        def base_init(self, spec, vllm_config, kv_cache_config):
            self.config = helper._config(tokens_per_chunk=4096, hashes_per_chunk=16)
            self.config = self.config._replace(
                kv_group_configs=tuple(
                    g._replace(is_eagle_group=True)
                    for g in self.config.kv_group_configs
                )
            )
            self.manager = make_manager(FakeKVCacheStore())
            self._partial_tail_block_size = 0

        with (
            patch.dict(os.environ, env),
            patch.object(OffloadingConnectorScheduler, "__init__", base_init),
        ):
            return TPURaidenOffloadingScheduler(
                SimpleNamespace(extra_config={"lazy_offload": True}),
                SimpleNamespace(
                    parallel_config=SimpleNamespace(
                        decode_context_parallel_size=16,
                        prefill_context_parallel_size=1,
                    )
                ),
                SimpleNamespace(
                    kv_cache_groups=[
                        SimpleNamespace(
                            kv_cache_spec=SimpleNamespace(block_size=256),
                            is_eagle_group=False,
                        )
                    ]
                ),
            )

    def test_switches_at_init(self):
        both = {
            "TPU_OFFLOAD_KEEP_EAGLE_TAIL": "1",
            "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS": "1",
        }
        sched = self._init_scheduler(both)
        self.assertTrue(sched.config.supports_partial_tail)
        self.assertEqual(sched._partial_tail_block_size, 4096)

        off = dict(both, VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS="0")
        sched = self._init_scheduler(off)
        self.assertFalse(sched.config.supports_partial_tail)
        self.assertFalse(sched._lazy.partial_blocks)

        with self.assertRaises(ValueError):
            self._init_scheduler(dict(both, TPU_OFFLOAD_KEEP_EAGLE_TAIL="0"))

    def test_switch_is_off_by_default(self):
        from vllm_torchtpu import envs

        with patch.dict(os.environ):
            os.environ.pop("VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS", None)
            self.assertIs(envs.VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS, False)


if __name__ == "__main__":
    unittest.main()
