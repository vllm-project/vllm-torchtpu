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
"""

import contextlib
import enum
import os
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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


class _StepClock:
    """Stands in for the time module in the poll's wait: each sleep moves
    perf_counter_ns on by the time slept, so a wait runs its whole length
    at once and the same way on every host."""

    def __init__(self):
        self.ns = 0

    def perf_counter_ns(self):
        return self.ns

    def monotonic(self):
        return self.ns / 1e9

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)


class TestSchedulerFenceFlow(unittest.TestCase):
    """TPURaidenOffloadingScheduler park/fence/cancel logic, with the stock
    base-class methods patched out."""

    def _make_scheduler(self, manager, num_workers=2):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched.config = SimpleNamespace(num_workers=num_workers)
        sched._raiden_manager = manager
        sched._fence_pending = {}
        sched._scheduler_polls = False
        sched._unreported_jobs = []
        sched._unreported_store_ids = []
        sched._pending_failed_jobs = []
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

    def _track_load(self, sched, job_id=3, req_id="r1"):
        """The upstream bookkeeping of one load job the scheduler waits for."""
        from vllm.v1.request import RequestStatus

        sched._jobs = {job_id: SimpleNamespace(is_store=False, req_id=req_id)}
        sched._req_status = {
            req_id: SimpleNamespace(
                transfer_jobs={job_id},
                req=SimpleNamespace(status=RequestStatus.WAITING_FOR_REMOTE_KVS),
            )
        }

    def _load_then_finish(self, success, scheduler_polls=True):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        manager.prepare_load([_key(0)], _ctx("r1"))
        sched = self._make_scheduler(manager)
        self._track_load(sched)
        self._build_meta(
            sched, self._stock_meta(load_jobs={3: self._load_job([_key(0)], [10])})
        )
        if scheduler_polls:
            # The schedule-start poll ran before the load finished.
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        store.complete_load(sub_hashes(_key(0)), success=success)
        meta = self._build_meta(sched, self._stock_meta())
        return sched, meta

    def test_a_load_finished_at_build_time_goes_to_the_next_poll(self):
        # Once the scheduler polls, a load build_connector_meta sees finish
        # reaches the scheduler through the next poll, not the worker echo.
        sched, meta = self._load_then_finish(success=True)
        self.assertEqual(meta.finished_load_jobs, {})
        self.assertEqual(meta.failed_load_req_ids, set())
        output = sched.poll_and_complete_transfers(idle=False)
        self.assertEqual(output.finished_recving, {"r1"})
        self.assertEqual(output.kv_connector_worker_meta.completed_jobs, {3: 2})
        # Reported once.
        self.assertIsNone(sched.poll_and_complete_transfers(idle=False))

    def test_without_a_polling_scheduler_a_finished_load_is_echoed(self):
        sched, meta = self._load_then_finish(success=True, scheduler_polls=False)
        self.assertEqual(meta.finished_load_jobs, {3: "r1"})
        self.assertEqual(sched._unreported_jobs, [])

    def test_a_failed_load_is_echoed_by_request(self):
        # A failed load never goes through the poll: the worker echo reports
        # it as a failed request (vLLM reads failed_recving from a step's
        # output only).
        sched, meta = self._load_then_finish(success=False)
        self.assertEqual(meta.finished_load_jobs, {3: "r1"})
        self.assertEqual(meta.failed_load_req_ids, {"r1"})
        self.assertIsNone(sched.poll_and_complete_transfers(idle=False))

    def test_a_load_that_failed_before_the_poll_is_echoed_by_request(self):
        """A failed load the schedule-start poll finds waits in
        _pending_failed_jobs: the poll returns nothing for it, and the next
        build_connector_meta reports it to the workers as a failed request
        (vLLM reads failed_recving only from a step's output)."""
        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        manager.prepare_load([_key(0)], _ctx("r1"))
        sched = self._make_scheduler(manager)
        self._track_load(sched)
        self._build_meta(
            sched, self._stock_meta(load_jobs={3: self._load_job([_key(0)], [10])})
        )
        store.complete_load(sub_hashes(_key(0)), success=False)
        self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {3: "r1"})
        self.assertEqual(meta.failed_load_req_ids, {"r1"})
        self.assertEqual(sched._pending_failed_jobs, [])

    def _load_beside_a_pending_store(self):
        """r1 waits for load 3 while store 7 keeps the manager busy."""
        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        manager.prepare_load([_key(0)], _ctx("r1"))
        manager.prepare_store([_key(1)], _ctx("r2"))
        sched = self._make_scheduler(manager)
        self._track_load(sched)
        sched._jobs[7] = SimpleNamespace(is_store=True, req_id="r2")
        self._build_meta(
            sched, self._stock_meta(load_jobs={3: self._load_job([_key(0)], [10])})
        )
        manager.submit_store_job(7, [_key(1)], [5])
        self.assertTrue(manager.is_job_launched(3))
        self.assertTrue(manager.is_job_launched(7))
        return sched, manager, store

    def _schedule_start_poll(self, sched, manager):
        """One schedule-start poll on a step clock: what it returns, how
        often it asks the manager for finished jobs, and how long it
        waits."""
        from vllm_torchtpu.offload import raiden_connector

        clock = _StepClock()
        with (
            patch.object(raiden_connector, "time", clock),
            patch.object(
                manager, "poll_finished_jobs", wraps=manager.poll_finished_jobs
            ) as polls,
        ):
            output = sched.poll_and_complete_transfers(idle=False)
        return output, polls.call_count, clock.ns

    def test_a_failed_load_is_not_waited_for_until_its_echo_returns(self):
        """A failed load goes through the worker echo and stays in _jobs,
        its request in WAITING_FOR_REMOTE_KVS, until the echo returns. While
        a store keeps the manager busy, neither the poll that finds the
        failure nor a poll before the echo returns waits for that load:
        each asks the manager once. While the load runs, the poll waits."""
        from vllm_torchtpu.offload import raiden_connector

        sched, manager, store = self._load_beside_a_pending_store()
        output, polls, waited_ns = self._schedule_start_poll(sched, manager)
        self.assertIsNone(output)
        self.assertGreater(polls, 1)
        self.assertGreaterEqual(waited_ns, raiden_connector._LOAD_WAIT_MS * 1e6)

        store.complete_load(sub_hashes(_key(0)), success=False)
        self.assertEqual(self._schedule_start_poll(sched, manager), (None, 1, 0))
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {3: "r1"})
        self.assertEqual(meta.failed_load_req_ids, {"r1"})
        self.assertIn(3, sched._jobs)
        self.assertEqual(self._schedule_start_poll(sched, manager), (None, 1, 0))
        self.assertTrue(manager.has_pending_work())

    def test_a_load_the_worker_echo_reports_is_not_waited_for(self):
        """A load that finishes before the scheduler's first poll goes
        through the worker echo and stays in _jobs until the echo returns.
        While a store keeps the manager busy, the first poll does not wait
        for it: it asks the manager once."""
        sched, manager, store = self._load_beside_a_pending_store()
        store.complete_load(sub_hashes(_key(0)))
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {3: "r1"})
        self.assertIn(3, sched._jobs)
        self.assertEqual(self._schedule_start_poll(sched, manager), (None, 1, 0))
        self.assertTrue(manager.has_pending_work())

    def test_a_failing_poll_hands_its_transfers_to_the_worker_echo(self):
        """A poll that fails after it took finished jobs (one from the last
        build_connector_meta, one from the manager) returns None and logs an
        error. The connector goes back to the worker echo: the next
        build_connector_meta reports both loads to the workers, the failed
        one as a failed request, and the next poll takes polling up again
        without reporting either twice."""
        from vllm.v1.request import RequestStatus

        from vllm_torchtpu.offload import raiden_connector

        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        seed_host_entries(store, _key(1))
        manager.prepare_load([_key(0)], _ctx("r1"))
        manager.prepare_load([_key(1)], _ctx("r2"))
        sched = self._make_scheduler(manager)
        sched._jobs = {
            3: SimpleNamespace(is_store=False, req_id="r1"),
            4: SimpleNamespace(is_store=False, req_id="r2"),
        }
        sched._req_status = {
            req_id: SimpleNamespace(
                transfer_jobs={job_id},
                req=SimpleNamespace(status=RequestStatus.WAITING_FOR_REMOTE_KVS),
            )
            for job_id, req_id in ((3, "r1"), (4, "r2"))
        }
        sched._poll_failures = 0
        sched._poll_failure_logged_at = None
        self._build_meta(
            sched,
            self._stock_meta(
                load_jobs={
                    3: self._load_job([_key(0)], [10], "r1"),
                    4: self._load_job([_key(1)], [11], "r2"),
                }
            ),
        )
        with patch.object(raiden_connector, "_LOAD_WAIT_MS", 0.1):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        store.complete_load(sub_hashes(_key(0)))
        # Polling: r1's load waits for the next poll.
        self.assertEqual(
            self._build_meta(sched, self._stock_meta()).finished_load_jobs, {}
        )
        store.complete_load(sub_hashes(_key(1)), success=False)
        with (
            patch.object(
                raiden_connector, "KVConnectorOutput", side_effect=RuntimeError("bug")
            ),
            self.assertLogs(raiden_connector.logger.name, "ERROR") as logs,
        ):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertIn("poll_and_complete_transfers failed", logs.output[0])
        self.assertFalse(sched._scheduler_polls)
        self.assertEqual(sched._pending_failed_jobs, [])

        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {3: "r1", 4: "r2"})
        self.assertEqual(meta.failed_load_req_ids, {"r2"})
        self.assertEqual(sched._unreported_jobs, [])

        with patch.object(raiden_connector, "_LOAD_WAIT_MS", 0.1):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertTrue(sched._scheduler_polls)
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_load_jobs, {})
        self.assertEqual(meta.failed_load_req_ids, set())

    def test_a_repeated_poll_failure_is_logged_once_per_interval(self):
        """Every failing poll falls back to the worker echo; within
        _POLL_FAILURE_LOG_INTERVAL_S only the first is logged, and the next
        report counts the failures since."""
        from vllm_torchtpu.offload import raiden_connector

        manager = MagicMock()
        manager.poll_finished_jobs.side_effect = RuntimeError("store down")
        sched = self._make_scheduler(manager)
        sched._jobs = {}
        sched._poll_failures = 0
        sched._poll_failure_logged_at = None
        name = raiden_connector.logger.name
        with self.assertLogs(name, "ERROR"):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        with self.assertNoLogs(name, "ERROR"):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        sched._poll_failure_logged_at -= raiden_connector._POLL_FAILURE_LOG_INTERVAL_S
        with self.assertLogs(name, "ERROR") as logs:
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertIn("(3 failures since the last report)", logs.output[0])
        self.assertFalse(sched._scheduler_polls)

    def test_the_scheduler_applies_a_poll_as_it_applies_the_echo(self):
        """vLLM's Scheduler._update_from_kv_xfer_finished, which applies a
        step's output, applies the poll's output: one update_connector_output
        call with the completed jobs, and the request becomes schedulable."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            OffloadingConnectorScheduler,
        )
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.request import RequestStatus

        store = FakeKVCacheStore()
        manager = make_manager(store)
        seed_host_entries(store, _key(0))
        manager.prepare_load([_key(0)], _ctx("r1"))
        sched = self._make_scheduler(manager)
        self._track_load(sched)
        self._build_meta(
            sched, self._stock_meta(load_jobs={3: self._load_job([_key(0)], [10])})
        )
        store.complete_load(sub_hashes(_key(0)))
        output = sched.poll_and_complete_transfers(idle=False)
        engine = SimpleNamespace(
            connector=sched,
            requests={
                "r1": SimpleNamespace(
                    request_id="r1", status=RequestStatus.WAITING_FOR_REMOTE_KVS
                )
            },
            finished_recving_kv_req_ids=set(),
            _set_kv_fetch_stage=MagicMock(),
        )
        with patch.object(
            OffloadingConnectorScheduler, "update_connector_output"
        ) as upstream:
            Scheduler._update_from_kv_xfer_finished(engine, output)
        upstream.assert_called_once_with(output)
        self.assertEqual(output.kv_connector_worker_meta.completed_jobs, {3: 2})
        self.assertEqual(engine.finished_recving_kv_req_ids, {"r1"})

    def test_a_flushed_store_after_a_poll_completes_with_the_next_poll(self):
        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)
        sched._jobs = {7: SimpleNamespace(is_store=True, req_id="r1")}
        sched._req_status = {}
        self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self._build_meta(
            sched, self._stock_meta(store_jobs={7: self._store_job([_key(0)], [5])})
        )
        meta = self._build_meta(sched, self._stock_meta(jobs_to_flush={7}))
        self.assertEqual(meta.finished_store_job_ids, [])
        output = sched.poll_and_complete_transfers(idle=False)
        self.assertEqual(output.kv_connector_worker_meta.completed_jobs, {7: 2})
        self.assertEqual(output.finished_recving, set())

    def _polling_sched_with_a_failed_store(self):
        """A polling scheduler whose store 7 failed (the store rejected its
        insert): the manager finishes it with success=False and no req_id."""
        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)
        sched._jobs = {7: SimpleNamespace(is_store=True, req_id="r1")}
        sched._req_status = {}
        self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        store.fail_insert = True
        manager.submit_store_job(7, [_key(0)], [5])
        return sched

    def _assert_the_failed_store_completed(self, output, sched):
        self.assertEqual(output.kv_connector_worker_meta.completed_jobs, {7: 2})
        self.assertEqual(output.finished_recving, set())
        self.assertEqual(sched._pending_failed_jobs, [])
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_store_job_ids, [])
        self.assertEqual(meta.finished_load_jobs, {})
        self.assertEqual(meta.failed_load_req_ids, set())

    def test_a_failed_store_the_poll_finds_completes_as_a_store(self):
        """A failed store finishes as a successful one does (the manager has
        already unwound it): the poll counts it, it names no request, and
        nothing waits for the worker echo."""
        sched = self._polling_sched_with_a_failed_store()
        output = sched.poll_and_complete_transfers(idle=False)
        self._assert_the_failed_store_completed(output, sched)

    def test_a_failed_store_found_at_build_time_completes_with_the_next_poll(self):
        sched = self._polling_sched_with_a_failed_store()
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_store_job_ids, [])
        self.assertEqual(meta.finished_load_jobs, {})
        self.assertEqual(meta.failed_load_req_ids, set())
        output = sched.poll_and_complete_transfers(idle=False)
        self._assert_the_failed_store_completed(output, sched)

    def test_a_failing_poll_hands_a_cancelled_store_to_the_worker_echo(self):
        """A fence-pending store cancelled while the scheduler polls waits
        for the next poll; if that poll fails, the next build_connector_meta
        reports the store to the workers, and only once."""
        from vllm_torchtpu.offload import raiden_connector

        store = FakeKVCacheStore()
        manager = make_manager(store)
        manager.prepare_store([_key(0)], _ctx())
        sched = self._make_scheduler(manager)
        sched._jobs = {7: SimpleNamespace(is_store=True, req_id="r1")}
        sched._req_status = {}
        sched._poll_failures = 0
        sched._poll_failure_logged_at = None
        self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self._build_meta(
            sched, self._stock_meta(store_jobs={7: self._store_job([_key(0)], [5])})
        )
        meta = self._build_meta(sched, self._stock_meta(jobs_to_flush={7}))
        self.assertEqual(meta.finished_store_job_ids, [])
        self.assertEqual(sched._unreported_store_ids, [7])
        with (
            patch.object(
                manager, "poll_finished_jobs", side_effect=RuntimeError("store down")
            ),
            self.assertLogs(raiden_connector.logger.name, "ERROR"),
        ):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertFalse(sched._scheduler_polls)

        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_store_job_ids, [7])
        self.assertEqual(sched._unreported_store_ids, [])
        meta = self._build_meta(sched, self._stock_meta())
        self.assertEqual(meta.finished_store_job_ids, [])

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

    def __init__(self, req_id, num_tokens, num_computed_tokens, status):
        self.request_id = req_id
        self.num_tokens = num_tokens
        self.num_computed_tokens = num_computed_tokens
        self.num_prompt_tokens = num_tokens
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
        sched._scheduler_polls = False
        sched._unreported_jobs = []
        sched._unreported_store_ids = []
        sched._pending_failed_jobs = []
        sched._max_async_loads = 0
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
        # Normal completion: computed = num_tokens - 1, both chunks backed by blocks.
        from vllm.v1.request import RequestStatus

        store = FakeKVCacheStore()
        sched = self._make_sched(make_manager(store))
        req = _FakeFinishedRequest("r1", 8, 7, RequestStatus.FINISHED_STOPPED)
        keys = [_key(0), _key(1)]
        self._track(sched, req, keys, [1, 2])
        jobs = sched._build_store_jobs(self._sched_output("r1"))
        (job,) = jobs.values()
        self.assertEqual(job.dst_spec.keys, keys)
        self.assertEqual(job.src_spec.block_ids.tolist(), [1, 2])


class TestSchedulerUpstreamContract(unittest.TestCase):
    """The scheduler overrides against the upstream OffloadingConnectorScheduler
    they extend: signatures the upstream callers use, the load cap they pass
    through, recency refresh, and the queue a pending async load waits in."""

    def test_overrides_keep_the_upstream_signatures(self):
        import inspect

        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu import _patch_vllm_offload_fine_prefix_alignment
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        # Compare against the class as the engine runs it. The TPU patch stages
        # wrap upstream's _lookup, and an earlier test in this process may have
        # applied them already; both attributes are restored on exit.
        with (
            patch.object(
                OffloadingConnectorScheduler,
                "_lookup",
                OffloadingConnectorScheduler._lookup,
            ),
            patch.object(
                OffloadingConnectorScheduler,
                "_tpu_fine_prefix_alignment",
                False,
                create=True,
            ),
        ):
            _patch_vllm_offload_fine_prefix_alignment()
            # The overrides only: _lookup is inherited, so comparing it would
            # compare the function with itself.
            for name in (
                "get_num_new_matched_tokens",
                "_lookup_partial_tail",
                "update_state_after_alloc",
                "_build_store_jobs",
            ):
                ours = inspect.signature(getattr(TPURaidenOffloadingScheduler, name))
                upstream = inspect.signature(
                    getattr(OffloadingConnectorScheduler, name)
                )
                self.assertEqual(list(ours.parameters), list(upstream.parameters), name)
        # _lookup and _touch build partial-tail keys with the request context.
        params = inspect.signature(OffloadingConnectorScheduler._make_boundary_key)
        self.assertIn("req_context", params.parameters)

    def _sched(self, recency=True):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched.config = SimpleNamespace(
            kv_group_configs=(SimpleNamespace(tokens_per_chunk=4),),
            supports_partial_tail=False,
        )
        sched._jobs = {}
        sched._req_status = {}
        sched._max_async_loads = 0
        if recency:
            sched._host_tier_recency = True
        sched._touch = MagicMock()
        return sched

    def test_matched_tokens_without_recency_is_upstreams_answer(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        # host_tier_recency unset: upstream answers every lookup, including
        # one from a GPU hit that ends inside a chunk (6 of 4-token chunks),
        # and nothing is touched.
        sched = self._sched(recency=False)
        req = SimpleNamespace(request_id="r1")
        sched._req_status["r1"] = SimpleNamespace(transfer_jobs=set())
        for computed in (4, 6):
            with patch.object(
                OffloadingConnectorScheduler,
                "get_num_new_matched_tokens",
                return_value=(8, True),
            ) as base:
                result = sched.get_num_new_matched_tokens(
                    req, computed, max_num_new_tokens=8
                )
            self.assertEqual(result, (8, True))
            base.assert_called_once_with(req, computed, 8)
        sched._touch.assert_not_called()

    def test_store_jobs_without_recency_touch_nothing(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        sched = self._sched(recency=False)
        sched._req_status = {"r1": object()}
        jobs = {1: SimpleNamespace(req_id="r1")}
        with patch.object(
            OffloadingConnectorScheduler, "_build_store_jobs", return_value=jobs
        ):
            self.assertIs(sched._build_store_jobs(MagicMock()), jobs)
        sched._touch.assert_not_called()

    def test_matched_tokens_forwards_max_num_new_tokens_and_refreshes_recency(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        sched = self._sched()
        req = SimpleNamespace(request_id="r1")
        req_status = SimpleNamespace(transfer_jobs=set())
        sched._req_status["r1"] = req_status
        with patch.object(
            OffloadingConnectorScheduler,
            "get_num_new_matched_tokens",
            return_value=(8, True),
        ) as base:
            result = sched.get_num_new_matched_tokens(req, 4, max_num_new_tokens=8)
        self.assertEqual(result, (8, True))
        base.assert_called_once_with(req, 4, 8)
        sched._touch.assert_called_once_with(req_status)

    def _local_hit_tail_sched(self, transfer_jobs):
        """A request whose local HBM hit (6 tokens) ends on a partial-tail
        boundary past the 4 tokens the scheduler asks about."""
        sched = self._sched()
        sched.config = SimpleNamespace(
            kv_group_configs=(SimpleNamespace(tokens_per_chunk=4, group_idx=0),),
            supports_partial_tail=True,
            tokens_per_hash=2,
        )
        sched._partial_tail_block_size = 4
        sched._eagle_proof_margins = {}
        sched.manager = MagicMock()
        sched._make_boundary_key = MagicMock(return_value="tail6")
        req = SimpleNamespace(
            request_id="r1", _tpu_local_hit_tokens=6, block_hashes=["h0", "h1", "h2"]
        )
        req_status = SimpleNamespace(
            transfer_jobs=set(transfer_jobs),
            num_locally_computed_tokens=4,
            req_context="ctx",
        )
        sched._req_status["r1"] = req_status
        return sched, req, req_status

    def test_matched_tokens_deferred_for_transfers_touches_nothing(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        sched, req, req_status = self._local_hit_tail_sched(transfer_jobs={7})
        with patch.object(
            OffloadingConnectorScheduler,
            "get_num_new_matched_tokens",
            return_value=(None, False),
        ):
            self.assertEqual(sched.get_num_new_matched_tokens(req, 4), (None, False))
        sched._touch.assert_not_called()
        # Not even the local hit's partial tail: no lookup ran.
        sched.manager.touch.assert_not_called()
        self.assertEqual(req_status.num_locally_computed_tokens, 4)

    def test_matched_tokens_without_a_host_tier_hit_touch_the_local_hit_tail(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        sched, req, req_status = self._local_hit_tail_sched(transfer_jobs=())
        # The real touch, over one FullAttention group with nothing offloaded.
        del sched._touch
        sched.config.kv_group_configs[0].sliding_window_size_in_chunks = None
        req_status.group_states = (SimpleNamespace(offload_keys=[], num_hit_chunks=0),)
        req_status.partial_tail_boundary = None
        req_status.req = req
        req.shared_prefix_boundary = 0
        with patch.object(
            OffloadingConnectorScheduler,
            "get_num_new_matched_tokens",
            return_value=(0, False),
        ):
            self.assertEqual(sched.get_num_new_matched_tokens(req, 4), (0, False))
        # The local hit's partial tail is refreshed once, by the touch.
        sched.manager.touch.assert_called_once_with(("tail6",), "ctx")
        sched._make_boundary_key.assert_called_once_with(req, 0, 6, "ctx")
        # The lookup's state stays at the tokens it was asked about.
        self.assertEqual(req_status.num_locally_computed_tokens, 4)

    def test_store_jobs_refresh_each_offloading_request_once(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        sched = self._sched()
        sched._req_status = {"r1": object(), "r2": object()}
        jobs = {
            1: SimpleNamespace(req_id="r1"),
            2: SimpleNamespace(req_id="r2"),
            3: SimpleNamespace(req_id="r1"),
        }
        with patch.object(
            OffloadingConnectorScheduler, "_build_store_jobs", return_value=jobs
        ):
            self.assertIs(sched._build_store_jobs(MagicMock()), jobs)
        self.assertEqual(
            [c.args[0] for c in sched._touch.call_args_list],
            [sched._req_status["r1"], sched._req_status["r2"]],
        )

    def _poll_sched(self, waiting):
        from vllm.v1.request import RequestStatus

        sched = self._sched()
        sched.config = SimpleNamespace(num_workers=2)
        sched._jobs = {5: SimpleNamespace(is_store=False, req_id="r1")}
        sched._req_status = {
            "r1": SimpleNamespace(
                transfer_jobs={5},
                req=SimpleNamespace(
                    status=RequestStatus.WAITING_FOR_REMOTE_KVS
                    if waiting
                    else RequestStatus.WAITING
                ),
            )
        }
        sched._unreported_jobs = []
        sched._unreported_store_ids = []
        sched._pending_failed_jobs = []
        sched._poll_failures = 0
        sched._poll_failure_logged_at = None
        manager = MagicMock()
        manager.poll_finished_jobs.return_value = []
        manager.has_pending_work.return_value = True
        manager.is_job_launched.return_value = True
        sched._raiden_manager = manager
        return sched, manager

    def test_poll_waits_for_a_load_a_request_waits_for(self):
        from vllm_torchtpu.offload import raiden_connector

        with patch.object(raiden_connector, "_LOAD_WAIT_MS", 0.5):
            sched, manager = self._poll_sched(waiting=True)
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
            self.assertGreater(manager.poll_finished_jobs.call_count, 1)

            sched, manager = self._poll_sched(waiting=False)
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
            manager.poll_finished_jobs.assert_called_once_with()

    def test_the_wait_ends_when_the_load_it_waits_for_fails(self):
        """r1's load fails while the poll waits for it, and the manager
        stays busy (with a store, say). The wait ends at the poll that
        returns the failure, which goes to the worker echo: no request
        waits for a load the manager still runs."""
        from vllm_torchtpu.offload import raiden_connector
        from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

        sched, manager = self._poll_sched(waiting=True)
        failed = FinishedJob(job_id=5, op=AdmissionOp.LOAD, success=False, req_id="r1")
        launched = {5}
        answers = [[], [failed]]

        def poll_finished_jobs():
            finished = answers.pop(0) if answers else []
            launched.difference_update(job.job_id for job in finished)
            return finished

        manager.poll_finished_jobs.side_effect = poll_finished_jobs
        manager.is_job_launched.side_effect = launched.__contains__
        clock = _StepClock()
        with patch.object(raiden_connector, "time", clock):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertEqual(manager.poll_finished_jobs.call_count, 2)
        self.assertEqual(clock.ns, round(raiden_connector._LOAD_POLL_INTERVAL_S * 1e9))
        self.assertEqual(sched._pending_failed_jobs, [failed])

    def _echo(self, sched):
        """The worker echo of the next build_connector_meta, with nothing
        newly scheduled and nothing else finished."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
            OffloadingConnectorScheduler,
        )

        manager = sched._raiden_manager
        manager.poll_finished_jobs.side_effect = None
        manager.poll_finished_jobs.return_value = []
        stock = OffloadingConnectorMetadata(
            load_jobs={}, store_jobs={}, jobs_to_flush=set()
        )
        with patch.object(
            OffloadingConnectorScheduler, "build_connector_meta", return_value=stock
        ):
            return sched.build_connector_meta(MagicMock())

    def test_a_failing_wait_hands_the_poll_to_the_worker_echo(self):
        """The first poll takes a finished store off the manager; the wait
        for r1's load then raises. The poll fails as a whole: it returns
        None, and the store goes back to the worker echo, which the next
        build_connector_meta reports it through. A second wait failing
        within _POLL_FAILURE_LOG_INTERVAL_S is not logged, and the store is
        reported once."""
        from vllm_torchtpu.offload import raiden_connector
        from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

        sched, manager = self._poll_sched(waiting=True)
        sched._jobs[7] = SimpleNamespace(is_store=True, req_id="r2")
        stored = FinishedJob(job_id=7, op=AdmissionOp.STORE, success=True, req_id="r2")
        manager.poll_finished_jobs.side_effect = [[stored], RuntimeError("store down")]
        name = raiden_connector.logger.name
        with patch.object(raiden_connector, "time", _StepClock()):
            with self.assertLogs(name, "ERROR") as logs:
                self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
            self.assertIn("poll_and_complete_transfers failed", logs.output[0])
            self.assertFalse(sched._scheduler_polls)
            self.assertEqual(sched._unreported_jobs, [stored])

            manager.poll_finished_jobs.side_effect = [[], RuntimeError("store down")]
            with self.assertNoLogs(name, "ERROR"):
                self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertEqual(manager.poll_finished_jobs.call_count, 4)
        self.assertEqual(sched._unreported_jobs, [stored])

        meta = self._echo(sched)
        self.assertEqual(meta.finished_store_job_ids, [7])
        self.assertEqual(meta.finished_load_jobs, {})
        self.assertEqual(sched._unreported_jobs, [])

    def test_a_wait_failing_after_a_poll_keeps_the_jobs_that_poll_took(self):
        """The wait takes r1's landed load and a finished store off the
        manager, and counting them raises. Neither is lost: the poll fails
        as a whole, and the next build_connector_meta reports both through
        the worker echo."""
        from vllm_torchtpu.offload import raiden_connector
        from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

        sched, manager = self._poll_sched(waiting=True)
        sched._jobs[7] = SimpleNamespace(is_store=True, req_id="r2")
        stored = FinishedJob(job_id=7, op=AdmissionOp.STORE, success=True, req_id="r2")
        landed = FinishedJob(job_id=5, op=AdmissionOp.LOAD, success=True, req_id="r1")
        manager.poll_finished_jobs.side_effect = [[], [stored, landed]]
        collect = sched._collect_finished
        counted = []

        def count_then_fail(finished_jobs, *args):
            counted.append(list(finished_jobs))
            if len(counted) == 2:
                raise RuntimeError("bug")
            collect(finished_jobs, *args)

        with (
            patch.object(raiden_connector, "time", _StepClock()),
            patch.object(sched, "_collect_finished", side_effect=count_then_fail),
            self.assertLogs(raiden_connector.logger.name, "ERROR") as logs,
        ):
            self.assertIsNone(sched.poll_and_complete_transfers(idle=False))
        self.assertEqual(counted, [[], [stored, landed]])
        self.assertIn("poll_and_complete_transfers failed", logs.output[0])
        self.assertEqual(sched._unreported_jobs, [stored, landed])

        meta = self._echo(sched)
        self.assertEqual(meta.finished_store_job_ids, [7])
        self.assertEqual(meta.finished_load_jobs, {5: "r1"})
        self.assertEqual(meta.failed_load_req_ids, set())

    def test_poll_returns_a_load_that_lands_while_it_waits(self):
        from vllm_torchtpu.offload import raiden_connector
        from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

        sched, manager = self._poll_sched(waiting=True)
        landed = FinishedJob(job_id=5, op=AdmissionOp.LOAD, success=True, req_id="r1")
        manager.poll_finished_jobs.side_effect = [[], [], [landed]]
        # An idle poll waits the idle timeout: a busy timeout of 0 would not
        # wait at all.
        with (
            patch.object(raiden_connector, "_IDLE_LOAD_WAIT_MS", 1000.0),
            patch.object(raiden_connector, "_LOAD_WAIT_MS", 0.0),
        ):
            output = sched.poll_and_complete_transfers(idle=True)
        self.assertEqual(output.finished_recving, {"r1"})
        self.assertEqual(output.kv_connector_worker_meta.completed_jobs, {5: 2})
        self.assertEqual(manager.poll_finished_jobs.call_count, 3)

    def test_poll_through_the_connector_facade(self):
        """The pipeline chunk scheduler and the multi-connector hold the
        TPURaidenOffloadingConnector facade: it is a TransferPoller, hands
        the poll to its scheduler side with idle, returns that side's
        output, and answers None on a worker (no scheduler side)."""
        from vllm_torchtpu.distributed.kv_transfer.connector_hooks import (
            TransferPoller,
        )
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
        )

        connector = object.__new__(TPURaidenOffloadingConnector)
        self.assertIsInstance(connector, TransferPoller)
        output = object()
        connector.connector_scheduler = MagicMock()
        connector.connector_scheduler.poll_and_complete_transfers.return_value = output
        for idle in (True, False):
            self.assertIs(connector.poll_and_complete_transfers(idle), output)
            connector.connector_scheduler.poll_and_complete_transfers.assert_called_with(
                idle
            )
        connector.connector_scheduler = None
        self.assertIsNone(connector.poll_and_complete_transfers(True))


class TestHostTierRecency(unittest.TestCase):
    """The touch order, the FullAttention re-offer and the store order that
    keep an active conversation's host-tier keys ahead of inactive ones,
    under the host_tier_recency option; unset, the upstream paths run."""

    @staticmethod
    def _sched(recency=True):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        if recency:
            sched._host_tier_recency = True
        sched.config = SimpleNamespace(
            kv_group_configs=(
                SimpleNamespace(
                    group_idx=0, sliding_window_size_in_chunks=None, tokens_per_chunk=4
                ),
                SimpleNamespace(
                    group_idx=1, sliding_window_size_in_chunks=1, tokens_per_chunk=4
                ),
            ),
            supports_partial_tail=True,
            tokens_per_hash=2,
        )
        sched._partial_tail_block_size = 4
        sched._eagle_proof_margins = {}
        sched.manager = MagicMock()
        sched._make_boundary_key = lambda req, group_idx, boundary, ctx: (
            "tail",
            group_idx,
            boundary,
        )
        return sched

    def test_touch_order_full_attention_tail_first_then_state_then_tails(self):
        sched = self._sched()
        req_status = SimpleNamespace(
            num_locally_computed_tokens=6,
            req=SimpleNamespace(block_hashes=[0] * 8, shared_prefix_boundary=0),
            req_context="ctx",
            partial_tail_boundary=None,
            group_states=(
                SimpleNamespace(offload_keys=["fa0", "fa1", "fa2"], num_hit_chunks=0),
                SimpleNamespace(offload_keys=["s0", "s1", "s2"], num_hit_chunks=3),
            ),
        )
        sched._touch(req_status)
        touched = [list(c.args[0]) for c in sched.manager.touch.call_args_list]
        self.assertEqual(
            touched,
            [
                ["fa2", "fa1", "fa0"],
                ["s2"],
                [("tail", 0, 6), ("tail", 1, 6)],
            ],
        )

    def test_touch_refreshes_the_local_hit_tail_above_the_computed_tokens(self):
        """A local hit the pipeline chunk scheduler recorded past the
        computed tokens (6 over 4) ends on the partial tail HBM holds, which
        the touch refreshes; at or below the computed tokens it adds none."""
        sched = self._sched()

        def touched(local_hit):
            req_status = SimpleNamespace(
                num_locally_computed_tokens=4,
                req=SimpleNamespace(
                    block_hashes=[0] * 8,
                    shared_prefix_boundary=0,
                    _tpu_local_hit_tokens=local_hit,
                ),
                req_context="ctx",
                partial_tail_boundary=None,
                group_states=(
                    SimpleNamespace(offload_keys=["fa0"], num_hit_chunks=0),
                    SimpleNamespace(offload_keys=["s0"], num_hit_chunks=1),
                ),
            )
            sched.manager.touch.reset_mock()
            sched._touch(req_status)
            return [list(c.args[0]) for c in sched.manager.touch.call_args_list]

        self.assertEqual(
            touched(6), [["fa0"], ["s0"], [("tail", 0, 6), ("tail", 1, 6)]]
        )
        self.assertEqual(touched(4), [["fa0"], ["s0"]])
        self.assertEqual(touched(2), [["fa0"], ["s0"]])

    def test_touch_refreshes_the_fork_chunks_state_outside_the_window(self):
        """A request that shares a prefix with another conversation forks at
        ``shared_prefix_boundary``. The recurrent state at the fork's chunk is
        what that other conversation resumes from, so the touch refreshes it
        with the window's states even when it lies before the window; inside
        the window it is touched once, and below one chunk there is no fork."""
        sched = self._sched()

        def touched(shared_boundary, num_hit_chunks=4):
            req_status = SimpleNamespace(
                num_locally_computed_tokens=16,
                req=SimpleNamespace(
                    block_hashes=[0] * 8, shared_prefix_boundary=shared_boundary
                ),
                req_context="ctx",
                partial_tail_boundary=None,
                group_states=(
                    SimpleNamespace(offload_keys=["fa0", "fa1"], num_hit_chunks=0),
                    SimpleNamespace(
                        offload_keys=["s0", "s1", "s2", "s3"],
                        num_hit_chunks=num_hit_chunks,
                    ),
                ),
            )
            sched.manager.touch.reset_mock()
            sched._touch(req_status)
            calls = sched.manager.touch.call_args_list
            return [list(c.args[0]) for c in calls]

        # The window is the last chunk (s3); the fork at 8 tokens is chunk 1.
        self.assertEqual(touched(8), [["fa1", "fa0"], ["s3", "s1"]])
        # The fork at the first chunk's end (4 tokens) is chunk 0.
        self.assertEqual(touched(4), [["fa1", "fa0"], ["s3", "s0"]])
        # A fork inside the window is not touched a second time.
        self.assertEqual(touched(16), [["fa1", "fa0"], ["s3"]])
        # Less than one chunk shared: no fork chunk.
        self.assertEqual(touched(3), [["fa1", "fa0"], ["s3"]])
        # A fork past the request's offloaded chunks is not touched.
        self.assertEqual(touched(24, num_hit_chunks=8), [["fa1", "fa0"]])

    def test_touch_keys_an_eagle_groups_partial_tail_at_its_proof_position(self):
        """The partial-tail keys a touch refreshes are the keys upstream
        stores and looks up: an EAGLE group's sits ``margin`` tokens past
        the boundary (_partial_tail_key_tokens)."""
        sched = self._sched()
        sched._eagle_proof_margins = {1: 2}
        req_status = SimpleNamespace(
            num_locally_computed_tokens=0,
            req=SimpleNamespace(block_hashes=[0] * 8, shared_prefix_boundary=0),
            req_context="ctx",
            partial_tail_boundary=6,
            group_states=(
                SimpleNamespace(offload_keys=[], num_hit_chunks=0),
                SimpleNamespace(offload_keys=[], num_hit_chunks=0),
            ),
        )
        sched._touch(req_status)
        touched = [list(c.args[0]) for c in sched.manager.touch.call_args_list]
        self.assertEqual(touched, [[("tail", 0, 6), ("tail", 1, 8)]])
        # A key position past the request's last block hash is not touched.
        req_status.req.block_hashes = [0] * 3
        sched.manager.touch.reset_mock()
        sched._touch(req_status)
        sched.manager.touch.assert_not_called()

    def test_full_attention_groups_are_offered_from_chunk_zero_again(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        for recency, expected in ((True, (0, 5)), (False, (5, 5))):
            sched = self._sched(recency)
            fa = SimpleNamespace(next_stored_chunk_idx=5)
            state = SimpleNamespace(next_stored_chunk_idx=5)
            sched._req_status = {"r1": SimpleNamespace(group_states=(fa, state))}
            with patch.object(
                OffloadingConnectorScheduler, "update_state_after_alloc"
            ) as base:
                sched.update_state_after_alloc(
                    SimpleNamespace(request_id="r1"), None, 0
                )
            base.assert_called_once()
            self.assertEqual(
                (fa.next_stored_chunk_idx, state.next_stored_chunk_idx),
                expected,
                f"host_tier_recency={recency}",
            )

    def test_lookup_is_upstreams_with_or_without_recency(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        req_status = SimpleNamespace(partial_tail_boundary=None)
        for recency in (False, True):
            sched = self._sched(recency)
            # The class attribute as the engine runs it may be the TPU
            # fine-prefix wrapper; either way the scheduler runs it.
            with patch.object(
                OffloadingConnectorScheduler, "_lookup", return_value=3
            ) as base:
                self.assertEqual(sched._lookup(req_status, 8), 3)
            base.assert_called_once_with(req_status, 8)

    def test_fence_acknowledged_stores_launch_largest_first(self):
        # With the option; unset, they launch in acknowledgement order.
        self.assertEqual(self._launch_order(recency=True), [2, 3, 1])
        self.assertEqual(self._launch_order(recency=False), [1, 2, 3])

    @staticmethod
    def _launch_order(recency):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
            TPURaidenOffloadingScheduler,
            _ParkedStore,
        )

        sched = object.__new__(TPURaidenOffloadingScheduler)
        if recency:
            sched._host_tier_recency = True
        sched.config = SimpleNamespace(num_workers=1)
        sched._raiden_manager = MagicMock()
        sched._fence_pending = {
            1: _ParkedStore(keys=["a"], device_block_ids=[1]),
            2: _ParkedStore(keys=["b", "c", "d"], device_block_ids=[2, 3, 4]),
            3: _ParkedStore(keys=["e", "f"], device_block_ids=[5, 6]),
        }
        output = SimpleNamespace(
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                fenced_jobs={1: 1, 2: 1, 3: 1}
            )
        )
        with patch.object(OffloadingConnectorScheduler, "update_connector_output"):
            sched.update_connector_output(output)
        return [
            c.args[0] for c in sched._raiden_manager.submit_store_job.call_args_list
        ]


class _RecordingLock:
    """A manager lock that records whether it is held and how often it was
    entered."""

    def __init__(self):
        self.held = False
        self.entries = 0

    def __enter__(self):
        self.held = True
        self.entries += 1

    def __exit__(self, *exc):
        self.held = False
        return False


class TestOffloadConnectorOptions(unittest.TestCase):
    """max_async_loads and host_tier_recency are opt-in
    kv_connector_extra_config options: unset, the connector behaves as before."""

    def _capped(
        self, cap, manager_lock=None, probe=None, skip=False, max_num_new_tokens=None
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        # vLLM's default manager lock, which RaidenOffloadingManager keeps.
        sched.manager = SimpleNamespace(lock=manager_lock or contextlib.nullcontext())
        sched.config = SimpleNamespace(
            kv_group_configs=(SimpleNamespace(tokens_per_chunk=4),),
            supports_partial_tail=False,
        )
        # One host-tier load and one store are in flight; only the load
        # counts toward the cap.
        sched._jobs = {
            9: SimpleNamespace(is_store=False),
            10: SimpleNamespace(is_store=True),
        }
        req_status = MagicMock(transfer_jobs=set(), partial_tail_boundary=None)
        sched._req_status = {"r1": req_status}
        sched._max_async_loads = cap
        sched._touch = MagicMock()
        sched._quiet_lookup = probe or MagicMock(return_value=8)
        req = SimpleNamespace(request_id="r1", skip_reading_prefix_cache=skip)
        with patch.object(
            OffloadingConnectorScheduler,
            "get_num_new_matched_tokens",
            return_value=(8, True),
        ) as base:
            result = sched.get_num_new_matched_tokens(req, 4, max_num_new_tokens)
        return result, base.called

    def test_scheduler_reads_its_option_with_the_uncapped_default(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
        from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

        def fake_init(self, spec, vllm_config, kv_cache_config):
            self.manager = object.__new__(RaidenOffloadingManager)
            self.config = SimpleNamespace(sync_load_budget_bytes=0)

        with patch.object(OffloadingConnectorScheduler, "__init__", fake_init):
            unset = TPURaidenOffloadingScheduler(
                SimpleNamespace(extra_config={}), None, None
            )
            capped = TPURaidenOffloadingScheduler(
                SimpleNamespace(extra_config={"max_async_loads": 16}), None, None
            )
            recency = TPURaidenOffloadingScheduler(
                SimpleNamespace(extra_config={"host_tier_recency": True}), None, None
            )
        self.assertEqual(unset._max_async_loads, 0)
        self.assertEqual(capped._max_async_loads, 16)
        self.assertIs(unset._host_tier_recency, False)
        self.assertIs(recency._host_tier_recency, True)

    def test_a_bad_option_fails_before_the_store_is_built(self):
        """Upstream's __init__ builds the manager (spec.get_manager()), and
        the Raiden store it builds blocks until every worker registers. An
        option the reader refuses fails before that."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
        from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

        built: list[object] = []

        def fake_init(self, spec, vllm_config, kv_cache_config):
            built.append(spec)
            self.manager = object.__new__(RaidenOffloadingManager)
            self.config = SimpleNamespace(sync_load_budget_bytes=0)

        bad = (
            {"max_async_loads": -1},
            {"host_tier_recency": 1},
            # TPURaidenConnector's option, misplaced on this connector.
            {"late_poll": True},
        )
        with patch.object(OffloadingConnectorScheduler, "__init__", fake_init):
            for extra_config in bad:
                with (
                    self.subTest(extra_config),
                    self.assertRaises(ValueError),
                ):
                    TPURaidenOffloadingScheduler(
                        SimpleNamespace(extra_config=extra_config), None, None
                    )
            self.assertEqual(built, [])
            # A good option still builds it.
            TPURaidenOffloadingScheduler(
                SimpleNamespace(extra_config={"max_async_loads": 2}), None, None
            )
        self.assertEqual(len(built), 1)

    def test_no_cap_by_default(self):
        self.assertEqual(self._capped(0), ((8, True), True))

    def test_cap_defers_a_hit_while_loads_are_in_flight(self):
        self.assertEqual(self._capped(1), ((None, False), False))
        self.assertEqual(self._capped(2), ((8, True), True))

    def test_at_the_cap_a_request_without_a_host_tier_hit_is_not_deferred(self):
        # The probe finds nothing to load: upstream's lookup runs as usual.
        self.assertEqual(
            self._capped(1, probe=MagicMock(return_value=0)), ((8, True), True)
        )

    def test_at_the_cap_a_request_that_skips_the_prefix_cache_is_not_probed(self):
        """vLLM admits a request with skip_reading_prefix_cache with no
        external tokens whatever the hook answers. The cap neither probes nor
        defers it: upstream's hook answers it and resets its lookup state."""
        probe = MagicMock(return_value=8)
        self.assertEqual(self._capped(1, probe=probe, skip=True), ((8, True), True))
        probe.assert_not_called()

    def test_the_cap_probe_gets_the_hooks_max_num_new_tokens(self):
        probe = MagicMock(return_value=0)
        self.assertEqual(
            self._capped(1, probe=probe, max_num_new_tokens=2), ((8, True), True)
        )
        probe.assert_called_once()
        self.assertEqual(probe.call_args.args[1:], (4, 2))

    def test_the_cap_probe_runs_in_the_step_region(self):
        """On a step's first request the cap's probe is the hook's first
        manager call: the hook opens schedule()'s step region for it, as
        upstream's hook does before its own lookup, and leaves it open for
        the rest of the step."""
        lock = _RecordingLock()
        held: list[bool] = []

        def probe(req_status, base_tokens, max_num_new_tokens):
            held.append(lock.held)
            return 8

        self.assertEqual(self._capped(1, lock, probe), ((None, False), False))
        self.assertEqual(held, [True])
        self.assertTrue(lock.held)

    def test_the_cap_probe_frees_the_manager_when_the_step_ends(self):
        """The cap probe returns without upstream's hook. The step region it
        opens is upstream's, which build_connector_meta closes; vLLM's
        schedule() calls it at the end of every step. So a step whose only
        manager calls are the probe's still ends with the manager free."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        lock = _RecordingLock()
        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched.manager = SimpleNamespace(lock=lock)
        sched._host_tier_recency = True
        sched.config = SimpleNamespace(
            kv_group_configs=(SimpleNamespace(tokens_per_chunk=4),),
            supports_partial_tail=False,
        )
        # One host-tier load is in flight, at a cap of one.
        sched._jobs = {9: SimpleNamespace(is_store=False)}
        sched._max_async_loads = 1
        sched._req_status = {
            "capped": MagicMock(transfer_jobs=set(), partial_tail_boundary=None)
        }
        sched._touch = MagicMock()
        sched._quiet_lookup = MagicMock(return_value=8)
        sched._raiden_manager = MagicMock()
        sched._raiden_manager.poll_finished_jobs.return_value = []
        sched._fence_pending = {}
        sched._scheduler_polls = False
        sched._unreported_jobs = []
        sched._unreported_store_ids = []
        sched._pending_failed_jobs = []
        with patch.object(
            OffloadingConnectorScheduler, "get_num_new_matched_tokens"
        ) as upstream_hook:
            # A local hit of 4 ends on a chunk and meets the cap.
            capped = SimpleNamespace(
                request_id="capped", skip_reading_prefix_cache=False
            )
            self.assertEqual(sched.get_num_new_matched_tokens(capped, 4), (None, False))
        upstream_hook.assert_not_called()
        self.assertTrue(lock.held)
        stock_meta = OffloadingConnectorMetadata(
            load_jobs={}, store_jobs={}, jobs_to_flush=set()
        )
        with patch.object(
            OffloadingConnectorScheduler,
            "_build_connector_meta",
            return_value=stock_meta,
        ):
            sched.build_connector_meta(MagicMock())
        self.assertFalse(lock.held)
        self.assertEqual(lock.entries, 1)
        self.assertIsNone(sched._step_region)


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
):
    """A real TPURaidenStoreOffloadingSpec over stub configs, with kernel
    geometry, the block-major contract, and the namespace patched out. Under
    pipeline parallelism the spec needs the recorded all-ranks bytes, so
    every worker is recorded at the stub's 4096 bytes per block."""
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
        groups=groups or [SimpleNamespace(group_id=0, tokens_per_block=64)],
        cache=SimpleNamespace(tokens_per_hash=64, blocks_per_chunk=1),
        parallel=SimpleNamespace(
            tp_size=tp_size,
            pp_size=pp_size,
            pcp_size=pcp_size,
            dcp_size=1,
            world_size=tp_size * pp_size * pcp_size,
        ),
        worker_kv_bytes_per_block=4096,
        engine_id="engine",
    )
    vllm_config = MagicMock()
    vllm_config.kv_events_config.enable_kv_cache_events = False
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.model = "org/model"
    vllm_config.parallel_config.data_parallel_rank = (
        (0 if dp_rank_local is None else dp_rank_local) if dp_rank is None else dp_rank
    )
    vllm_config.parallel_config.data_parallel_rank_local = dp_rank_local
    vllm_config.parallel_config.data_parallel_index = (
        vllm_config.parallel_config.data_parallel_rank if dp_index is None else dp_index
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=kv_cache_groups or [SimpleNamespace(kv_cache_spec=object())],
        kv_cache_tensors=[object()],
    )
    with (
        patch.object(
            rs,
            "resolve_kernel_geometry",
            return_value=(16, (16, 2, 2, 8), "bfloat16", 64),
        ),
        patch.object(rs, "resolve_block_major_contract", return_value=None),
        patch.object(rs, "derive_offload_namespace", return_value=b"\0" * 16),
    ):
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
        import torch
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            KVCacheConfig,
            KVCacheGroupSpec,
            MambaSpec,
        )
        from vllm.v1.kv_offload.base import OffloadingKVEventsConfig
        from vllm.v1.request import Request

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        self.store = FakeKVCacheStore()
        self.manager = make_manager(self.store)
        attn = FullAttentionSpec(
            block_size=self.BLOCK, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
        )
        mamba = MambaSpec(
            block_size=self.BLOCK,
            shapes=((2, 8),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["attn"], attn),
                KVCacheGroupSpec(["gdn"], mamba),
            ],
        )
        # Only the fields the scheduler reads; the store spec's sizing and
        # control plane play no part in a lookup.
        spec = SimpleNamespace(
            config=SimpleNamespace(
                groups=[
                    SimpleNamespace(
                        group_id=self.ATTN,
                        tokens_per_block=self.BLOCK,
                        sliding_window_size_in_chunks=None,
                    ),
                    SimpleNamespace(
                        group_id=self.MAMBA,
                        tokens_per_block=self.BLOCK,
                        sliding_window_size_in_chunks=1,
                    ),
                ]
            ),
            blocks_per_chunk=1,
            tokens_per_block=[self.BLOCK, self.BLOCK],
            tokens_per_hash=self.BLOCK,
            offload_prompt_only=False,
            extra_config={},
            kv_events_config=OffloadingKVEventsConfig(
                enable_kv_cache_events=False, self_describing_kv_events=False
            ),
            get_manager=lambda: self.manager,
        )
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(
                prefix_cache_retention_interval=None, enable_prefix_caching=True
            ),
            speculative_config=None,
            parallel_config=SimpleNamespace(
                world_size=2, decode_context_parallel_size=1
            ),
        )
        self.scheduler = TPURaidenOffloadingScheduler(
            spec, vllm_config, kv_cache_config
        )
        self._scheduler_args = (spec, vllm_config, kv_cache_config)
        init_none_hash(sha256)
        params = SamplingParams(max_tokens=1)
        params.update_from_generation_config({}, 2)
        self.request = Request(
            "req",
            list(range(self.PROMPT)),
            params,
            None,
            block_hasher=get_request_block_hasher(self.BLOCK, sha256),
        )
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

        spec, vllm_config, kv_cache_config = self._scheduler_args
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
        self.assertEqual(status.keys, loaded | {self._key(self.MAMBA, 3)})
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


class TestResolveDivergentLocalHit(unittest.TestCase):
    """resolve_divergent_local_hit_tokens: the block-aligned full-attention
    prefix a producer keeps in HBM when its local hybrid hit diverged, found
    through the real _quiet_lookup over a recorded _lookup. The answers per
    host-tier layout run upstream's lookup on the real scheduler
    (TestMatchedTokensOnTheRealScheduler)."""

    BS = 4

    def _sched(self, hits, transfer_jobs=()):
        """``hits`` maps the lookup's start (num_locally_computed_tokens) to
        the host-tier tokens _lookup answers past it (None while pending)."""
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched._events_tracker = MagicMock()
        # vLLM's default manager lock, which RaidenOffloadingManager keeps.
        sched.manager = SimpleNamespace(lock=contextlib.nullcontext())
        req_status = SimpleNamespace(
            transfer_jobs=set(transfer_jobs),
            update_offload_keys=MagicMock(),
            num_locally_computed_tokens=0,
            partial_tail_boundary=None,
        )
        sched._req_status = {"r": req_status}
        starts: list[int] = []

        def lookup(status, max_num_new_tokens=None):
            # A real lookup records its hits; the probe leaves that to it.
            sched._events_tracker.record_lookup(status)
            start = status.num_locally_computed_tokens
            starts.append(start)
            hit = hits.get(start, 0)
            # A hit that ends inside a block is a partial tail.
            if hit and (start + hit) % self.BS:
                status.partial_tail_boundary = start + hit
            return hit

        sched._lookup = lookup
        return sched, starts

    def _resolve(self, sched, num_local, num_reconciled, skip=False):
        request = SimpleNamespace(request_id="r", skip_reading_prefix_cache=skip)
        return sched.resolve_divergent_local_hit_tokens(
            request, num_local, num_reconciled, self.BS
        )

    def test_the_probes_hold_the_manager_outside_the_step_region(self):
        lock = _RecordingLock()
        sched, _ = self._sched({8: 4})
        sched.manager = SimpleNamespace(lock=lock)
        self.assertEqual(self._resolve(sched, 10, 4), 8)
        self.assertEqual(lock.entries, 1)
        self.assertFalse(lock.held)
        # Inside schedule()'s region, which already holds the manager, the
        # probes run without entering the lock again.
        sched._step_region = object()
        self.assertEqual(self._resolve(sched, 10, 4), 8)
        self.assertEqual(lock.entries, 1)

    def test_a_rejected_probe_leaves_the_lookup_state_as_it_was(self):
        """The probe a block back finds a partial tail at 6 that ends at the
        reconciled hit, so the hit is not kept. The probes leave neither their
        start nor that partial tail on the request: a later touch would
        otherwise keep refreshing the tail the resolution rejected."""
        sched, seen = self._sched({4: 2})
        status = sched._req_status["r"]
        status.num_locally_computed_tokens = 6
        self.assertIsNone(self._resolve(sched, 8, 6))
        self.assertEqual(seen, [8, 4])
        self.assertEqual(status.num_locally_computed_tokens, 6)
        self.assertIsNone(status.partial_tail_boundary)

    def test_resolve_through_the_connector_facade(self):
        """The pipeline chunk scheduler and the multi-connector hold the
        TPURaidenOffloadingConnector facade: it is a DivergentHitResolver,
        hands the request and the three counts to its scheduler side in
        order, returns that side's answer, and answers None on a worker (no
        scheduler side)."""
        from vllm_torchtpu.distributed.kv_transfer.connector_hooks import (
            DivergentHitResolver,
        )
        from vllm_torchtpu.offload.raiden_connector import (
            TPURaidenOffloadingConnector,
        )

        connector = object.__new__(TPURaidenOffloadingConnector)
        self.assertIsInstance(connector, DivergentHitResolver)
        resolve = MagicMock(return_value=256)
        connector.connector_scheduler = SimpleNamespace(
            resolve_divergent_local_hit_tokens=resolve
        )
        request = object()
        self.assertEqual(
            connector.resolve_divergent_local_hit_tokens(request, 512, 128, 64), 256
        )
        resolve.assert_called_once_with(request, 512, 128, 64)
        connector.connector_scheduler = None
        self.assertIsNone(
            connector.resolve_divergent_local_hit_tokens(request, 512, 128, 64)
        )

    def test_a_request_with_a_transfer_in_flight_keeps_its_aligned_hit(self):
        sched, seen = self._sched({8: 4}, transfer_jobs=[3])
        self.assertEqual(self._resolve(sched, 10, 4), 8)
        self.assertEqual(seen, [])

    def test_a_request_that_skips_the_prefix_cache_resolves_nothing(self):
        sched, seen = self._sched({8: 4})
        self.assertIsNone(self._resolve(sched, 10, 4, skip=True))
        self.assertEqual(seen, [])


class TestQuietLookup(unittest.TestCase):
    """_quiet_lookup runs the lookup from a given base and puts back the
    lookup state it moved, also when the lookup raises. It leaves the events
    tracker to the lookup, as upstream's hook does."""

    def _sched(self, lookup):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        recorded: list = []
        sched._events_tracker = SimpleNamespace(
            record_lookup=lambda *a, **kw: recorded.append(("lookup", a)),
            record_partial_lookup=lambda *a, **kw: recorded.append(("partial", a)),
        )
        sched._lookup = lookup
        return sched, recorded

    def test_the_probe_restores_the_lookup_state(self):
        seen: list[tuple[int, int | None]] = []

        def lookup(req_status, max_num_new_tokens=None):
            seen.append((req_status.num_locally_computed_tokens, max_num_new_tokens))
            sched._events_tracker.record_lookup("k")
            sched._events_tracker.record_partial_lookup("k")
            req_status.partial_tail_boundary = 10
            return 2

        sched, recorded = self._sched(lookup)
        status = SimpleNamespace(
            num_locally_computed_tokens=12, partial_tail_boundary=None
        )
        self.assertEqual(sched._quiet_lookup(status, 8), 2)
        self.assertEqual(seen, [(8, None)])
        # The bound reaches the lookup.
        self.assertEqual(sched._quiet_lookup(status, 8, 3), 2)
        self.assertEqual(seen, [(8, None), (8, 3)])
        self.assertEqual(status.num_locally_computed_tokens, 12)
        self.assertIsNone(status.partial_tail_boundary)
        # The tracker gets what the lookup records, as from upstream's
        # lookup: vLLM's recorders emit no event and keep one payload per key.
        self.assertEqual(recorded, [("lookup", ("k",)), ("partial", ("k",))] * 2)

    def test_a_failing_probe_restores_the_lookup_state(self):
        def lookup(req_status, max_num_new_tokens=None):
            req_status.num_locally_computed_tokens = 99
            req_status.partial_tail_boundary = 10
            raise RuntimeError("store down")

        sched, recorded = self._sched(lookup)
        status = SimpleNamespace(
            num_locally_computed_tokens=12, partial_tail_boundary=4
        )
        with self.assertRaises(RuntimeError):
            sched._quiet_lookup(status, 8)
        self.assertEqual(status.num_locally_computed_tokens, 12)
        self.assertEqual(status.partial_tail_boundary, 4)
        self.assertEqual(recorded, [])


class TestPartialTailLookup(unittest.TestCase):
    """_lookup under host_tier_recency is upstream's: partial-tail boundaries
    are probed from the top down, a pending boundary makes a lookup with no
    complete hit wait, and the override of _lookup_partial_tail skips the
    boundaries at or below the local HBM hit."""

    def _sched(self, results, complete_hit=0, local_hit=0, margins=None, recency=True):
        """``results`` maps a boundary to the store's answer per group, or,
        with EAGLE proof ``margins`` per group, a (group, key position) key to
        the store's answer."""
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        sched = object.__new__(TPURaidenOffloadingScheduler)
        sched._host_tier_recency = recency
        sched.config = SimpleNamespace(
            supports_partial_tail=True,
            tokens_per_hash=2,
            kv_group_configs=tuple(
                SimpleNamespace(
                    group_idx=i,
                    tokens_per_chunk=8,
                    hashes_per_chunk=1,
                    requires_cow_source=False,
                )
                for i in range(2)
            ),
        )
        sched._partial_tail_block_size = 8
        sched._eagle_proof_margins = dict(margins or {})
        sched._max_eagle_proof_margin = max(
            sched._eagle_proof_margins.values(), default=0
        )
        sched._chunks_being_loaded = set()
        sched._events_tracker = MagicMock()
        sched._lookup_complete_chunks = MagicMock(return_value=complete_hit)
        sched._make_boundary_key = lambda req, group_idx, boundary, ctx: (
            group_idx,
            boundary,
        )
        probed: list = []

        def lookup(key, ctx):
            probed.append(key)
            if margins is not None:
                return results.get(key, LookupResult.MISS)
            group_idx, boundary = key
            return results.get(boundary, (LookupResult.MISS,) * 2)[group_idx]

        sched.manager = SimpleNamespace(lookup=lookup)
        req_status = SimpleNamespace(
            num_locally_computed_tokens=0,
            partial_tail_boundary=123,
            max_load_tokens=None,
            req=SimpleNamespace(
                num_prompt_tokens=20,
                block_hashes=[0] * 10,
                _tpu_local_hit_tokens=local_hit,
            ),
            req_context=None,
            group_states=tuple(
                SimpleNamespace(
                    offload_keys=[("chunk", i, 0)], lookup_hit_end_chunk_idx=0
                )
                for i in range(2)
            ),
        )
        return sched, req_status, probed

    def test_an_eagle_group_is_looked_up_at_its_proof_position(self):
        """vLLM keys an EAGLE group's partial tail ``margin`` tokens past the
        boundary (_partial_tail_key_tokens) when it stores, loads and looks it
        up; a lookup at the boundary itself misses it."""
        sched, status, probed = self._sched(
            {(0, 4): LookupResult.HIT, (1, 6): LookupResult.HIT}, margins={1: 2}
        )
        self.assertEqual(sched._lookup(status), 4)
        self.assertEqual(status.partial_tail_boundary, 4)
        self.assertIn((1, 6), probed)
        self.assertNotIn((1, 4), probed)

    def test_the_highest_hit_boundary_is_taken(self):
        hit = (LookupResult.HIT, LookupResult.HIT)
        sched, status, probed = self._sched({4: hit, 2: hit})
        self.assertEqual(sched._lookup(status), 4)
        self.assertEqual(status.partial_tail_boundary, 4)
        # Boundaries 6 (group 0 probed and missed) then 4.
        self.assertEqual(probed, [(0, 6), (0, 4), (1, 4)])
        self.assertEqual(sched._events_tracker.record_partial_lookup.call_count, 2)

    def test_a_group_that_misses_skips_the_boundary(self):
        sched, status, probed = self._sched(
            {6: (LookupResult.HIT, LookupResult.MISS), 4: (LookupResult.HIT,) * 2}
        )
        self.assertEqual(sched._lookup(status), 4)
        self.assertEqual(probed, [(0, 6), (1, 6), (0, 4), (1, 4)])

    def test_boundaries_at_or_below_the_local_hit_are_not_probed(self):
        hit = (LookupResult.HIT, LookupResult.HIT)
        # HBM already holds 4 tokens: only boundary 6 can load anything.
        sched, status, probed = self._sched({4: hit}, local_hit=4)
        self.assertEqual(sched._lookup(status), 0)
        self.assertIsNone(status.partial_tail_boundary)
        self.assertEqual(probed, [(0, 6)])
        # Without host_tier_recency there is no floor: boundary 4 is probed.
        sched, status, probed = self._sched({4: hit}, local_hit=4, recency=False)
        self.assertEqual(sched._lookup(status), 4)
        self.assertEqual(status.partial_tail_boundary, 4)
        self.assertIn((0, 4), probed)

    def test_the_local_hit_floor_counts_from_the_locally_computed_tokens(self):
        """The block the floor applies in starts at the locally computed
        tokens: from 8 computed tokens with a local hit of 12, boundary 12
        (and 10) lie in that block at or below the hit and are not probed,
        and 14 is."""
        sched, status, probed = self._sched({}, local_hit=12)
        status.num_locally_computed_tokens = 8
        self.assertEqual(sched._lookup(status), 0)
        self.assertEqual(probed, [(0, 14)])

    def test_the_local_hit_floor_applies_only_in_the_local_hits_block(self):
        hit = (LookupResult.HIT, LookupResult.HIT)
        # Past a complete hit, a boundary at or below a recorded local hit
        # lies beyond the block HBM holds, so it is probed and loads.
        sched, status, probed = self._sched({12: hit}, complete_hit=8, local_hit=12)
        self.assertEqual(sched._lookup(status), 12)
        self.assertEqual(status.partial_tail_boundary, 12)

    def test_a_pending_boundary_without_a_complete_hit_waits(self):
        for pending in (LookupResult.HIT_PENDING, LookupResult.RETRY):
            with self.subTest(pending.name):
                sched, status, probed = self._sched({6: (LookupResult.HIT, pending)})
                self.assertIsNone(sched._lookup(status))
                self.assertIsNone(status.partial_tail_boundary)
                self.assertEqual([b for _, b in probed], [6, 6, 4, 2])

    def test_a_pending_boundary_above_a_complete_hit_keeps_the_complete_hit(self):
        sched, status, probed = self._sched(
            {14: (LookupResult.RETRY, LookupResult.HIT)}, complete_hit=8
        )
        self.assertEqual(sched._lookup(status), 8)
        self.assertEqual(sorted({b for _, b in probed}), [10, 12, 14])


class TestMatchedTokensOnTheRealScheduler(unittest.TestCase):
    """The matched-tokens hook on the real scheduler: upstream's
    OffloadingConnectorScheduler with main's fine-prefix alignment wrapper of
    _lookup, as the engine runs it, and the real RaidenOffloadingManager over
    the fake store. Hashes are 4 tokens and chunks 16 (one block), so a local
    hit can end inside a chunk, and partial tails are on."""

    BLOCK = 16
    HASH = 4
    PROMPT = 5 * BLOCK + 1
    ATTN, MAMBA = 0, 1

    def setUp(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
        )
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import init_none_hash

        from vllm_torchtpu import _patch_vllm_offload_fine_prefix_alignment

        # The wrapper as the engine-core patch stage installs it, restored on
        # exit (an earlier test in this process may have applied it).
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(
                OffloadingConnectorScheduler,
                "_lookup",
                OffloadingConnectorScheduler._lookup,
            )
        )
        stack.enter_context(
            patch.object(
                OffloadingConnectorScheduler,
                "_tpu_fine_prefix_alignment",
                False,
                create=True,
            )
        )
        _patch_vllm_offload_fine_prefix_alignment()
        init_none_hash(sha256)
        self.store = FakeKVCacheStore()

    def _scheduler(self, *, eagle_margin=None, **options):
        """The scheduler with connector ``options``. ``eagle_margin`` (one
        hash or one block) turns on EAGLE/MTP: vLLM marks the KV cache group
        that holds the draft's attention layer, as an MTP layer shares the
        target's attention group, and the margin follows the hit alignment
        (one hash under hash-unit hits, else one block)."""
        import torch
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            KVCacheConfig,
            KVCacheGroupSpec,
            MambaSpec,
        )
        from vllm.v1.kv_offload.base import OffloadingKVEventsConfig

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        eagle = eagle_margin is not None
        manager = make_manager(self.store)
        attn = FullAttentionSpec(
            block_size=self.BLOCK, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
        )
        mamba = MambaSpec(
            block_size=self.BLOCK,
            shapes=((2, 8),),
            dtypes=(torch.bfloat16,),
            mamba_cache_mode="align",
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["attn"], attn, is_eagle_group=eagle),
                KVCacheGroupSpec(["gdn"], mamba),
            ],
            cache_hit_alignment_tokens=(
                self.HASH if eagle_margin == self.HASH else None
            ),
        )
        spec = SimpleNamespace(
            config=SimpleNamespace(
                groups=[
                    SimpleNamespace(
                        group_id=self.ATTN,
                        tokens_per_block=self.BLOCK,
                        sliding_window_size_in_chunks=None,
                    ),
                    SimpleNamespace(
                        group_id=self.MAMBA,
                        tokens_per_block=self.BLOCK,
                        sliding_window_size_in_chunks=1,
                    ),
                ]
            ),
            blocks_per_chunk=1,
            tokens_per_block=[self.BLOCK, self.BLOCK],
            tokens_per_hash=self.HASH,
            offload_prompt_only=False,
            extra_config=options,
            kv_events_config=OffloadingKVEventsConfig(
                enable_kv_cache_events=False, self_describing_kv_events=False
            ),
            get_manager=lambda: manager,
        )
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(
                prefix_cache_retention_interval=None, enable_prefix_caching=True
            ),
            speculative_config=(
                SimpleNamespace(use_eagle_block_drop=lambda: True) if eagle else None
            ),
            parallel_config=SimpleNamespace(
                world_size=2, decode_context_parallel_size=1
            ),
        )
        sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
        self.assertTrue(sched.config.supports_partial_tail)
        self.assertEqual(sched._max_eagle_proof_margin, eagle_margin or 0)
        return sched

    def _request(self, req_id="req"):
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher
        from vllm.v1.request import Request

        params = SamplingParams(max_tokens=1)
        params.update_from_generation_config({}, 2)
        return Request(
            req_id,
            list(range(self.PROMPT)),
            params,
            None,
            block_hasher=get_request_block_hasher(self.HASH, sha256),
        )

    def _seed_chunks(self, request, *chunks):
        from vllm.v1.kv_offload.base import make_offload_key

        per_chunk = self.BLOCK // self.HASH
        for chunk in chunks:
            block_hash = request.block_hashes[(chunk + 1) * per_chunk - 1]
            for group in (self.ATTN, self.MAMBA):
                seed_host_entries(self.store, make_offload_key(block_hash, group))

    def test_a_mid_chunk_local_hit_takes_upstreams_hook(self):
        """A local hit of 24 tokens ends inside the second chunk. With
        host_tier_recency on, as with it off, upstream's hook answers it:
        main's wrapper returns 0 without a host-tier lookup, so nothing loads
        although the host tier holds the chunks past the hit. The option adds
        the touch of the request's keys."""
        for recency in (False, True):
            with self.subTest(host_tier_recency=recency):
                sched = self._scheduler(host_tier_recency=recency)
                request = self._request()
                sched.on_new_request(request)
                self._seed_chunks(request, 0, 1, 2, 3)
                manager = sched.manager
                with (
                    patch.object(manager, "lookup", wraps=manager.lookup) as lookup,
                    patch.object(manager, "touch", wraps=manager.touch) as touch,
                ):
                    self.assertEqual(
                        sched.get_num_new_matched_tokens(request, 24), (0, False)
                    )
                lookup.assert_not_called()
                self.assertEqual(touch.called, recency)
                req_status = sched._req_status["req"]
                self.assertEqual(req_status.num_locally_computed_tokens, 24)
                self.assertEqual(
                    [s.num_hit_chunks for s in req_status.group_states], [1, 1]
                )
                sched._release_step()

    def test_the_hook_reads_the_request_vllm_registered(self):
        """vLLM's add_request registers every request (on_new_request) before
        schedule() asks about it, and upstream's hook reads its status
        directly. So does this one, at the async-load cap and under
        host_tier_recency: a request nobody registered raises KeyError, as
        upstream's does. Registering it here would run upstream's
        on_new_request inside schedule(), which releases the step region an
        earlier request opened."""
        cases = (
            # (options, local hit): the cap with one load in flight, and a
            # local hit inside a chunk under recency.
            ({"max_async_loads": 1}, 16),
            ({"host_tier_recency": True}, 24),
        )
        for options, local_hit in cases:
            with self.subTest(options):
                sched = self._scheduler(**options)
                sched._jobs[99] = SimpleNamespace(is_store=False)
                registered = self._request("earlier")
                sched.on_new_request(registered)
                # An earlier request's hook opened the step region.
                sched._acquire_step()
                region = sched._step_region
                stray = self._request("stray")
                try:
                    with self.assertRaises(KeyError):
                        sched.get_num_new_matched_tokens(stray, local_hit)
                    self.assertIs(sched._step_region, region)
                    self.assertNotIn("stray", sched._req_status)
                finally:
                    sched._release_step()

    def test_the_resolver_reads_the_request_vllm_registered(self):
        """The divergent-hit resolver runs in schedule()'s waiting loop, just
        before upstream's hook, and reads the request's status directly as
        that hook does: a request nobody registered raises KeyError and stays
        unregistered, before and after an earlier request's hook opened the
        step region, which stays open. Registering it here would run
        upstream's on_new_request, which releases that region."""
        for region_open in (False, True):
            with self.subTest(step_region_open=region_open):
                sched, _ = self._resolver()
                if region_open:
                    sched._acquire_step()
                region = sched._step_region
                stray = self._request("stray")
                try:
                    with self.assertRaises(KeyError):
                        sched.resolve_divergent_local_hit_tokens(
                            stray, 4 * self.BLOCK, self.BLOCK, self.BLOCK
                        )
                    self.assertIs(sched._step_region, region)
                    self.assertNotIn("stray", sched._req_status)
                finally:
                    sched._release_step()

    def _seed_partial_tail(self, request, boundary):
        from vllm.v1.kv_offload.base import make_offload_key

        block_hash = request.block_hashes[boundary // self.HASH - 1]
        for group in (self.ATTN, self.MAMBA):
            seed_host_entries(self.store, make_offload_key(block_hash, group))

    def test_a_lookup_that_loads_nothing_keeps_no_partial_tail(self):
        """An earlier lookup found a partial tail at 20 tokens. A lookup that
        answers 0 without running (a local hit inside a chunk, which main's
        wrapper answers, or a request that skips the prefix cache) clears
        that boundary, so the touch refreshes only the local hit's own
        partial tail. A lookup that finds the partial tail keeps it for the
        load."""
        cases = (
            # (case, local hit, skip_reading_prefix_cache, seeded tail,
            #  answer, boundary after, partial tails touched)
            ("mid-chunk local hit", 24, False, False, (0, False), None, [24]),
            ("skips the prefix cache", 16, True, False, (0, False), None, []),
            ("partial-tail hit", 16, False, True, (4, True), 20, [20]),
        )
        for case, local_hit, skip, seeded, answer, boundary, tails in cases:
            with self.subTest(case):
                sched = self._scheduler(host_tier_recency=True)
                request = self._request()
                request.skip_reading_prefix_cache = skip
                sched.on_new_request(request)
                if seeded:
                    self._seed_partial_tail(request, 20)
                req_status = sched._req_status["req"]
                req_status.partial_tail_boundary = 20
                with patch.object(
                    sched, "_touch_partial_tail", wraps=sched._touch_partial_tail
                ) as touched:
                    self.assertEqual(
                        sched.get_num_new_matched_tokens(request, local_hit), answer
                    )
                self.assertEqual(req_status.partial_tail_boundary, boundary)
                self.assertEqual([c.args[2] for c in touched.call_args_list], tails)
                sched._release_step()

    def test_an_allocation_that_loads_nothing_keeps_no_partial_tail(self):
        """A lookup found a partial tail at 20 tokens, and the scheduler then
        allocated the request with no external tokens (another connector's
        hit, or vLLM keeping a local sub-block tail). Under
        host_tier_recency the boundary is cleared, so the request's store
        steps do not keep refreshing that tail; without it upstream's
        allocation leaves the field as it is."""
        for recency, boundary in ((True, None), (False, 20)):
            with self.subTest(host_tier_recency=recency):
                sched = self._scheduler(host_tier_recency=recency)
                request = self._request()
                sched.on_new_request(request)
                req_status = sched._req_status["req"]
                req_status.partial_tail_boundary = 20
                sched.update_state_after_alloc(
                    request, SimpleNamespace(blocks=([], [])), 0
                )
                self.assertEqual(req_status.partial_tail_boundary, boundary)
                if recency:
                    with patch.object(sched, "_touch_partial_tail") as touched:
                        sched._touch(req_status)
                    touched.assert_not_called()

    def test_the_cap_does_not_defer_a_request_that_can_load_nothing(self):
        """The host tier holds chunks 1 to 3 past a local hit of 16, and one
        load is in flight at a cap of one. Unbounded, the cap's probe finds
        48 tokens and defers the request. With the hook's max_num_new_tokens
        at 8, less than a chunk, upstream's lookup can load nothing, so the
        probe answers 0 and the request goes on to upstream's (0, False)."""
        for bound, answer in ((None, (None, False)), (8, (0, False))):
            with self.subTest(max_num_new_tokens=bound):
                sched = self._scheduler(max_async_loads=1)
                sched._jobs[99] = SimpleNamespace(is_store=False)
                request = self._request()
                sched.on_new_request(request)
                self._seed_chunks(request, 1, 2, 3)
                self.assertEqual(
                    sched.get_num_new_matched_tokens(
                        request, 16, max_num_new_tokens=bound
                    ),
                    answer,
                )
                sched._release_step()

    def _seed_keys(self, request, groups, *boundaries, pending=False):
        """Seeds the host-tier keys of ``groups`` at token ``boundaries``: a
        chunk's end (its attention chunk, or the recurrent state there) or a
        partial tail. ``pending`` marks them as stores still in flight, which
        the manager's lookup answers HIT_PENDING."""
        from vllm.v1.kv_offload.base import make_offload_key

        for boundary in boundaries:
            block_hash = request.block_hashes[boundary // self.HASH - 1]
            for group in groups:
                key = make_offload_key(block_hash, group)
                seed_host_entries(self.store, key)
                if pending:
                    self._manager._inflight_store_keys.add(key)

    def _resolver(self, **options):
        """The scheduler over an empty host tier, and a registered request,
        as vLLM's add_request leaves them."""
        self.store = FakeKVCacheStore()
        sched = self._scheduler(**options)
        self._manager = sched.manager
        request = self._request()
        sched.on_new_request(request)
        return sched, request

    def _resolve(self, sched, request, num_local, num_reconciled):
        """resolve_divergent_local_hit_tokens as the pipeline chunk scheduler
        calls it (it records the reconciled hit first). Returns the answer
        and each probe's base, bound and number of manager lookups."""
        request._tpu_local_hit_tokens = num_reconciled
        lookup = sched._lookup
        probes = []
        with patch.object(
            sched.manager, "lookup", wraps=sched.manager.lookup
        ) as manager_lookup:

            def probe(req_status, max_num_new_tokens=None):
                base = req_status.num_locally_computed_tokens
                before = manager_lookup.call_count
                hit = lookup(req_status, max_num_new_tokens)
                probes.append(
                    (base, max_num_new_tokens, manager_lookup.call_count - before)
                )
                return hit

            with patch.object(sched, "_lookup", probe):
                answer = sched.resolve_divergent_local_hit_tokens(
                    request, num_local, num_reconciled, self.BLOCK
                )
        return answer, probes

    def test_a_store_in_flight_past_the_block_is_left_to_the_hook(self):
        """The host tier holds chunk 0 with its state, and chunk 4 with the
        state at 80; chunk 1's attention store is still in flight, and chunk
        2 is not there. Unbounded, the probe at 16 looked past its block and
        answered "wait" for that store, although no state ends chunk 1. The
        bounded probe looks at chunk 1 only, finds no state at its end, and
        the resolver keeps the reconciled hit. Upstream's hook, asked there,
        still waits for the store."""
        A, M = self.ATTN, self.MAMBA
        for recency in (False, True):
            with self.subTest(host_tier_recency=recency):
                sched, request = self._resolver(host_tier_recency=recency)
                self._seed_keys(request, (A, M), 16, 80)
                self._seed_keys(request, (A,), 32, pending=True)
                answer, probes = self._resolve(sched, request, 32, 16)
                self.assertIsNone(answer)
                self.assertEqual([p[:2] for p in probes], [(32, None), (16, 17)])
                self.assertEqual(
                    sched.get_num_new_matched_tokens(request, 16), (None, False)
                )
                sched._release_step()

    def test_the_resolvers_probes_look_one_block_past_their_base(self):
        """The host tier holds the attention chunks of the whole local hit
        (80 tokens) but the recurrent state at most at the end of chunk 1.
        From the aligned hit down, each probe below the first one looks one
        block plus one token past its base, so it looks up one key per group
        and the partial-tail boundaries inside that block, not every chunk
        up to the first miss. The answer is the highest base whose block the
        host tier completes, or None without any state."""
        A, M = self.ATTN, self.MAMBA
        bound = self.BLOCK + 1
        per_probe = 2 + self.BLOCK // self.HASH - 1
        cases = (
            # (recurrent state at, answer, bases of the bounded probes)
            ([32], 16, [64, 48, 32, 16]),
            ([], None, [64, 48, 32, 16, 0]),
        )
        for state, answer, bases in cases:
            with self.subTest(state=state):
                sched, request = self._resolver()
                self._seed_keys(request, (A,), 16, 32, 48, 64, 80)
                self._seed_keys(request, (M,), *state)
                got, probes = self._resolve(sched, request, 80, 0)
                self.assertEqual(got, answer)
                # The first probe, at the aligned hit, is not bounded.
                self.assertEqual(probes[0][:2], (80, None))
                self.assertEqual(
                    [p[:2] for p in probes[1:]], [(b, bound) for b in bases]
                )
                for base, _, lookups in probes[1:]:
                    self.assertLessEqual(lookups, per_probe, base)

    def test_the_hook_loads_at_the_resolvers_answer(self):
        """Per host-tier layout, the resolver's answer and its probes, then
        upstream's hook asked at that answer, as vLLM's waiting loop asks it
        once the pipeline chunk scheduler has cut the local hit there: it
        loads past the reconciled hit, or waits for a pending store."""
        A, M, B = self.ATTN, self.MAMBA, self.BLOCK + 1
        AM = (A, M)
        deep = [(80, None), (64, B), (48, B), (32, B), (16, B)]
        cases = (
            # (case,
            #  (local hit, reconciled hit, seeded keys [(groups, boundaries)],
            #   pending keys [(group, boundary)]),
            #  (answer, probes [(base, bound)], the hook at the answer))
            (
                "a partial tail past the aligned hit",
                (70, 16, [(AM, [72])], []),
                (64, [(64, None)], (8, True)),
            ),
            (
                "that partial tail pending",
                (70, 16, [(AM, [72])], [(M, 72)]),
                (64, [(64, None)], (None, False)),
            ),
            (
                "the last block's state, one block back",
                (64, 16, [((A,), [32, 48, 64]), ((M,), [64])], []),
                (48, [(64, None), (48, B)], (16, True)),
            ),
            (
                "that state pending",
                (64, 16, [((A,), [32, 48, 64]), ((M,), [64])], [(M, 64)]),
                (48, [(64, None), (48, B)], (None, False)),
            ),
            (
                "a partial tail two blocks back",
                (80, 16, [(AM, [48, 56])], []),
                (48, [(80, None), (64, B), (48, B)], (8, True)),
            ),
            (
                "the state in a deeper chunk",
                (80, 0, [((A,), [16, 32, 48, 64, 80]), ((M,), [32])], []),
                (16, deep, (16, True)),
            ),
            (
                "the state in a deeper chunk, pending",
                (80, 0, [((A,), [16, 32, 48, 64, 80]), ((M,), [32])], [(M, 32)]),
                (16, deep, (None, False)),
            ),
            (
                "a hit past the aligned hit that ends at the reconciled hit",
                (78, 72, [(AM, [72])], []),
                (None, [(64, None)], None),
            ),
            (
                "a hit one block back that ends at the reconciled hit",
                (64, 56, [(AM, [56])], []),
                (None, [(64, None), (48, B)], None),
            ),
            (
                "attention without any state",
                (80, 0, [((A,), [16, 32, 48, 64, 80])], []),
                (None, [*deep, (0, B)], None),
            ),
        )
        for case, (local, reconciled, seeds, pending), expected in cases:
            answer, probes, hook = expected
            for recency in (False, True):
                with self.subTest(case, host_tier_recency=recency):
                    sched, request = self._resolver(host_tier_recency=recency)
                    for groups, boundaries in seeds:
                        self._seed_keys(request, groups, *boundaries)
                    for group, boundary in pending:
                        self._seed_keys(request, (group,), boundary, pending=True)
                    got, seen = self._resolve(sched, request, local, reconciled)
                    self.assertEqual(got, answer)
                    self.assertEqual([p[:2] for p in seen], probes)
                    if answer is None:
                        continue
                    self.assertEqual(
                        sched.get_num_new_matched_tokens(request, answer), hook
                    )
                    if hook[0]:
                        self.assertGreater(answer + hook[0], reconciled)
                    sched._release_step()

    def test_a_partial_tail_is_found_from_each_base_below_it(self):
        """The host tier holds chunk 2 and a partial tail at 56 tokens.
        Upstream's lookup answers 24 from 32 and 8 from 48, so the probe at
        48 finds the partial tail before the probe at 32 runs: the resolver
        answers 48, the highest base below the local hit whose block the
        host tier completes."""
        sched, request = self._resolver()
        self._seed_keys(request, (self.ATTN, self.MAMBA), 48, 56)
        req_status = sched._req_status["req"]
        req_status.update_offload_keys()
        with sched._manager_locked():
            self.assertEqual(sched._quiet_lookup(req_status, 32), 24)
            self.assertEqual(sched._quiet_lookup(req_status, 48), 8)
        answer, probes = self._resolve(sched, request, 80, 16)
        self.assertEqual(answer, 48)
        self.assertEqual([p[0] for p in probes], [80, 64, 48])

    def test_with_an_eagle_group_a_bounded_probe_finds_its_blocks_hits(self):
        """With EAGLE/MTP on, upstream's lookup confirms the draft group's
        chunk only with the chunk after it, which it then pops, and keys
        that group's partial tail at the proof position, one hash or one
        block past the boundary. A probe bounded at one block plus one token
        finds what the unbounded lookup finds from its base: the block's
        full hit, which needs the next chunk, and each partial tail inside
        the block. Without the next chunk, neither finds the block."""
        A, M, B = self.ATTN, self.MAMBA, self.BLOCK
        for margin in (self.HASH, self.BLOCK):
            for base in (B, 2 * B, 3 * B):
                end = base + B
                block = [(A, end), (M, end)]
                layouts = [
                    # (case, seeded keys [(group, boundary)], hit)
                    ("the block and the next chunk", [*block, (A, end + B)], B),
                    ("the block alone", block, 0),
                ]
                for k in range(self.HASH, B, self.HASH):
                    # The draft group keys a partial tail at its proof position.
                    tail = [(A, base + k + margin), (M, base + k)]
                    layouts.append((f"a partial tail at {base + k}", tail, k))
                for case, seeds, hit in layouts:
                    with self.subTest(case, eagle_margin=margin, base=base):
                        sched, request = self._resolver(eagle_margin=margin)
                        for group, boundary in seeds:
                            self._seed_keys(request, (group,), boundary)
                        req_status = sched._req_status["req"]
                        req_status.update_offload_keys()
                        with sched._manager_locked():
                            bounded = sched._quiet_lookup(req_status, base, B + 1)
                            unbounded = sched._quiet_lookup(req_status, base)
                        self.assertEqual((bounded, unbounded), (hit, hit))

    def test_with_an_eagle_group_the_hook_loads_at_the_resolvers_answer(self):
        """The host tier holds attention chunks 1 to 3 and the recurrent
        state at 64, with EAGLE/MTP on. The probe one block back finds that
        block only with attention chunk 4 there too, which upstream's lookup
        pops: with it, the bounded probe finds the block and the resolver
        answers 48, where upstream's hook loads the block; without it, no
        probe finds a hit and the resolver keeps the reconciled hit."""
        A, M, B = self.ATTN, self.MAMBA, self.BLOCK + 1
        cases = (
            # (attention chunks seeded up to, answer, probes [(base, bound)],
            #  the hook at the answer)
            (80, 48, [(64, None), (48, B)], (16, True)),
            (64, None, [(64, None), (48, B), (32, B), (16, B)], None),
        )
        for margin in (self.HASH, self.BLOCK):
            for last, answer, probes, hook in cases:
                for recency in (False, True):
                    with self.subTest(
                        eagle_margin=margin,
                        attention_to=last,
                        host_tier_recency=recency,
                    ):
                        sched, request = self._resolver(
                            eagle_margin=margin, host_tier_recency=recency
                        )
                        self._seed_keys(request, (A,), *range(32, last + 1, self.BLOCK))
                        self._seed_keys(request, (M,), 64)
                        got, seen = self._resolve(sched, request, 64, 16)
                        self.assertEqual(got, answer)
                        self.assertEqual([p[:2] for p in seen], probes)
                        if answer is None:
                            continue
                        self.assertEqual(
                            sched.get_num_new_matched_tokens(request, answer), hook
                        )
                        sched._release_step()


if __name__ == "__main__":
    unittest.main()
