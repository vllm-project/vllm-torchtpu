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
"""Unit tests for Wave 4A offload optimizations:

- Lazy-exclusive restore (`exclusive_restore="lazy_evict"`, `lazy_evict_grace_s`)
- Native `SaveRemote` elastic peer victim spillover (`spill_to_peer`)
- Tail-first post-store LRU ordering (`tail_first_store_order`)
- Arrival-time zero-RPC local host DRAM & draft SWA sidecar touch
- Tier-cost-aware Prefill HBM eviction seeding (`VLLM_TPU_EVICT_SEED_LOADED_HITS`)
- Full-window prefetch cap & positive-only `remote_lookup_ttl_ms` memoization
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    make_offload_key,
)

from tests.offload.test_raiden_exclusive import (
    _EvictableFakeStore,
    _wb_scheduler,
)
from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeRaidenBlockId,
    _ctx,
    _group_key,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core.arrival_touch import ArrivalLocalToucher, touch_hbm_prefix
from vllm_torchtpu.core.reuse_aware_eviction import (
    SegmentedFreeBlockQueue,
    seed_loaded_block_hits,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)
from vllm_torchtpu.offload.draft_swa import DraftSwaSidecarDirectory
from vllm_torchtpu.offload.raiden_connector import (
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
    WriteBackPolicy,
)
from vllm_torchtpu.offload.raiden_store import (
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
)


class _Wave4aFakeStore(_EvictableFakeStore):
    """Evictable fake store with SaveRemote, SUBSET lookup, and RPC counting."""

    def __init__(self, cap: int = 16, *, support_remote_save: bool = True) -> None:
        super().__init__(cap=cap)
        self.support_remote_save = support_remote_save
        self.remote_save_calls: list[tuple[list[bytes], object]] = []
        self.global_lookup_calls: int = 0
        self.local_lookup_calls: int = 0
        self.pending_remote_saves: dict[bytes, object] = {}
        self._remote_done: list[bytes] = []
        self._remote_failed: list[bytes] = []
        self._remote_existing: list[bytes] = []
        self._remote_unregistered: list[bytes] = []

    def lookup(
        self,
        block_hashes,
        enable_global: bool = False,
        pin_found: bool = True,
        host_resident_only: bool = False,
        mode=None,
    ):
        if enable_global:
            self.global_lookup_calls += 1
        else:
            self.local_lookup_calls += 1
        if mode == "SUBSET":
            out = []
            for h in block_hashes:
                entry = self.entries.get(h)
                if entry is None:
                    continue
                if host_resident_only and entry.status not in (
                    FakeBlockStatus.HOST,
                    FakeBlockStatus.HOST_AND_HBM,
                ):
                    continue
                if pin_found:
                    entry.pin_count += 1
                out.append(
                    (
                        h,
                        FakeRaidenBlockId(
                            raiden_id=self.raiden_id,
                            host_block_id=getattr(entry, "host_block_id", -1),
                            device_block_id=entry.device_block_id,
                            status=entry.status,
                        ),
                    )
                )
            return out
        return super().lookup(
            block_hashes, enable_global=enable_global, pin_found=pin_found
        )

    def save(self, block_hashes, dst_raiden_id=None) -> bool:
        if dst_raiden_id is None:
            return super().save(block_hashes)
        if not self.support_remote_save:
            raise TypeError("save() got an unexpected keyword argument 'dst_raiden_id'")
        hashes = list(block_hashes)
        self.remote_save_calls.append((hashes, dst_raiden_id))
        for h in hashes:
            entry = self.entries.get(h)
            if entry is None or entry.status not in (
                FakeBlockStatus.HOST,
                FakeBlockStatus.HOST_AND_HBM,
            ):
                return False
        for h in hashes:
            self.entries[h].pin_count += 1
            self.pending_remote_saves[h] = dst_raiden_id
        return True

    def finish_remote_save(
        self,
        *,
        done: list[bytes] = (),
        failed: list[bytes] = (),
        existing: list[bytes] = (),
        unregistered: list[bytes] = (),
    ) -> None:
        all_resolved = set(done) | set(failed) | set(existing) | set(unregistered)
        for h in all_resolved:
            self.pending_remote_saves.pop(h, None)
            if h in self.entries:
                self.entries[h].pin_count = max(0, self.entries[h].pin_count - 1)
        self._remote_done.extend(done)
        # Match C++ KVCacheStore contract: existing and unregistered are
        # subsets of failed.
        combined_failed = list(failed) + list(existing) + list(unregistered)
        self._remote_failed.extend(combined_failed)
        self._remote_existing.extend(existing)
        self._remote_unregistered.extend(unregistered)

    def poll_save_status(self):
        done, failed, pending, existing, unreg = super().poll_save_status()
        out = (
            list(done) + self._remote_done,
            list(failed) + self._remote_failed,
            list(pending) + list(self.pending_remote_saves),
            list(existing) + self._remote_existing,
            list(unreg) + self._remote_unregistered,
        )
        self._remote_done = []
        self._remote_failed = []
        self._remote_existing = []
        self._remote_unregistered = []
        return out


_SUBSET_STORE_TYPES = SimpleNamespace(
    BlockStatus=FakeBlockStatus,
    RaidenBlockId=FakeRaidenBlockId,
    LookupMatchMode=SimpleNamespace(PREFIX="PREFIX", SUBSET="SUBSET"),
)


@pytest.fixture(autouse=True)
def _seed_pythonhashseed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Satisfy global-registry cross-replica hash-seed check in unit tests."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")


def _store_keys(
    mgr: RaidenOffloadingManager,
    store: _Wave4aFakeStore,
    job_id: int,
    keys: list[OffloadKey],
    bids: list[int],
) -> None:
    ctx = _ctx(f"store-{job_id}")
    mgr.on_new_request(ctx)
    out = mgr.prepare_store(keys, ctx)
    assert out is not None
    if out.keys_to_store:
        bid_map = dict(zip(keys, bids, strict=True))
        save_bids = [bid_map[k] for k in out.keys_to_store]
        mgr.submit_store_job(job_id, out.keys_to_store, save_bids)
        store.complete_save(mgr._expand_keys(out.keys_to_store))
        finished = mgr.poll_finished_jobs()
        assert len(finished) == 1 and finished[0].success
    mgr.on_request_finished(ctx)


def _load_and_schedule(
    mgr: RaidenOffloadingManager,
    store: _Wave4aFakeStore,
    job_id: int,
    req_id: str,
    keys: list[OffloadKey],
) -> None:
    ctx = _ctx(req_id)
    mgr.on_new_request(ctx)
    spec = mgr.prepare_load(keys, ctx)
    assert spec.pinned
    mgr.submit_load_job(
        job_id,
        keys,
        list(range(10, 10 + len(keys))),
        req_id,
        pinned=True,
        host_block_ids=spec.host_block_ids,
    )
    store.complete_load(mgr._expand_keys(keys))
    done = mgr.poll_finished_jobs()
    assert len(done) == 1 and done[0].success
    mgr.release_pending_exclusive([req_id])
    mgr.on_request_finished(ctx)


def test_lazy_evict_defers_eviction_rescues_zero_dma_and_evicts_tail_first() -> None:
    """lazy_evict keeps entries under headroom (0-DMA rescue + SLRU
    promote only on rescue) and JIT-evicts tails before prefix head under
    capacity pressure while respecting grace_s."""
    cap = 4
    store = _Wave4aFakeStore(cap=cap)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=cap,
        offload_logical_blocks_capacity=cap,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-lazy",
        slru_probation_frac=0.25,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    assert mgr.enable_exclusive_restore("lazy_evict", lazy_evict_grace_s=0.0) == (
        "lazy_evict"
    )
    k0, k1, k2 = _group_key(1, 0), _group_key(2, 0), _group_key(3, 0)
    _store_keys(mgr, store, 1, [k0, k1, k2], [1, 2, 3])
    assert store.evict_calls == []

    # Load [k0, k1]: lazy_evict marks them in reverse order (k1 oldest, k0 last)
    # WITHOUT calling store.evict(), so a sibling lookup still hits DRAM.
    _load_and_schedule(mgr, store, 2, "req-1", [k0, k1])
    assert store.evict_calls == []
    assert mgr.lookup(k0, _ctx("sib")) == LookupResult.HIT
    assert mgr.lookup(k1, _ctx("sib")) == LookupResult.HIT
    assert list(mgr._lazy_evict_pool.keys()) == [k1, k0]

    # HBM evicts k0 back via prepare_store before DRAM pressure: 0-DMA rescue
    # pops k0 from lazy pool and promotes ONLY k0 into SLRU protected (not k2).
    out = mgr.prepare_store([k0, k2], _ctx("rescue"))
    assert out is not None and out.keys_to_store == []
    assert mgr._slru.is_protected(k0)
    assert not mgr._slru.is_protected(k2)
    assert list(mgr._lazy_evict_pool.keys()) == [k1]

    # Now fill DRAM beyond capacity (3 live + 2 new = 5 > 4 -> deficit = 1):
    # JIT lazy_evict evicts k1 before insert() so k0 and k2 survive untouched!
    k3, k4 = _group_key(4, 0), _group_key(5, 0)
    _store_keys(mgr, store, 3, [k3, k4], [4, 5])
    assert len(store.evict_calls) == 1
    assert store.evict_calls[0] == sub_hashes(k1, 1)
    assert mgr.is_erased(k1)
    assert mgr.lookup(k0, _ctx("chk")) == LookupResult.HIT
    assert mgr.lookup(k2, _ctx("chk")) == LookupResult.HIT


def test_lazy_evict_respects_grace_period() -> None:
    cap = 2
    store = _Wave4aFakeStore(cap=cap)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=cap,
        offload_logical_blocks_capacity=cap,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-grace",
        slru_probation_frac=0.50,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    mgr.enable_exclusive_restore("lazy_evict", lazy_evict_grace_s=15.0)
    k0, k1 = _group_key(10, 0), _group_key(11, 0)
    _store_keys(mgr, store, 1, [k0, k1], [10, 11])
    _load_and_schedule(mgr, store, 2, "req-g", [k0])
    # Within 15s grace window, JIT lazy_evict must NOT call store.evict().
    k2 = _group_key(12, 0)
    _store_keys(mgr, store, 3, [k2], [12])
    assert store.evict_calls == []


def test_write_back_policy_accepts_lazy_evict_modes() -> None:
    p1 = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "lazy_evict",
                "lazy_evict_grace_s": 5.0,
            }
        }
    )
    assert p1 is not None
    assert p1.victim is True
    assert p1.exclusive_restore == "lazy_evict"
    assert p1.lazy_evict_grace_s == pytest.approx(5.0)

    p2 = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "load_lazy_evict",
            }
        }
    )
    assert p2 is not None
    assert p2.victim is False
    assert p2.exclusive_restore == "lazy_evict"


def test_saveremote_spill_demoted_only_and_poll_eviction_semantics() -> None:
    """SaveRemote auto-discovers peer from REMOTE lookup, spills ONLY
    SLRU-demoted multi-turn keys above watermark, evicts on done/existing
    (without marking erased), and does NOT evict on unregistered/failed."""
    cap = 4
    store = _Wave4aFakeStore(cap=cap)
    peer_id = "decode-peer-0"
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=cap,
        offload_logical_blocks_capacity=cap,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="prefill-spill",
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        slru_probation_frac=0.50,  # protected_cap = 2
        spill_to_peer=True,
        spill_high_watermark=0.75,  # >= 3 keys
        spill_batch_size=4,
        spill_max_inflight=8,
        spill_demoted_only=True,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    # Auto-discover peer_id from a REMOTE lookup hit.
    remote_k = _group_key(99, 0)
    remote_sh = sub_hashes(remote_k, 1)[0]
    store.global_entries[remote_sh] = FakeRaidenBlockId(
        raiden_id=peer_id,
        host_block_id=7,
        device_block_id=-1,
        status=FakeBlockStatus.REMOTE,
    )
    assert mgr.lookup(remote_k, _ctx("discover")) == LookupResult.HIT
    assert mgr._spill_peer_raiden_id == peer_id

    # Store 3 one-shot probation keys: demoted_only=True must spill NOTHING.
    k0, k1, k2 = _group_key(1, 0), _group_key(2, 0), _group_key(3, 0)
    _store_keys(mgr, store, 1, [k0, k1, k2], [1, 2, 3])
    assert mgr.poll_finished_jobs() == []
    assert store.remote_save_calls == []

    # Promote k0, k1, then k2 -> k0 is demoted out of protected (cap=2) into
    # probation with `_demoted = {k0}`!
    mgr.prepare_store([k0], _ctx("p0"))
    mgr.prepare_store([k1], _ctx("p1"))
    mgr.prepare_store([k2], _ctx("p2"))
    assert mgr._slru.is_demoted(k0)
    assert mgr._slru.is_protected(k1) and mgr._slru.is_protected(k2)

    # Next poll triggers SaveRemote for ONLY k0 (not protected k1/k2).
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 1
    assert store.remote_save_calls[0] == (sub_hashes(k0, 1), peer_id)

    # Case A1: unregistered must NOT evict locally!
    store.finish_remote_save(unregistered=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert store.evict_calls == []
    assert sub_hashes(k0, 1)[0] in store.entries

    # Case A2: existing AND unregistered together must NOT evict locally
    # (unregistered overrides existing because peers cannot discover the block).
    mgr._spill_backoff_until = 0.0
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 2
    store.finish_remote_save(existing=sub_hashes(k0, 1), unregistered=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert store.evict_calls == []
    assert sub_hashes(k0, 1)[0] in store.entries

    # Re-trigger spill for k0 and resolve as `existing` (subset of failed in C++):
    # MUST evict locally WITHOUT marking `_erased_keys`!
    mgr._spill_backoff_until = 0.0
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 3
    store.finish_remote_save(existing=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert len(store.evict_calls) == 1
    assert store.evict_calls[0] == sub_hashes(k0, 1)
    assert sub_hashes(k0, 1)[0] not in store.entries
    assert not mgr.is_erased(k0)
    assert not mgr._slru.contains(k0)


def test_tail_first_store_order_keeps_prefix_head_newest_mru() -> None:
    """tail_first_store_order keeps prefix head #0 newest in C++ LRU
    and SLRU _lru without falsely promoting to protected."""
    store = _Wave4aFakeStore(cap=8)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=8,
        offload_logical_blocks_capacity=8,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-tail-first",
        slru_probation_frac=0.25,
        tail_first_store_order=True,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    keys = [_group_key(i, 0) for i in range(4)]
    # Ascending device block IDs preserve contiguous DMA during save().
    _store_keys(mgr, store, 1, keys, [10, 11, 12, 13])
    # After store completes, tail keys[3] is oldest (first to evict) and
    # prefix head keys[0] is newest MRU in BOTH C++ LRU and SLRU shadow!
    expected_hashes = [sub_hashes(k, 1)[0] for k in reversed(keys)]
    assert list(store.lru.keys()) == expected_hashes
    assert list(mgr._slru._lru.keys()) == list(reversed(keys))
    assert mgr.slru_stats().protected == 0
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_arrival_touch_refreshes_local_dram_across_holes_and_draft_sidecar() -> None:
    """Arrival touch calls ArrivalLocalToucher even on HBM miss
    (matched_tokens == 0), refreshes local DRAM tail-first across remote holes
    with 0 global RPCs (skipping lazy_evict duplicates), and touches sidecar."""
    store = _Wave4aFakeStore(cap=10)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=10,
        offload_logical_blocks_capacity=10,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-arrival-dram",
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        slru_probation_frac=0.30,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    mgr.enable_exclusive_restore("lazy_evict")
    # k0 is on peer (hole in local DRAM), k1 & k2 are in local DRAM, k3 is a
    # lazy_evict duplicate already in HBM; k_cold is newer than k1/k2 initially.
    hashes = [b"arr_%04d" % i for i in range(5)]
    keys = [make_offload_key(h, 0) for h in hashes]
    _store_keys(mgr, store, 1, [keys[1], keys[2], keys[3], keys[4]], [1, 2, 3, 4])
    _load_and_schedule(mgr, store, 2, "req-dup", [keys[3]])
    assert keys[3] in mgr._lazy_evict_pool

    # Build minimal scheduler + sidecar + connector implementing ArrivalLocalToucher.
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(
        kv_group_configs=(
            SimpleNamespace(
                group_idx=0,
                tokens_per_chunk=1024,
                hashes_per_chunk=1,
                is_eagle_group=False,
                sliding_window_size_in_chunks=None,
            ),
        )
    )
    sched._raiden_manager = mgr
    sched._draft_prefix_guard = None
    sidecar = DraftSwaSidecarDirectory(
        capacity=8, sliding_window=2048, logical_block_tokens=1024, root_blocks=1
    )
    sidecar._ready_slots[keys[2]] = 0
    sidecar._ready_slots[keys[4]] = 1
    sched._draft_sidecar_dir = sidecar

    connector = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    connector.connector_scheduler = sched
    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [connector]
    assert isinstance(connector, ArrivalLocalToucher)
    assert isinstance(multi, ArrivalLocalToucher)

    # Simulate HBM miss (matched_tokens == 0) in arrival_touch.touch_hbm_prefix.
    kv_mgr = SimpleNamespace(
        enable_caching=True,
        block_pool=SimpleNamespace(free_block_queue=MagicMock()),
        coordinator=SimpleNamespace(
            find_longest_cache_hit=lambda _h, _n: ([], 0, None)
        ),
    )
    req = SimpleNamespace(
        skip_reading_prefix_cache=False,
        num_computed_tokens=0,
        block_hashes=hashes[:4],  # k0 (missing locally), k1, k2, k3 (lazy dup)
        num_tokens=4096,
    )
    global_before = store.global_lookup_calls
    moved, draft_hbm = touch_hbm_prefix(kv_mgr, req, connector=multi)
    assert (moved, draft_hbm) == (0, 0)
    # 0 global RPCs!
    assert store.global_lookup_calls == global_before
    # k1 and k2 moved past k4 (tail-first so k1 is newest MRU); k3 skipped!
    lru_order = list(store.lru.keys())
    assert lru_order.index(sub_hashes(keys[1], 1)[0]) > lru_order.index(
        sub_hashes(keys[2], 1)[0]
    )
    assert lru_order.index(sub_hashes(keys[2], 1)[0]) > lru_order.index(
        sub_hashes(keys[4], 1)[0]
    )
    assert lru_order.index(sub_hashes(keys[3], 1)[0]) < lru_order.index(
        sub_hashes(keys[2], 1)[0]
    )
    # Sidecar tail key k2 was moved ahead of k4.
    assert list(sidecar._ready_slots.keys()) == [keys[4], keys[2]]
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_seed_loaded_hbm_eviction_hits_promotes_remote_blocks() -> None:
    """VLLM_TPU_EVICT_SEED_LOADED_HITS seeds +1 for local DRAM loads and
    max(protect_hits, 2) for remote peer loads so remote prefixes enter HBM's
    protected segment on free; env var is compile-cache ignored."""
    assert "VLLM_TPU_EVICT_SEED_LOADED_HITS" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    blocks = [KVCacheBlock(block_id=i) for i in range(6)]
    for b in blocks:
        b.set_block_hash(f"h{b.block_id}")  # type: ignore[arg-type]
    q = SegmentedFreeBlockQueue(
        blocks, num_pool_blocks=6, protect_hits=2, protected_frac=0.5
    )
    # Remove blocks 1 (local) and 2 (remote) as if allocated to a request.
    q.remove(blocks[1])
    q.remove(blocks[2])
    assert seed_loaded_block_hits(q, [1], 1) == 1
    assert seed_loaded_block_hits(q, [2], max(q.protect_hits, 2)) == 1
    assert q.hits[1] == 1
    assert q.hits[2] == 2
    q.append_n([blocks[1], blocks[2]])
    assert 1 not in q.protected_ids
    assert 2 in q.protected_ids

    # Verify TPURaidenOffloadingScheduler._seed_loaded_hbm_eviction_hits wiring.
    k_loc, k_rem = _group_key(1, 0), _group_key(2, 0)
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched._block_pool = SimpleNamespace(free_block_queue=q)
    sched._req_status = {"r1": SimpleNamespace(transfer_jobs={42})}
    sched._current_batch_load_jobs = {
        42: SimpleNamespace(
            src_spec=RaidenLoadStoreSpec(
                [k_loc, k_rem],
                pinned=True,
                remote_slices={k_rem: {b"sub": object()}},
            ),
            dst_spec=GPULoadStoreSpec(
                block_ids=np.array([3, 4], dtype=np.int64),
                group_sizes=[2],
                block_indices=[0],
            ),
        )
    }
    req = SimpleNamespace(request_id="r1")
    with patch("vllm_torchtpu.envs.VLLM_TPU_EVICT_SEED_LOADED_HITS", True):
        sched._seed_loaded_hbm_eviction_hits(req)  # type: ignore[arg-type]
    assert q.hits[3] == 1
    assert q.hits[4] == 2


def test_remote_ttl_cache_dedups_global_rpcs_and_invalidates_on_failure() -> None:
    """Positive-only remote_lookup_ttl_ms avoids repeat global RPCs,
    preserves local-DRAM precedence, never negative-caches misses, and
    invalidates immediately on unloadable / read_remote failure."""
    store = _Wave4aFakeStore(cap=8)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=8,
        offload_logical_blocks_capacity=8,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-ttl",
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        remote_lookup_ttl_ms=500.0,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    k0, k1 = _group_key(1, 0), _group_key(2, 0)
    sh0, sh1 = sub_hashes(k0, 1)[0], sub_hashes(k1, 1)[0]
    store.global_entries[sh0] = FakeRaidenBlockId(
        raiden_id="peer-d",
        host_block_id=0,
        device_block_id=-1,
        status=FakeBlockStatus.REMOTE,
    )
    # First probe populates TTL cache for k0 (1 global RPC).
    assert mgr.count_resident_prefix_tiers([k0]) == [True]
    assert store.global_lookup_calls == 1
    # Second probe for [k0] hits TTL cache -> 0 additional global RPCs!
    assert mgr.count_resident_prefix_tiers([k0]) == [True]
    assert store.global_lookup_calls == 1
    # Prefetch for [k0] also hits TTL cache -> 0 additional global RPCs!
    mgr.prefetch_lookup_prefix([k0])
    assert store.global_lookup_calls == 1
    mgr.clear_lookup_cache()

    # Negative misses are NOT cached: newly published k1 is found immediately.
    assert mgr.count_resident_prefix_tiers([k0, k1]) == [True]
    store.global_entries[sh1] = FakeRaidenBlockId(
        raiden_id="peer-d",
        host_block_id=1,
        device_block_id=-1,
        status=FakeBlockStatus.REMOTE,
    )
    assert mgr.count_resident_prefix_tiers([k0, k1]) == [True, True]

    # Recording k0 unloadable immediately invalidates its TTL cache entry.
    mgr.on_new_request(_ctx("r-inv"))
    mgr._record_unloadable("r-inv", [k0], {k0})
    assert sh0 not in mgr._remote_ttl_cache
    mgr.on_request_finished(_ctx("r-inv"))


def test_wb_full_window_caps_prefetch_to_first_key_without_deferring_misses() -> None:
    """When _wb_step_load_blocks >= window_blocks, prefetch probes only
    keys[:1] (avoiding full global RPCs) while 0-hit requests still proceed."""
    policy = WriteBackPolicy(window_blocks=4, granularity="block", defer_loads=True)
    store = _Wave4aFakeStore(cap=16)
    mgr = make_manager(
        store,
        num_blocks=16,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    sched, _ = _wb_scheduler(policy=policy, num_blocks=16, manager=mgr)
    sched._wb_step_load_blocks = 4  # window already full!
    assert sched._wb_load_window_full() is True

    prefetch_args: list[list[OffloadKey]] = []
    orig_prefetch = mgr.prefetch_lookup_prefix

    def spy_prefetch(keys):
        prefetch_args.append(list(keys))
        return orig_prefetch(keys)

    mgr.prefetch_lookup_prefix = spy_prefetch  # type: ignore[method-assign]
    req = SimpleNamespace(
        request_id="r-cap",
        block_hashes=[b"w_%04d" % i for i in range(10)],
        num_tokens=10 * 16,
        num_prompt_tokens=10 * 16,
        skip_reading_prefix_cache=False,
        kv_transfer_params=None,
    )
    with patch.object(
        TPURaidenOffloadingScheduler.__mro__[1],
        "get_num_new_matched_tokens",
        return_value=(0, False),
    ):
        res = sched.get_num_new_matched_tokens(req, 0)
    # 0-hit cold request is NOT deferred, and prefetch probed only keys[:1]!
    assert res == (0, False)
    assert len(prefetch_args) == 1
    assert len(prefetch_args[0]) == 1
