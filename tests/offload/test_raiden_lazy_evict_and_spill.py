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
"""Unit tests for Raiden lazy-exclusive restore, SaveRemote peer spillover,
tail-first LRU ordering, arrival-time local touch, HBM hit seeding, and
scoring-only remote TTL memoization."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    make_offload_key,
)

from tests.offload.test_raiden_exclusive import _EvictableFakeStore
from tests.offload.test_raiden_store_offload import (
    FAKE_STORE_TYPES,
    FakeBlockStatus,
    FakeKVCacheStore,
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
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPUConnector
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


class _ExtendedEvictableFakeStore(_EvictableFakeStore):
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
    store: _ExtendedEvictableFakeStore,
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
    store: _ExtendedEvictableFakeStore,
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
    store = _ExtendedEvictableFakeStore(cap=cap)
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
    # JIT lazy_evict evicts k1 before insert() so k0 and k2 survive untouched.
    k3, k4 = _group_key(4, 0), _group_key(5, 0)
    _store_keys(mgr, store, 3, [k3, k4], [4, 5])
    assert len(store.evict_calls) == 1
    assert store.evict_calls[0] == sub_hashes(k1, 1)
    assert mgr.is_erased(k1)
    assert mgr.lookup(k0, _ctx("chk")) == LookupResult.HIT
    assert mgr.lookup(k2, _ctx("chk")) == LookupResult.HIT


def test_lazy_evict_respects_grace_period_and_evicts_after_expiry() -> None:
    cap = 2
    store = _ExtendedEvictableFakeStore(cap=cap)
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

    # Post-grace control: once k0 ages past grace_s, the next insert JIT-evicts k0.
    _load_and_schedule(mgr, store, 4, "req-g2", [k0])
    assert k0 in mgr._lazy_evict_pool
    mgr._lazy_evict_pool[k0] -= 20.0
    k3 = _group_key(13, 0)
    _store_keys(mgr, store, 5, [k3], [13])
    assert store.evict_calls == [sub_hashes(k0, 1)]


def test_lazy_evict_counts_inflight_store_admissions_without_slru() -> None:
    """Non-SLRU `_lazy_evict_before_insert` must count in-flight STORE keys
    (excluding LOAD admissions and using logical key counts) in `live_est`;
    otherwise earlier evictions push `stored - evicted` below capacity while
    stores are still in flight and suppress JIT duplicate eviction."""
    cap = 4
    store = _ExtendedEvictableFakeStore(cap=cap)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=cap,
        offload_logical_blocks_capacity=cap,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-lazy-inflight",
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    assert mgr._slru is None
    assert mgr.enable_exclusive_restore("lazy_evict", lazy_evict_grace_s=0.0) == (
        "lazy_evict"
    )

    # 1. Fill DRAM to capacity with [k0, k1, k2, k3] and mark [k0, k1] lazy.
    k0, k1, k2, k3 = (_group_key(i, 0) for i in range(1, 5))
    _store_keys(mgr, store, 1, [k0, k1, k2, k3], [1, 2, 3, 4])
    _load_and_schedule(mgr, store, 2, "req-1", [k0, k1])
    assert list(mgr._lazy_evict_pool.keys()) == [k1, k0]

    # 2. Submit Batch 1 ([k4, k5]) WITHOUT completing its async save DMA.
    # JIT lazy-evicts [k1, k0] synchronously (evicted_key_count -> 2 while
    # stored_key_count stays 4 until DMA completes).
    k4, k5 = _group_key(5, 0), _group_key(6, 0)
    out_b1 = mgr.prepare_store([k4, k5], _ctx("store-b1"))
    assert out_b1 is not None and out_b1.keys_to_store == [k4, k5]
    mgr.submit_store_job(3, [k4, k5], [5, 6])
    assert len(store.evict_calls) == 1
    assert store.evict_calls[0] == sub_hashes(k1, 1) + sub_hashes(k0, 1)
    assert mgr._stored_key_count == 4
    assert mgr._evicted_key_count == 2

    # 3. While Batch 1 is still in-flight, mark [k2, k3] lazy and submit
    # Batch 2 ([k6, k7]). live_est = 4 + 2(inflight) - 2 = 4 -> deficit = 2.
    _load_and_schedule(mgr, store, 4, "req-2", [k2, k3])
    assert list(mgr._lazy_evict_pool.keys()) == [k3, k2]

    k6, k7 = _group_key(7, 0), _group_key(8, 0)
    out_b2 = mgr.prepare_store([k6, k7], _ctx("store-b2"))
    assert out_b2 is not None and out_b2.keys_to_store == [k6, k7]
    mgr.submit_store_job(5, [k6, k7], [7, 8])
    assert len(store.evict_calls) == 2
    assert store.evict_calls[1] == sub_hashes(k3, 1) + sub_hashes(k2, 1)
    assert mgr.is_erased(k3) and mgr.is_erased(k2)

    # 4. Complete both in-flight saves: live admissions clear cleanly.
    store.complete_save(mgr._expand_keys([k4, k5, k6, k7]))
    finished = mgr.poll_finished_jobs()
    assert len(finished) == 2 and all(f.success for f in finished)
    assert not mgr._admissions

    # 5. Control (factor=2, cap=5): 2 completed + 2 in-flight STORE + 1
    # in-flight LOAD + 1 new key. Counting only STORE logical keys gives
    # live_est=4 (4 + 1 <= 5 -> 0 evictions); counting LOAD admissions (5+1>5)
    # or sub-hashes (2+4+1>5) would wrongly evict h0.
    store_hr = _ExtendedEvictableFakeStore(cap=10)
    mgr_hr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=10,
        offload_logical_blocks_capacity=5,
        device_block_size_factor=2,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-lazy-headroom",
        store=store_hr,
        store_types=_SUBSET_STORE_TYPES,
    )
    mgr_hr.enable_exclusive_restore("lazy_evict", lazy_evict_grace_s=0.0)
    h0, h1, h2, h3, h4 = (_group_key(100 + i, 0) for i in range(5))
    _store_keys(mgr_hr, store_hr, 1, [h0, h1], [1, 2])
    _load_and_schedule(mgr_hr, store_hr, 2, "req-hr", [h0])
    # Keep a LOAD admission of h1 in flight (must NOT be counted as STORE).
    load_ctx = _ctx("load-hr")
    spec = mgr_hr.prepare_load([h1], load_ctx)
    assert spec.pinned
    mgr_hr.submit_load_job(
        3, [h1], [20], "load-hr", pinned=True, host_block_ids=spec.host_block_ids
    )
    assert mgr_hr.prepare_store([h2, h3], _ctx("store-hr1")) is not None
    mgr_hr.submit_store_job(4, [h2, h3], [3, 4])
    assert mgr_hr.prepare_store([h4], _ctx("store-hr2")) is not None
    mgr_hr.submit_store_job(5, [h4], [5])
    assert store_hr.evict_calls == []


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


@pytest.mark.parametrize(
    ("env_mode", "expected_victim", "expected_restore"),
    [
        ("lazy_evict", True, "lazy_evict"),
        ("load_lazy_evict", False, "lazy_evict"),
        ("LOAD_LAZY_EVICT", False, "lazy_evict"),
    ],
)
def test_tpu_raiden_wb_exclusive_env_accepts_lazy_evict_modes(
    monkeypatch: pytest.MonkeyPatch,
    env_mode: str,
    expected_victim: bool,
    expected_restore: str,
) -> None:
    """TPU_RAIDEN_WB_EXCLUSIVE allowlist in envs.py must accept lazy_evict and
    load_lazy_evict end-to-end into WriteBackPolicy.from_extra_config."""
    from vllm_torchtpu import envs as tpu_envs

    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", env_mode)
    assert tpu_envs.TPU_RAIDEN_WB_EXCLUSIVE.lower() == env_mode.lower()
    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "window_blocks": 16,
            }
        }
    )
    assert policy is not None
    assert policy.victim is expected_victim
    assert policy.exclusive_restore == expected_restore
    assert policy.late_store is True
    assert policy.late_store_all_fresh is True
    assert policy.hold_all_chunks is True


def test_tpu_raiden_wb_exclusive_env_rejects_unknown_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_torchtpu import envs as tpu_envs

    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "unknown_lazy_mode")
    with pytest.raises(ValueError, match="TPU_RAIDEN_WB_EXCLUSIVE"):
        _ = tpu_envs.TPU_RAIDEN_WB_EXCLUSIVE


@pytest.mark.parametrize(
    "extra_config",
    [
        {"exclusive_restore": "lazy_evict"},
        {"store_policy": "write_through", "exclusive_restore": "lazy_evict"},
        {"store_policy": "write_through", "exclusive_restore": "evict"},
        {"exclusive_restore": "lazy-evict"},
        {"exclusive_restore": 123},
        {
            "store_policy": {"mode": "write_back", "granularity": "block"},
            "exclusive_restore": "lazy_evict",
        },
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive_restore": "bogus",
            }
        },
    ],
)
def test_write_through_and_invalid_exclusive_restore_fail_fast(
    extra_config: dict,
) -> None:
    """Write-through + exclusive_restore='lazy_evict' and any unknown/top-level
    exclusive_restore values must fail fast with ValueError."""
    with pytest.raises(ValueError):
        WriteBackPolicy.from_extra_config(extra_config)


def test_spill_to_peer_fails_fast_without_prerequisites() -> None:
    """spill_to_peer=True must fail fast without global registry, SLRU, or
    evict() support instead of silently no-opping."""
    evict_store = _ExtendedEvictableFakeStore(cap=4)
    # Missing global_registry_address.
    with pytest.raises(ValueError, match="global_registry_address"):
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=4,
            offload_logical_blocks_capacity=4,
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=27800,
            raiden_job_name="spill-no-global",
            slru_probation_frac=0.5,
            spill_to_peer=True,
            store=evict_store,
            store_types=_SUBSET_STORE_TYPES,
        )
    # Missing SLRU.
    with pytest.raises(ValueError, match="SLRU"):
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=4,
            offload_logical_blocks_capacity=4,
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=27800,
            raiden_job_name="spill-no-slru",
            global_registry_address="10.0.0.1:28500",
            store_server_ip="10.0.0.1",
            slru_probation_frac=None,
            spill_to_peer=True,
            store=evict_store,
            store_types=_SUBSET_STORE_TYPES,
        )
    # Non-evictable store (base FakeKVCacheStore without evict()).
    plain_store = FakeKVCacheStore()
    with pytest.raises(ValueError, match="evict"):
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=4,
            offload_logical_blocks_capacity=4,
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=27800,
            raiden_job_name="spill-no-evict",
            global_registry_address="10.0.0.1:28500",
            store_server_ip="10.0.0.1",
            slru_probation_frac=0.5,
            spill_to_peer=True,
            store=plain_store,
            store_types=FAKE_STORE_TYPES,
        )


def test_saveremote_spill_demoted_only_and_poll_eviction_semantics() -> None:
    """SaveRemote auto-discovers peer from REMOTE lookup, spills ONLY
    SLRU-demoted multi-turn keys above watermark, evicts on done/existing
    (without marking erased), and does NOT evict on unregistered/failed."""
    cap = 4
    store = _ExtendedEvictableFakeStore(cap=cap)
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
    # probation with `_demoted = {k0}`.
    mgr.prepare_store([k0], _ctx("p0"))
    mgr.prepare_store([k1], _ctx("p1"))
    mgr.prepare_store([k2], _ctx("p2"))
    assert mgr._slru.is_demoted(k0)
    assert mgr._slru.is_protected(k1) and mgr._slru.is_protected(k2)

    # Next poll triggers SaveRemote for ONLY k0 (not protected k1/k2).
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 1
    assert store.remote_save_calls[0] == (sub_hashes(k0, 1), peer_id)

    # Case A1: unregistered must NOT evict locally, and sets backoff + neg TTL.
    store.finish_remote_save(unregistered=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert store.evict_calls == []
    assert sub_hashes(k0, 1)[0] in store.entries
    assert mgr._spill_backoff_until > 0.0
    assert k0 in mgr._spill_unreg_until
    assert len(store.remote_save_calls) == 1

    # Case A2: existing AND unregistered together must NOT evict locally
    # (unregistered overrides existing because peers cannot discover the block).
    mgr._spill_backoff_until = 0.0
    mgr._spill_unreg_until.clear()
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 2
    store.finish_remote_save(existing=sub_hashes(k0, 1), unregistered=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert store.evict_calls == []
    assert sub_hashes(k0, 1)[0] in store.entries

    # Re-trigger spill for k0 and resolve as `existing` (subset of failed in C++):
    # MUST evict locally WITHOUT marking `_erased_keys`.
    mgr._spill_backoff_until = 0.0
    mgr._spill_unreg_until.clear()
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 3
    store.finish_remote_save(existing=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert len(store.evict_calls) == 1
    assert store.evict_calls[0] == sub_hashes(k0, 1)
    assert sub_hashes(k0, 1)[0] not in store.entries
    assert not mgr.is_erased(k0)
    assert not mgr._slru.contains(k0)


def test_saveremote_unregistered_sets_backoff_and_negative_ttl() -> None:
    """A persistent `unregistered` verdict must trigger spill backoff AND place
    the key under per-key negative TTL so subsequent polls do not storm
    SaveRemote every step."""
    cap = 4
    store = _ExtendedEvictableFakeStore(cap=cap)
    peer_id = "decode-peer-0"
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=cap,
        offload_logical_blocks_capacity=cap,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="spill-unreg-storm",
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        slru_probation_frac=0.50,
        spill_to_peer=True,
        spill_high_watermark=0.75,
        spill_batch_size=4,
        spill_max_inflight=8,
        spill_demoted_only=True,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    mgr._spill_peer_raiden_id = peer_id
    k0, k1, k2 = _group_key(1, 0), _group_key(2, 0), _group_key(3, 0)
    _store_keys(mgr, store, 1, [k0, k1, k2], [1, 2, 3])
    mgr.prepare_store([k0], _ctx("p0"))
    mgr.prepare_store([k1], _ctx("p1"))
    mgr.prepare_store([k2], _ctx("p2"))

    # Trigger initial SaveRemote for k0, then fail it as `unregistered`.
    mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 1
    store.finish_remote_save(unregistered=sub_hashes(k0, 1))
    mgr.poll_finished_jobs()
    assert mgr._spill_backoff_until > 0.0
    assert k0 in mgr._spill_unreg_until
    assert len(store.remote_save_calls) == 1

    # Repeated polls during backoff issue zero additional SaveRemote calls.
    for _ in range(3):
        mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 1

    # Even once global backoff expires, per-key negative TTL keeps k0 excluded.
    mgr._spill_backoff_until = 0.0
    for _ in range(3):
        mgr.poll_finished_jobs()
    assert len(store.remote_save_calls) == 1

    # Once k0's negative TTL expires, it is lazily pruned and retried.
    mgr._spill_unreg_until[k0] = 0.0
    mgr.poll_finished_jobs()
    assert k0 not in mgr._spill_unreg_until
    assert len(store.remote_save_calls) == 2


def test_saveremote_inflight_pin_excluded_from_slru_rescue() -> None:
    """An in-flight SaveRemote tail key is pinned in C++ and un-evictable;
    _slru_rescue_before_insert must exclude _spill_inflight_keys so protected
    keys behind it are rescued and survive insertion."""
    cap = 4
    store = _ExtendedEvictableFakeStore(cap=cap)
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=cap,
        offload_logical_blocks_capacity=cap,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="spill-slru-pin",
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        slru_probation_frac=0.50,  # protected_cap = 2
        spill_to_peer=True,
        spill_high_watermark=0.75,
        spill_batch_size=1,
        spill_max_inflight=4,
        spill_demoted_only=True,
        store=store,
        store_types=_SUBSET_STORE_TYPES,
    )
    mgr._spill_peer_raiden_id = "decode-peer-0"
    k0, k1, k2, k3, k4 = (_group_key(i, 0) for i in range(1, 6))
    _store_keys(mgr, store, 1, [k0, k1, k2], [1, 2, 3])
    # Promote k0, k1, k2 -> k0 demoted (oldest), k1 & k2 protected.
    mgr.prepare_store([k0], _ctx("p0"))
    mgr.prepare_store([k1], _ctx("p1"))
    mgr.prepare_store([k2], _ctx("p2"))
    # Fill capacity with probation key k3 -> LRU is [k0, k1, k2, k3].
    _store_keys(mgr, store, 2, [k3], [4])
    assert list(mgr._slru._lru.keys()) == [k0, k1, k2, k3]

    # Trigger SaveRemote from poll_finished_jobs -> k0 is pinned in-flight!
    mgr.poll_finished_jobs()
    assert k0 in mgr._spill_inflight_keys
    assert store.entries[sub_hashes(k0, 1)[0]].pin_count == 1

    # Insert k4 while k0's SaveRemote is still in flight: SLRU rescue must
    # ignore pinned k0, rescue protected k1 and k2, and evict probation k3.
    _store_keys(mgr, store, 3, [k4], [5])
    assert sub_hashes(k1, 1)[0] in store.entries
    assert sub_hashes(k2, 1)[0] in store.entries
    assert sub_hashes(k3, 1)[0] not in store.entries
    assert sub_hashes(k4, 1)[0] in store.entries


def test_tail_first_store_order_keeps_prefix_head_newest_mru() -> None:
    """tail_first_store_order keeps prefix head #0 newest in C++ LRU
    and SLRU _lru without falsely promoting to protected."""
    store = _ExtendedEvictableFakeStore(cap=8)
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
    # prefix head keys[0] is newest MRU in BOTH C++ LRU and SLRU shadow.
    expected_hashes = [sub_hashes(k, 1)[0] for k in reversed(keys)]
    assert list(store.lru.keys()) == expected_hashes
    assert list(mgr._slru._lru.keys()) == list(reversed(keys))
    assert mgr.slru_stats().protected == 0
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_arrival_touch_refreshes_local_dram_across_holes_and_draft_sidecar() -> None:
    """Arrival touch calls ArrivalLocalToucher even on HBM miss
    (matched_tokens == 0), refreshes local DRAM tail-first across remote holes
    with 0 global RPCs (skipping lazy_evict duplicates), and touches sidecar."""
    store = _ExtendedEvictableFakeStore(cap=10)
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
    # Store k1, k2, k3, mark k3 as a lazy_evict duplicate, THEN store k4
    # (k_cold) so k3 is strictly OLDER than k4 before arrival touch.
    hashes = [b"arr_%04d" % i for i in range(5)]
    keys = [make_offload_key(h, 0) for h in hashes]
    _store_keys(mgr, store, 1, [keys[1], keys[2], keys[3]], [1, 2, 3])
    _load_and_schedule(mgr, store, 2, "req-dup", [keys[3]])
    assert keys[3] in mgr._lazy_evict_pool
    _store_keys(mgr, store, 3, [keys[4]], [4])

    h1, h2, h3, h4 = (sub_hashes(keys[i], 1)[0] for i in (1, 2, 3, 4))
    assert list(store.lru.keys()).index(h3) < list(store.lru.keys()).index(h4)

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
        ),
        sync_load_budget_bytes=0,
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
    assert store.global_lookup_calls == global_before
    # k3 MUST stay strictly older than k4 (lazy duplicate was skipped), while
    # k2 and k1 moved past k4 in tail-first order (k1 newest MRU).
    lru_order = list(store.lru.keys())
    assert lru_order.index(h3) < lru_order.index(h4)
    assert lru_order.index(h4) < lru_order.index(h2)
    assert lru_order.index(h2) < lru_order.index(h1)
    # Sidecar tail key k2 was moved ahead of k4.
    assert list(sidecar._ready_slots.keys()) == [keys[4], keys[2]]
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_seed_loaded_hbm_eviction_hits_promotes_remote_blocks() -> None:
    """VLLM_TPU_EVICT_SEED_LOADED_HITS seeds +1 for local DRAM loads and
    max(protect_hits, 2) for remote peer loads, and skips abandoned loads."""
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

    # Verify update_state_after_alloc seeds after _prepare_draft_sidecar_load
    # succeeds, and does NOT seed when _prepare_draft_sidecar_load abandons it.
    k_loc, k_rem = _group_key(1, 0), _group_key(2, 0)
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched._block_pool = SimpleNamespace(free_block_queue=q)
    sched._draft_prefix_guard = None
    sched._draft_sidecar_dir = None
    sched._req_status = {"r1": SimpleNamespace(transfer_jobs={42})}
    src_spec = RaidenLoadStoreSpec(
        [k_loc, k_rem],
        pinned=True,
        remote_slices={k_rem: {b"sub": object()}},
    )
    sched._current_batch_load_jobs = {
        42: SimpleNamespace(
            src_spec=src_spec,
            dst_spec=GPULoadStoreSpec(
                block_ids=np.array([3, 4], dtype=np.int64),
                group_sizes=[2],
                block_indices=[0],
            ),
        )
    }
    req = SimpleNamespace(request_id="r1")

    def _abandon_load(_req):
        src_spec.pinned = False

    with (
        patch("vllm_torchtpu.envs.VLLM_TPU_EVICT_SEED_LOADED_HITS", True),
        patch.object(
            TPURaidenOffloadingScheduler.__mro__[1],
            "update_state_after_alloc",
            return_value=None,
        ),
        patch.object(sched, "_align_load_blocks_to_host_order"),
        patch.object(sched, "_prepare_draft_sidecar_load", side_effect=_abandon_load),
    ):
        sched.update_state_after_alloc(
            req,  # type: ignore[arg-type]
            SimpleNamespace(blocks=[]),  # type: ignore[arg-type]
            2048,
        )
    # Abandoned sidecar load must NOT seed hits.
    assert q.hits[3] == 0
    assert q.hits[4] == 0

    src_spec.pinned = True
    with (
        patch("vllm_torchtpu.envs.VLLM_TPU_EVICT_SEED_LOADED_HITS", True),
        patch.object(
            TPURaidenOffloadingScheduler.__mro__[1],
            "update_state_after_alloc",
            return_value=None,
        ),
        patch.object(sched, "_align_load_blocks_to_host_order"),
        patch.object(sched, "_prepare_draft_sidecar_load"),
    ):
        sched.update_state_after_alloc(
            req,  # type: ignore[arg-type]
            SimpleNamespace(blocks=[]),  # type: ignore[arg-type]
            2048,
        )
    assert q.hits[3] == 1
    assert q.hits[4] == 2


def test_remote_ttl_cache_scoring_only_never_feeds_prefetch_or_prepare_load() -> None:
    """Positive-only remote_lookup_ttl_ms dedups admission scoring RPCs
    (count_resident_prefix_tiers) but NEVER injects TTL slices into
    prefetch_lookup_prefix's cache, so prepare_load/read_remote always uses
    fresh registry-validated slices."""
    store = _ExtendedEvictableFakeStore(cap=8)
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
    # First scoring probe populates TTL cache for k0 (1 global RPC).
    assert mgr.count_resident_prefix_tiers([k0]) == [True]
    assert store.global_lookup_calls == 1
    # Second scoring probe hits TTL cache -> 0 additional global RPCs.
    assert mgr.count_resident_prefix_tiers([k0]) == [True]
    assert store.global_lookup_calls == 1

    # Peer moves k0 to host_block_id=42 (simulating eviction + slot reuse):
    # prefetch_lookup_prefix MUST NOT reuse stale host_block_id=0 from TTL.
    store.global_entries[sh0] = FakeRaidenBlockId(
        raiden_id="peer-d",
        host_block_id=42,
        device_block_id=-1,
        status=FakeBlockStatus.REMOTE,
    )
    ctx_live = _ctx("req-live")
    mgr.on_new_request(ctx_live)
    mgr.prefetch_lookup_prefix([k0])
    assert store.global_lookup_calls == 2
    assert mgr.lookup(k0, ctx_live) == LookupResult.HIT
    spec = mgr.prepare_load([k0], ctx_live)
    assert spec.pinned
    assert spec.remote_slices is not None
    assert spec.remote_slices[k0][sh0].host_block_id == 42
    mgr.clear_lookup_cache()
    mgr.on_schedule_end(SimpleNamespace())  # type: ignore[arg-type]
    mgr.on_request_finished(ctx_live)

    # Peer evicts k0 completely while k0 is still warm in TTL cache:
    # prefetch_lookup_prefix + lookup MUST report MISS (never stale HIT) and
    # invalidate the stale TTL entry.
    del store.global_entries[sh0]
    ctx_miss = _ctx("req-miss")
    mgr.on_new_request(ctx_miss)
    mgr.prefetch_lookup_prefix([k0])
    assert store.global_lookup_calls == 3
    assert mgr.lookup(k0, ctx_miss) == LookupResult.MISS
    assert sh0 not in mgr._remote_ttl_cache
    mgr.clear_lookup_cache()
    mgr.on_request_finished(ctx_miss)

    # Negative misses are NOT cached: newly published k1 is found immediately.
    store.global_entries[sh0] = FakeRaidenBlockId(
        raiden_id="peer-d",
        host_block_id=10,
        device_block_id=-1,
        status=FakeBlockStatus.REMOTE,
    )
    assert mgr.count_resident_prefix_tiers([k0, k1]) == [True]
    store.global_entries[sh1] = FakeRaidenBlockId(
        raiden_id="peer-d",
        host_block_id=11,
        device_block_id=-1,
        status=FakeBlockStatus.REMOTE,
    )
    assert mgr.count_resident_prefix_tiers([k0, k1]) == [True, True]

    # Recording k0 unloadable immediately invalidates its TTL cache entry.
    mgr.on_new_request(_ctx("r-inv"))
    mgr._record_unloadable("r-inv", [k0], {k0})
    assert sh0 not in mgr._remote_ttl_cache
    mgr.on_request_finished(_ctx("r-inv"))


def test_wb_full_window_full_prefetch_avoids_per_key_rpc_multiplication() -> None:
    """When _wb_step_load_blocks >= window_blocks, full-prefix prefetch resolves
    a 10-key remote-resident prefix in 1 global RPC (not 10 per-key RPCs) and
    defers the hit, while a 0-hit cold request proceeds immediately."""
    policy = WriteBackPolicy(window_blocks=4, granularity="block", defer_loads=True)
    store = _ExtendedEvictableFakeStore(cap=16)
    mgr = make_manager(
        store,
        num_blocks=16,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )

    # Build a real scheduler wired to upstream OffloadingConnectorScheduler's
    # _maximal_prefix_lookup loop (no mocking of super().get_num_new_matched_tokens).
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(
        num_workers=1,
        blocks_per_chunk=1,
        tokens_per_hash=16,
        offload_prompt_only=False,
        supports_partial_tail=False,
        alignment_tokens=None,
        retention_interval=None,
        dcp_world_size=1,
        sync_load_budget_bytes=0,
        kv_bytes_per_token=1,
        kv_group_configs=(
            SimpleNamespace(
                group_idx=0,
                tokens_per_block=16,
                tokens_per_chunk=16,
                hashes_per_chunk=1,
                is_eagle_group=False,
                requires_cow_source=False,
                sliding_window_size_in_chunks=None,
                load_window_size_in_chunks=lambda *_a, **_kw: None,
                kv_cache_spec=SimpleNamespace(prefix_cacheable=True),
                manager_cls=SimpleNamespace(reachable_block_mask=lambda **_kw: None),
                kv_event_group_spec=None,
            ),
        ),
    )
    sched.manager = mgr
    sched._raiden_manager = mgr
    sched._connector_stats = MagicMock()
    sched._full_attention_groups = (0,)
    sched._sliding_window_groups = ()
    sched._lookup_groups = (0,)
    sched._mamba_align_size = None
    sched._partial_tail_block_size = 0
    sched._eagle_proof_margins = {}
    sched._max_eagle_proof_margin = 0
    sched._cow_source_groups = frozenset()
    sched._req_status = {}
    sched._current_batch_sync_loads = set()
    sched._current_batch_sync_load_bytes = 0
    sched._chunks_being_loaded = set()
    sched._events_tracker = MagicMock()
    sched._step_region = None
    sched._write_back = policy
    sched._wb_step_load_blocks = 4  # window already full
    sched.wb_counters = Counter()
    sched._offload_stats = False
    sched._loss_trace = False
    sched._exclusive_restore_active = False
    sched._draft_sidecar_dir = None
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    sched.attach_block_pool(pool)

    # Seed 10 remote-resident prefix keys on peer.
    remote_hashes = [b"rem_%04d" % i for i in range(10)]
    for i, bh in enumerate(remote_hashes):
        key = make_offload_key(bh, 0)
        sh = sub_hashes(key, 1)[0]
        store.global_entries[sh] = FakeRaidenBlockId(
            raiden_id="peer-d",
            host_block_id=i,
            device_block_id=-1,
            status=FakeBlockStatus.REMOTE,
        )

    req_remote = SimpleNamespace(
        request_id="r-remote",
        block_hashes=remote_hashes,
        num_tokens=10 * 16 + 1,
        num_prompt_tokens=10 * 16 + 1,
        skip_reading_prefix_cache=False,
        kv_transfer_params=None,
        kv_hints=None,
    )
    sched.on_new_request(req_remote)  # type: ignore[arg-type]
    res = sched.get_num_new_matched_tokens(req_remote, 0)  # type: ignore[arg-type]
    assert res == (None, False)
    assert store.global_lookup_calls == 1

    # Cold 0-hit prompt still proceeds immediately (1 global RPC).
    req_cold = SimpleNamespace(
        request_id="r-cold",
        block_hashes=[b"cld_%04d" % i for i in range(10)],
        num_tokens=10 * 16 + 1,
        num_prompt_tokens=10 * 16 + 1,
        skip_reading_prefix_cache=False,
        kv_transfer_params=None,
        kv_hints=None,
    )
    sched.on_new_request(req_cold)  # type: ignore[arg-type]
    res_cold = sched.get_num_new_matched_tokens(req_cold, 0)  # type: ignore[arg-type]
    assert res_cold == (0, False)
    assert store.global_lookup_calls == 2


def test_external_loads_are_async_respects_sync_budget_and_inline_load() -> None:
    """external_loads_are_async must return False when sync_load_budget_bytes > 0
    or when TPUMultiConnector wraps a TPUConnector under Raiden inline load."""
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(sync_load_budget_bytes=0)
    conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    conn.connector_scheduler = sched
    assert conn.external_loads_are_async is True

    sched.config = SimpleNamespace(sync_load_budget_bytes=1024)
    assert conn.external_loads_are_async is False

    # Older vLLM SchedulerOffloadConfig predates sync_load_budget_bytes.
    sched.config = SimpleNamespace()
    assert conn.external_loads_are_async is True

    conn.connector_scheduler = None
    assert conn.external_loads_are_async is False

    # TPUMultiConnector with TPUConnector child under inline load.
    sched.config = SimpleNamespace(sync_load_budget_bytes=0)
    conn.connector_scheduler = sched
    pd_conn = TPUConnector.__new__(TPUConnector)
    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [pd_conn, conn]
    with patch(
        "vllm_torchtpu.distributed.utils.get_raiden_inline_load", return_value=True
    ):
        assert multi.external_loads_are_async is False
    with patch(
        "vllm_torchtpu.distributed.utils.get_raiden_inline_load", return_value=False
    ):
        assert multi.external_loads_are_async is True
