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
"""Unit tests for exclusive HBM<->DRAM write-back KV offloading.

Covers:
- WriteBackPolicy victim / window_blocks=0 / late_store_all_fresh /
  exclusive_restore / exclusive / TPU_RAIDEN_WB_EXCLUSIVE parsing & validation.
- Pure victim store + late_store_all_fresh (including unlisted async-load
  destination blocks) on both unstaged and staged (`staging_blocks > 0`) paths.
- Soft-exclusive load demote (`KVCacheStore.demote`) and hard-exclusive load
  evict (`KVCacheStore.evict`): deferred until scheduled, prefix-ordered across
  multi-part staged loads, pinned-entry safety, abort/preempt/load-failure
  rollback, 0-DMA rescue on HBM eviction, finish/flush refresh suppression,
  no eviction-callback deadlock, and PrefixAwareScheduler + TPUMultiConnector
  external-warmth invalidation.
"""

from __future__ import annotations

import collections
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadKey,
    ReqContext,
    make_offload_key,
)

from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group
from tests.offload.test_raiden_store_offload import (
    FAKE_STORE_TYPES,
    FakeBlockStatus,
    FakeKVCacheStore,
)
from vllm_torchtpu.core.external_prefix_probe import ExternalErasureTracker
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
    TPUMultiConnector,
)
from vllm_torchtpu.offload.raiden_connector import (
    TPURaidenOffloadingConnector,
    WriteBackPolicy,
)
from vllm_torchtpu.offload.raiden_staging import StagedTransferScheduler
from vllm_torchtpu.offload.raiden_store import (
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
)


def _okey(n: int, group_idx: int = 0) -> OffloadKey:
    return make_offload_key(b"blk_%04d" % n, group_idx)


def _ctx(req_id: str) -> ReqContext:
    return ReqContext(req_id=req_id)


class _LruFakeStore(FakeKVCacheStore):
    """FakeKVCacheStore with bounded LRU order tracking for demote/evict tests."""

    def __init__(self, cap: int = 16):
        super().__init__()
        self.cap = cap
        # OrderedDict: oldest (LRU eviction head) first, MRU last.
        self.lru: collections.OrderedDict[bytes, None] = collections.OrderedDict()

    def _touch_mru(self, h: bytes) -> None:
        self.lru[h] = None
        self.lru.move_to_end(h, last=True)

    def _evict_lru_if_needed(self, incoming: int) -> bool:
        evicted: list[bytes] = []
        while len(self.entries) + incoming > self.cap:
            victim = next(
                (
                    h
                    for h in list(self.lru)
                    if h in self.entries and self.entries[h].pin_count == 0
                ),
                None,
            )
            if victim is None:
                return False
            self.lru.pop(victim, None)
            self.entries.pop(victim, None)
            evicted.append(victim)
        if evicted and self.eviction_callback is not None:
            self.eviction_callback(evicted)
        return True

    def insert(self, block_hashes, slices, on_host):
        new_count = sum(1 for h in block_hashes if h not in self.entries)
        if not self._evict_lru_if_needed(new_count):
            return False
        ok = super().insert(block_hashes, slices, on_host)
        if ok:
            for h in block_hashes:
                self._touch_mru(h)
        return ok

    def release(self, block_hashes):
        super().release(block_hashes)
        for h in block_hashes:
            if h in self.entries:
                self._touch_mru(h)

    def complete_load(self, block_hashes, success=True):
        super().complete_load(block_hashes, success=success)
        if success:
            for h in block_hashes:
                if h in self.entries:
                    self._touch_mru(h)

    def complete_save(self, block_hashes, success=True):
        super().complete_save(block_hashes, success=success)
        if success:
            for h in block_hashes:
                if h in self.entries:
                    self._touch_mru(h)


class _DemotableFakeStore(_LruFakeStore):
    """FakeKVCacheStore implementing KVCacheStore.demote()."""

    def __init__(self, cap: int = 16):
        super().__init__(cap=cap)
        self.demote_calls: list[list[bytes]] = []
        self.fail_demote = False

    def demote(self, block_hashes) -> int:
        hashes = list(block_hashes)
        self.demote_calls.append(hashes)
        if self.fail_demote:
            raise RuntimeError("boom demote")
        moved = 0
        # Docstring: "in the order given (the last one is evicted first)".
        # Moving each hash to the LRU front (last=False) in forward order
        # leaves the last hash at the very front (evicted first).
        for h in hashes:
            entry = self.entries.get(h)
            if (
                entry is not None
                and entry.pin_count == 0
                and entry.status in (FakeBlockStatus.HOST, FakeBlockStatus.HOST_AND_HBM)
                and not entry.is_candidate
            ):
                self.lru[h] = None
                self.lru.move_to_end(h, last=False)
                moved += 1
        return moved


class _EvictableFakeStore(_LruFakeStore):
    """FakeKVCacheStore implementing KVCacheStore.evict()."""

    def __init__(self, cap: int = 16):
        super().__init__(cap=cap)
        self.evict_calls: list[list[bytes]] = []
        self.fail_evict = False

    def evict(self, block_hashes) -> int:
        hashes = list(block_hashes)
        self.evict_calls.append(hashes)
        if self.fail_evict:
            raise RuntimeError("boom evict")
        removed: list[bytes] = []
        for h in hashes:
            entry = self.entries.get(h)
            if (
                entry is not None
                and entry.pin_count == 0
                and entry.status in (FakeBlockStatus.HOST, FakeBlockStatus.HOST_AND_HBM)
                and not entry.is_candidate
            ):
                del self.entries[h]
                self.lru.pop(h, None)
                removed.append(h)
        if removed and self.eviction_callback is not None:
            self.eviction_callback(removed)
        return len(removed)


class _DualFakeStore(_DemotableFakeStore, _EvictableFakeStore):
    """Store exposing both demote() and evict()."""


def _make_manager(store, *, capacity: int = 16, factor: int = 1):
    return RaidenOffloadingManager(
        kernel_physical_blocks_capacity=capacity * factor,
        offload_logical_blocks_capacity=capacity,
        device_block_size_factor=factor,
        world_size=1,
        raiden_controller_port=27800,
        raiden_job_name="test-excl",
        store=store,
        store_types=FAKE_STORE_TYPES,
    )


def _seed_host(manager: RaidenOffloadingManager, store, keys: list[OffloadKey]):
    ctx = _ctx("seed")
    manager.on_new_request(ctx)
    out = manager.prepare_store(keys, ctx)
    assert out is not None and out.keys_to_store == keys
    manager.submit_store_job(9000, keys, list(range(100, 100 + len(keys))))
    store.complete_save(manager._expand_keys(keys))
    done = manager.poll_finished_jobs()
    assert len(done) == 1 and done[0].success
    manager.on_request_finished(ctx)


def _load_and_land(
    manager: RaidenOffloadingManager,
    store,
    req_id: str,
    keys: list[OffloadKey],
    job_id: int = 1,
    dev_blocks: list[int] | None = None,
):
    ctx = _ctx(req_id)
    manager.on_new_request(ctx)
    spec = manager.prepare_load(keys, ctx)
    assert spec.pinned
    blocks = dev_blocks if dev_blocks is not None else list(range(1, 1 + len(keys)))
    manager.submit_load_job(
        job_id,
        keys,
        blocks,
        req_id,
        pinned=spec.pinned,
        host_block_ids=spec.host_block_ids,
    )
    store.complete_load(manager._expand_keys(keys))
    done = manager.poll_finished_jobs()
    assert len(done) == 1 and done[0].success
    return ctx


def _wb_scheduler(
    *,
    policy: WriteBackPolicy,
    num_blocks: int = 16,
    manager: RaidenOffloadingManager | None = None,
):
    s = _bare_scheduler([_group(0)])
    s.config.blocks_per_chunk = 1
    s.config.offload_prompt_only = True
    s._write_back = policy
    s._contiguous_alloc_scan_factor = 1
    s._flush_real_reuse = True
    s._wb_drop_covered = False
    s._offload_stats = True
    s._fence_pending = {}
    s._wb_blocks = collections.OrderedDict()
    s._wb_owners = {}
    s._wb_ahead_resident = set()
    s._maybe_log_write_back = lambda: None
    if manager is None:
        manager = MagicMock()
        manager.poll_finished_jobs.return_value = []
        manager.drain_jobs.return_value = []
        manager.is_job_launched.return_value = True
        manager.exclusive_mode = "off"
    s._raiden_manager = manager
    s.manager = manager
    s._exclusive_restore_active = manager.exclusive_mode != "off"
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16)
    s.attach_block_pool(pool)
    return s, pool


def _register_holder(s, req_id: str, block_ids: list[int], next_stored: int = 0):
    keys = [_okey(b) for b in block_ids]
    gs = SimpleNamespace(
        next_stored_chunk_idx=next_stored,
        offload_keys=keys,
        block_ids=block_ids,
    )
    s._req_status[req_id] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=_ctx(req_id),
        group_states=[gs],
        transfer_jobs=set(),
    )
    assert s._wb_register(req_id)
    return keys, gs


def _step_wb(s, allocated=(), finished=()):
    out = SimpleNamespace(
        finished_req_ids=set(finished),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        preempted_req_ids=set(),
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value=set(allocated),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
    ):
        return s._write_back_output_blocks(out)


# -- 1. WriteBackPolicy parsing & env overrides ------------------------------


def test_policy_victim_and_zero_window_parsing():
    p_vic = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "victim": True,
            }
        }
    )
    assert p_vic is not None
    assert (
        p_vic.victim
        and p_vic.late_store
        and p_vic.late_store_all_fresh
        and p_vic.hold_all_chunks
    )
    assert p_vic.exclusive_restore == "off"

    # Zero window + store_ahead_factor=0 with late_store implies victim + all_fresh.
    p_zero = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "window_blocks": 0,
                "store_ahead_factor": 0,
                "late_store": True,
            }
        }
    )
    assert p_zero is not None
    assert p_zero.victim and p_zero.late_store_all_fresh and p_zero.hold_all_chunks
    assert p_zero.window_blocks == 0

    # Zero window without late_store is rejected.
    with pytest.raises(ValueError, match="positive"):
        WriteBackPolicy.from_extra_config(
            {
                "store_policy": {
                    "mode": "write_back",
                    "granularity": "block",
                    "window_blocks": 0,
                }
            }
        )


@pytest.mark.parametrize(
    ("mode", "expect_victim", "expect_restore"),
    [
        ("victim", True, "off"),
        (True, True, "auto"),
        ("auto", True, "auto"),
        ("demote", True, "demote"),
        ("evict", True, "evict"),
        ("load_demote", False, "demote"),
        ("load_evict", False, "evict"),
    ],
)
def test_policy_exclusive_modes_and_env_override(
    monkeypatch, mode, expect_victim, expect_restore
):
    base_cfg = {
        "store_policy": {
            "mode": "write_back",
            "granularity": "block",
            "window_blocks": 256,
        }
    }
    p = WriteBackPolicy.from_extra_config(
        {"store_policy": {**base_cfg["store_policy"], "exclusive": mode}}
    )
    assert p is not None
    assert p.victim is expect_victim
    assert p.exclusive_restore == expect_restore
    assert p.late_store and p.late_store_all_fresh and p.hold_all_chunks

    if isinstance(mode, str):
        monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", mode)
        p_env = WriteBackPolicy.from_extra_config(base_cfg)
        assert p_env is not None
        assert p_env.victim is expect_victim
        assert p_env.exclusive_restore == expect_restore
        assert p_env.late_store_all_fresh


def test_policy_rejects_invalid_exclusive_combinations(monkeypatch):
    with pytest.raises(ValueError, match="write_back"):
        WriteBackPolicy.from_extra_config({"exclusive_host_tier": True})
    with pytest.raises(ValueError, match="write_back"):
        WriteBackPolicy.from_extra_config({"victim_store": True})
    with pytest.raises(ValueError, match="granularity 'block'"):
        WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "exclusive": "demote"}}
        )
    with pytest.raises(ValueError, match="late_store"):
        WriteBackPolicy.from_extra_config(
            {
                "store_policy": {
                    "mode": "write_back",
                    "granularity": "block",
                    "late_store_all_fresh": True,
                }
            }
        )
    with pytest.raises(ValueError, match="exclusive mode"):
        WriteBackPolicy.from_extra_config(
            {
                "store_policy": {
                    "mode": "write_back",
                    "granularity": "block",
                    "exclusive": "bogus",
                }
            }
        )
    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "demote")
    with pytest.raises(ValueError, match="write_back"):
        WriteBackPolicy.from_extra_config({"store_policy": "write_through"})


def test_zero_window_attach_and_defer_load_safe():
    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "window_blocks": 0,
                "store_ahead_factor": 0,
                "late_store": True,
            }
        }
    )
    assert policy is not None
    s, _ = _wb_scheduler(policy=policy)
    # _wb_defer_load does not defer when window_blocks == 0.
    assert not s._wb_defer_load(128)
    assert not s._wb_defer_load(128)
    assert s.wb_counters["deferred_loads"] == 0


# -- 2. Victim store + late_store_all_fresh (unstaged & staged) --------------


def test_victim_skips_window_and_rescues_unlisted_async_load_destination():
    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "window_blocks": 4,
                "exclusive": "victim",
            }
        }
    )
    assert policy is not None
    s, _ = _wb_scheduler(policy=policy)
    # next_stored=3 mimics a request that loaded chunks from L2; hold_all_chunks
    # ensures all 3 blocks are still tracked for write-back on HBM eviction.
    keys, _ = _register_holder(s, "r_loaded", [1, 2, 3], next_stored=3)
    # Window is skipped completely: nothing stored while blocks remain in HBM.
    _step_wb(s)
    assert s._wb_allowed == {}
    assert s.wb_counters["window_scans"] == 0
    assert s._wb_blocks["r_loaded"] == {1, 2, 3}

    # Block 1 is popped fresh for an async host load (WAITING_FOR_REMOTE_KVS,
    # hence NOT in scheduler_output's allocated set).
    assert s._fresh_block_ids is not None
    s._fresh_block_ids.add(1)
    _step_wb(s, allocated=())
    assert s._wb_allowed == {"r_loaded": {keys[0]}}
    assert s._wb_urgent == {"r_loaded"}
    assert s.wb_counters["late_store_unlisted_blocks"] == 1
    assert s._wb_blocks["r_loaded"] == {2, 3}


def test_unstaged_late_store_all_fresh_drains_before_submitting_loads():
    """Unstaged mode: an unlisted late store may read the destination HBM
    blocks of this step's load job, so drain_jobs(late_ids) MUST finish
    strictly before submit_load_job()."""
    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "victim",
            }
        }
    )
    assert policy is not None
    order: list[tuple[str, object]] = []
    mgr = MagicMock()
    mgr.exclusive_mode = "off"
    mgr.poll_finished_jobs.return_value = []
    mgr.is_job_launched.return_value = True
    mgr.submit_store_job.side_effect = lambda jid, *a, **kw: order.append(
        ("submit_store", jid)
    )
    mgr.drain_jobs.side_effect = lambda jids: order.append(("drain", set(jids))) or []
    mgr.submit_load_job.side_effect = lambda jid, *a, **kw: order.append(
        ("submit_load", jid)
    )
    s, _ = _wb_scheduler(policy=policy, manager=mgr)
    keys, _ = _register_holder(s, "holder", [5, 6])
    assert s._fresh_block_ids is not None
    s._fresh_block_ids.add(5)

    store_job = SimpleNamespace(
        req_id="holder",
        src_spec=GPULoadStoreSpec([5], group_sizes=[1], block_indices=[0]),
        dst_spec=RaidenLoadStoreSpec([keys[0]]),
    )
    load_job = SimpleNamespace(
        req_id="loader",
        src_spec=RaidenLoadStoreSpec([_okey(99)], pinned=True),
        dst_spec=GPULoadStoreSpec([5], group_sizes=[1], block_indices=[0]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={11: load_job}, store_jobs={7: store_job}, jobs_to_flush=set()
    )
    out = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        preempted_req_ids=set(),
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value=set(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
        patch.object(
            OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
        ),
    ):
        s.build_connector_meta(out)

    assert order == [
        ("submit_store", 7),
        ("drain", {7}),
        ("submit_load", 11),
    ]


def test_staged_failed_urgent_store_is_flushed_even_when_unlisted():
    """Staged mode: if add_urgent_store_job cannot fit free rows and
    meta.jobs_to_flush did not list the urgent job, _build_staged_meta MUST
    still pass it to staged.flush() so it never sits queued reading
    overwritten HBM blocks."""
    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "victim",
            }
        }
    )
    assert policy is not None
    mgr = MagicMock()
    mgr.exclusive_mode = "off"
    mgr.poll_finished_jobs.return_value = []
    s, _ = _wb_scheduler(policy=policy, manager=mgr)
    s._staged = StagedTransferScheduler(mgr, num_rows=2, num_workers=1)
    # Occupy all staging rows so add_urgent_store_job returns False.
    s._staged.rows.take(2)
    keys, _ = _register_holder(s, "holder", [5])
    assert s._fresh_block_ids is not None
    s._fresh_block_ids.add(5)

    store_job = SimpleNamespace(
        req_id="holder",
        src_spec=GPULoadStoreSpec([5], group_sizes=[1], block_indices=[0]),
        dst_spec=RaidenLoadStoreSpec([keys[0]]),
    )
    # Deliberately empty jobs_to_flush to verify failed_urgent_ids guard.
    meta = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={7: store_job}, jobs_to_flush=set()
    )
    out = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        preempted_req_ids=set(),
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value=set(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
        patch.object(
            OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
        ),
    ):
        res = s.build_connector_meta(out)

    assert res.staging_urgent_packs == {}
    assert res.staging_packs == {}
    mgr.on_store_job_cancelled.assert_called_once_with([keys[0]])
    assert not s._staged.has_pending_work()


# -- 3. Capability detection & Soft Exclusive (KVCacheStore.demote) ----------


def test_enable_exclusive_restore_capability_matrix():
    plain_mgr = _make_manager(FakeKVCacheStore())
    with pytest.raises(ValueError, match="demote"):
        plain_mgr.enable_exclusive_restore("demote")
    with pytest.raises(ValueError, match="evict"):
        plain_mgr.enable_exclusive_restore("evict")
    assert plain_mgr.enable_exclusive_restore("auto") == "off"
    assert plain_mgr.exclusive_mode == "off"

    # auto prefers demote when both exist.
    dual_mgr = _make_manager(_DualFakeStore())
    assert dual_mgr.enable_exclusive_restore("auto") == "demote"
    assert dual_mgr.exclusive_mode == "demote"

    # auto falls back to evict when only evict exists.
    evict_mgr = _make_manager(_EvictableFakeStore())
    assert evict_mgr.enable_exclusive_restore("auto") == "evict"
    assert evict_mgr.exclusive_mode == "evict"


def test_demote_deferred_prefix_ordered_and_displaces_duplicates_first():
    store = _DemotableFakeStore(cap=4)
    mgr = _make_manager(store, capacity=4)
    assert mgr.enable_exclusive_restore("demote") == "demote"

    k0, k1, d0, d1, v0 = (_okey(i) for i in range(5))
    # Seed 4 blocks: [k0, k1] loaded into HBM; [d0, d1] DRAM-only.
    _seed_host(mgr, store, [d0, d1, k0, k1])
    assert list(store.lru) == mgr._expand_keys([d0, d1, k0, k1])

    # Load [k0, k1] across 2 out-of-order staged parts: part 20 (k1) lands
    # BEFORE part 10 (k0).
    ctx = _ctx("req_a")
    mgr.on_new_request(ctx)
    s0 = mgr.prepare_load([k0], ctx)
    s1 = mgr.prepare_load([k1], ctx)
    mgr.submit_load_job(10, [k0], [1], "req_a", pinned=s0.pinned)
    mgr.submit_load_job(20, [k1], [2], "req_a", pinned=s1.pinned)
    store.complete_load(mgr._expand_keys([k1]))
    assert len(mgr.poll_finished_jobs()) == 1
    store.complete_load(mgr._expand_keys([k0]))
    assert len(mgr.poll_finished_jobs()) == 1

    # Deferred: demote MUST NOT have fired before req_a is scheduled!
    assert store.demote_calls == []

    # Now req_a is scheduled: parts are sorted by job_id (10 before 20), so
    # [k0, k1] is passed in prefix order -> k1 (tail) is at the very LRU end.
    mgr.release_pending_exclusive(["req_a"])
    assert store.demote_calls == [mgr._expand_keys([k0, k1])]
    # LRU order: k1 evicted FIRST, then k0, while DRAM-only d0 & d1 stay MRU!
    assert list(store.lru) == mgr._expand_keys([k1, k0, d0, d1])

    # Inserting a new HBM victim v0 evicts k1 (the demoted HBM duplicate tail),
    # keeping k0 (head) and BOTH DRAM-only blocks d0, d1 intact!
    _seed_host(mgr, store, [v0])
    assert mgr._expand_keys([k1])[0] not in store.entries
    assert mgr._expand_keys([k0])[0] in store.entries
    assert mgr._expand_keys([d0])[0] in store.entries
    assert mgr._expand_keys([d1])[0] in store.entries

    # When HBM later evicts k0 (still resident in DRAM at LRU end!) and k1
    # (already displaced): prepare_store skips D2H DMA for k0 AND promotes k0
    # back to MRU (0-DMA rescue), while scheduling D2H store ONLY for k1!
    out = mgr.prepare_store([k0, k1], ctx)
    assert out is not None and out.keys_to_store == [k1]
    assert list(store.lru)[-1] == mgr._expand_keys([k0])[0]


def test_demote_dropped_on_abort_preempt_and_staged_partial_load_failure():
    store = _DemotableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    mgr.enable_exclusive_restore("demote")
    k0, k1 = _okey(0), _okey(1)
    _seed_host(mgr, store, [k0, k1])

    # 1. Aborted before scheduling keeps host copy untouched.
    ctx_abort = _load_and_land(mgr, store, "r_abort", [k0], job_id=1)
    mgr.on_request_finished(ctx_abort)
    mgr.release_pending_exclusive(["r_abort"])
    assert store.demote_calls == []

    # 2. Preempted before scheduling keeps host copy untouched.
    _load_and_land(mgr, store, "r_preempt", [k0], job_id=2)
    mgr.drop_pending_exclusive("r_preempt")
    mgr.release_pending_exclusive(["r_preempt"])
    assert store.demote_calls == []

    # 3. Staged 2-part load where part 1 fails BEFORE part 0 lands (late-landing
    #    part 0 must still be dropped once the failed base job completes!).
    s, _ = _wb_scheduler(
        policy=WriteBackPolicy.from_extra_config(
            {
                "store_policy": {
                    "mode": "write_back",
                    "granularity": "block",
                    "exclusive": "demote",
                }
            }
        ),
        manager=mgr,
    )
    staged = StagedTransferScheduler(mgr, num_rows=2, num_workers=1)
    assert staged.max_part_rows == 1
    s._staged = staged

    ctx_fail = _ctx("r_fail")
    mgr.on_new_request(ctx_fail)
    spec = mgr.prepare_load([k0, k1], ctx_fail)
    load_job = SimpleNamespace(
        req_id="r_fail",
        src_spec=spec,
        dst_spec=GPULoadStoreSpec([1, 2], group_sizes=[2], block_indices=[0]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={50: load_job}, store_jobs={}, jobs_to_flush=set()
    )
    res1 = s._build_staged_meta(meta, staged)
    assert res1.failed_load_req_ids == set()
    # Both parts (1 block each) launched into the 2 staging rows.
    # Part 1 (k1) fails first, Part 0 (k0) lands second!
    store.complete_load(mgr._expand_keys([k1]), success=False)
    res2 = s._build_staged_meta(
        OffloadingConnectorMetadata(load_jobs={}, store_jobs={}, jobs_to_flush=set()),
        staged,
    )
    assert res2.failed_load_req_ids == set()  # Part 0 still in flight
    store.complete_load(mgr._expand_keys([k0]))
    res3 = s._build_staged_meta(
        OffloadingConnectorMetadata(load_jobs={}, store_jobs={}, jobs_to_flush=set()),
        staged,
    )
    assert res3.failed_load_req_ids == {"r_fail"}
    # Even if r_fail is later retried and scheduled, demote MUST NOT fire!
    mgr.release_pending_exclusive(["r_fail"])
    assert store.demote_calls == []


def test_exclusive_and_victim_suppress_finish_and_flush_chain_refresh(monkeypatch):
    """TPU_RAIDEN_LRU_REFRESH=2 / VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH=1 must NOT
    re-promote HBM-resident blocks back to MRU on finish or partial flush."""
    monkeypatch.setenv("TPU_RAIDEN_LRU_REFRESH", "2")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH", "1")

    store = _DemotableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    spec = SimpleNamespace(
        extra_config={
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "demote",
            }
        },
        staging_blocks=0,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    with patch.object(OffloadingConnectorScheduler, "__init__", lambda *a, **kw: None):
        sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
        sched.manager = mgr
        sched.config = SimpleNamespace(
            kv_group_configs=[_group(0)],
            blocks_per_chunk=1,
            num_workers=1,
            offload_prompt_only=True,
        )
        sched._req_status = {}
        sched.__init__(spec, MagicMock(), MagicMock())

    assert sched._exclusive_restore_active is True
    assert sched._lru_refresh_on_finish is False
    assert mgr._lru_refresh_on_store is True

    mgr.refresh_resident = MagicMock(return_value=0)
    sched._req_status["r1"] = SimpleNamespace(
        group_states=[SimpleNamespace(offload_keys=[_okey(1)])],
        req_context=_ctx("r1"),
    )
    sched._touch_on_flush("r1")
    mgr.refresh_resident.assert_not_called()


def test_demote_exception_disables_exclusive_without_crashing():
    store = _DemotableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    mgr.enable_exclusive_restore("demote")
    k0 = _okey(0)
    _seed_host(mgr, store, [k0])
    _load_and_land(mgr, store, "r1", [k0], job_id=1)
    store.fail_demote = True
    mgr.release_pending_exclusive(["r1"])
    assert mgr.exclusive_mode == "off"
    assert not mgr._pending_exclusive


# -- 4. Hard Exclusive (KVCacheStore.evict) + PAW + TPUMultiConnector --------


def test_evict_callback_no_deadlock_and_tracks_discarded_and_pinned():
    store = _EvictableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    assert mgr.enable_exclusive_restore("evict") == "evict"

    k0, k1 = _okey(0), _okey(1)
    _seed_host(mgr, store, [k0, k1])

    # Sibling req_b pins k0 while req_a loads [k0, k1].
    _load_and_land(mgr, store, "req_a", [k0, k1], job_id=1)
    ctx_b = _ctx("req_b")
    mgr.on_new_request(ctx_b)
    spec_b = mgr.prepare_load([k0], ctx_b)
    assert spec_b.pinned

    # req_a is scheduled: evict runs outside _eviction_lock (no deadlock when
    # _on_eviction fires synchronously), skips pinned k0, and evicts ONLY k1!
    mgr.release_pending_exclusive(["req_a"])
    assert mgr._expand_keys([k0])[0] in store.entries
    assert mgr._expand_keys([k1])[0] not in store.entries
    assert not mgr.is_erased(k0)
    assert mgr.is_erased(k1)
    # PAW erasure tracker reports ONLY k1's hash, not still-resident k0!
    assert mgr.take_erased_block_hashes() == {b"blk_0001"}
    assert mgr._stats is not None
    assert mgr._stats["exclusive_evict_calls"] == 1
    assert mgr._stats["exclusive_evicted_entries"] == 1
    assert mgr._stats["exclusive_discarded_entries"] == 1
    # Eviction event emitted for k1 so KV-aware consumers know DRAM dropped it.
    events = mgr.take_events()
    assert len(events) == 1 and events[0].removed and events[0].keys == [k1]

    # When req_b finishes loading k0 and is scheduled, k0 is now unpinned & evicted.
    mgr.submit_load_job(2, [k0], [3], "req_b", pinned=True)
    store.complete_load(mgr._expand_keys([k0]))
    mgr.poll_finished_jobs()
    mgr.release_pending_exclusive(["req_b"])
    assert mgr._expand_keys([k0])[0] not in store.entries
    assert mgr.is_erased(k0)

    # Re-storing k0 clears _erased_keys.
    _seed_host(mgr, store, [k0])
    assert not mgr.is_erased(k0)


def test_evict_invalidates_paw_external_warmth_direct_and_through_multi_connector():
    store = _EvictableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    mgr.enable_exclusive_restore("evict")

    k0, k1 = _okey(0), _okey(1)
    _seed_host(mgr, store, [k0, k1])
    _load_and_land(mgr, store, "req_load", [k0], job_id=1)
    mgr.release_pending_exclusive(["req_load"])

    # Wrap manager in TPURaidenOffloadingConnector -> TPUMultiConnector.
    raiden_conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    raiden_conn.connector_scheduler = SimpleNamespace(_raiden_manager=mgr)
    assert isinstance(raiden_conn, ExternalErasureTracker)

    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [SimpleNamespace(), raiden_conn]
    assert isinstance(multi, ExternalErasureTracker)

    paw = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    paw._paw_probe = multi
    paw.block_size = 16
    paw.hash_block_size = 16
    paw.requests = {
        "hit_erased": SimpleNamespace(block_hashes=[b"blk_0000", b"blk_0001"]),
        "unrelated": SimpleNamespace(block_hashes=[b"blk_0001", b"blk_0002"]),
    }
    paw._paw_external_cache = {
        "hit_erased": (0, 2, 16, 1),
        "unrelated": (0, 2, 16, 1),
    }

    paw._drop_erased_external_warmth()
    assert "hit_erased" not in paw._paw_external_cache
    assert "unrelated" in paw._paw_external_cache

    # Overflow clears every cached external warmth entry.
    mgr._erased_overflow = True
    paw._drop_erased_external_warmth()
    assert paw._paw_external_cache == {}


def test_build_connector_meta_releases_scheduled_and_drops_preempted():
    """Verify _release_scheduled_exclusive runs via build_connector_meta for
    scheduled_new_reqs and resumed_req_ids, while dropping preempted_req_ids."""
    store = _DemotableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    mgr.enable_exclusive_restore("demote")
    k0, k1, k2 = _okey(0), _okey(1), _okey(2)
    _seed_host(mgr, store, [k0, k1, k2])

    _load_and_land(mgr, store, "r_new", [k0], job_id=1)
    _load_and_land(mgr, store, "r_resumed", [k1], job_id=2)
    _load_and_land(mgr, store, "r_preempt", [k2], job_id=3)

    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "demote",
            }
        }
    )
    assert policy is not None
    s, _ = _wb_scheduler(policy=policy, manager=mgr)
    empty_meta = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}, jobs_to_flush=set()
    )
    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[SimpleNamespace(req_id="r_new")],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=["r_resumed"]),
        preempted_req_ids={"r_preempt"},
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value=set(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
        patch.object(
            OffloadingConnectorScheduler,
            "build_connector_meta",
            lambda self, o: empty_meta,
        ),
    ):
        s.build_connector_meta(sched_out)

    assert store.demote_calls == [
        mgr._expand_keys([k0]),
        mgr._expand_keys([k1]),
    ]
    assert not mgr._pending_exclusive
    assert mgr._stats is not None
    assert mgr._stats["exclusive_restore_dropped"] == 1


def test_env_override_off_and_conflicting_fields_are_authoritative(monkeypatch):
    """TPU_RAIDEN_WB_EXCLUSIVE='off' disables store_policy.exclusive, and
    switching between victim / load_demote clears conflicting fields."""
    cfg = {
        "store_policy": {
            "mode": "write_back",
            "granularity": "block",
            "exclusive": "demote",
        }
    }
    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "off")
    p_off = WriteBackPolicy.from_extra_config(cfg)
    assert p_off is not None
    assert not p_off.victim and p_off.exclusive_restore == "off"

    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "load_demote")
    p_ld = WriteBackPolicy.from_extra_config(
        {"store_policy": {"mode": "write_back", "granularity": "block", "victim": True}}
    )
    assert p_ld is not None
    assert not p_ld.victim and p_ld.exclusive_restore == "demote"

    monkeypatch.setenv("TPU_RAIDEN_WB_EXCLUSIVE", "victim")
    p_v = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive_restore": "evict",
            }
        }
    )
    assert p_v is not None
    assert p_v.victim and p_v.exclusive_restore == "off"

    monkeypatch.delenv("TPU_RAIDEN_WB_EXCLUSIVE")
    p_false = WriteBackPolicy.from_extra_config({**cfg, "exclusive_host_tier": False})
    assert p_false is not None
    assert not p_false.victim and p_false.exclusive_restore == "off"


def test_unlisted_fresh_block_is_forgotten_even_when_late_store_all_fresh_off():
    """Even with late_store_all_fresh=False, freshly popped unlisted blocks
    must be forgotten from _wb_owners so a failed async load can never leave
    overwritten bytes tracked under the old holder's key."""
    policy = WriteBackPolicy(
        window_blocks=4,
        granularity="block",
        late_store=True,
        late_store_all_fresh=False,
        hold_all_chunks=True,
        store_ahead_factor=1,
    )
    s, _ = _wb_scheduler(policy=policy)
    _register_holder(s, "old_holder", [10, 11])
    assert s._fresh_block_ids is not None
    # Block 10 is popped fresh by an async load (not in allocated).
    s._fresh_block_ids.add(10)
    _step_wb(s, allocated=())
    assert 10 not in s._wb_owners
    assert s._wb_blocks["old_holder"] == {11}


def test_unstaged_preexisting_flush_drains_before_submitting_loads():
    """Under load_demote/load_evict (window_blocks > 0), a previously launched
    window store in jobs_to_flush must also drain BEFORE submit_load_job."""
    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "window_blocks": 4,
                "exclusive": "load_demote",
            }
        }
    )
    assert policy is not None
    order: list[tuple[str, object]] = []
    mgr = MagicMock()
    mgr.exclusive_mode = "demote"
    mgr.poll_finished_jobs.return_value = []
    mgr.is_job_launched.return_value = True
    mgr.drain_jobs.side_effect = lambda jids: order.append(("drain", set(jids))) or []
    mgr.submit_load_job.side_effect = lambda jid, *a, **kw: order.append(
        ("submit_load", jid)
    )
    s, _ = _wb_scheduler(policy=policy, manager=mgr)

    load_job = SimpleNamespace(
        req_id="loader",
        src_spec=RaidenLoadStoreSpec([_okey(99)], pinned=True),
        dst_spec=GPULoadStoreSpec([5], group_sizes=[1], block_indices=[0]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={22: load_job}, store_jobs={}, jobs_to_flush={15}
    )
    out = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        preempted_req_ids=set(),
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value=set(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
        patch.object(
            OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
        ),
    ):
        s.build_connector_meta(out)

    assert order == [("drain", {15}), ("submit_load", 22)]


def test_composed_multi_connector_sibling_failure_drops_pending_exclusive():
    """When TPUMultiConnector reports failed_recving for a composed load whose
    host-offload prefix succeeded, update_connector_output and retry lookup
    must drop _pending_exclusive so the retry never demotes/evicts."""
    from vllm.v1.outputs import KVConnectorOutput

    store = _DemotableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    mgr.enable_exclusive_restore("demote")
    k0 = _okey(0)
    _seed_host(mgr, store, [k0])

    policy = WriteBackPolicy.from_extra_config(
        {
            "store_policy": {
                "mode": "write_back",
                "granularity": "block",
                "exclusive": "demote",
            }
        }
    )
    assert policy is not None
    s, _ = _wb_scheduler(policy=policy, manager=mgr)

    # Path A: sibling failure arrives via KVConnectorOutput.failed_recving.
    _load_and_land(mgr, store, "r_composed", [k0], job_id=1)
    assert "r_composed" in (mgr._pending_exclusive or {})
    with patch.object(
        OffloadingConnectorScheduler, "update_connector_output", lambda self, out: None
    ):
        s.update_connector_output(KVConnectorOutput(failed_recving={"r_composed"}))
    mgr.release_pending_exclusive(["r_composed"])
    assert store.demote_calls == []

    # Path B: request restarts lookup in get_num_new_matched_tokens.
    _load_and_land(mgr, store, "r_retry", [k0], job_id=2)
    req = SimpleNamespace(request_id="r_retry", block_hashes=[], num_prompt_tokens=0)
    with patch.object(
        OffloadingConnectorScheduler,
        "get_num_new_matched_tokens",
        lambda self, *a, **kw: (0, False),
    ):
        s.get_num_new_matched_tokens(req, 0)
    mgr.release_pending_exclusive(["r_retry"])
    assert store.demote_calls == []


def test_prefill_spacing_scheduler_drops_erased_warmth_before_sorting():
    """_PrefillSpacingMixin._promote_all_waiting calls _refresh_inflight_loads
    BEFORE scoring queues; erased warmth must be invalidated there."""
    from vllm_torchtpu.core.prefill_spacing_scheduler import PrefillSpacingScheduler

    store = _EvictableFakeStore(cap=8)
    mgr = _make_manager(store, capacity=8)
    mgr.enable_exclusive_restore("evict")
    k0 = _okey(0)
    _seed_host(mgr, store, [k0])
    _load_and_land(mgr, store, "req_load", [k0], job_id=1)
    mgr.release_pending_exclusive(["req_load"])

    raiden_conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    raiden_conn.connector_scheduler = SimpleNamespace(_raiden_manager=mgr)

    sched = PrefillSpacingScheduler.__new__(PrefillSpacingScheduler)
    sched._paw_probe = raiden_conn
    sched._paw_step_has_ext = {}
    sched._paw_max_inflight_loads = 0
    sched.block_size = 16
    sched.hash_block_size = 16
    sched.requests = {"r_wait": SimpleNamespace(block_hashes=[b"blk_0000"])}
    sched._paw_external_cache = {"r_wait": (0, 1, 16, 1)}

    sched._refresh_inflight_loads()
    assert "r_wait" not in sched._paw_external_cache


def test_multi_connector_start_load_kv_syncs_urgent_packs_before_sibling_rdma():
    """TPUMultiConnector.start_load_kv must run OffloadingConnector first and
    sync staging_urgent_packs BEFORE a sibling connector with reqs_to_load."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )
    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingConnectorMetadata,
    )

    events: list[str] = []

    class _FakeOffload(OffloadingConnector):
        def __init__(self, urgent: bool):
            self._connector_metadata = RaidenOffloadingConnectorMetadata(
                load_jobs={},
                store_jobs={},
                staging_urgent_packs={1: ([5], [0])} if urgent else {},
            )

        def start_load_kv(self, forward_context, **kwargs) -> None:
            events.append("offload_start")

        def has_urgent_packs(self) -> bool:
            return bool(self._connector_metadata.staging_urgent_packs)

        def sync_urgent_packs(self) -> None:
            events.append("offload_sync_urgent")

    class _FakeSibling:
        def __init__(self, has_loads: bool):
            self._connector_metadata = TPUConnectorMetadata(
                reqs_to_load={"r1": MagicMock()} if has_loads else {}
            )

        def start_load_kv(self, forward_context, **kwargs) -> None:
            events.append("sibling_start")

    # Even when sibling is listed FIRST in _connectors, offload runs first and
    # syncs urgent packs before sibling submits direct-to-HBM RDMA loads.
    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [_FakeSibling(has_loads=True), _FakeOffload(urgent=True)]
    multi.start_load_kv(object())
    assert events == ["offload_start", "offload_sync_urgent", "sibling_start"]

    # Without sibling direct loads, offload still runs first and zero extra
    # sync runs.
    events.clear()
    multi._connectors = [_FakeSibling(has_loads=False), _FakeOffload(urgent=True)]
    multi.start_load_kv(object())
    assert events == ["offload_start", "sibling_start"]


def test_multi_connector_skips_urgent_pack_sync_for_packed_stage3_and_non_hbm_loads():
    """Packed Stage-3 loads write into staging rows and unpack on the TPU
    stream after offload urgent packs, so TPUMultiConnector skips the host
    sync_urgent_packs stall; direct-to-HBM loads still sync."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        LoadMeta,
        TPUConnectorMetadata,
    )
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPUConnector,
        TPUConnectorWorker,
        TPURaidenConnectorWorker,
        _Stage3LoadMeta,
    )
    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )
    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingConnectorMetadata,
    )

    events: list[str] = []

    class _FakeOffload(OffloadingConnector):
        def __init__(self):
            self._connector_metadata = RaidenOffloadingConnectorMetadata(
                load_jobs={},
                store_jobs={},
                staging_urgent_packs={1: ([5], [0])},
            )

        def start_load_kv(self, forward_context, **kwargs) -> None:
            events.append("offload_start")

        def has_urgent_packs(self) -> bool:
            return True

        def sync_urgent_packs(self) -> None:
            events.append("offload_sync_urgent")

    def _make_sibling(
        *,
        is_producer: bool = False,
        packed: bool = True,
        reqs_to_load: dict | None = None,
    ) -> TPUConnector:
        worker = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
        worker.is_producer = is_producer
        worker._stage3_packed = object() if packed else None
        worker.process_send_load = (  # type: ignore[method-assign]
            lambda *_a, **_kw: events.append("sibling_start")
        )
        conn = TPUConnector.__new__(TPUConnector)
        conn.connector_worker = worker
        conn._connector_metadata = TPUConnectorMetadata(reqs_to_load=reqs_to_load or {})
        return conn

    s3_load = _Stage3LoadMeta(
        uuid=1,
        source_req_id="src1",
        local_block_ids=[10, 11],
        num_tokens=2048,
        src_controller_address="127.0.0.1:9000",
        src_job_name="p",
        src_engine_id="e",
        src_data_replica_idx=0,
        src_parallelism=1,
    )
    s3_release = _Stage3LoadMeta(
        uuid=2,
        source_req_id="src2",
        local_block_ids=[],
        num_tokens=2048,
        src_controller_address="127.0.0.1:9000",
        src_job_name="p",
        src_engine_id="e",
        src_data_replica_idx=0,
        src_parallelism=1,
        release_only=True,
    )
    s3_fail = _Stage3LoadMeta(
        uuid=3,
        source_req_id="src3",
        local_block_ids=[12],
        num_tokens=1024,
        src_controller_address="127.0.0.1:9000",
        src_job_name="p",
        src_engine_id="e",
        src_data_replica_idx=0,
        src_parallelism=1,
        fail_only=True,
    )
    legacy_release = LoadMeta(
        uuid=4,
        local_block_ids=None,
        remote_block_ids=None,
        remote_host="127.0.0.1",
        remote_port=9000,
    )
    legacy_direct = LoadMeta(
        uuid=5,
        local_block_ids=[13],
        remote_block_ids=[1],
        remote_host="127.0.0.1",
        remote_port=9000,
    )

    multi = TPUMultiConnector.__new__(TPUMultiConnector)

    # 1. Packed Stage-3 consumer load -> offload first, NO sync_urgent_packs stall.
    events.clear()
    sib_packed = _make_sibling(packed=True, reqs_to_load={"r1": s3_load})
    assert sib_packed.has_hbm_loads() is True
    assert sib_packed.has_direct_hbm_loads() is False
    multi._connectors = [_FakeOffload(), sib_packed]
    multi.start_load_kv(object())
    assert events == ["offload_start", "sibling_start"]

    # 2. Direct-to-HBM Stage-3 consumer load (packed=False) -> MUST sync.
    events.clear()
    sib_direct_s3 = _make_sibling(packed=False, reqs_to_load={"r1": s3_load})
    assert sib_direct_s3.has_hbm_loads() is True
    assert sib_direct_s3.has_direct_hbm_loads() is True
    multi._connectors = [_FakeOffload(), sib_direct_s3]
    multi.start_load_kv(object())
    assert events == ["offload_start", "offload_sync_urgent", "sibling_start"]

    # 3. Direct Stage-3 consumer with only release_only / fail_only -> offload
    # first (preserves Decode overlap), NO sync.
    events.clear()
    sib_non_write = _make_sibling(
        packed=False, reqs_to_load={"r2": s3_release, "r3": s3_fail}
    )
    assert sib_non_write.is_kv_producer() is False
    assert sib_non_write.has_hbm_loads() is False
    assert sib_non_write.has_direct_hbm_loads() is False
    multi._connectors = [_FakeOffload(), sib_non_write]
    multi.start_load_kv(object())
    assert events == ["offload_start", "sibling_start"]

    # 4. Producer leg -> sibling first, NO sync even if reqs_to_load were populated.
    events.clear()
    sib_prod = _make_sibling(
        is_producer=True, packed=False, reqs_to_load={"r1": s3_load}
    )
    assert sib_prod.is_kv_producer() is True
    assert sib_prod.has_hbm_loads() is False
    assert sib_prod.has_direct_hbm_loads() is False
    multi._connectors = [_FakeOffload(), sib_prod]
    multi.start_load_kv(object())
    assert events == ["sibling_start", "offload_start"]

    # 5. Legacy Raiden empty release vs direct HBM read.
    sib_leg_rel = _make_sibling(packed=False, reqs_to_load={"r4": legacy_release})
    assert sib_leg_rel.has_hbm_loads() is False
    assert sib_leg_rel.has_direct_hbm_loads() is False
    sib_leg_dir = _make_sibling(packed=False, reqs_to_load={"r5": legacy_direct})
    assert sib_leg_dir.has_hbm_loads() is True
    assert sib_leg_dir.has_direct_hbm_loads() is True
    events.clear()
    multi._connectors = [_FakeOffload(), sib_leg_dir]
    multi.start_load_kv(object())
    assert events == ["offload_start", "offload_sync_urgent", "sibling_start"]

    # 6. ZMQ/SHM TPUConnectorWorker keeps the conservative barrier whenever
    #    reqs_to_load is non-empty (both pull entries with block ids and
    #    follow-up drain/scatter entries with local_block_ids=None).
    zmq_worker = TPUConnectorWorker.__new__(TPUConnectorWorker)
    zmq_worker._stop_event = MagicMock()
    zmq_worker._coord_teardown = lambda: None  # type: ignore[method-assign]
    zmq_worker.process_send_load = (  # type: ignore[method-assign]
        lambda *_a, **_kw: events.append("sibling_start")
    )
    zmq_conn = TPUConnector.__new__(TPUConnector)
    zmq_conn.connector_worker = zmq_worker
    zmq_conn._connector_metadata = TPUConnectorMetadata(reqs_to_load={})
    assert zmq_conn.is_kv_producer() is False
    assert zmq_conn.has_hbm_loads() is False
    assert zmq_conn.has_direct_hbm_loads() is False
    events.clear()
    multi._connectors = [_FakeOffload(), zmq_conn]
    multi.start_load_kv(object())
    assert events == ["offload_start", "sibling_start"]
    for reqs in ({"r4": legacy_release}, {"r5": legacy_direct}):
        zmq_conn._connector_metadata = TPUConnectorMetadata(reqs_to_load=reqs)
        assert zmq_conn.has_hbm_loads() is True
        assert zmq_conn.has_direct_hbm_loads() is True
        events.clear()
        multi._connectors = [_FakeOffload(), zmq_conn]
        multi.start_load_kv(object())
        assert events == ["offload_start", "offload_sync_urgent", "sibling_start"]
