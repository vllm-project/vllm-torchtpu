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
"""Superseded-state demotion (VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED), on CPU.

Covers offload/supersede.py (the chain map), the per-class demotion queue in
``RaidenOffloadingManager`` / ``TieredOffloadingManager``, and the scheduler
wiring in ``TPURaidenOffloadingScheduler``.
"""

from types import SimpleNamespace as NS

import pytest
from vllm.v1.kv_offload.base import get_offload_group_idx, make_offload_key

from tests.offload.test_raiden_store_offload import FAKE_STORE_TYPES, FakeKVCacheStore
from tests.offload.test_tier_classes import (
    GDN_A,
    GDN_C,
    KEYS,
    MAIN,
    _evictable_tier,
    _EvictableFakeStore,
    _key,
    _sub,
    _tier,
)
from vllm_torchtpu.offload import victim
from vllm_torchtpu.offload.supersede import SupersedeTracker


class _Pool:
    """BlockPool stand-in: the (hash, group) pairs HBM caches."""

    def __init__(self, cached=()):
        self.cached = set(cached)

    def get_cached_block(self, block_hash, group_ids):
        (group,) = group_ids
        return [object()] if (bytes(block_hash), group) in self.cached else None


def _hashes(n):
    return [b"h%07d" % i for i in range(n)]


def _tracker(tier=(), state_groups=(GDN_A,), step=1, cap=1 << 17):
    tier = set(tier)
    demoted = []

    def demote(keys):
        demoted.extend(keys)
        return len(keys)

    tracker = SupersedeTracker(
        state_groups, step, make_offload_key, tier.__contains__, demote, cap=cap
    )
    return tracker, tier, demoted


# -- the chain map ---------------------------------------------------------------------


def test_tracker_refuses_bad_geometry():
    with pytest.raises(ValueError, match="no recurrent-state group"):
        _tracker(state_groups=())
    with pytest.raises(ValueError, match="hashes_per_chunk"):
        _tracker(step=0)


def test_boundary_hashes_take_the_last_hash_of_each_complete_chunk():
    tracker, _, _ = _tracker(step=2)
    hashes = _hashes(5)
    assert tracker.boundary_hashes(hashes) == [hashes[1], hashes[3]]


def test_finish_records_older_hbm_boundaries_and_demotes_older_tier_keys():
    hashes = _hashes(4)
    newest = hashes[3]
    tier_key = make_offload_key(hashes[1], GDN_A)
    tracker, _, demoted = _tracker(tier={tier_key})
    tracker.pool = _Pool({(h, GDN_A) for h in (hashes[0], hashes[2], newest)})

    assert tracker.on_finished(hashes) == (2, 1)
    assert demoted == [tier_key]
    assert tracker.map_size() == 2
    assert tracker.superseded_by(hashes[0], frozenset()) == newest
    assert tracker.superseded_by(hashes[2], frozenset()) == newest
    assert tracker.counts == {
        "ck_sup_finished": 1,
        "ck_skip_superseded": 0,
        "ck_demote_superseded": 1,
    }


def test_finish_without_an_older_boundary_records_nothing():
    hashes = _hashes(3)
    tracker, _, demoted = _tracker()
    # Nothing resident: no kept boundary.
    tracker.pool = _Pool()
    assert tracker.on_finished(hashes) == (0, 0)
    # Only the first boundary is resident: nothing older to supersede.
    tracker.pool = _Pool({(hashes[0], GDN_A)})
    assert tracker.on_finished(hashes) == (0, 0)
    assert demoted == [] and tracker.map_size() == 0


def test_kept_boundary_needs_every_state_group():
    hashes = _hashes(3)
    tracker, _, _ = _tracker(state_groups=(GDN_A, GDN_C))
    # The last boundary holds only one of its two state groups.
    tracker.pool = _Pool(
        {(hashes[0], GDN_A), (hashes[1], GDN_A), (hashes[1], GDN_C), (hashes[2], GDN_A)}
    )
    tracker.on_finished(hashes)
    assert tracker.superseded_by(hashes[0], frozenset()) == hashes[1]


def test_filter_victims_skips_superseded_state_blocks_only():
    hashes = _hashes(3)
    tracker, _, _ = _tracker()
    tracker.pool = _Pool({(h, GDN_A) for h in hashes})
    tracker.on_finished(hashes)
    old_state = make_offload_key(hashes[0], GDN_A)
    old_main = make_offload_key(hashes[0], MAIN)
    newest_state = make_offload_key(hashes[2], GDN_A)
    keep, skipped = tracker.filter_victims(
        [(old_state, 1), (old_main, 2), (newest_state, 3)], get_offload_group_idx
    )
    assert keep == [(old_main, 2), (newest_state, 3)] and skipped == 1
    assert tracker.counts["ck_skip_superseded"] == 1


def test_filter_victims_stores_a_boundary_whose_successor_is_gone():
    hashes = _hashes(3)
    tracker, _, _ = _tracker()
    pool = _Pool({(h, GDN_A) for h in hashes})
    tracker.pool = pool
    tracker.on_finished(hashes)
    pool.cached.clear()
    old_state = make_offload_key(hashes[0], GDN_A)
    keep, skipped = tracker.filter_victims([(old_state, 1)], get_offload_group_idx)
    assert keep == [(old_state, 1)] and skipped == 0
    # A successor stored in the same victim batch still counts as resident.
    newest_state = make_offload_key(hashes[2], GDN_A)
    keep, skipped = tracker.filter_victims(
        [(old_state, 1), (newest_state, 2)], get_offload_group_idx
    )
    assert keep == [(newest_state, 2)] and skipped == 1


def test_map_is_capped_oldest_first():
    hashes = _hashes(4)
    tracker, _, _ = _tracker(cap=2)
    tracker.pool = _Pool({(h, GDN_A) for h in hashes})
    tracker.on_finished(hashes)
    assert tracker.map_size() == 2
    assert tracker.superseded_by(hashes[0], frozenset()) is None
    assert tracker.superseded_by(hashes[2], frozenset()) == hashes[3]


# -- the per-class demotion queue ------------------------------------------------------


def _manager(store, num_blocks=4, track_held=True):
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

    return RaidenOffloadingManager(
        kernel_physical_blocks_capacity=num_blocks,
        offload_logical_blocks_capacity=num_blocks,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=0,
        raiden_job_name="test-demote",
        track_held=track_held,
        store=store,
        store_types=FAKE_STORE_TYPES,
    )


def _store_keys(manager, store, job_id, keys):
    manager.submit_store_job(job_id, keys, list(range(len(keys))))
    store.complete_save([_sub(k) for k in keys])
    (done,) = manager.poll_finished_jobs()
    assert done.success


def test_set_demote_refuses_a_store_without_evict_or_held_keys():
    with pytest.raises(ValueError, match="evict"):
        _manager(FakeKVCacheStore()).set_demote(True)
    with pytest.raises(ValueError, match="held keys"):
        _manager(_EvictableFakeStore(), track_held=False).set_demote(True)
    manager = _manager(FakeKVCacheStore())
    manager.set_demote(False)
    assert manager.demote([_key(1, GDN_A)]) == 0 and manager.demote_stats() == {}


def test_demote_queues_only_held_keys_not_in_flight():
    store = _EvictableFakeStore()
    manager = _manager(store)
    manager.set_demote(True)
    held, absent = _key(1, GDN_A), _key(2, GDN_A)
    _store_keys(manager, store, 1, [held])
    assert manager.demote([held, absent]) == 1
    assert manager.demote([held]) == 0  # already queued
    assert manager.demote_stats()["queued"] == 1


def test_store_evicts_demoted_keys_before_any_live_entry():
    store = _EvictableFakeStore()
    manager = _manager(store, num_blocks=4)
    manager.set_demote(True)
    old = [_key(i, GDN_A) for i in range(4)]
    _store_keys(manager, store, 1, old)
    assert manager.demote([old[2], old[0]]) == 2
    fresh = [_key(10, GDN_A), _key(11, GDN_A)]
    manager.submit_store_job(2, fresh, [7, 8])
    # The demoted keys left, oldest demoted first; the live ones stayed.
    assert not manager.holds(old[2]) and not manager.holds(old[0])
    assert manager.holds(old[1]) and manager.holds(old[3])
    stats = manager.demote_stats()
    assert stats["evicted"] == 2 and stats["room_calls"] == 1
    assert stats["queued"] == 0


def test_store_without_a_deficit_evicts_nothing_and_restored_keys_leave_the_queue():
    store = _EvictableFakeStore()
    manager = _manager(store, num_blocks=4)
    manager.set_demote(True)
    old = _key(1, GDN_A)
    _store_keys(manager, store, 1, [old])
    manager.demote([old])
    manager.submit_store_job(2, [_key(2, GDN_A)], [5])
    assert manager.holds(old) and manager.demote_stats()["evicted"] == 0
    # Storing a demoted key again takes it off the queue.
    manager.submit_store_job(3, [old], [6])
    assert manager.demote_stats()["queued"] == 0


def test_a_pinned_demoted_key_is_requeued():
    store = _EvictableFakeStore()
    manager = _manager(store, num_blocks=2)
    manager.set_demote(True)
    old = [_key(1, GDN_A), _key(2, GDN_A)]
    _store_keys(manager, store, 1, old)
    manager.demote([old[0]])
    store.entries[_sub(old[0])].pin_count = 1  # a load in flight
    manager.submit_store_job(2, [_key(3, GDN_A)], [9])
    assert manager.holds(old[0])
    stats = manager.demote_stats()
    assert stats["requeued"] == 1 and stats["queued"] == 1


def test_pinned_head_demoted_key_does_not_block_later_unpinned_demoted_key():
    store = _EvictableFakeStore()
    manager = _manager(store, num_blocks=3)
    manager.set_demote(True)
    old = [_key(1, GDN_A), _key(2, GDN_A), _key(3, GDN_A)]
    _store_keys(manager, store, 1, old)
    # Demote pinned head first, then unpinned second; old[2] stays live.
    manager.demote([old[0], old[1]])
    store.entries[_sub(old[0])].pin_count = 1
    manager.submit_store_job(2, [_key(4, GDN_A)], [9])
    assert manager.holds(old[0])
    assert not manager.holds(old[1])
    assert manager.holds(old[2])
    stats = manager.demote_stats()
    assert stats["evicted"] == 1 and stats["requeued"] == 1 and stats["queued"] == 1


def test_tier_routes_demotion_by_class_and_sums_counters():
    tier, stores = _evictable_tier()
    tier.set_demote(True)
    main = _key(1, MAIN)
    keys = _key(1, KEYS)
    tier.managers[0].submit_store_job(1, [main], [3])
    stores["main"].complete_save([_sub(main)])
    tier.managers[0].poll_finished_jobs()
    tier.managers[1].submit_store_job(2, [keys], [4])
    stores["keys"].complete_save([_sub(keys)])
    tier.managers[1].poll_finished_jobs()
    assert tier.holds(main) and tier.holds(keys)
    assert tier.demote([main, keys]) == 2
    assert tier.managers[0].demote_stats()["queued"] == 1
    assert tier.managers[1].demote_stats()["queued"] == 1
    assert tier.demote_stats()["demote_keys"] == 2
    plain, _ = _tier()
    with pytest.raises(ValueError, match="evict"):
        plain.set_demote(True)


# -- scheduler wiring ------------------------------------------------------------------


def _sched(manager, victim_on=True, **extra):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = manager
    sched._fence_pending = {}
    if victim_on:
        sched._victim = True
        sched._victim_tap = victim.VictimTap()
    sched.config = NS(
        kv_group_configs=[
            NS(group_idx=GDN_A, hashes_per_chunk=1),
            NS(group_idx=MAIN, hashes_per_chunk=1),
        ]
    )
    sched.__dict__.update(extra)
    return sched


def test_enable_supersede_requires_victim_tier_classes_and_no_clashing_lever():
    tier, _ = _evictable_tier()
    with pytest.raises(ValueError, match="victim"):
        _sched(tier, victim_on=False)._enable_supersede()
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED"):
        _sched(
            tier, _superseded_tracker=victim.SupersededCheckpointTracker()
        )._enable_supersede()
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_VICTIM_ASYNC"):
        _sched(tier, _vasync=object())._enable_supersede()


def test_enable_supersede_needs_an_offloaded_state_group():
    tier, _ = _evictable_tier()  # main and keys classes only
    with pytest.raises(ValueError, match="state groups"):
        _sched(tier)._enable_supersede()


def _state_tier():
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass("gdn-ab", 1, "gdn", (GDN_A,), one, 100),
    )
    plan = TierPlan(classes, budget=0, ratio=2.0, token_blocks=16, checkpoints=8)
    stores = {c.name: _EvictableFakeStore() for c in classes}
    managers = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=plan.capacity(c),
            offload_logical_blocks_capacity=plan.capacity(c),
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=0,
            raiden_job_name=f"test-sup-{c.name}",
            track_held=True,
            store=stores[c.name],
            store_types=FAKE_STORE_TYPES,
        )
        for c in classes
    ]
    return TieredOffloadingManager(plan, managers), stores


def test_scheduler_skips_superseded_victims_and_counts_finishes(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    tier, _ = _state_tier()
    sched = _sched(tier)
    sched._victim_min_age, sched._victim_groups = 1, {GDN_A, MAIN}
    sched._generate_job_id = iter(range(100, 200)).__next__
    sched._enable_supersede()
    assert set(sched.telemetry) >= {"ck_sup_finished", "ck_skip_superseded"}

    hashes = _hashes(3)
    pool = _Pool({(h, GDN_A) for h in hashes})
    # The first eviction the tap sees hands the block pool to the tracker.
    pool.cached_block_hashes_by_block = {}
    sched._victim_tap.on_evict(pool, NS(block_id=0, block_hash=None))
    sched._victim_tap.take()
    assert sched._supersede.pool is pool

    monkeypatch.setattr(
        OffloadingConnectorScheduler,
        "request_finished",
        lambda self, request, block_ids: (False, None),
    )
    request = NS(request_id="r", block_hashes=hashes)
    assert sched.request_finished(request, []) == (False, None)
    assert sched.telemetry["ck_sup_finished"] == 1

    sched._victim_tap.step = 5
    sched._victim_tap.pending = [
        victim.Victim(1, make_block_hash_with_group_id(hashes[0], GDN_A), 0),
        victim.Victim(2, make_block_hash_with_group_id(hashes[0], MAIN), 0),
    ]
    stored = []
    monkeypatch.setattr(
        tier, "submit_store_job", lambda job_id, keys, ids: stored.extend(keys)
    )
    monkeypatch.setattr(
        tier, "drain_jobs", lambda ids: [NS(job_id=j, success=True) for j in ids]
    )
    sched._store_victims()
    assert [get_offload_group_idx(k) for k in stored] == [MAIN]
    assert sched.telemetry["ck_skip_superseded"] == 1
    line = sched.telemetry_line()
    assert "supersede=map:" in line and "tier_demote=" in line


def test_hbm_has_bypasses_same_step_unwritten_filter():
    from vllm_torchtpu.offload.supersede import SupersedeTracker

    h = b"H" * 32

    class _SameStepPool:
        def __init__(self):
            self._tpu_unwritten_block_ids = {42}

        def get_cached_block(self, block_hash, groups):
            if block_hash != h or groups != [GDN_A]:
                return None
            if 42 in self.__dict__.get("_tpu_unwritten_block_ids", ()):
                return None
            return NS(block_id=42)

    pool = _SameStepPool()
    # Direct lookup is filtered out while block 42 is marked unwritten this step.
    assert pool.get_cached_block(h, [GDN_A]) is None

    tracker = SupersedeTracker(
        [GDN_A], 1, make_offload_key, lambda _k: False, lambda _ks: 0
    )
    tracker.pool = pool
    assert tracker.hbm_has(h, GDN_A) is True
    # Filter set is restored after the probe.
    assert pool._tpu_unwritten_block_ids == {42}


def test_supersede_follows_multi_hop_chain():
    from vllm_torchtpu.offload.supersede import SupersedeTracker

    ha, hc, he = _hashes(3)
    held: set = set()
    tracker = SupersedeTracker(
        [GDN_A], 1, make_offload_key, lambda k: k in held, lambda _ks: 0
    )
    # Turn 1 records A -> C, turn 2 records C -> E (while A, C are in HBM);
    # then C is evicted and only E is resident in the tier.
    tracker.pool = _Pool({(ha, GDN_A), (hc, GDN_A)})
    held.add(make_offload_key(hc, GDN_A))
    tracker.on_finished([ha, hc])
    held.clear()
    held.add(make_offload_key(he, GDN_A))
    tracker.on_finished([hc, he])
    tracker.pool = _Pool()

    ka = make_offload_key(ha, GDN_A)
    keep, skipped = tracker.filter_victims([(ka, 10)], get_offload_group_idx)
    assert keep == [] and skipped == 1

    # When nothing in the chain is resident, A must be kept.
    held.clear()
    keep2, skipped2 = tracker.filter_victims([(ka, 10)], get_offload_group_idx)
    assert keep2 == [(ka, 10)] and skipped2 == 0
