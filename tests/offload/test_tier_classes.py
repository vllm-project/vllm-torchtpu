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
"""Host tier in size classes (VLLM_TPU_OFFLOAD_TIER_CLASSES), on CPU.

Covers offload/tier_classes.py and its connector wiring:

- Plan construction: grouping by kind and per-worker regions, capacity splits,
  and refusals.
- Routing & lifecycle: lookup, touch, prepare, victim store, request lifecycle
  forwarding, and merged ``key_sources``.
- Split jobs & pins: multi-class completion, sibling failure pin safety, partial
  prepare unwind, refused launch, finer device rows, and drain timeout.
- Non-cacheable group indexing in ``_tier_worker``.
"""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.kv_offload.base import ReqContext, make_offload_key

from tests.offload.test_raiden_store_offload import (
    FAKE_STORE_TYPES,
    FakeBlockStatus,
    FakeKVCacheStore,
    _Entry,
)

PAGE = 3200 * 1024
KEY_ROW = 409_600

# Groups of the served model (tests/runner fixtures): GDN A, B, C, PLE, main KV,
# compressed keys.
GDN_A, GDN_B, GDN_C, PLE, MAIN, KEYS = range(6)


def _ctx(req_id="req"):
    return ReqContext(req_id=req_id)


def _key(n, group):
    return make_offload_key(b"hash_%04d" % n, group)


def _sub(key):
    return bytes(key) + (0).to_bytes(4, "big")


def _resident(store, key):
    store.entries[_sub(key)] = _Entry(status=FakeBlockStatus.HOST)


# -- the composite manager over fake stores ------------------------------------------


def _tier(keys_rows_per_page=1, token_blocks=16, checkpoints=8):
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass(
            "keys",
            1,
            "keys",
            (KEYS,),
            one,
            100 // keys_rows_per_page,
            keys_rows_per_page,
        ),
        TierClass("gdn-ab", 2, "gdn", (GDN_A, GDN_B), one, 100),
        TierClass("gdn-c", 3, "gdn", (GDN_C,), one, 100),
        TierClass("ple", 4, "ple", (PLE,), one, 100),
    )
    plan = TierPlan(
        classes, budget=0, ratio=2.0, token_blocks=token_blocks, checkpoints=checkpoints
    )
    stores = {c.name: FakeKVCacheStore() for c in classes}
    managers = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=plan.capacity(c),
            offload_logical_blocks_capacity=plan.capacity(c),
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=0,
            raiden_job_name=f"test-{c.name}",
            device_row_stride=c.rows_per_page,
            track_held=True,
            store=stores[c.name],
            store_types=FAKE_STORE_TYPES,
        )
        for c in classes
    ]
    return TieredOffloadingManager(plan, managers), stores


def _hashes_by_store(stores, name):
    return {
        store_name: [h for call in store.calls_named(name) for h in call.args[0]]
        for store_name, store in stores.items()
    }


def test_routes_each_key_to_its_class_by_group():
    tier, stores = _tier()
    by_group = {g: _key(g, g) for g in (MAIN, KEYS, GDN_A, GDN_B, GDN_C, PLE)}
    owner = {
        MAIN: "main",
        KEYS: "keys",
        GDN_A: "gdn-ab",
        GDN_B: "gdn-ab",
        GDN_C: "gdn-c",
        PLE: "ple",
    }
    for group, key in by_group.items():
        _resident(stores[owner[group]], key)

    for group, key in by_group.items():
        before = {n: len(s.calls_named("lookup")) for n, s in stores.items()}
        assert tier.lookup(key, _ctx()).name == "HIT"
        after = {n: len(s.calls_named("lookup")) for n, s in stores.items()}
        assert {n for n in stores if after[n] != before[n]} == {owner[group]}

    # touch: lookup + release in the owning store only, with only its keys.
    for store in stores.values():
        store.calls.clear()
    tier.touch(list(by_group.values()), _ctx())
    released = _hashes_by_store(stores, "release")
    assert released == {
        "main": [_sub(by_group[MAIN])],
        "keys": [_sub(by_group[KEYS])],
        "gdn-ab": [_sub(by_group[GDN_A]), _sub(by_group[GDN_B])],
        "gdn-c": [_sub(by_group[GDN_C])],
        "ple": [_sub(by_group[PLE])],
    }

    # host_resident_prefix walks the classes in key order and stops at the first miss.
    missing = _key(99, KEYS)
    run = [_key(10, MAIN), _key(11, MAIN), missing, _key(12, MAIN)]
    for k in (run[0], run[1], run[3]):
        _resident(stores["main"], k)
    assert tier.host_resident_prefix(run) == 2

    # prepare_store keeps the job's order and marks each key in flight in its class.
    fresh = [_key(20, KEYS), _key(20, MAIN), _key(20, GDN_C), _key(21, MAIN)]
    out = tier.prepare_store(fresh, _ctx())
    assert out.keys_to_store == fresh and out.store_spec.keys == fresh
    assert tier.managers[0]._inflight_store_keys == {fresh[1], fresh[3]}
    assert tier.managers[1]._inflight_store_keys == {fresh[0]}
    assert tier.managers[3]._inflight_store_keys == {fresh[2]}
    tier.on_store_job_cancelled(fresh)
    assert not any(m._inflight_store_keys for m in tier.managers)

    # the victim path: resident keys are not stored again, the rest is, in order.
    tier.set_victim_mode(True)
    assert tier.prepare_store(fresh, _ctx()).keys_to_store == []
    victims = [by_group[KEYS], _key(30, KEYS), _key(30, PLE), by_group[MAIN]]
    assert tier.prepare_victim_store(victims) == [victims[1], victims[2]]

    # evictions come back through each class's callback.
    stores["keys"].simulate_evict([_sub(by_group[KEYS])])
    (event,) = tier.take_events()
    assert event.keys == [by_group[KEYS]]


def test_a_store_job_ends_when_every_child_does():
    tier, stores = _tier()
    keys = [_key(1, MAIN), _key(1, GDN_A), _key(1, GDN_B), _key(2, MAIN), _key(1, PLE)]
    ids = [10, 11, 12, 13, 14]
    tier.submit_store_job(5, keys, ids)
    inserted = {
        n: [
            (h, sl.device_block_id)
            for call in s.calls_named("insert")
            for h, sl in zip(call.args[0], call.args[1])
        ]
        for n, s in stores.items()
    }
    assert inserted == {
        "main": [(_sub(keys[0]), 10), (_sub(keys[3]), 13)],
        "keys": [],
        "gdn-ab": [(_sub(keys[1]), 11), (_sub(keys[2]), 12)],
        "gdn-c": [],
        "ple": [(_sub(keys[4]), 14)],
    }
    stores["main"].complete_save([_sub(keys[0]), _sub(keys[3])])
    stores["gdn-ab"].complete_save([_sub(keys[1]), _sub(keys[2])])
    assert tier.poll_finished_jobs() == [] and tier.is_job_launched(5)
    stores["ple"].complete_save([_sub(keys[4])])
    (done,) = tier.poll_finished_jobs()
    assert (done.job_id, done.op.value, done.success) == (5, "store", True)
    assert not tier.is_job_launched(5) and not tier.has_pending_work()
    # every pin the children took was spent by their saves
    assert not any(s.pinned_hashes() for s in stores.values())
    held = {c.name: m.held_stats()[0] for c, m in zip(tier.classes, tier.managers)}
    assert held == {"main": 2, "keys": 0, "gdn-ab": 2, "gdn-c": 0, "ple": 1}
    line = tier.telemetry_line(now=1000.0)
    assert (
        "tier[main] held=2/16 stored=2 evicted=0" in line
        and "tier[ple] held=1/8" in line
    )
    stores["main"].simulate_evict([_sub(keys[0])])
    line = tier.telemetry_line(now=1060.0)
    assert (
        "tier[main] held=1/16 stored=2 evicted=1 stores_per_min=0 evictions_per_min=1"
        in line
    )


def test_a_load_job_ends_when_every_child_does():
    tier, stores = _tier()
    keys = [_key(1, MAIN), _key(1, KEYS), _key(1, GDN_C)]
    for k, n in zip(keys, ("main", "keys", "gdn-c")):
        _resident(stores[n], k)
    spec = tier.prepare_load(keys, _ctx("r1"))
    assert spec.pinned and spec.keys == keys
    tier.submit_load_job(6, spec.keys, [21, 22, 23], "r1", pinned=spec.pinned)
    loads = {
        n: [c.args for c in s.calls_named("load")]
        for n, s in stores.items()
        if s.calls_named("load")
    }
    assert loads == {
        "main": [([_sub(keys[0])], [21])],
        "keys": [([_sub(keys[1])], [22])],
        "gdn-c": [([_sub(keys[2])], [23])],
    }
    stores["main"].complete_load([_sub(keys[0])])
    stores["gdn-c"].complete_load([_sub(keys[2])])
    assert tier.poll_finished_jobs() == []
    stores["keys"].complete_load([_sub(keys[1])])
    (done,) = tier.poll_finished_jobs()
    assert (done.job_id, done.success, done.req_id, done.failed_device_block_ids) == (
        6,
        True,
        "r1",
        [],
    )
    assert not any(s.pinned_hashes() for s in stores.values())


# -- the four pin cases of a split job
# --------------------------------------------------


def test_sibling_failure_keeps_another_requests_pin_on_a_finished_childs_key():
    # A load: the main child lands, a second request pins its key, the keys child fails.
    tier, stores = _tier()
    a, b = _key(1, MAIN), _key(1, KEYS)
    _resident(stores["main"], a)
    _resident(stores["keys"], b)
    spec = tier.prepare_load([a, b], _ctx("r1"))
    tier.submit_load_job(7, spec.keys, [11, 12], "r1")
    stores["main"].complete_load([_sub(a)])
    assert tier.poll_finished_jobs() == []
    assert tier.prepare_load([a], _ctx("r2")).pinned
    assert stores["main"].entries[_sub(a)].pin_count == 1
    releases = len(stores["main"].calls_named("release"))
    stores["keys"].complete_load([_sub(b)], success=False)
    (done,) = tier.poll_finished_jobs()
    assert not done.success and done.failed_device_block_ids == [11, 12]
    assert stores["main"].entries[_sub(a)].pin_count == 1  # r2's pin is still held
    assert len(stores["main"].calls_named("release")) == releases
    assert (
        stores["keys"].pinned_hashes() == {}
    )  # the failed child gave back its own pin

    # A store: the main save lands, a second request pins it, the keys save fails twice.
    a, b = _key(2, MAIN), _key(2, KEYS)
    tier.submit_store_job(8, [a, b], [21, 22])
    stores["main"].complete_save([_sub(a)])
    assert tier.poll_finished_jobs() == []
    assert tier.prepare_load([a], _ctx("r3")).pinned
    stores["keys"].complete_save([_sub(b)], success=False)
    assert tier.poll_finished_jobs() == []  # the keys child retries its save
    stores["keys"].complete_save([_sub(b)], success=False)
    (done,) = tier.poll_finished_jobs()
    assert (done.job_id, done.success) == (8, False)
    assert stores["main"].entries[_sub(a)].pin_count == 1
    # a host entry the successful child wrote stays
    assert stores["main"].entries[_sub(a)].status == FakeBlockStatus.HOST_AND_HBM


def test_prepare_that_fails_part_way_gives_back_only_its_own_pins():
    tier, stores = _tier()
    a, b = _key(3, MAIN), _key(3, KEYS)
    _resident(stores["main"], a)  # the keys class lost its entry after the lookup
    assert tier.prepare_load([a], _ctx("r0")).pinned  # another request's pin
    spec = tier.prepare_load([a, b], _ctx("r1"))
    assert not spec.pinned and spec.keys == [a, b]
    assert stores["main"].entries[_sub(a)].pin_count == 1
    assert stores["keys"].pinned_hashes() == {}
    tier.submit_load_job(9, spec.keys, [31, 32], "r1", pinned=spec.pinned)
    (done,) = tier.poll_finished_jobs()
    assert not done.success and done.failed_device_block_ids == [31, 32]
    assert not any(s.calls_named("load") for s in stores.values())
    assert not tier.is_job_launched(9)


def test_a_refused_launch_leaves_the_parent_waiting_for_the_child_in_flight():
    tier, stores = _tier()
    a, b = _key(4, MAIN), _key(4, KEYS)
    _resident(stores["main"], a)
    _resident(stores["keys"], b)
    stores["keys"].fail_load = True
    spec = tier.prepare_load([a, b], _ctx("r1"))
    tier.submit_load_job(10, spec.keys, [41, 42], "r1")
    assert tier.poll_finished_jobs() == [] and tier.is_job_launched(10)
    assert stores["keys"].pinned_hashes() == {}  # the refused child finalized itself
    assert (
        stores["main"].entries[_sub(a)].pin_count == 1
    )  # the running child still holds its pin
    stores["main"].complete_load([_sub(a)])
    (done,) = tier.poll_finished_jobs()
    assert not done.success and done.failed_device_block_ids == [41, 42]
    assert not any(s.pinned_hashes() for s in stores.values())

    # The same for a store whose keys child is refused at insert.
    c, d = _key(5, MAIN), _key(5, KEYS)
    stores["keys"].fail_insert = True
    tier.submit_store_job(11, [c, d], [51, 52])
    assert tier.poll_finished_jobs() == [] and tier.is_job_launched(11)
    stores["main"].complete_save([_sub(c)])
    (done,) = tier.poll_finished_jobs()
    assert (done.job_id, done.success) == (11, False)


def test_a_failed_load_reports_every_scheduler_block_id_and_no_device_row():
    tier, stores = _tier(keys_rows_per_page=8)
    keys = [_key(1, MAIN), _key(1, KEYS), _key(2, MAIN), _key(2, KEYS)]
    for k in keys:
        _resident(stores["keys" if k[-1] == KEYS else "main"], k)
    spec = tier.prepare_load(keys, _ctx("r1"))
    tier.submit_load_job(12, spec.keys, [3, 7, 5, 9], "r1")
    # Only the keys class's call into Raiden sees the device rows (8b).
    (keys_load,) = stores["keys"].calls_named("load")
    assert keys_load.args == ([_sub(keys[1]), _sub(keys[3])], [56, 72])
    (main_load,) = stores["main"].calls_named("load")
    assert main_load.args == ([_sub(keys[0]), _sub(keys[2])], [3, 5])
    stores["keys"].complete_load([_sub(keys[1]), _sub(keys[3])])
    stores["main"].complete_load([_sub(keys[0])], success=False)
    stores["main"].complete_load([_sub(keys[2])])
    (done,) = tier.poll_finished_jobs()
    assert not done.success and done.failed_device_block_ids == [3, 7, 5, 9]

    # A store in the keys class inserts and saves device row 8b too, and succeeds.
    k = _key(3, KEYS)
    tier.submit_store_job(13, [k], [6])
    (insert,) = stores["keys"].calls_named("insert")
    assert insert.args[1][0].device_block_id == 48
    stores["keys"].complete_save([_sub(k)])
    (done,) = tier.poll_finished_jobs()
    assert done.success


def test_a_child_that_never_completes_times_out_the_drain(monkeypatch):
    from vllm_torchtpu.offload import raiden_store

    monkeypatch.setattr(raiden_store, "_DRAIN_TIMEOUT_S", 0.02)
    tier, stores = _tier()
    a, b = _key(6, MAIN), _key(6, KEYS)
    tier.submit_store_job(14, [a, b], [61, 62])
    stores["main"].complete_save([_sub(a)])
    assert tier.drain_jobs({14}) == []
    assert tier.is_job_launched(14)
    assert tier.managers[1]._admissions[14].poisoned
    # once the stuck transfer resolves, the parent ends as a failure
    stores["keys"].complete_save([_sub(b)])
    (done,) = tier.poll_finished_jobs()
    assert (done.job_id, done.success) == (14, False)


def test_build_tier_plan_groups_capacities_and_refusals():
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        KVCacheTensor,
    )

    from vllm_torchtpu.offload.tier_classes import build_tier_plan

    spec = NS(page_size_bytes=PAGE)

    def _worker_cfg(layers_by_group, region_layers):
        pool_bytes = 10 * PAGE
        return KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=pool_bytes * len(region_layers),
                    layers=layers,
                    layer_stride=0,
                    block_stride=PAGE,
                )
                for layers in region_layers
            ],
            kv_cache_groups=[
                KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec)
                for names in layers_by_group
            ],
        )

    # Two workers: worker 0 holds main/keys/gdn_a/gdn_b/ple; worker 1 holds main/gdn_c.
    w0 = _worker_cfg(
        [["gdn_a0"], ["gdn_b0"], [], ["ple0"], ["main0"], ["keys0"]],
        [["gdn_a0", "gdn_b0", "ple0", "main0", "keys0"]],
    )
    w1 = _worker_cfg(
        [[], [], ["gdn_c0"], [], ["main1"], ["keys1"]],
        [["gdn_c0", "main1", "keys1"]],
    )
    kinds = {
        "main0": "main",
        "main1": "main",
        "keys0": "keys",
        "keys1": "keys",
        "gdn_a0": "gdn",
        "gdn_b0": "gdn",
        "gdn_c0": "gdn",
        "ple0": "ple",
    }

    def kind_of(_spec, names):
        return kinds[names[0]]

    plan = build_tier_plan(
        [w0, w1],
        [GDN_A, GDN_B, GDN_C, PLE, MAIN, KEYS],
        kind_of,
        budget=100 * PAGE,
        ratio=2.0,
        key_row_bytes=KEY_ROW,
    )
    by_name = {c.name: c for c in plan.classes}
    assert set(by_name) == {"main", "keys", "gdn-ab", "gdn-c", "ple"}
    assert by_name["gdn-ab"].groups == (GDN_A, GDN_B)
    assert by_name["keys"].rows_per_page == PAGE // KEY_ROW
    assert plan.token_blocks >= 1 and plan.checkpoints >= 1
    assert sum(plan.capacity(c) * c.bytes_per_entry for c in plan.classes) <= 100 * PAGE

    with pytest.raises(ValueError, match="must be positive"):
        build_tier_plan([w0, w1], [MAIN], kind_of, budget=100 * PAGE, ratio=0.0)
    with pytest.raises(ValueError, match="leaves no entry"):
        build_tier_plan([w0, w1], [MAIN, PLE], kind_of, budget=PAGE, ratio=2.0)


def test_prepare_load_merges_key_sources_and_forwards_request_lifecycle():
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    tier, stores = _tier()
    a, b = _key(1, MAIN), _key(1, KEYS)
    _resident(stores["main"], a)
    _resident(stores["keys"], b)

    ctx = _ctx("req-life")
    tier.on_new_request(ctx)
    assert all("req-life" in m._live_req_ids for m in tier.managers)

    spec = tier.prepare_load([a, b], ctx)
    assert spec.pinned
    assert spec.key_sources == {
        a: ((CacheHitSource.HOST, 1),),
        b: ((CacheHitSource.HOST, 1),),
    }

    tier.on_request_finished(ctx)
    assert all("req-life" not in m._live_req_ids for m in tier.managers)


def test_tiered_fp4_slots_and_run_fp4_sync(monkeypatch):
    from vllm_torchtpu.offload import fp4, raiden_connector
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass("gdn", 1, "gdn", (GDN_A,), one, 100),
        TierClass("ple", 2, "ple", (PLE,), one, 100),
    )
    plan = TierPlan(classes, budget=0, ratio=2.0, token_blocks=8, checkpoints=4)
    stores = {c.name: FakeKVCacheStore() for c in classes}
    managers = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=plan.capacity(c),
            offload_logical_blocks_capacity=plan.capacity(c),
            device_block_size_factor=1,
            world_size=1,
            raiden_controller_port=0,
            raiden_job_name=f"test-{c.name}",
            track_held=True,
            store=stores[c.name],
            store_types=FAKE_STORE_TYPES,
        )
        for c in classes
    ]
    # Non-zero offset for gdn verifies global->local slot translation.
    tier = TieredOffloadingManager(
        plan, managers, fp4_slots={"main": (0, 2), "gdn": (2, 2)}
    )
    assert tier.fp4_total_by_kind() == {"main": 2, "gdn": 2}
    m1, m2, g1, p1 = _key(1, MAIN), _key(2, MAIN), _key(1, GDN_A), _key(1, PLE)

    # Store binding uses local staging slots (not pool blocks) and refuses when full.
    slots = tier.fp4_bind_store(10, [m1, m2])
    assert slots is not None and len(slots) == 2
    assert tier.fp4_bind_store(11, [_key(3, MAIN)]) is None
    tier.submit_store_job(10, [m1, m2], [20, 21])
    insert_call = stores["main"].calls_named("insert")[-1]
    assert [b.device_block_id for b in insert_call.args[1]] == slots
    stores["main"].complete_save([_sub(m1), _sub(m2)])
    (done,) = tier.poll_finished_jobs()
    assert done.success and tier.fp4_free_by_kind() == {"main": 2, "gdn": 2}

    # GDN store with non-zero global offset passes local slots [0] to stores["gdn"].
    g_slots = tier.fp4_bind_store(15, [g1])
    assert g_slots is not None and g_slots[0] in (2, 3)
    tier.submit_store_job(15, [g1], [40])
    g_insert = stores["gdn"].calls_named("insert")[-1]
    assert [b.device_block_id for b in g_insert.args[1]] == [g_slots[0] - 2]
    stores["gdn"].complete_save([_sub(g1)])
    (done,) = tier.poll_finished_jobs()
    assert done.success and tier.fp4_free_by_kind() == {"main": 2, "gdn": 2}

    # Load into FP4 classes lands in local staging slots and emits dequant pairs.
    _resident(stores["ple"], p1)
    spec = tier.prepare_load([m1, g1, p1], _ctx("r1"))
    assert spec.pinned
    tier.submit_load_job(12, spec.keys, [30, 31, 32], "r1")
    m_load = stores["main"].calls_named("load")[-1]
    g_load = stores["gdn"].calls_named("load")[-1]
    assert m_load.args[1] in ([0], [1])
    assert g_load.args[1] in ([0], [1])
    stores["main"].complete_load([_sub(m1)])
    stores["gdn"].complete_load([_sub(g1)])
    stores["ple"].complete_load([_sub(p1)])
    (done,) = tier.poll_finished_jobs()
    assert done.success
    dequant, release = tier.take_fp4_dequant()
    assert len(dequant) == 2 and {b for _, b in dequant} == {30, 31}
    assert sorted(release) == sorted(s for s, _ in dequant)
    tier.fp4_give(release)
    assert tier.fp4_free_by_kind() == {"main": 2, "gdn": 2}

    # Multi-kind load where gdn has no free slot unwinds gdn and releases main's slot.
    held_g = tier.fp4_bind_store(16, [_key(9, GDN_A), _key(10, GDN_A)])
    assert held_g is not None and tier.fp4_free_by_kind()["gdn"] == 0
    spec_ns = tier.prepare_load([m1, g1], _ctx("r-ns"))
    assert spec_ns.pinned
    tier.submit_load_job(17, spec_ns.keys, [50, 51], "r-ns")
    assert tier.fp4_counts["load_no_slot_gdn"] == 1
    stores["main"].complete_load([_sub(m1)])
    (done_ns,) = tier.poll_finished_jobs()
    assert not done_ns.success
    assert tier.fp4_free_by_kind()["main"] == 2
    tier.fp4_unbind(16)
    assert tier.fp4_free_by_kind() == {"main": 2, "gdn": 2}

    # Failed child in an FP4 load releases its staging slots.
    spec_fail = tier.prepare_load([m1], _ctx("r-fail"))
    assert spec_fail.pinned
    tier.submit_load_job(18, spec_fail.keys, [60], "r-fail")
    stores["main"].complete_load([_sub(m1)], success=False)
    (done_f,) = tier.poll_finished_jobs()
    assert not done_f.success
    assert tier.fp4_free_by_kind() == {"main": 2, "gdn": 2}

    # _run_fp4 must dispatch deferred writes before recording the fence event.
    events = []
    pool_t = torch.zeros(1)
    stage_t = torch.zeros(1)
    fake_t = NS(
        owns=lambda s: 0 <= s < 2,
        staging={0: stage_t},
        pools={0: pool_t},
        quantize=lambda pairs: events.append(("quant", list(pairs))),
        dequantize=lambda pairs: events.append(("dequant", list(pairs))),
    )
    monkeypatch.setattr(fp4, "transcoders", lambda: [fake_t])
    monkeypatch.setattr(
        raiden_connector,
        "_enqueue_pool_writes",
        lambda ts: events.append(("sync", list(ts))),
    )
    monkeypatch.setattr(
        raiden_connector,
        "_record_fence_event",
        lambda: events.append(("event",)) or "evt",
    )
    conn = object.__new__(raiden_connector.TPURaidenOffloadingConnector)
    conn._get_connector_metadata = lambda: (
        raiden_connector.RaidenOffloadingConnectorMetadata(
            load_jobs={},
            store_jobs={},
            fp4_quant=[(5, 0)],
            fp4_dequant=[(1, 6)],
            fp4_token=42,
        )
    )
    conn._run_fp4()
    assert [e[0] for e in events] == ["quant", "dequant", "sync", "event"]
    assert events[2][1] == [stage_t, pool_t]
    assert conn._fp4_pending == [(42, "evt")]


def test_tier_worker_indexes_group_data_refs_by_offloading_group_id(monkeypatch):
    """A non-prefix-cacheable group at index 0 shifts group_data_refs indices relative
    to kv_cache_groups; _tier_worker must map refs by get_offloading_group_ids."""
    from vllm.distributed import parallel_state
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        KVCacheTensor,
    )
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
    )

    from vllm_torchtpu.offload import raiden_store
    from vllm_torchtpu.offload.tier_classes import TierClass, TierPlan

    # Group 0 is non-cacheable (excluded from group_data_refs); group 1 is offloaded.
    g1_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    g0_spec = NS(page_size_bytes=g1_spec.page_size_bytes, prefix_cacheable=False)
    pool_bytes = 4 * g1_spec.page_size_bytes
    kvc = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * pool_bytes,
                layers=["ring0", "main0"],
                layer_stride=pool_bytes,
                block_stride=g1_spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=["ring0"], kv_cache_spec=g0_spec),
            KVCacheGroupSpec(layer_names=["main0"], kv_cache_spec=g1_spec),
        ],
    )
    plan = TierPlan(
        (TierClass("main", 0, "main", (1,), ((1,),), g1_spec.page_size_bytes),),
        budget=0,
        ratio=1.0,
        token_blocks=4,
        checkpoints=1,
    )
    spec = object.__new__(raiden_store.TPURaidenStoreOffloadingSpec)
    spec.tier_plan = plan
    spec.kv_cache_config = kvc
    spec.vllm_config = NS()
    spec.device_block_size_factor = 1
    spec.store_server_ip = ""
    spec._controller_port_base = 27800
    spec._dp_rank_local = 0

    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(
                tensor=torch.zeros((4, g0_spec.page_size_bytes), dtype=torch.int8),
                page_size_bytes=g0_spec.page_size_bytes,
            ),
            CanonicalKVCacheTensor(
                tensor=torch.zeros((4, g1_spec.page_size_bytes), dtype=torch.int8),
                page_size_bytes=g1_spec.page_size_bytes,
            ),
        ],
        # Only group 1 is in get_offloading_group_ids -> length 1, not 2!
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=g1_spec.page_size_bytes)]
        ],
    )
    created = {}

    class _FakeWorker:
        def __init__(self, caches, **kwargs):
            self._device_tensors = [t.tensor for t in caches.tensors]
            created[kwargs["label"]] = (caches, kwargs)

    monkeypatch.setattr(parallel_state, "get_world_group", lambda: NS(rank_in_group=0))
    monkeypatch.setattr(raiden_store, "RaidenStoreOffloadingWorker", _FakeWorker)
    monkeypatch.setattr(raiden_store.envs, "VLLM_TPU_OFFLOAD_FP4", False)
    monkeypatch.setattr(raiden_store.envs, "VLLM_TPU_OFFLOAD_FP4_GDN", False)

    spec._tier_worker(kv_caches)
    assert list(created) == ["main"]
    assert len(created["main"][0].tensors) == 1


# -- exclusive restore (VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE) ------------------------------


class _EvictableFakeStore(FakeKVCacheStore):
    """FakeKVCacheStore with KVCacheStore.evict() for exclusive-restore tests."""

    def evict(self, block_hashes: list[bytes]) -> int:
        removed: list[bytes] = []
        for h in block_hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.pin_count == 0:
                del self.entries[h]
                removed.append(h)
        if removed and self.eviction_callback is not None:
            self.eviction_callback(removed)
        return len(removed)


def _evictable_tier():
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass("keys", 1, "keys", (KEYS,), one, 100),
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
            raiden_job_name=f"test-excl-{c.name}",
            track_held=True,
            store=stores[c.name],
            store_types=FAKE_STORE_TYPES,
        )
        for c in classes
    ]
    return TieredOffloadingManager(plan, managers), stores


def test_exclusive_restore_refuses_store_without_evict():
    tier, _ = _tier()
    with pytest.raises(ValueError, match="evict"):
        tier.managers[0].set_exclusive_restore(True)
    with pytest.raises(ValueError, match="evict"):
        tier.set_exclusive_restore(True)


def test_exclusive_restore_requires_victim_policy():
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    tier, _ = _evictable_tier()
    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = tier
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE"):
        sched._enable_exclusive_restore()


def test_exclusive_restore_single_store_evicts_landed_loads_as_discarded():
    from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

    store = _EvictableFakeStore()
    mgr = RaidenOffloadingManager(
        kernel_physical_blocks_capacity=16,
        offload_logical_blocks_capacity=16,
        device_block_size_factor=1,
        world_size=1,
        raiden_controller_port=0,
        raiden_job_name="test-excl-single",
        track_held=True,
        store=store,
        store_types=FAKE_STORE_TYPES,
    )
    mgr.set_victim_mode(True)
    mgr.set_exclusive_restore(True)

    a, b = _key(1, MAIN), _key(2, MAIN)
    mgr.submit_store_job(1, [a, b], [10, 11])
    store.complete_save([_sub(a), _sub(b)])
    assert len(mgr.poll_finished_jobs()) == 1
    assert mgr.held_stats()[:3] == (2, 2, 0)

    # Successful load evicts local copy and counts as discarded, not LRU evicted.
    spec = mgr.prepare_load([a], _ctx("r1"))
    assert spec.pinned
    mgr.submit_load_job(2, [a], [20], "r1", pinned=True)
    store.complete_load([_sub(a)])
    (done,) = mgr.poll_finished_jobs()
    assert done.success
    assert _sub(a) not in store.entries
    assert _sub(b) in store.entries
    assert mgr.held_stats()[:3] == (1, 2, 0)
    assert mgr.excl_stats() == {
        "calls": 1,
        "asked": 1,
        "evicted": 1,
        "abandoned": 0,
        "discarded": 1,
    }

    # Failed load keeps host copy intact.
    spec_b = mgr.prepare_load([b], _ctx("r2"))
    assert spec_b.pinned
    mgr.submit_load_job(3, [b], [21], "r2", pinned=True)
    store.complete_load([_sub(b)], success=False)
    (failed,) = mgr.poll_finished_jobs()
    assert not failed.success
    assert _sub(b) in store.entries
    assert mgr.excl_stats()["evicted"] == 1

    # Ordinary LRU eviction increments evicted, not discarded.
    store.simulate_evict([_sub(b)])
    assert mgr.held_stats()[:3] == (0, 2, 1)
    assert mgr.excl_stats()["discarded"] == 1


def test_exclusive_restore_tiered_defers_until_parent_verdict():
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    tier, stores = _evictable_tier()
    tier.set_victim_mode(True)
    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = tier
    sched._fence_pending = {}
    sched._victim = True
    sched._enable_exclusive_restore()

    a, b = _key(10, MAIN), _key(10, KEYS)
    tier.submit_store_job(1, [a, b], [1, 2])
    stores["main"].complete_save([_sub(a)])
    stores["keys"].complete_save([_sub(b)])
    assert len(tier.poll_finished_jobs()) == 1

    # Parent succeeds: main does not evict until keys also completes.
    spec = tier.prepare_load([a, b], _ctx("r-ok"))
    assert spec.pinned
    tier.submit_load_job(2, [a, b], [11, 12], "r-ok", pinned=True)
    stores["main"].complete_load([_sub(a)])
    assert tier.poll_finished_jobs() == []
    assert _sub(a) in stores["main"].entries
    assert tier.managers[0].excl_stats()["calls"] == 0

    stores["keys"].complete_load([_sub(b)])
    (done,) = tier.poll_finished_jobs()
    assert done.success
    assert _sub(a) not in stores["main"].entries
    assert _sub(b) not in stores["keys"].entries
    assert "discarded=1" in tier.telemetry_line(now=1000.0)
    assert "excl_restore=calls:2,asked:2,evicted:2,abandoned:0,discarded:2" in (
        sched.telemetry_line()
    )

    # Parent fails: main's deferred eviction is abandoned and host copy stays.
    a2, b2 = _key(20, MAIN), _key(20, KEYS)
    tier.submit_store_job(3, [a2, b2], [3, 4])
    stores["main"].complete_save([_sub(a2)])
    stores["keys"].complete_save([_sub(b2)])
    assert len(tier.poll_finished_jobs()) == 1

    spec2 = tier.prepare_load([a2, b2], _ctx("r-fail"))
    assert spec2.pinned
    tier.submit_load_job(4, [a2, b2], [13, 14], "r-fail", pinned=True)
    stores["main"].complete_load([_sub(a2)])
    assert tier.poll_finished_jobs() == []
    stores["keys"].complete_load([_sub(b2)], success=False)
    (done2,) = tier.poll_finished_jobs()
    assert not done2.success
    assert _sub(a2) in stores["main"].entries
    assert tier.managers[0].excl_stats()["abandoned"] == 1
    assert tier.managers[0].excl_stats()["evicted"] == 1


def test_scheduler_fp4_flow_multi_worker_acks_and_deferral():
    """Scheduler FP4 flow: victim splitting & slot exhaustion, load deferral on
    quantizing blocks, multi-worker ack gating, has_pending_push_work, and
    RaidenOffloadingWorkerMetadata.aggregate."""
    from collections import Counter
    from types import SimpleNamespace as NS

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingWorkerMetadata,
        TPURaidenOffloadingScheduler,
    )
    from vllm_torchtpu.offload.raiden_store import (
        RaidenLoadStoreSpec,
        RaidenOffloadingManager,
    )
    from vllm_torchtpu.offload.tier_classes import (
        TierClass,
        TieredOffloadingManager,
        TierPlan,
    )

    one = ((0,),)
    classes = (
        TierClass("main", 0, "main", (MAIN,), one, 100),
        TierClass("gdn", 1, "gdn", (GDN_A,), one, 100),
    )
    plan = TierPlan(classes, budget=0, ratio=2.0, token_blocks=8, checkpoints=4)
    stores = {c.name: FakeKVCacheStore() for c in classes}
    managers = [
        RaidenOffloadingManager(
            kernel_physical_blocks_capacity=plan.capacity(c),
            offload_logical_blocks_capacity=plan.capacity(c),
            device_block_size_factor=1,
            world_size=2,
            raiden_controller_port=0,
            raiden_job_name=f"test-sched-{c.name}",
            track_held=True,
            store=stores[c.name],
            store_types=FAKE_STORE_TYPES,
        )
        for c in classes
    ]
    tier = TieredOffloadingManager(
        plan, managers, fp4_slots={"main": (0, 2), "gdn": (2, 1)}
    )

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched.config = NS(num_workers=2)
    sched._raiden_manager = tier
    sched._staged = None
    sched._write_back = None
    sched._staged_rescue = False
    sched._fresh_block_ids = None
    sched._fence_pending = {}
    sched._victim = True
    sched._victim_min_age = 0
    sched._victim_groups = {MAIN, GDN_A}
    sched._fp4 = True
    sched._fp4_token = 0
    sched._fp4_pending = {}
    sched._fp4_busy = Counter()
    sched._fp4_victim_jobs = set()
    sched._fp4_deferred_loads = []
    sched._fp4_step_quant = []
    sched._fp4_step_victims = []
    next_id = iter(range(100, 200))
    sched._generate_job_id = lambda: next(next_id)

    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.offload.victim import Victim

    m1, m2 = _key(1, MAIN), _key(2, MAIN)
    # Victim tap yields 1 main key (fits) and 2 gdn keys (exceeds 1 gdn slot -> cancel).
    victims_step1 = [
        Victim(10, make_block_hash_with_group_id(b"hash_0001", MAIN), 0),
        Victim(20, make_block_hash_with_group_id(b"hash_0001", GDN_A), 0),
        Victim(21, make_block_hash_with_group_id(b"hash_0002", GDN_A), 0),
    ]
    sched._victim_tap = NS(
        step=1,
        take=lambda: list(victims_step1),
        advance=lambda: None,
    )
    # Also prepare a load into block 10 (currently quantizing!) for m2.
    _resident(stores["main"], m2)
    load_spec = tier.prepare_load([m2], _ctx("r-load"))
    assert load_spec.pinned

    import numpy as np

    load_job = NS(
        src_spec=RaidenLoadStoreSpec(keys=load_spec.keys, pinned=True),
        dst_spec=GPULoadStoreSpec(
            block_ids=np.array([10], dtype=np.int64),
            group_sizes=[1],
            block_indices=[0],
        ),
        req_id="r-load",
    )

    orig_build = OffloadingConnectorScheduler.build_connector_meta
    orig_has_pending = OffloadingConnectorScheduler.has_pending_push_work
    orig_update = OffloadingConnectorScheduler.update_connector_output
    try:
        OffloadingConnectorScheduler.build_connector_meta = (
            lambda _self, _so: OffloadingConnectorMetadata(
                load_jobs={50: load_job}, store_jobs={}
            )
        )
        OffloadingConnectorScheduler.has_pending_push_work = lambda _self: False
        OffloadingConnectorScheduler.update_connector_output = lambda _self, _out: None

        meta1 = sched.build_connector_meta(NS())
        assert meta1.fp4_token == 0
        assert len(meta1.fp4_quant) == 1 and meta1.fp4_quant[0][0] == 10
        assert sched.telemetry.get("fp4_victim_no_slot_gdn") == 2
        assert sched.telemetry.get("fp4_loads_deferred") == 1
        # Store has NOT been submitted yet (waiting for 2 worker acks).
        assert len(stores["main"].calls_named("insert")) == 0
        assert len(stores["main"].calls_named("load")) == 0
        assert sched.has_pending_push_work()

        # Worker metadata aggregation merges fp4_done across workers.
        w0 = RaidenOffloadingWorkerMetadata(fp4_done={0: 1})
        w1 = RaidenOffloadingWorkerMetadata(fp4_done={0: 1})
        agg = w0.aggregate(w1)
        assert agg.fp4_done == {0: 2}

        # First ack alone does NOT submit the victim store or unblock the load.
        sched.update_connector_output(NS(kv_connector_worker_meta=w0))
        assert len(stores["main"].calls_named("insert")) == 0
        assert len(stores["main"].calls_named("load")) == 0
        assert 0 in sched._fp4_pending

        # Second ack submits the victim store and unblocks the deferred load.
        sched.update_connector_output(NS(kv_connector_worker_meta=w1))
        assert 0 not in sched._fp4_pending
        assert len(stores["main"].calls_named("insert")) == 1
        assert len(stores["main"].calls_named("load")) == 1
        assert not sched._fp4_deferred_loads
        assert sched.has_pending_push_work()  # _fp4_victim_jobs still active

        # Complete victim store & load; next step drains them.
        stores["main"].complete_save([_sub(m1)])
        stores["main"].complete_load([_sub(m2)])
        victims_step1.clear()
        OffloadingConnectorScheduler.build_connector_meta = (
            lambda _self, _so: OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
        )
        meta2 = sched.build_connector_meta(NS())
        assert sched.telemetry.get("fp4_victim_saved") == 1
        assert meta2.fp4_token == 1 and len(meta2.fp4_dequant) == 1
        assert meta2.fp4_dequant[0][1] == 10
        # Dequant slot is still held until both workers ack token 1.
        assert tier.fp4_free_by_kind()["main"] == 1
        sched.update_connector_output(
            NS(kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(fp4_done={1: 1}))
        )
        assert tier.fp4_free_by_kind()["main"] == 1
        sched.update_connector_output(
            NS(kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(fp4_done={1: 1}))
        )
        assert tier.fp4_free_by_kind()["main"] == 2
        assert not sched.has_pending_push_work()
    finally:
        OffloadingConnectorScheduler.build_connector_meta = orig_build
        OffloadingConnectorScheduler.has_pending_push_work = orig_has_pending
        OffloadingConnectorScheduler.update_connector_output = orig_update
