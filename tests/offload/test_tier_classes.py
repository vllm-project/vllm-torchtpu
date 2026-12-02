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

Covers offload/tier_classes.py and its wiring in the connector.

- Routing: every key reaches only its class's store, for lookup, touch, prepare and the
  victim path.
- A split job: one child a class, terminal when every launched child is, a success only
  if all are.
- The pin cases of a split job: another request's pin on a finished child's key survives
  a sibling's failure; a prepare that fails part way gives back only its own pins; a
  refused launch leaves the parent waiting for the child in flight; a failed load
  reports every scheduler block ID and no finer device row.
- Failure mode 3: a class missing its partner gives a shorter hit or none, on the served
  PP8 groups.
- Failure mode 10: a drain that times out stops the engine before the step's metadata
  ships.
- The model's plan: classes, regions by stage and capacities at the served geometry;
  registration takes each class's regions from the plan and refuses tensors that do not
  follow it.
- Scope refusals, and the flag off: the same single store and the same store calls as
  before.
"""

from types import SimpleNamespace as NS

import torch
from vllm.v1.kv_offload.base import ReqContext, make_offload_key

from tests.offload.test_raiden_store_offload import (
    FAKE_STORE_TYPES,
    FakeBlockStatus,
    FakeKVCacheStore,
    _Entry,
)

GiB = 1024**3
SERVED_PARTITION = "6,6,6,6,6,6,7,5"
# 464 GiB, the tier reference 5 runs.
SERVED_BUDGET = 498_216_206_336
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


# -- the served PP8 groups
# --------------------------------------------------------------


def _cpu_rows(region, first, count):
    rows = region.view(torch.uint8).reshape(-1, region.shape[-2] * region.shape[-1])
    return rows[first : first + count].numpy()


def test_check_digest_covers_only_the_bytes_a_class_moves():
    from vllm_torchtpu.offload.tier_check import TierCheck

    gen = torch.Generator().manual_seed(0)
    shape = (6, 8, 1, 4, 256)  # 6 blocks of 8 rows of 1,024 B
    regions = [
        torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen).view(
            torch.float8_e4m3fn
        )
        for _ in range(2)
    ]
    reads = []

    def reader(region, first, count):
        reads.append((first, count))
        return _cpu_rows(region, first, count)

    check = TierCheck(
        {"main": regions, "keys": regions}, {"main": 8192, "keys": 2048}, 0, reader
    )
    page = lambda r, b: regions[r].view(torch.uint8)[b].reshape(-1)  # noqa: E731
    check.run([("main", b"m", 1), ("keys", b"k", 2)], [])
    # a whole-page restore of block 1 into block 4: equal
    for r in range(2):
        page(r, 4).copy_(page(r, 1))
    # the keys class moves the leading 2,048 B only: restore those into block 5
    for r in range(2):
        page(r, 5)[:2048].copy_(page(r, 2)[:2048])
    check.run([], [("main", b"m", 4), ("keys", b"k", 5)])
    assert check.take_counts() == {"main": [1, 0, 0, 0], "keys": [1, 0, 0, 0]}
    assert (16, 2) in reads and (40, 2) in reads  # row 8b, 2 rows, for the keys class
    # one changed byte in what was moved, or the keys landing one row off
    page(1, 4)[5000] ^= 0xFF
    for r in range(2):
        page(r, 3)[1024:3072].copy_(page(r, 2)[:2048])
    check.run([], [("main", b"m", 4), ("keys", b"k", 3), ("keys", b"never", 0)])
    assert check.take_counts() == {"main": [1, 1, 0, 0], "keys": [1, 1, 1, 0]}


def test_check_forgets_a_saved_block_that_a_same_step_load_overwrites():
    """a victim's source block is also a load destination of the same
    step; the load can land before the workers read the block for the victim's
    digest. Such entries go out as block -1, the workers drop the key's digest, and
    the key's later restore counts as missing, not mismatched."""
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
    from vllm_torchtpu.offload.tier_check import TierCheck

    gen = torch.Generator().manual_seed(3)
    shape = (6, 8, 1, 4, 256)
    region = torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen).view(
        torch.float8_e4m3fn
    )
    page = lambda b: region.view(torch.uint8)[b].reshape(-1)  # noqa: E731
    check = TierCheck({"main": [region]}, {"main": 8192}, 0, _cpu_rows)
    saved_y = page(2).clone()  # Raiden saved victim Y from block 2 ...
    page(2).copy_(page(4))  # ... then this step's load of X landed in block 2
    sched = NS()
    stores = TPURaidenOffloadingScheduler._unhashable_as_forget(
        sched, [("main", b"y", 2), ("main", b"z", 3)], {2, 5}
    )
    assert stores == [("main", b"y", -1), ("main", b"z", 3)]
    assert sched._tier_check_unhashed == {"main": 1}
    check.run(stores, [])
    page(1).copy_(saved_y)  # Y restored, byte for byte, into block 1
    page(0).copy_(page(3))  # Z restored into block 0
    check.run([], [("main", b"y", 1), ("main", b"z", 0)])
    assert check.take_counts() == {"main": [1, 0, 1, 0]}  # Z compared, Y missing

    # Without the filter Y's digest would be of X's bytes: a false mismatch.
    unfiltered = TierCheck({"main": [region]}, {"main": 8192}, 0, _cpu_rows)
    page(2).copy_(page(4))
    unfiltered.run([("main", b"y", 2)], [])
    unfiltered.run([], [("main", b"y", 1)])
    assert unfiltered.take_counts() == {"main": [1, 1, 0, 0]}
