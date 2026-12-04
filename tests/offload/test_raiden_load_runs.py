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
"""Raiden in-flight offload pacing (max_inflight_load_mib / _store_mib /
_load_runs connector keys); paced local loads also bounded by
the Raiden copies (host- and HBM-consecutive runs) they keep in flight."""

from unittest.mock import MagicMock

from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    _ctx,
    _Entry,
    _key,
    make_manager,
    seed_host_entries,
    sub_hashes,
)
from vllm_torchtpu.offload.raiden_store import (
    _dma_order,
    _prefix_within_runs,
    _QueuedLoad,
    _run_starts,
)


def test_run_starts_needs_both_sides_consecutive():
    assert _run_starts([4, 5, 6, 9, 10], [0, 1, 3, 4, 5]) == [
        True,
        False,
        True,
        True,
        False,
    ]
    # Unknown host blocks (-1): the device side alone decides.
    assert _run_starts([1, 2, 4], [-1, -1, -1]) == [True, False, True]


def test_prefix_within_runs():
    starts = [True, False, True, False, True, True]
    assert _prefix_within_runs(starts, 6, 1) == 2
    assert _prefix_within_runs(starts, 6, 2) == 4
    assert _prefix_within_runs(starts, 3, 2) == 3
    assert _prefix_within_runs(starts, 6, 10) == 6
    # At least one pair, whatever the room.
    assert _prefix_within_runs([True, True], 2, 1) == 1


def test_dma_order_returns_host_ids_sorted():
    hashes, dev, host = _dma_order([b"a", b"b", b"c"], [7, 8, 9], [5, 3, 4])
    assert hashes == [b"b", b"c", b"a"] and dev == [8, 9, 7] and host == [3, 4, 5]


def _queue(m, device_ids, host_ids):
    hashes = [bytes([i]) for i in range(len(device_ids))]
    for h in hashes:  # resident and pinned, as prepare_load leaves them
        m._store.entries[h] = _Entry(status=FakeBlockStatus.HOST, pin_count=1)
    starts = _run_starts(device_ids, host_ids) if m._max_inflight_load_runs else []
    m._queued_loads.append(_QueuedLoad(MagicMock(), hashes, device_ids, starts))
    return hashes


def _loads(store):
    return [c.args[0] for c in store.calls if c.name == "load"]


def test_runs_bound_cuts_pieces_at_copy_boundaries():
    store = FakeKVCacheStore()
    m = make_manager(store, max_inflight_load_sub_blocks=100, max_inflight_load_runs=2)
    # Runs: [0, 1] [2] [3, 4, 5] by the scattered host side.
    hashes = _queue(m, [10, 11, 12, 13, 14, 15], [0, 1, 7, 20, 21, 22])
    m._launch_queued_loads()
    assert _loads(store) == [hashes[:3]]
    assert m._inflight_run_starts == {hashes[0], hashes[2]}
    # The first copy lands: one more run fits.
    m._inflight_loads.difference_update(hashes[:2])
    m._inflight_run_starts.discard(hashes[0])
    m._launch_queued_loads()
    assert _loads(store)[-1] == hashes[3:]
    assert not m._queued_loads


def test_runs_bound_off_keeps_sub_block_pacing():
    store = FakeKVCacheStore()
    m = make_manager(store, max_inflight_load_sub_blocks=4)
    assert m._max_inflight_load_runs == 0
    hashes = _queue(m, [10, 11, 12, 13, 14, 15], [0, 1, 7, 20, 21, 22])
    m._launch_queued_loads()
    assert _loads(store) == [hashes[:4]]
    assert not m._inflight_run_starts


def test_keys_default_off():
    from vllm_torchtpu.offload.raiden_store import HostStoreTuning

    tuning = HostStoreTuning.from_extra_config({})
    assert tuning.max_inflight_load_mib == 0
    assert tuning.max_inflight_store_mib == 0
    assert tuning.max_inflight_load_runs == 0
    tuning = HostStoreTuning.from_extra_config(
        {
            "max_inflight_load_mib": 128,
            "max_inflight_store_mib": "16",
            "max_inflight_load_runs": "12",
        }
    )
    assert (
        tuning.max_inflight_load_mib,
        tuning.max_inflight_store_mib,
        tuning.max_inflight_load_runs,
    ) == (128, 16, 12)


def test_unpaced_load_launches_at_once():
    store = FakeKVCacheStore()
    m = make_manager(store)
    key = _key(1)
    seed_host_entries(store, key)
    m.prepare_load([key], _ctx())
    m.submit_load_job(1, [key], [5], "req")
    assert _loads(store) == [sub_hashes(key)]
    assert not m._queued_loads


def test_paced_load_lands_over_several_polls():
    store = FakeKVCacheStore()
    m = make_manager(store, max_inflight_load_sub_blocks=2)
    key = _key(1)
    seed_host_entries(store, key)
    m.prepare_load([key], _ctx())
    m.submit_load_job(1, [key], [5], "req")
    first = sub_hashes(key)[:2]
    assert _loads(store) == [first]
    assert m.is_job_launched(1)
    store.complete_load(first)
    assert m.poll_finished_jobs() == []
    assert _loads(store)[-1] == sub_hashes(key)[2:]
    store.complete_load(sub_hashes(key)[2:])
    (finished,) = m.poll_finished_jobs()
    assert finished.job_id == 1 and finished.success
    assert not m.has_pending_work()


def test_paced_store_runs_as_pieces_and_finishes_once():
    store = FakeKVCacheStore()
    # 4 sub-blocks per key: one key per piece.
    m = make_manager(store, max_inflight_store_sub_blocks=4)
    keys = [_key(1), _key(2)]
    m.prepare_store(keys, _ctx())
    m.submit_store_job(9, keys, [3, 2])
    saves = [c.args[0] for c in store.calls if c.name == "save"]
    # Device-block order: block 2 (key 2) first; the second piece waits.
    assert saves == [sub_hashes(keys[1])]
    assert m.is_job_launched(9) and m.has_pending_work()
    store.complete_save(saves[0])
    assert m.poll_finished_jobs() == []
    saves = [c.args[0] for c in store.calls if c.name == "save"]
    assert saves[-1] == sub_hashes(keys[0])
    store.complete_save(saves[-1])
    (finished,) = m.poll_finished_jobs()
    assert finished.job_id == 9 and finished.success
    assert not m.has_pending_work()


def test_drain_cancels_queued_store_pieces():
    store = FakeKVCacheStore()
    m = make_manager(store, max_inflight_store_sub_blocks=4)
    keys = [_key(1), _key(2)]
    m.prepare_store(keys, _ctx())
    m.submit_store_job(9, keys, [2, 3])
    (save,) = [c.args[0] for c in store.calls if c.name == "save"]
    store.complete_save(save)
    (finished,) = m.drain_jobs({9})
    # The unlaunched piece never stored: the job fails, its key is re-offered.
    assert finished.job_id == 9 and not finished.success
    assert keys[1] not in m._inflight_store_keys
    assert not m.has_pending_work()


def test_runs_bound_through_submit_and_poll():
    # Three keys on non-consecutive device blocks: three Raiden copies; at
    # most two in flight. The bound frees as copies land through polling.
    store = FakeKVCacheStore()
    m = make_manager(store, max_inflight_load_sub_blocks=100, max_inflight_load_runs=2)
    keys = [_key(i) for i in range(3)]
    for key in keys:
        seed_host_entries(store, key)
    m.prepare_load(keys, _ctx())
    m.submit_load_job(1, keys, [10, 12, 14], "req")
    first = sub_hashes(keys[0]) + sub_hashes(keys[1])
    assert _loads(store) == [first]
    assert len(m._inflight_run_starts) == 2
    store.complete_load(first)
    assert m.poll_finished_jobs() == []
    assert _loads(store)[-1] == sub_hashes(keys[2])
    assert len(m._inflight_run_starts) == 1
    store.complete_load(sub_hashes(keys[2]))
    (finished,) = m.poll_finished_jobs()
    assert finished.job_id == 1 and finished.success
    assert not m._inflight_run_starts
    assert not m.has_pending_work()


def test_unpaced_store_ignores_the_store_bound():
    # A late store (paced=False) launches whole even with saves paced, so
    # the same step's drain waits for it instead of cancelling queued pieces.
    store = FakeKVCacheStore()
    m = make_manager(store, max_inflight_store_sub_blocks=4)
    keys = [_key(1), _key(2)]
    m.prepare_store(keys, _ctx())
    m.submit_store_job(9, keys, [2, 3], paced=False)
    (save,) = [c.args[0] for c in store.calls if c.name == "save"]
    assert sorted(save) == sorted(sub_hashes(keys[0]) + sub_hashes(keys[1]))
    store.complete_save(save)
    (finished,) = m.drain_jobs({9})
    assert finished.job_id == 9 and finished.success
    assert not m.has_pending_work()
