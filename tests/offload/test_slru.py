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
"""Unit and manager integration tests for scan-resistant host DRAM SLRU."""

from __future__ import annotations

from collections import OrderedDict

import pytest
from vllm.v1.kv_offload.base import OffloadKey

from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    _ctx,
    _group_key,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.offload.raiden_store import Admission, AdmissionOp
from vllm_torchtpu.offload.slru import (
    SlruTracker,
    normalize_evict_policy,
    validate_probation_frac,
)


class _BoundedLruStore(FakeKVCacheStore):
    """FakeKVCacheStore with bounded single-LRU eviction and real pin checks."""

    def __init__(self, cap_sub_blocks: int) -> None:
        super().__init__()
        self.cap_sub_blocks = cap_sub_blocks
        self.lru: OrderedDict[bytes, None] = OrderedDict()
        self._eviction_cb = None

    def set_eviction_callback(self, cb) -> None:
        self._eviction_cb = cb

    def _evict_if_needed(self, incoming: int) -> None:
        evicted: list[bytes] = []
        while len(self.entries) + incoming > self.cap_sub_blocks:
            victim = None
            for h in self.lru:
                entry = self.entries.get(h)
                if entry is not None and entry.pin_count == 0:
                    victim = h
                    break
            if victim is None:
                break
            self.lru.pop(victim, None)
            self.entries.pop(victim, None)
            evicted.append(victim)
        if evicted and self._eviction_cb is not None:
            self._eviction_cb(evicted)

    def insert(self, hashes, slices, on_host=False) -> bool:
        new_hashes = [h for h in hashes if h not in self.entries]
        self._evict_if_needed(len(new_hashes))
        ok = super().insert(hashes, slices, on_host=on_host)
        if ok:
            for h in hashes:
                self.lru[h] = None
                self.lru.move_to_end(h)
        return ok

    def release(self, hashes) -> None:
        super().release(hashes)
        for h in hashes:
            if h in self.entries:
                self.lru[h] = None
                self.lru.move_to_end(h)

    def commit_saves(self, hashes) -> None:
        done = set(hashes)
        self._saving = [h for h in self._saving if h not in done]
        for h in hashes:
            if h in self.entries:
                self.entries[h].status = FakeBlockStatus.HOST
                self.entries[h].pin_count = max(0, self.entries[h].pin_count - 1)

    def evict(self, hashes) -> int:
        evicted: list[bytes] = []
        for h in hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.pin_count == 0:
                self.entries.pop(h, None)
                self.lru.pop(h, None)
                evicted.append(h)
        if evicted and self._eviction_cb is not None:
            self._eviction_cb(evicted)
        return len(evicted)

    def demote(self, hashes) -> int:
        count = 0
        for h in hashes:
            entry = self.entries.get(h)
            if entry is not None and entry.pin_count == 0 and h in self.lru:
                self.lru.move_to_end(h, last=False)
                count += 1
        return count


def _commit_keys(
    mgr,
    store: _BoundedLruStore,
    jid: int,
    keys: list[OffloadKey],
    bids: list[int],
    factor: int,
):
    mgr.prepare_store(keys, _ctx())
    mgr.submit_store_job(jid, keys, bids)
    all_subs = [h for k in keys for h in sub_hashes(k, factor)]
    store.commit_saves(all_subs)
    mgr._finalize(mgr._admissions[jid])


def _exclusive_load_and_release(
    mgr,
    store: _BoundedLruStore,
    jid: int,
    keys: list[OffloadKey],
    bids: list[int],
    req_id: str,
    factor: int,
):
    ctx = _ctx(req_id)
    mgr.on_new_request(ctx)
    spec = mgr.prepare_load(keys, ctx)
    assert spec.pinned
    mgr.submit_load_job(jid, keys, bids, req_id, pinned=True)
    subs = [h for k in keys for h in sub_hashes(k, factor)]
    for h in subs:
        if h in store.entries:
            store.entries[h].pin_count = max(0, store.entries[h].pin_count - 1)
    store._loading = [h for h in store._loading if h not in set(subs)]
    mgr._finalize(mgr._admissions[jid])
    mgr.poll_finished_jobs()
    mgr.release_pending_exclusive([req_id])
    mgr.on_request_finished(ctx)


def _commit_key(mgr, store: _BoundedLruStore, jid: int, key, bid: int, factor: int):
    mgr.prepare_store([key], _ctx())
    mgr.submit_store_job(jid, [key], [bid])
    store.commit_saves(sub_hashes(key, factor))
    mgr._finalize(mgr._admissions[jid])


def test_slru_validation() -> None:
    assert normalize_evict_policy("") == "lru"
    assert normalize_evict_policy("  SLRU ") == "slru"
    with pytest.raises(ValueError):
        normalize_evict_policy("fifo")
    with pytest.raises(ValueError):
        normalize_evict_policy("slru_all")
    assert validate_probation_frac(0.30) == pytest.approx(0.30)
    with pytest.raises(ValueError):
        validate_probation_frac(0.0)
    with pytest.raises(ValueError):
        validate_probation_frac(1.0)


def test_slru_tracker_protects_reused_keys_from_cold_scan() -> None:
    tracker = SlruTracker(capacity=6, probation_frac=0.33)
    assert tracker.protected_cap == 4

    tracker.record_insert("w0")
    tracker.record_insert("w1")
    assert not tracker.is_protected("w0")
    assert tracker.record_hit("w0") is True
    assert tracker.record_hit("w1") is True
    assert tracker.is_protected("w0") and tracker.is_protected("w1")

    for i in range(4):
        tracker.record_insert(f"c{i}")

    rescued = tracker.rescue_candidates(needed=2)
    assert rescued == ["w0", "w1"]
    # When all probation keys are excluded, no victim exists so rescue skips.
    assert (
        tracker.rescue_candidates(needed=2, exclude={f"c{i}" for i in range(4)}) == []
    )
    for k in rescued:
        tracker.mark_rescued(k)
    assert tracker.stats().rescues == 2
    assert tracker.rescue_candidates(needed=2) == []


def test_slru_tracker_demotes_oldest_protected_not_rescued_order() -> None:
    tracker = SlruTracker(capacity=5, probation_frac=0.40)
    assert tracker.protected_cap == 3
    for k in ("a", "b", "c"):
        tracker.record_insert(k)
        tracker.record_hit(k)
    tracker.mark_rescued("a")
    tracker.record_insert("d")
    assert tracker.record_hit("d") is True
    assert not tracker.is_protected("a")
    assert tracker.is_protected("b") and tracker.is_protected("c")
    assert tracker.is_protected("d")


def test_manager_slru_rescues_multi_turn_prefix_under_scan_flood() -> None:
    factor = 2
    cap_keys = 6
    store = _BoundedLruStore(cap_sub_blocks=cap_keys * factor)
    mgr = make_manager(
        store,
        num_blocks=cap_keys,
        device_block_size_factor=factor,
        slru_probation_frac=0.33,
    )
    mgr._lru_refresh_on_store = True

    w0, w1 = _group_key(10, 0), _group_key(11, 0)
    out = mgr.prepare_store([w0, w1], _ctx())
    assert out is not None and out.keys_to_store == [w0, w1]
    mgr.submit_store_job(1, [w0, w1], [10, 11])
    store.commit_saves(sub_hashes(w0, factor) + sub_hashes(w1, factor))
    mgr._finalize(mgr._admissions[1])

    # Turn-1 finish refresh_resident MUST NOT prematurely promote into protected.
    mgr.refresh_resident([w0, w1])
    assert mgr.slru_stats().protected == 0
    assert mgr.slru_stats().probation == 2

    # Turn 2: returning session hits resident [w0, w1] in prepare_store -> promoted.
    out2 = mgr.prepare_store([w0, w1], _ctx())
    assert out2 is not None and out2.keys_to_store == []
    assert mgr.slru_stats().protected == 2

    # Flood with 8 one-shot cold keys (exceeding capacity 6). Protected [w0, w1]
    # must be rescued and survive while cold probation entries evict.
    for i in range(8):
        _commit_key(mgr, store, 10 + i, _group_key(100 + i, 0), 100 + i, factor)

    for wk in (w0, w1):
        for sh in sub_hashes(wk, factor):
            assert sh in store.entries, f"Protected key {wk} evicted by cold scan!"
    assert mgr.slru_stats().rescues > 0
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_manager_slru_stale_head_candidate_does_not_cancel_live_rescue() -> None:
    """Regression for P1-1: lookup stops at first miss, so each rescue candidate
    must be probed independently so a stale head cannot prune/evict a live peer."""
    factor = 2
    store = _BoundedLruStore(cap_sub_blocks=4 * factor)
    mgr = make_manager(
        store,
        num_blocks=4,
        device_block_size_factor=factor,
        slru_probation_frac=0.25,
    )
    k0, k1, k2, k3 = [_group_key(200 + i, 0) for i in range(4)]
    _commit_key(mgr, store, 1, k0, 200, factor)
    _commit_key(mgr, store, 2, k1, 201, factor)
    # Promote both k0 and k1 so both are protected ahead of probation k2, k3.
    mgr.prepare_store([k0], _ctx())
    mgr.prepare_store([k1], _ctx())
    assert mgr._slru.is_protected(k0) and mgr._slru.is_protected(k1)
    _commit_key(mgr, store, 3, k2, 202, factor)
    _commit_key(mgr, store, 4, k3, 203, factor)

    # Silently drop one sub-hash of k0 (simulating stale shadow entry) while k1
    # remains live in C++.
    stale_sh = sub_hashes(k0, factor)[1]
    store.entries.pop(stale_sh)
    store.lru.pop(stale_sh, None)

    # Insert k4: rescue_candidates returns [k0, k1]. k0 must be pruned, k1 must
    # still be rescued and survive while probation k2 evicts.
    k4 = _group_key(204, 0)
    _commit_key(mgr, store, 5, k4, 204, factor)

    assert not mgr._slru.contains(k0)
    assert mgr._slru.is_protected(k1)
    for sh in sub_hashes(k1, factor):
        assert sh in store.entries, "Live protected k1 was evicted behind stale k0!"
    assert mgr.slru_stats().pruned == 1
    assert mgr.slru_stats().rescues >= 1
    assert all(e.pin_count == 0 for e in store.entries.values())


@pytest.mark.parametrize("mode", ["evict", "demote"])
def test_manager_slru_exclusive_mode_suppresses_prepare_and_load_promotion(
    mode: str,
) -> None:
    """Regression for P1-2: neither prepare_store nor LOAD finalize promotes
    keys into protected when exclusive host-tier restore is active."""
    factor = 2
    store = _BoundedLruStore(cap_sub_blocks=8 * factor)
    mgr = make_manager(
        store,
        num_blocks=8,
        device_block_size_factor=factor,
        slru_probation_frac=0.25,
    )
    mgr._exclusive_mode = mode

    k0, k1 = _group_key(300, 0), _group_key(301, 0)
    _commit_key(mgr, store, 1, k0, 300, factor)
    _commit_key(mgr, store, 2, k1, 301, factor)

    # Resident re-hit in prepare_store must not promote under exclusive mode.
    mgr.prepare_store([k0], _ctx())
    assert not mgr._slru.is_protected(k0)
    assert mgr.slru_stats().protected == 0

    # Landed local LOAD finalize must not promote under exclusive mode either.
    adm = Admission(
        job_id=3,
        op=AdmissionOp.LOAD,
        keys=[k1],
        sub_hashes=sub_hashes(k1, factor),
        pending=set(),
        remote_sub_hashes=set(),
    )
    mgr._finalize(adm)
    assert not mgr._slru.is_protected(k1)
    assert mgr.slru_stats().protected == 0


def test_manager_slru_on_eviction_removes_key_from_shadow() -> None:
    factor = 2
    store = _BoundedLruStore(cap_sub_blocks=8 * factor)
    mgr = make_manager(
        store,
        num_blocks=8,
        device_block_size_factor=factor,
        slru_probation_frac=0.25,
    )
    k0 = _group_key(310, 0)
    _commit_key(mgr, store, 1, k0, 310, factor)
    assert mgr._slru.contains(k0)
    assert mgr.slru_stats().tracked == 1

    mgr._on_eviction(sub_hashes(k0, factor))
    assert not mgr._slru.contains(k0)
    assert mgr.slru_stats().tracked == 0


def test_manager_slru_failed_store_cleans_probation_and_pin_balanced() -> None:
    factor = 2
    store = _BoundedLruStore(cap_sub_blocks=8 * factor)
    mgr = make_manager(
        store,
        num_blocks=8,
        device_block_size_factor=factor,
        slru_probation_frac=0.25,
    )
    k = _group_key(50, 0)
    mgr.prepare_store([k], _ctx())
    mgr.submit_store_job(99, [k], [50])
    assert mgr.slru_stats().probation == 1
    adm = mgr._admissions[99]
    adm.failed = True
    mgr._finalize(adm)
    assert mgr.slru_stats().probation == 0
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_manager_slru_local_load_promotes_but_remote_load_does_not() -> None:
    factor = 2
    store = _BoundedLruStore(cap_sub_blocks=8 * factor)
    mgr = make_manager(
        store,
        num_blocks=8,
        device_block_size_factor=factor,
        slru_probation_frac=0.25,
    )
    k_local = _group_key(60, 0)
    k_remote = _group_key(61, 0)
    _commit_key(mgr, store, 1, k_local, 60, factor)
    assert mgr.slru_stats().protected == 0

    local_subs = sub_hashes(k_local, factor)
    remote_subs = sub_hashes(k_remote, factor)
    adm = Admission(
        job_id=2,
        op=AdmissionOp.LOAD,
        keys=[k_local, k_remote],
        sub_hashes=local_subs + remote_subs,
        pending=set(),
        remote_sub_hashes=set(remote_subs),
    )
    mgr._finalize(adm)
    assert mgr._slru.is_protected(k_local)
    assert not mgr._slru.is_protected(k_remote)
    assert mgr.slru_stats().protected == 1


def test_manager_slru_exclusive_evict_restore_promotes_on_reinsert() -> None:
    """Under exclusive evict, keys evicted from DRAM on load and later spilled
    back from HBM promote into SLRU protected upon store completion."""
    factor = 2
    cap_keys = 6
    store = _BoundedLruStore(cap_sub_blocks=cap_keys * factor)
    mgr = make_manager(
        store,
        num_blocks=cap_keys,
        device_block_size_factor=factor,
        slru_probation_frac=0.33,
    )
    assert mgr.enable_exclusive_restore("evict") == "evict"

    w0, w1 = _group_key(400, 0), _group_key(401, 0)
    # Turn-1 cold store enters probation.
    _commit_keys(mgr, store, 1, [w0, w1], [400, 401], factor)
    assert mgr.slru_stats().protected == 0
    assert mgr.slru_stats().probation == 2

    # Turn-2 real exclusive restore: prepare_load -> submit -> finalize -> evict.
    _exclusive_load_and_release(mgr, store, 20, [w0, w1], [400, 401], "req-e1", factor)
    assert mgr.slru_stats().tracked == 0
    assert mgr.is_erased(w0) and mgr.is_erased(w1)

    # HBM later spills [w0, w1] back to DRAM: probation while saving, protected
    # once DMA completes.
    mgr.prepare_store([w0, w1], _ctx())
    mgr.submit_store_job(3, [w0, w1], [401, 400])
    assert mgr.slru_stats().protected == 0
    assert mgr.slru_stats().promotes == 0
    store.commit_saves(sub_hashes(w0, factor) + sub_hashes(w1, factor))
    mgr._finalize(mgr._admissions[3])
    assert mgr._slru.is_protected(w0) and mgr._slru.is_protected(w1)
    assert mgr.slru_stats().protected == 2
    assert mgr.slru_stats().promotes == 2
    assert not mgr.is_erased(w0) and not mgr.is_erased(w1)

    # Cold 1-shot scan flood enters probation and rescues [w0, w1].
    for i in range(6):
        c_key = _group_key(500 + i, 0)
        _commit_key(mgr, store, 10 + i, c_key, 500 + i, factor)
    assert all(h in store.entries for h in sub_hashes(w0, factor))
    assert all(h in store.entries for h in sub_hashes(w1, factor))
    assert mgr.slru_stats().rescues > 0
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_manager_slru_exclusive_evict_multikey_preserves_prefix_head() -> None:
    """When a multi-key erased prefix exceeds protected_cap, reverse logical
    promotion retains prefix head [k0..] regardless of device_block_ids order."""
    factor = 2
    cap_keys = 6
    store = _BoundedLruStore(cap_sub_blocks=cap_keys * factor)
    mgr = make_manager(
        store,
        num_blocks=cap_keys,
        device_block_size_factor=factor,
        slru_probation_frac=0.33,
    )
    assert mgr._slru.protected_cap == 4
    assert mgr.enable_exclusive_restore("evict") == "evict"

    prefix = [_group_key(700 + i, 0) for i in range(6)]
    # Non-monotonic HBM block IDs verify logical_keys order (not block ID order).
    bids = [50, 10, 40, 20, 30, 5]
    _commit_keys(mgr, store, 1, prefix, bids, factor)
    _exclusive_load_and_release(mgr, store, 2, prefix, bids, "req-prefix", factor)
    assert all(mgr.is_erased(k) for k in prefix)

    _commit_keys(mgr, store, 3, prefix, bids, factor)
    # Prefix head k0..k3 survive in protected; tail k4..k5 demote to probation.
    assert [mgr._slru.is_protected(k) for k in prefix] == [
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    assert mgr.slru_stats().protected == 4
    assert mgr.slru_stats().demotes == 2

    # A 2-key cold scan evicts k4..k5 (tail) while rescuing k0..k3 (head).
    for i in range(2):
        _commit_key(mgr, store, 10 + i, _group_key(800 + i, 0), 800 + i, factor)
    assert all(
        all(h in store.entries for h in sub_hashes(k, factor)) for k in prefix[:4]
    )
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_manager_slru_exclusive_evict_failed_and_poisoned_preserve_protected() -> None:
    """Failed or poisoned re-store of an erased key must NOT demote existing
    protected entries or inflate promotes/demotes, and keeps the key erased."""
    factor = 2
    cap_keys = 6
    store = _BoundedLruStore(cap_sub_blocks=cap_keys * factor)
    mgr = make_manager(
        store,
        num_blocks=cap_keys,
        device_block_size_factor=factor,
        slru_probation_frac=0.33,
    )
    assert mgr._slru.protected_cap == 4
    assert mgr.enable_exclusive_restore("evict") == "evict"

    # Populate 4 protected entries (p0..p3) via real exclusive restore + re-store.
    prot = [_group_key(600 + i, 0) for i in range(4)]
    _commit_keys(mgr, store, 1, prot, [600 + i for i in range(4)], factor)
    _exclusive_load_and_release(
        mgr, store, 2, prot, [600 + i for i in range(4)], "req-p", factor
    )
    _commit_keys(mgr, store, 3, prot, [600 + i for i in range(4)], factor)
    assert mgr.slru_stats().protected == 4
    assert mgr.slru_stats().promotes == 4
    assert mgr.slru_stats().demotes == 0

    # Erase a 5th key k_fail via exclusive load.
    k_fail = _group_key(650, 0)
    _commit_key(mgr, store, 4, k_fail, 650, factor)
    _exclusive_load_and_release(mgr, store, 5, [k_fail], [650], "req-f", factor)
    assert mgr.is_erased(k_fail)

    for jid, poison in ((50, False), (51, True)):
        mgr.prepare_store([k_fail], _ctx())
        mgr.submit_store_job(jid, [k_fail], [650])
        assert not mgr._slru.is_protected(k_fail)
        adm = mgr._admissions[jid]
        if poison:
            adm.poisoned = True
        else:
            adm.failed = True
        fail_subs = set(sub_hashes(k_fail, factor))
        store._saving = [h for h in store._saving if h not in fail_subs]
        for h in fail_subs:
            store.entries.pop(h, None)
            store.lru.pop(h, None)
        mgr._finalize(adm)
        assert not mgr._slru.contains(k_fail)
        assert mgr.is_erased(k_fail)
        assert all(mgr._slru.is_protected(p) for p in prot)
        assert mgr.slru_stats().protected == 4
        assert mgr.slru_stats().promotes == 4
        assert mgr.slru_stats().demotes == 0
    assert all(e.pin_count == 0 for e in store.entries.values())


def test_manager_slru_exclusive_evict_paced_store_preserves_prefix_head() -> None:
    """Multi-piece paced stores promote committed erased keys once the job folds
    in global reverse logical prefix order across all pieces."""
    factor = 2
    cap_keys = 6
    for idx, bids in enumerate(([10, 11, 12, 13, 14, 15], [60, 10, 50, 20, 40, 5])):
        store = _BoundedLruStore(cap_sub_blocks=cap_keys * factor)
        # 4 sub-blocks = 2 keys per piece -> 3 sequential pieces for 6 keys.
        mgr = make_manager(
            store,
            num_blocks=cap_keys,
            device_block_size_factor=factor,
            slru_probation_frac=0.33,
            max_inflight_store_sub_blocks=4,
        )
        assert mgr._slru.protected_cap == 4
        assert mgr.enable_exclusive_restore("evict") == "evict"

        prefix = [_group_key(750 + idx * 10 + i, 0) for i in range(6)]

        def _drive_paced_store(
            jid: int,
            *,
            _mgr=mgr,
            _store=store,
            _prefix=prefix,
            _bids=bids,
        ) -> list[tuple[int, bool]]:
            _mgr.prepare_store(_prefix, _ctx())
            _mgr.submit_store_job(jid, _prefix, _bids)
            pieces_seen = 0
            done: list[tuple[int, bool]] = []
            while not done:
                assert _mgr._admissions, "expected active piece while paced job pending"
                for adm in list(_mgr._admissions.values()):
                    _store.complete_save(adm.saved_sub_hashes)
                    pieces_seen += 1
                done = [(j.job_id, j.success) for j in _mgr.poll_finished_jobs()]
            assert pieces_seen == 3
            return done

        assert _drive_paced_store(1) == [(1, True)]
        _exclusive_load_and_release(
            mgr, store, 2, prefix, bids, f"req-paced-{idx}", factor
        )
        assert all(mgr.is_erased(k) for k in prefix)

        assert _drive_paced_store(3) == [(3, True)]
        assert [mgr._slru.is_protected(k) for k in prefix] == [
            True,
            True,
            True,
            True,
            False,
            False,
        ]
        assert list(mgr._slru._protected.keys()) == [
            prefix[3],
            prefix[2],
            prefix[1],
            prefix[0],
        ]
        assert all(e.pin_count == 0 for e in store.entries.values())


def test_manager_slru_exclusive_demote_does_not_promote_on_insert() -> None:
    factor = 2
    store = _BoundedLruStore(cap_sub_blocks=8 * factor)
    mgr = make_manager(
        store,
        num_blocks=8,
        device_block_size_factor=factor,
        slru_probation_frac=0.25,
    )
    assert mgr.enable_exclusive_restore("demote") == "demote"
    k0 = _group_key(610, 0)
    _commit_key(mgr, store, 50, k0, 610, factor)
    _exclusive_load_and_release(mgr, store, 51, [k0], [610], "req-dem", factor)
    assert not mgr._slru.is_protected(k0)
    assert mgr.slru_stats().protected == 0
    assert mgr.slru_stats().probation == 1


def test_slru_promote_if_present_ignores_evicted_keys() -> None:
    tracker = SlruTracker(capacity=4, probation_frac=0.50)
    tracker.record_insert("k0")
    tracker.record_insert("k1")
    tracker.on_evict("k0")
    assert not tracker.promote_if_present("k0")
    assert not tracker.contains("k0")
    assert tracker.stats().promotes == 0
    # Preserves physical _lru order (k1 stays oldest ahead of k2).
    tracker.record_insert("k2")
    assert tracker.promote_if_present("k1")
    assert tracker.is_protected("k1")
    assert list(tracker._lru.keys()) == ["k1", "k2"]


def test_slru_env_vars_ignored_for_compile_cache_key() -> None:
    for name in (
        "VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY",
        "VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC",
    ):
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
