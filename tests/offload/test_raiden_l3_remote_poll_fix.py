"""Regression tests for Prefill L3 read_remote completion arriving on poll_load_status().

Reproduces the Wave 6 C128 (j-aa6b51a9) deadlock where tpu_sync reported
~20-30% of read_remote() completions on poll_load_status() instead of
poll_remote_read_status(). With _poll_loads_with_remote=False on Prefill's
plain RaidenOffloadingManager, any pure-remote L3 load with has_loads=False
never called poll_load_status(), permanently stranding staging rows.
"""

from __future__ import annotations

import pytest

from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _ctx,
    _key,
    make_manager,
    seed_storage_entries,
    sub_hashes,
)


def _complete_remote_on_load_poll(
    store: FakeKVCacheStore, hashes: list[bytes], *, success: bool = True
) -> None:
    """Simulate tpu_sync reporting read_remote() completion via poll_load_status()."""
    for h in hashes:
        store._remote_reading.remove(h)
        if success:
            store._load_done.append(h)
        else:
            store._load_failed.append(h)


def test_pure_remote_l3_read_resolves_via_load_poll_by_default():
    """Positive control: pure-remote L3 load completes cleanly even when
    has_loads is False and some/all sub-hashes report on poll_load_status()."""
    store = FakeKVCacheStore()
    manager = make_manager(store)
    key = _key(42)
    batch = sub_hashes(key)
    seed_storage_entries(store, key)

    spec = manager.prepare_load([key], _ctx())
    assert spec.pinned
    manager.submit_load_job(101, [key], [10], "req-l3-pure")
    assert store.calls_named("load") == []
    assert len(store.calls_named("read_remote")) == 1

    # Half arrive via poll_remote_read_status(), half via poll_load_status().
    store.complete_remote_read(batch[:2])
    _complete_remote_on_load_poll(store, batch[2:], success=True)

    finished = manager.poll_finished_jobs()
    assert len(finished) == 1
    assert finished[0].job_id == 101
    assert finished[0].success is True
    assert manager._l3_stats["read_remote_sub"] == 4
    assert manager._l3_stats["read_remote_done_sub"] == 4
    assert manager._l3_stats["read_remote_via_load_poll_sub"] == 2
    assert manager._l3_stats.get("read_remote_failed_sub", 0) == 0


def test_pure_remote_l3_failure_via_load_poll_marks_unloadable_and_counts():
    """Failed read_remote sub-hash arriving on poll_load_status() must finalize
    as failed (never hang) so kv_load_failure_policy='recompute' can recover."""
    store = FakeKVCacheStore()
    manager = make_manager(store)
    key = _key(43)
    batch = sub_hashes(key)
    seed_storage_entries(store, key)

    spec = manager.prepare_load([key], _ctx())
    assert spec.pinned
    manager.submit_load_job(102, [key], [11], "req-l3-fail")

    store.complete_remote_read(batch[:3])
    _complete_remote_on_load_poll(store, batch[3:], success=False)

    finished = manager.poll_finished_jobs()
    assert len(finished) == 1
    assert finished[0].job_id == 102
    assert finished[0].success is False
    assert manager._l3_stats["read_remote_sub"] == 4
    assert manager._l3_stats["read_remote_done_sub"] == 3
    assert manager._l3_stats["read_remote_failed_sub"] == 1
    assert manager._l3_stats["read_remote_via_load_poll_sub"] == 1


def test_negative_control_disabling_poll_loads_with_remote_reproduces_hang():
    """Negative control: turning _poll_loads_with_remote off reproduces the
    exact W6_C128 pure-remote hang, proving the default=True fix is active."""
    store = FakeKVCacheStore()
    manager = make_manager(store)
    manager._poll_loads_with_remote = False
    key = _key(44)
    batch = sub_hashes(key)
    seed_storage_entries(store, key)

    manager.prepare_load([key], _ctx())
    manager.submit_load_job(103, [key], [12], "req-l3-hang")

    store.complete_remote_read(batch[:2])
    _complete_remote_on_load_poll(store, batch[2:], success=True)

    # Without _poll_loads_with_remote, the job stays stuck forever.
    assert manager.poll_finished_jobs() == []
    assert 103 in manager._admissions

    # Re-enabling rescues the stranded remote sub-hashes on the very next poll.
    manager._poll_loads_with_remote = True
    finished = manager.poll_finished_jobs()
    assert len(finished) == 1
    assert finished[0].job_id == 103
    assert finished[0].success is True
