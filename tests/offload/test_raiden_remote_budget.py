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
"""Separate chunked remote load pacing for RaidenOffloadingManager."""

import pytest

from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _build_spec,
    _ctx,
    _get_manager_and_worker,
    _group_key,
    make_global_manager,
    make_manager,
    seed_global_entries,
    seed_host_entries,
    sub_hashes,
)
from vllm_torchtpu import envs
from vllm_torchtpu.compilation.tpu_compiler import _TPU_COMPILE_ENV_IGNORED


def _submit(m, job_id: int, kinds: str) -> list[bytes]:
    """Submit one job of 'r'emote / 'l'ocal one-sub-block keys from one peer
    through lookup -> prepare_load -> submit_load_job."""
    keys = [_group_key(job_id * 100 + i, 0) for i in range(len(kinds))]
    hashes = [sub_hashes(k, 1)[0] for k in keys]
    peer = object()
    for key, h, kind in zip(keys, hashes, kinds, strict=True):
        if kind == "l":
            seed_host_entries(m._store, key, 1)
        else:
            seed_global_entries(m._store, key, 1)
            m._store.global_entries[h].raiden_id = peer
    ctx = _ctx(f"req-{job_id}")
    m.on_new_request(ctx)
    for key in keys:
        m.lookup(key, ctx)
    spec = m.prepare_load(keys, ctx)
    m.submit_load_job(
        job_id,
        keys,
        list(range(len(keys))),
        ctx.req_id,
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )
    return hashes


def _manager(**kwargs):
    return make_global_manager(
        FakeKVCacheStore(), device_block_size_factor=1, num_blocks=64, **kwargs
    )


def _launched(m, name: str) -> list[list[bytes]]:
    return [c.args[0] for c in m._store.calls_named(name)]


def test_separate_remote_budget_overlaps_remote_chunks_and_local_loads():
    """Remote chunks (2x3) and local window (4) launch independently without
    head-of-line blocking each other, and emit remote call/sub counters."""
    m = _manager(
        max_inflight_load_sub_blocks=4,
        max_inflight_remote_load_chunks=2,
        remote_load_chunk_sub_blocks=3,
    )
    all_h = _submit(m, 1, "rrrrrrrrllllll")
    r_hashes, l_hashes = all_h[:8], all_h[8:]

    assert _launched(m, "read_remote") == [r_hashes[:3], r_hashes[3:6]]
    assert _launched(m, "load") == [l_hashes[:4]]
    assert len(m._inflight_remote_chunks) == 2
    assert m._inflight_remote_loads == set(r_hashes[:6])
    assert m._inflight_loads == set(l_hashes[:4])
    assert m._l3_stats["read_remote_calls"] == 2
    assert m._l3_stats["read_remote_sub"] == 6
    assert len(m._queued_loads) == 1


def test_second_queued_item_local_launches_while_first_waits_on_remote():
    """When the head item only has remaining remote work and the remote budget
    is full, a later queued item's local hashes still launch."""
    m = _manager(
        max_inflight_load_sub_blocks=4,
        max_inflight_remote_load_chunks=1,
        remote_load_chunk_sub_blocks=2,
    )
    r = _submit(m, 1, "rrrr")
    loc = _submit(m, 2, "ll")

    assert _launched(m, "read_remote") == [r[:2]]
    assert _launched(m, "load") == [loc]
    assert m._inflight_loads == set(loc)
    assert [q.admission.job_id for q in m._queued_loads] == [1]


def test_remote_job_launches_behind_a_blocked_local_job():
    """A full local budget at the queue head must not hold back remote reads."""
    m = _manager(
        max_inflight_load_sub_blocks=1,
        max_inflight_remote_load_chunks=1,
        remote_load_chunk_sub_blocks=2,
    )
    l0, _ = _submit(m, 1, "ll")
    remote = _submit(m, 2, "rr")

    assert _launched(m, "load") == [[l0]]
    assert _launched(m, "read_remote") == [remote]
    assert [q.admission.job_id for q in m._queued_loads] == [1]


def test_cross_poll_releases_slots_by_hash_membership():
    """PollRemoteReadStatus shares the native tracker with local loads and vice
    versa; slots must be released strictly by hash membership so neither budget
    leaks."""
    m = _manager(
        max_inflight_load_sub_blocks=2,
        max_inflight_remote_load_chunks=1,
        remote_load_chunk_sub_blocks=2,
    )
    store = m._store
    l0, l1, l2, r0, r1, r2 = _submit(m, 1, "lllrrr")
    assert m._inflight_loads == {l0, l1}
    assert m._inflight_remote_loads == {r0, r1}

    # Local hashes finish via remote poll; remote hashes finish via load poll.
    store._load_done.extend([r0, r1])
    store._remote_done.extend([l0, l1])
    assert m.poll_finished_jobs() == []

    assert m._inflight_loads == {l2}
    assert m._inflight_remote_loads == {r2}
    assert not m._queued_loads


@pytest.mark.parametrize("local_cap", [0, 4])
def test_failed_chunk_frees_its_slot_and_job_finishes_once(local_cap):
    """A chunk keeps its slot until its last hash resolves; a failed hash frees
    it like a landed one, and the job then fails once with no pin left."""
    m = _manager(
        max_inflight_load_sub_blocks=local_cap,
        max_inflight_remote_load_chunks=1,
        remote_load_chunk_sub_blocks=2,
    )
    store = m._store
    r0, r1, r2, r3, l0, l1 = _submit(m, 1, "rrrrll")
    assert _launched(m, "read_remote") == [[r0, r1]]
    assert _launched(m, "load") == [[l0, l1]]

    store.complete_remote_read([r0])
    assert m.poll_finished_jobs() == []
    assert len(_launched(m, "read_remote")) == 1  # r1 still holds the slot

    store.complete_remote_read([r1], success=False)
    assert m.poll_finished_jobs() == []
    assert _launched(m, "read_remote")[1:] == [[r2, r3]]

    store.complete_remote_read([r2, r3])
    store.complete_load([l0, l1])
    assert [(f.job_id, f.success) for f in m.poll_finished_jobs()] == [(1, False)]
    assert store.pinned_hashes() == {}
    assert not m._queued_loads


def test_remote_launch_failure_cleans_remaining_local_and_remote_pins():
    """If read_remote() fails on a mixed item, every unlaunched local and
    remote hash fails once and all local pins are released when in-flight
    chunks finish."""
    m = _manager(
        max_inflight_load_sub_blocks=2,
        max_inflight_remote_load_chunks=2,
        remote_load_chunk_sub_blocks=2,
    )
    store = m._store
    orig = store.read_remote
    calls = 0

    def fail_second(hashes, slices, dev_ids):
        nonlocal calls
        calls += 1
        if calls == 2:
            return False
        return orig(hashes, slices, dev_ids)

    store.read_remote = fail_second  # type: ignore[method-assign]
    r0, r1, r2, r3, l0, l1 = _submit(m, 1, "rrrrll")

    assert not m._queued_loads
    admission = m._admissions[1]
    assert admission.failed is True
    assert set(admission.failed_sub_hashes) == {r2, r3, l0, l1}
    assert admission.pending == {r0, r1}

    store.complete_remote_read([r0, r1])
    assert [(f.job_id, f.success) for f in m.poll_finished_jobs()] == [(1, False)]
    assert store.pinned_hashes() == {}


def test_local_launch_failure_cleans_remaining_remote_batches():
    """If local load() fails on an item that still has unlaunched remote
    batches queued behind a full remote budget, those remote batches fail
    and pins release cleanly once in-flight remote work lands."""
    m = _manager(
        max_inflight_load_sub_blocks=2,
        max_inflight_remote_load_chunks=1,
        remote_load_chunk_sub_blocks=2,
    )
    store = m._store
    store.load = lambda hashes, dev_ids: False  # type: ignore[method-assign]
    r0, r1, r2, r3, l0, l1, l2 = _submit(m, 1, "rrrrlll")

    assert not m._queued_loads
    admission = m._admissions[1]
    assert admission.failed is True
    assert set(admission.failed_sub_hashes) == {l0, l1, l2, r2, r3}
    assert admission.pending == {r0, r1}

    store.complete_remote_read([r0, r1])
    assert [(f.job_id, f.success) for f in m.poll_finished_jobs()] == [(1, False)]
    assert store.pinned_hashes() == {}


def test_cancel_queued_loads_cleans_both_local_and_remote():
    m = _manager(
        max_inflight_load_sub_blocks=2,
        max_inflight_remote_load_chunks=1,
        remote_load_chunk_sub_blocks=2,
    )
    r0, r1, r2, r3, l0, l1, l2 = _submit(m, 1, "rrrrlll")
    assert len(m._queued_loads) == 1

    m._cancel_queued_loads({1})

    assert not m._queued_loads
    admission = m._admissions[1]
    assert admission.failed is True
    assert set(admission.failed_sub_hashes) == {r2, r3, l2}
    assert admission.pending == {r0, r1, l0, l1}


def test_remote_busy_ms_spans_staggered_and_overlapping_chunks(monkeypatch):
    """Overlapping and staggered remote chunks track union busy time without
    restarting the timer on new launches or double-counting concurrent chunks."""
    import vllm_torchtpu.offload.raiden_store as rs

    now = [100.0]
    monkeypatch.setattr(rs.time, "monotonic", lambda: now[0])
    m = _manager(max_inflight_remote_load_chunks=2, remote_load_chunk_sub_blocks=1)
    (first,) = _submit(m, 1, "r")
    assert m._remote_busy_since == 100.0

    now[0] = 100.05
    (second,) = _submit(m, 2, "r")
    assert m._remote_busy_since == 100.0

    now[0] = 100.12
    m._store.complete_remote_read([first, second])
    m.poll_finished_jobs()
    assert m._remote_busy_since is None
    assert m._l3_stats["read_remote_busy_ms"] == 120


def test_env_knobs_reach_the_manager_in_sub_blocks(monkeypatch):
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_MAX_INFLIGHT_REMOTE_LOAD_CHUNKS", "4")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_REMOTE_LOAD_CHUNK_BLOCKS", "24")
    spec = _build_spec({})
    assert spec.device_block_size_factor == 4
    manager_kwargs, _ = _get_manager_and_worker(spec)
    assert manager_kwargs["max_inflight_remote_load_chunks"] == 4
    assert manager_kwargs["remote_load_chunk_sub_blocks"] == 24 * 4


def test_validation_and_env_defaults(monkeypatch):
    store = FakeKVCacheStore()
    with pytest.raises(ValueError, match="non-negative"):
        make_manager(store, max_inflight_remote_load_chunks=-1)
    with pytest.raises(ValueError, match="non-negative"):
        make_manager(store, remote_load_chunk_sub_blocks=-4)
    with pytest.raises(ValueError, match="positive chunk size"):
        make_manager(
            store,
            max_inflight_load_sub_blocks=0,
            max_inflight_remote_load_chunks=4,
            remote_load_chunk_sub_blocks=0,
        )

    monkeypatch.delenv(
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_REMOTE_LOAD_CHUNKS", raising=False
    )
    monkeypatch.delenv("VLLM_TPU_OFFLOAD_REMOTE_LOAD_CHUNK_BLOCKS", raising=False)
    assert envs.VLLM_TPU_OFFLOAD_MAX_INFLIGHT_REMOTE_LOAD_CHUNKS == 0
    assert envs.VLLM_TPU_OFFLOAD_REMOTE_LOAD_CHUNK_BLOCKS == 0
    assert (
        "VLLM_TPU_OFFLOAD_MAX_INFLIGHT_REMOTE_LOAD_CHUNKS" in _TPU_COMPILE_ENV_IGNORED
    )
    assert "VLLM_TPU_OFFLOAD_REMOTE_LOAD_CHUNK_BLOCKS" in _TPU_COMPILE_ENV_IGNORED


def test_legacy_shared_budget_unchanged_when_remote_chunks_zero():
    """Default (0) keeps the legacy shared-window FIFO behavior."""
    m = _manager(
        max_inflight_load_sub_blocks=2,
        max_inflight_remote_load_chunks=0,
    )
    r0, r1, _, _, _ = _submit(m, 1, "rrrll")

    assert _launched(m, "read_remote") == [[r0, r1]]
    assert _launched(m, "load") == []
    assert m._inflight_loads == {r0, r1}
    assert not m._inflight_remote_chunks
