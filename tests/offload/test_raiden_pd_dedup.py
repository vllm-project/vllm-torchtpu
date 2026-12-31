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
"""Unit tests for 1P1D peer DRAM deduplication, chunk-index partitioning,
batched global prefix prefetch, queued remote-read locking, and exact remote
read telemetry."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.kv_offload.base import LookupResult, ScheduleEndContext

from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    _ctx,
    _Entry,
    _group_key,
    _key,
    make_manager,
    seed_global_entries,
    seed_host_entries,
    seed_storage_entries,
    sub_hashes,
)
from tests.offload.test_raiden_wb_blocks import _held, _scheduler, _step
from vllm_torchtpu.offload.raiden_connector import (
    WriteBackPolicy,
    parse_store_chunk_index_range,
)
from vllm_torchtpu.offload.raiden_staging import (
    StagedStepOutput,
    StagedTransferScheduler,
)
from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager


class _StopAtBoundaryStore(FakeKVCacheStore):
    """Fake store whose `lookup(..., enable_global=True)` stops once a remote
    prefix transitions back to local host entries, testing fallback continuity."""

    def lookup(self, block_hashes, enable_global=False, pin_found=True):
        out = super().lookup(
            block_hashes, enable_global=enable_global, pin_found=pin_found
        )
        if not enable_global:
            return out
        # Truncate at the first local entry that follows a remote entry.
        saw_remote = False
        trimmed = []
        for h, block in out:
            if block.status == FakeBlockStatus.REMOTE:
                saw_remote = True
            elif saw_remote:
                if pin_found and h in self.entries and self.entries[h].pin_count > 0:
                    self.entries[h].pin_count -= 1
                break
            trimmed.append((h, block))
        return trimmed


def test_parse_store_chunk_index_range_valid_and_invalid():
    assert parse_store_chunk_index_range({}) == (0, None)
    assert parse_store_chunk_index_range({"store_chunk_index_range": None}) == (0, None)
    assert parse_store_chunk_index_range({"store_chunk_index_range": [0, 56]}) == (
        0,
        56,
    )
    assert parse_store_chunk_index_range({"store_chunk_index_range": [56, None]}) == (
        56,
        None,
    )
    assert parse_store_chunk_index_range({"store_chunk_index_range": [None, 48]}) == (
        0,
        48,
    )
    for bad in (
        [56, 56],
        [60, 50],
        [-1, 10],
        [True, 10],
        [0, False],
        [10],
        "0:56",
    ):
        with pytest.raises(ValueError):
            parse_store_chunk_index_range({"store_chunk_index_range": bad})


def test_allow_remote_reads_false_publishes_without_remote_lookup(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.2",
        allow_remote_reads=False,
    )
    assert mgr.remote_reads_enabled is False
    seed_global_entries(store, _key(1))
    seed_host_entries(store, _key(2))

    assert mgr.lookup(_key(1), _ctx("d1")) == LookupResult.MISS
    assert mgr.lookup(_key(2), _ctx("d1")) == LookupResult.HIT
    assert all(not c.args[1] for c in store.calls_named("lookup"))
    assert mgr.count_resident_prefix([_key(1), _key(2)]) == 0


def test_prefetch_lookup_prefix_batches_global_rpc_and_falls_back_on_boundary(
    monkeypatch,
):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    keys = [_key(i) for i in range(5)]
    for k in keys[:3]:
        seed_global_entries(store, k)
    for k in keys[3:]:
        seed_host_entries(store, k)

    store.calls.clear()
    mgr.prefetch_lookup_prefix(keys)
    # One batched global lookup resolved [0..2], plus one 0-RPC local probe
    # resolved [3..4] across the remote->local boundary.
    lookups = store.calls_named("lookup")
    assert len(lookups) == 2
    assert lookups[0].args[1] is True
    assert lookups[1].args[1] is False

    # All 5 keys (remote [0..2] + local [3..4]) hit straight from cache with
    # zero extra store lookups!
    for k in keys:
        assert mgr.lookup(k, _ctx("p1")) == LookupResult.HIT
    assert len(store.calls_named("lookup")) == 2

    # Cold key negative-caching: prefetching a missing prefix does 1 global
    # probe and caches the terminal miss so lookup() does NOT repeat the RPC.
    cold = [_key(90), _key(91)]
    store.calls.clear()
    mgr.prefetch_lookup_prefix(cold)
    assert len(store.calls_named("lookup")) == 1
    assert mgr.lookup(cold[0], _ctx("p2")) == LookupResult.MISS
    assert len(store.calls_named("lookup")) == 1

    # Storage-terminated prefix followed by a peer key must NOT false-negative
    # cache the peer key (Tier 0 stopped at storage key before checking peer).
    k_stor, k_peer = _key(92), _key(93)
    seed_storage_entries(store, k_stor)
    seed_global_entries(store, k_peer)
    mgr.prefetch_lookup_prefix([k_stor, k_peer])
    assert mgr.lookup(k_stor, _ctx("p3")) == LookupResult.HIT
    assert mgr.lookup(k_peer, _ctx("p3")) == LookupResult.HIT

    # Clearing cache drops prefetched state.
    mgr.clear_lookup_cache()
    assert mgr._lookup_cache is None
    mgr.prefetch_lookup_prefix(keys[:1])
    assert mgr._lookup_cache is not None
    mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))
    assert mgr._lookup_cache is None


def test_count_resident_prefix_spans_remote_to_local_boundary_in_one_global_rpc(
    monkeypatch,
):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    # 12 keys (> first doubling batch of 4): 8 peer + 3 local + 1 missing.
    keys = [_key(i) for i in range(12)]
    for k in keys[:8]:
        seed_global_entries(store, k)
    for k in keys[8:11]:
        seed_host_entries(store, k)
    store.calls.clear()
    assert mgr.count_resident_prefix(keys) == 11
    global_lookups = [c for c in store.calls_named("lookup") if c.args[1] is True]
    local_lookups = [c for c in store.calls_named("lookup") if c.args[1] is False]
    assert len(global_lookups) == 1
    assert len(local_lookups) == 2


def test_count_resident_prefix_skips_global_rpc_when_all_local(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    keys = [_key(i) for i in range(6)]
    for k in keys:
        seed_host_entries(store, k)
    store.calls.clear()
    assert mgr.count_resident_prefix(keys) == 6
    global_lookups = [c for c in store.calls_named("lookup") if c.args[1] is True]
    local_lookups = [c for c in store.calls_named("lookup") if c.args[1] is False]
    assert len(global_lookups) == 0
    assert len(local_lookups) == 1


def test_count_resident_prefix_trims_local_prefix_before_global_rpc(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    keys = [_key(i) for i in range(6)]
    for k in keys[:3]:
        seed_host_entries(store, k)
    for k in keys[3:5]:
        seed_global_entries(store, k)
    store.calls.clear()
    assert mgr.count_resident_prefix(keys) == 5
    global_lookups = [c for c in store.calls_named("lookup") if c.args[1] is True]
    assert len(global_lookups) == 1
    # Global RPC receives only the uncached suffix (keys[3:6]), not keys[:3].
    assert len(global_lookups[0].args[0]) == len(sub_hashes(keys[3])) * 3


def test_staged_remote_slices_scoped_per_job_no_theft_pin_leak_or_livelock(
    monkeypatch,
):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
    )
    staged = StagedTransferScheduler(mgr, num_rows=2, num_workers=1)
    mgr.set_queued_remote_probe(staged.is_remote_sub_hash_queued)

    # 1. Dropped prepared load must NOT livelock lookup() after on_schedule_end.
    k_drop = _key(99)
    seed_global_entries(store, k_drop, 1)
    assert mgr.lookup(k_drop, _ctx("drop")) == LookupResult.HIT
    mgr.prepare_load([k_drop], _ctx("drop"))
    assert mgr.lookup(k_drop, _ctx("other")) == LookupResult.HIT_PENDING
    mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))
    assert mgr.lookup(k_drop, _ctx("other")) == LookupResult.HIT

    # 2. Request A queues a REMOTE load in staged._load_queue (rows occupied).
    k = _key(1)
    seed_global_entries(store, k, 1)
    assert mgr.lookup(k, _ctx("A")) == LookupResult.HIT
    spec_a = mgr.prepare_load([k], _ctx("A"))
    assert spec_a.pinned and spec_a.remote_slices and k in spec_a.remote_slices
    mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))

    # Occupy all staging rows so A stays queued in _load_queue.
    busy_rows = staged.rows.take(2)
    staged.add_load_job(
        10, [k], [20], "A", pinned=spec_a.pinned, remote_slices=spec_a.remote_slices
    )
    assert staged.is_remote_sub_hash_queued(sub_hashes(k, 1)[0])
    # Another remote lookup sees HIT_PENDING while A is queued.
    assert mgr.lookup(k, _ctx("C")) == LookupResult.HIT_PENDING
    # A store of `k` skips admitting while A is queued (no admission collision).
    mgr.prepare_store([k], _ctx("S"))
    mgr.submit_store_job(50, [k], [30])
    assert store.calls_named("save") == []
    assert [j.job_id for j in mgr.poll_finished_jobs()] == [50]

    # 3. `k` becomes locally HOST-resident while A is still queued. Request B
    # prepares a LOCAL load (acquiring a local host pin) and abandons / loads
    # BEFORE A runs: B must NOT steal A's remote slice or leak its host pin!
    seed_host_entries(store, k, 1)
    assert mgr.lookup(k, _ctx("B_abandon")) == LookupResult.HIT
    spec_b1 = mgr.prepare_load([k], _ctx("B_abandon"))
    assert spec_b1.pinned and spec_b1.remote_slices == {}
    assert store.pinned_hashes() == {sub_hashes(k, 1)[0]: 1}
    mgr.abandon_load([k], remote_slices=spec_b1.remote_slices)
    assert store.pinned_hashes() == {}

    assert mgr.lookup(k, _ctx("B_load")) == LookupResult.HIT
    spec_b2 = mgr.prepare_load([k], _ctx("B_load"))
    assert spec_b2.remote_slices == {}
    assert store.pinned_hashes() == {sub_hashes(k, 1)[0]: 1}
    mgr.submit_load_job(
        11,
        [k],
        [21],
        "B_load",
        pinned=spec_b2.pinned,
        remote_slices=spec_b2.remote_slices,
    )
    assert len(store.calls_named("load")) == 1
    assert store.calls_named("read_remote") == []
    store.complete_load(sub_hashes(k, 1))
    (done_b,) = mgr.poll_finished_jobs()
    assert done_b.job_id == 11 and done_b.success
    assert store.pinned_hashes() == {}

    # 4. Now free rows and launch A: A still owns its remote slice and reads
    # via read_remote without touching any local pin!
    staged.rows.give(busy_rows)
    staged.step(StagedStepOutput())
    assert not staged.is_remote_sub_hash_queued(sub_hashes(k, 1)[0])
    assert len(store.calls_named("read_remote")) == 1
    assert store.pinned_hashes() == {}
    store.complete_remote_read(sub_hashes(k, 1))
    out = StagedStepOutput()
    staged.step(out)
    assert out.finished_load_jobs == {10: "A"}
    assert store.pinned_hashes() == {}


def test_queued_remote_load_returns_hit_pending_until_submitted_or_abandoned(
    monkeypatch,
):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
    )
    k = _key(1)
    seed_global_entries(store, k)

    # Request A looks up and prepares (queued in staged scheduler, not launched).
    assert mgr.lookup(k, _ctx("A")) == LookupResult.HIT
    spec = mgr.prepare_load([k], _ctx("A"))
    assert spec.pinned

    # Request B must see HIT_PENDING while A's slice is queued, preventing
    # slice theft or duplicate read_remote launches.
    assert mgr.lookup(k, _ctx("B")) == LookupResult.HIT_PENDING
    assert mgr._l3_stats["lookup_remote_pending"] == 1

    # Abandoning A frees the pending guard immediately.
    mgr.abandon_load([k])
    assert mgr.lookup(k, _ctx("B")) == LookupResult.HIT

    # Prepare + launch + complete lifecycle keeps B pending until done.
    mgr.prepare_load([k], _ctx("B"))
    assert mgr.lookup(k, _ctx("C")) == LookupResult.HIT_PENDING
    mgr.submit_load_job(11, [k], [5], "B")
    assert mgr.lookup(k, _ctx("C")) == LookupResult.HIT_PENDING
    store.complete_remote_read(sub_hashes(k))
    (done_job,) = mgr.poll_finished_jobs()
    assert done_job.success
    assert mgr.lookup(k, _ctx("C")) == LookupResult.HIT


def test_remote_read_telemetry_counts_load_poll_and_remote_poll_completions(
    monkeypatch,
):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
    )
    local_k, remote_k = _key(1), _key(2)
    seed_host_entries(store, local_k)
    seed_global_entries(store, remote_k)
    assert mgr.lookup(local_k, _ctx("r1")) == LookupResult.HIT
    assert mgr.lookup(remote_k, _ctx("r1")) == LookupResult.HIT
    mgr.prepare_load([local_k, remote_k], _ctx("r1"))
    mgr.submit_load_job(7, [local_k, remote_k], [4, 5], "r1")

    # Simulate Raiden C++ returning remote sub-hashes via poll_load_status()
    # on a mixed batch (PollLoadStatus and PollRemoteReadStatus share one tracker).
    store._load_done.extend(sub_hashes(local_k))
    store._load_done.extend(sub_hashes(remote_k))
    (job,) = mgr.poll_finished_jobs()
    assert job.success
    assert mgr._l3_stats["read_remote_sub"] == 4
    assert mgr._l3_stats["read_remote_done_sub"] == 4
    assert mgr._l3_stats["read_remote_done_via_load_poll"] == 4
    assert mgr._l3_stats["read_remote_done_via_remote_poll"] == 0


def test_dedup_remote_stores_opt_in_skips_peer_resident_keys(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    k_local, k_remote, k_new = _key(0), _key(1), _key(2)

    for dedup in (False, True):
        store = FakeKVCacheStore()
        mgr = make_manager(
            store,
            global_registry_address="10.0.0.1:28500",
            store_server_ip="10.0.0.1",
            dedup_remote_stores=dedup,
        )
        seed_host_entries(store, k_local)
        seed_global_entries(store, k_remote)
        store.calls.clear()

        out = mgr.prepare_store([k_local, k_remote, k_new], _ctx("r1"))
        if dedup:
            assert out.keys_to_store == [k_new]
            assert mgr._stats["store_keys_remote_skipped"] == 1
            # Local hit must NOT trigger a global lookup RPC.
            local_lookups = [
                c
                for c in store.calls_named("lookup")
                if c.args[0] == sub_hashes(k_local)
            ]
            assert len(local_lookups) == 1 and local_lookups[0].args[1] is False
        else:
            assert out.keys_to_store == [k_remote, k_new]
            assert mgr._stats["store_keys_remote_skipped"] == 0


def test_refresh_resident_spans_sibling_owned_gaps_under_dedup(monkeypatch):
    """Under dedup_remote_stores, a sibling-owned gap is not the chain's end:
    refresh_resident returns the exact sub-entry count (even on partial chunks),
    moves every local sub-entry tail-first with 0 RPCs, and releases prior pins
    if a fallback lookup raises mid-scan."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=2,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.2",
        allow_remote_reads=False,
        dedup_remote_stores=True,
    )
    keys = [_key(i) for i in range(4)]
    seed_global_entries(store, keys[0], device_block_size_factor=2)
    seed_host_entries(store, keys[1], device_block_size_factor=2)
    seed_host_entries(store, keys[2], device_block_size_factor=2)
    # Seed only 1 of 2 sub-blocks for keys[3] (5 local sub-entries total).
    partial_sub = sub_hashes(keys[3], 2)[0]
    store.entries[partial_sub] = _Entry(status=FakeBlockStatus.HOST)

    expected = sub_hashes(keys[1], 2) + sub_hashes(keys[2], 2) + [partial_sub]
    assert mgr.refresh_resident(keys) == len(expected) == 5
    assert [c.args[0] for c in store.calls_named("release")] == [expected[::-1]]
    assert store.pinned_hashes() == {}
    assert all(not c.args[1] for c in store.calls_named("lookup"))

    # Exception mid-way through fallback _subset_host_lookup must release pins.
    orig_lookup = store.lookup
    call_idx = 0

    def _flaky_lookup(*args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 3:
            raise RuntimeError("transient store error")
        return orig_lookup(*args, **kwargs)

    with (
        patch.object(store, "lookup", side_effect=_flaky_lookup),
        pytest.raises(RuntimeError, match="transient store error"),
    ):
        mgr.refresh_resident(keys)
    assert store.pinned_hashes() == {}


def test_store_chunk_index_range_partitions_write_back_and_short_requests():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    # Decode owns [0, 2): holds only chunks 0..1, skips chunks 2..3.
    s_dec, _ = _scheduler(window_blocks=4)
    s_dec._store_chunk_min = 0
    s_dec._store_chunk_max = 2
    keys_d, _ = _held(s_dec, "r_dec", [1, 2, 3, 4])
    assert s_dec._wb_blocks["r_dec"] == {1, 2}
    _step(s_dec)
    assert s_dec._wb_allowed == {"r_dec": {keys_d[0], keys_d[1]}}

    # Prefill owns [2, None): holds only chunks 2..3 for a 4-chunk request.
    s_pre, _ = _scheduler(window_blocks=4)
    s_pre._store_chunk_min = 2
    s_pre._store_chunk_max = None
    keys_p, _ = _held(s_pre, "r_long", [1, 2, 3, 4])
    assert s_pre._wb_blocks["r_long"] == {3, 4}

    # Short request with only 2 chunks [0, 1] has NO in-range chunks for Prefill:
    # _wb_register returns False so it enters `passed` (finished_req_ids), and
    # _wb_build_partial MUST still filter its keys to [] so nothing leaks!
    short_keys = ["r_short-k0", "r_short-k1"]
    s_pre._req_status["r_short"] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=_ctx("r_short"),
        group_states=[
            SimpleNamespace(
                next_stored_chunk_idx=0, offload_keys=short_keys, block_ids=[5, 6]
            )
        ],
        transfer_jobs=set(),
    )
    out = _step(s_pre, finished={"r_short"})
    assert "r_short" in out.finished_req_ids
    assert "r_short" not in s_pre._wb_blocks

    seen: dict[int, list] = {}
    s_pre.manager.prepare_store = lambda ks, ctx: (
        seen.setdefault(id(ctx), list(ks)) or "ok"
    )

    def fake_base(self, scheduler_output):
        for rid in set(scheduler_output.num_scheduled_tokens) | set(
            scheduler_output.finished_req_ids
        ):
            st = self._req_status[rid]
            self.manager.prepare_store(st.group_states[0].offload_keys, st.req_context)
        return "meta"

    short_ctx_id = id(s_pre._req_status["r_short"].req_context)
    long_ctx_id = id(s_pre._req_status["r_long"].req_context)
    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        s_pre._wb_build_partial(out)

    assert seen[short_ctx_id] == []
    assert seen[long_ctx_id] == [keys_p[2], keys_p[3]]
    assert "r_long" not in s_pre._req_status


def test_wb_build_partial_unset_range_does_not_record_range_skips():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s, _ = _scheduler(window_blocks=1)
    mgr = make_manager(FakeKVCacheStore())
    s._raiden_manager = mgr
    s.manager = mgr
    keys, _ = _held(s, "r_local", [1, 2, 3, 4])
    byte_keys = [_key(i) for i in range(4)]
    s._req_status["r_local"].group_states[0].offload_keys = byte_keys
    # Only block 1 is inside window_blocks=1; blocks 2..4 are deferred by
    # write-back, NOT range-skipped.
    out = _step(s)
    assert s._wb_allowed == {"r_local": {byte_keys[0]}}

    def fake_base(self, scheduler_output):
        st = self._req_status["r_local"]
        self.manager.prepare_store(st.group_states[0].offload_keys, st.req_context)
        return "meta"

    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        s._wb_build_partial(out)

    assert mgr._l3_stats is None


def test_store_chunk_index_range_filters_write_through_path():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s, _ = _scheduler(window_blocks=4)
    s._write_back = None
    s._store_chunk_min = 0
    s._store_chunk_max = 2
    keys = [_key(i) for i in range(4)]
    ctx = _ctx("r1")
    # Start with only chunk 0 hashed before build_connector_meta; chunk 1 (in-range)
    # and chunks 2..3 (out-of-range) are appended by _update_req_states inside base.
    gs = SimpleNamespace(
        next_stored_chunk_idx=0, offload_keys=[keys[0]], block_ids=[1, 2, 3, 4]
    )
    s._req_status["r1"] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=ctx,
        group_states=[gs],
        transfer_jobs=set(),
    )
    mgr = make_manager(FakeKVCacheStore())
    s._raiden_manager = mgr
    s.manager = mgr

    seen: list = []
    orig_prepare = mgr.prepare_store

    def spy_prepare(ks, rc):
        seen.append(list(ks))
        return orig_prepare(ks, rc)

    mgr.prepare_store = spy_prepare
    sched_out = SimpleNamespace(num_scheduled_tokens={"r1": 1}, finished_req_ids=set())

    def fake_base(self, o):
        # Simulate _update_req_states() updating offload_keys before prepare_store.
        gs.offload_keys = list(keys)
        self.manager.prepare_store(keys, ctx)
        return "meta"

    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        assert s._build_meta_with_chunk_range(sched_out) == "meta"

    assert seen == [[keys[0], keys[1]]]
    assert mgr._l3_stats["store_keys_range_skipped"] == 2
    assert isinstance(s._raiden_manager, RaidenOffloadingManager)


def test_scheduler_get_num_new_matched_tokens_prefetches_and_gates(
    monkeypatch,
):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    s, _ = _scheduler(window_blocks=4)
    s._raiden_manager = mgr
    s.manager = mgr
    req = SimpleNamespace(
        request_id="p1",
        skip_reading_prefix_cache=False,
        block_hashes=[b"b0", b"b1", b"b2"],
        kv_transfer_params=None,
    )
    saw_cache_active = []

    def fake_base(self, request, num_computed_tokens, *args, **kwargs):
        saw_cache_active.append(mgr._lookup_cache is not None)
        return (0, False)

    # 1. Request with in-flight transfer_jobs must NOT prefetch.
    s._req_status["p1"] = SimpleNamespace(transfer_jobs={77})
    with patch.object(
        OffloadingConnectorScheduler, "get_num_new_matched_tokens", fake_base
    ):
        assert s.get_num_new_matched_tokens(req, 0) == (0, False)
    assert saw_cache_active == [False]
    assert mgr._l3_stats is None

    # 2. max_num_new_tokens=0 (or kv_transfer_params max_load_tokens=0) must
    # NOT prefetch.
    s._req_status["p1"] = SimpleNamespace(transfer_jobs=set())
    with patch.object(
        OffloadingConnectorScheduler, "get_num_new_matched_tokens", fake_base
    ):
        assert s.get_num_new_matched_tokens(req, 0, 0) == (0, False)
    assert saw_cache_active == [False, False]
    assert mgr._l3_stats is None

    req_zero_cap = SimpleNamespace(
        request_id="p1",
        skip_reading_prefix_cache=False,
        block_hashes=[b"b0", b"b1", b"b2"],
        kv_transfer_params={"max_load_tokens": 0},
    )
    with patch.object(
        OffloadingConnectorScheduler, "get_num_new_matched_tokens", fake_base
    ):
        assert s.get_num_new_matched_tokens(req_zero_cap, 0) == (0, False)
    assert saw_cache_active == [False, False, False]
    assert mgr._l3_stats is None

    # 3. Normal eligible request prefetches (capped by max_num_new_tokens /
    # kv_transfer_params.max_load_tokens) without requiring `_acquire_step`,
    # and clears cache in finally.
    store.calls.clear()
    req_capped = SimpleNamespace(
        request_id="p1",
        skip_reading_prefix_cache=False,
        block_hashes=[b"b0", b"b1", b"b2"],
        kv_transfer_params={"max_load_tokens": 256},
    )
    with patch.object(
        OffloadingConnectorScheduler, "get_num_new_matched_tokens", fake_base
    ):
        # _scheduler uses tokens_per_chunk=128: cap=256 -> 2 chunks * 4 = 8 sub-hashes.
        assert s.get_num_new_matched_tokens(req_capped, 0) == (0, False)

    assert saw_cache_active[-1] is True
    assert mgr._lookup_cache is None
    assert mgr._l3_stats["prefetch_calls"] == 1
    assert len(store.calls_named("lookup")[0].args[0]) == 8


def test_unstaged_build_connector_meta_submits_loads_before_urgent_stores(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
    )
    k = _key(5)
    seed_global_entries(store, k)
    assert mgr.lookup(k, _ctx("R_load")) == LookupResult.HIT
    load_spec = mgr.prepare_load([k], _ctx("R_load"))
    mgr.prepare_store([k], _ctx("R_store"))

    s, _ = _scheduler(window_blocks=4)
    s._write_back = None
    s._staged = None
    s._raiden_manager = mgr
    s.manager = mgr
    s._fence_pending = {}
    s._wb_urgent = {"R_store"}

    meta = OffloadingConnectorMetadata(
        load_jobs={
            10: SimpleNamespace(
                req_id="R_load",
                src_spec=load_spec,
                dst_spec=GPULoadStoreSpec([7], group_sizes=[1], block_indices=[0]),
            )
        },
        store_jobs={
            20: SimpleNamespace(
                req_id="R_store",
                src_spec=GPULoadStoreSpec([8], group_sizes=[1], block_indices=[0]),
                dst_spec=RaidenLoadStoreSpec([k]),
            )
        },
        jobs_to_flush=set(),
    )

    def fake_base(self, sched_out):
        # Upstream build_connector_meta calls on_schedule_end before returning meta.
        mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))
        return meta

    sched_out = SimpleNamespace(num_scheduled_tokens={}, finished_req_ids=set())
    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        out = s.build_connector_meta(sched_out)

    # Load job 10 submitted first -> owns _hash_to_admission; urgent store 20
    # skips colliding key and finishes immediately without launching save().
    assert store.calls_named("save") == []
    assert len(store.calls_named("read_remote")) == 1
    assert out.finished_store_job_ids == [20]
    assert set(mgr._admissions) == {10}


def test_remote_poll_draining_local_paced_loads_releases_inflight_slots(monkeypatch):
    """Regression: C++ Raiden's poll_remote_read_status() shares load_tracker_
    with poll_load_status(). Local paced loads (done or failed) drained by
    poll_remote_read_status() must clear _inflight_loads and _inflight_run_starts
    so queued local loads do not deadlock."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        max_inflight_load_sub_blocks=3,
        max_inflight_load_runs=1,
    )
    k_rem = _key(1)
    k_loc1, k_loc2 = _key(2), _key(3)
    k_loc3, k_loc4 = _key(4), _key(5)
    seed_global_entries(store, k_rem, 1)
    for k in (k_loc1, k_loc2, k_loc3, k_loc4):
        seed_host_entries(store, k, 1)

    # Launch a remote read and two local paced loads (cap=3 sub-blocks, 1 run).
    # Job 10 (1 remote) + Job 11 (2 local) fill all 3 inflight slots; Job 12
    # stays queued until they clear.
    assert mgr.lookup(k_rem, _ctx("R_rem")) == LookupResult.HIT
    spec_rem = mgr.prepare_load([k_rem], _ctx("R_rem"))
    mgr.submit_load_job(10, [k_rem], [1], "R_rem", remote_slices=spec_rem.remote_slices)

    assert mgr.lookup(k_loc1, _ctx("R1")) == LookupResult.HIT
    assert mgr.lookup(k_loc2, _ctx("R1")) == LookupResult.HIT
    spec_1 = mgr.prepare_load([k_loc1, k_loc2], _ctx("R1"))
    mgr.submit_load_job(
        11, [k_loc1, k_loc2], [2, 3], "R1", host_block_ids=spec_1.host_block_ids
    )

    assert mgr.lookup(k_loc3, _ctx("R2")) == LookupResult.HIT
    assert mgr.lookup(k_loc4, _ctx("R2")) == LookupResult.HIT
    spec_2 = mgr.prepare_load([k_loc3, k_loc4], _ctx("R2"))
    mgr.submit_load_job(
        12, [k_loc3, k_loc4], [4, 5], "R2", host_block_ids=spec_2.host_block_ids
    )

    h_rem = sub_hashes(k_rem, 1)[0]
    h_loc1 = sub_hashes(k_loc1, 1)[0]
    h_loc2 = sub_hashes(k_loc2, 1)[0]
    h_loc3 = sub_hashes(k_loc3, 1)[0]
    h_loc4 = sub_hashes(k_loc4, 1)[0]
    assert mgr._inflight_loads == {h_rem, h_loc1, h_loc2}
    assert len(mgr._inflight_run_starts) == 1
    assert len(mgr._queued_loads) == 1

    # Simulate C++ PollLoadStatus() returning empty on the first call, then
    # PollRemoteReadStatus() returning the remote hash plus job 11's local
    # hashes (one done, one failed) that landed in the window between the two.
    poll_calls = 0

    def fake_poll_load():
        nonlocal poll_calls
        poll_calls += 1
        if poll_calls == 1:
            return [], [], [h_loc1, h_loc2]
        return [h_loc3, h_loc4], [], []

    def fake_poll_remote():
        return [h_rem, h_loc1], [h_loc2], []

    store.poll_load_status = fake_poll_load
    store.poll_remote_read_status = fake_poll_remote

    finished_1 = {j.job_id: j.success for j in mgr.poll_finished_jobs()}
    assert finished_1 == {10: True, 11: False}
    # Job 11's slots were released -> job 12 immediately launched!
    assert not mgr._queued_loads
    assert mgr._inflight_loads == {h_loc3, h_loc4}
    assert len(mgr._inflight_run_starts) == 1

    finished_2 = {j.job_id: j.success for j in mgr.poll_finished_jobs()}
    assert finished_2 == {12: True}
    assert not mgr._inflight_loads
    assert not mgr._inflight_run_starts


def test_asymmetric_e3_batched_dedup_bounds_global_rpcs_across_distributions(
    monkeypatch,
):
    """Asymmetric E3 (Prefill dedup_remote_stores=True without chunk-range
    split): global dedup probes must stay O(1) RPCs per flush instead of
    issuing one synchronous gRPC per key."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    keys = [_key(i) for i in range(64)]

    def _run(remote_indices, local_indices=(), storage_indices=()):
        store = FakeKVCacheStore()
        mgr = make_manager(
            store,
            num_blocks=256,
            global_registry_address="10.0.0.1:28500",
            store_server_ip="10.0.0.1",
            allow_remote_reads=True,
            dedup_remote_stores=True,
        )
        for i in local_indices:
            seed_host_entries(store, keys[i])
        for i in remote_indices:
            seed_global_entries(store, keys[i])
        for i in storage_indices:
            seed_storage_entries(store, keys[i])
        store.calls.clear()
        out = mgr.prepare_store(keys, _ctx("p_e3"))
        global_rpcs = [c for c in store.calls_named("lookup") if c.args[1] is True]
        return out, mgr, len(global_rpcs)

    # 1. All 64 keys already resident on Decode: 100% deduped in 1 global RPC.
    out, mgr, rpcs = _run(range(64))
    assert out.keys_to_store == []
    assert mgr._stats["store_keys_remote_skipped"] == 64
    assert rpcs == 1

    # 2. 32 remote prefix + 32 cold suffix: 100% prefix deduped in <= 2 RPCs.
    out, mgr, rpcs = _run(range(32))
    assert out.keys_to_store == keys[32:]
    assert mgr._stats["store_keys_remote_skipped"] == 32
    assert rpcs <= 2

    # 3. All 64 cold: stored cleanly in <= 2 RPCs (not 64!).
    out, mgr, rpcs = _run(())
    assert out.keys_to_store == keys
    assert mgr._stats["store_keys_remote_skipped"] == 0
    assert rpcs <= 2

    # 4. Evicted head [0..15] + Decode-resident tail [16..63]: bisects in <= 8
    #    RPCs and skips the entire 48-key remote tail.
    out, mgr, rpcs = _run(range(16, 64))
    assert out.keys_to_store == keys[:16]
    assert mgr._stats["store_keys_remote_skipped"] == 48
    assert rpcs <= 8

    # 5. Mid-chain hole at index 24: [0..23] and [25..63] remote.
    out, mgr, rpcs = _run([i for i in range(64) if i != 24])
    assert out.keys_to_store == [keys[24]]
    assert mgr._stats["store_keys_remote_skipped"] == 63
    assert rpcs <= 8

    # 6. Local hits skipped with 0 global RPCs; storage-only keys still offered.
    out, mgr, rpcs = _run(range(16, 48), local_indices=range(16), storage_indices=(50,))
    assert out.keys_to_store == keys[48:]
    assert mgr._stats["store_keys_resident"] == 16
    assert mgr._stats["store_keys_remote_skipped"] == 32
    assert rpcs <= 2


@pytest.mark.parametrize("dedup_remote_stores", [True, False])
def test_asymmetric_e3_write_back_store_ahead_dedups_and_reuses_step_cache(
    monkeypatch, dedup_remote_stores
):
    """End-to-end per-block write-back (`late_store=True, hold_all_chunks=True`,
    no chunk-range split): Prefill skips Decode-resident chunks when
    `dedup_remote_stores=True`, shares the per-step dedup cache between
    `_wb_store_ahead` (`keys_to_store`) and `prepare_store`, and clears it at
    step end. Parametrized with `dedup_remote_stores=False` as a must-fail
    control confirming the dedup flag actually gates skipping."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
        dedup_remote_stores=dedup_remote_stores,
    )
    s, _ = _scheduler(window_blocks=4, num_blocks=16)
    s._write_back = WriteBackPolicy(
        window_blocks=4,
        granularity="block",
        late_store=True,
        hold_all_chunks=True,
        store_ahead_factor=2,
    )
    s._raiden_manager = mgr
    s.manager = mgr
    assert not s._has_store_chunk_range()

    # Blocks 1..4 are in the near window; blocks 5..8 are in store-ahead.
    # Decode holds chunks 0..3 (blocks 1..4) in its DRAM; chunks 4..7 are cold.
    byte_keys = [_key(i) for i in range(8)]
    for k in byte_keys[:4]:
        seed_global_entries(store, k)

    _held(s, "r_p", [1, 2, 3, 4, 5, 6, 7, 8])
    s._req_status["r_p"].req_context = _ctx("r_p")
    s._req_status["r_p"].group_states[0].offload_keys = list(byte_keys)
    store.calls.clear()

    prepared_keys: list = []

    def fake_base(self, sched_out):
        for rid in sched_out.num_scheduled_tokens:
            st = self._req_status[rid]
            out = self.manager.prepare_store(
                st.group_states[0].offload_keys, st.req_context
            )
            if out is not None:
                prepared_keys.extend(out.keys_to_store)
        return OffloadingConnectorMetadata(
            load_jobs={}, store_jobs={}, jobs_to_flush=set()
        )

    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
        kv_cache_block_copies=[],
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
        patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base),
    ):
        s.build_connector_meta(sched_out)

    global_rpcs = [c for c in store.calls_named("lookup") if c.args[1] is True]
    assert mgr._store_dedup_cache is None

    if dedup_remote_stores:
        # Chunks 0..3 skipped (resident on Decode); only cold chunks 4..7 stored.
        assert prepared_keys == byte_keys[4:]
        assert mgr._stats["store_keys_remote_skipped"] == 4
        # Store-ahead probed chunks 4..7 (<=2 RPCs) and cached them, so
        # prepare_store re-used those 4 verdicts (0 extra RPCs for 4..7) and
        # batch-probed chunks 0..3 in 1 RPC (total <= 3 RPCs, not 12!).
        assert mgr._l3_stats["dedup_cache_hits"] == 4
        assert len(global_rpcs) <= 3
    else:
        assert prepared_keys == byte_keys
        assert mgr._stats["store_keys_remote_skipped"] == 0
        assert len(global_rpcs) == 0


@pytest.mark.parametrize(
    ("dedup_remote_stores", "schedule_end_before_store"),
    [(True, True), (True, False), (False, True)],
)
def test_write_through_build_connector_meta_shares_step_dedup_cache(
    monkeypatch, dedup_remote_stores, schedule_end_before_store
):
    """Write-through `build_connector_meta` (e.g., Decode with
    `allow_remote_reads=False, dedup_remote_stores=True`) keeps the per-step
    dedup verdict cache alive across `on_schedule_end` (both pre-store and
    post-store call orders), reuses verdicts across requests in the same step,
    and clears it in `finally`, including on exceptions."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.2",
        allow_remote_reads=False,
        dedup_remote_stores=dedup_remote_stores,
    )
    assert mgr.remote_reads_enabled is False
    assert mgr.dedup_remote_stores_enabled is dedup_remote_stores

    s, _ = _scheduler(window_blocks=4, num_blocks=16)
    s._write_back = None
    s._store_chunk_min = 0
    s._store_chunk_max = 4
    s._raiden_manager = mgr
    s.manager = mgr

    keys = [_key(i) for i in range(4)]
    for k in keys[:3]:
        seed_global_entries(store, k)

    r1_keys = [keys[0], keys[1], keys[2], keys[3]]
    r2_keys = [keys[0], keys[1], keys[2]]
    for rid, rkeys in (("r1", r1_keys), ("r2", r2_keys)):
        s._req_status[rid] = SimpleNamespace(
            req_context=_ctx(rid),
            group_states=[SimpleNamespace(offload_keys=list(rkeys))],
        )
    store.calls.clear()

    prepared: dict[str, list] = {}
    end_ctx = ScheduleEndContext(new_req_ids=(), preempted_req_ids=())

    def fake_base(self, sched_out):
        if schedule_end_before_store:
            self.manager.on_schedule_end(end_ctx)
        for rid in ("r1", "r2"):
            st = self._req_status[rid]
            out = self.manager.prepare_store(
                st.group_states[0].offload_keys, st.req_context
            )
            prepared[rid] = list(out.keys_to_store) if out is not None else []
        if not schedule_end_before_store:
            self.manager.on_schedule_end(end_ctx)
        return OffloadingConnectorMetadata(
            load_jobs={}, store_jobs={}, jobs_to_flush=set()
        )

    sched_out = SimpleNamespace(finished_req_ids=set())
    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        s.build_connector_meta(sched_out)

    global_rpcs = [c for c in store.calls_named("lookup") if c.args[1] is True]
    assert mgr._store_dedup_cache is None

    if dedup_remote_stores:
        assert prepared["r1"] == [keys[3]]
        assert prepared["r2"] == []
        assert mgr._stats["store_keys_remote_skipped"] == 6
        # r1 batch-probed keys[0..3] (1 prefix RPC resolved keys[0..2] as
        # remote and stopped at cold keys[3]); r2 hit cache for all 3 keys ->
        # exactly 1 global RPC total (2 without the step cache).
        assert mgr._l3_stats["dedup_cache_hits"] == 3
        assert len(global_rpcs) == 1
    else:
        assert prepared["r1"] == r1_keys
        # keys[0..2] are already in _inflight_store_keys from r1.
        assert prepared["r2"] == []
        assert mgr._stats["store_keys_remote_skipped"] == 0
        assert len(global_rpcs) == 0

    # Exception safety: dedup cache must be cleared if base build raises.
    def boom_base(self, sched_out):
        if dedup_remote_stores:
            assert mgr._store_dedup_cache is not None
        raise RuntimeError("boom")

    with (
        patch.object(OffloadingConnectorScheduler, "build_connector_meta", boom_base),
        pytest.raises(RuntimeError, match="boom"),
    ):
        s.build_connector_meta(sched_out)
    assert mgr._store_dedup_cache is None


def test_asymmetric_e3_prefetch_crosses_multiple_remote_local_islands(monkeypatch):
    """Without a static chunk-range split, a prompt's blocks can alternate
    between Decode DRAM (REMOTE) and Prefill DRAM (LOCAL). Prefetch must cross
    multiple islands in O(islands) global RPCs rather than falling back to
    per-key RPCs after the first local island."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    # 21 keys: [0..3] REMOTE, [4..7] LOCAL, [8..15] REMOTE, [16..19] LOCAL, [20] MISS.
    keys = [_key(i) for i in range(21)]
    for i in list(range(0, 4)) + list(range(8, 16)):
        seed_global_entries(store, keys[i])
    for i in list(range(4, 8)) + list(range(16, 20)):
        seed_host_entries(store, keys[i])

    store.calls.clear()
    mgr.prefetch_lookup_prefix(keys)
    global_rpcs = [c for c in store.calls_named("lookup") if c.args[1] is True]
    assert len(global_rpcs) == 3  # 2 remote islands + 1 terminal miss check

    calls_after_prefetch = len(store.calls_named("lookup"))
    for k in keys[:20]:
        assert mgr.lookup(k, _ctx("p_island")) == LookupResult.HIT
    assert mgr.lookup(keys[20], _ctx("p_island")) == LookupResult.MISS
    # Every hit and the terminal miss served from cache with 0 extra lookups.
    assert len(store.calls_named("lookup")) == calls_after_prefetch


def test_asymmetric_e3_prepare_load_linear_for_peer_remote_runs(monkeypatch):
    """`prepare_load` over long REMOTE peer runs must issue O(N) total sub-hash
    probes instead of O(N^2) suffix copies, while still preferring local DRAM
    if a block landed locally between lookup() and prepare_load()."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=128,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    keys = [_key(i) for i in range(64)]
    for k in keys[:10]:
        seed_host_entries(store, k, 1)
    for k in keys[10:54]:
        seed_global_entries(store, k, 1)
    for k in keys[54:]:
        seed_host_entries(store, k, 1)

    for k in keys:
        assert mgr.lookup(k, _ctx("p_lin")) == LookupResult.HIT
    # Block 20 and 21 land locally between lookup() and prepare_load():
    # both must load locally (regression guard for probe_end continuation).
    seed_host_entries(store, keys[20], 1)
    seed_host_entries(store, keys[21], 1)

    store.calls.clear()
    spec = mgr.prepare_load(keys, _ctx("p_lin"))
    assert spec.pinned
    total_probed = sum(len(c.args[0]) for c in store.calls_named("lookup"))
    assert total_probed <= 2 * len(keys)
    assert keys[20] not in spec.remote_slices
    assert keys[21] not in spec.remote_slices
    assert len(spec.remote_slices) == 42  # 44 remote minus 2 overridden local


def test_asymmetric_e3_peer_eviction_during_read_remote_marks_unloadable_for_recompute(
    monkeypatch,
):
    """If Decode evicts a block between Prefill's lookup and read_remote,
    both unstaged and staged paths fail the load cleanly without leaking pins
    or queued locks, mark the evicted key and its suffix unloadable so retry
    reloads only the surviving prefix and recomputes the rest."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")

    # 1. Unstaged path: Decode evicts k3 mid-read_remote.
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    keys = [_group_key(i, 0) for i in range(6)]
    for k in keys:
        seed_global_entries(store, k, 1)
    req_ctx = _ctx("req_recompute")
    mgr.on_new_request(req_ctx)

    for k in keys:
        assert mgr.lookup(k, req_ctx) == LookupResult.HIT
    spec = mgr.prepare_load(keys, req_ctx)
    mgr.submit_load_job(
        1, keys, list(range(6)), "req_recompute", remote_slices=spec.remote_slices
    )

    # Decode evicted k3: k0..k2, k4..k5 succeed, k3 fails.
    hs = [sub_hashes(k, 1)[0] for k in keys]
    store._remote_done.extend([hs[0], hs[1], hs[2], hs[4], hs[5]])
    store._remote_failed.append(hs[3])
    (finished,) = mgr.poll_finished_jobs()
    assert finished.job_id == 1
    assert finished.req_id == "req_recompute"
    assert finished.success is False
    assert store.pinned_hashes() == {}

    # On retry (even with prefetch_lookup_prefix active), k0..k2 hit while
    # k3..k5 return MISS so vLLM recomputes from k3 without retrying k3 forever.
    mgr.prefetch_lookup_prefix(keys)
    assert [mgr.lookup(k, req_ctx) for k in keys] == [
        LookupResult.HIT,
        LookupResult.HIT,
        LookupResult.HIT,
        LookupResult.MISS,
        LookupResult.MISS,
        LookupResult.MISS,
    ]
    mgr.clear_lookup_cache()

    # 2. Staged multi-part path: part 0 succeeds, part 1 hits Decode eviction,
    #    part 2 is abandoned cleanly and failed_load_req_ids triggers recompute.
    store_s = FakeKVCacheStore()
    mgr_s = make_manager(
        store_s,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    staged = StagedTransferScheduler(mgr_s, num_rows=4, num_workers=1)
    mgr_s.set_queued_remote_probe(staged.is_remote_sub_hash_queued)
    # max_part_rows = 2 -> 6 keys split into 3 parts of 2 blocks.
    req_s = _ctx("req_staged_recompute")
    mgr_s.on_new_request(req_s)
    for k in keys:
        seed_global_entries(store_s, k, 1)
        assert mgr_s.lookup(k, req_s) == LookupResult.HIT
    spec_s = mgr_s.prepare_load(keys, req_s)
    staged.add_load_job(
        9,
        keys,
        list(range(6)),
        "req_staged_recompute",
        pinned=spec_s.pinned,
        remote_slices=spec_s.remote_slices,
    )
    # Part 0 (k0, k1) and Part 1 (k2, k3) launch (4 rows); Part 2 (k4, k5) queues.
    staged.step(StagedStepOutput())
    assert staged.is_remote_sub_hash_queued(hs[4])
    assert staged.is_remote_sub_hash_queued(hs[5])

    # Part 0 succeeds; Part 1 fails on k3 (evicted on Decode).
    store_s._remote_done.extend([hs[0], hs[1], hs[2]])
    store_s._remote_failed.append(hs[3])
    out = StagedStepOutput()
    staged.step(out)
    assert out.finished_load_jobs == {9: "req_staged_recompute"}
    assert out.failed_load_req_ids == {"req_staged_recompute"}
    assert not staged.is_remote_sub_hash_queued(hs[4])
    assert not staged.is_remote_sub_hash_queued(hs[5])
    assert store_s.pinned_hashes() == {}
    # Return Part 0's unpacking rows -> all 4 staging rows free.
    staged.on_unpacked({part_id: 1 for part_id in out.unpacks})
    assert staged.rows.num_free == 4
    # Retry sees k0..k2 HIT and k3 MISS.
    assert [mgr_s.lookup(k, req_s) for k in keys[:4]] == [
        LookupResult.HIT,
        LookupResult.HIT,
        LookupResult.HIT,
        LookupResult.MISS,
    ]


def test_mixed_and_remote_loads_obey_max_inflight_load_budget(monkeypatch):
    """Mixed (remote + local) loads must be paced by _max_inflight_loads so
    neither read_remote nor local load bursts bypass the H2D budget."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        max_inflight_load_sub_blocks=2,
    )
    rem_keys = [_key(1), _key(2), _key(3)]
    loc_keys = [_key(4), _key(5), _key(6)]
    for k in rem_keys:
        seed_global_entries(store, k, 1)
    # Put all 3 remote keys on one Decode peer so the single peer batch splits
    # across the cap=2 pacing boundary.
    h_rem = [sub_hashes(k, 1)[0] for k in rem_keys]
    h_loc = [sub_hashes(k, 1)[0] for k in loc_keys]
    shared_peer = store.global_entries[h_rem[0]].raiden_id
    for h in h_rem[1:]:
        store.global_entries[h].raiden_id = shared_peer
    for k in loc_keys:
        seed_host_entries(store, k, 1)

    req = _ctx("R_mix")
    mgr.on_new_request(req)
    all_keys = rem_keys + loc_keys
    for k in all_keys:
        assert mgr.lookup(k, req) == LookupResult.HIT
    spec = mgr.prepare_load(all_keys, req)
    mgr.submit_load_job(
        42,
        all_keys,
        [10, 11, 12, 13, 14, 15],
        "R_mix",
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )

    # Wave 1: only 2 remote sub-blocks launch (cap=2); local has not launched.
    assert mgr._inflight_loads == {h_rem[0], h_rem[1]}
    assert len(store.calls_named("read_remote")) == 1
    assert store.calls_named("read_remote")[0].args[0] == [h_rem[0], h_rem[1]]
    assert store.calls_named("load") == []
    assert len(mgr._queued_loads) == 1

    # Complete Wave 1 -> Wave 2 launches remaining 1 remote + 1 local (total 2).
    store.complete_remote_read([h_rem[0], h_rem[1]])
    assert mgr.poll_finished_jobs() == []
    assert mgr._inflight_loads == {h_rem[2], h_loc[0]}
    assert len(store.calls_named("read_remote")) == 2
    assert store.calls_named("read_remote")[1].args[0] == [h_rem[2]]
    assert len(store.calls_named("load")) == 1
    assert store.calls_named("load")[0].args[0] == [h_loc[0]]
    assert len(mgr._inflight_loads) <= 2

    # Complete Wave 2 -> Wave 3 launches final 2 local sub-blocks.
    store.complete_remote_read([h_rem[2]])
    store.complete_load([h_loc[0]])
    assert mgr.poll_finished_jobs() == []
    assert mgr._inflight_loads == {h_loc[1], h_loc[2]}
    assert not mgr._queued_loads
    assert len(store.calls_named("load")) == 2
    assert store.calls_named("load")[1].args[0] == [h_loc[1], h_loc[2]]

    # Complete Wave 3 -> job finishes cleanly, 0 leaked pins or inflight slots.
    store.complete_load([h_loc[1], h_loc[2]])
    finished = mgr.poll_finished_jobs()
    assert [(j.job_id, j.success) for j in finished] == [(42, True)]
    assert not mgr._inflight_loads
    assert store.pinned_hashes() == {}


def test_paced_mixed_load_partial_launch_failure_releases_local_pins(monkeypatch):
    """If a subsequent paced read_remote chunk fails to launch, unlaunched
    remote AND local sub-blocks fail cleanly, the admission waits for already
    in-flight chunks, and finalizer releases all unspent local pins once."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        max_inflight_load_sub_blocks=1,
    )
    k_r0, k_r1 = _key(10), _key(11)
    k_l0, k_l1 = _key(12), _key(13)
    seed_global_entries(store, k_r0, 1)
    seed_global_entries(store, k_r1, 1)
    seed_host_entries(store, k_l0, 1)
    seed_host_entries(store, k_l1, 1)

    req = _ctx("R_fail")
    mgr.on_new_request(req)
    keys = [k_r0, k_r1, k_l0, k_l1]
    for k in keys:
        assert mgr.lookup(k, req) == LookupResult.HIT
    spec = mgr.prepare_load(keys, req)
    mgr.submit_load_job(
        77,
        keys,
        [1, 2, 3, 4],
        "R_fail",
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )
    h_r0 = sub_hashes(k_r0, 1)[0]
    assert mgr._inflight_loads == {h_r0}

    # Second read_remote launch fails when slot opens.
    orig_read_remote = store.read_remote
    calls = 0

    def flaky_read_remote(hashes, slices, device_ids):
        nonlocal calls
        calls += 1
        return False if calls == 1 else orig_read_remote(hashes, slices, device_ids)

    store.read_remote = flaky_read_remote
    store._remote_done.append(h_r0)
    finished = mgr.poll_finished_jobs()
    assert [(j.job_id, j.success) for j in finished] == [(77, False)]
    assert not mgr._queued_loads
    assert not mgr._inflight_loads
    # Local pins for unlaunched k_l0 and k_l1 were released, remote hashes not.
    assert store.pinned_hashes() == {}
    # Failed k_r1 and subsequent keys are marked unloadable for R_fail.
    assert mgr.lookup(k_r0, req) == LookupResult.HIT
    assert mgr.lookup(k_r1, req) == LookupResult.MISS
    assert mgr.lookup(k_l0, req) == LookupResult.MISS


def test_drain_cancels_queued_mixed_load_remote_and_local(monkeypatch):
    """drain_jobs cancels both queued remote and queued local sub-blocks of a
    paced mixed load and releases local pins cleanly when the live piece lands."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        max_inflight_load_sub_blocks=1,
    )
    k_r0, k_r1, k_l0 = _key(20), _key(21), _key(22)
    seed_global_entries(store, k_r0, 1)
    seed_global_entries(store, k_r1, 1)
    seed_host_entries(store, k_l0, 1)

    req = _ctx("R_drain")
    mgr.on_new_request(req)
    for k in (k_r0, k_r1, k_l0):
        assert mgr.lookup(k, req) == LookupResult.HIT
    spec = mgr.prepare_load([k_r0, k_r1, k_l0], req)
    mgr.submit_load_job(
        88,
        [k_r0, k_r1, k_l0],
        [5, 6, 7],
        "R_drain",
        host_block_ids=spec.host_block_ids,
        remote_slices=spec.remote_slices,
    )
    h_r0 = sub_hashes(k_r0, 1)[0]
    assert mgr._inflight_loads == {h_r0}
    assert len(mgr._queued_loads) == 1

    store._remote_done.append(h_r0)
    drained = mgr.drain_jobs({88})
    assert [(j.job_id, j.success) for j in drained] == [(88, False)]
    assert not mgr._queued_loads
    assert not mgr._inflight_loads
    assert store.pinned_hashes() == {}


def test_paced_multi_remote_mid_launch_failure_fails_remaining_remote_chunks(
    monkeypatch,
):
    """When a 3+ sub-block remote load fails on its 2nd paced read_remote()
    launch, every remaining unlaunched remote sub-block is also failed so the
    admission finalizes without hanging."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        max_inflight_load_sub_blocks=1,
    )
    keys = [_key(30), _key(31), _key(32)]
    for k in keys:
        seed_global_entries(store, k, 1)
    hs = [sub_hashes(k, 1)[0] for k in keys]
    shared_peer = store.global_entries[hs[0]].raiden_id
    for h in hs[1:]:
        store.global_entries[h].raiden_id = shared_peer

    req = _ctx("R_3rem")
    mgr.on_new_request(req)
    for k in keys:
        assert mgr.lookup(k, req) == LookupResult.HIT
    spec = mgr.prepare_load(keys, req)
    mgr.submit_load_job(91, keys, [1, 2, 3], "R_3rem", remote_slices=spec.remote_slices)
    assert mgr._inflight_loads == {hs[0]}

    # Fail the 2nd chunk launch (hs[1]); hs[2] is still queued in remote_batches.
    store.read_remote = lambda *_a, **_kw: False
    store._remote_done.append(hs[0])
    finished = mgr.poll_finished_jobs()
    assert [(j.job_id, j.success) for j in finished] == [(91, False)]
    assert not mgr._queued_loads
    assert not mgr._inflight_loads
    assert mgr.lookup(keys[1], req) == LookupResult.MISS
    assert mgr.lookup(keys[2], req) == LookupResult.MISS


@pytest.mark.parametrize("fail_kind", ["remote", "local"])
def test_paced_final_piece_launch_failure_preserves_next_queued_job(
    monkeypatch, fail_kind
):
    """When job 1's final piece was already popped from _queued_loads and then
    fails to launch, _launch_queued_loads must NOT pop job 2 behind it."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        max_inflight_load_sub_blocks=1,
    )
    k1_a, k1_b = _key(40), _key(41)
    k2_a = _key(42)
    if fail_kind == "remote":
        for k in (k1_a, k1_b):
            seed_global_entries(store, k, 1)
    else:
        for k in (k1_a, k1_b):
            seed_host_entries(store, k, 1)
    seed_host_entries(store, k2_a, 1)

    req1, req2 = _ctx("R_j1"), _ctx("R_j2")
    mgr.on_new_request(req1)
    mgr.on_new_request(req2)
    for k in (k1_a, k1_b):
        assert mgr.lookup(k, req1) == LookupResult.HIT
    assert mgr.lookup(k2_a, req2) == LookupResult.HIT

    spec1 = mgr.prepare_load([k1_a, k1_b], req1)
    spec2 = mgr.prepare_load([k2_a], req2)
    mgr.submit_load_job(
        101,
        [k1_a, k1_b],
        [1, 2],
        "R_j1",
        host_block_ids=spec1.host_block_ids,
        remote_slices=spec1.remote_slices,
    )
    mgr.submit_load_job(
        102,
        [k2_a],
        [3],
        "R_j2",
        host_block_ids=spec2.host_block_ids,
        remote_slices=spec2.remote_slices,
    )
    h1_a = sub_hashes(k1_a, 1)[0]
    h2_a = sub_hashes(k2_a, 1)[0]
    assert mgr._inflight_loads == {h1_a}
    assert len(mgr._queued_loads) == 2

    # Job 1's final piece (k1_b) pops job 1 before launch, then fails launch;
    # job 2 (k2_a) must remain queued and immediately launch in the same loop.
    if fail_kind == "remote":
        store.read_remote = lambda *_a, **_kw: False
        store._remote_done.append(h1_a)
    else:
        orig_load = store.load
        fail_once = [True]

        def flaky_load(hashes, device_ids):
            if fail_once[0]:
                fail_once[0] = False
                return False
            return orig_load(hashes, device_ids)

        store.load = flaky_load
        store.complete_load([h1_a])

    finished = mgr.poll_finished_jobs()
    assert [(j.job_id, j.success) for j in finished] == [(101, False)]
    assert not mgr._queued_loads
    assert mgr._inflight_loads == {h2_a}

    store.complete_load([h2_a])
    finished2 = mgr.poll_finished_jobs()
    assert [(j.job_id, j.success) for j in finished2] == [(102, True)]
    assert not mgr._inflight_loads
    assert store.pinned_hashes() == {}


def test_count_resident_prefix_tiers_tracks_local_and_remote_chunks(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    keys = [_key(i) for i in range(6)]
    seed_host_entries(store, keys[0], 1)
    seed_global_entries(store, keys[1], 1)
    seed_global_entries(store, keys[2], 1)
    seed_host_entries(store, keys[3], 1)
    # keys[4] missing -> stops at 4 chunks: [local, remote, remote, local].
    store.calls.clear()
    assert mgr.count_resident_prefix_tiers(keys) == [False, True, True, False]
    assert len([c for c in store.calls_named("lookup") if c.args[1] is True]) == 1

    # When allow_remote_reads=False, all resident chunks are local (False).
    mgr_local = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.2",
        allow_remote_reads=False,
    )
    assert mgr_local.count_resident_prefix_tiers(keys[:1]) == [False]


def test_connector_tiered_probe_clamping_swa_cap_and_eligibility(monkeypatch):
    from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group
    from vllm_torchtpu.offload.draft_swa import DraftSwaSidecarDirectory
    from vllm_torchtpu.offload.raiden_connector import make_offload_key

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _StopAtBoundaryStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    grp = _group(0, tokens_per_block=1024, tokens_per_chunk=1024)
    grp.hashes_per_chunk = 1
    sched = _bare_scheduler([grp])
    sched._raiden_manager = mgr
    hashes = [f"bh-{i}".encode() for i in range(5)]
    keys = [make_offload_key(h, 0) for h in hashes]
    # Chunks 0, 1 remote (Decode DRAM); chunks 2, 3 local (Prefill DRAM).
    seed_global_entries(store, keys[0], 1)
    seed_global_entries(store, keys[1], 1)
    seed_host_entries(store, keys[2], 1)
    seed_host_entries(store, keys[3], 1)

    req_full = SimpleNamespace(
        num_tokens=4 * 1024,
        block_hashes=hashes[:4],
        skip_reading_prefix_cache=False,
    )
    # limit = 4095 -> 2048 remote + 2047 local = 4095 total.
    assert sched.has_probeable_external_prefix(req_full, 0) is True
    assert sched.peek_external_prefix_tokens_by_tier(req_full, 0) == (2047, 2048)
    assert sched.peek_external_prefix_tokens(req_full, 0) == 4095
    # Already 4096 tokens in HBM (4 full blocks, 0 chunks left): ineligible (0 RPC).
    store.calls.clear()
    assert sched.has_probeable_external_prefix(req_full, 4 * 1024) is False
    assert sched.peek_external_prefix_tokens_by_tier(req_full, 4 * 1024) == (0, 0)
    assert store.calls == []

    # DraftSwaSidecarDirectory caps chunks [2, 3] (missing draft in SWA window)
    # -> truncates local tail while preserving exact remote prefix [0, 1].
    req_swa = SimpleNamespace(
        num_tokens=5 * 1024,
        block_hashes=hashes,
        skip_reading_prefix_cache=False,
    )
    sched._draft_sidecar_dir = DraftSwaSidecarDirectory(
        capacity=8, sliding_window=2048, logical_block_tokens=1024, root_blocks=0
    )
    # With sliding_window=2048 and prompt=5120, first_swa=3; chunk 3 is missing
    # from draft sidecar, so host hit caps at 3 chunks: 2 remote + 1 local.
    assert sched.peek_external_prefix_tokens_by_tier(req_swa, 0) == (1024, 2048)

    # Also verify capping drops a REMOTE tail chunk (chunk 3 remote, capped to 3).
    store_r = _StopAtBoundaryStore()
    mgr_r = make_manager(
        store_r,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    for k in keys[:4]:
        seed_global_entries(store_r, k, 1)
    sched._raiden_manager = mgr_r
    assert sched.peek_external_prefix_tokens_by_tier(req_swa, 0) == (0, 3072)


def test_contiguous_alloc_scan_factor_env_override(monkeypatch):
    from vllm.v1.core.block_pool import BlockPool

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    spec = SimpleNamespace(extra_config={"contiguous_alloc_scan_factor": 5})
    vllm_cfg = SimpleNamespace()
    kv_cfg = SimpleNamespace()

    def _fake_super_init(self, _spec, _vllm_cfg, _kv_cfg):
        self.manager = make_manager(FakeKVCacheStore())
        self.config = SimpleNamespace(num_workers=1)

    with patch(
        "vllm_torchtpu.offload.raiden_connector.OffloadingConnectorScheduler.__init__",
        _fake_super_init,
    ):
        monkeypatch.setenv("TPU_RAIDEN_CONTIGUOUS_ALLOC_SCAN_FACTOR", "1")
        s_off = TPURaidenOffloadingScheduler(spec, vllm_cfg, kv_cfg)
        assert s_off._contiguous_alloc_scan_factor == 1
        pool_off = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
        s_off.attach_block_pool(pool_off)
        assert getattr(pool_off, "_tpu_contiguous_alloc", False) is False

        monkeypatch.delenv("TPU_RAIDEN_CONTIGUOUS_ALLOC_SCAN_FACTOR", raising=False)
        s_default = TPURaidenOffloadingScheduler(spec, vllm_cfg, kv_cfg)
        assert s_default._contiguous_alloc_scan_factor == 5
        pool_on = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
        s_default.attach_block_pool(pool_on)
        assert getattr(pool_on, "_tpu_contiguous_alloc", False) is True


def test_offload_namespace_isolates_fine_hash_unit():
    from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            model="minimax-m3", revision="main", quantization="fp8"
        ),
        cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
    )
    kwargs = dict(
        kernel_block_size=128,
        per_block_shape=(128, 1, 576),
        kv_dtype="torch.bfloat16",
        device_block_size=128,
        world_size=8,
        num_kv_cache_groups=1,
        num_kv_cache_tensors=1,
        cp_geometry=(1, 8, 128),
    )
    ns_default = derive_offload_namespace(vllm_cfg, **kwargs)
    ns_none = derive_offload_namespace(vllm_cfg, **kwargs, hash_block_size=None)
    ns_128 = derive_offload_namespace(vllm_cfg, **kwargs, hash_block_size=128)
    ns_256 = derive_offload_namespace(vllm_cfg, **kwargs, hash_block_size=256)
    assert ns_default == ns_none
    assert ns_128 != ns_default
    assert ns_128 != ns_256


def test_unaligned_fine_prefix_skips_probe_and_prefetch(monkeypatch):
    """When hashes_per_chunk > 1 and num_local_tokens ends mid-chunk, offload
    eligibility, tiered warmth probing, and remote lookup prefetch must
    short-circuit with zero RPCs (matching _patch_vllm_offload_fine_prefix_alignment).
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import make_offload_key

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = FakeKVCacheStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    # 1024-token chunks with 128-token fine hashes (hashes_per_chunk = 8).
    fine_hashes = [f"h{i}".encode() for i in range(24)]
    for chunk_idx in range(3):
        seed_global_entries(
            store, make_offload_key(fine_hashes[(chunk_idx + 1) * 8 - 1], 0), 1
        )
    s, _ = _scheduler(window_blocks=4)
    s._raiden_manager = mgr
    s.manager = mgr
    s.config = SimpleNamespace(
        kv_group_configs=(
            SimpleNamespace(
                group_idx=0,
                tokens_per_block=1024,
                tokens_per_chunk=1024,
                hashes_per_chunk=8,
                sliding_window_size_in_chunks=None,
                is_eagle_group=False,
            ),
        ),
        blocks_per_chunk=1,
    )
    req = SimpleNamespace(
        request_id="fine-req",
        num_tokens=3072,
        block_hashes=fine_hashes,
        skip_reading_prefix_cache=False,
        kv_transfer_params=None,
    )

    # Mid-chunk hit (1024 + 128 = 1152): probe & prefetch must skip (0 RPCs).
    store.calls.clear()
    assert s.has_probeable_external_prefix(req, 1152) is False
    assert s.peek_external_prefix_tokens_by_tier(req, 1152) == (0, 0)
    with patch.object(
        OffloadingConnectorScheduler,
        "get_num_new_matched_tokens",
        lambda _self, _req, _n, *_a, **_kw: (0, False),
    ):
        assert s.get_num_new_matched_tokens(req, 1152) == (0, False)
    assert store.calls_named("lookup") == []

    # Chunk-aligned hit (1024): probe & prefetch DO run and find chunks 1..2.
    assert s.has_probeable_external_prefix(req, 1024) is True
    assert s.peek_external_prefix_tokens_by_tier(req, 1024) == (0, 2047)
    store.calls.clear()
    with patch.object(
        OffloadingConnectorScheduler,
        "get_num_new_matched_tokens",
        lambda _self, _req, _n, *_a, **_kw: (0, False),
    ):
        assert s.get_num_new_matched_tokens(req, 1024) == (0, False)
    assert len(store.calls_named("lookup")) == 1


def test_peek_external_prefix_lazy_generator_local_vs_remote_and_swa_cap(monkeypatch):
    """When allow_remote_reads=False, peek_external_prefix_tokens_by_tier passes
    a lazy generator to count_resident_prefix so block-0 misses stop after the
    first probe batch, still caps via DraftSwaSidecarDirectory on hits, and
    keeps allow_remote_reads=True tiered scoring identical."""
    from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group
    from vllm_torchtpu.offload import raiden_connector as rc_mod
    from vllm_torchtpu.offload.draft_swa import DraftSwaSidecarDirectory
    from vllm_torchtpu.offload.raiden_store import _RESIDENT_PROBE_FIRST_BATCH

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    n_blocks = 64
    hashes = [f"lazy-{i}".encode() for i in range(n_blocks)]
    req = SimpleNamespace(
        num_tokens=n_blocks * 1024,
        block_hashes=hashes,
        skip_reading_prefix_cache=False,
    )
    grp = _group(0, tokens_per_block=1024, tokens_per_chunk=1024)
    grp.hashes_per_chunk = 1

    store_local = _StopAtBoundaryStore()
    mgr_local = make_manager(
        store_local,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=False,
    )
    sched = _bare_scheduler([grp])
    sched._raiden_manager = mgr_local

    orig_make_key = rc_mod.make_offload_key
    key_calls: list[bytes] = []

    def _spy_make_key(block_hash, group_idx):
        key_calls.append(block_hash)
        return orig_make_key(block_hash, group_idx)

    monkeypatch.setattr(rc_mod, "make_offload_key", _spy_make_key)

    # 1. Block-0 miss on 64-block prompt: stops after first probe batch (4 keys),
    # never materializing all 64 offload keys.
    assert sched.peek_external_prefix_tokens_by_tier(req, 0) == (0, 0)
    assert len(key_calls) == _RESIDENT_PROBE_FIRST_BATCH
    assert len(key_calls) < n_blocks

    # 2. Local hit (6 chunks) with DraftSwaSidecarDirectory capping: caps using
    # ONLY the 6 hit keys (never all 64).
    req_7 = SimpleNamespace(
        num_tokens=7 * 1024,
        block_hashes=hashes[:7],
        skip_reading_prefix_cache=False,
    )
    for i in range(6):
        seed_host_entries(store_local, orig_make_key(hashes[i], 0), 1)
    sidecar = DraftSwaSidecarDirectory(
        capacity=8, sliding_window=2048, logical_block_tokens=1024, root_blocks=0
    )
    sched._draft_sidecar_dir = sidecar
    seen_cap_keys: list[int] = []
    orig_cap = sidecar.cap_host_hit_chunks

    def _spy_cap(*args, **kwargs):
        seen_cap_keys.append(len(kwargs["keys"]))
        return orig_cap(*args, **kwargs)

    monkeypatch.setattr(sidecar, "cap_host_hit_chunks", _spy_cap)
    key_calls.clear()
    # prompt=7168, swa=2048 -> first_swa=5; chunk 5 missing from sidecar -> 5*1024.
    assert sched.peek_external_prefix_tokens_by_tier(req_7, 0) == (5 * 1024, 0)
    assert seen_cap_keys == [6]

    # On a 64-block prompt where chunks 0..5 are local and chunk 6 misses:
    # count_resident_prefix pulls 4 + 8 = 12 keys, and cap_host_hit_chunks
    # materializes only the 6 hit keys (total 18 << 64).
    seen_cap_keys.clear()
    key_calls.clear()
    assert sched.peek_external_prefix_tokens_by_tier(req, 0) == (6 * 1024, 0)
    assert seen_cap_keys == [6]
    assert len(key_calls) < n_blocks

    # 3. With allow_remote_reads=True, tiered scoring and SWA cap stay exact.
    store_remote = _StopAtBoundaryStore()
    mgr_remote = make_manager(
        store_remote,
        device_block_size_factor=1,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.1",
        allow_remote_reads=True,
    )
    seed_host_entries(store_remote, orig_make_key(hashes[0], 0), 1)
    seed_global_entries(store_remote, orig_make_key(hashes[1], 0), 1)
    seed_global_entries(store_remote, orig_make_key(hashes[2], 0), 1)
    seed_host_entries(store_remote, orig_make_key(hashes[3], 0), 1)
    seed_host_entries(store_remote, orig_make_key(hashes[4], 0), 1)
    seed_global_entries(store_remote, orig_make_key(hashes[5], 0), 1)
    sched._raiden_manager = mgr_remote
    # Chunk 5 (remote) is inside SWA window [5..6] and missing from sidecar ->
    # capped to 5 chunks: chunks 0,3,4 local (3072) + chunks 1,2 remote (2048).
    assert sched.peek_external_prefix_tokens_by_tier(req_7, 0) == (3 * 1024, 2 * 1024)


def test_write_back_block_dedup_remote_stores_and_local_lazy_pool_isolation(
    monkeypatch,
):
    """Write-back Prefill with dedup_remote_stores=True skips blocks already
    cached on a sibling Prefill, leaves _wb_blocks/_wb_owners leak-free, and
    keeps unrelated local _lazy_evict_pool entries intact."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    from tests.offload.test_raiden_exclusive import _EvictableFakeStore

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    store = _EvictableFakeStore()
    mgr = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=16,
        global_registry_address="10.0.0.1:28500",
        store_server_ip="10.0.0.2",
        allow_remote_reads=True,
        dedup_remote_stores=True,
    )
    assert mgr.enable_exclusive_restore("lazy_evict") == "lazy_evict"

    k_local_lazy = _key(99)
    seed_host_entries(store, k_local_lazy, 1)
    mgr._apply_exclusive_now([k_local_lazy], mgr._expand_keys([k_local_lazy]))
    assert k_local_lazy in mgr._lazy_evict_pool

    s, _pool = _scheduler(window_blocks=2, num_blocks=16)
    s._write_back = WriteBackPolicy(
        window_blocks=2,
        granularity="block",
        hold_all_chunks=True,
        store_ahead_factor=2,
    )
    s._store_chunk_min = 2
    s._store_chunk_max = None
    s._raiden_manager = mgr
    s.manager = mgr

    keys = [_key(i) for i in range(5)]
    seed_global_entries(store, keys[2], 1)
    seed_global_entries(store, keys[4], 1)

    gs = SimpleNamespace(
        next_stored_chunk_idx=0,
        offload_keys=keys,
        block_ids=[10, 11, 1, 2, 3],
    )
    ctx = _ctx("r-2p")
    s._req_status["r-2p"] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000, is_finished=lambda: True),
        req_context=ctx,
        group_states=[gs],
        transfer_jobs=set(),
    )
    assert s._wb_register("r-2p") is True
    assert s._wb_blocks["r-2p"] == {1, 2, 3}

    out = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        preempted_req_ids=set(),
    )
    prepared: list[list[bytes]] = []

    def _fake_base_build(self_sched, sched_out):
        for rid in sched_out.num_scheduled_tokens:
            st = self_sched._req_status[rid]
            res = self_sched.manager.prepare_store(
                st.group_states[0].offload_keys, st.req_context
            )
            if res is not None:
                prepared.append(list(res.keys_to_store))
        return OffloadingConnectorMetadata(load_jobs={}, store_jobs={})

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
            OffloadingConnectorScheduler, "build_connector_meta", _fake_base_build
        ),
    ):
        s.build_connector_meta(out)

    assert prepared == [[keys[3]]]
    assert mgr._stats["store_keys_remote_skipped"] == 1
    assert mgr._stats["store_keys_new"] == 1
    assert 3 in s._wb_ahead_resident
    assert s._wb_blocks["r-2p"] == {3}
    assert list(mgr._lazy_evict_pool) == [k_local_lazy]

    out2 = SimpleNamespace(
        finished_req_ids=set(),
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        preempted_req_ids=set(),
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value={3},
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
        patch.object(
            OffloadingConnectorScheduler, "build_connector_meta", _fake_base_build
        ),
    ):
        s.build_connector_meta(out2)
    assert "r-2p" not in s._wb_blocks
    assert s._wb_owners == {}
    assert "r-2p" not in s._req_status
