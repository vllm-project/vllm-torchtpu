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
    _key,
    make_manager,
    seed_global_entries,
    seed_host_entries,
    seed_storage_entries,
    sub_hashes,
)
from tests.offload.test_raiden_wb_blocks import _held, _scheduler, _step
from vllm_torchtpu.offload.raiden_connector import parse_store_chunk_index_range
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
    assert len(local_lookups) == 1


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
    s_pre.manager.prepare_store = (
        lambda ks, ctx: seen.setdefault(id(ctx), list(ks)) or "ok"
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
        max_inflight_load_sub_blocks=2,
        max_inflight_load_runs=1,
    )
    k_rem = _key(1)
    k_loc1, k_loc2 = _key(2), _key(3)
    k_loc3, k_loc4 = _key(4), _key(5)
    seed_global_entries(store, k_rem, 1)
    for k in (k_loc1, k_loc2, k_loc3, k_loc4):
        seed_host_entries(store, k, 1)

    # Launch a remote read and two local paced loads (cap=2 sub-blocks, 1 run).
    # Job 1 fills both inflight slots; job 2 stays queued until job 1 clears.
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
    assert mgr._inflight_loads == {h_loc1, h_loc2}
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
