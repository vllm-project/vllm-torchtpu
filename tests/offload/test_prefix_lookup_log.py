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
"""Unit tests for opt-in prefix lookup and tier restore diagnostic logging."""

import json
from types import SimpleNamespace as NS

import pytest

from vllm_torchtpu.offload import lookup_log

BS = 16


def test_split_chain_shows_a_union_hit_that_neither_level_has_alone():
    # Head in HBM with no checkpoint there; tail and the newest checkpoint in the tier.
    T, F = True, False
    out = lookup_log.summarize(
        hbm_attn=[T, T, T, T, F, F],
        hbm_ckpt=[F] * 6,
        tier_attn=[F, F, F, F, T, T],
        tier_ckpt=[F, F, F, F, F, T],
        local_blocks=0,
        cap=6,
    )
    assert out == {
        "tier_attn": 0,
        "tier_attn_any": 2,
        "tier_ckpts": [6],
        "hbm_attn": 4,
        "hbm_ckpts": [],
        "union_attn": 6,
        "union_ckpt": 6,
    }


def test_lost_tail_leaves_no_checkpoint_inside_the_rest():
    T, F = True, False
    out = lookup_log.summarize(
        hbm_attn=[F] * 6,
        hbm_ckpt=[F] * 6,
        tier_attn=[T, T, T, F, F, F],
        tier_ckpt=[F, F, F, F, F, T],
        local_blocks=0,
        cap=6,
    )
    assert (
        out["tier_attn"],
        out["union_attn"],
        out["union_ckpt"],
        out["tier_ckpts"],
    ) == (3, 3, 0, [6])


def test_tier_run_starts_at_the_hbm_hit_and_fields_stop_at_cap():
    T, F = True, False
    out = lookup_log.summarize(
        hbm_attn=[T, T, F, F, F],
        hbm_ckpt=[F, T, F, F, F],
        tier_attn=[F, F, T, T, T],
        tier_ckpt=[F, F, F, T, T],
        local_blocks=2,
        cap=4,
    )
    assert (
        out["tier_attn"],
        out["tier_ckpts"],
        out["hbm_ckpts"],
        out["union_attn"],
        out["union_ckpt"],
    ) == (4, [4], [2], 4, 4)
    assert lookup_log.summarize(None, None, [T], [T], 0, 1)["hbm_attn"] is None


def test_hbm_presence_reads_the_block_pool_per_group(monkeypatch):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    from tests.mamba_manager_test_utils import pin_upstream_block_pool

    pin_upstream_block_pool(monkeypatch)
    init_none_hash(sha256)
    req = Request(
        "r",
        prompt_token_ids=list(range(4 * BS)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=BS)
    pool.cache_full_blocks(
        req, pool.get_new_blocks(3), 0, 3, BS, 0
    )  # attention group 0: blocks 0-2
    pool.cache_full_blocks(
        req, pool.get_new_blocks(3), 0, 3, BS, 1
    )  # attention group 1: blocks 0-2
    state = pool.get_new_blocks(3)
    pool.cache_full_blocks(
        req, state, 0, 3, BS, 2
    )  # state group: then drop all but block 1
    for b in (state[0], state[2]):
        pool._maybe_evict_cached_block(b)
    attn, ckpt = lookup_log.hbm_presence(pool, req.block_hashes, [0, 1], [2], cap=3)
    assert attn == [True, True, True] and ckpt == [False, True, False]


def test_hbm_presence_empty_attn_gids_returns_false():
    # vLLM's BlockPool.get_cached_block(hash, []) returns [] (not None).
    pool = NS(get_cached_block=lambda h, gids: [] if not gids else [object()])
    attn, ckpt = lookup_log.hbm_presence(
        pool, [b"h0", b"h1", b"h2"], attn_gids=[], state_gids=[0], cap=3
    )
    assert attn == [False, False, False]
    assert ckpt == [True, True, True]


def test_log_lookup_writes_one_line_per_request(monkeypatch):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    lines = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    attn_spec, state_spec = object.__new__(FullAttentionSpec), object.__new__(MambaSpec)
    configs = [
        NS(tokens_per_chunk=BS, kv_cache_spec=state_spec),
        NS(tokens_per_chunk=BS, kv_cache_spec=attn_spec),
    ]
    keys = {"s": [f"s{k}" for k in range(6)], "a": [f"a{k}" for k in range(6)]}
    in_tier = {"a4", "a5", "s5"}  # split chain: tail and newest checkpoint in the tier
    manager = NS(is_key_resident=lambda k, _ctx=None: k in in_tier)
    sched = NS(
        config=NS(kv_group_configs=configs),
        _raiden_manager=manager,
        _req_status={
            "r": NS(
                req_context=None,
                group_states=(NS(offload_keys=keys["s"]), NS(offload_keys=keys["a"])),
            )
        },
    )
    T, F = True, False
    req = NS(
        request_id="r",
        num_tokens=6 * BS + 1,
        shared_prefix_boundary=4 * BS,
        _tpu_hbm_lookup=([T, T, T, T, F, F], [F] * 6),
    )
    lookup_log.log_lookup(sched, req, 0, 0)
    lookup_log.log_lookup(sched, req, 0, 0)
    assert len(lines) == 1 and lines[0].startswith("prefix-lookup ")
    line = json.loads(lines[0].split(" ", 1)[1])
    assert line["cap"] == 6 and line["junction_tokens"] == 4 * BS
    assert (
        line["hbm_attn"],
        line["tier_attn"],
        line["tier_ckpts"],
        line["union_attn"],
        line["union_ckpt"],
    ) == (4, 0, [6], 6, 6)


def test_prefix_lookup_log_extra_config_flag():
    from tests.offload.test_raiden_store_offload import _build_spec

    assert _build_spec({}).prefix_lookup_log is False
    assert _build_spec({"prefix_lookup_log": True}).prefix_lookup_log is True
    assert _build_spec({"prefix_lookup_log": "true"}).prefix_lookup_log is True
    assert _build_spec({"prefix_lookup_log": "false"}).prefix_lookup_log is False
    with pytest.raises(ValueError, match="prefix_lookup_log"):
        _build_spec({"prefix_lookup_log": "maybe"})


def _restore_run(monkeypatch, flag: bool):
    """Two load jobs through a real TPURaidenOffloadingScheduler (one lands, one fails);
    returns the store calls, echoed completions, and tier-restore lines."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        TestSchedulerFenceFlow,
        _make_hashed_request,
        _make_real_scheduler,
        make_manager,
        make_offload_key,
        seed_host_entries,
        sub_hashes,
    )

    ticks = iter(range(1, 100))
    monkeypatch.setattr(lookup_log, "_clock", lambda: float(next(ticks)))
    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_manager(store)
    sched = _make_real_scheduler(
        manager,
        block_size=BS,
        bytes_per_block_all_ranks=1000,
        prefix_lookup_log=flag,
    )
    # Manager methods are never monkey-patched on the instance.
    assert not (
        {"prepare_load", "submit_load_job", "poll_finished_jobs", "drain_jobs"}
        & set(vars(manager))
    )

    r1 = _make_hashed_request("r1", 3 * BS + 1, block_size=BS, first_token=0)
    r2 = _make_hashed_request("r2", 2 * BS + 1, block_size=BS, first_token=1000)
    sched.on_new_request(r1)
    sched.on_new_request(r2)
    k1_0 = make_offload_key(r1.block_hashes[0], 0)
    k1_1 = make_offload_key(r1.block_hashes[1], 0)
    k2_0 = make_offload_key(r2.block_hashes[0], 0)
    for k in (k1_0, k1_1, k2_0):
        seed_host_entries(store, k)

    matched1, _ = sched.get_num_new_matched_tokens(r1, 0)
    matched2, _ = sched.get_num_new_matched_tokens(r2, 0)
    assert matched1 == 2 * BS and matched2 == BS

    sched.update_state_after_alloc(
        r1,
        KVCacheBlocks(blocks=([KVCacheBlock(10), KVCacheBlock(11), KVCacheBlock(12)],)),
        matched1,
    )
    sched.update_state_after_alloc(
        r2,
        KVCacheBlocks(blocks=([KVCacheBlock(20), KVCacheBlock(21)],)),
        matched2,
    )
    jobs = dict(sched._current_batch_load_jobs)
    assert len(jobs) == 2

    h = TestSchedulerFenceFlow()
    echoes = []
    for land in (
        None,
        (sub_hashes(k1_0) + sub_hashes(k1_1), True),
        (sub_hashes(k2_0), False),
    ):
        if land:
            store.complete_load(land[0], success=land[1])
        meta = h._build_meta(
            sched, h._stock_meta(load_jobs=jobs if land is None else None)
        )
        echoes.append((meta.finished_load_jobs, set(meta.failed_load_req_ids)))

    calls = [(c.name, c.args) for c in store.calls if c.name != "set_eviction_callback"]
    return (
        calls,
        echoes,
        [
            json.loads(x.split(" ", 1)[1])
            for x in lines
            if x.startswith("tier-restore ")
        ],
    )


def test_tier_restore_line_per_load_job_and_same_store_calls(monkeypatch):
    calls_off, echoes_off, lines_off = _restore_run(monkeypatch, flag=False)
    calls_on, echoes_on, lines_on = _restore_run(monkeypatch, flag=True)
    # Only the diagnostic pinless probes differ when prefix_lookup_log is on.
    load_calls_off = [c for c in calls_off if c[0] != "lookup"]
    load_calls_on = [c for c in calls_on if c[0] != "lookup"]
    assert load_calls_on == load_calls_off
    assert any(name == "load" for name, _ in load_calls_on)
    assert echoes_on == echoes_off
    assert len(echoes_on) == 3
    assert echoes_on[0] == ({}, set())
    assert list(echoes_on[1][0].values()) == ["r1"] and echoes_on[1][1] == set()
    assert list(echoes_on[2][0].values()) == ["r2"] and echoes_on[2][1] == {"r2"}
    assert lines_off == []
    # Clock: submit r1 = 1, submit r2 = 2, start r1 = 3, start r2 = 4, polls 5, 6, 7.
    job_id_1 = next(iter(echoes_on[1][0]))
    job_id_2 = next(iter(echoes_on[2][0]))
    assert lines_on == [
        {
            "req_id": "r1",
            "job": job_id_1,
            "keys": 2,
            "bytes": 2000,
            "submit": 1.0,
            "start": 3.0,
            "end_lo": 5.0,
            "end": 6.0,
            "ok": True,
        },
        {
            "req_id": "r2",
            "job": job_id_2,
            "keys": 1,
            "bytes": 1000,
            "submit": 2.0,
            "start": 4.0,
            "end_lo": 6.0,
            "end": 7.0,
            "ok": False,
        },
    ]


def test_tier_restore_drained_job_emits_and_does_not_advance_last_poll(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        TestSchedulerFenceFlow,
        _make_hashed_request,
        _make_real_scheduler,
        make_manager,
        make_offload_key,
        seed_host_entries,
        sub_hashes,
    )

    ticks = iter(range(1, 100))
    monkeypatch.setattr(lookup_log, "_clock", lambda: float(next(ticks)))
    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_manager(store)
    sched = _make_real_scheduler(
        manager,
        block_size=BS,
        bytes_per_block_all_ranks=1000,
        prefix_lookup_log=True,
    )

    r1 = _make_hashed_request("r1", 2 * BS + 1, block_size=BS, first_token=0)
    r2 = _make_hashed_request("r2", 2 * BS + 1, block_size=BS, first_token=1000)
    sched.on_new_request(r1)
    sched.on_new_request(r2)
    k1 = make_offload_key(r1.block_hashes[0], 0)
    k2 = make_offload_key(r2.block_hashes[0], 0)
    seed_host_entries(store, k1)
    seed_host_entries(store, k2)

    matched1, _ = sched.get_num_new_matched_tokens(r1, 0)
    matched2, _ = sched.get_num_new_matched_tokens(r2, 0)
    assert matched1 == BS and matched2 == BS

    # Clock: submit r1 = 1, submit r2 = 2.
    sched.update_state_after_alloc(
        r1,
        KVCacheBlocks(blocks=([KVCacheBlock(10), KVCacheBlock(11)],)),
        matched1,
    )
    sched.update_state_after_alloc(
        r2,
        KVCacheBlocks(blocks=([KVCacheBlock(20), KVCacheBlock(21)],)),
        matched2,
    )
    jobs = dict(sched._current_batch_load_jobs)
    job_by_req = {job.req_id: jid for jid, job in jobs.items()}
    jid1, jid2 = job_by_req["r1"], job_by_req["r2"]

    h = TestSchedulerFenceFlow()
    # Step 1: launch both loads (start r1 = 3, start r2 = 4) and poll empty (5).
    meta1 = h._build_meta(sched, h._stock_meta(load_jobs=jobs))
    assert meta1.finished_load_jobs == {}

    # Step 2: both loads complete before flushing jid1. drain_jobs({jid1})
    # finalizes both, returns jid1 (logged at 6, poll=False -> last_poll stays 5),
    # and poll_finished_jobs() returns jid2 (logged at 7 with end_lo=5, not 6).
    store.complete_load(sub_hashes(k1), success=True)
    store.complete_load(sub_hashes(k2), success=True)
    meta2 = h._build_meta(sched, h._stock_meta(jobs_to_flush={jid1}))
    assert meta2.finished_load_jobs == {jid1: "r1", jid2: "r2"}

    restore_lines = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("tier-restore ")
    ]
    assert restore_lines == [
        {
            "req_id": "r1",
            "job": jid1,
            "keys": 1,
            "bytes": 1000,
            "submit": 1.0,
            "start": 3.0,
            "end_lo": 5.0,
            "end": 6.0,
            "ok": True,
        },
        {
            "req_id": "r2",
            "job": jid2,
            "keys": 1,
            "bytes": 1000,
            "submit": 2.0,
            "start": 4.0,
            "end_lo": 5.0,
            "end": 7.0,
            "ok": True,
        },
    ]


def test_manager_is_key_resident_matches_lookup_status_rules():
    from tests.offload.test_raiden_store_offload import (
        FakeBlockStatus,
        FakeKVCacheStore,
        _Entry,
        _key,
        make_global_manager,
        make_manager,
        seed_global_entries,
        seed_host_entries,
        seed_storage_entries,
        sub_hashes,
    )

    store = FakeKVCacheStore()
    local_mgr = make_manager(store, device_block_size_factor=2)
    global_mgr = make_global_manager(store, device_block_size_factor=2)

    # HOST -> resident
    seed_host_entries(store, _key(0), device_block_size_factor=2)
    assert local_mgr.is_key_resident(_key(0))

    # HOST_AND_HBM -> resident
    for sh in sub_hashes(_key(1), device_block_size_factor=2):
        store.entries[sh] = _Entry(status=FakeBlockStatus.HOST_AND_HBM)
    assert local_mgr.is_key_resident(_key(1))

    # SHARED_STORAGE -> resident
    seed_storage_entries(store, _key(2), device_block_size_factor=2)
    assert local_mgr.is_key_resident(_key(2))

    # REMOTE -> resident only when global registry is enabled
    seed_global_entries(store, _key(3), device_block_size_factor=2)
    assert not local_mgr.is_key_resident(_key(3))
    assert global_mgr.is_key_resident(_key(3))
    assert not global_mgr._remote_slices  # probe never mutates _remote_slices

    # HBM-only -> not resident
    for sh in sub_hashes(_key(4), device_block_size_factor=2):
        store.entries[sh] = _Entry(status=FakeBlockStatus.HBM, device_block_id=5)
    assert not local_mgr.is_key_resident(_key(4))

    # Factor-2 partial sub-hash miss -> not resident
    sh0, _sh1 = sub_hashes(_key(5), device_block_size_factor=2)
    store.entries[sh0] = _Entry(status=FakeBlockStatus.HOST)
    assert not local_mgr.is_key_resident(_key(5))


def test_per_key_probe_survives_gaps_and_zero_pins(monkeypatch):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        make_manager,
        seed_host_entries,
    )

    store = FakeKVCacheStore()
    mgr = make_manager(store, device_block_size_factor=1)
    a_keys = [f"a{i}".encode() for i in range(6)]
    s_keys = [f"s{i}".encode() for i in range(6)]
    for k in (a_keys[4], a_keys[5], s_keys[5]):
        seed_host_entries(store, k, device_block_size_factor=1)

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    attn_spec, state_spec = object.__new__(FullAttentionSpec), object.__new__(MambaSpec)
    configs = [
        NS(tokens_per_chunk=BS, kv_cache_spec=state_spec),
        NS(tokens_per_chunk=BS, kv_cache_spec=attn_spec),
    ]
    sched = NS(
        config=NS(kv_group_configs=configs),
        _raiden_manager=mgr,
        _req_status={
            "r": NS(
                req_context=None,
                group_states=(
                    NS(offload_keys=s_keys),
                    NS(offload_keys=a_keys),
                ),
            )
        },
    )
    req = NS(
        request_id="r",
        num_tokens=6 * BS + 1,
        shared_prefix_boundary=4 * BS,
        _tpu_hbm_lookup=([True, True, True, True, False, False], [False] * 6),
    )
    lookup_log.log_lookup(sched, req, local_tokens=4 * BS, tier_tokens=2 * BS)
    assert len(lines) == 1
    data = json.loads(lines[0].split(" ", 1)[1])
    assert data["tier_attn"] == 6
    assert data["tier_attn_any"] == 2
    assert data["tier_ckpts"] == [6]
    assert data["union_attn"] == 6
    assert data["union_ckpt"] == 6
    lookups = store.calls_named("lookup")
    assert lookups
    assert all(c.args[2] is False for c in lookups)
    assert not store.pinned_hashes()


def test_real_scheduler_get_num_new_matched_tokens_logs_prefix_lookup(monkeypatch):
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_hashed_request,
        _make_real_scheduler,
        make_manager,
        make_offload_key,
        seed_host_entries,
        seed_storage_entries,
    )

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_manager(store)
    sched = _make_real_scheduler(
        manager, block_size=BS, hybrid=True, prefix_lookup_log=True
    )
    req = _make_hashed_request("real-req", 4 * BS + 1, block_size=BS)
    sched.on_new_request(req)
    # Seed block 1 in host DRAM, block 2 in shared storage (both attention + state).
    seed_host_entries(store, make_offload_key(req.block_hashes[1], 0))
    seed_host_entries(store, make_offload_key(req.block_hashes[1], 1))
    seed_storage_entries(store, make_offload_key(req.block_hashes[2], 0))
    seed_storage_entries(store, make_offload_key(req.block_hashes[2], 1))

    matched, _ = sched.get_num_new_matched_tokens(req, BS)
    assert matched == 2 * BS
    prefix_lines = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("prefix-lookup ")
    ]
    assert len(prefix_lines) == 1
    data = prefix_lines[0]
    assert data["req_id"] == "real-req"
    assert data["local_tokens"] == BS
    assert data["tier_tokens"] == 2 * BS
    assert data["tier_attn"] == 3
    assert data["tier_ckpts"] == [2, 3]


def test_real_scheduler_logs_peer_remote_tier_hits(monkeypatch):
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_hashed_request,
        _make_real_scheduler,
        make_global_manager,
        make_offload_key,
        seed_global_entries,
    )

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    store = FakeKVCacheStore()
    manager = make_global_manager(store)
    sched = _make_real_scheduler(
        manager, block_size=BS, hybrid=True, prefix_lookup_log=True
    )
    req = _make_hashed_request("peer-req", 3 * BS + 1, block_size=BS)
    sched.on_new_request(req)
    for g in (0, 1):
        seed_global_entries(store, make_offload_key(req.block_hashes[1], g))

    matched, _ = sched.get_num_new_matched_tokens(req, BS)
    assert matched == BS
    prefix_lines = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("prefix-lookup ")
    ]
    assert len(prefix_lines) == 1
    data = prefix_lines[0]
    assert data["req_id"] == "peer-req"
    assert data["tier_tokens"] == BS
    assert data["tier_attn"] == 2
    assert data["tier_ckpts"] == [2]


def test_is_key_resident_respects_peer_read_hook_and_storage_fallback(monkeypatch):
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        FakeRaidenId,
        _ctx,
        _key,
        _make_hashed_request,
        _make_real_scheduler,
        make_global_manager,
        make_offload_key,
        seed_global_entries,
        seed_storage_entries,
    )

    store = FakeKVCacheStore()
    manager = make_global_manager(store, secondary_backend_configs=[object()])
    peer_allowed = FakeRaidenId("10.0.0.1")
    peer_denied = FakeRaidenId("10.0.0.3")
    seed_global_entries(store, _key(1), raiden_id=peer_allowed)
    seed_global_entries(store, _key(2), raiden_id=peer_denied)
    seed_global_entries(store, _key(3), raiden_id=peer_denied)
    seed_storage_entries(store, _key(3))

    policies = {
        "r-empty": set(),
        "r-peer-a": {"10.0.0.1"},
    }
    manager.set_peer_read_hook(lambda ctx: policies[ctx.req_id])

    ctx_empty = _ctx("r-empty")
    manager.on_new_request(ctx_empty)
    store.calls.clear()
    assert not manager.is_key_resident(_key(1), ctx_empty)
    assert [c.args[1] for c in store.calls_named("lookup")] == [False]

    ctx_a = _ctx("r-peer-a")
    manager.on_new_request(ctx_a)
    assert manager.is_key_resident(_key(1), ctx_a)

    store.calls.clear()
    assert not manager.is_key_resident(_key(2), ctx_a)
    assert [c.args[1] for c in store.calls_named("lookup")] == [True, False]

    store.calls.clear()
    assert manager.is_key_resident(_key(3), ctx_a)
    assert [c.args[1] for c in store.calls_named("lookup")] == [True, False]
    assert not manager._remote_slices

    # End-to-end: prefix-lookup tier_attn agrees with tier_tokens when peer is denied.
    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    sched_store = FakeKVCacheStore()
    sched_mgr = make_global_manager(sched_store)
    sched_mgr.set_peer_read_hook(lambda _ctx: set())
    sched = _make_real_scheduler(
        sched_mgr, block_size=BS, hybrid=True, prefix_lookup_log=True
    )
    req = _make_hashed_request("denied-peer-req", 3 * BS + 1, block_size=BS)
    sched.on_new_request(req)
    for g in (0, 1):
        seed_global_entries(
            sched_store, make_offload_key(req.block_hashes[1], g), raiden_id=peer_denied
        )
    sched_store.calls.clear()
    matched, _ = sched.get_num_new_matched_tokens(req, BS)
    assert matched == 0
    assert all(c.args[1] is False for c in sched_store.calls_named("lookup"))
    prefix_lines = [
        json.loads(x.split(" ", 1)[1]) for x in lines if x.startswith("prefix-lookup ")
    ]
    assert len(prefix_lines) == 1
    assert prefix_lines[0]["tier_tokens"] == 0
    assert prefix_lines[0]["tier_attn"] == 1
    assert prefix_lines[0]["tier_attn_any"] == 0


def test_connector_records_hbm_via_bound_kv_cache_manager(monkeypatch):
    import torch
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import Request

    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_real_scheduler,
        make_manager,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    init_none_hash(sha256)
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["attn"],
                FullAttentionSpec(
                    block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
                ),
            ),
            KVCacheGroupSpec(
                ["gdn"],
                MambaSpec(
                    block_size=BS,
                    shapes=((2, 8),),
                    dtypes=(torch.bfloat16,),
                    mamba_cache_mode="align",
                ),
            ),
        ],
    )
    kv_mgr = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=2048,
        scheduler_block_size=BS,
        hash_block_size=BS,
        enable_caching=True,
    )
    tokens = list(range(3 * BS + 1))

    def _req(rid: str):
        return Request(
            rid,
            list(tokens),
            SamplingParams(max_tokens=4),
            None,
            block_hasher=get_request_block_hasher(BS, sha256),
        )

    r1 = _req("hbm-1")
    pool = kv_mgr.block_pool
    attn_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(r1, attn_blocks, 0, 2, BS, 0)
    pool.free_blocks(attn_blocks)
    state_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(r1, state_blocks, 0, 2, BS, 1)
    pool._maybe_evict_cached_block(state_blocks[0])
    pool.free_blocks(state_blocks)
    kv_mgr.new_step_starts()

    store = FakeKVCacheStore()
    sched = _make_real_scheduler(
        make_manager(store), block_size=BS, hybrid=True, prefix_lookup_log=True
    )
    connector = object.__new__(TPURaidenOffloadingConnector)
    connector._kv_cache_config = kv_cache_config
    connector.connector_scheduler = sched
    connector.bind_kv_cache_manager(kv_mgr)

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )

    r2 = _req("hbm-2")
    sched.on_new_request(r2)
    connector.get_num_new_matched_tokens(r2, 0)
    attn, ckpt = getattr(r2, lookup_log._HBM_ATTR)
    assert attn == [True, True, False]
    assert ckpt == [False, True, False]
    assert len(lines) == 1
    data = json.loads(lines[0].split(" ", 1)[1])
    assert data["hbm_attn"] == 2
    assert data["hbm_ckpts"] == [2]

    # When a group's block_size differs from hash_block_size, record_hbm
    # stores (None, None).
    r3 = _req("hbm-mismatch")
    sched.on_new_request(r3)
    monkeypatch.setattr(
        kv_mgr.coordinator.single_type_managers[0],
        "block_size",
        BS * 2,
    )
    connector.get_num_new_matched_tokens(r3, 0)
    assert getattr(r3, lookup_log._HBM_ATTR) == (None, None)


@pytest.mark.parametrize("wrap_mamba", [False, True])
def test_wrapped_mamba_spec_classified_as_state_in_record_hbm_and_log_lookup(
    monkeypatch, wrap_mamba: bool
):
    import torch
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
        UniformTypeKVCacheSpecs,
    )
    from vllm.v1.request import Request

    from tests.mamba_manager_test_utils import pin_upstream_block_pool

    pin_upstream_block_pool(monkeypatch)
    init_none_hash(sha256)
    attn_spec = FullAttentionSpec(
        block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    mamba_leaf = MambaSpec(
        block_size=BS,
        shapes=((2, 8),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align",
    )
    state_spec = (
        UniformTypeKVCacheSpecs(block_size=BS, kv_cache_specs={"gdn": mamba_leaf})
        if wrap_mamba
        else mamba_leaf
    )

    kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attn"], attn_spec),
            KVCacheGroupSpec(["gdn"], state_spec),
        ],
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=BS)
    req = Request(
        "r-wrap",
        prompt_token_ids=list(range(3 * BS + 1)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
    )
    # Cache attention blocks 0-1 and state checkpoint only at block 1.
    pool.cache_full_blocks(req, pool.get_new_blocks(2), 0, 2, BS, 0)
    state_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, state_blocks, 0, 2, BS, 1)
    pool._maybe_evict_cached_block(state_blocks[0])

    kv_mgr = NS(
        kv_cache_config=kv_cache_config,
        block_pool=pool,
        coordinator=NS(single_type_managers=[NS(block_size=BS), NS(block_size=BS)]),
    )
    lookup_log.record_hbm(kv_mgr, req)
    attn, ckpt = getattr(req, lookup_log._HBM_ATTR)
    assert attn == [True, True, False]
    assert ckpt == [False, True, False]

    lines: list[str] = []
    monkeypatch.setattr(
        lookup_log, "logger", NS(info=lambda fmt, *a: lines.append(fmt % a))
    )
    in_tier = {"a2", "s2"}
    sched = NS(
        config=NS(
            kv_group_configs=[
                NS(tokens_per_chunk=BS, kv_cache_spec=attn_spec),
                NS(tokens_per_chunk=BS, kv_cache_spec=state_spec),
            ]
        ),
        _raiden_manager=NS(is_key_resident=lambda k, _ctx=None: k in in_tier),
        _req_status={
            "r-wrap": NS(
                req_context=None,
                group_states=(
                    NS(offload_keys=[f"a{i}" for i in range(3)]),
                    NS(offload_keys=[f"s{i}" for i in range(3)]),
                ),
            )
        },
    )
    lookup_log.log_lookup(sched, req, local_tokens=2 * BS, tier_tokens=BS)
    assert len(lines) == 1
    data = json.loads(lines[0].split(" ", 1)[1])
    assert data["hbm_attn"] == 2
    assert data["hbm_ckpts"] == [2]
    assert data["tier_attn"] == 3
    assert data["tier_ckpts"] == [3]
    assert data["union_attn"] == 3
    assert data["union_ckpt"] == 3
