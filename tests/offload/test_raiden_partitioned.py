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
"""Partitioned Raiden offload (`kv_offload_partitioned` under
kv_rank_partitions): one store per partition, owner-only hits, owner-local
block ids. CPU only, on the fake Raiden store."""

import collections
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.kv_offload.base import LookupResult

from tests.offload import test_raiden_store_offload as base
from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _ctx,
    _key,
    make_manager,
    seed_host_entries,
    sub_hashes,
)
from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool
from vllm_torchtpu.offload import raiden_staging as rs
from vllm_torchtpu.offload.partitioned_manager import (
    PART_ID_PARTITION_STRIDE,
    PartitionedRaidenManager,
    PartitionedStagedScheduler,
    offload_partitions,
)
from vllm_torchtpu.offload.raiden_connector import (
    RaidenOffloadingConnectorMetadata,
    TPURaidenOffloadingConnector,
    WriteBackPolicy,
    _free_queues,
)

P = 4
BPR = 8
TFF = base.TestSchedulerFenceFlow


def _setup(factor=1, parts=P, bpr=BPR):
    stores = [FakeKVCacheStore() for _ in range(parts)]
    managers = [
        make_manager(s, device_block_size_factor=factor, num_blocks=16, world_size=1)
        for s in stores
    ]
    pm = PartitionedRaidenManager(managers, bpr)
    pool = PartitionedBlockPool(parts * bpr, True, 16, partitions=parts)
    pm.bind_pool(pool)
    return stores, managers, pm, pool


def _own(pool, req_id, p):
    pool.owner[req_id] = p
    pool.requests[p] += 1


# -- knob ------------------------------------------------------------------------


def test_knob_off_unless_set_and_needs_partitions():
    assert offload_partitions(SimpleNamespace()) == 0
    assert offload_partitions(SimpleNamespace(additional_config=MagicMock())) == 0
    assert offload_partitions(SimpleNamespace(additional_config={"kv_rank_partitions": 4})) == 0
    on = {"kv_rank_partitions": 4, "kv_offload_partitioned": True}
    assert offload_partitions(SimpleNamespace(additional_config=on)) == 4
    assert offload_partitions(
        SimpleNamespace(additional_config={**on, "kv_offload_partitioned": "1"})
    ) == 4
    with pytest.raises(ValueError):
        offload_partitions(SimpleNamespace(additional_config={"kv_offload_partitioned": 1}))


def test_namespace_unchanged_when_off_and_salted_when_on():
    from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="m", revision=None, quantization=None),
        cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
    )
    kw = dict(
        kernel_block_size=16,
        per_block_shape=(1, 2),
        kv_dtype="uint8",
        device_block_size=16,
        world_size=4,
        num_kv_cache_groups=1,
        num_kv_cache_tensors=1,
    )
    plain = derive_offload_namespace(cfg, **kw)
    assert derive_offload_namespace(cfg, partitioned=0, **kw) == plain
    assert derive_offload_namespace(cfg, partitioned=4, **kw) != plain


# -- spec: N stores, worker r -> store r -------------------------------------------


def _partitioned_spec(
    num_blocks=32, extra=None, draft=False, dp_local=0, additional=None, world=P
):
    from vllm_torchtpu.offload import raiden_store as rs_store

    rs_store._all_ranks_kv_bytes_per_block = None
    config = SimpleNamespace(
        extra_config={"cpu_bytes_to_use": 1 << 20, **(extra or {})},
        enable_kv_cache_events=False,
        groups=[SimpleNamespace(group_id=0, tokens_per_block=64)],
        cache=SimpleNamespace(tokens_per_hash=64, blocks_per_chunk=1),
        parallel=SimpleNamespace(
            tp_size=world, pp_size=1, pcp_size=1, dcp_size=1, world_size=world
        ),
        worker_kv_bytes_per_block=4096,
        engine_id="engine",
    )
    vllm_config = MagicMock()
    vllm_config.additional_config = {
        "kv_rank_partitions": P,
        "kv_offload_partitioned": True,
        **(additional or {}),
    }
    # A drafter (draft=True) adds the draft stores; none: A1's stores only.
    vllm_config.speculative_config = MagicMock() if draft else None
    vllm_config.kv_events_config.enable_kv_cache_events = False
    vllm_config.model_config.is_hybrid = False
    vllm_config.model_config.model = "org/model"
    vllm_config.parallel_config.data_parallel_rank = dp_local
    vllm_config.parallel_config.data_parallel_rank_local = dp_local
    vllm_config.parallel_config.data_parallel_index = 0
    kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())],
        kv_cache_tensors=[object()],
    )
    with (
        patch.object(
            rs_store,
            "resolve_kernel_geometry",
            return_value=(16, (16, 2, 2, 8), "bfloat16", 64),
        ),
        patch.object(rs_store, "resolve_block_major_contract", return_value=None),
        patch.object(rs_store, "derive_offload_namespace", return_value=b"\0" * 16),
    ):
        return rs_store.TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)


def _manager_calls_and_worker(spec, tp_rank, servers=False, tp=P):
    # servers=False: in-process stores (the mocked manager class records
    # their kwargs); test_store_server.py covers the store-server path.
    with (
        patch.dict("os.environ", {"TPU_RAIDEN_STORE_SERVERS": "1" if servers else "0"}),
        base._fake_tpu_sync(base.FAKE_STORAGE_IMPL),
        patch("vllm_torchtpu.offload.raiden_store.RaidenOffloadingManager") as mcls,
        patch("vllm_torchtpu.offload.raiden_store.RaidenStoreOffloadingWorker") as wcls,
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tensor_model_parallel_world_size",
            return_value=tp,
        ),
        patch("vllm_torchtpu.distributed.pcp.get_pcp_rank", return_value=0),
        patch("vllm_torchtpu.distributed.pcp.get_pcp_world_size", return_value=1),
        patch(
            "vllm.distributed.parallel_state.get_pp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=1),
        ),
    ):
        manager = spec.get_manager()
        spec.get_worker(MagicMock())
    return manager, [c.kwargs for c in mcls.call_args_list], wcls.call_args.kwargs


def test_spec_builds_one_store_per_partition_at_local_blocks():
    single = base._build_spec({})
    assert single.partitions == 0
    spec = _partitioned_spec()
    assert spec.partitions == P
    manager, calls, worker = _manager_calls_and_worker(spec, tp_rank=2)
    assert isinstance(manager, PartitionedRaidenManager)
    # Registered at the local block count: num_blocks // P.
    assert manager.blocks_per_partition == 32 // P
    assert len(calls) == P
    assert [c["raiden_controller_port"] for c in calls] == [27800 + p for p in range(P)]
    assert [c["raiden_job_name"] for c in calls] == [
        f"vllm-offload-engine-p{p}" for p in range(P)
    ]
    assert {c["world_size"] for c in calls} == {1}
    # Same host blocks per store as the single store has keys: each store
    # pins 1/N of the pool (one rank's pages), N times the distinct keys.
    assert {c["offload_logical_blocks_capacity"] for c in calls} == {
        single.offload_logical_blocks_capacity
    }
    # Worker 2 is node 0 of store 2.
    assert worker["controller_address"] == "127.0.0.1:27802"
    assert worker["node_id"] == 0
    assert worker["rank"] == 2
    assert worker["host_blocks_to_allocate"] == spec.kernel_physical_blocks_capacity


def test_spec_knob_off_kwargs_unchanged():
    spec = base._build_spec({})
    manager_kwargs, worker_kwargs = base._get_manager_and_worker(spec)
    assert manager_kwargs["world_size"] == 4
    assert manager_kwargs["raiden_controller_port"] == 27800
    assert "node_id" not in worker_kwargs


def test_spec_refuses_registry_with_partitions():
    with pytest.raises(ValueError, match="owner-only"):
        _partitioned_spec(
            extra={"global_registry_address": "r:1", "store_server_ip": "10.0.0.1"}
        )


# -- manager: owner routing, local ids, no job spans partitions ---------------------


def test_save_on_p0_loads_to_p0_local_ids_and_misses_elsewhere():
    stores, managers, pm, pool = _setup()
    _own(pool, "a", 0)
    _own(pool, "b", 0)
    _own(pool, "c", 1)
    keys = [_key(1), _key(2)]
    out = pm.prepare_store(keys, _ctx("a"))
    assert out.keys_to_store == keys
    pm.submit_store_job(5, keys, [3, 4])
    (insert,) = stores[0].calls_named("insert")
    assert [s.device_block_id for s in insert.args[1]] == [3, 4]
    for s in stores[1:]:
        assert s.calls_named("insert") == [] and s.calls_named("save") == []
    stores[0].complete_save(sub_hashes(keys[0], 1) + sub_hashes(keys[1], 1))
    (done,) = pm.poll_finished_jobs()
    assert done.job_id == 5 and done.success
    # Owner-only hits: another request on p0 hits, a request on p1 misses.
    assert pm.lookup(keys[0], _ctx("b")) == LookupResult.HIT
    assert pm.lookup(keys[0], _ctx("c")) == LookupResult.MISS
    spec = pm.prepare_load(keys, _ctx("b"))
    pm.submit_load_job(
        6, keys, [6, 7], "b", pinned=spec.pinned, host_block_ids=spec.host_block_ids
    )
    (load,) = stores[0].calls_named("load")
    assert load.args[1] == [6, 7]
    assert all(s.calls_named("load") == [] for s in stores[1:])


def test_store_on_p2_goes_to_store_2_at_local_ids():
    stores, _, pm, pool = _setup()
    _own(pool, "r", 2)
    keys = [_key(7)]
    pm.prepare_store(keys, _ctx("r"))
    pm.submit_store_job(1, keys, [2 * BPR + 5])
    (insert,) = stores[2].calls_named("insert")
    assert [s.device_block_id for s in insert.args[1]] == [5]
    assert pm.is_job_launched(1)
    assert not pm.managers[0].is_job_launched(1)
    assert all(s.calls_named("insert") == [] for i, s in enumerate(stores) if i != 2)


def test_no_job_spans_partitions():
    _, _, pm, pool = _setup()
    _own(pool, "r", 0)
    with pytest.raises(ValueError, match="span"):
        pm.submit_store_job(1, [_key(1), _key(2)], [BPR - 1, BPR])
    with pytest.raises(ValueError, match="past the last"):
        pm.submit_store_job(2, [_key(1)], [P * BPR])
    # A load into blocks outside the owner's partition is refused.
    with pytest.raises(ValueError, match="owner 0"):
        pm.submit_load_job(3, [_key(1)], [BPR + 1], "r")


def test_cancel_drain_and_owner_after_release():
    stores, managers, pm, pool = _setup()
    _own(pool, "r", 3)
    keys = [_key(4)]
    pm.prepare_store(keys, _ctx("r"))
    assert keys[0] in managers[3]._inflight_store_keys
    pm.on_store_job_cancelled(keys)
    assert keys[0] not in managers[3]._inflight_store_keys
    pm.prepare_store(keys, _ctx("r"))
    pm.submit_store_job(9, keys, [3 * BPR + 1])
    stores[3].complete_save(sub_hashes(keys[0], 1))
    assert [f.job_id for f in pm.drain_jobs({9})] == [9]
    assert not pm.is_job_launched(9)
    # Write-back finishes requests after the pool released them: the owner
    # is remembered until the connector finishes the request.
    pool.release("r")
    assert pm.for_request("r") is managers[3]
    pm.on_request_finished(_ctx("r"))
    assert pm.for_request("r") is None


def test_merged_stats_clear_every_partition():
    _, managers, pm, _ = _setup()
    managers[0]._stats["store_jobs_ok"] = 2
    managers[3]._stats["store_jobs_ok"] = 1
    stats = pm._stats
    assert stats["store_jobs_ok"] == 3
    stats.clear()
    assert all(not m._stats for m in managers)


# -- scheduler: fences, non-owner completion ------------------------------------------


def _sched(pm, num_workers=P):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched.config = SimpleNamespace(num_workers=num_workers)
    sched._raiden_manager = pm
    sched._fence_pending = {}
    return sched


def test_scheduler_parks_until_all_ranks_fence_then_saves_on_owner_store():
    stores, _, pm, pool = _setup()
    _own(pool, "r1", 1)
    keys = [_key(0)]
    pm.prepare_store(keys, _ctx("r1"))
    sched = _sched(pm)
    meta = TFF._build_meta(
        None,
        sched,
        TFF._stock_meta(None, store_jobs={7: TFF._store_job(None, keys, [BPR + 3])}),
    )
    assert meta.fence_job_ids == {7}
    # Every rank fences (the non-owners too); the save waits for all four.
    TFF._ack(None, sched, [7], count=3)
    assert all(s.calls_named("insert") == [] for s in stores)
    TFF._ack(None, sched, [7], count=1)
    (insert,) = stores[1].calls_named("insert")
    assert [s.device_block_id for s in insert.args[1]] == [3]
    stores[1].complete_save(sub_hashes(keys[0], 1))
    meta2 = TFF._build_meta(None, sched, TFF._stock_meta(None))
    # The terminal ships to every worker; each echoes it.
    assert meta2.finished_store_job_ids == [7]


def _bare_worker(rank, staging=None):
    c = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    c.connector_worker = object()
    c._partition_index = rank
    c._staging = staging
    c._staging_ran_for = None
    c._early_unpack = False
    c._fenced_jobs = {}
    c._completed_jobs = {}
    c._pending_fences = []
    c._pending_unpacks = []
    c._unpacked_jobs = {}
    c._pool_sync_tensors = [object()]
    return c


def _worker_results(conn, meta):
    conn._connector_metadata = meta
    with (
        patch("vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes"),
        patch(
            "vllm_torchtpu.offload.raiden_connector._record_fence_event",
            return_value=object(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector._event_is_retired",
            return_value=True,
        ),
    ):
        res = conn.get_transfer_results(set())
    return res, conn.build_connector_worker_meta()


def _staged_meta():
    return RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush=set(),
        fence_job_ids={11},
        finished_store_job_ids=[5],
        finished_load_jobs={6: "b"},
        staging_packs={11: ([3], [0])},
        staging_unpacks={12: ([1], [4]), 13: ([2], [5])},
        staging_partitions={11: 0, 12: 0, 13: 2},
    )


def test_worker_packs_and_unpacks_only_its_parts_and_acks_all():
    staging = MagicMock()
    res, wmeta = _worker_results(_bare_worker(2, staging), _staged_meta())
    staging.pack.assert_not_called()
    staging.unpack.assert_called_once_with([2], [5])
    assert res.finished_recving == {"b"}
    assert wmeta.completed_jobs == {5: 1, 6: 1}
    assert wmeta.fenced_jobs == {11: 1}
    assert wmeta.unpacked_jobs == {12: 1, 13: 1}

    owner0 = MagicMock()
    _, wmeta0 = _worker_results(_bare_worker(0, owner0), _staged_meta())
    owner0.pack.assert_called_once_with([3], [0])
    owner0.unpack.assert_called_once_with([1], [4])
    assert wmeta0.unpacked_jobs == {12: 1, 13: 1}

    # A non-owner with nothing of its own: no device work, every part acked.
    idle = MagicMock()
    res1, wmeta1 = _worker_results(_bare_worker(1, idle), _staged_meta())
    idle.pack.assert_not_called()
    idle.unpack.assert_not_called()
    assert res1.finished_recving == {"b"}
    assert wmeta1.unpacked_jobs == {12: 1, 13: 1} and wmeta1.fenced_jobs == {11: 1}


def test_worker_without_partitions_packs_everything():
    meta = _staged_meta()
    meta.staging_partitions = {}
    staging = MagicMock()
    _worker_results(_bare_worker(2, staging), meta)
    staging.pack.assert_called_once_with([3], [0])
    staging.unpack.assert_called_once_with([1, 2], [4, 5])


# -- staged: one row scheduler per partition --------------------------------------


def _staged(pm, rows=4):
    return PartitionedStagedScheduler(
        pm, lambda m: rs.StagedTransferScheduler(m, rows, P)
    )


def test_staged_store_packs_local_blocks_on_its_partition():
    stores, _, pm, pool = _setup()
    _own(pool, "s", 2)
    keys = [_key(1), _key(2)]
    pm.managers[2].prepare_store(keys, _ctx("s"))
    staged = _staged(pm)
    staged.add_store_job(21, keys, [2 * BPR + 1, 2 * BPR + 2])
    out = rs.StagedStepOutput()
    staged.flush(set(), out)
    staged.step(out)
    ((pid, (blocks, rows)),) = out.packs.items()
    assert blocks == [1, 2]
    assert out.partitions == {pid: 2}
    assert pid >= rs._PART_ID_BASE + 2 * PART_ID_PARTITION_STRIDE
    staged.on_fenced({pid: P})
    (insert,) = stores[2].calls_named("insert")
    assert [s.device_block_id for s in insert.args[1]] == rows
    stores[2].complete_save(sub_hashes(keys[0], 1) + sub_hashes(keys[1], 1))
    out2 = rs.StagedStepOutput()
    staged.step(out2)
    assert out2.finished_store_job_ids == [21]


def test_staged_load_unpacks_local_blocks_on_owner():
    stores, _, pm, pool = _setup()
    _own(pool, "L", 1)
    k = _key(3)
    seed_host_entries(stores[1], k, 1)
    spec = pm.prepare_load([k], _ctx("L"))
    staged = _staged(pm)
    staged.add_load_job(22, [k], [BPR + 4], "L", pinned=spec.pinned)
    out = rs.StagedStepOutput()
    staged.step(out)
    (load,) = stores[1].calls_named("load")
    stores[1].complete_load(sub_hashes(k, 1))
    out2 = rs.StagedStepOutput()
    staged.step(out2)
    ((pid, (rows, blocks)),) = out2.unpacks.items()
    assert blocks == [4] and rows == load.args[1]
    assert out2.partitions == {pid: 1}
    assert out2.finished_load_jobs == {22: "L"}
    with pytest.raises(ValueError, match="owner 1"):
        staged.add_load_job(23, [k], [4], "L")


# -- write-back: one window per partition queue ------------------------------------


def _wb_sched(pool, policy):
    from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group

    s = _bare_scheduler([_group(0)])
    s.config.blocks_per_chunk = 1
    s.config.offload_prompt_only = False
    s._write_back = policy
    s._contiguous_alloc_scan_factor = 1
    s._flush_real_reuse = False
    s._wb_drop_covered = False
    s._offload_stats = False
    s._fence_pending = {}
    s._wb_blocks = collections.OrderedDict()
    s._wb_owners = {}
    s._wb_ahead_resident = set()
    s.attach_block_pool(pool)
    return s


def _hold(s, req_id, block_ids):
    gs = SimpleNamespace(
        next_stored_chunk_idx=0,
        offload_keys=[f"{req_id}-{i}" for i in range(len(block_ids))],
        block_ids=block_ids,
    )
    s._req_status[req_id] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=object(),
        group_states=[gs],
        transfer_jobs=set(),
    )
    assert s._wb_register(req_id)


def test_write_back_window_per_partition_queue():
    pool = PartitionedBlockPool(P * BPR, True, 16, partitions=P)
    assert len(_free_queues(pool)) == P
    s = _wb_sched(
        pool,
        WriteBackPolicy(window_blocks=2, granularity="block", store_ahead_factor=1),
    )
    # Queue p starts at block p * BPR: a holds p1's 2nd block, b p3's 2nd.
    _hold(s, "a", [BPR + 1, BPR + 5])
    _hold(s, "b", [3 * BPR + 1])
    picked, ahead = s._wb_window_blocks()
    assert picked == {"a": {BPR + 1}, "b": {3 * BPR + 1}}
    assert ahead == {}
    chunk = _wb_sched(pool, WriteBackPolicy(window_blocks=2))
    _hold(chunk, "a", [BPR + 1])
    _hold(chunk, "b", [3 * BPR + 1])
    _hold(chunk, "c", [2 * BPR + 6])  # outside p2's window
    assert set(chunk._wb_near_eviction()) == {"a", "b"}


def test_free_queues_of_stock_pool_is_its_queue():
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    assert _free_queues(pool) == [pool.free_block_queue]


def test_contiguous_alloc_runs_within_the_owner_partition():
    from vllm_torchtpu.offload import contiguous_alloc

    pool = PartitionedBlockPool(2 * BPR, True, 16, partitions=2)
    q = pool.free_block_queue.queues[1]
    blocks = q.popleft_n(BPR)
    order = [7, 1, 5, 2, 3, 0, 4, 6]
    q.append_n([blocks[i] for i in order])
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    _own(pool, "x", 1)
    with pool.for_request("x"):
        got = [b.block_id for b in pool.get_new_blocks(3)]
    assert got == [BPR, BPR + 1, BPR + 2]


# -- A2 hook: tier-aware owner choice (off by default) ------------------------------


def test_tier_assign_hook_ranks_host_resident_prefix():
    pool = PartitionedBlockPool(
        P * BPR, True, 16, partitions=P, affinity_slack=2
    )
    pool.prefix_hit = lambda request: 0
    req = SimpleNamespace(request_id="q", num_tokens=100)
    assert pool.host_prefix_hit is None
    base_owner = pool._least_loaded()
    assert pool.preview(req) == base_owner
    other = (base_owner + 2) % P
    pool.host_prefix_hit = lambda p, request, local: 64 if p == other else 0
    assert pool.preview(req) == other
    # The usable (HBM) hit stays the local one.
    assert pool.owner_hit(req, lambda: 0) == 0


def test_connector_installs_tier_hook_only_when_on():
    _, managers, pm, _ = _setup()
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    for on in (False, True):
        s = object.__new__(TPURaidenOffloadingScheduler)
        s._raiden_manager = pm
        s._tier_assign = on
        pool = PartitionedBlockPool(P * BPR, True, 16, partitions=P)
        s._bind_partitioned_pool(pool)
        assert (pool.host_prefix_hit is not None) == on
    s._prefix_offload_keys = lambda request, start: (16, [_key(1), _key(2)])
    seed_host_entries(pm.managers[3]._store, _key(1), 1)
    seed_host_entries(pm.managers[3]._store, _key(2), 1)
    req = SimpleNamespace(skip_reading_prefix_cache=False, num_tokens=100)
    assert s._store_prefix_tokens(3, req, 16) == 32
    assert s._store_prefix_tokens(0, req, 16) == 0


# -- registration: local num_blocks, gathered draft rows ---------------------------------


def _register(
    rank, staging_blocks=4, draft=True, gathered=None, bases="owner-minor", rpp=1
):
    """`bases`: "owner-minor" (the runner's `_allocate_draft_slab`: the draft
    pool is the [P * BPR, *page] view of a [BPR, P, *page] base in
    runner.kv_rank_draft_slabs), "missing" (a contiguous pool, no base: the
    old layout) or "wrong" (a base of another shape)."""
    from vllm.v1.kv_offload.base import CanonicalKVCacheTensor

    nb = P * BPR
    target = torch.zeros(BPR, 4, 4, dtype=torch.float32)  # 64 B pages
    index = torch.zeros(BPR, 3, 8, dtype=torch.uint8)  # 24 B pages
    # 32 B pages, every engine block, owner-minor.
    draft_base = torch.zeros(BPR, P, 2, 2, 2, 4, dtype=torch.uint8)
    draft_pool = draft_base.view(nb, 2, 2, 2, 4)
    slab_bases = {"draft.0.attn": draft_base}
    if bases == "missing":
        draft_pool = torch.zeros(nb, 2, 2, 2, 4, dtype=torch.uint8)
        slab_bases = {}
    elif bases == "wrong":
        slab_bases = {"draft.0.attn": draft_base.view(P, BPR, 2, 2, 2, 4)}
    captured = []
    worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=nb,
            kv_cache_groups=[object()],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=(0,),
        ),
        _init_worker=captured.append,
    )
    fake = SimpleNamespace(
        connector_worker=worker,
        _offload_partitions=P,
        _offload_gathered_draft=draft if gathered is None else gathered,
        _partition_index=rank,
        _ranks_per_partition=rpp,
        _skip_draft_kv=False,
        _staging_blocks=staging_blocks,
    )
    for name in (
        "_register_partitioned",
        "_engine_rank",
        "_partition_rank",
        "_check_owner_minor_draft",
        "register_kv_rank_draft_slabs",
    ):
        setattr(fake, name, types.MethodType(getattr(TPURaidenOffloadingConnector, name), fake))
    fake.register_kv_rank_draft_slabs(slab_bases)
    fake._draft_layer_names = TPURaidenOffloadingConnector._draft_layer_names
    staged, gathered_init = [], []

    def init_staging(pools, num_blocks, pool_blocks=None, **kw):
        staged.append((pools, num_blocks, pool_blocks, kw))
        return CanonicalKVCacheTensor(tensor=torch.zeros(4, 128, dtype=torch.int8), page_size_bytes=128)

    def init_gathered(pools, bpr, parts, r):
        gathered_init.append((pools, bpr, parts, r))
        lay = SimpleNamespace(rows=staging_blocks, row_bytes=P * 512, nbytes=staging_blocks * P * 512)
        return SimpleNamespace(
            layout=lay, ops=SimpleNamespace(tensor=torch.zeros(staging_blocks, P * 4, 128, dtype=torch.int8))
        )

    fake._init_staging = init_staging
    fake._init_gathered_draft = init_gathered
    kv_caches = {"l0.attn": target, "l0.attn.index_cache": index}
    if draft:
        kv_caches["draft.0.attn"] = draft_pool
    TPURaidenOffloadingConnector.register_kv_caches(fake, kv_caches)
    return SimpleNamespace(
        canonical=captured[0],
        fake=fake,
        base=draft_base,
        pools=(target, index, draft_pool),
        staged=staged,
        gathered_init=gathered_init,
    )


def test_register_target_store_gets_target_arrays_unstaged_without_draft():
    r = _register(rank=2, staging_blocks=0, draft=False)
    target, index, _ = r.pools
    # The target store: only the target arrays, at local blocks.
    assert [t.tensor.shape[0] for t in r.canonical.tensors] == [BPR] * 2
    assert [t.page_size_bytes for t in r.canonical.tensors] == [64, 24]
    assert r.canonical.tensors[0].tensor.data_ptr() == target.data_ptr()
    assert r.gathered_init == []
    # Fences sync the whole storages.
    assert [t.numel() for t in r.fake._pool_sync_tensors] == [
        target.numel() * 4,
        index.numel(),
    ]


def test_register_refuses_unstaged_gathered_draft():
    """Owner p's draft rows are base[:, p], strided by P pages, gathered from
    every rank: the gathered rows need staging."""
    with pytest.raises(ValueError, match="needs staging"):
        _register(rank=2, staging_blocks=0)


def test_register_refuses_draft_pool_without_owner_minor_base():
    """A draft pool not backed by a runner.kv_rank_draft_slabs base (the old
    contiguous [P * BPR, *page] pool) or backed by a base of the wrong shape
    is refused: its owners' rows are unknown."""
    with pytest.raises(ValueError, match="no owner-minor base"):
        _register(rank=1, bases="missing")
    with pytest.raises(ValueError, match="is not the"):
        _register(rank=1, bases="wrong")


def test_register_one_store_with_target_rows_and_gathered_draft_rows():
    """G: the rank's one store gets two arrays at the same row ids, the
    target staging rows and the gathered draft rows; no second store, no
    draft worker."""
    r = _register(rank=1, staging_blocks=4)
    ((pools, num_blocks, pool_blocks, kw),) = r.staged
    assert num_blocks == BPR
    assert pool_blocks == [(0, 0), (0, 0)]
    assert len(pools) == 2
    ((dpools, bpr, parts, rank),) = r.gathered_init
    assert len(dpools) == 1 and dpools[0] is r.pools[2] and (bpr, parts, rank) == (BPR, P, 1)
    assert dpools[0].untyped_storage().data_ptr() == r.base.untyped_storage().data_ptr()
    assert kw["full_layers"] == {"draft.0.attn"}
    assert kw["extra_allocated"] == 4 * P * 512
    assert [tuple(t.tensor.shape) for t in r.canonical.tensors] == [(4, 128), (4, P * 512)]
    assert [t.page_size_bytes for t in r.canonical.tensors] == [128, P * 512]
    (refs,) = r.canonical.group_data_refs
    assert [ref.tensor_idx for ref in refs] == [0, 1]
    # The save fence also syncs the gathered rows.
    assert r.fake._pool_sync_tensors[-1].shape == (4, P * 4, 128)


def test_register_without_draft_is_a1():
    """No drafter: one target store per rank, every array at local blocks,
    no gathered rows (A1)."""
    r = _register(rank=3, staging_blocks=0, draft=False)
    assert [t.page_size_bytes for t in r.canonical.tensors] == [64, 24]
    s = _register(rank=3, staging_blocks=4, draft=False)
    ((_, num_blocks, pool_blocks, kw),) = s.staged
    assert (num_blocks, pool_blocks, kw) == (BPR, [(0, 0), (0, 0)], {})
    assert s.gathered_init == [] and len(s.canonical.tensors) == 1


def test_register_refuses_draft_pool_without_drafter_and_vice_versa():
    with pytest.raises(ValueError, match="stale"):
        _register(rank=0, draft=True, gathered=False)
    with pytest.raises(ValueError, match="has none"):
        _register(rank=0, draft=False, gathered=True)


# -- staging with an array's own block range ------------------------------------------


def _mm3_geoms(bpr, parts):
    return [
        ((bpr, 16, 4, 1024), jnp.uint8),
        ((bpr, 17, 4, 128), jnp.uint8),
        ((bpr, 8, 128), jnp.float32),
        ((parts * bpr, 128, 2, 4, 128), jnp.float8_e4m3fn),
    ]


def _draft_range(bpr, parts, p, contiguous=False):
    """(blocks, offset, stride) of owner p's draft rows in the model's
    [parts * bpr, *page] view of an owner-minor base [bpr, parts, *page]
    (row j * parts + p); `contiguous`: the old contiguous-slab assumption
    (rows p * bpr + j), the negative control."""
    return (parts * bpr, p * bpr, 0) if contiguous else (parts * bpr, p, parts)


def _draft_row(bpr, parts, p, j):
    """The view row of owner p's local draft block j (base[j, p])."""
    return j * parts + p


def _as_base(x, bpr, parts):
    """A draft view [parts * bpr, *page] as its base [bpr, parts, *page]."""
    return x.reshape((bpr, parts) + x.shape[1:])


def _layout(geoms, bpr, parts, rank, dma, contiguous=False):
    pools = []
    for s, d in geoms:
        blocks, offset, stride = (
            _draft_range(bpr, parts, rank, contiguous) if s[0] != bpr else (0, 0, 0)
        )
        pools.append(
            rs.PoolGeometry(
                shape=s,
                dtype=jnp.dtype(d).name,
                itemsize=jnp.dtype(d).itemsize,
                blocks=blocks,
                block_offset=offset,
                block_stride=stride,
            )
        )
    return rs.StagingLayout(
        num_blocks=bpr, rows=2, pools=tuple(pools), dma=dma, wide_pages=dma
    )


def _random_pools(geoms, seed):
    rng = np.random.default_rng(seed)
    out = []
    for s, d in geoms:
        if jnp.dtype(d).itemsize == 4:
            out.append(
                jnp.asarray(rng.integers(0, 2**32, size=s, dtype=np.uint32).view(np.float32))
            )
        else:
            arr = jnp.asarray(rng.integers(0, 256, size=s, dtype=np.uint8))
            out.append(jax.lax.bitcast_convert_type(arr, d) if d != jnp.uint8 else arr)
    return out


def _bytes(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def test_signature_unchanged_without_block_ranges():
    geoms = tuple(
        rs.PoolGeometry(shape=(4, 8, 128), dtype="uint8", itemsize=1) for _ in range(2)
    )
    plain = rs.StagingLayout(num_blocks=4, rows=2, pools=geoms)
    assert plain.signature() == rs.StagingLayout(
        num_blocks=4,
        rows=2,
        pools=tuple(
            rs.PoolGeometry(shape=(4, 8, 128), dtype="uint8", itemsize=1, blocks=0, block_offset=0)
            for _ in range(2)
        ),
    ).signature()
    with pytest.raises(ValueError, match="outside"):
        rs.StagingLayout(
            num_blocks=4,
            rows=2,
            pools=(rs.PoolGeometry((8, 8, 128), "uint8", 1, blocks=8, block_offset=6),),
        )
    # Owner-minor draft rows: offset p, stride parts; the last owner fits,
    # one past it does not, and the stride is part of the signature.
    strided = lambda o: rs.PoolGeometry(  # noqa: E731
        (8, 8, 128), "uint8", 1, blocks=8, block_offset=o, block_stride=2
    )
    rs.StagingLayout(num_blocks=4, rows=2, pools=(strided(1),))
    with pytest.raises(ValueError, match="outside"):
        rs.StagingLayout(num_blocks=4, rows=2, pools=(strided(2),))
    flat = rs.PoolGeometry((8, 8, 128), "uint8", 1, blocks=8, block_offset=1)
    assert (
        rs.StagingLayout(num_blocks=4, rows=2, pools=(strided(1),)).signature()
        != rs.StagingLayout(num_blocks=4, rows=2, pools=(flat,)).signature()
    )


@pytest.mark.parametrize("dma", [False, True])
def test_page_bytes_move_between_partitions_byte_exact(dma):
    """DTIER 2.3: a page saved from partition 0's arrays and loaded into
    partition 1's arrives byte-exact, through the same host row format (the
    row layout of both ranks is identical, the draft slab offset aside)."""
    bpr, parts = 2, 2
    geoms = _mm3_geoms(bpr, parts)
    lay0 = _layout(geoms, bpr, parts, 0, dma)
    lay1 = _layout(geoms, bpr, parts, 1, dma)
    assert lay0.row_bytes == lay1.row_bytes and lay0.offsets == lay1.offsets
    if dma:
        assert lay0.dma_plan == lay1.dma_plan
        pack0, _ = rs.make_dma_programs(lay0, interpret=True)
        _, unpack1 = rs.make_dma_programs(lay1, interpret=True)
    else:
        pack0, unpack1 = rs.make_pack_fn(lay0), rs.make_unpack_fn(lay1)
    src = _random_pools(geoms, 0)
    host_row = pack0(
        jnp.zeros(lay0.staging_shape, jnp.int8),
        src,
        jnp.asarray([1], jnp.int32),
        jnp.asarray([0], jnp.int32),
    )
    dst = unpack1(
        [jnp.zeros_like(p) for p in src],
        host_row,
        jnp.asarray([0], jnp.int32),
        jnp.asarray([0], jnp.int32),
    )
    for k in range(3):  # target arrays: local 1 on rank 0 -> local 0 on rank 1
        assert np.array_equal(_bytes(dst[k])[0], _bytes(src[k])[1]), k
        assert not np.any(_bytes(dst[k])[1])
    # Draft: owner 0's local 1 (base[1, 0]) -> owner 1's local 0 (base[0, 1]).
    d = _draft_row(bpr, parts, 1, 0)
    assert np.array_equal(_bytes(dst[3])[d], _as_base(_bytes(src[3]), bpr, parts)[1, 0])
    others = [b for b in range(parts * bpr) if b != d]
    assert not np.any(_bytes(dst[3])[others])


# -- composed offload + P pull under request-owned ----------------------------------------


def test_composed_offload_then_p_pull_on_the_owner():
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import (
        KVCacheBlock,
        get_request_block_hasher,
        init_none_hash,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.kv_offload.base import OffloadingKVEventsConfig, make_offload_key
    from vllm.v1.request import Request

    from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
        TPUMultiConnector,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    block = 16
    prompt = 5 * block + 1
    local = block
    stores, _, pm, pool = _setup(factor=4)
    attn = FullAttentionSpec(block_size=block, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    kv_cache_config = KVCacheConfig(
        num_blocks=P * BPR,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["attn"], attn)],
    )
    spec = SimpleNamespace(
        config=SimpleNamespace(groups=[SimpleNamespace(group_id=0, tokens_per_block=block)]),
        blocks_per_chunk=1,
        tokens_per_block=[block],
        tokens_per_hash=block,
        offload_prompt_only=False,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda: pm,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None, enable_prefix_caching=True
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(world_size=P, decode_context_parallel_size=1),
    )
    sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    init_none_hash(sha256)
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, 2)
    req = Request(
        "req", list(range(prompt)), params, None,
        block_hasher=get_request_block_hasher(block, sha256),
    )
    sched.on_new_request(req)
    _own(pool, "req", 2)

    def key(chunk):
        return make_offload_key(req.block_hashes[chunk], 0)

    for chunk in (1, 2):
        seed_host_entries(stores[2], key(chunk))
    for chunk in (1, 2, 3):  # another partition's store: never used
        seed_host_entries(stores[0], key(chunk))

    class FakePD:
        def __init__(self):
            self.asked, self.allocated = [], []

        def get_num_new_matched_tokens(self, request, num_computed):
            self.asked.append(num_computed)
            return prompt - 1 - num_computed, True

        def update_state_after_alloc(self, request, blocks, n):
            self.allocated.append(n)

    pd = FakePD()
    offload = SimpleNamespace(
        get_num_new_matched_tokens=sched.get_num_new_matched_tokens,
        update_state_after_alloc=sched.update_state_after_alloc,
    )
    mc = SimpleNamespace(
        _composed_pair=(0, 1),
        _connectors=[offload, pd],
        _composed_loads={},
        _composed_hit_sources={},
        _requests_to_connector={},
        _composed_logical_block_tokens=block,
        _extra_async_recvs={},
        _count_p_tokens=lambda req_id, n: None,
    )
    toks, is_async = TPUMultiConnector.get_num_new_matched_tokens(mc, req, local)
    # The owner's store holds chunks 1-2; P sends only the rest (skip tokens).
    assert pd.asked == [local + 2 * block]
    assert (toks, is_async) == (2 * block + (prompt - 1 - local - 2 * block), True)

    base_id = 2 * BPR
    hit = KVCacheBlock(base_id)
    hit._block_hash = b"local"
    blocks = KVCacheBlocks(
        blocks=([hit] + [KVCacheBlock(base_id + i) for i in range(1, 5)],)
    )
    TPUMultiConnector.update_state_after_alloc(mc, req, blocks, toks)
    assert pd.allocated == [toks - 2 * block]
    (job,) = sched._current_batch_load_jobs.values()
    assert list(job.dst_spec.block_ids) == [base_id + 1, base_id + 2]
    TFF._build_meta(
        None,
        sched,
        OffloadingConnectorMetadata(
            load_jobs=dict(sched._current_batch_load_jobs), store_jobs={}, jobs_to_flush=set()
        ),
    )
    (load,) = stores[2].calls_named("load")
    assert load.args[1] == [4, 5, 6, 7, 8, 9, 10, 11]  # local 1, 2 x factor 4
    assert stores[0].calls_named("load") == []


# -- G: gathered draft rows (full draft restore, one store per rank) ------------------


def test_gathered_draft_only_with_knob_and_drafter():
    from vllm_torchtpu.offload.partitioned_manager import gathered_draft_enabled

    on = {"kv_rank_partitions": P, "kv_offload_partitioned": True}
    assert not gathered_draft_enabled(
        SimpleNamespace(additional_config={"kv_rank_partitions": P}, speculative_config=object())
    )
    assert not gathered_draft_enabled(SimpleNamespace(additional_config=on, speculative_config=None))
    assert gathered_draft_enabled(SimpleNamespace(additional_config=on, speculative_config=object()))


def test_spec_with_drafter_builds_n_stores_one_worker_each():
    """G: a drafter adds no store, port or worker: N world-1 stores on the
    A1 ports, worker r is node 0 of store r and registers nothing else."""
    spec = _partitioned_spec(draft=True)
    assert spec.gathered_draft
    a1 = _partitioned_spec(draft=False)
    manager, calls, worker = _manager_calls_and_worker(spec, tp_rank=1)
    _, a1_calls, a1_worker = _manager_calls_and_worker(a1, tp_rank=1)
    assert len(calls) == P
    assert all(type(m).__name__ != "PairedRaidenManager" for m in manager.managers)
    assert [c["raiden_controller_port"] for c in calls] == [27800 + p for p in range(P)]
    assert {c["world_size"] for c in calls} == {1}
    for key in ("raiden_controller_port", "raiden_job_name", "world_size", "kv_pool_group"):
        assert [c[key] for c in calls] == [c[key] for c in a1_calls]
    same = lambda w: {k: v for k, v in w.items() if k not in ("vllm_config", "kv_cache_config")}  # noqa: E731
    assert same(worker) == same(a1_worker)
    assert not hasattr(spec, "get_draft_workers")


def test_spec_ports_stride_n_per_local_dp_replica_with_drafter():
    first, second = (_partitioned_spec(draft=True, dp_local=i) for i in (0, 1))
    ports = lambda s: {s.partition_port(p) for p in range(P)}  # noqa: E731
    assert len(ports(first)) == len(ports(second)) == P
    assert not ports(first) & ports(second)
    assert second.partition_port(0) == 27800 + P == _partitioned_spec(dp_local=1).partition_port(0)


def test_spec_refuses_skip_draft_kv_with_gathered_draft():
    with pytest.raises(ValueError, match="stale draft"):
        _partitioned_spec(extra={"skip_draft_kv": True}, draft=True)


def test_namespace_salted_only_with_gathered_draft():
    from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="m", revision=None, quantization=None),
        cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
    )
    kw = dict(
        kernel_block_size=16,
        per_block_shape=(1, 2),
        kv_dtype="uint8",
        device_block_size=16,
        world_size=4,
        num_kv_cache_groups=1,
        num_kv_cache_tensors=1,
        partitioned=4,
    )
    a1 = derive_offload_namespace(cfg, **kw)
    assert derive_offload_namespace(cfg, gathered_draft=False, **kw) == a1
    assert derive_offload_namespace(cfg, gathered_draft=True, **kw) != a1


def test_staging_reserve_counts_gathered_rows_and_one_exchange_round():
    from vllm_torchtpu.offload import gathered_draft as gd

    rows = 8
    specs = {
        "l0.kv": SimpleNamespace(page_size_bytes=5000),
        "l0.index": SimpleNamespace(page_size_bytes=700),
        "draft.attn": SimpleNamespace(page_size_bytes=900),
    }
    on = {"kv_rank_partitions": P, "kv_offload_partitioned": True}
    kv_tc = SimpleNamespace(
        kv_connector="TPURaidenOffloadingConnector",
        kv_connector_extra_config={"staging_blocks": rows},
    )
    with_draft = SimpleNamespace(kv_transfer_config=kv_tc, additional_config=on, speculative_config=object())
    no_draft = SimpleNamespace(kv_transfer_config=kv_tc, additional_config=on, speculative_config=None)
    whole = rows * rs.padded_row_bytes(6600)
    assert rs.staging_hbm_reserve_bytes(no_draft, specs) == whole
    assert rs.staging_hbm_reserve_bytes(no_draft, specs, {"draft.attn"}) == whole
    assert rs.staging_hbm_reserve_bytes(with_draft, specs) == whole
    slot = 1024  # 900 B share, slot-padded to 512 B
    assert gd.slot_bytes_for(900) == slot
    assert rs.staging_hbm_reserve_bytes(with_draft, specs, {"draft.attn"}) == (
        rows * rs.padded_row_bytes(5700) + rows * P * slot + 2 * P * 8 * slot
    )


# -- staging rows over the real programs (test_raiden_gathered_draft drives them) ------


class _JaxRows:
    """A rank's staging rows over (some of) its pools, run with the real XLA
    or DMA-interpret programs: the `StagingBuffer` calls the worker makes."""

    def __init__(self, state, idx, layout, dma):
        self.state, self.idx, self.layout = state, idx, layout
        if dma:
            self._pack, self._unpack = rs.make_dma_programs(layout, interpret=True)
        else:
            self._pack, self._unpack = rs.make_pack_fn(layout), rs.make_unpack_fn(layout)
        self.tensor = jnp.zeros(layout.staging_shape, jnp.int8)
        self.pools = []

    def pack(self, blocks, rows):
        self.tensor = self._pack(
            self.tensor,
            [self.state[i] for i in self.idx],
            jnp.asarray(blocks, jnp.int32),
            jnp.asarray(rows, jnp.int32),
        )

    def unpack(self, rows, blocks):
        out = self._unpack(
            [self.state[i] for i in self.idx],
            self.tensor,
            jnp.asarray(rows, jnp.int32),
            jnp.asarray(blocks, jnp.int32),
        )
        for i, v in zip(self.idx, out):
            self.state[i] = v


def _geom(shape, dtype, blocks=0, offset=0, stride=0):
    return rs.PoolGeometry(
        shape=shape,
        dtype=jnp.dtype(dtype).name,
        itemsize=jnp.dtype(dtype).itemsize,
        blocks=blocks,
        block_offset=offset,
        block_stride=stride,
    )


# -- R ranks per partition (C2: kv_rank_partitions = N, TP = R * N) ------------------


def test_ranks_per_partition_derivation():
    from vllm_torchtpu.offload.partitioned_manager import (
        offload_ranks_per_partition,
        ranks_per_partition,
    )

    assert ranks_per_partition(16, 16) == 1
    assert ranks_per_partition(16, 8) == 2
    assert ranks_per_partition(4, 4) == 1
    for world, parts in ((12, 8), (8, 16), (16, 0)):
        with pytest.raises(ValueError, match="multiple of"):
            ranks_per_partition(world, parts)
    on = {"kv_rank_partitions": 8, "kv_offload_partitioned": True}
    cfg = SimpleNamespace(additional_config=on, parallel_config=SimpleNamespace(world_size=16))
    assert offload_ranks_per_partition(cfg) == 2
    cfg.parallel_config.world_size = 8
    assert offload_ranks_per_partition(cfg) == 1
    assert offload_ranks_per_partition(SimpleNamespace(additional_config=on)) == 1
    off = SimpleNamespace(additional_config={}, parallel_config=SimpleNamespace(world_size=16))
    assert offload_ranks_per_partition(off) == 1


def test_spec_two_ranks_per_partition_world_two_stores_node_ids():
    """C2: N = 4 partitions over 8 ranks: 4 stores of world 2, rank r is
    node r % 2 of store r // 2 (port base + r // 2)."""
    spec = _partitioned_spec(world=2 * P)
    assert spec.partitions == P and spec.ranks_per_partition == 2
    for tp_rank in range(2 * P):
        manager, calls, worker = _manager_calls_and_worker(spec, tp_rank, tp=2 * P)
        spec._manager = spec._worker = None
        assert isinstance(manager, PartitionedRaidenManager)
        assert manager.blocks_per_partition == 32 // P
        assert len(calls) == P
        assert {c["world_size"] for c in calls} == {2}
        assert [c["raiden_controller_port"] for c in calls] == [27800 + p for p in range(P)]
        assert worker["controller_address"] == f"127.0.0.1:{27800 + tp_rank // 2}"
        assert worker["node_id"] == tp_rank % 2
        assert worker["rank"] == tp_rank
    # Same pool as with one rank per partition: capacity is pool bytes over
    # the all-ranks bytes per block, and every worker pins `capacity` rows of
    # its own bytes. (This fixture keeps 4096 B per worker, so 2x the ranks
    # means 2x the all-ranks bytes; under C2 each TC holds half the heads.)
    one = _partitioned_spec()
    assert spec.bytes_per_block_all_ranks == 2 * one.bytes_per_block_all_ranks
    assert (
        spec.offload_logical_blocks_capacity * spec.bytes_per_block_all_ranks
        == one.offload_logical_blocks_capacity * one.bytes_per_block_all_ranks
    )


def test_spec_one_rank_per_partition_unchanged():
    spec = _partitioned_spec()
    assert spec.ranks_per_partition == 1
    _, calls, worker = _manager_calls_and_worker(spec, tp_rank=3)
    assert {c["world_size"] for c in calls} == {1}
    assert worker["node_id"] == 0 and worker["controller_address"] == "127.0.0.1:27803"


def test_spec_refuses_world_not_a_multiple_of_partitions():
    with pytest.raises(ValueError, match="multiple of kv_rank_partitions"):
        _partitioned_spec(world=6)


def test_spec_two_ranks_per_partition_store_servers_get_world_two():
    from vllm_torchtpu.offload import store_server

    spec = _partitioned_spec(world=2 * P)
    servers = [MagicMock() for _ in range(P)]
    with patch.object(store_server, "start_store_servers", return_value=servers) as start:
        _manager_calls_and_worker(spec, tp_rank=5, servers=True, tp=2 * P)
    (configs,) = start.call_args.args
    assert len(configs) == P
    assert {c.kwargs["world_size"] for c in configs} == {2}
    assert [c.kwargs["raiden_controller_port"] for c in configs] == [27800 + p for p in range(P)]


def test_namespace_salted_only_with_two_ranks_per_partition():
    from vllm_torchtpu.offload.raiden_store import derive_offload_namespace

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="m", revision=None, quantization=None),
        cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
    )
    kw = dict(
        kernel_block_size=16,
        per_block_shape=(16, 2),
        kv_dtype="bf16",
        device_block_size=16,
        world_size=16,
        num_kv_cache_groups=1,
        num_kv_cache_tensors=1,
        partitioned=8,
        gathered_draft=True,
    )
    a = derive_offload_namespace(cfg, **kw)
    assert derive_offload_namespace(cfg, ranks_per_partition=1, **kw) == a
    assert derive_offload_namespace(cfg, ranks_per_partition=2, **kw) != a


def test_staging_reserve_with_two_ranks_per_partition():
    """Each rank still holds N slots of a row; the exchange buffers span
    the R * N ranks."""
    from vllm_torchtpu.offload import gathered_draft as gd

    rows = 8
    specs = {
        "l0.kv": SimpleNamespace(page_size_bytes=5000),
        "l0.index": SimpleNamespace(page_size_bytes=700),
        "draft.attn": SimpleNamespace(page_size_bytes=900),
    }
    on = {"kv_rank_partitions": P, "kv_offload_partitioned": True}
    kv_tc = SimpleNamespace(
        kv_connector="TPURaidenOffloadingConnector",
        kv_connector_extra_config={"staging_blocks": rows},
    )
    slot = gd.slot_bytes_for(900)
    for world in (P, 2 * P):
        cfg = SimpleNamespace(
            kv_transfer_config=kv_tc,
            additional_config=on,
            speculative_config=object(),
            parallel_config=SimpleNamespace(world_size=world),
        )
        assert rs.staging_hbm_reserve_bytes(cfg, specs, {"draft.attn"}) == (
            rows * rs.padded_row_bytes(5700) + rows * P * slot + 2 * world * 8 * slot
        )


def test_register_two_ranks_per_partition_registers_with_its_partition():
    """Rank 5 of 8 (R = 2) is partition 2: it registers its target arrays at
    partition 2's local ids and its gathered rows with its engine rank."""
    r = _register(rank=5, staging_blocks=4, rpp=2)
    assert r.fake._partition_rank() == 2 and r.fake._engine_rank() == 5
    ((dpools, bpr, parts, rank),) = r.gathered_init
    assert (bpr, parts, rank) == (BPR, P, 5)
    ((pools, num_blocks, _, _),) = r.staged
    assert num_blocks == BPR and len(pools) == 2


def test_worker_with_two_ranks_per_partition_packs_its_partitions_parts():
    """Both ranks of a partition pack and unpack its parts (each its own
    bytes at the same rows); ranks of other partitions only ack."""
    for rank, part in ((4, 2), (5, 2), (0, 0), (1, 0), (2, 1)):
        staging = MagicMock()
        conn = _bare_worker(rank, staging)
        conn._ranks_per_partition = 2
        _, wmeta = _worker_results(conn, _staged_meta())
        if part == 2:
            staging.pack.assert_not_called()
            staging.unpack.assert_called_once_with([2], [5])
        elif part == 0:
            staging.pack.assert_called_once_with([3], [0])
            staging.unpack.assert_called_once_with([1], [4])
        else:
            staging.pack.assert_not_called()
            staging.unpack.assert_not_called()
        assert wmeta.unpacked_jobs == {12: 1, 13: 1} and wmeta.fenced_jobs == {11: 1}
