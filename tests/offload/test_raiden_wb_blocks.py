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
"""Raiden write-back with ``granularity="block"``: per-chunk stores of the
held blocks near the free-queue head (`WriteBackScheduler`), and the
connector paths that carry its late stores."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_write_back import (
    WriteBackPolicy,
    WriteBackScheduler,
)


def test_policy_granularity_parsing():
    p = WriteBackPolicy.from_extra_config(
        {"store_policy": {"mode": "write_back", "granularity": "block"}}
    )
    assert p.per_block
    default = WriteBackPolicy.from_extra_config({"store_policy": "write_back"})
    assert not default.per_block
    with pytest.raises(ValueError):
        WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "granularity": "chunk"}}
        )


def _wb(window_blocks=2, num_blocks=16, pool=True, **policy):
    """A per-block `WriteBackScheduler` over a real `BlockPool` (free queue
    1, 2, 3, ...) and a recording manager."""
    wb = WriteBackScheduler(
        WriteBackPolicy(window_blocks=window_blocks, granularity="block", **policy),
        req_status={},
        manager=MagicMock(),
        blocks_per_chunk=1,
    )
    wb._maybe_log = lambda: None
    block_pool = None
    if pool:
        block_pool = BlockPool(
            num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16
        )
        wb.bind_block_pool(block_pool)
    return wb, block_pool


def _track(wb, req_id, block_ids, next_stored=0):
    keys = [f"{req_id}-k{i}".encode() for i in range(len(block_ids))]
    gs = SimpleNamespace(
        next_stored_chunk_idx=next_stored, offload_keys=keys, block_ids=block_ids
    )
    wb._req_status[req_id] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=SimpleNamespace(req_id=req_id),
        group_states=[gs],
        transfer_jobs=set(),
    )
    return keys, gs


def _commit(pool, block_ids):
    """Give `block_ids` a prefix-cache hash, as `cache_blocks` does."""
    for bid in block_ids:
        if bid and pool.blocks[bid].block_hash is None:
            pool.blocks[bid].block_hash = f"h{bid}".encode()


def _held(wb, req_id, block_ids, committed=True):
    keys, gs = _track(wb, req_id, block_ids)
    if committed and wb.block_pool is not None:
        _commit(wb.block_pool, block_ids)
    assert wb._register(req_id)
    return keys, gs


def _output(finished=(), copies=()):
    out = SchedulerOutput.make_empty()
    out.finished_req_ids = set(finished)
    out.kv_cache_block_copies = [
        SimpleNamespace(src_block_id=src, dst_block_id=dst) for src, dst in copies
    ]
    return out


def _step(wb, allocated=(), finished=(), copies=(), fresh=()):
    """One step; `allocated` reaches write-back as the blocks
    `update_state_after_alloc` saw. `fresh` blocks were handed out again by
    the pool (`get_new_blocks` resets their hash); the others in `allocated`
    are prefix hits (`touch` keeps it)."""
    for bid in fresh:
        wb.block_pool.blocks[bid].reset_hash()
    return wb.scheduler_output(_output(finished, copies), set(allocated))


def test_window_stores_only_chunks_near_the_head():
    wb, pool = _wb(window_blocks=2)
    # The free queue starts 1, 2, 3, ...: blocks 1 and 2 are in the window.
    keys, _ = _held(wb, "r", [1, 2, 3, 4])
    out = _step(wb)
    assert wb.allowed == {"r": {keys[0], keys[1]}}
    assert out.num_scheduled_tokens == {"r": 0}
    assert out.finished_req_ids == set()
    assert wb.blocks["r"] == {3, 4}  # still held for the rest
    assert set(wb.owners) == {3, 4}
    assert wb.to_release == set()


def test_reused_block_is_forgotten_without_dropping_the_holder():
    wb, pool = _wb(window_blocks=1)
    _held(wb, "r", [5, 6, 7])
    _step(wb, allocated={6})
    assert wb.blocks["r"] == {5, 7}
    assert wb.counters["dropped_requests"] == 0
    # Every block gone: the holder is released, not finished through the base.
    _step(wb, allocated={5, 7})
    assert wb.to_release == {"r"}


def test_without_a_block_pool_every_held_chunk_stores_at_finish():
    wb, _ = _wb(window_blocks=1, pool=False)
    keys, _ = _track(wb, "r", [5, 6])
    out = _step(wb, finished={"r"})
    assert wb.allowed == {"r": set(keys)}
    assert out.num_scheduled_tokens == {"r": 0}
    assert wb.owners == {} and wb.to_release == {"r"}
    wb.build(out, lambda o: "meta")
    assert "r" not in wb._req_status and "r" not in wb.blocks
    assert wb.counters["released_requests"] == 1


def test_build_limits_prepare_store_and_restores_index():
    from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager

    wb, pool = _wb(window_blocks=2)
    manager = make_manager(FakeKVCacheStore())
    wb._manager = manager
    keys, gs = _held(wb, "r", [1, 2, 3])
    _held(wb, "q", [9, 10])  # outside the window: untouched
    out = _step(wb)
    stored = []

    def base_build(scheduler_output):
        # The base offers every chunk past next_stored_chunk_idx and advances it.
        for req_id in scheduler_output.num_scheduled_tokens:
            st = wb._req_status[req_id]
            g = st.group_states[0]
            res = manager.prepare_store(g.offload_keys, st.req_context)
            stored.append(list(res.keys_to_store))
            g.next_stored_chunk_idx = 3
        return "meta"

    assert wb.build(out, base_build) == "meta"
    assert stored == [[keys[0], keys[1]]]
    assert gs.next_stored_chunk_idx == 0
    assert wb.allowed == {}
    # Outside the build, prepare_store offers every key again.
    res = manager.prepare_store([b"x-k0", b"x-k1"], SimpleNamespace(req_id="r"))
    assert list(res.keys_to_store) == [b"x-k0", b"x-k1"]


def test_release_happens_after_the_partial_store():
    wb, pool = _wb(window_blocks=4)
    _held(wb, "r", [1, 2])  # both in the window: stored, then nothing is left
    out = _step(wb)
    assert wb.to_release == {"r"}
    called = []

    def base_build(o):
        called.append(o)
        assert "r" in wb._req_status
        wb._manager.on_request_finished.assert_not_called()
        return "meta"

    wb.build(out, base_build)
    assert len(called) == 1
    assert "r" not in wb._req_status
    assert "r" not in wb.blocks
    assert wb.counters["released_requests"] == 1
    wb._manager.on_request_finished.assert_called_once()


def test_request_granularity_unchanged():
    wb, pool = _wb(window_blocks=2)
    wb.policy = WriteBackPolicy(window_blocks=2)
    _held(wb, "r", [1, 2, 3, 4])
    assert wb._near_eviction() == ["r"]


def test_late_store_policy_needs_block_granularity():
    with pytest.raises(ValueError):
        WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "late_store": True}}
        )


def _late_wb(window_blocks=1):
    return _wb(window_blocks=window_blocks, late_store=True)


def _write_back_scheduler(**policy):
    """The connector scheduler on the real base with a write-back policy."""
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_scheduler_args,
        make_manager,
    )

    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(FakeKVCacheStore())
    )
    spec.extra_config = {"store_policy": {"mode": "write_back", **policy}}
    s = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    # The fake request states of `_track` have no token counts: every keyed
    # chunk counts as storable (the storable bound is tested on real requests
    # in test_write_back_store.py).
    s._write_back._storable_chunks = None
    return s


def test_late_store_tells_pool_reallocation_from_prefix_hit_by_hash():
    # On the pool's own methods: get_new_blocks resets the hash of the block
    # it hands out again, touch (prefix hit) keeps it.
    s = _write_back_scheduler(granularity="block", late_store=True, window_blocks=1)
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    wb = s._write_back
    assert wb.block_pool is pool
    wb._maybe_log = lambda: None
    # Free queue 1, 2, ...: hold 2 and 3, and move 1 (the window) out of the
    # way first so that only late stores can pick 2 or 3.
    pool.get_new_blocks(1)
    keys, _ = _held(wb, "r", [2, 3])
    assert wb.registered_hashes == {2: b"h2", 3: b"h3"}
    (realloc,) = pool.get_new_blocks(1)
    assert realloc.block_id == 2 and realloc.block_hash is None
    pool.touch([pool.blocks[3]])
    _step(wb, allocated={2, 3})
    assert wb.allowed == {"r": {keys[0]}}
    assert wb.urgent == {"r"}
    assert not wb.blocks.get("r") and wb.registered_hashes == {}


def test_late_store_counts_a_new_hash_set_in_the_same_step_as_reallocated():
    # cache_blocks may hash the reallocated block for its new request before
    # write-back looks: a different hash is still a reallocation.
    wb, pool = _late_wb(window_blocks=1)
    keys, _ = _held(wb, "r", [5, 6])
    pool.blocks[6].reset_hash()
    pool.blocks[6].block_hash = b"other"
    _step(wb, allocated={6})
    assert wb.allowed == {"r": {keys[1]}}
    assert wb.take_urgent() == {"r"}


def test_late_store_shared_prefix_reallocation_preserves_existing_holder_hash():
    # r1 holds shared block 6 at h_old. r2 also referenced block 6 and finishes
    # in the same step that q reallocates block 6 and caches it with h_new.
    # _register("r2") must not overwrite r1's pre-step hash, so r1 still gets
    # a late store for block 6.
    wb, pool = _late_wb(window_blocks=1)
    r1_keys, _ = _held(wb, "r1", [5, 6])
    _track(wb, "r2", [6, 7])
    pool.blocks[6].reset_hash()
    pool.blocks[6].block_hash = b"h_new"
    _step(wb, allocated={6}, finished={"r2"})
    assert wb.allowed == {"r1": {r1_keys[1]}}
    assert wb.take_urgent() == {"r1"}


def test_late_store_counts_a_block_held_without_hash_as_reallocated():
    # A keyed chunk the prefix cache never committed (no pool hash at
    # register) cannot be a prefix hit: leaving the free queue means the
    # pool handed it out again, although its hash is still None.
    wb, pool = _late_wb(window_blocks=1)
    keys, _ = _held(wb, "r", [5, 6], committed=False)
    assert wb.registered_hashes == {5: None, 6: None}
    _step(wb)
    assert wb.allowed == {}
    _step(wb, allocated={6})
    assert pool.blocks[6].block_hash is None
    assert wb.allowed == {"r": {keys[1]}}
    assert wb.take_urgent() == {"r"}
    assert wb.registered_hashes == {5: None}


def test_late_store_forgets_registered_hashes_with_the_holder():
    wb, pool = _late_wb(window_blocks=1)
    _held(wb, "r", [5, 6])
    _held(wb, "q", [6, 7])
    wb._unregister("r")
    assert wb.registered_hashes == {6: b"h6", 7: b"h7"}
    wb._finish("q", "dropped_requests")
    assert wb.registered_hashes == {}


def test_without_late_store_no_hash_is_recorded():
    wb, pool = _wb(window_blocks=1)
    _held(wb, "r", [5, 6])
    assert wb.registered_hashes == {}


def test_late_store_stores_reallocated_held_chunk_now():
    wb, pool = _late_wb(window_blocks=1)
    keys, _ = _held(wb, "r", [5, 6, 7])  # free queue head is block 1: not r's
    _step(wb)
    assert wb.allowed == {}
    _step(wb, allocated={6}, fresh={6})
    assert wb.allowed == {"r": {keys[1]}}
    assert wb.take_urgent() == {"r"}
    assert wb.take_urgent() == set()
    assert wb.blocks["r"] == {5, 7}
    # A prefix hit (not fresh) is only forgotten.
    _step(wb, allocated={5})
    assert wb.allowed == {} and wb.urgent == set()
    assert wb.blocks["r"] == {7}


def test_late_store_leaves_copy_destinations_out():
    # The runner writes a copy's bytes into its destination before the
    # late store would read it: the chunk is forgotten, not stored.
    wb, pool = _late_wb(window_blocks=1)
    _held(wb, "r", [5, 6, 7])
    _step(wb)
    _step(wb, copies=[(3, 6)], fresh={6})
    assert wb.allowed == {} and wb.urgent == set()
    assert wb.blocks["r"] == {5, 7}


def test_late_store_skips_holders_registered_this_step():
    wb, pool = _late_wb(window_blocks=1)
    _track(wb, "n", [8, 9])
    _step(wb, allocated={8}, finished={"n"}, fresh={8})
    assert wb.urgent == set()
    assert wb.blocks["n"] == {9}


def _late_scheduler(window_blocks=1):
    """The connector scheduler on the real base with a per-block late-store
    write-back, whose base build is replaced per test."""
    s = _write_back_scheduler(
        granularity="block", late_store=True, window_blocks=window_blocks
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    wb = s._write_back
    wb._maybe_log = lambda: None
    return s, wb


def _with_manager(s, wb, mgr):
    s._raiden_manager = mgr
    s.manager = mgr
    wb._manager = mgr


def test_late_store_job_skips_the_fence():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_store import (
        AdmissionOp,
        FinishedJob,
        RaidenLoadStoreSpec,
    )

    s, wb = _late_scheduler(window_blocks=1)
    keys, _ = _held(wb, "r", [5, 6])
    _step(wb)
    wb.block_pool.blocks[6].reset_hash()  # handed out again
    mgr = MagicMock()
    mgr.poll_finished_jobs.return_value = []
    mgr.is_job_launched.return_value = True
    _with_manager(s, wb, mgr)
    job = SimpleNamespace(
        req_id="r",
        src_spec=GPULoadStoreSpec([6], group_sizes=[1], block_indices=[1]),
        dst_spec=RaidenLoadStoreSpec([keys[1]]),
    )
    load = SimpleNamespace(
        req_id="l",
        src_spec=RaidenLoadStoreSpec(["l-k0"]),
        dst_spec=GPULoadStoreSpec([6], group_sizes=[1], block_indices=[0]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={8: load}, store_jobs={7: job}, jobs_to_flush={7}
    )
    order = []
    drained_job = FinishedJob(job_id=7, op=AdmissionOp.STORE, success=True)
    mgr.drain_jobs.side_effect = lambda ids: order.append(("drain", ids)) or [
        drained_job
    ]
    mgr.submit_load_job.side_effect = lambda *a, **k: order.append(("load", a[0]))
    s._current_batch_allocated_block_ids = {6}
    with patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
    ):
        res = s.build_connector_meta(_output())
    mgr.submit_store_job.assert_called_once_with(7, [keys[1]], [6])
    assert 7 not in s._fence_pending
    assert 7 in res.finished_store_job_ids
    # The late store drains once, before the load that lands in its block.
    assert order == [("drain", {7}), ("load", 8)]


def _staged_late_step(num_rows, taken=0, store_blocks=(6,), jobs_to_flush=(7,)):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_staging import StagedTransferScheduler
    from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

    s, wb = _late_scheduler(window_blocks=1)
    keys, _ = _held(wb, "r", [5, 6, 7])
    _step(wb)
    wb.block_pool.blocks[6].reset_hash()  # handed out again
    mgr = MagicMock()
    mgr.poll_finished_jobs.return_value = []
    _with_manager(s, wb, mgr)
    s._staged = StagedTransferScheduler(mgr, num_rows, 1)
    if taken:
        s._staged.rows.take(taken)  # rows busy with other transfers
    blocks = list(store_blocks)
    job = SimpleNamespace(
        req_id="r",
        src_spec=GPULoadStoreSpec(blocks, group_sizes=[len(blocks)], block_indices=[1]),
        dst_spec=RaidenLoadStoreSpec([keys[b - 5] for b in blocks]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={7: job}, jobs_to_flush=set(jobs_to_flush)
    )
    s._current_batch_allocated_block_ids = {6}
    with patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
    ):
        res = s.build_connector_meta(_output())
    return s, mgr, keys, res


def test_late_store_under_staging_packs_before_forward():
    """Late store with staging: rows now, an urgent pack (worker
    start_load_kv, before the forward), fenced, and not cancelled by the flush
    of its reused block; the save launches from the rows after the fence."""
    from vllm_torchtpu.offload.raiden_staging import StagedStepOutput
    from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

    s, mgr, keys, res = _staged_late_step(num_rows=8)
    assert res.staging_packs == {}
    assert len(res.staging_urgent_packs) == 1
    ((part_id, (blocks, rows)),) = res.staging_urgent_packs.items()
    assert blocks == [6] and len(rows) == 1
    assert s._staged._store_rows_held == 1
    assert part_id in res.fence_job_ids
    mgr.on_store_job_cancelled.assert_not_called()
    # Every rank retires the fence: the save reads the rows.
    s._staged.on_fenced({part_id: 1})
    mgr.submit_store_job.assert_called_once_with(part_id, [keys[1]], rows)
    # Completing the save releases the urgent part and restores _store_rows_held.
    mgr.poll_finished_jobs.return_value = [
        FinishedJob(job_id=part_id, op=AdmissionOp.STORE, success=True)
    ]
    step_out = StagedStepOutput()
    s._staged.step(step_out)
    assert step_out.finished_store_job_ids == [7]
    assert s._staged._store_rows_held == 0
    assert s._staged.rows.num_free == 8


def test_late_store_under_staging_without_rows_is_cancelled():
    s, mgr, keys, res = _staged_late_step(num_rows=2, taken=2)
    assert res.staging_urgent_packs == {} and res.staging_packs == {}
    assert not s._staged.has_pending_work()
    mgr.submit_store_job.assert_not_called()
    mgr.on_store_job_cancelled.assert_called_once_with([keys[1]])

    # Partial-fit multi-part case: 2 free rows fit the first part (max_part_rows
    # is 1 when num_rows=4), but not all 3 blocks (5, 6, 7); the whole urgent
    # store must be rejected cleanly with no leaked parts.
    s2, mgr2, keys2, res2 = _staged_late_step(
        num_rows=4, taken=2, store_blocks=(5, 6, 7)
    )
    assert res2.staging_urgent_packs == {} and res2.staging_packs == {}
    assert not s2._staged.has_pending_work()
    mgr2.submit_store_job.assert_not_called()
    cancelled = [
        k for call in mgr2.on_store_job_cancelled.call_args_list for k in call.args[0]
    ]
    assert cancelled == keys2


def test_late_store_without_rows_is_cancelled_when_the_base_does_not_flush_it():
    # The held block was reallocated to a KV group the connector does not
    # offload: write-back sees it, but the base flush scans only offloaded
    # groups, so jobs_to_flush misses the job. Queued, it would pack the new
    # request's bytes later; it must be cancelled in this step.
    s, mgr, keys, res = _staged_late_step(num_rows=2, taken=2, jobs_to_flush=())
    assert res.staging_urgent_packs == {} and res.staging_packs == {}
    assert not s._staged.has_pending_work()
    assert res.finished_store_job_ids == [7]
    mgr.submit_store_job.assert_not_called()
    mgr.on_store_job_cancelled.assert_called_once_with([keys[1]])


def _urgent_worker_step(alone):
    """One worker step as the runner drives it (handle_preemptions, bind,
    start_load_kv): alone, or through vLLM's MultiConnector with a sibling
    connector first, as the disaggregated decode stack composes
    TPURaidenConnector and this connector. Returns the order of the
    device-facing calls."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
        MultiKVConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.offload import raiden_connector as rc

    c = rc.TPURaidenOffloadingConnector.__new__(rc.TPURaidenOffloadingConnector)
    c._staging = MagicMock()
    order = []
    c._staging.pack.side_effect = lambda b, r: order.append(("pack", b, r))
    sibling = MagicMock()
    sibling.start_load_kv.side_effect = lambda fc, **kw: order.append(("sibling",))
    multi = object.__new__(MultiConnector)
    multi._connectors = [sibling, c]
    multi._extra_async_saves = {}
    own = rc.RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush=set(),
        staging_urgent_packs={11: ([6, 9], [0, 1])},
    )
    group, meta = c, own
    if not alone:
        group, meta = multi, MultiKVConnectorMetadata(metadata=(MagicMock(), own))
    fence = MagicMock()
    fence.synchronize.side_effect = lambda: order.append(("wait",))
    with (
        patch.object(OffloadingConnector, "handle_preemptions", lambda self, m: None),
        patch.object(OffloadingConnector, "start_load_kv", lambda self, fc, **kw: None),
        patch.object(
            rc,
            "_enqueue_pool_writes",
            side_effect=lambda t: order.append(("enqueue",)),
        ),
        patch.object(rc, "record_fence_event", return_value=fence),
        patch.object(rc, "has_kv_transfer_group", return_value=True),
        patch.object(rc, "get_kv_transfer_group", return_value=group),
    ):
        group.handle_preemptions(meta)
        group.bind_connector_metadata(meta)
        group.start_load_kv(None)
    return order


def test_worker_packs_urgent_rows_before_a_sibling_connector_loads():
    # The sibling's Stage-3 pull may land in the reallocated block: the pack
    # is enqueued and waited for before any child's start_load_kv.
    order = _urgent_worker_step(alone=False)
    assert order == [("pack", [6, 9], [0, 1]), ("enqueue",), ("wait",), ("sibling",)]


def test_worker_alone_packs_urgent_rows_without_a_host_wait():
    # Alone, every write to the blocks is on the in-order device queue behind
    # the pack: no host wait.
    order = _urgent_worker_step(alone=True)
    assert order == [("pack", [6, 9], [0, 1]), ("enqueue",)]
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.offload import raiden_connector as rc

    # Nothing urgent: no pack.
    c = rc.TPURaidenOffloadingConnector.__new__(rc.TPURaidenOffloadingConnector)
    c._staging = MagicMock()
    with patch.object(OffloadingConnector, "handle_preemptions", lambda self, m: None):
        c.handle_preemptions(
            rc.RaidenOffloadingConnectorMetadata(
                load_jobs={}, store_jobs={}, jobs_to_flush=set()
            )
        )
    c._staging.pack.assert_not_called()


def test_hold_all_chunks_needs_block_granularity():
    with pytest.raises(ValueError):
        WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "hold_all_chunks": True}}
        )


def _host_load_holder(window_blocks, hold_all):
    """A finished turn that hit chunks 0-1 in HBM, loaded chunk 2 from the
    host and computed chunk 3: vLLM's CHUNK_LEVEL policy left
    next_stored_chunk_idx at 3 (all cached chunks)."""
    wb, _ = _wb(window_blocks=window_blocks, hold_all_chunks=hold_all)
    keys, gs = _track(wb, "r", [11, 12, 13, 14], next_stored=3)
    assert wb._register("r")
    return wb, keys, gs


def test_host_load_turn_holds_its_hbm_hit_chunks_with_hold_all():
    wb, _, _ = _host_load_holder(2, hold_all=False)
    assert wb.blocks["r"] == {14}  # the HBM-hit chunks 0-1 have no holder
    wb2, _, _ = _host_load_holder(2, hold_all=True)
    assert wb2.blocks["r"] == {11, 12, 13, 14}


def test_hold_all_partial_store_offers_chunks_below_next_stored():
    from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager

    wb, keys, gs = _host_load_holder(16, hold_all=True)
    manager = make_manager(FakeKVCacheStore())
    wb._manager = manager
    # Block 11 (an HBM-hit chunk) reaches the window.
    wb.owners = {11: {"r"}}
    wb.blocks["r"] = {11}
    out = _step(wb)
    assert wb.allowed == {"r": {keys[0]}}
    seen = []

    def base_build(scheduler_output):
        # Like the base: offer the chunks from next_stored_chunk_idx on.
        for req_id in scheduler_output.num_scheduled_tokens:
            st = wb._req_status[req_id]
            g = st.group_states[0]
            res = manager.prepare_store(
                g.offload_keys[g.next_stored_chunk_idx :], st.req_context
            )
            seen.append(list(res.keys_to_store))
            g.next_stored_chunk_idx = 4
        return "meta"

    wb.build(out, base_build)
    assert seen == [[keys[0]]]
    assert gs.next_stored_chunk_idx == 3  # restored


def test_late_store_leaves_block_pool_methods_unpatched():
    get_new_blocks = BlockPool.get_new_blocks
    s = _write_back_scheduler(granularity="block", late_store=True)
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    assert BlockPool.get_new_blocks is get_new_blocks
    assert "get_new_blocks" not in vars(pool)


def test_connector_forwards_the_block_pool_to_its_scheduler():
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    c = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    c.connector_scheduler = MagicMock()
    pool = object()
    c.bind_gpu_block_pool(pool)
    c.connector_scheduler.bind_gpu_block_pool.assert_called_once_with(pool)
    c.connector_scheduler = None
    c.bind_gpu_block_pool(pool)  # worker side: nothing to do
