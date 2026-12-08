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
held blocks near the free-queue head."""

import collections
import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.core.block_pool import BlockPool

from tests.offload.test_raiden_lru_refresh import _bare_scheduler, _group
from vllm_torchtpu.offload.raiden_connector import WriteBackPolicy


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


def _scheduler(window_blocks=2, num_blocks=16):
    s = _bare_scheduler([_group(0)])
    s.config.blocks_per_chunk = 1
    s.config.offload_prompt_only = True
    s._write_back = WriteBackPolicy(
        window_blocks=window_blocks, granularity="block", store_ahead_factor=1
    )
    s._contiguous_alloc_scan_factor = 1  # leave the pool's order alone
    s._flush_real_reuse = False
    s._wb_drop_covered = False
    s._offload_stats = False
    s._fence_pending = {}
    s._wb_blocks = collections.OrderedDict()
    s._wb_owners = {}
    s._wb_ahead_resident = set()
    s._maybe_log_write_back = lambda: None
    s.manager = MagicMock()
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16)
    s.attach_block_pool(pool)
    return s, pool


def _held(s, req_id, block_ids, num_prompt_tokens=10_000):
    keys = [f"{req_id}-k{i}" for i in range(len(block_ids))]
    gs = SimpleNamespace(
        next_stored_chunk_idx=0, offload_keys=keys, block_ids=block_ids
    )
    s._req_status[req_id] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=num_prompt_tokens),
        req_context=object(),
        group_states=[gs],
        transfer_jobs=set(),
    )
    assert s._wb_register(req_id)
    return keys, gs


def _step(s, allocated=(), finished=()):
    out = SimpleNamespace(
        finished_req_ids=set(finished), num_scheduled_tokens={}, scheduled_new_reqs=[]
    )
    with patch(
        "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
        return_value=set(allocated),
    ), patch(
        "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
        side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
    ):
        return s._write_back_output_blocks(out)


def test_window_stores_only_chunks_near_the_head():
    s, pool = _scheduler(window_blocks=2)
    # The free queue starts 1, 2, 3, ...: blocks 1 and 2 are in the window.
    keys, _ = _held(s, "r", [1, 2, 3, 4])
    out = _step(s)
    assert s._wb_allowed == {"r": {keys[0], keys[1]}}
    assert out.num_scheduled_tokens == {"r": 0}
    assert out.finished_req_ids == set()
    assert s._wb_blocks["r"] == {3, 4}  # still held for the rest
    assert set(s._wb_owners) == {3, 4}
    assert s._wb_to_release == set()


def test_reused_block_is_forgotten_without_dropping_the_holder():
    s, pool = _scheduler(window_blocks=1)
    _held(s, "r", [5, 6, 7])
    _step(s, allocated={6})
    assert s._wb_blocks["r"] == {5, 7}
    assert s.wb_counters["dropped_requests"] == 0
    # Every block gone: the holder is released, not finished through the base.
    _step(s, allocated={5, 7})
    assert s._wb_to_release == {"r"}


def test_build_partial_limits_prepare_store_and_restores_index():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s, pool = _scheduler(window_blocks=2)
    keys, gs = _held(s, "r", [1, 2, 3])
    _held(s, "q", [9, 10])  # outside the window: untouched
    out = _step(s)
    seen = []
    s.manager.prepare_store = lambda ks, ctx: seen.append(list(ks)) or "ok"

    def fake_base(self, scheduler_output):
        # The base offers every chunk past next_stored_chunk_idx and advances it.
        for req_id in scheduler_output.num_scheduled_tokens:
            st = self._req_status[req_id]
            self.manager.prepare_store(st.group_states[0].offload_keys, st.req_context)
            st.group_states[0].next_stored_chunk_idx = 3
        return "meta"

    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        assert s._wb_build_partial(out) == "meta"
    assert seen == [[keys[0], keys[1]]]
    assert gs.next_stored_chunk_idx == 0
    assert s.manager.prepare_store.__name__ == "<lambda>"  # unwrapped again
    assert s._wb_allowed == {}


def test_release_happens_after_the_partial_store():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s, pool = _scheduler(window_blocks=4)
    _held(s, "r", [1, 2])  # both in the window: stored, then nothing is left
    out = _step(s)
    assert s._wb_to_release == {"r"}
    s.manager.prepare_store = lambda ks, ctx: "ok"
    with patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: "meta"
    ):
        s._wb_build_partial(out)
    assert "r" not in s._req_status
    assert "r" not in s._wb_blocks
    assert s.wb_counters["released_requests"] == 1
    s.manager.on_request_finished.assert_called_once()


def test_request_granularity_unchanged():
    s, pool = _scheduler(window_blocks=2)
    s._write_back = WriteBackPolicy(window_blocks=2)
    _held(s, "r", [1, 2, 3, 4])
    assert s._wb_near_eviction() == ["r"]


def test_late_store_policy_needs_block_granularity():
    with pytest.raises(ValueError):
        WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "late_store": True}}
        )


def _late_scheduler(window_blocks=1):
    s, pool = _scheduler(window_blocks=window_blocks)
    s._write_back = WriteBackPolicy(
        window_blocks=window_blocks,
        granularity="block",
        late_store=True,
        store_ahead_factor=1,
    )
    # attach again: late_store installs the fresh-block watch
    s.attach_block_pool(pool)
    assert s._fresh_block_ids is not None
    return s, pool


def test_late_store_stores_reallocated_held_chunk_now():
    s, pool = _late_scheduler(window_blocks=1)
    keys, _ = _held(s, "r", [5, 6, 7])  # free queue head is block 1: not r's
    _step(s)
    assert s._wb_allowed == {}
    s._fresh_block_ids.update({6})
    _step(s, allocated={6})
    assert s._wb_allowed == {"r": {keys[1]}}
    assert s._wb_urgent == {"r"}
    assert s._wb_blocks["r"] == {5, 7}
    # A prefix hit (not fresh) is only forgotten.
    s._fresh_block_ids.clear()
    _step(s, allocated={5})
    assert s._wb_allowed == {} and s._wb_urgent == set()
    assert s._wb_blocks["r"] == {7}


def test_late_store_skips_holders_registered_this_step():
    s, pool = _late_scheduler(window_blocks=1)
    keys = [f"n-k{i}" for i in range(2)]
    gs = SimpleNamespace(
        next_stored_chunk_idx=0, offload_keys=keys, block_ids=[8, 9]
    )
    s._req_status["n"] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=object(),
        group_states=[gs],
        transfer_jobs=set(),
    )
    s._fresh_block_ids.update({8})
    _step(s, allocated={8}, finished={"n"})
    assert s._wb_urgent == set()
    assert s._wb_blocks["n"] == {9}


def test_late_store_job_skips_the_fence():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

    s, pool = _late_scheduler(window_blocks=1)
    keys, _ = _held(s, "r", [5, 6])
    _step(s)
    s._fresh_block_ids.update({6})
    mgr = MagicMock()
    mgr.poll_finished_jobs.return_value = []
    mgr.drain_jobs.return_value = []
    mgr.is_job_launched.return_value = True
    s._raiden_manager = mgr
    s.manager = mgr
    job = SimpleNamespace(
        req_id="r",
        src_spec=GPULoadStoreSpec([6], group_sizes=[1], block_indices=[1]),
        dst_spec=RaidenLoadStoreSpec([keys[1]]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={7: job}, jobs_to_flush={7}
    )
    out = SimpleNamespace(
        finished_req_ids=set(), num_scheduled_tokens={}, scheduled_new_reqs=[]
    )
    with patch(
        "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
        return_value={6},
    ), patch(
        "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
        side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
    ), patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
    ):
        s.build_connector_meta(out)
    mgr.submit_store_job.assert_called_once_with(7, [keys[1]], [6])
    assert 7 not in s._fence_pending
    mgr.drain_jobs.assert_called_once_with({7})


def _staged_late_step(
    num_rows, taken=0, rescue=False, store_blocks=(6,), rescue_split=False
):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    from vllm_torchtpu.offload.raiden_staging import StagedTransferScheduler
    from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

    s, pool = _late_scheduler(window_blocks=1)
    keys, _ = _held(s, "r", [5, 6, 7])
    _step(s)
    s._fresh_block_ids.update({6})
    s._staged_rescue = rescue
    mgr = MagicMock()
    mgr.poll_finished_jobs.return_value = []
    s._raiden_manager = mgr
    s.manager = mgr
    s._staged = StagedTransferScheduler(mgr, num_rows, 1, rescue_split=rescue_split)
    if taken:
        s._staged.rows.take(taken)  # rows busy with other transfers
    blocks = list(store_blocks)
    job = SimpleNamespace(
        req_id="r",
        src_spec=GPULoadStoreSpec(
            blocks, group_sizes=[len(blocks)], block_indices=[1]
        ),
        dst_spec=RaidenLoadStoreSpec([keys[b - 5] for b in blocks]),
    )
    meta = OffloadingConnectorMetadata(
        load_jobs={}, store_jobs={7: job}, jobs_to_flush={7}
    )
    out = SimpleNamespace(
        finished_req_ids=set(), num_scheduled_tokens={}, scheduled_new_reqs=[]
    )
    with patch(
        "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
        return_value={6},
    ), patch(
        "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
        side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
    ), patch.object(
        OffloadingConnectorScheduler, "build_connector_meta", lambda self, o: meta
    ):
        res = s.build_connector_meta(out)
    return s, mgr, keys, res


def test_late_store_under_staging_packs_before_forward():
    """Late store with staging: rows now, an urgent pack (worker
    start_load_kv, before the forward), fenced, and not cancelled by the flush
    of its reused block; the save launches from the rows after the fence."""
    s, mgr, keys, res = _staged_late_step(num_rows=8)
    assert res.staging_packs == {}
    assert len(res.staging_urgent_packs) == 1
    (part_id, (blocks, rows)), = res.staging_urgent_packs.items()
    assert blocks == [6] and len(rows) == 1
    assert part_id in res.fence_job_ids
    mgr.on_store_job_cancelled.assert_not_called()
    # Every rank retires the fence: the save reads the rows.
    s._staged.on_fenced({part_id: 1})
    mgr.submit_store_job.assert_called_once_with(part_id, [keys[1]], rows)


def test_late_store_under_staging_without_rows_is_cancelled():
    s, mgr, keys, res = _staged_late_step(num_rows=2, taken=2)
    assert res.staging_urgent_packs == {} and res.staging_packs == {}
    mgr.submit_store_job.assert_not_called()
    mgr.on_store_job_cancelled.assert_called_once_with([keys[1]])


def test_staged_rescue_packs_the_reallocated_part_of_a_late_store():
    """TPU_RAIDEN_STAGED_RESCUE: a late store that does not fit the free rows
    as a whole still packs its reallocated part before the forward; the part
    whose block is not reallocated stays queued instead of being cancelled."""
    s, mgr, keys, res = _staged_late_step(
        num_rows=2, taken=1, rescue=True, store_blocks=(6, 7)
    )
    ((part_id, (blocks, rows)),) = res.staging_urgent_packs.items()
    assert blocks == [6] and len(rows) == 1
    assert part_id in res.fence_job_ids
    mgr.on_store_job_cancelled.assert_not_called()
    assert s._staged.stats["store_urgent_no_rows"] == 1
    assert s._staged.stats["store_kept_queued_parts"] == 1
    # Without the flag the same step cancels the whole job.
    s, mgr, keys, res = _staged_late_step(num_rows=2, taken=1, store_blocks=(6, 7))
    assert res.staging_urgent_packs == {}
    cancelled = [c.args[0] for c in mgr.on_store_job_cancelled.call_args_list]
    assert sorted(cancelled) == [[keys[1]], [keys[2]]]


def test_staged_rescue_split_packs_only_the_reallocated_block():
    """TPU_RAIDEN_STAGED_RESCUE_SPLIT: one free row, a queued part [6, 7] of
    which only 6 is reallocated: 6 packs before the forward, 7 stays queued
    (without the split the part needs 2 rows and is cancelled)."""
    s, mgr, keys, res = _staged_late_step(
        num_rows=4, taken=3, rescue=True, store_blocks=(6, 7), rescue_split=True
    )
    ((part_id, (blocks, rows)),) = res.staging_urgent_packs.items()
    assert blocks == [6] and len(rows) == 1
    assert part_id in res.fence_job_ids
    mgr.on_store_job_cancelled.assert_not_called()
    assert s._staged.stats["store_split_queued_parts"] == 1
    s, mgr, keys, res = _staged_late_step(
        num_rows=4, taken=3, rescue=True, store_blocks=(6, 7)
    )
    assert res.staging_urgent_packs == {}
    mgr.on_store_job_cancelled.assert_called_once_with([keys[1], keys[2]])


def test_staged_rescue_installs_the_fresh_watch():
    s, pool = _scheduler(window_blocks=1)
    s._fresh_block_ids = None
    pool2 = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    s._staged_rescue = True
    s.attach_block_pool(pool2)
    assert s._fresh_block_ids is not None
    pool2.get_new_blocks(2)
    assert len(s._fresh_block_ids) == 2


def test_worker_start_load_kv_packs_urgent_rows_first():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    from vllm_torchtpu.offload.raiden_connector import (
        RaidenOffloadingConnectorMetadata,
        TPURaidenOffloadingConnector,
    )

    c = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    c._staging = MagicMock()
    order = []
    c._staging.pack.side_effect = lambda b, r: order.append(("pack", b, r))
    c._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush=set(),
        staging_urgent_packs={11: ([6, 9], [0, 1])},
    )
    with patch.object(
        OffloadingConnector,
        "start_load_kv",
        lambda self, fc, **kw: order.append(("base",)),
    ), patch(
        "vllm_torchtpu.offload.raiden_connector._enqueue_pool_writes",
        side_effect=lambda t: order.append(("enqueue",)),
    ):
        c.start_load_kv(None)
    assert order == [("base",), ("pack", [6, 9], [0, 1]), ("enqueue",)]
    # Nothing urgent: no pack.
    c._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}, jobs_to_flush=set()
    )
    with patch.object(
        OffloadingConnector, "start_load_kv", lambda self, fc, **kw: None
    ):
        c.start_load_kv(None)
    assert len(order) == 3


def test_hold_all_chunks_needs_block_granularity():
    with pytest.raises(ValueError):
        WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "hold_all_chunks": True}}
        )


def _host_load_holder(s, hold_all):
    """A finished turn that hit chunks 0-1 in HBM, loaded chunk 2 from the
    host and computed chunk 3: vLLM's CHUNK_LEVEL policy left
    next_stored_chunk_idx at 3 (all cached chunks)."""
    s._write_back = WriteBackPolicy(
        window_blocks=s._write_back.window_blocks,
        granularity="block",
        hold_all_chunks=hold_all,
        store_ahead_factor=1,
    )
    keys, gs = _held_unregistered(s, "r", [11, 12, 13, 14], next_stored=3)
    assert s._wb_register("r")
    return keys, gs


def _held_unregistered(s, req_id, block_ids, next_stored):
    keys = [f"{req_id}-k{i}" for i in range(len(block_ids))]
    gs = SimpleNamespace(
        next_stored_chunk_idx=next_stored, offload_keys=keys, block_ids=block_ids
    )
    s._req_status[req_id] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=10_000),
        req_context=object(),
        group_states=[gs],
        transfer_jobs=set(),
    )
    return keys, gs


def test_host_load_turn_holds_its_hbm_hit_chunks_with_hold_all():
    s, pool = _scheduler(window_blocks=2)
    _host_load_holder(s, hold_all=False)
    assert s._wb_blocks["r"] == {14}  # the HBM-hit chunks 0-1 have no holder
    s2, pool2 = _scheduler(window_blocks=2)
    _host_load_holder(s2, hold_all=True)
    assert s2._wb_blocks["r"] == {11, 12, 13, 14}


def test_hold_all_partial_store_offers_chunks_below_next_stored():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s, pool = _scheduler(window_blocks=16)
    keys, gs = _host_load_holder(s, hold_all=True)
    # Block 11 (an HBM-hit chunk) reaches the window.
    s._wb_owners = {11: {"r"}}
    s._wb_blocks["r"] = {11}
    out = _step(s)
    assert s._wb_allowed == {"r": {keys[0]}}
    seen = []
    s.manager.prepare_store = lambda ks, ctx: seen.append(list(ks)) or "ok"

    def fake_base(self, scheduler_output):
        # Like the base: offer the chunks from next_stored_chunk_idx on.
        for req_id in scheduler_output.num_scheduled_tokens:
            st = self._req_status[req_id]
            g = st.group_states[0]
            self.manager.prepare_store(
                g.offload_keys[g.next_stored_chunk_idx :], st.req_context
            )
            g.next_stored_chunk_idx = 4
        return "meta"

    with patch.object(OffloadingConnectorScheduler, "build_connector_meta", fake_base):
        s._wb_build_partial(out)
    assert seen == [[keys[0]]]
    assert gs.next_stored_chunk_idx == 3  # restored


def test_window_rescanned_only_after_a_block_leaves_the_queue():
    s, pool = _scheduler(window_blocks=2)
    keys, _ = _held(s, "r", [1, 2, 3, 4])
    _step(s)
    assert s.wb_counters["window_scans"] == 1
    # Nothing left the queue: the window still holds only stored blocks.
    _step(s)
    assert s.wb_counters["window_scans"] == 1
    assert s._wb_allowed == {}
    # An allocation moves blocks 3 and 4 to the head.
    assert [b.block_id for b in pool.get_new_blocks(2)] == [1, 2]
    _step(s)
    assert s.wb_counters["window_scans"] == 2
    assert s._wb_allowed == {"r": {keys[2], keys[3]}}


def test_prefix_hit_on_a_free_block_marks_the_window_stale():
    s, pool = _scheduler(window_blocks=2)
    _held(s, "r", [5, 6])
    _step(s)
    pool.touch([pool.blocks[5]])  # a prefix hit takes block 5 off the queue
    _step(s)
    assert s.wb_counters["window_scans"] == 2


def test_new_holder_marks_the_window_stale():
    s, pool = _scheduler(window_blocks=2)
    _step(s)
    keys, _ = _held(s, "r", [1, 9])
    _step(s)
    assert s.wb_counters["window_scans"] == 2
    assert s._wb_allowed == {"r": {keys[0]}}


def test_held_block_freed_without_a_new_holder_marks_the_window_stale():
    s, pool = _scheduler(window_blocks=4, num_blocks=8)
    blocks = pool.get_new_blocks(7)  # the free queue is empty
    shared = blocks[0]
    shared.set_block_hash(b"h", 16)
    pool.touch([shared])  # a second request holds it too
    _held(s, "a", [shared.block_id])  # the first one finished and holds it
    pool.free_blocks([shared])
    _step(s)
    assert s._wb_allowed == {}  # still referenced: not in the queue
    # The second request lets go (a preemption: no new holder): the block
    # joins the short queue, inside the window.
    pool.free_blocks([shared])
    _step(s)
    assert s._wb_allowed == {"a": {"a-k0"}}


@pytest.mark.parametrize("segmented", [False, True])
def test_window_matches_a_full_walk_on_every_step(segmented):
    """Random allocations, prefix hits (of free and of running blocks), frees
    with and without a new holder: each step's window equals a full walk of
    the first ``window_blocks`` free blocks, on vLLM's free queue and on the
    reuse-aware segmented one."""
    import random

    from vllm_torchtpu.core.reuse_aware_eviction import SegmentedFreeBlockQueue

    def full_walk(s, pool):
        picked = {}
        queue = pool.free_block_queue
        block = queue.fake_free_list_head.next_free_block
        for _ in range(s._write_back.window_blocks):
            if block is queue.fake_free_list_tail:
                break
            for req_id in s._wb_owners.get(block.block_id, ()):
                picked.setdefault(req_id, set()).add(block.block_id)
            block = block.next_free_block
        return picked

    rng = random.Random(0)
    s, pool = _scheduler(window_blocks=6, num_blocks=48)
    if segmented:
        queue = SegmentedFreeBlockQueue.adopt(
            pool.free_block_queue, len(pool.blocks), 2, 0.3
        )
        pool.free_block_queue = queue
        watched_touch = pool.touch

        def touch(blocks):
            for b in blocks:
                queue.hits[b.block_id] += 1
            watched_touch(blocks)

        pool.touch = touch
    running: list[list] = []
    for step in range(600):
        op = rng.random()
        free = pool.get_num_free_blocks()
        if op < 0.35 and free > 4:
            blocks = pool.get_new_blocks(rng.randint(1, min(8, free - 1)))
            for b in blocks:
                if rng.random() < 0.8:
                    b.set_block_hash(f"h{step}-{b.block_id}".encode(), 16)
            running.append(blocks)
        elif op < 0.5:
            hashed = [b for b in pool.blocks[1:] if b.block_hash]
            if hashed:
                hit = rng.sample(hashed, min(len(hashed), rng.randint(1, 3)))
                pool.touch(hit)
                running.append(hit)
        elif running:
            blocks = running.pop(rng.randrange(len(running)))
            pool.free_blocks(blocks)
            keyed = [b.block_id for b in blocks if b.block_hash]
            if keyed and rng.random() < 0.7:  # else a preemption: no holder
                _held(s, f"r{step}", keyed)
        expected = full_walk(s, pool)
        assert s._wb_window_blocks()[0] == expected, step
        s._wb_forget_blocks(set().union(*expected.values()) if expected else set())
    assert 0 < s.wb_counters["window_scans"] < 600


def test_loads_past_the_window_in_one_step_are_deferred():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    s, pool = _scheduler(window_blocks=4)
    s._offload_stats = False
    s._loss_trace = False
    hits = iter([(5 * 128, True), (128, True), (3 * 128, True), (0, False)])
    with patch.object(
        OffloadingConnectorScheduler,
        "get_num_new_matched_tokens",
        lambda self, request, n, *a, **k: next(hits),
    ):

        def load():
            return s.get_num_new_matched_tokens(SimpleNamespace(), 0)

        assert load() == (640, True)  # the step's first load goes ahead
        assert load() == (None, False)  # past the window: next step
        s._wb_step_load_blocks = 0  # build_connector_meta: a new step
        assert load() == (384, True)
        assert load() == (0, False)  # no load: never deferred
    assert s.wb_counters["deferred_loads"] == 1


def test_store_ahead_stores_only_chunks_not_on_the_host():
    s, pool = _scheduler(window_blocks=2)
    s._write_back = WriteBackPolicy(
        window_blocks=2, granularity="block", store_ahead_factor=2
    )
    keys, _ = _held(s, "r", [1, 2, 3, 4, 5])
    # Block 3's chunk is on the host already, block 4's is not.
    s._raiden_manager.keys_to_store = MagicMock(
        side_effect=lambda ks: {k for k in ks if k != keys[2]}
    )
    s._touch_on_flush = MagicMock()
    _step(s)
    assert s._wb_allowed == {"r": {keys[0], keys[1], keys[3]}}
    assert s._wb_blocks["r"] == {3, 5}  # resident 3 waits for the window
    assert s._wb_ahead_resident == {3}
    s._touch_on_flush.assert_called_once_with("r")  # a window pick
    # Nothing changed: no rescan, no new probe of block 3.
    _step(s)
    assert s._raiden_manager.keys_to_store.call_count == 1
    # Two blocks allocated: 3 and 5 are in the window now and stored there.
    pool.get_new_blocks(2)
    _step(s)
    assert s._wb_allowed == {"r": {keys[2], keys[4]}}
    assert s._wb_ahead_resident == set()


def test_store_ahead_only_holder_is_not_touched():
    s, pool = _scheduler(window_blocks=2)
    s._write_back = WriteBackPolicy(
        window_blocks=2, granularity="block", store_ahead_factor=2
    )
    keys, _ = _held(s, "r", [3, 4])
    s._raiden_manager.keys_to_store = MagicMock(side_effect=set)
    s._touch_on_flush = MagicMock()
    _step(s)
    assert s._wb_allowed == {"r": {keys[0], keys[1]}}
    s._touch_on_flush.assert_not_called()


# -- held-block index and peek key cache ----------------------------------------


class _CountingList(list):
    """A block table that counts full scans (iterations)."""

    scans = 0

    def __iter__(self):
        _CountingList.scans += 1
        return super().__iter__()


def test_window_reads_the_index_not_the_block_tables(monkeypatch):
    monkeypatch.setenv("TPU_RAIDEN_HOST_FASTPATH", "1")  # the index / key cache
    s, pool = _scheduler(window_blocks=2)
    s._write_back = WriteBackPolicy(
        window_blocks=2, granularity="block", store_ahead_factor=2
    )
    s._raiden_manager.keys_to_store = MagicMock(side_effect=lambda ks: set(ks))
    s._touch_on_flush = MagicMock()
    keys, _ = _held(s, "r", _CountingList(range(1, 41)))
    _held(s, "q", _CountingList([1, 2, 50, 51]))  # shares blocks 1 and 2
    after_register = _CountingList.scans
    for _ in range(6):
        _step(s)
        pool.get_new_blocks(2)
    assert s.wb_counters["stored_chunks"] > 0
    # The per-step chunk lookups never scan a holder's whole block table.
    assert _CountingList.scans == after_register


def _twin_schedulers(num_groups, bpc, window, ahead):
    """Two schedulers driven the same way: one reads the held-block index, the
    other always scans the block tables (the lookup before the index)."""
    from tests.offload.test_raiden_lru_refresh import _group as group

    twins = []
    for indexed in (True, False):
        s, pool = _scheduler(window_blocks=window, num_blocks=80)
        s.config.kv_group_configs = [group(g) for g in range(num_groups)]
        s.config.blocks_per_chunk = bpc
        s._write_back = WriteBackPolicy(
            window_blocks=window,
            granularity="block",
            store_ahead_factor=ahead,
            max_requests_per_step=64,
        )
        s._raiden_manager.keys_to_store = MagicMock(
            side_effect=lambda ks: {k for k in ks if not k.endswith(("3", "7"))}
        )
        s._touch_on_flush = MagicMock()
        if not indexed:
            s._wb_index = lambda: {}
        twins.append((s, pool))
    return twins


def _hold_twins(twins, req_id, tables):
    states = []
    for s, _ in twins:
        gss = [
            SimpleNamespace(
                next_stored_chunk_idx=0,
                offload_keys=[f"{req_id}-g{g}-k{i}" for i in range(len(t) // 2)],
                block_ids=list(t),
            )
            for g, t in enumerate(tables)
        ]
        s._req_status[req_id] = SimpleNamespace(
            req=SimpleNamespace(num_prompt_tokens=10**6),
            req_context=object(),
            group_states=gss,
            transfer_jobs=set(),
        )
        states.append(gss)
    return states


def _wb_state(s):
    return (
        dict(s._wb_allowed),
        set(s._wb_to_release),
        set(s._wb_urgent),
        {r: set(b) for r, b in s._wb_blocks.items()},
        {b: set(o) for b, o in s._wb_owners.items()},
        set(s._wb_ahead_resident),
        dict(s.wb_counters),
        [c.args for c in s._raiden_manager.keys_to_store.call_args_list],
    )


def test_index_matches_block_table_scan_randomized():
    import random

    for seed in range(40):
        rng = random.Random(seed)
        num_groups = rng.choice([1, 2])
        bpc = rng.choice([1, 2])
        twins = _twin_schedulers(
            num_groups, bpc, window=rng.choice([2, 4, 8]), ahead=rng.choice([1, 2, 3])
        )
        free_ids = list(range(1, 80))
        rng.shuffle(free_ids)
        tables_of = {}
        for step in range(12):
            finished = set()
            for _ in range(rng.choice([0, 1, 2])):
                req_id = f"r{seed}-{step}-{len(tables_of)}"
                tables = []
                for _ in range(num_groups):
                    n = rng.randrange(1, 10) * bpc + rng.choice([0, 1])
                    # Prefix sharing: start from an earlier holder's blocks.
                    shared = []
                    if tables_of and rng.random() < 0.4:
                        shared = list(rng.choice(list(tables_of.values()))[0])[:bpc]
                    t = (shared + rng.sample(free_ids, n))[:n]
                    t = [0 if rng.random() < 0.1 else b for b in t]  # null blocks
                    tables.append(t)
                tables_of[req_id] = tables
                states = _hold_twins(twins, req_id, tables)
                finished.add(req_id)
            # A sliding-window style zeroing of a held table position, in place.
            if tables_of and rng.random() < 0.3:
                req_id = rng.choice(list(tables_of))
                g = rng.randrange(num_groups)
                for s, _ in twins:
                    rs_ = s._req_status.get(req_id)
                    if rs_ is not None and rs_.group_states[g].block_ids:
                        pos = random.Random(step).randrange(
                            len(rs_.group_states[g].block_ids)
                        )
                        rs_.group_states[g].block_ids[pos] = 0
            n_alloc = rng.choice([0, 1, 3, 6])
            allocated = set()
            for s, pool in twins:
                got = {b.block_id for b in pool.get_new_blocks(n_alloc)}
                allocated = got
            fresh = set(rng.sample(sorted(allocated), k=len(allocated) // 2))
            results = []
            for s, _ in twins:
                s._fresh_block_ids = set(fresh)
                s._write_back = dataclasses.replace(
                    s._write_back, late_store=random.Random(step).random() < 0.5
                )
                _step(s, allocated=allocated, finished=finished)
                results.append(_wb_state(s))
            assert results[0] == results[1], (seed, step)


def test_index_follows_zeroed_and_cleared_tables():
    s, pool = _scheduler(window_blocks=4)
    s._touch_on_flush = MagicMock()
    keys, gs = _held(s, "r", [1, 2, 3, 4, 5])
    gs.block_ids[1] = 0  # the base zeroes a reused sliding-window position
    _step(s)
    assert s._wb_allowed == {"r": {keys[0], keys[2], keys[3]}}
    keys2, gs2 = _held(s, "q", [9, 10])
    gs2.block_ids.clear()
    pool.get_new_blocks(8)  # 9 and 10 reach the window
    _step(s)
    assert "q" not in s._wb_allowed
    # Unregistering drops the index entry.
    s._wb_unregister("r")
    assert "r" not in s._wb_bid_to_chunks


def _peek_scheduler(tokens_per_chunk=256):
    from tests.offload.test_raiden_lru_refresh import _bare_scheduler as bare
    from tests.offload.test_raiden_lru_refresh import _group as group

    s = bare([group(0, tokens_per_chunk=tokens_per_chunk)])
    s._raiden_manager.count_resident_prefix = MagicMock(
        side_effect=lambda keys: min(len(keys), 2)
    )
    return s


def _peek_request(req_id, n_hashes):
    return SimpleNamespace(
        request_id=req_id,
        skip_reading_prefix_cache=False,
        block_hashes=[b"%s-h%d" % (req_id.encode(), i) for i in range(n_hashes)],
        num_tokens=n_hashes * 128 + 5,
    )


def _old_peek_keys(req, num_local_tokens, hpc=2, tpc=256):
    from vllm.v1.kv_offload.base import make_offload_key

    start_chunk = num_local_tokens // tpc
    return [
        make_offload_key(req.block_hashes[idx], 0)
        for idx in range((start_chunk + 1) * hpc - 1, len(req.block_hashes), hpc)
    ]


def test_peek_keys_built_once_per_request_and_length(monkeypatch):
    monkeypatch.setenv("TPU_RAIDEN_HOST_FASTPATH", "1")  # the index / key cache
    from vllm.v1.kv_offload.base import make_offload_key

    s = _peek_scheduler()
    req = _peek_request("r", 11)
    with patch(
        "vllm_torchtpu.offload.raiden_connector.make_offload_key",
        side_effect=make_offload_key,
    ) as mk:
        for local in (0, 256, 512, 0, 1024, 2560):
            got = s.peek_external_prefix_tokens(req, local)
            (keys,), _ = s._raiden_manager.count_resident_prefix.call_args
            assert keys == _old_peek_keys(req, local)
            hit = min(len(keys), 2)
            assert got == max(0, min((local // 256 + hit) * 256, req.num_tokens - 1) - local)
        assert mk.call_count == 5  # 11 hashes, 2 per chunk: built once
        req.block_hashes.append(b"r-h11")  # the request grew a block
        s.peek_external_prefix_tokens(req, 0)
        assert mk.call_count == 5 + 6
        (keys,), _ = s._raiden_manager.count_resident_prefix.call_args
        assert keys == _old_peek_keys(req, 0)


def test_peek_key_cache_cleared_at_finish_and_bounded(monkeypatch):
    monkeypatch.setenv("TPU_RAIDEN_HOST_FASTPATH", "1")  # the index / key cache
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    from vllm_torchtpu.offload import raiden_connector

    s = _peek_scheduler()
    s._lru_refresh_on_finish = False
    s._write_back = None
    s.peek_external_prefix_tokens(_peek_request("a", 6), 0)
    s.peek_external_prefix_tokens(_peek_request("b", 6), 0)
    assert {k[0] for k in s._peek_keys_cache} == {"a", "b"}
    with patch.object(
        OffloadingConnectorScheduler, "request_finished", return_value=(False, None)
    ):
        s.request_finished(SimpleNamespace(request_id="a"))
    assert {k[0] for k in s._peek_keys_cache} == {"b"}
    for i in range(raiden_connector._PEEK_KEYS_CACHE_MAX + 10):
        s.peek_external_prefix_tokens(_peek_request(f"x{i}", 4), 0)
    assert len(s._peek_keys_cache) <= raiden_connector._PEEK_KEYS_CACHE_MAX
