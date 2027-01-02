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
"""Write-back store policy of the Raiden offloading scheduler: finished
requests are stored only when their blocks near eviction, never on compute."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from tests.offload import test_raiden_store_offload as base
from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _FakeFinishedRequest,
    _key,
    make_manager,
)
from vllm_torchtpu.offload.raiden_write_back import WriteBackPolicy, WriteBackScheduler


def _pool(free_order, hashed=(), num_blocks=16):
    """A block pool whose (real) free queue hands out ``free_order`` first.
    Its `blocks` have no hash except ``hashed`` (prefix-cache committed)."""
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

    queue = FreeKVCacheBlockQueue([KVCacheBlock(bid) for bid in free_order])
    blocks = [KVCacheBlock(bid) for bid in range(num_blocks)]
    for bid in hashed:
        blocks[bid].block_hash = f"h{bid}".encode()
    return SimpleNamespace(free_block_queue=queue, blocks=blocks)


def _output(finished=(), new_blocks=None):
    from vllm.v1.core.sched.output import SchedulerOutput

    out = SchedulerOutput.make_empty()
    out.finished_req_ids = set(finished)
    out.num_scheduled_tokens = {"running": 4}
    if new_blocks:
        out.scheduled_cached_reqs.req_ids = ["running"]
        out.scheduled_cached_reqs.new_block_ids = [(list(new_blocks),)]
        out.scheduled_cached_reqs.resumed_req_ids = set()
    return out


class TestWriteBackPolicyConfig(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(WriteBackPolicy.from_extra_config({}))
        self.assertIsNone(
            WriteBackPolicy.from_extra_config({"store_policy": "write_through"})
        )
        self.assertEqual(
            WriteBackPolicy.from_extra_config({"store_policy": "write_back"}),
            WriteBackPolicy(),
        )
        policy = WriteBackPolicy.from_extra_config(
            {"store_policy": {"mode": "write_back", "window_blocks": 7}}
        )
        self.assertEqual(policy, WriteBackPolicy(window_blocks=7))
        for bad in ("lru", {"mode": "write_back", "w": 1}, {"mode": "x"}):
            with self.assertRaises(ValueError):
                WriteBackPolicy.from_extra_config({"store_policy": bad})

    def test_rejects_values_of_the_wrong_type(self):
        for name, value in (
            ("late_store", "false"),
            ("hold_all_chunks", 1),
            ("window_blocks", 2.0),
            ("window_blocks", True),
            ("max_requests_per_step", "8"),
            ("granularity", 1),
        ):
            policy = {"mode": "write_back", "granularity": "block", name: value}
            with self.assertRaisesRegex(ValueError, f"store_policy {name} must be"):
                WriteBackPolicy.from_extra_config({"store_policy": policy})
        policy = {"mode": "write_back", "granularity": "block", "late_store": False}
        self.assertEqual(
            WriteBackPolicy.from_extra_config({"store_policy": policy}),
            WriteBackPolicy(granularity="block"),
        )


_POLICY = WriteBackPolicy(window_blocks=2, max_requests_per_step=1)


class TestWriteBackScheduling(unittest.TestCase):
    TPC = base.TestFinishedRequestStoreBuild.TPC

    def _sched(self, policy=_POLICY):
        helper = base.TestFinishedRequestStoreBuild()
        sched = helper._make_sched(make_manager(FakeKVCacheStore()))
        sched.manager = MagicMock(wraps=sched.manager)
        sched._write_back = WriteBackScheduler(
            policy, sched._req_status, sched.manager, 1
        )
        self.helper = helper
        return sched

    @staticmethod
    def _wb_output(sched, out, alloc_block_ids=()):
        return sched._write_back.scheduler_output(out, set(alloc_block_ids))

    def _finished(self, sched, req_id, block_ids):
        from vllm.v1.request import RequestStatus

        n = len(block_ids)
        req = _FakeFinishedRequest(
            req_id, n * self.TPC + 1, n * self.TPC, RequestStatus.FINISHED_STOPPED
        )
        keys = [_key(100 * len(req_id) + i) for i in range(n)]
        self.helper._track(sched, req, keys, list(block_ids))
        return keys

    def test_held_until_near_eviction_and_no_write_through(self):
        sched = self._sched()
        keys = self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6]))
        out = self._wb_output(sched, _output(finished={"a"}))
        # Held: neither stored nor finished; running requests never store.
        self.assertEqual(out.finished_req_ids, set())
        self.assertEqual(out.num_scheduled_tokens, {})
        self.assertEqual(sched._build_store_jobs(out), {})
        self.assertIn("a", sched._write_back.blocks)
        sched.manager.on_request_finished.assert_not_called()
        # Its blocks reach the head of the free queue: stored now.
        sched.bind_gpu_block_pool(_pool([5, 6, 1]))
        out = self._wb_output(sched, _output())
        self.assertEqual(out.finished_req_ids, {"a"})
        (job,) = sched._build_store_jobs(out).values()
        self.assertEqual(job.dst_spec.keys, keys)
        self.assertEqual(job.src_spec.block_ids.tolist(), [5, 6])
        self.assertEqual(sched._write_back.blocks, {})
        self.assertEqual(sched._write_back.owners, {})

    def test_reused_block_drops_the_request_without_storing(self):
        sched = self._sched()
        self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([1, 2, 5, 6]))
        self._wb_output(sched, _output(finished={"a"}))
        out = self._wb_output(sched, _output(new_blocks=[6]))
        self.assertEqual(out.finished_req_ids, set())
        self.assertNotIn("a", sched._req_status)
        self.assertEqual(sched._write_back.owners, {})
        sched.manager.on_request_finished.assert_called_once()
        self.assertEqual(sched._write_back.counters["dropped_requests"], 1)

    def test_prefix_hit_on_a_held_block_keeps_the_holder(self):
        # A new request takes block 6 as a cached prefix hit (`touch` keeps
        # its hash): the holder keeps it and later stores both chunks.
        sched = self._sched()
        keys = self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([1, 2, 5, 6], hashed=[5, 6]))
        self._wb_output(sched, _output(finished={"a"}))
        out = self._wb_output(sched, _output(new_blocks=[6]))
        self.assertEqual(out.finished_req_ids, set())
        self.assertEqual(sched._write_back.blocks["a"], {5, 6})
        self.assertEqual(sched._write_back.counters["dropped_requests"], 0)
        sched.manager.on_request_finished.assert_not_called()
        sched._write_back.block_pool.free_block_queue = _pool([5]).free_block_queue
        out = self._wb_output(sched, _output())
        self.assertEqual(out.finished_req_ids, {"a"})
        (job,) = sched._build_store_jobs(out).values()
        self.assertEqual(job.dst_spec.keys, keys)

    def test_prefix_hit_on_a_block_an_earlier_holder_shares_keeps_both(self):
        # "a" holds block 6 from an earlier step; "b" shares it and finishes
        # in the step a new request takes block 6 as a prefix hit (hash
        # kept). a's hash, recorded earlier, tells the hit: neither holder is
        # dropped.
        sched = self._sched()
        keys_a = self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([1, 2, 5, 6, 7], hashed=[5, 6, 7]))
        self._wb_output(sched, _output(finished={"a"}))
        self._finished(sched, "bb", [6, 7])
        self._wb_output(sched, _output(finished={"bb"}, new_blocks=[6]))
        wb = sched._write_back
        self.assertEqual(wb.counters["dropped_requests"], 0)
        self.assertEqual(wb.owners[6], {"a", "bb"})
        self.assertIn("a", sched._req_status)
        self.assertIn("bb", sched._req_status)
        wb.block_pool.free_block_queue = _pool([5]).free_block_queue
        out = self._wb_output(sched, _output())
        self.assertEqual(out.finished_req_ids, {"a"})
        (job,) = sched._build_store_jobs(out).values()
        self.assertEqual(job.dst_spec.keys, keys_a)

    def test_reallocated_held_block_with_a_hash_drops_the_request(self):
        # The pool hands block 6 out again (`get_new_blocks` resets its hash,
        # and `cache_blocks` may set a new one): the holder is dropped.
        for new_hash in (None, b"other"):
            sched = self._sched()
            self._finished(sched, "a", [5, 6])
            pool = _pool([1, 2, 5, 6], hashed=[5, 6])
            sched.bind_gpu_block_pool(pool)
            self._wb_output(sched, _output(finished={"a"}))
            pool.blocks[6].reset_hash()
            if new_hash is not None:
                pool.blocks[6].block_hash = new_hash
            self._wb_output(sched, _output(new_blocks=[6]))
            self.assertNotIn("a", sched._req_status)
            self.assertEqual(sched._write_back.owners, {})
            self.assertEqual(sched._write_back.registered_hashes, {})
            self.assertEqual(sched._write_back.counters["dropped_requests"], 1)

    def test_hit_in_the_holding_step_or_on_a_copy_destination_drops(self):
        # The hash recorded in the step the request is held was read after
        # that step's allocation, so a block leaving the free queue then
        # counts as reallocated; so does a KV block copy destination.
        sched = self._sched()
        self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([5, 6], hashed=[5, 6]))
        self._wb_output(sched, _output(finished={"a"}, new_blocks=[5]))
        self.assertNotIn("a", sched._req_status)
        sched = self._sched()
        self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([1, 2, 5, 6], hashed=[5, 6]))
        self._wb_output(sched, _output(finished={"a"}))
        out = _output()
        out.kv_cache_block_copies = [SimpleNamespace(src_block_id=9, dst_block_id=6)]
        self._wb_output(sched, out)
        self.assertNotIn("a", sched._req_status)

    def test_block_reused_in_the_finishing_step_drops_the_request(self):
        sched = self._sched()
        self._finished(sched, "a", [5, 6])
        sched.bind_gpu_block_pool(_pool([5, 6]))
        out = self._wb_output(sched, _output(finished={"a"}, new_blocks=[5]))
        self.assertEqual(out.finished_req_ids, set())
        self.assertNotIn("a", sched._req_status)
        self.assertEqual(sched._write_back.owners, {})

    def test_partial_tail_block_is_not_held(self):
        sched = self._sched()
        keys = self._finished(sched, "a", [5, 6])
        # A third, partial block (no key) is the first the pool reuses.
        sched._req_status["a"].group_states[0].block_ids.append(7)
        sched.bind_gpu_block_pool(_pool([7, 1, 2]))
        self._wb_output(sched, _output(finished={"a"}))
        self.assertEqual(sched._write_back.blocks["a"], {5, 6})
        out = self._wb_output(sched, _output(new_blocks=[7]))
        self.assertIn("a", sched._write_back.blocks)  # reusing 7 drops nothing
        sched.bind_gpu_block_pool(_pool([5, 6]))
        out = self._wb_output(sched, _output())
        (job,) = sched._build_store_jobs(out).values()
        self.assertEqual(job.dst_spec.keys, keys)

    def test_without_a_block_pool_stores_at_finish(self):
        sched = self._sched()
        keys = self._finished(sched, "a", [5, 6])
        out = self._wb_output(sched, _output(finished={"a"}))
        self.assertEqual(out.finished_req_ids, {"a"})
        (job,) = sched._build_store_jobs(out).values()
        self.assertEqual(job.dst_spec.keys, keys)

    def test_flush_is_bounded_per_step_and_shared_blocks_have_owners(self):
        sched = self._sched()
        self._finished(sched, "a", [5, 6])
        self._finished(sched, "bb", [5, 7])  # shares block 5
        sched.bind_gpu_block_pool(_pool([9, 9, 9]))
        self._wb_output(sched, _output(finished={"a", "bb"}))
        self.assertEqual(sched._write_back.owners[5], {"a", "bb"})
        sched.bind_gpu_block_pool(_pool([5, 7]))
        first = self._wb_output(sched, _output()).finished_req_ids
        second = self._wb_output(sched, _output()).finished_req_ids
        self.assertEqual(len(first), 1)
        self.assertEqual(first | second, {"a", "bb"})
        self.assertEqual(sched._write_back.owners, {})


def _real_wb(policy, num_blocks=3, staging_blocks=0):
    """The connector scheduler on the real upstream base (not patched), one
    request of `num_blocks` full blocks (5, 6, 7, ...) computed and finished,
    over a manager whose prepare_store and on_store_job_cancelled calls are
    recorded; `staging_blocks` staging rows if set."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    block = 16
    manager = make_manager(FakeKVCacheStore(), num_blocks=max(8, num_blocks))
    manager.prepare_store = MagicMock(wraps=manager.prepare_store)
    manager.on_store_job_cancelled = MagicMock(wraps=manager.on_store_job_cancelled)
    spec, vllm_config, kv_cache_config = base._make_scheduler_args(
        manager, block_size=block
    )
    spec.extra_config = {"store_policy": {"mode": "write_back", **policy}}
    spec.staging_blocks = staging_blocks
    spec.world_size = 2
    sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    req = base._make_hashed_request("a", num_blocks * block + 1, block)
    sched.on_new_request(req)
    sched.get_num_new_matched_tokens(req, 0)
    block_ids = list(range(5, 5 + num_blocks + 1))
    blocks = [KVCacheBlock(b) for b in block_ids]
    sched.update_state_after_alloc(req, KVCacheBlocks(blocks=(blocks,)), 0)
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [SimpleNamespace(req_id="a", block_ids=(block_ids,))]
    out.num_scheduled_tokens = {"a": num_blocks * block + 1}
    sched.build_connector_meta(out)
    req.num_computed_tokens = num_blocks * block + 1
    req.status = RequestStatus.FINISHED_STOPPED
    sched.request_finished(req)
    keys = [base.make_offload_key(req.block_hashes[i], 0) for i in range(num_blocks)]
    return sched, manager, keys


def _real_wb_tail(policy, *, aborted):
    """As `_real_wb`, but the third keyed block (7) is not storable at
    finish: either the request aborts mid-prefill after two blocks, or it
    decodes to exactly three blocks, whose last slot (the final sampled
    token) the prefix cache never commits."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    block = 16
    manager = make_manager(FakeKVCacheStore())
    manager.prepare_store = MagicMock(wraps=manager.prepare_store)
    spec, vllm_config, kv_cache_config = base._make_scheduler_args(
        manager, block_size=block
    )
    spec.extra_config = {"store_policy": {"mode": "write_back", **policy}}
    sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    prompt = 3 * block + 1 if aborted else 2 * block + 1
    req = base._make_hashed_request("a", prompt, block)
    sched.on_new_request(req)
    sched.get_num_new_matched_tokens(req, 0)
    blocks = [KVCacheBlock(b) for b in (5, 6, 7, 8)]
    sched.update_state_after_alloc(req, KVCacheBlocks(blocks=(blocks,)), 0)
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [SimpleNamespace(req_id="a", block_ids=([5, 6, 7, 8],))]
    out.num_scheduled_tokens = {"a": prompt}
    sched.build_connector_meta(out)
    if aborted:
        req.num_computed_tokens = 2 * block
        req.status = RequestStatus.FINISHED_ABORTED
    else:
        # Decode to exactly three blocks; the last token is sampled, not
        # computed.
        req.append_output_token_ids(list(range(1000, 1000 + block - 1)))
        req.num_computed_tokens = 3 * block - 1
        step = SchedulerOutput.make_empty()
        step.scheduled_cached_reqs.req_ids = ["a"]
        step.scheduled_cached_reqs.new_block_ids = [None]
        step.num_scheduled_tokens = {"a": 1}
        sched.build_connector_meta(step)
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    sched.request_finished(req)
    group = sched._req_status["a"].group_states[0]
    assert len(group.offload_keys) == 3, len(group.offload_keys)
    keys = [base.make_offload_key(req.block_hashes[i], 0) for i in range(2)]
    return sched, manager, keys


def _finished_step(finished=()):
    from vllm.v1.core.sched.output import SchedulerOutput

    out = SchedulerOutput.make_empty()
    out.finished_req_ids = set(finished)
    return out


class TestWriteBackOnTheRealBase(unittest.TestCase):
    """Write-back through the connector's build_connector_meta on the pinned
    upstream base: which keys reach prepare_store, and when."""

    def test_request_granularity(self):
        sched, manager, keys = _real_wb({"window_blocks": 2})
        # Computing the request stored nothing (no write-through).
        manager.prepare_store.assert_not_called()
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6, 7]))
        sched.build_connector_meta(_finished_step({"a"}))
        manager.prepare_store.assert_not_called()
        sched.bind_gpu_block_pool(_pool([5, 6, 7, 1]))
        meta = sched.build_connector_meta(_finished_step())
        (call,) = manager.prepare_store.call_args_list
        self.assertEqual(list(call.args[0]), keys)
        (parked,) = sched._fence_pending.values()
        self.assertEqual(parked.device_block_ids, [5, 6, 7])
        self.assertEqual(set(meta.fence_job_ids), set(sched._fence_pending))

    def test_block_granularity(self):
        sched, manager, keys = _real_wb({"window_blocks": 2, "granularity": "block"})
        # Computing the request stored nothing (no write-through).
        manager.prepare_store.assert_not_called()
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6, 7]))
        sched.build_connector_meta(_finished_step({"a"}))
        manager.prepare_store.assert_not_called()
        # Step 1: only non-initial block 6 is within the window; block 5 and 7
        # stay held, and req_status keeps the in-flight partial store job.
        sched.bind_gpu_block_pool(_pool([1, 6, 2, 5, 7]))
        sched.build_connector_meta(_finished_step())
        self.assertEqual(manager.prepare_store.call_count, 1)
        (parked1,) = sched._fence_pending.values()
        self.assertEqual(parked1.keys, keys[1:2])
        self.assertEqual(parked1.device_block_ids, [6])
        self.assertEqual(sched._write_back.blocks["a"], {5, 7})
        self.assertTrue(sched._req_status["a"].transfer_jobs)
        # Step 2: remaining blocks 5 and 7 enter the window while the first
        # partial store is still in flight. _finish releases the holder from
        # write-back, but must keep _req_status["a"] until transfer_jobs drain.
        sched.bind_gpu_block_pool(_pool([5, 7, 1, 2]))
        sched.build_connector_meta(_finished_step())
        self.assertEqual(manager.prepare_store.call_count, 2)
        self.assertNotIn("a", sched._write_back.blocks)
        self.assertEqual(sched._write_back.counters["released_requests"], 1)
        self.assertIn("a", sched._req_status)
        self.assertEqual(len(sched._req_status["a"].transfer_jobs), 2)
        all_stored_keys = [k for p in sched._fence_pending.values() for k in p.keys]
        all_stored_blocks = [
            b for p in sched._fence_pending.values() for b in p.device_block_ids
        ]
        self.assertEqual(set(all_stored_keys), set(keys))
        self.assertEqual(set(all_stored_blocks), {5, 6, 7})

    def test_hold_all_chunks_on_the_real_base(self):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.core.sched.output import SchedulerOutput
        from vllm.v1.request import RequestStatus

        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        block = 16
        store = FakeKVCacheStore()
        manager = make_manager(store)
        req = base._make_hashed_request("a", 3 * block + 1, block)
        keys = [base.make_offload_key(req.block_hashes[i], 0) for i in range(3)]
        # Pre-populate chunk 1 in host DRAM so chunk 0 is an HBM hit and
        # chunk 1 is loaded from host, pushing next_stored_chunk_idx to 2.
        prep = manager.prepare_store([keys[1]], SimpleNamespace(req_id="seed"))
        self.assertEqual(list(prep.keys_to_store), [keys[1]])
        manager.submit_store_job(99, [keys[1]], [10])
        store.complete_save(list(store.entries))
        manager.poll_finished_jobs()
        manager.prepare_store = MagicMock(wraps=manager.prepare_store)
        spec, vllm_config, kv_cache_config = base._make_scheduler_args(
            manager, block_size=block
        )
        spec.extra_config = {
            "store_policy": {
                "mode": "write_back",
                "window_blocks": 2,
                "granularity": "block",
                "hold_all_chunks": True,
            }
        }
        sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
        sched.on_new_request(req)
        num_ext, is_async = sched.get_num_new_matched_tokens(req, block)
        self.assertEqual(num_ext, block)
        self.assertTrue(is_async)
        blocks = [KVCacheBlock(b) for b in (5, 6, 7, 8)]
        sched.update_state_after_alloc(req, KVCacheBlocks(blocks=(blocks,)), num_ext)
        # Step 1: host load for chunk 1 completes and echoes back.
        sched.build_connector_meta(SchedulerOutput.make_empty())
        store.complete_load(list(store._loading))
        load_meta = sched.build_connector_meta(SchedulerOutput.make_empty())
        self.assertEqual(set(load_meta.finished_load_jobs.values()), {"a"})
        from vllm.v1.outputs import KVConnectorOutput

        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingWorkerMetadata,
        )

        sched.update_connector_output(
            KVConnectorOutput(
                finished_recving={"a"},
                kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                    completed_jobs={
                        jid: sched.config.num_workers
                        for jid in load_meta.finished_load_jobs
                    }
                ),
            )
        )
        self.assertFalse(sched._req_status["a"].transfer_jobs)
        # Step 2: compute chunk 2 and finish the request.
        out = SchedulerOutput.make_empty()
        out.scheduled_new_reqs = [
            SimpleNamespace(req_id="a", block_ids=([5, 6, 7, 8],))
        ]
        out.num_scheduled_tokens = {"a": block + 1}
        sched.build_connector_meta(out)
        req.num_computed_tokens = 3 * block + 1
        req.status = RequestStatus.FINISHED_STOPPED
        sched.request_finished(req)
        group = sched._req_status["a"].group_states[0]
        self.assertGreaterEqual(group.next_stored_chunk_idx, 2)
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6, 7]))
        sched.build_connector_meta(_finished_step({"a"}))
        self.assertIn(5, sched._write_back.blocks["a"])
        # Chunk 0 (block 5, below next_stored_chunk_idx) reaches the window.
        sched.bind_gpu_block_pool(_pool([5, 1, 2, 6, 7]))
        sched.build_connector_meta(_finished_step())
        self.assertEqual(manager.prepare_store.call_count, 1)
        (parked,) = sched._fence_pending.values()
        self.assertEqual(parked.keys, [keys[0]])
        self.assertEqual(parked.device_block_ids, [5])

    def _check_uncommitted_tail_is_not_held(self, aborted, **policy):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        sched, manager, keys = _real_wb_tail(
            {"window_blocks": 2, **policy}, aborted=aborted
        )
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6, 7]))
        sched.build_connector_meta(_finished_step({"a"}))
        # Block 7 has no committed hash: only the storable blocks are held.
        self.assertEqual(sched._write_back.blocks["a"], {5, 6})
        # The pool reuses block 7 first: the holder is kept, not dropped.
        other = base._make_hashed_request("b", 16 + 1, 16, first_token=500)
        sched.update_state_after_alloc(
            other, KVCacheBlocks(blocks=([KVCacheBlock(7), KVCacheBlock(9)],)), 0
        )
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6]))
        sched.build_connector_meta(_finished_step())
        self.assertIn("a", sched._write_back.blocks)
        counters = sched._write_back.counters
        self.assertEqual(counters["dropped_requests"], 0)
        # Block granularity: no late store or stored chunk is counted for the
        # tail, which the base never stores.
        self.assertEqual(counters["late_store_requests"], 0)
        self.assertEqual(counters["stored_chunks"], 0)
        manager.prepare_store.assert_not_called()
        # Its storable blocks reach the window: both chunks are stored.
        sched.bind_gpu_block_pool(_pool([5, 6, 1]))
        sched.build_connector_meta(_finished_step())
        (call,) = manager.prepare_store.call_args_list
        self.assertEqual(list(call.args[0]), keys)

    def test_request_granularity_block_boundary_finish(self):
        self._check_uncommitted_tail_is_not_held(aborted=False)

    def test_request_granularity_abort_mid_prefill(self):
        self._check_uncommitted_tail_is_not_held(aborted=True)

    _BLOCK_LATE_HOLD_ALL = {
        "granularity": "block",
        "late_store": True,
        "hold_all_chunks": True,
    }

    def test_block_granularity_block_boundary_finish(self):
        self._check_uncommitted_tail_is_not_held(
            aborted=False, **self._BLOCK_LATE_HOLD_ALL
        )

    def test_block_granularity_abort_mid_prefill(self):
        self._check_uncommitted_tail_is_not_held(
            aborted=True, **self._BLOCK_LATE_HOLD_ALL
        )

    def test_late_store_under_staging_keeps_the_holders_window_blocks(self):
        # Served policy with 64 staging rows. Holder "a" has 101 keyed blocks
        # (5..105); in one step block 5 is reallocated (a late store) and the
        # other 100 are in the window. The urgent job must carry block 5
        # only: with the window chunks it needs 101 rows, does not fit the 64
        # free ones and is cancelled whole, dropping 100 chunks nothing reused.
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        n = 101
        policy = {**self._BLOCK_LATE_HOLD_ALL, "window_blocks": n - 1}
        sched, manager, keys = _real_wb(policy, num_blocks=n, staging_blocks=64)
        held = list(range(5, 5 + n))
        elsewhere = list(range(120, 120 + n))
        sched.bind_gpu_block_pool(_pool(elsewhere + held, hashed=held, num_blocks=256))
        sched.build_connector_meta(_finished_step({"a"}))
        self.assertEqual(sched._write_back.blocks["a"], set(held))
        # Block 5 goes to another request (its hash is reset); 6..105 lead
        # the free queue.
        other = base._make_hashed_request("b", 16 + 1, 16, first_token=50_000)
        sched.update_state_after_alloc(
            other, KVCacheBlocks(blocks=([KVCacheBlock(5), KVCacheBlock(110)],)), 0
        )
        sched.bind_gpu_block_pool(
            _pool(held[1:] + elsewhere, hashed=held[1:], num_blocks=256)
        )
        meta = sched.build_connector_meta(_finished_step())
        ((urgent_blocks, rows),) = meta.staging_urgent_packs.values()
        self.assertEqual((urgent_blocks, len(rows)), ([5], 1))
        manager.on_store_job_cancelled.assert_not_called()
        self.assertEqual(sched._write_back.blocks["a"], set(held[1:]))
        # The next step stores the window chunks through the fenced path.
        sched.build_connector_meta(_finished_step())
        manager.on_store_job_cancelled.assert_not_called()
        self.assertNotIn("a", sched._write_back.blocks)
        # The urgent part and the queued window parts hold every chunk.
        staged = [k for p in sched._staged._parts.values() for k in p.keys]
        self.assertEqual(sorted(staged), sorted(keys))

    def test_block_taken_by_a_request_waiting_for_its_load_drops_the_holder(self):
        # A request parked in WAITING_FOR_REMOTE_KVS is not in the scheduler
        # output, but update_state_after_alloc saw its blocks: a held block
        # among them is reused, so the holder is dropped, not stored later
        # under its old key.
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        sched, manager, keys = _real_wb({"window_blocks": 2})
        sched.bind_gpu_block_pool(_pool([1, 2, 3, 5, 6, 7]))
        sched.build_connector_meta(_finished_step({"a"}))
        self.assertIn("a", sched._write_back.blocks)
        waiting = base._make_hashed_request("b", 2 * 16 + 1, 16, first_token=500)
        blocks = [KVCacheBlock(b) for b in (6, 9, 10)]
        sched.update_state_after_alloc(waiting, KVCacheBlocks(blocks=(blocks,)), 0)
        sched.build_connector_meta(_finished_step())
        self.assertNotIn("a", sched._write_back.blocks)
        self.assertNotIn("a", sched._req_status)
        self.assertEqual(sched._write_back.counters["dropped_requests"], 1)
        # Its blocks reach the window later: nothing is stored.
        sched.bind_gpu_block_pool(_pool([5, 6, 7, 1]))
        sched.build_connector_meta(_finished_step())
        manager.prepare_store.assert_not_called()

    def test_rejects_offloaded_sliding_window_or_mamba_groups(self):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

        spec, vllm_config, kv_cache_config = base._make_scheduler_args(
            make_manager(FakeKVCacheStore()), hybrid=True
        )
        spec.extra_config = {"store_policy": "write_back"}
        with self.assertRaisesRegex(NotImplementedError, "sliding-window or Mamba"):
            TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
        spec.extra_config = {}
        TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)


def test_urgent_packs_alone_free_their_index_uploads_after_the_fence():
    # A step whose only packs are late stores (start_load_kv) takes the
    # staging index uploads and frees them once the fence retires.
    from unittest.mock import patch

    import torch

    from vllm_torchtpu.offload import raiden_connector as rc

    c = object.__new__(rc.TPURaidenOffloadingConnector)
    c.connector_worker = MagicMock()
    c._staging = MagicMock()
    c._staging.take_host_indices.return_value = ["urgent-indices"]
    c._pool_sync_tensors = [torch.zeros(1)]
    c._pending_fences = []
    c._fenced_jobs = {}
    c._completed_jobs = {}
    c._pending_unpacks = []
    c._unpacked_jobs = {}
    c._staging_host_indices = []
    c._connector_metadata = rc.RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        jobs_to_flush=set(),
        fence_job_ids={11},
        staging_urgent_packs={11: ([6], [0])},
    )
    retired = []
    with (
        patch.object(rc, "_enqueue_pool_writes"),
        patch.object(rc, "record_fence_event", return_value="event"),
        patch.object(rc, "_event_is_retired", side_effect=lambda e: bool(retired)),
    ):
        c.get_transfer_results(set())
        c._staging.pack.assert_not_called()  # packed in start_load_kv
        assert c._staging_host_indices == [(["urgent-indices"], "event")]
        retired.append(True)
        c._connector_metadata = rc.RaidenOffloadingConnectorMetadata(
            load_jobs={}, store_jobs={}, jobs_to_flush=set()
        )
        c.get_transfer_results(set())
    assert c._staging_host_indices == []
    assert c._fenced_jobs == {11: 1}
