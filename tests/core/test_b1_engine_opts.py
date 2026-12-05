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
"""CPU unit tests for high-concurrency engine-core optimizations."""

from __future__ import annotations

import array
import collections
import contextlib
import inspect
import pickle
import queue
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.device_communicators import shm_broadcast
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core import (
    admit_off,
    defer_fin,
    fanin_late,
    newreq_blkarr,
    preproc_in_wait,
    spin_wait,
)
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    MultiGroupBlockTable,
    SlotMappingMode,
)
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


class TestAdmitOff:
    def test_vllm_scheduler_fingerprints_match(self):
        assert admit_off.check_fingerprints() == []

    def test_starts_remote_load_and_pull_add_preserves_order(self):
        req = SimpleNamespace(
            num_computed_tokens=0,
            skip_reading_prefix_cache=False,
            skip_reading_external_kv=False,
            kv_transfer_params={"do_remote_prefill": True},
        )
        assert admit_off.starts_remote_load(req) is True
        req.kv_transfer_params["_remote_kv_processed"] = True
        assert admit_off.starts_remote_load(req) is False

        q: queue.Queue = queue.Queue()
        q.put((EngineCoreRequestType.ADD, "r1"))
        q.put((EngineCoreRequestType.ABORT, ["r1"]))
        q.put((EngineCoreRequestType.ADD, "r2"))
        assert admit_off.pull_add(q) == (EngineCoreRequestType.ADD, "r1")
        # Never pulls ADD past ABORT.
        assert admit_off.pull_add(q) is None
        assert q.get_nowait() == (EngineCoreRequestType.ABORT, ["r1"])
        assert admit_off.pull_add(q) == (EngineCoreRequestType.ADD, "r2")

    def test_admit_one_commit_and_backout_and_abort_hold(self):
        class _FakeQueue:
            def __init__(self, items):
                self.items = collections.deque(items)

            def peek_request(self):
                return self.items[0]

            def pop_request(self):
                return self.items.popleft()

            def add_request(self, r):
                self.items.append(r)

            def __bool__(self):
                return bool(self.items)

        class _FakeKVM:
            def __init__(self, allow_alloc=True):
                self.allow_alloc = allow_alloc
                self.block_pool = SimpleNamespace(__dict__={})
                self.recorded = []

            def allocate_slots(self, *args, **kwargs):
                return ["blk"] if self.allow_alloc else None

            def get_blocks(self, req_id):
                return ["blk"]

            def record_prefix_cache_stats(self, req, n):
                self.recorded.append((req.request_id, n))

        class _FakeConnector:
            def __init__(self, ext_tokens, load_async):
                self.ext_tokens = ext_tokens
                self.load_async = load_async
                self.updated = []

            def get_num_new_matched_tokens(self, req, local_tokens):
                return self.ext_tokens, self.load_async

            def get_loaded_kv_cache_group_ids(self, req):
                return (0,)

            def update_state_after_alloc(self, req, blocks, ext_tokens):
                self.updated.append((req.request_id, ext_tokens))

            def get_external_cache_hit_sources(self, req, hits):
                return None

        class _FakeReq:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        req = _FakeReq(
            request_id="req-1",
            num_tokens=128,
            num_prompt_tokens=128,
            num_computed_tokens=0,
            num_preemptions=0,
            shared_prefix_boundary=0,
            skip_reading_external_kv=False,
            prefill_stats=None,
            status=RequestStatus.WAITING,
        )
        waiting = _FakeQueue([req])
        kv_holding = _FakeQueue([])
        parked = []
        stages = []
        sched = SimpleNamespace(
            waiting=waiting,
            kv_holding_waiting=kv_holding,
            deferred_waiting=set(),
            running=[],
            block_size=16,
            _spec_decode_step_blocks=2,
            _inflight_prefill_reserved_blocks=lambda: 0,
            scheduler_reserve_full_isl=False,
            kv_cache_manager=_FakeKVM(allow_alloc=False),
            connector=_FakeConnector(ext_tokens=112, load_async=True),
            connector_prefix_cache_stats=None,
            _get_local_prefix_cache_hit=lambda r, m=None: ([], 16, 16, False),
            _reserve_parked=parked.append,
            _set_kv_fetch_stage=lambda r, s: stages.append((r.request_id, s)),
        )
        # Allocation failure backs out without mutating request or queues.
        assert admit_off.admit_one(sched, req, waiting) is False
        assert req.shared_prefix_boundary == 0
        assert req.status == RequestStatus.WAITING
        assert len(waiting.items) == 1

        # Allocation success commits and moves request to kv_holding_waiting.
        sched.kv_cache_manager.allow_alloc = True
        assert admit_off.admit_one(sched, req, waiting) is True
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 128
        assert list(waiting.items) == []
        assert list(kv_holding.items) == [req]
        assert sched.connector.updated == [("req-1", 112)]
        assert parked == [req]
        assert len(stages) == 1

        # Held abort for PENDING request is deferred and reissued after schedule().
        admit_off.PENDING.clear()
        admit_off.HELD.clear()
        admit_off.PENDING["req-1"] = 1
        finished_calls = []

        class _Sched:
            def finish_requests(self, ids, status):
                finished_calls.append((list(ids), status))
                return []

            def schedule(self):
                return "out"

        _Sched.finish_requests = admit_off.make_finish_requests(_Sched.finish_requests)
        _Sched.schedule = admit_off.make_schedule(_Sched.schedule)
        s = _Sched()
        s.finish_requests(["req-1", "req-2"], RequestStatus.FINISHED_ABORTED)
        assert finished_calls == [(["req-2"], RequestStatus.FINISHED_ABORTED)]
        assert s.schedule() == "out"
        assert finished_calls == [
            (["req-2"], RequestStatus.FINISHED_ABORTED),
            (["req-1"], RequestStatus.FINISHED_ABORTED),
        ]
        admit_off.PENDING.clear()
        admit_off.HELD.clear()


class TestDeferFin:
    def test_defer_in_update_and_drain_in_wait_idle_and_stale(self):
        defer_fin.PENDING.clear()
        defer_fin._state["in_update"] = 0
        defer_fin._state["seq"] = 0
        freed = []

        class _FakeSched:
            def __init__(self):
                self.requests = {}

            def _free_request_blocks(self, req):
                freed.append(req.request_id)

            def update_from_output(self, req):
                self._free_request_blocks(req)

            def schedule(self):
                return None

        defer_fin._ORIG["free"] = _FakeSched._free_request_blocks
        _FakeSched._free_request_blocks = defer_fin.make_free_request_blocks(
            _FakeSched._free_request_blocks
        )
        _FakeSched.update_from_output = defer_fin.make_update_from_output(
            _FakeSched.update_from_output
        )
        _FakeSched.schedule = defer_fin.make_schedule(_FakeSched.schedule)

        sched = _FakeSched()
        # Outside update_from_output: freed immediately.
        sched._free_request_blocks(SimpleNamespace(request_id="abort-1"))
        assert freed == ["abort-1"]

        # Inside update_from_output: deferred to PENDING.
        sched.update_from_output(SimpleNamespace(request_id="fin-1"))
        sched.update_from_output(SimpleNamespace(request_id="fin-2"))
        assert freed == ["abort-1"]
        assert len(defer_fin.PENDING) == 2

        # SpinCondition wait exceeding OPEN_AFTER_NS drains one entry.
        cond = SimpleNamespace()
        defer_fin.note_wait(cond)
        setattr(
            cond,
            defer_fin._WAIT_START,
            time.monotonic_ns() - defer_fin.OPEN_AFTER_NS - 10_000,
        )
        defer_fin.note_wait(cond)
        assert freed == ["abort-1", "fin-1"]
        assert len(defer_fin.PENDING) == 1

        # Re-added request id is flushed immediately on schedule().
        sched.requests["fin-2"] = object()
        sched.schedule()
        assert freed == ["abort-1", "fin-1", "fin-2"]
        assert len(defer_fin.PENDING) == 0

        # Empty input-queue blocking get() flushes remaining entries.
        sched.update_from_output(SimpleNamespace(request_id="fin-3"))
        q: queue.Queue = queue.Queue()
        defer_fin.wrap_input_queue(q)
        with pytest.raises(queue.Empty):
            q.get(block=True, timeout=0.001)
        assert freed == ["abort-1", "fin-1", "fin-2", "fin-3"]
        defer_fin.PENDING.clear()


class TestFaninLate:
    def test_vllm_collective_rpc_sha256_matches(self):
        assert (
            fanin_late.source_sha256(MultiprocExecutor.collective_rpc)
            == fanin_late.SOURCE_SHA256
        )

    def test_late_reads_drain_in_fifo_order_and_carry_to_aggregator(self):
        class _FakeMQ:
            def __init__(self, items):
                self.items = collections.deque(items)
                self.reads = 0

            def dequeue(self, timeout=None):
                self.reads += 1
                return self.items.popleft()

            def readable(self):
                return bool(self.items)

            def spin_until_readable(self, pending, deadline):
                return None

        class _FakeBroadcast:
            def __init__(self):
                self.sent = []

            def enqueue(self, item):
                self.sent.append(item)

        class _FakeAgg:
            def __init__(self):
                self.calls = []

            def aggregate(self, outputs, output_rank=0):
                self.calls.append((list(outputs), output_rank))
                return outputs[output_rank]

        ok = WorkerProc.ResponseStatus.SUCCESS
        mq0 = _FakeMQ([(ok, "r0-step1"), (ok, "r0-step2")])
        mq1 = _FakeMQ([(ok, "r1-step1"), (ok, "r1-step2")])
        ex = SimpleNamespace(
            rpc_broadcast_mq=_FakeBroadcast(),
            response_mqs=[mq0, mq1],
            futures_queue=collections.deque(),
            is_failed=False,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    pipeline_parallel_size=1, enable_fault_tolerance=False
                )
            ),
        )
        agg = _FakeAgg()
        rpc = fanin_late.make_collective_rpc()

        # Step 1: only rank 0 is read; rank 1 stays queued for late drain.
        out1 = rpc(
            ex,
            "execute_model",
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert out1 == "r0-step1"
        assert mq0.reads == 1
        assert mq1.reads == 0
        assert agg.calls[-1] == (["r0-step1"], 0)

        # Step 2: drains rank 1's step 1 reply and carries it into step 2's aggregate.
        out2 = rpc(
            ex,
            "sample_tokens",
            unique_reply_rank=0,
            kv_output_aggregator=agg,
        )
        assert out2 == "r0-step2"
        assert mq0.reads == 2
        assert mq1.reads == 1
        assert agg.calls[-1] == (["r0-step2", "r1-step1"], 0)

        # Follow-up non-step RPC drains remaining pending rank-1 reply cleanly.
        mq0.items.append((ok, "r0-sync"))
        mq1.items.append((ok, "r1-sync"))
        res = rpc(ex, "ping", unique_reply_rank=0)
        assert res == "r0-sync"
        assert mq1.reads == 2


class TestPreprocInWait:
    def test_sliced_hashes_match_single_shot_and_restore_hasher(self, monkeypatch):
        monkeypatch.setenv("VLLM_TPU_PREPROC_IN_WAIT", "5")
        preproc_in_wait.WINDOW.set()

        def fake_hasher(req):
            # Emulates incremental block hashing every 64 tokens.
            start_blk = len(req.block_hashes)
            end_blk = req.num_tokens // 64
            return [f"h{i}" for i in range(start_blk, end_blk)]

        req = SimpleNamespace(num_tokens=5000, block_hashes=[])
        expected = fake_hasher(req)

        gate = preproc_in_wait.Gate(budget_ns=5_000_000)
        got = preproc_in_wait.sliced_hashes(fake_hasher, req, gate)
        assert got == expected

        # Verify worker-thread wrapper gates and restores _block_hasher.
        class _Engine:
            def __init__(self):
                self.request_block_hasher = fake_hasher

            def preprocess_add_request(self, raw):
                r = SimpleNamespace(
                    num_tokens=raw,
                    block_hashes=[],
                    _block_hasher=self.request_block_hasher,
                )
                r.block_hashes.extend(self.request_block_hasher(r))
                return r, 7

        wrapped = preproc_in_wait.make_preprocess(_Engine.preprocess_add_request)
        eng = _Engine()
        result = {}

        def _worker():
            result["out"] = wrapped(eng, 5000)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5.0)
        built_req, wave = result["out"]
        assert wave == 7
        assert built_req.block_hashes == expected
        assert built_req._block_hasher is fake_hasher


class TestSpinWait:
    """The step-output spin yields through SpinCondition.wait, so in-wait hooks run."""

    @staticmethod
    def _reader(written_after_waits: int):
        """A local reader whose reply lands after ``written_after_waits`` waits."""
        metadata = [0, 0]
        waits: list[int | None] = []

        class _Cond:
            def wait(self, timeout_ms=None):
                waits.append(timeout_ms)
                if len(waits) >= written_after_waits:
                    metadata[0] = 1

        @contextlib.contextmanager
        def get_metadata(idx):
            assert idx == 3
            yield metadata

        reader = SimpleNamespace(
            _is_remote_reader=False,
            _spin_condition=_Cond(),
            local_reader_rank=0,
            current_idx=3,
            buffer=SimpleNamespace(get_metadata=get_metadata),
        )
        return reader, waits

    @staticmethod
    def _spin(orig=None):
        return spin_wait.make_spin_until_readable(orig, memory_fence=lambda: None)

    def test_vllm_spin_until_readable_sha256_matches(self):
        stock = inspect.unwrap(shm_broadcast.MessageQueue.spin_until_readable)
        assert spin_wait.source_sha256(stock) == spin_wait.SOURCE_SHA256

    def test_spin_waits_through_condition_until_reply_is_written(self):
        reader, waits = self._reader(written_after_waits=3)
        self._spin()(reader, [], time.monotonic() + 10)
        assert waits == [spin_wait.IDLE_WAIT_MS] * 3

    def test_spin_returns_without_waiting_on_input_or_deadline(self):
        reader, waits = self._reader(written_after_waits=1)
        self._spin()(reader, ["input"], time.monotonic() + 10)
        self._spin()(reader, [], time.monotonic() - 1)
        assert waits == []

    def test_remote_reader_keeps_vllm_spin(self):
        calls = []
        reader, waits = self._reader(written_after_waits=1)
        reader._is_remote_reader = True
        self._spin(orig=lambda *args: calls.append(args))(reader, [], 1.0)
        assert calls == [(reader, [], 1.0)]
        assert waits == []

    def test_patch_installs_only_over_a_wrapped_wait(self, monkeypatch):
        queue_cls, cond_cls = shm_broadcast.MessageQueue, shm_broadcast.SpinCondition
        stock_spin = inspect.unwrap(queue_cls.spin_until_readable)
        stock_wait = inspect.unwrap(cond_cls.wait)
        monkeypatch.setattr(queue_cls, "spin_until_readable", stock_spin)
        monkeypatch.setattr(cond_cls, "wait", stock_wait)

        spin_wait.patch_spin_until_readable()
        assert queue_cls.spin_until_readable is stock_spin

        def wait(self, timeout_ms=None):
            return stock_wait(self, timeout_ms)

        wait.__dict__["__wrapped__"] = stock_wait
        monkeypatch.setattr(cond_cls, "wait", wait)
        spin_wait.patch_spin_until_readable()
        patched = queue_cls.spin_until_readable
        assert getattr(patched, spin_wait._PATCH_FLAG, False)
        assert inspect.unwrap(patched) is stock_spin
        spin_wait.patch_spin_until_readable()
        assert queue_cls.spin_until_readable is patched


class TestNewreqBlkarr:
    def test_vllm_and_worker_sha256_match(self):
        from_req = NewRequestData.__dict__["from_request"].__func__
        assert (
            newreq_blkarr.source_sha256(from_req) == newreq_blkarr.FROM_REQUEST_SHA256
        )
        assert (
            newreq_blkarr.source_sha256(InputBatch.add_request)
            == newreq_blkarr.ADD_REQUEST_SHA256
        )
        assert (
            newreq_blkarr.source_sha256(
                BlockTable.append_row,
                BlockTable.add_row,
                MultiGroupBlockTable.append_row,
                MultiGroupBlockTable.add_row,
                GPUModelRunner._update_states,
            )
            == newreq_blkarr.WORKER_DEPS_SHA256
        )

    def test_packed_block_ids_roundtrip_fallback_and_block_table_compat(self):
        groups = ([1, 2, 3], [], [10, 20])
        packed = newreq_blkarr.PackedBlockIds(groups)
        # Engine-side sees the original lists live.
        groups[0].append(4)
        assert packed[0] == [1, 2, 3, 4]

        unpacked = pickle.loads(pickle.dumps(packed))
        assert isinstance(unpacked, tuple)
        assert all(isinstance(g, array.array) and g.typecode == "i" for g in unpacked)
        assert [list(g) for g in unpacked] == [[1, 2, 3, 4], [], [10, 20]]

        # Worker-side BlockTable and extend work seamlessly on unpacked arrays.
        bt = BlockTable(
            block_size=16,
            max_num_reqs=4,
            max_num_blocks_per_req=8,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            cp_kv_cache_interleave_size=1,
            slot_mapping_mode=SlotMappingMode.NONE,
        )
        bt.add_row(unpacked[0], 0)
        assert bt.get_numpy_array()[0, :4].tolist() == [1, 2, 3, 4]
        unpacked[0].extend([99])
        assert list(unpacked[0]) == [1, 2, 3, 4, 99]

        # Overflow falls back cleanly to plain tuple of lists.
        overflow = newreq_blkarr.PackedBlockIds(([1 << 40],))
        rt = pickle.loads(pickle.dumps(overflow))
        assert type(rt) is tuple and type(rt[0]) is list
        assert rt == ([1 << 40],)
