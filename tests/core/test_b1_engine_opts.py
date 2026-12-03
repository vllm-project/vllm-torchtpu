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

import collections
import queue
import threading
import time
from types import SimpleNamespace

import pytest
from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc

from vllm_torchtpu.core import (
    defer_fin,
    fanin_late,
    preproc_in_wait,
)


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
