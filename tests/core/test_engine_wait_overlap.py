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
import contextlib
import inspect
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.distributed.device_communicators import shm_broadcast
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.executor.multiproc_executor import (
    FutureWrapper,
    MultiprocExecutor,
    WorkerProc,
)
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.core import (
    admit_off,
    defer_fin,
    fanin_late,
    preproc_in_wait,
    spin_wait,
)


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

    @pytest.mark.parametrize(
        ("local_tokens", "ext_tokens", "expect_commit", "expect_truncated"),
        [
            (20, 44, True, True),
            (20, 4, False, False),
        ],
    )
    def test_admit_one_partial_tail_branches(
        self, local_tokens, ext_tokens, expect_commit, expect_truncated
    ):
        class _FakeQueue:
            def __init__(self, items):
                self.items = collections.deque(items)

            def pop_request(self):
                return self.items.popleft()

            def add_request(self, r):
                self.items.append(r)

        alloc_calls = []
        trunc_calls = []

        class _FakeKVM:
            def __init__(self):
                self.block_pool = SimpleNamespace(__dict__={})

            def truncate_computed_blocks(self, blocks, aligned):
                trunc_calls.append((list(blocks), aligned))
                return blocks[:1]

            def allocate_slots(self, *args, **kwargs):
                alloc_calls.append((args, kwargs))
                return ["blk"]

            def get_blocks(self, req_id):
                return ["blk"]

            def record_prefix_cache_stats(self, req, n):
                return None

        class _FakeConnector:
            def get_num_new_matched_tokens(self, req, local):
                assert local == 16
                return ext_tokens, True

            def get_loaded_kv_cache_group_ids(self, req):
                return (0,)

            def update_state_after_alloc(self, req, blocks, ext):
                return None

            def get_external_cache_hit_sources(self, req, hits):
                return None

        class _FakeReq:
            def __init__(self, **kw: Any) -> None:
                self.__dict__.update(kw)

        req: Any = _FakeReq(
            request_id="pt-1",
            num_tokens=64,
            num_prompt_tokens=64,
            num_computed_tokens=0,
            num_preemptions=0,
            shared_prefix_boundary=0,
            skip_reading_external_kv=False,
            prefill_stats=None,
            status=RequestStatus.WAITING,
        )
        waiting = _FakeQueue([req])
        sched = SimpleNamespace(
            waiting=waiting,
            kv_holding_waiting=_FakeQueue([]),
            deferred_waiting=set(),
            running=[],
            block_size=16,
            _spec_decode_step_blocks=2,
            _inflight_prefill_reserved_blocks=lambda: 1,
            scheduler_reserve_full_isl=True,
            kv_cache_manager=_FakeKVM(),
            connector=_FakeConnector(),
            connector_prefix_cache_stats=None,
            _get_local_prefix_cache_hit=lambda r, m=None: (
                ["b0", "b1"],
                local_tokens,
                local_tokens,
                False,
            ),
            _reserve_parked=lambda r: None,
            _set_kv_fetch_stage=lambda r, s: None,
        )
        ok = admit_off.admit_one(sched, req, waiting)
        assert ok is expect_commit
        assert bool(trunc_calls) is expect_truncated
        if expect_commit:
            _, kw = alloc_calls[0]
            assert kw["num_new_computed_tokens"] == 16
            assert kw["num_external_computed_tokens"] == ext_tokens
            assert kw["delay_cache_blocks"] is True
            assert kw["reserved_blocks"] == 3
            assert kw["full_sequence_must_fit"] is True
        else:
            assert not alloc_calls
            assert req.shared_prefix_boundary == 0

    @pytest.mark.parametrize(
        ("override", "expected"),
        [
            ({}, None),
            ({"req_status": RequestStatus.RUNNING}, "status"),
            ({"num_computed_tokens": 1}, "not_fresh"),
            ({"resumable": True}, "kind"),
            ({"skip_reading_external_kv": True}, "stale_or_skip"),
            ({"kv_transfer_params": None}, "no_remote_load"),
            ({"pending": True}, "pending"),
            ({"holds_blocks": True}, "holds_blocks"),
            ({"pause_state": PauseState.PAUSED_ALL}, "paused"),
            ({"admits_inflight": False}, "inflight_load_cap"),
            ({"running_len": 4}, "no_slot"),
            ({"max_num_scheduled_tokens": 1, "running_len": 1}, "no_budget"),
        ],
    )
    def test_ineligible_reasons(self, override, expected):
        admit_off.PENDING.clear()
        try:
            req = SimpleNamespace(
                request_id="r-el",
                status=override.get("req_status", RequestStatus.WAITING),
                num_computed_tokens=override.get("num_computed_tokens", 0),
                num_preemptions=0,
                resumable=override.get("resumable", False),
                has_encoder_inputs=False,
                lora_request=None,
                use_structured_output=False,
                pooling_params=None,
                num_stale_output_tokens=0,
                skip_reading_external_kv=override.get(
                    "skip_reading_external_kv", False
                ),
                kv_transfer_params=override.get(
                    "kv_transfer_params", {"do_remote_prefill": True}
                ),
            )
            if override.get("pending"):
                admit_off.PENDING[req.request_id] = 1
            mgr = SimpleNamespace(
                req_to_blocks=(
                    {req.request_id: ["b"]} if override.get("holds_blocks") else {}
                )
            )
            sched = SimpleNamespace(
                kv_cache_manager=SimpleNamespace(
                    coordinator=SimpleNamespace(single_type_managers=[mgr])
                ),
                pause_state=override.get("pause_state", PauseState.UNPAUSED),
                _admits_inflight_kv_load=lambda: override.get("admits_inflight", True),
                running=[object()] * override.get("running_len", 0),
                num_waiting_for_streaming_input=0,
                max_num_active_reqs=4,
                vllm_config=SimpleNamespace(speculative_config=None),
                num_spec_tokens=0,
                max_num_scheduled_tokens=override.get("max_num_scheduled_tokens", 1024),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
            )
            assert admit_off.ineligible(sched, req) == expected
        finally:
            admit_off.PENDING.clear()

    def test_step_window_limit_pull_abort_stalled_and_note_wait(self, monkeypatch):
        admit_off.PENDING.clear()
        saved_state = dict(admit_off._state)
        try:

            class _Q:
                def __init__(self):
                    self.items = collections.deque()

                def peek_request(self):
                    return self.items[0]

                def pop_request(self):
                    return self.items.popleft()

                def add_request(self, r):
                    self.items.append(r)

                def __bool__(self):
                    return bool(self.items)

            waiting = _Q()
            admitted_ids = []

            def _make_req(rid, fresh=True):
                return SimpleNamespace(
                    request_id=rid,
                    status=RequestStatus.WAITING,
                    num_computed_tokens=0 if fresh else 8,
                    num_preemptions=0,
                    resumable=False,
                    has_encoder_inputs=False,
                    lora_request=None,
                    use_structured_output=False,
                    pooling_params=None,
                    num_stale_output_tokens=0,
                    skip_reading_external_kv=False,
                    kv_transfer_params={"do_remote_prefill": True},
                )

            sched = SimpleNamespace(
                _next_waiting_queue=lambda _flag=True: waiting,
                kv_cache_manager=SimpleNamespace(
                    coordinator=SimpleNamespace(
                        single_type_managers=[SimpleNamespace(req_to_blocks={})]
                    )
                ),
                pause_state=PauseState.UNPAUSED,
                _admits_inflight_kv_load=lambda: True,
                running=[],
                num_waiting_for_streaming_input=0,
                max_num_active_reqs=4,
                vllm_config=SimpleNamespace(speculative_config=None),
                num_spec_tokens=0,
                max_num_scheduled_tokens=1024,
                scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
            )
            iq: queue.Queue = queue.Queue()
            iq.put((EngineCoreRequestType.ADD, _make_req("r1")))
            iq.put((EngineCoreRequestType.ABORT, ["r1"]))
            iq.put((EngineCoreRequestType.ADD, _make_req("r2")))
            handled = []

            def _handle_client_request(req_type, payload):
                handled.append((req_type, payload.request_id))
                waiting.add_request(payload)

            engine = SimpleNamespace(
                scheduler=sched,
                input_queue=iq,
                _handle_client_request=_handle_client_request,
            )

            def _fake_admit_one(s, req, request_queue=None):
                admitted_ids.append(req.request_id)
                assert request_queue is not None
                request_queue.pop_request()
                return True

            monkeypatch.setattr(admit_off, "admit_one", _fake_admit_one)
            admit_off._state.update(
                {
                    "engine": engine,
                    "limit": 1,
                    "seq": 1,
                    "window_n": 0,
                    "stalled_seq": -1,
                    "in_sched": False,
                    "busy": False,
                }
            )
            # First step pulls ADD r1 and admits it; hits limit=1.
            admit_off.step_window()
            assert admitted_ids == ["r1"]
            assert "r1" in admit_off.PENDING
            assert handled == [(EngineCoreRequestType.ADD, "r1")]
            # Second step is blocked by limit=1; ABORT stays untouched.
            admit_off.step_window()
            assert admitted_ids == ["r1"]
            assert iq.queue[0][0] == EngineCoreRequestType.ABORT

            # Raising limit still does not pull past ABORT.
            admit_off._state["limit"] = 4
            admit_off.step_window()
            assert admitted_ids == ["r1"]
            assert iq.queue[0][0] == EngineCoreRequestType.ABORT

            # Ineligible head sets stalled_seq and stops further calls in this seq.
            waiting.add_request(_make_req("bad", fresh=False))
            admit_off.step_window()
            assert admit_off._state["stalled_seq"] == 1
            admit_off.step_window()
            assert admitted_ids == ["r1"]

            # note_wait triggers step_window only after OPEN_AFTER_NS; note_read resets.
            waiting.items.clear()
            waiting.add_request(_make_req("r3"))
            admit_off._state["seq"] = 2
            cond = SimpleNamespace()
            admit_off.note_wait(cond)
            assert admitted_ids == ["r1"]
            setattr(
                cond,
                admit_off._WAIT_START,
                time.monotonic_ns() - admit_off.OPEN_AFTER_NS - 10_000,
            )
            admit_off.note_wait(cond)
            assert admitted_ids == ["r1", "r3"]
            admit_off.note_read(cond)
            assert getattr(cond, admit_off._WAIT_START) == 0
        finally:
            admit_off.PENDING.clear()
            admit_off._state.clear()
            admit_off._state.update(saved_state)

    def test_engage_reason_and_real_scheduler_attributes(self):
        for attr in (
            "_next_waiting_queue",
            "_admits_inflight_kv_load",
            "_get_local_prefix_cache_hit",
            "schedule",
            "finish_requests",
            "_holds_kv_blocks",
        ):
            assert hasattr(Scheduler, attr)

        assert admit_off.engage_reason(SimpleNamespace(scheduler=None)) is not None

        sched = object.__new__(Scheduler)
        sched.connector = object()
        sched.vllm_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"),
            parallel_config=SimpleNamespace(data_parallel_size=1),
        )
        sched.defer_async_loads = False
        sched.aux_output_connector = None
        sched.policy = SchedulingPolicy.FCFS
        sched.prefix_replay_tokens = 0
        sched.is_encoder_decoder = False
        sched.ec_connector = None

        eng = SimpleNamespace(scheduler=sched, input_queue=queue.Queue())
        assert admit_off.engage_reason(eng) is None

        sched.defer_async_loads = True
        assert admit_off.engage_reason(eng) == "deferred async KV loads enabled"
        sched.defer_async_loads = False

        sched.aux_output_connector = object()
        assert admit_off.engage_reason(eng) == "auxiliary output connector enabled"
        sched.aux_output_connector = None

        sched.vllm_config.parallel_config.data_parallel_size = 2
        assert admit_off.engage_reason(eng) == "data parallel engine"
        sched.vllm_config.parallel_config.data_parallel_size = 1

        eng.input_queue = None
        assert admit_off.engage_reason(eng) == "no input queue"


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

        # Stale flush triggers strictly on the MAX_LAG-th schedule() call.
        stale_before = defer_fin.stats["stale"]
        sched.update_from_output(SimpleNamespace(request_id="fin-stale"))
        for _ in range(defer_fin.MAX_LAG - 1):
            sched.schedule()
            assert "fin-stale" not in freed
        sched.schedule()
        assert freed[-1] == "fin-stale"
        assert defer_fin.stats["stale"] == stale_before + 1
        assert len(defer_fin.PENDING) == 0
        assert hasattr(Scheduler, "_free_request_blocks")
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

    def test_engaged_and_patch_fanin_late_gates(self, monkeypatch):
        assert fanin_late.engaged(None) == "no model executor"
        assert "does not use patched" in fanin_late.engaged(SimpleNamespace())

        class _PatchedExec:
            collective_rpc = fanin_late.make_collective_rpc()
            kv_output_aggregator: Any = None
            vllm_config: Any = None

        ex = _PatchedExec()
        ex.kv_output_aggregator = None
        ex.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1)
        )
        assert "no KV connector aggregator" in fanin_late.engaged(ex)

        ex.kv_output_aggregator = object()
        ex.vllm_config.parallel_config.pipeline_parallel_size = 2
        assert fanin_late.engaged(ex) == "pipeline parallel size 2"

        ex.vllm_config.parallel_config.pipeline_parallel_size = 1
        assert fanin_late.engaged(ex) == ""

        # Flag off -> no-op.
        orig_rpc = MultiprocExecutor.collective_rpc
        monkeypatch.setenv("VLLM_TPU_FANIN_LATE", "0")
        fanin_late.patch_fanin_late()
        assert MultiprocExecutor.collective_rpc is orig_rpc

        # Already wrapped -> refused.
        monkeypatch.setenv("VLLM_TPU_FANIN_LATE", "1")
        wrapped = lambda self, *a, **kw: None  # noqa: E731
        wrapped.__dict__["__wrapped__"] = orig_rpc
        monkeypatch.setattr(MultiprocExecutor, "collective_rpc", wrapped)
        fanin_late.patch_fanin_late()
        assert MultiprocExecutor.collective_rpc is wrapped

        # SHA256 mismatch -> refused.
        monkeypatch.setattr(MultiprocExecutor, "collective_rpc", orig_rpc)
        monkeypatch.setattr(fanin_late, "source_sha256", lambda _fn: "deadbeef")
        fanin_late.patch_fanin_late()
        assert MultiprocExecutor.collective_rpc is orig_rpc

    def test_collective_rpc_falsy_carry_nonblock_pp_and_errors(self):
        class _FakeMQ:
            def __init__(self, items):
                self.items = collections.deque(items)
                self.reads = 0

            def dequeue(self, timeout=None):
                self.reads += 1
                item = self.items.popleft()
                if isinstance(item, BaseException):
                    raise item
                return item

            def readable(self):
                return bool(self.items)

            def spin_until_readable(self, pending, deadline):
                return None

        class _FakeBroadcast:
            def enqueue(self, item):
                return None

        class _FakeAgg:
            def __init__(self):
                self.calls = []

            def aggregate(self, outputs, output_rank=0):
                self.calls.append((list(outputs), output_rank))
                return outputs[output_rank]

        ok = WorkerProc.ResponseStatus.SUCCESS
        fail = WorkerProc.ResponseStatus.FAILURE
        rpc = fanin_late.make_collective_rpc()

        def _make_ex(mq0_items, mq1_items, pp=1):
            mq0 = _FakeMQ(mq0_items)
            mq1 = _FakeMQ(mq1_items)
            ex = SimpleNamespace(
                rpc_broadcast_mq=_FakeBroadcast(),
                response_mqs=[mq0, mq1],
                futures_queue=collections.deque(),
                is_failed=False,
                vllm_config=SimpleNamespace(
                    parallel_config=SimpleNamespace(
                        pipeline_parallel_size=pp, enable_fault_tolerance=False
                    )
                ),
            )
            return ex, mq0, mq1

        # Falsy output preserves st["carry"] until the next truthy output.
        ex, _, _ = _make_ex(
            [(ok, "r0-1"), (ok, None), (ok, "r0-3")],
            [(ok, "r1-1"), (ok, None), (ok, "r1-3")],
        )
        agg = _FakeAgg()
        assert (
            rpc(ex, "execute_model", unique_reply_rank=0, kv_output_aggregator=agg)
            == "r0-1"
        )
        assert (
            rpc(ex, "sample_tokens", unique_reply_rank=0, kv_output_aggregator=agg)
            is None
        )
        assert fanin_late._st(ex)["carry"] == ["r1-1"]
        assert (
            rpc(ex, "sample_tokens", unique_reply_rank=0, kv_output_aggregator=agg)
            == "r0-3"
        )
        assert agg.calls[-1] == (["r0-3", "r1-1"], 0)
        assert fanin_late._st(ex)["carry"] == []

        # non_block=True returns a FutureWrapper.
        ex_nb, mq0_nb, mq1_nb = _make_ex([(ok, "nb-r0")], [(ok, "nb-r1")])
        fut = rpc(
            ex_nb,
            "execute_model",
            non_block=True,
            unique_reply_rank=0,
            kv_output_aggregator=_FakeAgg(),
        )
        assert isinstance(fut, FutureWrapper)
        assert fut.result() == "nb-r0"
        assert mq0_nb.reads == 1
        assert mq1_nb.reads == 0

        # pp != 1 falls back to reading all ranks immediately.
        ex_pp, mq0_pp, mq1_pp = _make_ex([(ok, "p0")], [(ok, "p1")], pp=2)
        agg_pp = _FakeAgg()
        assert (
            rpc(
                ex_pp, "execute_model", unique_reply_rank=0, kv_output_aggregator=agg_pp
            )
            == "p0"
        )
        assert mq0_pp.reads == 1
        assert mq1_pp.reads == 1
        assert agg_pp.calls[-1] == (["p0", "p1"], 0)

        # Worker FAILURE raises RuntimeError; TimeoutError propagates.
        ex_fail, _, _ = _make_ex([(fail, "boom")], [])
        with pytest.raises(RuntimeError, match="boom"):
            rpc(ex_fail, "execute_model", unique_reply_rank=0)

        ex_to, _, _ = _make_ex([TimeoutError("slow")], [])
        with pytest.raises(TimeoutError, match="timed out"):
            rpc(ex_to, "execute_model", timeout=0.01, unique_reply_rank=0)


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
        try:
            built_req, wave = result["out"]
            assert wave == 7
            assert built_req.block_hashes == expected
            assert built_req._block_hasher is fake_hasher
        finally:
            preproc_in_wait.WINDOW.clear()

    def test_gate_blocks_until_note_wait_opens_and_budget_out(self, monkeypatch):
        class _Engine:
            def __init__(self):
                self.request_block_hasher = lambda r: [
                    f"h{i}" for i in range(r.num_tokens // 64)
                ]

            def preprocess_add_request(self, raw):
                r = SimpleNamespace(
                    num_tokens=raw,
                    block_hashes=[],
                    _block_hasher=self.request_block_hasher,
                )
                r.block_hashes.extend(self.request_block_hasher(r))
                return r, 1

        wrapped = preproc_in_wait.make_preprocess(_Engine.preprocess_add_request)
        eng = _Engine()
        preproc_in_wait.WINDOW.clear()
        try:
            # 1. Worker stays blocked while WINDOW is closed; note_wait opens it.
            monkeypatch.setenv("VLLM_TPU_PREPROC_IN_WAIT", "60000")
            budget_before_wake = preproc_in_wait.stats["budget_out"]
            started = threading.Event()
            done = threading.Event()

            def _worker():
                started.set()
                wrapped(eng, 128)
                done.set()

            t = threading.Thread(target=_worker)
            t.start()
            assert started.wait(timeout=2.0)
            time.sleep(0.02)
            assert not done.is_set()

            cond = SimpleNamespace()
            preproc_in_wait.note_wait(cond)
            assert not preproc_in_wait.WINDOW.is_set()
            setattr(
                cond,
                preproc_in_wait._WAIT_START,
                time.monotonic_ns() - preproc_in_wait.OPEN_AFTER_NS - 10_000,
            )
            preproc_in_wait.note_wait(cond)
            assert preproc_in_wait.WINDOW.is_set()
            assert done.wait(timeout=2.0)
            t.join(timeout=2.0)
            assert preproc_in_wait.stats["budget_out"] == budget_before_wake

            preproc_in_wait.note_read(cond)
            assert not preproc_in_wait.WINDOW.is_set()

            # wrap_input_queue opens WINDOW during blocking get and clears on return.
            q: Any = queue.Queue()
            orig_get = q.get
            window_during_get: list[bool] = []

            def _record_get(block: bool = True, timeout: float | None = None) -> Any:
                window_during_get.append(preproc_in_wait.WINDOW.is_set())
                return orig_get(block, timeout)

            q.get = _record_get
            preproc_in_wait.wrap_input_queue(q)
            with pytest.raises(queue.Empty):
                q.get(block=True, timeout=0.001)
            assert window_during_get == [True]
            assert not preproc_in_wait.WINDOW.is_set()

            # 2. When WINDOW stays closed, worker finishes after budget expires.
            monkeypatch.setenv("VLLM_TPU_PREPROC_IN_WAIT", "15")
            budget_before = preproc_in_wait.stats["budget_out"]
            t2 = threading.Thread(target=lambda: wrapped(eng, 128))
            t2.start()
            t2.join(timeout=2.0)
            assert not t2.is_alive()
            assert preproc_in_wait.stats["budget_out"] == budget_before + 1
        finally:
            preproc_in_wait.WINDOW.clear()

    def test_sliced_hashes_match_real_vllm_block_hasher_with_mm(self, monkeypatch):
        monkeypatch.setenv("VLLM_TPU_PREPROC_IN_WAIT", "5")
        preproc_in_wait.WINDOW.set()
        try:
            hash_fn = get_hash_fn_by_name("sha256")
            init_none_hash(hash_fn)
            hasher = get_request_block_hasher(64, hash_fn)
            prompt_ids = [
                i % 997 for i in range(preproc_in_wait.CHUNK_TOKENS * 2 + 192)
            ]
            mm_features = [
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier="img-first-slice",
                    mm_position=PlaceholderRange(offset=32, length=128),
                ),
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier="img-cross-slice",
                    mm_position=PlaceholderRange(
                        offset=preproc_in_wait.CHUNK_TOKENS - 64, length=192
                    ),
                ),
                MultiModalFeatureSpec(
                    data=None,
                    modality="image",
                    identifier="img-second-slice",
                    mm_position=PlaceholderRange(
                        offset=preproc_in_wait.CHUNK_TOKENS + 128, length=160
                    ),
                ),
            ]
            # Plain long prompt (> CHUNK_TOKENS) and multimodal prompt with items
            # crossing and spanning past the first slice must produce identical
            # block hashes.
            for mm in (None, mm_features):
                req_ref = Request(
                    request_id="ref",
                    prompt_token_ids=list(prompt_ids),
                    sampling_params=SamplingParams(),
                    pooling_params=None,
                    mm_features=mm,
                    cache_salt="salt-1",
                    block_hasher=hasher,
                )
                req_sliced = Request(
                    request_id="sliced",
                    prompt_token_ids=list(prompt_ids),
                    sampling_params=SamplingParams(),
                    pooling_params=None,
                    mm_features=mm,
                    cache_salt="salt-1",
                    block_hasher=None,
                )
                gate = preproc_in_wait.Gate(budget_ns=5_000_000)
                got = preproc_in_wait.sliced_hashes(hasher, req_sliced, gate)
                assert len(got) > preproc_in_wait.CHUNK_TOKENS // 64
                assert got == req_ref.block_hashes
        finally:
            preproc_in_wait.WINDOW.clear()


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
