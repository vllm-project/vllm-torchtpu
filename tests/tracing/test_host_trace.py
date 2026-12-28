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
"""CPU tests for host trace spans (tracing/host_trace.py and hooks)."""

import enum
import re
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.tracing import host_trace as ht
from vllm_torchtpu.tracing import host_trace_hooks as hooks

# The exact regexes of CDK's lib/tracegen.go.
TRACE_EVENT_RE = re.compile(
    r"trace-event: name=(\S+) ts=(\d+) dur=(\d+) pid=(\S+) tid=(\S+)"
)


class FakeClock:
    def __init__(self, us: int = 1_700_000_000_000_000) -> None:
        self.us = us

    def __call__(self) -> int:
        return self.us * 1000

    def advance(self, us: int) -> None:
        self.us += us


class Sink:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, fd: int, data: bytes) -> int:
        self.lines.extend(data.decode().splitlines())
        return len(data)

    def parsed(self):
        out = []
        for line in self.lines:
            m = TRACE_EVENT_RE.search(line)
            assert m is not None, line
            # The whole line is exactly one record, nothing after tid.
            assert m.end() == len(line), line
            out.append(m.groups())
        return out


@pytest.fixture
def tracer_factory():
    made = []

    def make(cfg=None, pid="D-r0", main_tid="main"):
        cfg = cfg or ht.HostTraceConfig(enabled=True, period_s=0, min_dur_us=0)
        clock, sink = FakeClock(), Sink()
        t = ht.HostTracer(cfg, pid=pid, main_tid=main_tid, clock=clock, write=sink)
        ht.set_tracer(t)
        made.append(t)
        return t, clock, sink

    yield make
    ht.set_tracer(None)


def cfg(**kw):
    return ht.parse_config({"host_trace": kw})


# Config ----------------------------------------------------------------------


def test_parse_config_off():
    assert ht.parse_config(None) is None
    assert ht.parse_config({}) is None
    assert ht.parse_config({"paw_window": 2048}) is None
    assert ht.parse_config({"host_trace": False}) is None
    assert ht.parse_config({"host_trace": {"enabled": False}}) is None


def test_parse_config_values():
    c = ht.parse_config({"host_trace": True})
    assert c.enabled and c.ranks == (0,) and c.period_s == 60 and c.on_s == 10
    c = cfg(ranks="all", period_s=0, exclude="st.", label="D")
    assert c.ranks is None and c.whole_run and c.exclude == ("st.",)
    assert c.rank_enabled(7)
    c = cfg(ranks=[0, 4])
    assert c.rank_enabled(4) and not c.rank_enabled(1)
    with pytest.raises(ValueError):
        cfg(bogus=1)
    with pytest.raises(ValueError):
        cfg(requests="sometimes")


def test_role_label():
    def mk(role):
        return SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_role=role))

    assert ht.role_label(mk("kv_producer")) == "P"
    assert ht.role_label(mk("kv_consumer")) == "D"
    assert ht.role_label(SimpleNamespace(kv_transfer_config=None)) == "E"


# Format ----------------------------------------------------------------------


def test_line_matches_tracegen_regex(tracer_factory):
    t, clock, sink = tracer_factory()

    fn = ht.traced(lambda: clock.advance(250), "fwd", name_fn=lambda: "b64")
    fn()
    t.instant(t.name("req.arrive.00ff"), "req")
    (name, ts, dur, pid, tid), (iname, _, idur, _, itid) = sink.parsed()
    assert name == "D.fwd.b64" and dur == "250" and pid == "D-r0" and tid == "main"
    assert int(ts) == clock.us - 250  # epoch microseconds
    assert iname == "D.req.arrive.00ff" and idur == "1" and itid == "req"


def test_names_are_sanitized(tracer_factory):
    t, _, sink = tracer_factory(pid="D r0")
    assert ht.sanitize("a b(c)") == "a_b_c"
    t.instant(t.name(ht.sanitize("st.main forward")))
    ((name, _, _, pid, _),) = sink.parsed()
    assert " " not in name and pid == "D_r0"


def test_thread_tid(tracer_factory):
    import threading

    t, _, _ = tracer_factory()
    got = []
    th = threading.Thread(target=lambda: got.append(t.tid()), name="Thread-3 (_loop)")
    th.start()
    th.join()
    assert t.tid() == "main" and got == ["loop"]


# Off -------------------------------------------------------------------------


def test_off_installs_nothing_and_emits_nothing():
    ht.set_tracer(None)
    vc = SimpleNamespace(additional_config={"paw_window": 1}, kv_transfer_config=None)
    assert hooks.install_engine_core(vc) is False
    assert hooks.install_worker(vc, 0) is False
    assert ht.get_tracer() is None
    sink = Sink()
    fn = ht.traced(lambda: 3, "x")
    assert fn() == 3
    with ht.span("y"):
        pass
    assert sink.lines == []


def test_rank_filter_installs_nothing():
    ht.set_tracer(None)
    vc = SimpleNamespace(
        additional_config={"host_trace": {"ranks": [0]}}, kv_transfer_config=None
    )
    assert hooks.install_worker(vc, 3) is False
    assert ht.get_tracer() is None


# Duty cycle ------------------------------------------------------------------


def test_duty_cycle(tracer_factory):
    t, clock, sink = tracer_factory(cfg(period_s=60, on_s=10, min_dur_us=0))
    base = (clock.us // 60_000_000 + 1) * 60_000_000  # next window start
    assert t.active_at(base) and t.active_at(base + 9_999_999)
    assert not t.active_at(base + 10_000_000) and not t.active_at(base + 59_000_000)
    assert t.active_at(base + 60_000_000)
    fn = ht.traced(lambda: None, "exec")
    clock.us = base + 20_000_000
    fn()
    assert sink.lines == []
    clock.us = base + 61_000_000
    fn()
    assert len(sink.parsed()) == 1


def test_whole_run_and_delay(tracer_factory):
    t, clock, sink = tracer_factory(cfg(period_s=0, delay_s=5, min_dur_us=0))
    assert not t.active()
    clock.advance(5_000_000)
    assert t.active()
    clock.advance(3_600_000_000)
    assert t.active()


def test_min_dur_and_rate_cap(tracer_factory):
    t, clock, sink = tracer_factory(cfg(period_s=0, min_dur_us=20, max_lines_per_s=3))
    ht.traced(lambda: clock.advance(5), "tiny")()
    assert sink.lines == []
    for _ in range(5):
        t.instant("D.x")
    assert len(sink.lines) == 3 and t.dropped == 2
    clock.advance(1_000_000)
    t.instant("D.x")
    assert len(sink.lines) == 4


def test_exclude(tracer_factory):
    t, _, _ = tracer_factory(cfg(period_s=0, exclude=["kv."]))

    class C:
        def a(self):
            return 1

    assert ht.wrap_attr(C, "a", "kv.poll") is False
    assert ht.wrap_attr(C, "a", "fwd") is True
    assert ht.wrap_attr(C, "missing", "fwd") is False
    assert C().a() == 1


# Engine-side hooks with fake objects ------------------------------------------


class Status(enum.Enum):
    WAITING = 1
    WAITING_FOR_REMOTE_KVS = 2


class FakeSched:
    def __init__(self, clock):
        self.clock = clock
        self.running = [object()] * 3
        self.waiting = [SimpleNamespace(status=Status.WAITING_FOR_REMOTE_KVS)]
        self.kv_holding_waiting = []
        self.added = []
        self.connector = None

    def schedule(self, throttle=False):
        self.clock.advance(100)
        return SimpleNamespace(
            num_scheduled_tokens={"a": 1, "b": 1, "c": 1},
            total_num_scheduled_tokens=3,
            scheduled_new_reqs=[SimpleNamespace(req_id="a-int")],
            finished_req_ids={"z-int"},
        )

    def update_from_output(self, so, mo):
        self.clock.advance(50)
        eco = SimpleNamespace(
            outputs=[SimpleNamespace(request_id="a-int", new_token_ids=[7])]
        )
        return {0: eco}

    def add_request(self, request):
        self.added.append(request)

    def get_grammar_bitmask(self, so):
        return None


class FakeExecutor:
    def __init__(self, clock):
        self.clock = clock
        self.fut = Future()

    def execute_model(self, so, non_block=False):
        self.clock.advance(30)
        return self.fut

    def sample_tokens(self, g, non_block=False):
        return None


def test_engine_instance_hooks(tracer_factory):
    t, clock, sink = tracer_factory(
        cfg(period_s=0, min_dur_us=0, stats_hz=1), pid="D-sched", main_tid="loop"
    )
    state = hooks._EngineState(t)
    core = SimpleNamespace(
        scheduler=FakeSched(clock), model_executor=FakeExecutor(clock)
    )
    hooks._instrument_engine_instance(core, t, state, "")
    req = SimpleNamespace(request_id="a-int", external_req_id="a")
    core.scheduler.add_request(req)
    assert core.scheduler.added == [req]
    so = core.scheduler.schedule()
    fut = core.model_executor.execute_model(so, non_block=True)
    fut.set_result("out")
    assert fut.result() == "out"  # done -> no wait span
    mo = SimpleNamespace(
        kv_connector_output=SimpleNamespace(
            finished_sending=None, finished_recving={"a-int"}
        )
    )
    core.scheduler.update_from_output(so, mo)
    names = [p[0] for p in sink.parsed()]
    tag = ht.req_tag("a")
    assert f"D.req.arrive.{tag}" in names
    assert f"D.req.sched.{tag}" in names
    assert f"D.req.kvrecv.{tag}" in names
    assert f"D.req.tok1.{tag}" in names
    assert f"D.req.fin.{ht.req_tag('z-int')}" in names
    assert "D.sched.b4.t4" in names
    assert "D.sched.r3_w1_h0_k1" in names
    assert "D.exec.disp" in names and "D.update" in names
    assert "D.exec.wait" not in names
    # tok1 only once per request.
    core.scheduler.update_from_output(so, SimpleNamespace(kv_connector_output=None))
    assert [p[0] for p in sink.parsed()].count(f"D.req.tok1.{tag}") == 1


def test_intake_span_bucketed_by_prompt_tokens(tracer_factory, monkeypatch):
    from vllm.v1.engine.core import EngineCore

    t, clock, sink = tracer_factory(
        cfg(period_s=0, min_dur_us=0), pid="D-sched", main_tid="loop"
    )

    def preprocess_add_request(self, request):
        clock.advance(40)
        return request, 0

    # Every attribute the class patch replaces is restored after the test.
    for attr in (
        "__init__",
        "step",
        "step_with_batch_queue",
        "post_step",
        "_process_aborts_queue",
        "_process_input_queue",
    ):
        monkeypatch.setattr(
            EngineCore, attr, getattr(EngineCore, attr, None), raising=False
        )
    monkeypatch.setattr(EngineCore, "preprocess_add_request", preprocess_add_request)
    monkeypatch.setattr(EngineCore, "_host_trace_patched", False, raising=False)
    from vllm.v1.serial_utils import MsgpackDecoder

    monkeypatch.setattr(MsgpackDecoder, "decode", MsgpackDecoder.decode)
    from vllm_torchtpu.core import compact_prompt_tokens as cpt

    monkeypatch.setattr(cpt, "to_compact", cpt.to_compact)
    monkeypatch.setenv("TPU_COMPACT_NEW_REQ_TOKENS", "1")
    names = hooks._patch_engine_core_class(t, hooks._EngineState(t), "")
    assert "intake" in names and "decode" in names and "compact" in names
    assert cpt.to_compact(list(range(5000)), 4096).dtype == np.int32
    assert ("D.compact", "input") in [(p[0], p[4]) for p in sink.parsed()]
    req = SimpleNamespace(prompt_token_ids=list(range(5000)))
    assert EngineCore.preprocess_add_request(None, req) == (req, 0)
    ((name, _, dur, _, tid),) = [p for p in sink.parsed() if ".intake" in p[0]]
    assert (name, dur, tid) == ("D.intake.t8192", "40", "input")
    assert MsgpackDecoder(list).decode(b"\x91\x07") == [7]
    assert ("D.decode", "input") in [(p[0], p[4]) for p in sink.parsed()]


def test_future_wait_span(tracer_factory):
    t, clock, sink = tracer_factory(cfg(period_s=0, min_dur_us=0), pid="D-sched")
    fut = Future()
    hooks._time_future(fut, "D.exec.wait", t)
    import threading

    threading.Timer(0.05, lambda: fut.set_result(1)).start()
    assert fut.result() == 1
    assert [p[0] for p in sink.parsed()] == ["D.exec.wait"]


def test_requests_window_mode(tracer_factory):
    t, clock, sink = tracer_factory(cfg(period_s=60, on_s=1, requests="window"))
    clock.us = (clock.us // 60_000_000) * 60_000_000 + 30_000_000  # off window
    state = hooks._EngineState(t)
    state.on_add(SimpleNamespace(request_id="r1"))
    assert sink.lines == []
    t2, clock2, sink2 = tracer_factory(cfg(period_s=60, on_s=1))  # always
    clock2.us = (clock2.us // 60_000_000) * 60_000_000 + 30_000_000
    hooks._EngineState(t2).on_add(SimpleNamespace(request_id="r1"))
    assert len(sink2.parsed()) == 1


def test_admission_spans(tracer_factory):
    t, clock, sink = tracer_factory(
        cfg(period_s=0, min_dur_us=0), pid="D-sched", main_tid="loop"
    )
    sched = FakeSched(clock)

    class KVM:
        def get_computed_blocks(self, request):
            clock.advance(40)
            return [], 0

        def allocate_slots(self, request, n):
            clock.advance(60)
            return []

    class Conn:
        def get_num_new_matched_tokens(self, request, n):
            clock.advance(20)
            return 0, False

        def update_state_after_alloc(self, request, blocks, n):
            clock.advance(10)

    sched.kv_cache_manager = KVM()
    sched.connector = Conn()

    def hasher(request):
        clock.advance(30)
        return []

    core = SimpleNamespace(
        scheduler=sched, model_executor=None, request_block_hasher=hasher
    )
    hooks._instrument_engine_instance(core, t, hooks._EngineState(t), "")
    req = SimpleNamespace(request_id="a-int")
    sched.kv_cache_manager.get_computed_blocks(req)
    sched.kv_cache_manager.allocate_slots(req, 8)
    sched.connector.get_num_new_matched_tokens(req, 0)
    sched.connector.update_state_after_alloc(req, [], 128)
    core.request_block_hasher(req)
    core.request_block_hasher(SimpleNamespace(status=SimpleNamespace(name="RUNNING")))
    names = [p[0] for p in sink.parsed()]
    assert names.count("D.hash") == 1
    for n in ("D.kvm.hit", "D.kvm.alloc", "D.kv.match", "D.kv.alloc", "D.hash"):
        assert n in names
    running = SimpleNamespace(
        request_id="b-int", status=SimpleNamespace(name="RUNNING")
    )
    sched.kv_cache_manager.allocate_slots(running, 8)
    assert [p[0] for p in sink.parsed()].count("D.kvm.alloc") == 1
    assert f"D.req.kvreq.{ht.req_tag('a-int')}" in names
