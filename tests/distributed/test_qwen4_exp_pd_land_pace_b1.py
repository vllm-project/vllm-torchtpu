# SPDX-License-Identifier: Apache-2.0
"""q38 SVGAP-3 LAND-PACE (VLLM_TPU_LAND_PACE) on CPU, b1 form: run with Q38_FORM=b1.

With LAND-OVERLAP (QWEN4_EXP_PD_LANDX_DEFER_REPACK) the scheduler holds every
load that landed on all ranks and names all of them in the next
build_connector_meta. With VLLM_TPU_LAND_PACE=<budget_tokens>[:<max_hold_steps>]
it names the held loads oldest first within the budget (always at least one,
and any load carried max_hold_steps builds); the rest stay held and are
carried into the next build.

P1 key parsing and refusals.
P2 LandPace.split: oldest first within the budget (strict order), at least one,
   the max-hold force, a finished carried load named at once, unheld names
   pass through.
P3 scheduler half with the key: one load per step at 1:4, each named once and
   released once, one step after it is named; new landings queue behind
   carried loads; an aborted carried load is dropped and still released.
P4 key off: the metadata and finished_recving are today's, and no LAND-PACE
   state is created.
P5 8 ranks in lockstep (vLLM's two scheduler rules modelled): with the key, on
   every rank every request's repack precedes its first forward, every rank
   repacks a load in the same step, at most one load per step at 1:4, and the
   request joins one step after its repack.
P6 engagement / refusal at build, the 'q38 LAND_PACE sched' line, the envs
   registry and the compile-key ignore list, and the connector wiring.

The fakes and the lockstep model are ported from BLSTACK-LANDX's
tests/distributed/test_qwen4_exp_pd_landx.py (itself HCDEC-LANDX's, credited).
"""

import inspect
import pickle
from types import SimpleNamespace

import pytest

from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPUConnectorMetadata
from vllm_torchtpu.models.vllm.qwen4_exp import land_pace as lp
from vllm_torchtpu.models.vllm.qwen4_exp import pd_connector as pdc
from vllm_torchtpu.models.vllm.qwen4_exp.pd_connector import (
    Qwen4ExpRaidenConnector,
    Qwen4ExpRaidenWorker,
)

PHASE = {"pre": 0, "forward": 1, "post": 2, "poll": 3}


def test_b1_form_is_the_one_under_test():
    for mod in (lp, pdc):
        assert "/_forms/b1/" in mod.__file__.replace("\\", "/"), mod.__file__


# --- fakes ------------------------------------------------------------------------


class FakeStaging:
    def __init__(self, log=None, rank=0):
        self.reservations = {}
        self.repacks = []
        self.released = []
        self.step = None
        self.phase = None
        self.log = log if log is not None else []
        self.rank = rank

    def reserve(self, uuid):
        self.reservations[uuid] = {"pages": [uuid]}

    def repack(self, uuid, tables, num_tokens):
        assert uuid in self.reservations, "repack after release"
        self.repacks.append((self.step, self.phase, uuid))
        self.log.append(("repack", self.rank, uuid, self.step, self.phase))

    def release(self, uuid):
        self.reservations.pop(uuid, None)
        self.released.append(uuid)


def worker(rank=0, log=None):
    w = object.__new__(Qwen4ExpRaidenWorker)
    w._staging = FakeStaging(log, rank)
    w._stage3_submitted_load_metas = {}
    w._pending_repacks = {}
    w._sync_repack = True
    w._sync_on = lambda: True
    w.tp_rank = rank
    w.process_send_load = lambda *a, **k: None
    return w


def submit(w, req_id, uuid, tables=((1, 2), (7,)), num_tokens=4096):
    w._staging.reserve(uuid)
    w._stage3_submitted_load_metas[req_id] = SimpleNamespace(
        uuid=uuid, group_block_ids=[list(t) for t in tables], num_tokens=num_tokens
    )


def worker_conn(w):
    c = object.__new__(Qwen4ExpRaidenConnector)
    c.connector_worker = w
    c.connector_scheduler = None
    c._sync_repack = True
    c._landx = True
    return c


class FakeScheduler:
    def update_connector_output(self, out):
        pass

    def build_connector_meta(self, scheduler_output):
        return TPUConnectorMetadata()

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return None


def scheduler_connector(pace=None):
    c = object.__new__(Qwen4ExpRaidenConnector)
    c.connector_scheduler = FakeScheduler()
    c.connector_worker = None
    c._sync_repack = True
    c._landx = True
    c._landed_on_all_ranks = []
    c._failed_on_some_rank = []
    if pace is not None:
        c._land_pace = lp.LandPace(*pace)
    return c


def out(finished=(), failed=()):
    return SimpleNamespace(
        finished_recving=set(finished) or None, failed_recving=set(failed), finished_sending=None
    )


class Req:
    def __init__(self, req_id="r", finished=False):
        from vllm.v1.request import RequestStatus

        self.request_id = req_id
        self.status = (
            RequestStatus.FINISHED_ABORTED if finished else RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        self._finished = finished
        self.kv_transfer_params = None

    def is_finished(self):
        return self._finished


def alloc(c, req_id, tokens):
    """The engine core starts a remote load: the guard's record and the token count."""
    req = Req(req_id)
    c.update_state_after_alloc(req, None, tokens)
    return req


def landx_counts(c):
    return dict(c._landx_sched)


# --- P1 parsing ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, want",
    [(None, None), ("", None), ("  ", None), ("0", None), ("1", (1, 4)), ("1:4", (1, 4)),
     (" 131072:2 ", (131072, 2)), ("5:0", (5, 0))],
)
def test_parse_values(raw, want):
    assert lp.parse(raw) == want


@pytest.mark.parametrize("raw", ["a", "1:2:3", "0:4", "-1", "1:-1", "1.5", "1:x", ":4"])
def test_parse_refuses(raw):
    with pytest.raises(ValueError):
        lp.parse(raw)


# --- P2 split -----------------------------------------------------------------------


def _pace(budget, hold, tokens):
    p = lp.LandPace(budget, hold)
    for r, t in tokens.items():
        p.note_alloc(r, t)
    return p


def test_split_names_oldest_first_within_the_budget_in_strict_order():
    p = _pace(100, 4, {"a": 60, "b": 60, "c": 30})
    named, carried = p.split(["a", "b", "c"], {"a", "b", "c"}, {})
    # c would fit after a, but b is older: nothing overtakes a carried load.
    assert named == ["a"] and carried == ["b", "c"]
    assert p.age == {"b": 1, "c": 1} and "a" not in p.tokens
    # Next build: b first (60), then c fits beside it (90 <= 100).
    named, carried = p.split(carried, {"b", "c"}, {})
    assert named == ["b", "c"] and carried == []
    assert p.counts["named"] == 3 and p.counts["paced"] == 2 and p.counts["forced"] == 0
    assert p.tokens == {} and p.age == {}


def test_split_names_several_loads_that_fit():
    p = _pace(100, 4, {"a": 40, "b": 50, "c": 20})
    named, carried = p.split(["a", "b", "c"], {"a", "b", "c"}, {})
    assert named == ["a", "b"] and carried == ["c"]


def test_split_always_names_the_oldest_held_load():
    p = _pace(1, 4, {"a": 250000, "b": 1})
    named, carried = p.split(["a", "b"], {"a", "b"}, {})
    assert named == ["a"] and carried == ["b"], "one load per step at budget 1"
    assert p.counts["tokens_named"] == 250000


def test_split_unknown_tokens_take_the_whole_budget():
    p = lp.LandPace(100, 4)
    named, carried = p.split(["a", "b"], {"a", "b"}, {})
    assert named == ["a"] and carried == ["b"]


def test_split_forces_a_load_carried_max_hold_builds():
    p = _pace(1, 1, {"a": 10, "b": 10, "c": 10})
    assert p.split(["a", "b", "c"], {"a", "b", "c"}, {}) == (["a"], ["b", "c"])
    # b is first now; c has been carried once (= max_hold 1): named over budget.
    assert p.split(["b", "c"], {"b", "c"}, {}) == (["b", "c"], [])
    assert p.counts["forced"] == 1


def test_split_max_hold_zero_names_everything():
    p = _pace(1, 0, {"a": 10, "b": 10})
    assert p.split(["a", "b"], {"a", "b"}, {}) == (["a", "b"], [])


def test_split_names_a_finished_carried_load_at_once():
    p = _pace(1, 4, {"a": 10, "b": 10, "c": 10})
    assert p.split(["a", "b", "c"], {"a", "b", "c"}, {}) == (["a"], ["b", "c"])
    loads = {"b": Req("b"), "c": Req("c", finished=True)}
    named, carried = p.split(["b", "c"], {"b", "c"}, loads)
    assert named == ["b", "c"] and carried == []
    assert p.counts["finished"] == 1 and p.counts["named"] == 2


def test_split_passes_unheld_names_through():
    p = _pace(1, 4, {"a": 10, "b": 10})
    named, carried = p.split(["x", "a", "y", "b"], {"a", "b"}, {})
    assert named == ["x", "a", "y"] and carried == ["b"]


def test_note_alloc_prunes_only_records_of_loads_not_carried(monkeypatch):
    monkeypatch.setattr(lp, "_PRUNE_AT", 4)
    p = lp.LandPace(1, 4)
    p.age["keep"] = 1
    p.tokens["keep"] = 7
    for i in range(5):
        p.note_alloc("r%d" % i, i)
    assert p.tokens["keep"] == 7 and len(p.tokens) <= 5 and "r4" in p.tokens


# --- P3 scheduler half with the key ------------------------------------------------


def test_scheduler_paces_one_load_per_step_and_releases_each_once():
    c = scheduler_connector(pace=(1, 4))
    for r, t in (("a", 90000), ("b", 30000), ("c", 70000)):
        alloc(c, r, t)
    o1 = out(finished={"a", "b", "c"})
    c.update_connector_output(o1)
    assert o1.finished_recving is None, "every landed load is held"
    seq = []
    for _ in range(4):
        m = pickle.loads(pickle.dumps(c.build_connector_meta(None)))
        assert m.qwen_repack_req_ids == [] and m.qwen_drop_req_ids == []
        o = out()
        c.update_connector_output(o)
        seq.append((list(m.qwen_landx_repack_req_ids), sorted(o.finished_recving or ())))
    # Named in one build, released at the next update (the request joins one step later).
    assert seq == [(["a"], ["a"]), (["b"], ["b"]), (["c"], ["c"]), ([], [])], seq
    assert landx_counts(c) == {"held": 3, "released": 3, "sync": 0, "dropped": 0}
    assert c._land_pace.counts["named"] == 3 and c._land_pace.counts["paced"] == 3
    assert c._landed_on_all_ranks == [] and not c._landx_held
    assert c._load_requests == {}, "every guard record is consumed"


def test_scheduler_new_landings_queue_behind_carried_loads():
    c = scheduler_connector(pace=(1, 4))
    for r in "abc":
        alloc(c, r, 1000)
    c.update_connector_output(out(finished={"a", "b"}))
    assert c.build_connector_meta(None).qwen_landx_repack_req_ids == ["a"]
    o2 = out(finished={"c"})
    c.update_connector_output(o2)
    assert o2.finished_recving == {"a"}
    assert c._landed_on_all_ranks == ["b", "c"], "carried first, then the new landing"
    assert c.build_connector_meta(None).qwen_landx_repack_req_ids == ["b"]
    c.update_connector_output(out())
    assert c.build_connector_meta(None).qwen_landx_repack_req_ids == ["c"]


def test_scheduler_aborted_while_carried_is_dropped_and_still_released():
    c = scheduler_connector(pace=(1, 4))
    alloc(c, "a", 1000)
    alloc(c, "b", 1000)
    c.update_connector_output(out(finished={"a", "b"}))
    m1 = c.build_connector_meta(None)
    assert m1.qwen_landx_repack_req_ids == ["a"] and "b" in c._load_requests
    c._load_requests["b"] = Req("b", finished=True)  # aborted while carried
    o2 = out()
    c.update_connector_output(o2)
    assert o2.finished_recving == {"a"}
    m2 = c.build_connector_meta(None)
    assert m2.qwen_landx_repack_req_ids == [] and m2.qwen_drop_req_ids == ["b"]
    o3 = out()
    c.update_connector_output(o3)
    # vLLM frees an aborted remote-KV request's blocks when its id reaches finished_recving.
    assert o3.finished_recving == {"b"}
    assert landx_counts(c)["dropped"] == 1 and c._land_pace.counts["finished"] == 1


def test_scheduler_carried_records_survive_the_finished_sweep():
    c = scheduler_connector(pace=(1, 4))
    alloc(c, "a", 1000)
    alloc(c, "b", 1000)
    gone = alloc(c, "z", 1000)  # never lands; finishes
    gone._finished = True
    c.update_connector_output(out(finished={"a", "b"}))
    c.build_connector_meta(None)
    assert "z" not in c._load_requests, "the sweep still drops requests that finished before landing"
    assert "b" in c._load_requests, "a carried load keeps its guard record"


# --- P4 key off ---------------------------------------------------------------------


def _drive(c):
    seen = []
    c._load_requests = {r: Req(r) for r in "abcd"}
    o1 = out(finished={"a", "b", "c"}, failed={"b"})
    c.update_connector_output(o1)
    seen.append(sorted(o1.finished_recving or ()))
    for fin in ({"d"}, set(), set()):
        m = c.build_connector_meta(None)
        seen.append((m.qwen_repack_req_ids, m.qwen_landx_repack_req_ids, m.qwen_drop_req_ids))
        o = out(finished=fin)
        c.update_connector_output(o)
        seen.append(sorted(o.finished_recving or ()))
    return seen


def test_key_off_is_todays_landx():
    today = _drive(scheduler_connector())
    assert today == [
        ["b"], ([], ["a", "c"], ["b"]), ["a", "c"], ([], ["d"], []), ["d"], ([], [], []), [],
    ], today
    off = scheduler_connector()
    off._land_pace = None  # what the connector build stores with the key off
    assert _drive(off) == today
    assert "_land_pace" not in scheduler_connector().__dict__


def test_key_off_update_state_after_alloc_records_nothing_new():
    c = scheduler_connector()
    alloc(c, "a", 1000)
    assert set(c.__dict__) - {"connector_scheduler", "connector_worker", "_sync_repack", "_landx",
                              "_landed_on_all_ranks", "_failed_on_some_rank",
                              "_load_requests"} == set()


# --- P5 lockstep --------------------------------------------------------------------


class MiniVllm:
    """vLLM v0.31's two scheduler facts LAND-OVERLAP relies on (scheduler.py):
    _update_from_kv_xfer_finished calls connector.update_connector_output BEFORE it
    reads finished_recving, and a WAITING_FOR_REMOTE_KVS request is promoted only once
    its id is in finished_recving; schedule() promotes first and builds the metadata
    last."""

    def __init__(self, conn):
        self.conn = conn
        self.ready = set()
        self.running = set()

    def update(self, o):
        self.conn.update_connector_output(o)
        self.ready |= set(o.finished_recving or ())

    def schedule(self):
        new = sorted(self.ready - self.running)
        self.running |= set(new)
        return set(self.running), self.conn.build_connector_meta(SimpleNamespace(num_scheduled_tokens={}))


def run_lockstep(land_steps, pace, steps=16):
    log = []
    ranks = range(8)
    ws = [worker(r, log) for r in ranks]
    conns = [worker_conn(w) for w in ws]
    sc = scheduler_connector(pace=pace)
    for i, req in enumerate(sorted(land_steps)):
        for w in ws:
            submit(w, req, 100 + i)
        alloc(sc, req, 4096 * (i + 1))
    sched = MiniVllm(sc)
    reported = {req: set() for req in land_steps}
    done = set()
    first_fwd = {}
    for step in range(steps):
        batch, m = sched.schedule()
        m = pickle.loads(pickle.dumps(m))
        for w, c in zip(ws, conns):
            w._staging.step = step
            c._connector_metadata = m
            w._staging.phase = "pre"
            c.start_load_kv(None)
            log.append(("forward", w.tp_rank, sorted(batch), step, "forward"))
            for req in batch:
                first_fwd.setdefault((req, w.tp_rank), step)
            w._staging.phase = "post"
            c.submit_deferred_loads()
            w._staging.phase = "poll"
            c.submit_deferred_loads()
            for req, at in land_steps.items():
                if at[w.tp_rank] == step:
                    w._stage3_finish_destination(req, True)
                    reported[req].add(w.tp_rank)
        fin = {req for req, rs in reported.items() if rs == set(ranks) and req not in done}
        done |= fin
        sched.update(out(finished=fin))
    return log, first_fwd


BURST = {"a": {r: 2 for r in range(8)}, "b": {r: 2 for r in range(8)},
         "c": {r: 2 for r in range(8)}, "d": {0: 3, 1: 4, 2: 3, 3: 2, 4: 5, 5: 2, 6: 3, 7: 4}}


@pytest.mark.parametrize("pace", [(1, 4), (8192, 4), (1, 1)])
def test_lockstep_paced_requests_read_their_repack_on_every_rank(pace):
    log, first = run_lockstep(BURST, pace)
    uuid = {req: 100 + i for i, req in enumerate(sorted(BURST))}
    assert {req for req, _ in first} == set(BURST), "every request is scheduled"
    steps_of = {}
    for req in BURST:
        reps = {(e[3], e[4]) for e in log if e[0] == "repack" and e[2] == uuid[req]}
        assert len(reps) == 1, "all 8 ranks repack a load in the same step and phase: %s" % reps
        (rstep, phase), = reps
        assert phase == "post"
        assert {first[(req, r)] for r in range(8)} == {rstep + 1}, (req, rstep)
        for r in range(8):
            n = [e for e in log if e[0] == "repack" and e[1] == r and e[2] == uuid[req]]
            assert len(n) == 1
        steps_of[req] = rstep
    per_step = {}
    for req, s in steps_of.items():
        per_step.setdefault(s, []).append(req)
    if pace == (1, 4):
        assert all(len(v) == 1 for v in per_step.values()), per_step
        assert [steps_of[r] for r in "abc"] == [3, 4, 5], steps_of
    if pace == (8192, 4):
        # tokens a 4096, b 8192, c 12288 vs budget 8192: a + b = 12288 and b + c exceed it,
        # so each goes alone (b and c as the first name of their build).
        assert [steps_of[r] for r in "abc"] == [3, 4, 5], steps_of
    if pace == (1, 1):
        # max_hold 1: a named at once, then b, with c forced beside it.
        assert [steps_of[r] for r in "abc"] == [3, 4, 4], steps_of


# --- P6 build, lines, registration ---------------------------------------------------


def test_build_engages_refuses_and_stays_off(monkeypatch):
    lines = []
    monkeypatch.setattr(lp.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.delenv("VLLM_TPU_LAND_PACE", raising=False)
    assert lp.build(True, False, "SCHEDULER") is None and lines == []
    monkeypatch.setenv("VLLM_TPU_LAND_PACE", "1:4")
    p = lp.build(True, False, SimpleNamespace(name="SCHEDULER"))
    assert isinstance(p, lp.LandPace) and (p.budget, p.max_hold) == (1, 4)
    assert lines[-1].startswith("q38 LAND_PACE engaged=1 pid=") and "role=scheduler" in lines[-1]
    assert "budget_tokens=1 max_hold=4" in lines[-1]
    assert lp.build(True, True, "producer") is None and "engaged=0" in lines[-1]
    with pytest.raises(ValueError, match="needs QWEN4_EXP_PD_LANDX_DEFER_REPACK"):
        lp.build(False, False, "SCHEDULER")
    monkeypatch.setenv("VLLM_TPU_LAND_PACE", "bad")
    with pytest.raises(ValueError):
        lp.build(True, False, "SCHEDULER")


def test_sched_line_first_named_then_every_n(monkeypatch):
    lines = []
    monkeypatch.setattr(lp.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(lp, "STATS_EVERY", 2)
    p = _pace(1, 4, {r: 1 for r in "abcde"})
    names = list("abcde")
    while names:
        _, names = p.split(names, set(names), {})
    got = [x for x in lines if x.startswith("q38 LAND_PACE sched ")]
    assert len(got) == 3 and "named=1 " in got[0] and "named=2 " in got[1] and "named=4 " in got[2], got
    assert "paced=4 " in got[0] and "carried_now=4 " in got[0]


def test_keys_are_registered_and_compile_ignored(monkeypatch):
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler as tc

    for key in ("VLLM_TPU_LAND_PACE", "VLLM_TPU_VERIFY_ASYNC"):
        assert key in envs.environment_variables
        assert key in tc._TPU_COMPILE_ENV_IGNORED
    monkeypatch.delenv("VLLM_TPU_LAND_PACE", raising=False)
    monkeypatch.delenv("VLLM_TPU_VERIFY_ASYNC", raising=False)
    off = tc._tpu_compile_env_factors()
    monkeypatch.setenv("VLLM_TPU_LAND_PACE", "1:4")
    monkeypatch.setenv("VLLM_TPU_VERIFY_ASYNC", "1")
    assert envs.VLLM_TPU_LAND_PACE == "1:4" and envs.VLLM_TPU_VERIFY_ASYNC is True
    assert tc._tpu_compile_env_factors() == off


def test_connector_wiring():
    init = inspect.getsource(Qwen4ExpRaidenConnector.__init__)
    assert "self._land_pace = land_pace.build(" in init
    assert "self._landx, transfer is not None and transfer.is_kv_producer, role" in init
    meta = inspect.getsource(Qwen4ExpRaidenConnector.build_connector_meta)
    assert "pace.split(" in meta and "self._landed_on_all_ranks, self._failed_on_some_rank = carried, []" in meta
    alloc_src = inspect.getsource(Qwen4ExpRaidenConnector.update_state_after_alloc)
    assert "pace.note_alloc(request.request_id, num_external_tokens)" in alloc_src
