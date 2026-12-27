# SPDX-License-Identifier: Apache-2.0
"""`staging_sched_finish`: the staged offload's scheduler reports a finished
host load to vLLM itself, at the first step output after the build that
shipped the load's last unpack (with the side channel: once every rank
acked), and drops the workers' late echo. Failed loads keep the echo; rows
still come back only after every rank's unpack; and on every rank and
pipeline stage the unpack of a request's blocks is enqueued before the first
forward that reads them."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
    TransferJobStatus,
)
from vllm.v1.outputs import KVConnectorOutput

from tests.offload import test_raiden_store_offload as base
from tests.offload.test_raiden_same_step_ack import _worker
from tests.offload.test_raiden_staging import (
    FakeKVCacheStore,
    _key,
    _seeded_load,
    make_manager,
)
from vllm_torchtpu.offload import raiden_staging as rs
from vllm_torchtpu.offload.raiden_connector import (
    RaidenOffloadingConnectorMetadata,
    RaidenOffloadingWorkerMetadata,
)
from vllm_torchtpu.offload.staging_channel import StagingSideChannel, channel_name

_RC = "vllm_torchtpu.offload.raiden_connector"


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# -- knob ----------------------------------------------------------------------


def test_parse_and_spec_validation():
    key = rs.SCHED_FINISH_KEY
    assert key == "staging_sched_finish"
    assert rs.parse_sched_finish({}) is False
    for on in (True, 1, "true", "1"):
        assert rs.parse_sched_finish({key: on}) is True
    for off in (False, 0, "false", "0", ""):
        assert rs.parse_sched_finish({key: off}) is False
    with pytest.raises(ValueError):
        rs.parse_sched_finish({key: "yes"})
    assert base._build_spec({}).sched_finish is False
    with pytest.raises(ValueError, match="staging_sched_finish needs"):
        base._build_spec({key: True})
    # The model's plan knob is the other source (same validation).
    with (
        patch(
            "vllm_torchtpu.offload.raiden_store.staging_sched_finish", return_value=True
        ),
        pytest.raises(ValueError, match="staging_sched_finish needs"),
    ):
        base._build_spec({})


def test_plan_registry_and_minimax_profiles_default_off():
    from vllm_torchtpu.models.minimax_m3 import experimental
    from vllm_torchtpu.models.minimax_m3.experimental import (
        plan,
        pp,
        profiles,
        variants,
    )
    from vllm_torchtpu.platforms import pp_validation

    arch = "SchedFinishTestArch"
    try:
        pp_validation.register_staging_sched_finish(
            "builtins:bool", arch
        )  # bool(vllm_config) is True
        cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=[arch]))
        assert pp_validation.staging_sched_finish(cfg) is True
        other = SimpleNamespace(model_config=SimpleNamespace(architectures=["X"]))
        assert pp_validation.staging_sched_finish(other) is False
    finally:
        pp_validation._STAGING_SCHED_FINISH.pop(arch, None)

    assert variants.KNOBS["staging_sched_finish"].parse(None) is False
    experimental.register()
    sf_on = {n for n in profiles.PROFILES if n.endswith(("-sf", "-sf-mlr2"))}
    assert sf_on, "the r21 -sf profiles turn it on"
    for name in sf_on:
        assert profiles.PROFILES[name]["staging_sched_finish"] == ("on",), name
    for name in profiles.PROFILES:
        if name in sf_on:
            continue
        assert profiles.PROFILES[name]["staging_sched_finish"] == ("off",), name
        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_expert_parallel=True,
            ),
            speculative_config=SimpleNamespace(method="dspark"),
            cache_config=SimpleNamespace(cache_dtype="fp8"),
            additional_config={plan.PLAN_KEY: {"profile": name}},
            model_config=SimpleNamespace(
                architectures=list(experimental._ARCHITECTURES)
            ),
        )
        assert pp.staging_sched_finish(cfg) is False, name
        assert pp_validation.staging_sched_finish(cfg) is False, name


def test_composed_consumer_refuses_the_knob():
    """A composed consumer load (offload + Stage-3 suffix) finishes only once
    both children did; a scheduler-side finish would skip that barrier."""
    from vllm_torchtpu.distributed.kv_transfer import tpu_multi_connector as tmc

    def child(on):
        return SimpleNamespace(connector_scheduler=SimpleNamespace(_sched_finish=on))

    tmc._refuse_composed_sched_finish(child(False))
    tmc._refuse_composed_sched_finish(SimpleNamespace(connector_scheduler=None))
    with pytest.raises(ValueError, match="staging_sched_finish is not supported"):
        tmc._refuse_composed_sched_finish(child(True))


# -- scheduler harness -----------------------------------------------------------


def _scheduler(
    rows,
    num_workers,
    *,
    on,
    channel=None,
    eager=True,
    same_step_ack=False,
    store_reserve_rows=0,
    load_rows=0,
):
    store = FakeKVCacheStore()
    manager = make_manager(store, device_block_size_factor=1, num_blocks=128)
    sched = base.TestSchedulerFenceFlow._make_scheduler(None, manager, num_workers)
    sched._staged = rs.StagedTransferScheduler(
        manager,
        rows,
        num_workers,
        eager_load_refill=eager,
        store_reserve_rows=store_reserve_rows,
        load_rows=load_rows,
    )
    sched._same_step_ack = same_step_ack
    # The base's job table, read for the requests of other jobs' echoes.
    sched._jobs = {}
    if channel is not None:
        sched._channel = channel
        sched._staged.attach_channel(channel)
    clock = _Clock()
    if on:
        sched._sf_enable()
        sched._sf_clock = clock
        sched._sf_last_log = 0.0
    return store, manager, sched, clock


def _build(sched, forward=True):
    return sched._build_staged_meta(
        base.TestSchedulerFenceFlow._stock_meta(None), sched._staged, forward=forward
    )


def _add_load(sched, store, manager, job_id, req_id, keys, blocks):
    _seeded_load(store, manager, keys, req_id=req_id)
    sched._jobs[job_id] = SimpleNamespace(req_id=req_id, is_store=False)
    sched._staged.add_load_job(job_id, keys, blocks, req_id)


def _land_all(store, success=True):
    for call in store.calls_named("load"):
        if all(h in store._loading for h in call.args[0]):
            store.complete_load(call.args[0], success=success)


class _Vllm:
    """vLLM's side of an output: failed_recving is read before the connector
    hook, finished_recving after it (`Scheduler.update_from_output` and
    `_update_from_kv_xfer_finished`), with the same asserts. The base
    offloading scheduler is replaced by a recorder of the completions it
    gets."""

    def __init__(self, sched):
        self.sched = sched
        self.status: dict[str, str] = {}
        self.base_completed: Counter[int] = Counter()
        self.finished_log: list[str] = []
        self.failed_log: list[str] = []

    def _base(self, _self, output):
        meta = output.kv_connector_worker_meta
        for job_id, n in (getattr(meta, "completed_jobs", None) or {}).items():
            self.base_completed[job_id] += n

    def apply(self, finished, failed=()):
        for r in failed:
            if self.status.get(r) == "waiting_kv":
                self.failed_log.append(r)
        for r in finished:
            assert r in self.status, ("finished_recving of unknown request", r)
            st = self.status[r]
            if st == "waiting_kv":
                self.status[r] = "ready"
                self.finished_log.append(r)
            else:
                assert st == "finished", ("finished_recving of a", st, "request", r)
                del self.status[r]  # blocks freed, request gone

    def output(self, finished=(), completed=None, failed=(), unpacked=None):
        meta = RaidenOffloadingWorkerMetadata(
            completed_jobs=dict(completed or {}), unpacked_jobs=dict(unpacked or {})
        )
        out = KVConnectorOutput(
            finished_recving=set(finished),
            failed_recving=set(failed),
            kv_connector_worker_meta=meta,
        )
        with patch.object(
            OffloadingConnectorScheduler,
            "update_connector_output",
            autospec=True,
            side_effect=self._base,
        ):
            self.sched.update_connector_output(out)
        self.apply(out.finished_recving or (), out.failed_recving)
        return out


def _echo(meta, num_workers):
    """What the workers return for the step that carried `meta`."""
    return dict(
        finished=set(meta.finished_load_jobs.values()),
        completed={j: num_workers for j in meta.finished_load_jobs},
        failed=set(meta.failed_load_req_ids),
    )


# -- scheduler -----------------------------------------------------------------


def test_knob_off_passes_output_through_unchanged():
    store, manager, sched, _ = _scheduler(2, 2, on=False)
    assert sched._sched_finish is False
    out = KVConnectorOutput(
        finished_recving={"x"},
        kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(completed_jobs={5: 2}),
    )
    seen = []
    with patch.object(
        OffloadingConnectorScheduler,
        "update_connector_output",
        autospec=True,
        side_effect=lambda _s, o: seen.append(o),
    ):
        sched.update_connector_output(out)
    assert seen == [out] and seen[0] is out
    assert out.finished_recving == {"x"}
    assert out.kv_connector_worker_meta.completed_jobs == {5: 2}
    assert not hasattr(sched, "_sf_pending")


def test_early_report_after_ship_and_echo_dropped():
    store, manager, sched, clock = _scheduler(2, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    m1 = _build(sched)
    assert m1.finished_load_jobs == {}
    _land_all(store)
    # The landing is found by refill (eager) between steps: its unpack is in
    # the carry, not shipped, so the load is not reported yet.
    out = vl.output()
    assert out.finished_recving == set() and vl.status["r"] == "waiting_kv"
    m2 = _build(sched)
    assert m2.finished_load_jobs == {1: "r"} and len(m2.staging_unpacks) == 1
    clock.t = 1.0
    out = vl.output()  # an older step's output, no echo in it
    assert out.finished_recving == {"r"} and vl.status["r"] == "ready"
    assert vl.base_completed == {1: 2}
    assert sched._sf_counts["sched_finished"] == 1
    clock.t = 2.43
    out = vl.output(**_echo(m2, 2))
    assert out.finished_recving == set()
    assert vl.base_completed == {1: 2}  # not completed twice
    assert sched._sf_counts["echoes_dropped"] == 1
    assert sched._sf_saved_s == pytest.approx(1.43)
    assert not sched._sf_awaiting and not sched._sf_pending
    assert vl.finished_log == ["r"]


def test_echo_in_the_first_output_passes_through():
    """No pipeline lag (one stage, synchronous): the echo of step M is the
    first output after M; it is the report."""
    store, manager, sched, _ = _scheduler(2, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    _build(sched)
    _land_all(store)
    vl.output()
    m = _build(sched)
    out = vl.output(**_echo(m, 2))
    assert out.finished_recving == {"r"} and vl.base_completed == {1: 2}
    assert sched._sf_counts["echo_first"] == 1
    assert sched._sf_counts["sched_finished"] == 0
    assert not sched._sf_awaiting and vl.finished_log == ["r"]


def test_split_echo_acks_are_all_dropped():
    store, manager, sched, _ = _scheduler(2, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    _build(sched)
    _land_all(store)
    vl.output()
    _build(sched)
    vl.output()  # reported
    vl.output(completed={1: 1})  # one rank's ack; the request not yet
    assert sched._sf_awaiting[1][2] == 1
    out = vl.output(finished={"r"}, completed={1: 1})
    assert out.finished_recving == set() and vl.base_completed == {1: 2}
    assert not sched._sf_awaiting


@pytest.mark.parametrize("partial", [False, True])
def test_failed_load_keeps_the_echo(partial):
    """A failed load (or one with a failed part) is never reported by the
    scheduler: vLLM reads failed_recving before the connector hook."""
    store, manager, sched, clock = _scheduler(2, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    keys = [_key(1), _key(2)] if partial else [_key(1)]
    _add_load(sched, store, manager, 1, "r", keys, [10, 11][: len(keys)])
    _build(sched)
    loads = store.calls_named("load")
    if partial:
        store.complete_load(loads[0].args[0])
        store.complete_load(loads[1].args[0], success=False)
    else:
        store.complete_load(loads[0].args[0], success=False)
    vl.output()
    m = _build(sched)
    assert m.finished_load_jobs == {1: "r"} and m.failed_load_req_ids == {"r"}
    out = vl.output()
    assert out.finished_recving == set() and vl.status["r"] == "waiting_kv"
    assert sched._sf_counts["failed_on_echo"] == 1 and not sched._sf_pending
    out = vl.output(**_echo(m, 2))
    assert out.finished_recving == {"r"} and out.failed_recving == {"r"}
    assert vl.failed_log == ["r"] and vl.base_completed == {1: 2}
    assert sched._sf_counts["sched_finished"] == 0


def test_abort_mid_load_frees_at_report_and_late_echo_is_dropped():
    store, manager, sched, _ = _scheduler(2, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    _build(sched)
    vl.status["r"] = "finished"  # aborted while loading: vLLM keeps it
    _land_all(store)
    vl.output()
    m = _build(sched)
    vl.output()
    assert "r" not in vl.status  # the report freed it
    # Without the dedupe the echo would hit vLLM's assert.
    with pytest.raises(AssertionError, match="unknown request"):
        _Vllm(sched).apply({"r"})
    out = vl.output(**_echo(m, 2))
    assert out.finished_recving == set() and vl.base_completed == {1: 2}


def test_abort_before_landing_with_real_base_completion():
    """The base completes the job at the report (its request state goes);
    the late echo's completed_jobs never reaches it (KeyError otherwise)."""
    store, manager, sched, _ = _scheduler(2, 2, on=True)
    sched.manager = MagicMock()
    sched._stale_job_threshold = 0
    sched._chunks_being_loaded = None
    sched._block_id_to_pending_jobs = {}
    sched._connector_stats = MagicMock()
    _seeded_load(store, manager, [_key(1)], req_id="r")
    sched._jobs = {
        1: TransferJobStatus(req_id="r", pending_count=2, keys=set(), is_store=False)
    }
    sched._req_status = {
        "r": SimpleNamespace(
            req_context=None,
            transfer_jobs={1},
            finished_signaled=True,  # aborted
            req=SimpleNamespace(is_finished=lambda: True),
        )
    }
    sched._staged.add_load_job(1, [_key(1)], [10], "r")
    _build(sched)
    _land_all(store)

    def output(**kw):
        out = KVConnectorOutput(
            finished_recving=set(kw.get("finished", ())),
            kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                completed_jobs=dict(kw.get("completed", {}))
            ),
        )
        sched.update_connector_output(out)
        return out

    output()
    m = _build(sched)
    assert output().finished_recving == {"r"}
    assert sched._jobs == {} and sched._req_status == {}
    sched.manager.complete_load.assert_called_once()
    out = output(**_echo(m, 2))
    assert out.finished_recving == set()
    sched.manager.complete_load.assert_called_once()


@pytest.mark.parametrize("next_load", ["none", "good", "failed"])
def test_late_echo_after_preempt_and_new_load(next_load):
    """The request was reported, ran and was preempted (and may be loading
    again) when the late echo of its first load arrives: the echo must not
    finish the new load, nor reach vLLM for a non-waiting request; a failed
    new load's echo in the same output still gets through."""
    store, manager, sched, _ = _scheduler(4, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    _build(sched)
    _land_all(store)
    vl.output()
    m1 = _build(sched)
    vl.output()
    assert vl.status["r"] == "ready"
    vl.status["r"] = "preempted"
    if next_load == "none":
        out = vl.output(**_echo(m1, 2))  # would assert in vLLM if it got through
        assert out.finished_recving == set() and vl.status["r"] == "preempted"
        return
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 2, "r", [_key(2)], [20])
    _build(sched)
    if next_load == "good":
        out = vl.output(**_echo(m1, 2))  # before job 2 landed
        assert out.finished_recving == set() and vl.status["r"] == "waiting_kv"
        _land_all(store)
        vl.output()
        _build(sched)
        out = vl.output()
        assert out.finished_recving == {"r"} and vl.status["r"] == "ready"
        assert vl.finished_log == ["r", "r"]
        return
    loads = store.calls_named("load")
    store.complete_load(loads[-1].args[0], success=False)
    vl.output()
    m2 = _build(sched)
    assert m2.failed_load_req_ids == {"r"}
    e1, e2 = _echo(m1, 2), _echo(m2, 2)
    out = vl.output(
        finished=e1["finished"] | e2["finished"],
        completed={**e1["completed"], **e2["completed"]},
        failed=e2["failed"],
    )
    assert out.finished_recving == {"r"} and vl.failed_log == ["r"]
    assert vl.base_completed == {1: 2, 2: 2}


def test_on_off_same_metadata_and_results():
    """The knob changes only when vLLM learns of a finish: the metadata the
    workers get is identical, every request is released exactly once, and
    every job completes once in the base."""

    def run(on):
        store, manager, sched, _ = _scheduler(4, 2, on=on)
        vl = _Vllm(sched)
        jobs = {
            1: ("a", [_key(i) for i in range(3)], [10, 11, 12]),
            2: ("b", [_key(10)], [20]),
            3: ("c", [_key(20), _key(21)], [30, 31]),
        }
        metas, echoes = [], []
        (bad,) = base.sub_hashes(_key(21), 1)
        for tick in range(30):
            if tick in (0, 1, 2):
                job_id = tick + 1
                req, keys, blocks = jobs[job_id]
                vl.status[req] = "waiting_kv"
                _add_load(sched, store, manager, job_id, req, keys, blocks)
            m = _build(sched)
            metas.append(m)
            echoes.append(_echo(m, 2))
            for call in store.calls_named("load"):
                if all(h in store._loading for h in call.args[0]):
                    store.complete_load(
                        call.args[0], success=bad not in call.args[0]
                    )
            # Outputs come back 3 steps late (a 4-stage pipeline); acks with them.
            if tick >= 3:
                e = echoes[tick - 3]
                done = metas[tick - 3]
                vl.output(**e, unpacked=dict.fromkeys(done.staging_unpacks, 2))
            else:
                vl.output()
        return metas, vl, sched

    off_metas, off_vl, _ = run(False)
    on_metas, on_vl, on_sched = run(True)
    assert on_metas == off_metas
    assert sorted(on_vl.finished_log) == sorted(off_vl.finished_log) == ["a", "b", "c"]
    assert on_vl.failed_log == off_vl.failed_log == ["c"]
    assert on_vl.base_completed == off_vl.base_completed == {1: 2, 2: 2, 3: 2}
    assert on_sched._sf_counts["sched_finished"] == 2
    assert on_sched._sf_counts["echoes_dropped"] == 2
    assert on_sched._sf_counts["failed_on_echo"] == 1
    assert not on_sched._sf_awaiting and not on_sched._sf_pending


def test_side_channel_reports_only_after_every_ack(channels):
    ch = channels(2)
    store, manager, sched, clock = _scheduler(2, 2, on=True, channel=ch)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    _build(sched)
    _land_all(store)
    m = _build(sched)  # posts the unpack to the ring
    assert m.finished_load_jobs == {} and m.staging_unpacks == {}
    w = StagingSideChannel.open(ch.name)
    try:
        (rec,) = w.consume(0)
        w.consume(1)
        assert vl.output().finished_recving == set()
        w.ack(0, rec.seq)
        assert vl.output().finished_recving == set()  # rank 1 not yet
        assert sched._staged.rows.num_free == 1
        w.ack(1, rec.seq)
        clock.t = 0.5
        # Reported in the very update that saw the last ack, before any build
        # ships the finish: every rank's unpack already retired.
        out = vl.output()
        assert out.finished_recving == {"r"} and vl.status["r"] == "ready"
        assert sched._staged.rows.num_free == 2
        assert sched._sf_counts["from_channel"] == 1
        m = _build(sched)
        assert m.finished_load_jobs == {1: "r"}  # still echoed...
        assert not sched._sf_pending  # ...but not reported twice
        clock.t = 2.0
        out = vl.output(**_echo(m, 2))
        assert out.finished_recving == set()
        assert sched._sf_counts["echoes_dropped"] == 1
        assert sched._sf_saved_s == pytest.approx(1.5)
        assert vl.finished_log == ["r"]
    finally:
        w.close()


def test_stats_line():
    store, manager, sched, clock = _scheduler(2, 2, on=True)
    vl = _Vllm(sched)
    vl.status["r"] = "waiting_kv"
    _add_load(sched, store, manager, 1, "r", [_key(1)], [10])
    _build(sched)
    _land_all(store)
    vl.output()
    m = _build(sched)
    clock.t = 1.0
    vl.output()
    clock.t = 3.0
    with patch(f"{_RC}.logger") as log:
        vl.output(**_echo(m, 2))
        assert not log.info.called
        clock.t = 10.5
        vl.output()
    (call,) = log.info.call_args_list
    assert call.args[0].startswith("Raiden staged sched finish")
    # elapsed, finished by scheduler, from channel, echoes dropped, mean saved ms
    assert call.args[1:6] == (10.5, 1, 0, 1, pytest.approx(2000.0))
    assert not sched._sf_counts


@pytest.fixture
def channels():
    made: list[StagingSideChannel] = []

    def make(num_workers, cap=4, slots=64):
        c = StagingSideChannel.create(
            channel_name("sf-test", 0), num_workers, cap=cap, slots=slots
        )
        made.append(c)
        return c

    yield make
    for c in made:
        c.close(unlink=True)


# -- multi-rank pipeline simulation: unpack before the first forward ------------


class _Rank:
    """One PP stage with an in-order device queue of unpacks and forwards."""

    def __init__(self, idx, eager, channel_on):
        self.idx = idx
        self.queue: list[tuple] = []
        self.executed = 0
        self.step = 0
        conn = _worker(early=eager)
        if channel_on:
            conn._chan = None
            conn._chan_rank = idx
            conn._chan_records = []
            conn._chan_events = []
        conn._staging.unpack.side_effect = self._unpack
        self.conn = conn

    def _unpack(self, rows, blocks):
        self.queue.append(("unpack", tuple(rows), tuple(blocks), self.step))

    def row_free(self, row):
        last = max(
            (
                i
                for i, op in enumerate(self.queue)
                if op[0] == "unpack" and row in op[1]
            ),
            default=-1,
        )
        return last < self.executed


def _pp_sim(
    on,
    *,
    stages,
    channel_on=False,
    eager=True,
    store_reserve_rows=0,
    rows=4,
    unsafe=False,
    ticks=200,
):
    """Steps flow through `stages` ranks (stage s runs step t - s at tick t);
    step t's output reaches the scheduler after its last stage ran it, with
    the workers' echo and acks. vLLM schedules a request in the first build
    after it learnt the load finished; that step's forward reads the
    request's blocks on every stage. Loads land as soon as launched.

    Asserts on every rank: each unpack of a request's blocks is enqueued
    before the first forward that reads them, and no staging row is reloaded
    before every rank ran its unpack. Returns {req: step of first forward}.

    `unsafe` (the live check): report a load as soon as it landed, before
    its unpack shipped."""
    channel = None
    if channel_on:
        channel = StagingSideChannel.create(
            channel_name("sfsim", 0), stages, cap=rows, slots=64
        )
    ranks = [_Rank(i, eager, channel_on) for i in range(stages)]
    try:
        store, manager, sched, _ = _scheduler(
            rows,
            stages,
            on=on,
            channel=channel,
            eager=eager,
            store_reserve_rows=store_reserve_rows,
        )
        vl = _Vllm(sched)
        n_keys = 3
        jobs = {
            j: (
                f"r{j}",
                [_key(100 * j + i) for i in range(n_keys)],
                list(range(10 * j, 10 * j + n_keys)),
            )
            for j in range(1, 6)
        }
        add_at = {0: 1, 1: 2, 2: 3, 6: 4, 7: 5}
        current: list[_Rank] = []
        first_fwd: dict[str, int] = {}
        reads: dict[int, tuple[int, ...]] = {}
        steps: dict[int, RaidenOffloadingConnectorMetadata] = {}
        outs: dict[int, list] = {}
        results: dict[int, object] = {}
        seen_loads = [0]

        def check_new_loads():
            loads = store.calls_named("load")
            for call in loads[seen_loads[0] :]:
                for r in ranks:
                    for row in call.args[1]:
                        assert r.row_free(row), ("row", row, "reloaded on", r.idx)
                store.complete_load(call.args[0])
            seen_loads[0] = len(loads)

        def record_event():
            rank = current[0]
            return (rank, len(rank.queue) - 1)

        with (
            patch(f"{_RC}._enqueue_pool_writes"),
            patch(f"{_RC}._record_fence_event", side_effect=record_event),
            patch(
                f"{_RC}._event_is_retired",
                side_effect=lambda ev: ev[0].executed > ev[1],
            ),
        ):
            for tick in range(ticks):
                if tick in add_at:
                    j = add_at[tick]
                    req, keys, blocks = jobs[j]
                    vl.status[req] = "waiting_kv"
                    _add_load(sched, store, manager, j, req, keys, blocks)
                # vLLM's schedule: requests whose load it knows finished run now.
                blocks_read: list[int] = []
                for j, (req, _, blocks) in jobs.items():
                    if vl.status.get(req) == "ready":
                        vl.status[req] = "running"
                        first_fwd[req] = tick
                        blocks_read.extend(blocks)
                reads[tick] = tuple(blocks_read)
                steps[tick] = _build(sched)
                if unsafe:
                    # Report at the build that ships the finish, so the
                    # request already runs in that very step.
                    for job_id, (req, _) in list(sched._sf_pending.items()):
                        del sched._sf_pending[job_id]
                        sched._sf_awaiting[job_id] = [req, 0.0, stages, False]
                        vl.status[req] = "running"
                        vl.finished_log.append(req)
                        first_fwd[req] = tick
                        reads[tick] += tuple(jobs[job_id][2])
                check_new_loads()
                for rank in ranks:
                    n = tick - rank.idx
                    if n not in steps:
                        continue
                    current[:] = [rank]
                    rank.step = n
                    rank.conn._connector_metadata = steps[n]
                    rank.conn.start_load_kv(None)
                    rank.queue.append(("forward", n, reads[n]))
                    res = rank.conn.get_transfer_results(set())
                    if rank.idx == stages - 1:
                        results[n] = res
                    outs.setdefault(n, []).append(
                        rank.conn.build_connector_worker_meta()
                    )
                for rank in ranks:
                    upto = tick - rank.idx
                    fwd = [
                        i
                        for i, op in enumerate(rank.queue)
                        if op[0] == "forward" and op[1] <= upto
                    ]
                    if fwd:
                        rank.executed = fwd[-1] + 1
                done = tick - (stages - 1)
                if done in outs:
                    agg = RaidenOffloadingWorkerMetadata()
                    for m in outs.pop(done):
                        if m is not None:
                            agg = agg.aggregate(m)
                    res = results.pop(done)
                    vl.output(
                        finished=res.finished_recving,
                        completed=agg.completed_jobs,
                        failed=res.failed_recving,
                        unpacked=agg.unpacked_jobs,
                    )
                    check_new_loads()
                else:
                    vl.output()
                    check_new_loads()
                if (
                    len(first_fwd) == len(jobs)
                    and not sched._staged.has_pending_work()
                    and not outs
                    and (not on or not sched._sf_awaiting)
                ):
                    break
        assert len(first_fwd) == len(jobs), first_fwd
        # The ordering proof: on every rank (each PP stage holds its own
        # layers), every unpack of a request's blocks precedes the first
        # forward that reads them.
        for r in ranks:
            for req, _, blocks in jobs.values():
                fwd_at = min(
                    i
                    for i, op in enumerate(r.queue)
                    if op[0] == "forward" and set(blocks) & set(op[2])
                )
                for b in blocks:
                    unpacks = [
                        i
                        for i, op in enumerate(r.queue)
                        if op[0] == "unpack" and b in op[2]
                    ]
                    assert unpacks, ("block", b, "never unpacked on rank", r.idx)
                    assert max(unpacks) < fwd_at, (
                        "forward reads block",
                        b,
                        "of",
                        req,
                        "before its unpack on rank",
                        r.idx,
                    )
        assert sorted(vl.finished_log) == sorted(r for r, _, _ in jobs.values())
        assert sched._staged.rows.num_free == rows
        if on:
            assert not sched._sf_pending and not sched._sf_awaiting
        return first_fwd, sched
    finally:
        for r in ranks:
            if getattr(r.conn, "_chan", None) is not None:
                r.conn._chan.close()
        if channel is not None:
            channel.close(unlink=True)


@pytest.mark.parametrize("stages", [1, 2, 4, 8])
@pytest.mark.parametrize("channel_on", [False, True])
@pytest.mark.parametrize("store_reserve_rows", [0, 1])
def test_pipeline_unpack_before_first_forward(stages, channel_on, store_reserve_rows):
    kw = dict(
        stages=stages, channel_on=channel_on, store_reserve_rows=store_reserve_rows
    )
    off, _ = _pp_sim(False, **kw)
    on, sched = _pp_sim(True, **kw)
    # Never later; with a pipeline, earlier.
    assert all(on[r] <= off[r] for r in off), (on, off)
    if stages > 1:
        assert sum(on.values()) < sum(off.values()), (on, off)
        assert sched._sf_counts["echoes_dropped"] > 0
    elif not channel_on:
        assert on == off  # the echo is the first output after the build


@pytest.mark.parametrize("stages", [1, 2, 4])
def test_pipeline_unpack_after_forward_mode(stages):
    """Without eager_load_refill the unpack is enqueued after the step's
    forward (get_transfer_results); still before any later step's."""
    off, _ = _pp_sim(False, stages=stages, eager=False)
    on, _ = _pp_sim(True, stages=stages, eager=False)
    assert all(on[r] <= off[r] for r in off)


def test_simulation_catches_report_before_ship():
    """The ordering check is live: reporting a load at the build that ships
    its unpack lets vLLM schedule the request in that very step, and without
    eager_load_refill that unpack runs after the step's forward."""
    _pp_sim(True, stages=2, eager=False)
    with pytest.raises(AssertionError, match="before its unpack"):
        _pp_sim(True, stages=2, eager=False, unsafe=True)
