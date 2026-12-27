# SPDX-License-Identifier: Apache-2.0
"""`staging_same_step_ack`: a landed load's unpack is acked in the output of
the step whose forward it precedes, so its staging rows come back one step
earlier, and never before the unpack ran on every rank."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)

from tests.offload import test_raiden_store_offload as base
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
    TPURaidenOffloadingConnector,
)

_RC = "vllm_torchtpu.offload.raiden_connector"


def test_parse_and_spec_validation():
    key = rs.SAME_STEP_ACK_KEY
    assert key == "staging_same_step_ack"
    assert rs.parse_same_step_ack({}) is False
    for on in (True, 1, "true", "1"):
        assert rs.parse_same_step_ack({key: on}) is True
    for off in (False, 0, "false", "0", ""):
        assert rs.parse_same_step_ack({key: off}) is False
    for bad in (2, "yes", 1.0):
        with pytest.raises(ValueError):
            rs.parse_same_step_ack({key: bad})
    assert base._build_spec({}).same_step_ack is False
    with pytest.raises(ValueError, match="needs eager_load_refill"):
        base._build_spec({key: True})


# -- scheduler: when the step-ack flag ships ------------------------------------


def _scheduler(rows, num_workers, same_step_ack):
    store = FakeKVCacheStore()
    manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
    sched = base.TestSchedulerFenceFlow._make_scheduler(None, manager, num_workers)
    sched._staged = rs.StagedTransferScheduler(
        manager, rows, num_workers, eager_load_refill=True
    )
    sched._same_step_ack = same_step_ack
    return store, manager, sched


def _build(sched, forward=True):
    return sched._build_staged_meta(
        base.TestSchedulerFenceFlow._stock_meta(None), sched._staged, forward=forward
    )


@pytest.mark.parametrize(
    "knob,forward,expected",
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_flag_only_with_knob_forward_and_unpacks(knob, forward, expected):
    store, manager, sched = _scheduler(2, 2, knob)
    _seeded_load(store, manager, [_key(1)])
    sched._staged.add_load_job(1, [_key(1)], [10], "r")
    meta = _build(sched)
    assert meta.staging_unpacks == {} and not meta.staging_unpacks_step_ack
    (load,) = store.calls_named("load")
    store.complete_load(load.args[0])
    meta = _build(sched, forward=forward)
    assert len(meta.staging_unpacks) == 1
    assert meta.staging_unpacks_step_ack is expected


# -- worker: ack at once only when the unpack precedes the forward --------------


def _worker(early):
    conn = object.__new__(TPURaidenOffloadingConnector)
    conn.connector_worker = MagicMock()
    conn._fenced_jobs = {}
    conn._completed_jobs = {}
    conn._pool_sync_tensors = [MagicMock()]
    conn._pending_fences = []
    conn._unpacked_jobs = {}
    conn._pending_unpacks = []
    conn._staging = MagicMock()
    conn._early_unpack = early
    return conn


@pytest.mark.parametrize("early,flag", [(True, True), (True, False), (False, True)])
def test_worker_acks_same_step_only_before_forward(early, flag):
    conn = _worker(early)
    conn._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        staging_unpacks={8: ([0], [50])},
        finished_load_jobs={2: "r"},
        staging_unpacks_step_ack=flag,
    )
    with (
        patch(f"{_RC}._enqueue_pool_writes"),
        patch(f"{_RC}._record_fence_event", return_value="ev") as record,
        patch(f"{_RC}._event_is_retired", return_value=False),
    ):
        conn.start_load_kv(None)
        results = conn.get_transfer_results(set())
    conn._staging.unpack.assert_called_once_with([0], [50])
    assert results.finished_recving == {"r"}
    if early and flag:
        assert conn._unpacked_jobs == {8: 1}
        assert conn._pending_unpacks == []
        record.assert_not_called()
    else:
        # As before: wait for the unpack's event to retire.
        assert conn._unpacked_jobs == {}
        assert conn._pending_unpacks == [({8}, "ev")]


# -- multi-rank pipeline simulation ---------------------------------------------


class _Rank:
    """One PP stage: an in-order device queue that runs, at the end of the
    tick in which the stage runs step N, everything up to its forward N."""

    def __init__(self, idx):
        self.idx = idx
        self.queue: list[tuple] = []
        self.executed = 0
        self.last_unpack: dict[int, int] = {}  # row -> queue index
        self.conn = _worker(early=True)
        self.conn._staging.unpack.side_effect = self._unpack

    def _unpack(self, rows, blocks):
        for row in rows:
            self.last_unpack[row] = len(self.queue)
        self.queue.append(("unpack", tuple(rows)))

    def row_unpacked(self, row):
        return self.last_unpack.get(row, -1) < self.executed


def _simulate(same_step_ack, stages=4, rows=2, n_keys=6, ticks=80, device_lag=0):
    """Steps flow through `stages` ranks, one step entering per tick (stage s
    runs step t - s at tick t); a step's aggregated output reaches the
    scheduler after its last stage ran. Loads land at once. Returns the
    tick of every row release and the finish tick of the job; asserts that
    no row is reloaded before every rank ran its last unpack of it.

    `device_lag` > 0 models outputs that exist before their forward finished
    (asynchronous scheduling, which the spec refuses with the knob): a
    stage's device then trails its host by that many steps."""
    store, manager, sched = _scheduler(rows, stages, same_step_ack)
    keys = [_key(i) for i in range(n_keys)]
    _seeded_load(store, manager, keys)
    sched._staged.add_load_job(1, keys, list(range(20, 20 + n_keys)), "r")
    ranks = [_Rank(i) for i in range(stages)]
    current: list[_Rank] = []
    seen_loads = [0]
    releases: list[int] = []
    real_release = sched._staged._release

    def tracking_release(part):
        if not part.is_store and part.state == "unpacking":
            releases.append(tick)
            for r in ranks:
                assert all(r.row_unpacked(row) for row in part.rows), (
                    "rows freed before rank",
                    r.idx,
                    "ran their unpack",
                )
        real_release(part)

    sched._staged._release = tracking_release

    def check_new_loads():
        loads = store.calls_named("load")
        for call in loads[seen_loads[0] :]:
            for r in ranks:
                for row in call.args[1]:
                    assert r.row_unpacked(row), ("row", row, "reused on rank", r.idx)
            store.complete_load(call.args[0])  # lands at once
        seen_loads[0] = len(loads)

    def record_event():
        rank = current[0]
        return (rank, len(rank.queue) - 1)

    steps: dict[int, RaidenOffloadingConnectorMetadata] = {}
    outs: dict[int, list] = {}
    finished_at = None
    with (
        patch(f"{_RC}._enqueue_pool_writes"),
        patch(f"{_RC}._record_fence_event", side_effect=record_event),
        patch(
            f"{_RC}._event_is_retired",
            side_effect=lambda ev: ev[0].executed > ev[1],
        ),
        patch.object(OffloadingConnectorScheduler, "update_connector_output"),
    ):
        for tick in range(ticks):
            meta = _build(sched)
            check_new_loads()
            steps[tick] = meta
            if 1 in meta.finished_load_jobs and finished_at is None:
                finished_at = tick
            for rank in ranks:
                n = tick - rank.idx
                if n not in steps:
                    continue
                current[:] = [rank]
                rank.conn._connector_metadata = steps[n]
                rank.conn.start_load_kv(None)
                rank.queue.append(("forward", n))
                rank.conn.get_transfer_results(set())
                outs.setdefault(n, []).append(rank.conn.build_connector_worker_meta())
            # Each stage's forward of its step finishes this tick (stage s-1
            # finished the same step a tick earlier), with all queued before.
            for rank in ranks:
                upto = tick - rank.idx - device_lag
                fwd = [
                    i
                    for i, op in enumerate(rank.queue)
                    if op[0] == "forward" and op[1] <= upto
                ]
                if fwd:
                    rank.executed = fwd[-1] + 1
            done = tick - (stages - 1)
            if done in outs:
                metas = [m for m in outs.pop(done) if m is not None]
                agg = RaidenOffloadingWorkerMetadata()
                for m in metas:
                    agg = agg.aggregate(m)
                sched.update_connector_output(
                    SimpleNamespace(kv_connector_worker_meta=agg)
                )
                check_new_loads()
            if finished_at is not None and not sched._staged.has_pending_work():
                break
    assert finished_at is not None
    if device_lag:
        return releases, finished_at
    assert sched._staged.rows.num_free == rows
    assert sum(len(c.args[1]) for c in store.calls_named("load")) == n_keys
    return releases, finished_at


def test_pipeline_rows_return_one_step_earlier_and_never_early():
    off, off_done = _simulate(False)
    on, on_done = _simulate(True)
    assert len(off) == len(on) == 6
    # The first part: released one step earlier with the knob on.
    assert on[0] == off[0] - 1
    # Every row cycle is shorter, so the whole load finishes sooner.
    assert on_done < off_done


@pytest.mark.parametrize("stages", [1, 2, 8])
def test_pipeline_depths_safe(stages):
    for knob in (False, True):
        releases, _ = _simulate(knob, stages=stages, rows=4, n_keys=10)
        assert len(releases) == 5  # parts of 2 rows


def test_simulation_catches_early_release():
    """The check is live: if a step's output could exist before its forward
    finished, same-step acks would free rows too early (hence the spec's
    synchronous-scheduling requirement); event acks stay safe."""
    _simulate(False, device_lag=1, ticks=40)
    with pytest.raises(AssertionError, match="rows freed before rank|reused on rank"):
        _simulate(True, device_lag=1, ticks=40)
