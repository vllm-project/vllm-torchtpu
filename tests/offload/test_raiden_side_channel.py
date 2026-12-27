# SPDX-License-Identifier: Apache-2.0
"""`staging_side_channel`: landed loads' unpacks reach the workers, and their
acks the scheduler, through a shared-memory ring instead of the step
metadata and the aggregated step output. Rows still come back only after
every rank's unpack retired, a request is echoed finished only after that,
and no rank unpacks before it reached the step that allocated the blocks."""

from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)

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


@pytest.fixture
def channels():
    made: list[StagingSideChannel] = []

    def make(num_workers, cap=4, slots=8):
        ch = StagingSideChannel.create(
            channel_name("test-job", 0), num_workers, cap=cap, slots=slots
        )
        made.append(ch)
        return ch

    yield make
    for ch in made:
        ch.close(unlink=True)


# -- knob ----------------------------------------------------------------------


def test_parse_and_spec_validation():
    key = rs.SIDE_CHANNEL_KEY
    assert key == "staging_side_channel"
    assert rs.parse_side_channel({}) is False
    for on in (True, 1, "true", "1"):
        assert rs.parse_side_channel({key: on}) is True
    for off in (False, 0, "false", "0", ""):
        assert rs.parse_side_channel({key: off}) is False
    with pytest.raises(ValueError):
        rs.parse_side_channel({key: "yes"})
    assert base._build_spec({}).side_channel is False
    with pytest.raises(ValueError, match="staging_side_channel needs"):
        base._build_spec({key: True})


# -- the ring ------------------------------------------------------------------


def test_ring_post_consume_ack_and_overflow(channels):
    ch = channels(2, cap=3, slots=2)
    w0, w1 = StagingSideChannel.open(ch.name), StagingSideChannel.open(ch.name)
    try:
        assert ch.post(7, 1, [0, 1], [10, 11]) == 1
        assert ch.post(8, 2, [2], [12]) == 2
        # Full until the slowest worker copied records out.
        assert ch.post(9, 2, [3], [13]) is None
        # More rows than a slot holds never fit.
        assert ch.post(9, 2, [0, 1, 2, 3], [1, 2, 3, 4]) is None
        (r1, r2) = w0.consume(0)
        assert (r1.seq, r1.part_id, r1.gate, r1.rows, r1.blocks) == (
            1,
            7,
            1,
            [0, 1],
            [10, 11],
        )
        assert (r2.seq, r2.rows, r2.blocks) == (2, [2], [12])
        assert w0.consume(0) == []
        assert ch.post(9, 2, [3], [13]) is None  # worker 1 has not read yet
        assert len(w1.consume(1)) == 2
        assert ch.post(9, 3, [3], [13]) == 3
        assert [r.seq for r in w1.consume(1)] == [3]
        assert ch.min_acked() == 0
        w0.ack(0, 3)
        w1.ack(1, 1)
        w1.ack(1, 0)  # never goes back
        assert ch.min_acked() == 1
        assert list(ch.acked()) == [3, 1]
    finally:
        w0.close()
        w1.close()


def test_shm_cleanup():
    ch = StagingSideChannel.create(channel_name("j", 3), 2, cap=2)
    name = ch.name
    assert name.startswith("vtpu_rsc_")
    worker = StagingSideChannel.open(name)
    worker.close()  # a worker never unlinks
    again = StagingSideChannel.open(name)
    again.close()
    ch.close(unlink=True)
    ch.close(unlink=True)  # idempotent
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=name)


def test_scheduler_shutdown_unlinks(channels):
    ch = channels(2)
    sched = base.TestSchedulerFenceFlow._make_scheduler(None, None, 2)
    sched._channel = ch
    with patch.object(OffloadingConnectorScheduler, "shutdown") as parent:
        sched.shutdown()
    parent.assert_called_once()
    assert sched._channel is None and ch.closed
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=ch.name)


# -- scheduler -----------------------------------------------------------------


def _scheduler(rows, num_workers, channel=None, eager=True, same_step_ack=False):
    store = FakeKVCacheStore()
    manager = make_manager(store, device_block_size_factor=1, num_blocks=64)
    sched = base.TestSchedulerFenceFlow._make_scheduler(None, manager, num_workers)
    sched._staged = rs.StagedTransferScheduler(
        manager, rows, num_workers, eager_load_refill=eager
    )
    sched._same_step_ack = same_step_ack
    if channel is not None:
        sched._channel = channel
        sched._staged.attach_channel(channel)
    return store, manager, sched


def _build(sched, forward=True, scheduler_output=None):
    return sched._build_staged_meta(
        base.TestSchedulerFenceFlow._stock_meta(None),
        sched._staged,
        forward=forward,
        scheduler_output=scheduler_output,
    )


def _sched_output(new=(), scheduled=(), finished=()):
    """A minimal SchedulerOutput for staging_gate_last_use: `new` maps
    request ids to their block ids (one KV cache group)."""
    new = dict(new)
    return SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id=r, block_ids=(list(b),)) for r, b in new.items()
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set()
        ),
        num_scheduled_tokens={r: 1 for r in (*new, *scheduled)},
        finished_req_ids=set(finished),
        preempted_req_ids=None,
    )


def test_knob_off_unchanged():
    """Off: unpacks ship in the metadata and the job finishes at landing, as
    before; the metadata names no channel."""
    store, manager, sched = _scheduler(2, 2)
    _seeded_load(store, manager, [_key(1)])
    sched._staged.add_load_job(1, [_key(1)], [10], "r")
    meta = _build(sched)
    assert meta.staging_channel is None and meta.staging_step == 0
    (load,) = store.calls_named("load")
    store.complete_load(load.args[0])
    meta = _build(sched)
    assert len(meta.staging_unpacks) == 1
    assert meta.finished_load_jobs == {1: "r"}
    assert meta.staging_channel is None and meta.staging_step == 0


def test_posted_unpack_finishes_only_after_every_ack(channels):
    ch = channels(2)
    store, manager, sched = _scheduler(2, 2, ch)
    _seeded_load(store, manager, [_key(1)])
    sched._staged.add_load_job(1, [_key(1)], [10], "r")  # before any build
    meta = _build(sched)
    assert meta.staging_channel == ch.name and meta.staging_step == 1
    (load,) = store.calls_named("load")
    store.complete_load(load.args[0])
    meta = _build(sched)
    assert meta.staging_unpacks == {} and meta.finished_load_jobs == {}
    assert sched._staged.stats["channel_unpack_parts"] == 1
    w = StagingSideChannel.open(ch.name)
    try:
        (rec,) = w.consume(0)
        assert rec.rows and rec.blocks == [10]
        assert sched._staged.rows.num_free == 1
        w.ack(0, rec.seq)
        assert _build(sched).finished_load_jobs == {}  # rank 1 not yet
        assert sched._staged.rows.num_free == 1
        w.ack(1, rec.seq)
        sched._staged.refill()  # rows back between steps, finish carried
        assert sched._staged.rows.num_free == 2
        assert _build(sched).finished_load_jobs == {1: "r"}
        assert not sched._staged.has_pending_work()
    finally:
        w.close()


def test_ring_overflow_falls_back_to_metadata(channels):
    """A full ring: the unpack ships in the metadata (same_step_ack still
    applies to it) and is acked through on_unpacked; the job still finishes
    only once both parts are acked by every rank."""
    ch = channels(2, cap=1, slots=1)
    store, manager, sched = _scheduler(2, 2, ch, same_step_ack=True)
    keys = [_key(1), _key(2)]
    _seeded_load(store, manager, keys)
    sched._staged.add_load_job(1, keys, [10, 11], "r")
    _build(sched)
    for call in store.calls_named("load"):
        store.complete_load(call.args[0])
    meta = _build(sched)
    st = sched._staged.stats
    assert st["channel_unpack_parts"] == 1 and st["channel_fallback_parts"] == 1
    assert len(meta.staging_unpacks) == 1 and meta.staging_unpacks_step_ack
    assert meta.finished_load_jobs == {}
    (part_id,) = meta.staging_unpacks
    sched._staged.on_unpacked({part_id: 2})
    assert _build(sched).finished_load_jobs == {}
    w = StagingSideChannel.open(ch.name)
    try:
        (rec,) = w.consume(0)
        w.consume(1)
        w.ack(0, rec.seq)
        w.ack(1, rec.seq)
    finally:
        w.close()
    assert _build(sched).finished_load_jobs == {1: "r"}
    assert sched._staged.rows.num_free == 2


def test_gate_is_the_step_that_added_the_job(channels):
    ch = channels(2)
    store, manager, sched = _scheduler(4, 2, ch)
    for _ in range(3):
        _build(sched)
    keys = [_key(1)]
    _seeded_load(store, manager, keys)
    meta = sched._build_staged_meta(
        base.TestSchedulerFenceFlow._stock_meta(None), sched._staged
    )
    sched._staged.add_load_job(1, keys, [10], "r")  # as if added in step 4
    sched._staged.begin_step(5)
    sched._staged.add_load_job(2, [_key(1)], [11], "r2")
    gates = sorted(p.gate for p in sched._staged._parts.values())
    assert meta.staging_step == 4 and gates == [4, 5]


# -- worker --------------------------------------------------------------------


def _chan_worker(rank):
    conn = _worker(early=True)
    conn._chan = None
    conn._chan_rank = rank
    conn._chan_records = []
    conn._chan_events = []
    return conn


def _meta(name, step):
    return RaidenOffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}, staging_channel=name, staging_step=step
    )


def test_worker_drains_gated_unpacks_and_acks_retired(channels):
    ch = channels(1)
    ch.post(5, 2, [0], [40])
    ch.post(6, 3, [1], [41])
    conn = _chan_worker(0)
    retired = {"ev": False}
    with (
        patch(f"{_RC}._enqueue_pool_writes"),
        patch(f"{_RC}._record_fence_event", return_value="ev"),
        patch(f"{_RC}._event_is_retired", side_effect=lambda ev: retired[ev]),
    ):
        conn._connector_metadata = _meta(ch.name, 1)
        conn.start_load_kv(None)
        conn.get_transfer_results(set())
        conn._staging.unpack.assert_not_called()  # step 1 < both gates
        conn._connector_metadata = _meta(ch.name, 2)
        conn.start_load_kv(None)
        conn._staging.unpack.assert_called_once_with([0], [40])
        conn.get_transfer_results(set())
        assert ch.min_acked() == 0  # event not retired
        retired["ev"] = True
        conn._connector_metadata = _meta(ch.name, 3)
        conn.start_load_kv(None)
        assert ch.min_acked() == 1
        assert conn._staging.unpack.call_args.args == ([1], [41])
        conn.get_transfer_results(set())
        assert ch.min_acked() == 2
        # The metadata path is not used for channel parts.
        assert conn._unpacked_jobs == {} and conn._pending_unpacks == []
    conn._chan.close()


def test_worker_without_channel_is_untouched():
    conn = _chan_worker(0)
    conn._connector_metadata = RaidenOffloadingConnectorMetadata(
        load_jobs={}, store_jobs={}
    )
    with patch.object(type(conn), "_drain_side_channel") as drain:
        conn.start_load_kv(None)
        conn.get_transfer_results(set())
    drain.assert_not_called()
    assert conn._chan is None


# -- multi-rank pipeline simulation ---------------------------------------------


class _Rank:
    """One PP stage: an in-order device queue; at the end of the tick in
    which the stage runs step N, everything up to its forward N ran."""

    def __init__(self, idx, name):
        self.idx = idx
        self.queue: list[tuple] = []
        self.executed = 0
        self.last_unpack: dict[int, int] = {}  # row -> queue index
        self.unpacked_blocks: dict[int, int] = {}  # block -> queue index
        self.step = 0
        self.conn = _chan_worker(idx)
        self.conn._staging.unpack.side_effect = self._unpack

    def _unpack(self, rows, blocks):
        for row in rows:
            self.last_unpack[row] = len(self.queue)
        for b in blocks:
            self.unpacked_blocks[b] = len(self.queue)
        self.queue.append(("unpack", tuple(rows), tuple(blocks), self.step))

    def row_unpacked(self, row):
        return self.last_unpack.get(row, -1) < self.executed

    def block_unpacked(self, block):
        return self.unpacked_blocks.get(block, 10**9) < self.executed


def _simulate(
    channel_on,
    stages=4,
    rows=2,
    n_keys=6,
    ticks=120,
    second_job_at=8,
    ungated=False,
    gate_last_use=False,
    touch_at=None,
    stamp_touch=True,
    report_finish=True,
):
    """Steps flow through `stages` ranks, one step entering per tick (stage s
    runs step t - s at tick t); a step's output reaches the scheduler after
    its last stage ran. Loads land at once. A second load job is added at
    tick `second_job_at`; its destination blocks were used by another
    request's forward in the step before (an old owner).

    Asserts: no row is freed or reloaded before every rank ran its unpack;
    a job is echoed finished (with the channel) only once every rank ran
    the unpack of every one of its blocks; every unpack of a block runs after
    every earlier forward that used it, on every rank. Returns the release
    ticks and the job finish ticks.

    `gate_last_use`: staging_gate_last_use on; the old owner's step (tick
    `touch_at`, default `second_job_at - 1`) is reported to the scheduler as
    a scheduled request holding the blocks, unless `stamp_touch` is false
    (an unreported use, which the ordering check must catch); the old
    owner's finish is reported the step after unless `report_finish` is
    false."""
    if touch_at is None:
        touch_at = second_job_at - 1
    channel = None
    if channel_on:
        channel = StagingSideChannel.create(
            channel_name("sim", 0), stages, cap=rows, slots=64
        )
    try:
        store, manager, sched = _scheduler(rows, stages, channel)
        if gate_last_use:
            sched._gl_req_blocks = {}
            sched._staged.enable_gate_last_use()
        if ungated:
            sched._staged.begin_step = lambda idx: None  # every gate 0
        jobs = {
            1: ([_key(i) for i in range(n_keys)], list(range(20, 20 + n_keys)), "r1"),
            2: (
                [_key(100 + i) for i in range(n_keys)],
                list(range(40, 40 + n_keys)),
                "r2",
            ),
        }
        for keys, _, req in jobs.values():
            _seeded_load(store, manager, keys, req_id=req)
        ranks = [_Rank(i, channel.name if channel else None) for i in range(stages)]
        current: list[_Rank] = []
        seen_loads = [0]
        releases: list[int] = []
        finished: dict[int, int] = {}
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
                        assert r.row_unpacked(row), ("row", row, "reused on", r.idx)
                store.complete_load(call.args[0])
            seen_loads[0] = len(loads)

        def record_event():
            rank = current[0]
            return (rank, len(rank.queue) - 1)

        steps: dict[int, RaidenOffloadingConnectorMetadata] = {}
        # Blocks a step's forward uses (the second job's old owner).
        touches: dict[int, tuple[int, ...]] = {}
        outs: dict[int, list] = {}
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
                if tick == 0:
                    keys, blocks, req = jobs[1]
                    sched._staged.add_load_job(1, keys, blocks, req)
                so = None
                if tick == touch_at:
                    touches[tick] = tuple(jobs[2][1])
                    if gate_last_use and stamp_touch:
                        so = _sched_output(new={"old": jobs[2][1]})
                elif gate_last_use and report_finish and tick == touch_at + 1:
                    so = _sched_output(finished=["old"])
                meta = _build(sched, scheduler_output=so)
                if tick == second_job_at:
                    # Allocated by this step's schedule, added in its build;
                    # the gate is this step (rebuild-free: begin_step ran).
                    keys, blocks, req = jobs[2]
                    sched._staged.add_load_job(2, keys, blocks, req)
                check_new_loads()
                steps[tick] = meta
                for job_id in meta.finished_load_jobs:
                    finished.setdefault(job_id, tick)
                    if channel_on:
                        for b in jobs[job_id][1]:
                            for r in ranks:
                                assert r.block_unpacked(b), (
                                    "job",
                                    job_id,
                                    "finished before rank",
                                    r.idx,
                                    "ran the unpack of block",
                                    b,
                                )
                for rank in ranks:
                    n = tick - rank.idx
                    if n not in steps:
                        continue
                    current[:] = [rank]
                    rank.step = n
                    rank.conn._connector_metadata = steps[n]
                    rank.conn.start_load_kv(None)
                    rank.queue.append(("forward", n, touches.get(n, ())))
                    rank.conn.get_transfer_results(set())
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
                    sched.update_connector_output(
                        SimpleNamespace(kv_connector_worker_meta=agg)
                    )
                    check_new_loads()
                if len(finished) == 2 and not sched._staged.has_pending_work():
                    break
        assert len(finished) == 2, finished
        assert sched._staged.rows.num_free == rows
        # Every block's unpack runs after every forward that used it before.
        for r in ranks:
            for b in jobs[2][1]:
                at = r.unpacked_blocks[b]
                for i, op in enumerate(r.queue):
                    if op[0] == "forward" and b in op[2]:
                        assert i < at, (
                            "block",
                            b,
                            "unpacked before an old owner's forward on rank",
                            r.idx,
                        )
        return releases, finished
    finally:
        for r in ranks if channel_on else ():
            if r.conn._chan is not None:
                r.conn._chan.close()
        if channel is not None:
            channel.close(unlink=True)


@pytest.mark.parametrize("stages", [1, 2, 4, 8])
def test_pipeline_depths_safe_and_faster(stages):
    off, off_done = _simulate(False, stages=stages)
    on, on_done = _simulate(True, stages=stages)
    assert len(off) == len(on) == 12  # 2 jobs x 6 parts of 1 row
    # Rows come back sooner; the loads finish no later.
    if stages > 1:
        assert sum(on) < sum(off)
        assert on[0] < off[0]
    else:
        assert sum(on) <= sum(off)
    if stages >= 4:
        # Faster row turnover outweighs the later echo.
        assert max(on_done.values()) < max(off_done.values())
    else:
        # The echo waits for every rank's ack (the cost of the stricter
        # finish): a few steps at most when rows are not the bottleneck.
        assert max(on_done.values()) <= max(off_done.values()) + 2


def test_simulation_catches_ungated_unpack():
    """The ordering check is live: draining without the gate lets a lagging
    rank unpack the second job before an older step's forward that still
    used its blocks."""
    kw = dict(stages=4, rows=8, n_keys=2, second_job_at=1)
    _simulate(True, **kw)
    with pytest.raises(AssertionError, match="old owner"):
        _simulate(True, ungated=True, **kw)
