# SPDX-License-Identifier: Apache-2.0
"""`staging_gate_last_use`: a landed load's side-channel record carries one
past the latest step that used its destination blocks, and a rank may unpack
it from that step on instead of from the step that allocated the blocks.
Off: records and drains are as before. On: every unpack still runs after
every earlier device use of its blocks on every rank (the pipeline
simulation's ordering check), and lagging ranks unpack sooner."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests.offload import test_raiden_side_channel as sc
from tests.offload.test_raiden_staging import _key, _seeded_load
from vllm_torchtpu.offload import raiden_staging as rs
from vllm_torchtpu.offload.staging_channel import StagingSideChannel

channels = sc.channels  # fixture


# -- knob ----------------------------------------------------------------------


def test_parse():
    key = rs.GATE_LAST_USE_KEY
    assert key == "staging_gate_last_use"
    assert rs.parse_gate_last_use({}) is False
    for on in (True, 1, "true", "1"):
        assert rs.parse_gate_last_use({key: on}) is True
    for off in (False, 0, "false", "0", ""):
        assert rs.parse_gate_last_use({key: off}) is False
    with pytest.raises(ValueError):
        rs.parse_gate_last_use({key: "maybe"})


# -- ring ----------------------------------------------------------------------


def test_record_early_gate_defaults_to_gate_and_is_clamped(channels):
    ch = channels(1)
    ch.post(1, 7, [0], [10])
    ch.post(2, 7, [1], [11], early_gate=3)
    ch.post(3, 7, [2], [12], early_gate=9)  # never above the gate
    w = StagingSideChannel.open(ch.name)
    try:
        recs = w.consume(0)
    finally:
        w.close()
    assert [(r.gate, r.early_gate) for r in recs] == [(7, 7), (7, 3), (7, 7)]


# -- scheduler -----------------------------------------------------------------


def _landed_record(sched, store, ch, job_id, keys, blocks, req):
    """Adds a load in the step being built, lands it, posts it; returns the
    record the workers read."""
    sched._staged.add_load_job(job_id, keys, blocks, req)
    sc._build(sched)
    loads = store.calls_named("load")
    store.complete_load(loads[-1].args[0])
    sc._build(sched)
    w = StagingSideChannel.open(ch.name)
    try:
        recs = w.consume(0)
    finally:
        w.close()
    return recs[-1]


def test_knob_off_posts_the_allocation_gate(channels):
    ch = channels(1)
    store, manager, sched = sc._scheduler(4, 1, ch)
    _seeded_load(store, manager, [_key(1)])
    for _ in range(3):
        sc._build(sched, scheduler_output=sc._sched_output(new={"a": [10]}))
    rec = _landed_record(sched, store, ch, 1, [_key(1)], [10], "r")
    assert rec.early_gate == rec.gate
    assert sched._staged.stats["channel_early_gate_parts"] == 0


def test_early_gate_is_one_past_the_last_scheduled_use(channels):
    ch = channels(1)
    store, manager, sched = sc._scheduler(4, 1, ch)
    sched._gl_enable()
    _seeded_load(store, manager, [_key(1)])
    sc._build(sched, scheduler_output=sc._sched_output(new={"a": [10, 11]}))  # 1
    sc._build(sched, scheduler_output=sc._sched_output(scheduled=["a"]))  # 2
    sc._build(sched)  # 3: "a" not scheduled
    sc._build(sched)  # 4
    rec = _landed_record(sched, store, ch, 1, [_key(1)], [11], "r")
    assert rec.gate == 4 and rec.early_gate == 3
    st = sched._staged.stats
    assert st["channel_early_gate_parts"] == 1 and st["channel_early_gate_steps"] == 1


def test_finish_and_cached_blocks_are_stamped(channels):
    """A finished request's blocks are stamped with the step that reports
    the finish; a running request's later blocks join its list."""
    ch = channels(1)
    store, manager, sched = sc._scheduler(4, 1, ch)
    sched._gl_enable()
    so = sc._sched_output(new={"a": [10]})
    sc._build(sched, scheduler_output=so)  # 1
    so = sc._sched_output(scheduled=["a"])
    so.scheduled_cached_reqs = SimpleNamespace(
        req_ids=["a"], new_block_ids=[([12],)], resumed_req_ids=set()
    )
    sc._build(sched, scheduler_output=so)  # 2: block 12 joins "a"
    for _ in range(2):
        sc._build(sched)  # 3, 4
    sc._build(sched, scheduler_output=sc._sched_output(finished=["a"]))  # 5
    assert sched._staged.last_use_of([10]) == 5
    assert sched._staged.last_use_of([12]) == 5
    assert sched._staged.last_use_of([13]) == 0
    assert "a" not in sched._gl_req_blocks


def test_store_packs_of_the_blocks_hold_the_gate(channels):
    """A store pack shipped in the step that allocates the load's blocks
    (a late store of their old contents) keeps the gate at that step."""
    ch = channels(1)
    store, manager, sched = sc._scheduler(4, 1, ch)
    sched._gl_enable()
    for _ in range(3):
        sc._build(sched)
    sched._staged.begin_step(sched._channel_step + 1)
    out = rs.StagedStepOutput()
    out.urgent_packs[999] = ([10], [0])
    sched._staged._note_out_packs(out)
    assert sched._staged.last_use_of([10]) == 4


def test_unseen_request_raises_the_floor(channels):
    ch = channels(1)
    store, manager, sched = sc._scheduler(4, 1, ch)
    sched._gl_enable()
    sc._build(sched)  # 1
    sc._build(sched, scheduler_output=sc._sched_output(scheduled=["ghost"]))  # 2
    assert sched._staged.last_use_of([10]) == 2
    assert sched._staged.stats["channel_gate_floor_raises"] == 1


def test_draft_window_slot_vetoes(channels):
    ch = channels(1)
    store, manager, sched = sc._scheduler(4, 1, ch)
    sched._gl_enable()
    _seeded_load(store, manager, [_key(1)])
    for _ in range(4):
        sc._build(sched)
    pool = SimpleNamespace(is_valid=lambda b: b == 10)
    with patch("vllm_torchtpu.core.draft_window.pool", return_value=pool):
        rec = _landed_record(sched, store, ch, 1, [_key(1)], [10], "r")
    assert rec.early_gate == rec.gate
    assert sched._staged.stats["channel_gate_vetoed_parts"] == 1


def test_spec_needs_side_channel():
    from tests.offload import test_raiden_store_offload as base

    assert base._build_spec({}).gate_last_use is False
    with pytest.raises(ValueError, match="staging_gate_last_use needs"):
        base._build_spec({rs.GATE_LAST_USE_KEY: True})


# -- worker --------------------------------------------------------------------


def test_worker_record_gate():
    conn = sc._chan_worker(0)
    rec = SimpleNamespace(gate=9, early_gate=3, blocks=[10, 11])
    conn._staging.draft_window = None
    assert conn._record_gate(rec) == 3
    assert conn._record_gate(SimpleNamespace(gate=9, early_gate=None, blocks=[1])) == 9
    assert conn._record_gate(SimpleNamespace(gate=9, early_gate=9, blocks=[1])) == 9
    # A rank whose draft map maps one of the blocks waits for the gate.
    host_map = np.full(32, -1, dtype=np.int32)
    conn._staging.draft_window = SimpleNamespace(host_map=host_map)
    assert conn._record_gate(rec) == 3
    host_map[11] = 4
    assert conn._record_gate(rec) == 9


def test_worker_drains_on_the_early_gate(channels):
    ch = channels(1)
    ch.post(5, 6, [0], [40], early_gate=2)
    ch.post(6, 6, [1], [41])  # strict: head of line keeps order
    ch.post(7, 6, [2], [42], early_gate=2)
    conn = sc._chan_worker(0)
    conn._staging.draft_window = None
    with (
        patch(f"{sc._RC}._enqueue_pool_writes"),
        patch(f"{sc._RC}._record_fence_event", return_value="ev"),
        patch(f"{sc._RC}._event_is_retired", return_value=True),
    ):
        conn._connector_metadata = sc._meta(ch.name, 1)
        conn.start_load_kv(None)
        conn._staging.unpack.assert_not_called()
        conn._connector_metadata = sc._meta(ch.name, 2)
        conn.start_load_kv(None)
        # Only the first: the strict record blocks the one behind it.
        conn._staging.unpack.assert_called_once_with([0], [40])
        conn._connector_metadata = sc._meta(ch.name, 6)
        conn.start_load_kv(None)
        assert conn._staging.unpack.call_args.args == ([1, 2], [41, 42])
    conn._chan.close()


# -- multi-rank pipeline simulation ---------------------------------------------


@pytest.mark.parametrize("stages", [1, 2, 4, 8])
def test_pipeline_knob_on_safe(stages):
    """The default scenario (old owner one step before the allocation):
    every ordering check holds with the knob on."""
    sc._simulate(True, stages=stages, gate_last_use=True)


@pytest.mark.parametrize("stages", [4, 8])
def test_pipeline_old_use_unpacks_sooner(stages):
    """The blocks' old owner ran long before the allocation: with the knob
    the lagging ranks unpack, and the job finishes, sooner; still in order."""
    kw = dict(stages=stages, rows=8, n_keys=2, second_job_at=12, touch_at=1)
    _, strict = sc._simulate(True, **kw)
    _, early = sc._simulate(True, gate_last_use=True, **kw)
    assert early[1] == strict[1]
    assert early[2] < strict[2]


def test_pipeline_catches_unreported_use():
    """The ordering check is live for the early gate: a use the scheduler
    was not told about lets a lagging rank unpack before it."""
    kw = dict(
        stages=4, rows=8, n_keys=2, second_job_at=8, touch_at=6, report_finish=False
    )
    sc._simulate(True, gate_last_use=True, **kw)
    with pytest.raises(AssertionError, match="old owner"):
        sc._simulate(True, gate_last_use=True, stamp_touch=False, **kw)


def test_pipeline_catches_gate_without_plus_one():
    """Draining a record in the step of the last use (no +1) puts the unpack
    ahead of that step's forward on the rank: caught."""
    kw = dict(
        stages=4, rows=8, n_keys=2, second_job_at=8, touch_at=6, report_finish=False
    )
    real = rs.StagedTransferScheduler._early_gate

    def no_plus_one(self, part):
        return min(part.gate, self.last_use_of(list(part.device_block_ids)))

    with (
        patch.object(rs.StagedTransferScheduler, "_early_gate", no_plus_one),
        pytest.raises(AssertionError, match="old owner"),
    ):
        sc._simulate(True, gate_last_use=True, **kw)
    assert rs.StagedTransferScheduler._early_gate is real
