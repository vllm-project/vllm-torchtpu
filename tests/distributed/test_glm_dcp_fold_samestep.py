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
"""The GLM DCP fold in one step on every rank (TPU_RAIDEN_GLM_DCP_FOLD).

One fold decode on the host: the scheduler-side connector and its 16 worker
ranks, with vLLM's KVOutputAggregator between them and every rank's native
landing scripted by the test. Each case checks that every rank that landed a
load folds it in the one step whose metadata names it (C9), that the ready
reports' counts drain (C10), and that scratch, targets and every rank's state
are released. A rank cancels the receive of a load whose request finished
while it was live, and the cancel ends that receive at the same poll, as
raiden ends an idle one. No TPU runtime.
"""

import copy
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf

from .test_glm_dcp_fold_connector import (
    _Event,
    _fold_decode,
    _fold_request,
    _patched_scheduler_calls,
    fold_env,  # noqa: F401
)
from .test_glm_dcp_identity import _dcp_worker
from .test_tpu_connector import _MOD

RANKS = 16


def _rank(tp_rank):
    worker = _dcp_worker(is_producer=False, tp_rank=tp_rank, dcp=4, dst_dcp=4)
    worker.vllm_config.cache_config.block_size = 256
    worker._stage3_fold_pools = [MagicMock()]
    worker._stage3_fold_forms = [gf.PoolForm(gf.TOKEN_MAJOR, (256, 128), "uint32")]
    worker._stage3_fold_ptrs = [7]
    worker._stage3_fold_consts = gf.fold_constants(4, "cpu")
    return worker


class _Decode:
    """A fold decode run step by step.

    ``asynchronous`` runs vLLM's batch queue of two: the metadata of step t+1
    is built and executed before the output of step t reaches the scheduler,
    and an abort is processed right before that output, as EngineCore does.
    ``policy`` is the decode's kv_load_failure_policy: under "fail" a load
    whose output carries invalid blocks finishes its request before the
    connector reads that output.
    """

    def __init__(
        self, *, asynchronous=False, policy="recompute", event_lag=0, hooks=None
    ):
        self.sched = _fold_decode()
        self.sched.bind_fold_scratch(list(range(900, 924)))
        self.sched._stage3_fold_hooks = hooks
        self.ranks = [_rank(r) for r in range(RANKS)]
        self.agg = KVOutputAggregator(expected_finished_count=RANKS)
        self.asynchronous = asynchronous
        self.policy = policy
        self.event_lag = event_lag
        self.step = 0
        self.outputs = deque()
        self.finished_since_build: set[str] = set()
        # rank -> step -> [(req_id, "done" | "fail")]
        self.native: dict[int, dict[int, list]] = {r: {} for r in range(RANKS)}
        # req_id -> rank -> metadata step of the fold
        self.folds: dict[str, dict[int, int]] = {}
        self.events: list[tuple[int, _Event]] = []
        self.requests: dict[str, MagicMock] = {}
        self.admitted = 0
        self.targets: dict[str, tuple[int, ...]] = {}
        # rank -> [(step, uuid)] of every receive the rank cancelled
        self.cancels: dict[int, list[tuple[int, int]]] = {r: [] for r in range(RANKS)}
        for worker in self.ranks:
            engine = self._engine(worker)
            worker._poll_finished = self._poller(worker)
            worker._drain_stage3_submit_outcomes = lambda: None
            worker._ensure_raiden_transfer_engine = lambda engine=engine: engine
            worker._submit_stage3_loads = lambda *args, **kwargs: None
            worker._stage3_fold_dispatch = self._spy(worker)
            worker._stage3_fold_hooks = hooks

    def _engine(self, worker):
        """The rank's native manager: a cancel ends the receive at once (its
        terminal is a failure at this step's poll) and drops any landing the
        test scripted for it later."""
        rank = worker.tp_rank
        uuids = worker._stage3_submitted_loads

        def unregister_active_plan(uuid):
            self.cancels[rank].append((self.step, uuid))
            (req_id,) = [r for r, u in uuids.items() if u == uuid]
            for at, entries in self.native[rank].items():
                entries[:] = [e for e in entries if e[0] != req_id]
            self.native[rank].setdefault(self.step, []).append((req_id, "fail"))

        return SimpleNamespace(unregister_active_plan=unregister_active_plan)

    def _poller(self, worker):
        def poll(engine):
            # As _poll_finished: the cancels, then the native terminals.
            worker._cancel_finished_stage3_loads(engine)
            for req_id, kind in self.native[worker.tp_rank].pop(self.step, []):
                if kind == "done":
                    worker._done_recving.add(req_id)
                else:
                    worker._failed_recving.add(req_id)
                    worker._failed_block_ids.update(worker._load_block_ids[req_id])
                worker._stage3_terminal_loads.add(req_id)

        return poll

    def _spy(self, worker):
        dispatch = worker._stage3_fold_dispatch

        def spy(metadata, ended):
            for req_id in worker._stage3_fold_queue:
                assert req_id not in self.folds.get(req_id, {}).get(worker.tp_rank, ())
                self.folds.setdefault(req_id, {})[worker.tp_rank] = metadata.fold_step
            dispatch(metadata, ended)

        return spy

    def _new_event(self, **kwargs):
        del kwargs
        event = _Event()
        event.fired = self.event_lag == 0
        self.events.append((self.step, event))
        return event

    def admit(self, req_id, num_tokens=8 * 1024 + 807, prefix_tokens=2 * 1024):
        """Admits one fold load; its plan reaches every rank with the next
        metadata."""
        request = _fold_request(req_id, num_tokens)
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        self.admitted += 1
        request.kv_transfer_params["uuid"] = 1000 + self.admitted
        base = 50 + 16 * (self.admitted % 8)
        table = list(range(base, base + 9))
        blocks = MagicMock()
        blocks.get_block_ids.return_value = (table,)
        t1, t2 = _patched_scheduler_calls()
        with t1, t2:
            matched, _ = self.sched.get_num_new_matched_tokens(request, prefix_tokens)
            self.sched.update_state_after_alloc(request, blocks, matched)
        self.requests[req_id] = request
        return request

    def land(self, req_id, steps, fail=()):
        """Scripts each rank's native terminal: rank r lands at steps[r]
        (an int for all ranks) or fails there when r is in ``fail``."""
        for r in range(RANKS):
            at = steps if isinstance(steps, int) else steps[r]
            self.native[r].setdefault(at, []).append(
                (req_id, "fail" if r in fail else "done")
            )

    def finish(self, req_id, status=RequestStatus.FINISHED_ABORTED):
        """The request finishes on the scheduler (a client abort, or the fail
        policy); finished_req_ids carry it with the next metadata."""
        request = self.requests[req_id]
        request.status = status
        request.kv_transfer_params["_remote_kv_processed"] = True
        t1, t2 = _patched_scheduler_calls()
        with t1, t2:
            self.sched.request_finished(request, [])
        self.finished_since_build.add(req_id)

    def _submit(self, meta):
        for req_id, load in meta.reqs_to_load.items():
            self.targets[req_id] = tuple(load.fold_target_block_ids)
            for worker in self.ranks:
                uuid = int(load.uuid)
                worker._stage3_fold_ready_owed[req_id] = tc._glm_dcp_fold_ready_key(
                    uuid, req_id
                )
                worker._stage3_submitted_loads[req_id] = uuid
                worker._stage3_controller_accepted.add(req_id)
                worker._load_block_ids[req_id] = list(load.fold_target_block_ids)
                worker._stage3_fold_plans[req_id] = tc._Stage3FoldPlan(
                    groups=tuple(load.fold_groups),
                    targets=tuple(load.fold_target_block_ids),
                    check=False,
                    source_req_id=load.source_req_id,
                    num_tokens=int(load.num_tokens),
                    first_group=0,
                )
                if worker._stage3_probe_lanes and worker.tp_rank not in (
                    worker._stage3_probe_lanes
                ):
                    worker._stage3_tp_submits.add(req_id)
                    worker._stage3_inflight_submits.add(req_id)
                    group = MagicMock()
                    group.broadcast_object.return_value = {req_id: "accepted"}
                    with patch(f"{_MOD}.get_tp_group", return_value=group):
                        worker._sync_stage3_tp_submit_states()

    def _update(self, output):
        kv = output.kv_connector_output
        if self.policy == "fail" and kv.invalid_block_ids:
            for req_id, targets in self.targets.items():
                if set(targets) & kv.invalid_block_ids and (
                    self.requests[req_id].status == RequestStatus.WAITING_FOR_REMOTE_KVS
                ):
                    self.finish(req_id, RequestStatus.FINISHED_ERROR)
        self.sched.update_connector_output(kv)
        self.received |= kv.finished_recving or set()

    def run(self, steps=1, before_update=None):
        """Runs scheduler steps; ``before_update(step)`` runs right before the
        scheduler reads an output (where EngineCore processes aborts)."""
        for _ in range(steps):
            self.step += 1
            meta = self.sched.build_connector_meta(None)
            finished, self.finished_since_build = self.finished_since_build, set()
            self._submit(meta)
            for step, event in self.events:
                if self.step - step >= self.event_lag:
                    event.fired = True
            worker_meta = TPUConnectorMetadata(
                fold_list=list(meta.fold_list),
                fold_step=meta.fold_step,
                fold_group_counts=list(meta.fold_group_counts),
            )
            outputs = []
            for worker in self.ranks:
                worker.process_send_load(worker_meta)
                _, recving = worker.get_finished(set(finished))
                out = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
                out.kv_connector_output = KVConnectorOutput(
                    finished_sending=None,
                    finished_recving=recving or None,
                    invalid_block_ids=worker.get_block_ids_with_load_errors(),
                )
                outputs.append(out)
            self.outputs.append((self.step, self.agg.aggregate(outputs)))
            while len(self.outputs) >= (2 if self.asynchronous else 1):
                step, output = self.outputs.popleft()
                if before_update is not None:
                    before_update(step)
                self._update(output)

    def drain(self, steps=6):
        """Runs until every output has reached the scheduler."""
        self.run(steps)
        while self.outputs:
            self._update(self.outputs.popleft()[1])

    def done(self, req_id):
        """The request leaves the decode after its load (normal finish)."""
        if req_id not in self.finished_since_build and (
            self.requests[req_id].status == RequestStatus.WAITING_FOR_REMOTE_KVS
        ):
            self.finish(req_id, RequestStatus.FINISHED_STOPPED)

    def assert_released(self, *req_ids):
        sched = self.sched
        assert len(sched._stage3_fold_scratch_free) == 24
        assert not sched._stage3_fold_live_targets
        assert not sched._stage3_fold_live_uuids
        assert not sched._stage3_fold_finished
        assert not sched._stage3_fold_names and not sched._stage3_fold_emitted
        assert self.agg._recv_remaining_count == {}
        # What the device check reads from the state lines: every rank sent
        # one report for every load whose reports completed.
        sent = sum(w._stage3_fold_stats["ready_sent"] for w in self.ranks)
        assert sent == RANKS * sched._stage3_fold_ready_complete
        for req_id in req_ids:
            assert req_id in self.received
        for worker in self.ranks:
            for state in (
                worker._stage3_fold_plans,
                worker._stage3_fold_ready_owed,
                worker._stage3_fold_ready_out,
                worker._stage3_fold_parked,
                worker._stage3_fold_ended,
                worker._stage3_fold_probe_wait,
                worker._stage3_fold_queue,
                worker._stage3_fold_inflight,
                worker._load_block_ids,
                worker._stage3_submitted_loads,
                worker._stage3_cancelled_loads,
            ):
                assert not state, (worker.tp_rank, state)


@pytest.fixture
def decode_patches(fold_env):  # noqa: F811
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(
            gf, "upload_fold_table", side_effect=lambda fold, batches, device: ()
        ),
        patch.object(gf, "fold_program", return_value=MagicMock(return_value="m")),
        patch(f"{_MOD}._dynamo_graph_count", return_value=0),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
    ):
        yield fold_env


def _make(**kwargs):
    decode = _Decode(**kwargs)
    decode.received = set()
    patcher = patch(
        f"{_MOD}.torch.tpu.Event", side_effect=decode._new_event, create=True
    )
    patcher.start()
    return decode, patcher


def _one_step(decode, req_id, ranks=None):
    """The one metadata step in which ``ranks`` (all by default) folded the
    load; no other rank folded it."""
    folds = decode.folds.get(req_id, {})
    assert set(folds) == set(range(RANKS) if ranks is None else ranks), sorted(folds)
    assert len(set(folds.values())) == 1, folds
    return next(iter(folds.values()))


def test_ranks_landing_apart_fold_in_the_step_that_names_the_load(decode_patches):
    decode, patcher = _make()
    try:
        decode.admit("r")
        decode.run()  # the load reaches every rank
        # Rank 15 lands six steps after the others.
        decode.land("r", [3] * 15 + [9])
        decode.run(8)
        assert "r" not in decode.folds
        assert all("r" in w._stage3_fold_parked for w in decode.ranks[:15])
        decode.run(3)
        step = _one_step(decode, "r")
        # Named by the first metadata built after the sixteenth report.
        assert step == 10
        assert "r" in decode.received
        decode.done("r")
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_loads_named_together_fold_in_list_order(decode_patches, caplog):
    import json
    import logging

    decode, patcher = _make()
    try:
        for req_id in ("a", "b", "c"):
            decode.admit(req_id)
        decode.run()
        decode.land("a", 2)
        decode.land("b", 2)
        decode.land("c", [2] * 8 + [3] * 8)
        with caplog.at_level(logging.INFO):
            decode.run(4)
        assert _one_step(decode, "a") == _one_step(decode, "b") == 3
        assert _one_step(decode, "c") == 4
        lines = [
            json.loads(r.getMessage())
            for r in caplog.records
            if '"glm_dcp_fold_step"' in r.getMessage()
        ]
        # One line a rank a step that names loads, every rank the same list.
        step3 = [line for line in lines if line["step"] == 3]
        assert len(step3) == RANKS
        assert {tuple(line["named"]) for line in step3} == {("a", "b")}
        assert {line["folded"] for line in step3} == {2}
        for name in ("a", "b", "c"):
            decode.done(name)
        decode.drain()
        decode.assert_released("a", "b", "c")
    finally:
        patcher.stop()


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_one_rank_failing_to_land(decode_patches, policy):
    decode, patcher = _make(policy=policy)
    try:
        request = decode.admit("r")
        decode.run()
        steps = [2] * RANKS
        steps[5] = 4
        decode.land("r", steps, fail={5})
        decode.run(6)
        if policy == "recompute":
            # The fifteen ranks that landed fold it in one step; the failed
            # rank ignores the name. The request waited for all sixteen
            # received reports and is recomputed.
            _one_step(decode, "r", ranks=[r for r in range(RANKS) if r != 5])
            assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            decode.done("r")
        else:
            # The request finished on the failure: never named, nothing folded.
            assert "r" not in decode.folds
            assert request.status == RequestStatus.FINISHED_ERROR
            assert decode.sched._stage3_fold_finished_states["waiting"] == 1
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_every_rank_failing_is_never_named(decode_patches):
    decode, patcher = _make()
    try:
        decode.admit("r")
        decode.run()
        decode.land("r", [2] * 8 + [3] * 8, fail=set(range(RANKS)))
        decode.run(4)
        assert "r" not in decode.folds
        assert decode.sched._stage3_fold_named == 0
        decode.done("r")
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_abort_between_last_ready_and_name_under_the_async_scheduler(decode_patches):
    decode, patcher = _make(asynchronous=True)
    try:
        decode.admit("r")
        decode.run()
        decode.land("r", [3] * 15 + [5])

        def abort_before(step):
            # EngineCore drains its abort queue right before the output of
            # step 5, which carries rank 15's report; step 6 is already
            # scheduled and executing.
            if step == 5:
                assert decode.step == 6
                decode.finish("r")

        decode.run(6, before_update=abort_before)
        assert "r" not in decode.folds
        assert decode.sched._stage3_fold_finished_states["waiting"] == 1
        assert decode.sched._stage3_fold_ready_ignored == 1
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_abort_after_listing_drops_the_load_before_any_metadata(decode_patches):
    decode, patcher = _make()
    try:
        decode.admit("r")
        decode.run()
        decode.land("r", 2)
        decode.run(1)
        assert decode.sched._stage3_fold_names == ["r"]
        decode.finish("r")
        assert decode.sched._stage3_fold_finished_states["listed"] == 1
        decode.drain()
        assert "r" not in decode.folds
        decode.assert_released("r")
    finally:
        patcher.stop()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_abort_in_the_step_that_names_the_load(decode_patches, asynchronous):
    # The fold's event fires two steps after its dispatch, so the abort
    # reaches the ranks while the fold is in flight.
    decode, patcher = _make(asynchronous=asynchronous, event_lag=2)
    try:
        decode.admit("r")
        decode.run()
        decode.land("r", 2)

        while not decode.sched._stage3_fold_emitted:
            decode.run(1)
        named_step = decode.sched._stage3_fold_emitted["r"]
        assert named_step == decode.sched._stage3_fold_meta_step
        # The metadata naming it is built; the abort comes before the next.
        decode.finish("r")
        assert decode.sched._stage3_fold_finished_states["named_this_step"] == 1
        decode.drain(8)
        assert _one_step(decode, "r") == named_step
        decode.assert_released("r")
    finally:
        patcher.stop()


def finish_before_received(decode, path):
    """Admits ``r``, lands it on ranks 0-7 at step 2 while ranks 8-15 wait on
    a producer that never sends, and finishes the request before its received
    aggregate: a client abort, a length stop, or (``error``, under the fail
    policy) rank 5 failing its landing. Returns the request once it finished."""
    request = decode.admit("r")
    decode.run()  # the load reaches every rank
    decode.land("r", [2] * 8 + [99] * 8, fail={5} if path == "error" else set())
    status = {
        "abort": RequestStatus.FINISHED_ABORTED,
        "length": RequestStatus.FINISHED_LENGTH_CAPPED,
    }.get(path)
    while request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        decode.run(1)
        if status is not None and decode.step == 3:
            decode.finish("r", status)
    assert "r" not in decode.received
    # Three groups hold staging on every rank until the received aggregate:
    # four slots a group, or one under the lane wire.
    slots = 3 if tc._raiden_glm_dcp_fold_lane_wire() else 12
    assert decode.sched._stage3_fold_staging_held == {"r": slots}
    assert not any(decode.cancels.values())
    return request


def assert_cancelled_at(decode, step, ranks):
    """Each of ``ranks``, and no other, cancelled the load once, at ``step``."""
    uuid = 1000 + decode.admitted
    assert decode.cancels == {
        r: [(step, uuid)] if r in ranks else [] for r in range(RANKS)
    }


@pytest.mark.parametrize("path", ["abort", "length", "error"])
def test_a_load_finished_before_its_received_report_is_cancelled_at_once(
    decode_patches, path
):
    decode, patcher = _make(policy="fail" if path == "error" else "recompute")
    try:
        finish_before_received(decode, path)
        # The finished ids reach the ranks with the next metadata: every rank
        # whose receive is live cancels it there, and its terminal completes
        # the received aggregate in that step, which frees scratch and staging.
        decode.run(1)
        step = decode.step
        assert_cancelled_at(decode, step, range(8, RANKS))
        assert "r" in decode.received
        assert decode.sched._stage3_fold_staging_held == {}
        assert len(decode.sched._stage3_fold_scratch_free) == 24
        assert "r" not in decode.folds
        decode.drain()
        assert_cancelled_at(decode, step, range(8, RANKS))
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_reused_request_id_starts_a_fresh_count(decode_patches):
    decode, patcher = _make()
    try:
        first = decode.admit("r")
        decode.run()
        # Ten ranks land and report ready, then the request is aborted; the
        # other six report ready and received once their receives end.
        decode.land("r", [2] * 10 + [6] * 6)
        decode.run(2)
        decode.finish("r")
        decode.drain()
        assert "r" not in decode.folds
        decode.assert_released("r")
        # The same request id, a new transfer: named only once all sixteen
        # ranks report the new uuid.
        del decode.requests["r"]
        second = decode.admit("r")
        assert second.kv_transfer_params["uuid"] != first.kv_transfer_params["uuid"]
        decode.run()
        decode.land("r", [decode.step + 1] * 15 + [decode.step + 4])
        decode.run(2)
        assert "r" not in decode.folds
        decode.run(3)
        _one_step(decode, "r")
        decode.done("r")
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_lane_probe_folds_on_the_lanes_and_reports_the_rest(decode_patches):
    decode_patches.setenv("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", "0,1,2,3")
    decode, patcher = _make()
    try:
        decode.admit("r")
        decode.run()
        # Nothing lands on ranks 4..15; they reported ready on acceptance.
        for r in range(4):
            decode.native[r].setdefault(3, []).append(("r", "done"))
        decode.run(3)
        _one_step(decode, "r", ranks=range(4))
        assert "r" in decode.received
        decode.done("r")
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


# ---------------------------------------------------------------------------
# The pieces, one at a time.
# ---------------------------------------------------------------------------


def test_scheduler_strips_ready_reports_before_vllm_reads_the_set(
    fold_env,  # noqa: F811
):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_live_targets["r"] = frozenset({50})
    decode._stage3_fold_live_uuids["r"] = 7
    finished = {
        tc._glm_dcp_fold_ready_key(7, "r"),
        # A stale uuid of a reused request id, and a load the scheduler does
        # not know: both ignored.
        tc._glm_dcp_fold_ready_key(6, "r"),
        tc._glm_dcp_fold_ready_key(9, "x"),
        "other",
    }
    output = SimpleNamespace(finished_sending=None, finished_recving=finished)
    decode.update_connector_output(output)
    assert output.finished_recving == {"other"}
    assert decode._stage3_fold_names == ["r"]
    assert decode._stage3_fold_ready_ignored == 2
    meta = decode.build_connector_meta(None)
    assert meta.fold_list == ["r"] and meta.fold_step == 1
    assert decode._stage3_fold_emitted == {"r": 1}
    assert decode.build_connector_meta(None).fold_list == []


def test_scheduler_ignores_the_ready_report_of_a_finished_load(fold_env):  # noqa: F811
    decode = _fold_decode()
    decode._stage3_fold_live_targets["r"] = frozenset({50})
    decode._stage3_fold_live_uuids["r"] = 7
    decode._stage3_fold_mark_finished("r")
    output = SimpleNamespace(
        finished_sending=None, finished_recving={tc._glm_dcp_fold_ready_key(7, "r")}
    )
    decode.update_connector_output(output)
    assert not output.finished_recving
    assert decode._stage3_fold_names == []
    assert decode.build_connector_meta(None).fold_list == []


def test_worker_named_a_load_it_neither_landed_nor_ended_raises(fold_env):  # noqa: F811
    worker = _rank(3)
    worker._stage3_fold_plans["r"] = MagicMock()  # submitted, not landed
    with pytest.raises(RuntimeError, match="neither landed nor ended"):
        worker._stage3_fold_take_named(TPUConnectorMetadata(fold_list=["r"]))


def test_worker_reports_a_load_rejected_at_submit_ready_once(fold_env):  # noqa: F811
    worker = _rank(3)
    worker._raiden_work_unit = MagicMock()
    meta = TPUConnectorMetadata()
    meta.reqs_to_load["r"] = LoadMeta(
        uuid=41,
        source_req_id="src-r",
        local_block_ids=[4, 5, 6, 7],
        num_tokens=4096,
        src_controller_address="p:27000",
        src_job_name="prefill",
        src_engine_id="producer",
        src_data_replica_idx=0,
        src_parallelism=16,
        fold_groups=(((4, 5, 6, 7), (4, 5, 6, 7)),),
        fold_target_block_ids=(4, 5, 6, 7),
    )
    with (
        patch.object(worker, "_require_stage3_controller", return_value=(None, "a")),
        patch.object(worker, "_stage3_sharded_consumer", return_value=False),
        patch.object(
            worker, "_bind_stage3_request_ids", side_effect=ValueError("bound")
        ),
    ):
        worker._submit_stage3_loads(meta, MagicMock())
    assert worker._stage3_fold_ready_owed == {"r": tc._glm_dcp_fold_ready_key(41, "r")}
    worker._stage3_fold_poll(set())
    assert worker._stage3_fold_ready_out == {tc._glm_dcp_fold_ready_key(41, "r")}
    assert worker._stage3_fold_ended == {"r"} and not worker._stage3_fold_ready_owed


def test_fold_consumer_refuses_a_multi_connector(fold_env):  # noqa: F811
    cfg = MagicMock()
    cfg.kv_transfer_config.kv_connector = "TPUMultiConnector"
    cfg.kv_transfer_config.is_kv_consumer = True
    cfg.kv_transfer_config.is_kv_producer = False
    with pytest.raises(ValueError, match="only KV connector"):
        tc.glm_dcp_fold_scheduler_reserve(cfg, MagicMock(num_blocks=100))
    # A producer under a MultiConnector (the prefill's CPU tier) is fine.
    cfg.kv_transfer_config.is_kv_consumer = False
    kv = MagicMock(num_blocks=100)
    assert tc.glm_dcp_fold_scheduler_reserve(cfg, kv) == (kv, ())


def test_smoke_settings_come_from_the_kv_transfer_config(fold_env):  # noqa: F811
    cfg = MagicMock()
    cfg.kv_transfer_config.kv_connector_extra_config = {}
    assert tc._glm_dcp_fold_test_hooks(cfg) is None
    assert not tc._glm_dcp_fold_check_selected(cfg, "src-r")
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "glm_dcp_fold_smoke": {"check_every": 1, "test": {"hold_s": 0.2}}
    }
    assert tc._glm_dcp_fold_check_selected(cfg, "src-r")
    hooks = tc._glm_dcp_fold_test_hooks(cfg)
    assert hooks == {
        "hold_rank": 15.0,
        "hold_s": 0.2,
        "fail_rank": 5.0,
        "name_delay_s": 10.0,
    }


def test_smoke_hooks_fail_hold_and_delay_one_load_each(decode_patches):
    import time

    hooks = {"hold_rank": 15.0, "hold_s": 0.2, "fail_rank": 5.0, "name_delay_s": 0.2}
    decode, patcher = _make(hooks=hooks)
    try:
        for req_id in ("x-foldfail", "y-foldhold", "z-foldnamedelay"):
            decode.admit(req_id)
        decode.run()
        for req_id in ("x-foldfail", "y-foldhold", "z-foldnamedelay"):
            decode.land(req_id, 2)
        decode.run(2)
        # Rank 5 failed x: it reported x received with invalid blocks and the
        # fifteen others fold x in one step.
        _one_step(decode, "x-foldfail", ranks=[r for r in range(RANKS) if r != 5])
        # Rank 15 holds y's ready report; z waits for its delay.
        assert "y-foldhold" in decode.ranks[15]._stage3_fold_test_held
        assert "y-foldhold" not in decode.folds
        assert "z-foldnamedelay" in decode.sched._stage3_fold_name_wait
        time.sleep(0.25)
        decode.run(3)
        _one_step(decode, "y-foldhold")
        _one_step(decode, "z-foldnamedelay")
        for req_id in ("x-foldfail", "y-foldhold", "z-foldnamedelay"):
            decode.done(req_id)
        decode.drain()
        decode.assert_released("x-foldfail", "y-foldhold", "z-foldnamedelay")
    finally:
        patcher.stop()


def test_smoke_scheduler_aborts_at_the_last_ready_report_and_the_name(
    fold_env,  # noqa: F811
):
    from vllm.v1.engine import FinishReason

    from vllm_torchtpu.core import glm_dcp_fold_scheduler as gfs

    finished = []

    class _Base:
        max_num_running_reqs = 4

        def schedule(self, *args, **kwargs):
            meta = TPUConnectorMetadata(fold_list=["a-foldnameabort", "b"])
            return SimpleNamespace(kv_connector_metadata=meta)

        def update_from_output(self, scheduler_output, model_runner_output):
            return {}

        def finish_requests(self, req_ids, status):
            assert status == RequestStatus.FINISHED_ABORTED
            finished.extend(req_ids)
            return [
                SimpleNamespace(
                    client_index=0,
                    request_id=r,
                    get_finished_reason=lambda: FinishReason.ABORT,
                    take_events=lambda: None,
                    trace_headers=None,
                )
                for r in req_ids
            ]

    class _Scheduler(gfs._GlmDcpFoldMixin, _Base):
        pass

    scheduler = object.__new__(_Scheduler)
    scheduler._fold_test_aborts = True
    scheduler._fold_test_outputs = []
    scheduler.schedule()
    assert finished == ["a-foldnameabort"]
    kv = KVConnectorOutput(
        finished_recving={
            tc._glm_dcp_fold_ready_key(3, "c-foldreadyabort"),
            tc._glm_dcp_fold_ready_key(4, "d"),
        }
    )
    outputs = scheduler.update_from_output(
        None, SimpleNamespace(kv_connector_output=kv)
    )
    assert finished == ["a-foldnameabort", "c-foldreadyabort"]
    assert [o.request_id for o in outputs[0].outputs] == [
        "a-foldnameabort",
        "c-foldreadyabort",
    ]
    assert {o.finish_reason for o in outputs[0].outputs} == {FinishReason.ABORT}
