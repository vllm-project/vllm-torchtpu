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
"""The fold's order and failure paths under TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane.

The same host decode as test_glm_dcp_fold_samestep (the scheduler-side
connector, its 16 worker ranks and vLLM's KVOutputAggregator), with the lane
programs in place of today's. A lane program exchanges over the four lanes
of a shard, so every rank launches every named load's batches, a rank whose
receive failed included (C9), and a rank reports a load received only after
its own fold's event (C14). No TPU runtime.
"""

from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.request import RequestStatus

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_lanes as gl

from . import test_glm_dcp_fold_samestep as samestep
from .test_glm_dcp_fold_connector import fold_env  # noqa: F401
from .test_glm_dcp_fold_samestep import (
    RANKS,
    _make,
    _one_step,
    assert_cancelled_at,
    finish_before_received,
)
from .test_tpu_connector import _MOD

# The lane fixture's program mock, which _lane_make binds on every rank as its
# push program.
_PROGRAMS: list = []


@pytest.fixture
def lane_patches(fold_env):  # noqa: F811
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "lane")
    # A lane producer advertises its wire form.
    fold_request = samestep._fold_request

    def lane_request(req_id, num_tokens):
        request = fold_request(req_id, num_tokens)
        request.kv_transfer_params["src_dcp_fold_wire"] = "lane"
        return request

    fold_env.setattr(samestep, "_fold_request", lane_request)
    programs = MagicMock(return_value="m")
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(
            gf, "upload_fold_table", side_effect=lambda fold, batches, device: ()
        ),
        patch.object(gf, "fold_program", side_effect=AssertionError("4-copy fold")),
        patch(f"{_MOD}._dynamo_graph_count", return_value=0),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
    ):
        _PROGRAMS[:] = [programs]
        yield programs


def _lane_make(**kwargs):
    decode, patcher = _make(**kwargs)
    for worker in decode.ranks:
        worker._stage3_fold_consts = gl.lane_fold_constants("cpu")
        worker._stage3_fold_lane_mesh = object()
        worker._stage3_fold_push_program = _PROGRAMS[0]
    return decode, patcher


def _fire(decode, step, ranks):
    """Fires the fold events the given ranks recorded in ``step`` (each rank
    records one event a dispatch, in rank order)."""
    events = [event for at, event in decode.events if at == step]
    assert len(events) == RANKS
    for rank in ranks:
        events[rank].fired = True


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_lane_one_rank_failing_to_land(lane_patches, policy):
    decode, patcher = _lane_make(policy=policy)
    try:
        request = decode.admit("r")
        decode.run()
        steps = [2] * RANKS
        steps[5] = 4
        decode.land("r", steps, fail={5})
        decode.run(6)
        if policy == "recompute":
            # The failed rank folds with its lane peers in the step that names
            # the load; the request waits for all sixteen received reports.
            _one_step(decode, "r")
            assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            assert "r" in decode.received
            decode.done("r")
        else:
            # The request finished on the failure: never named, nothing folded.
            assert "r" not in decode.folds
            assert request.status == RequestStatus.FINISHED_ERROR
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_lane_every_rank_failing_is_named_and_folded(lane_patches):
    decode, patcher = _lane_make()
    try:
        decode.admit("r")
        decode.run()
        decode.land("r", [2] * 8 + [3] * 8, fail=set(range(RANKS)))
        decode.run(4)
        # Sixteen ready reports name it; sixteen received reports, each after
        # its rank's fold, end its wait. No plan stays parked.
        _one_step(decode, "r")
        assert decode.sched._stage3_fold_named == 1
        assert "r" in decode.received
        decode.done("r")
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_lane_sixteenth_report_waits_for_every_fold(lane_patches):
    """Fifteen ranks fail early and rank 15 lands late; every rank folds in
    one step, and the received aggregate (which frees scratch and targets)
    completes only once every rank's own fold event has fired."""
    decode, patcher = _lane_make(event_lag=100)
    try:
        decode.admit("r")
        decode.run()
        decode.land("r", [2] * 15 + [4], fail=set(range(15)))
        decode.run(4)
        step = _one_step(decode, "r")
        assert decode.sched._stage3_fold_live_targets
        # Rank 15's fold finishes first; rank 3's has not.
        _fire(decode, step, [15])
        decode.run(2)
        assert "r" not in decode.received
        assert decode.sched._stage3_fold_live_targets
        assert decode.sched._stage3_fold_scratch_held
        _fire(decode, step, [r for r in range(RANKS) if r != 3])
        decode.run(2)
        assert "r" not in decode.received
        _fire(decode, step, [3])
        decode.run(2)
        assert "r" in decode.received
        decode.done("r")
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_lane_abort_of_a_failed_parked_load_releases_it_unnamed(lane_patches):
    decode, patcher = _lane_make()
    try:
        decode.admit("r")
        decode.run()
        # Rank 7 fails; rank 12 never lands, so the load is never named.
        steps = [2] * RANKS
        steps[12] = 99
        decode.land("r", steps, fail={7})
        decode.run(3)
        assert "r" in decode.ranks[7]._stage3_fold_parked
        decode.finish("r")
        decode.run(2)
        assert "r" not in decode.folds
        # Rank 12's receive ends on its cancel, in the first step after the
        # abort.
        assert_cancelled_at(decode, decode.step - 1, [12])
        assert "r" in decode.received
        decode.drain()
        decode.assert_released("r")
    finally:
        patcher.stop()


@pytest.mark.parametrize("path", ["abort", "length", "error"])
def test_lane_load_finished_before_its_received_report_is_cancelled_at_once(
    lane_patches, path
):
    decode, patcher = _lane_make(policy="fail" if path == "error" else "recompute")
    try:
        finish_before_received(decode, path)
        if path == "error":
            # The failed rank keeps its plan for its lane peers' fold, which
            # the finish rules out: the cancels' step releases it unnamed.
            assert "r" in decode.ranks[5]._stage3_fold_parked
        decode.run(1)
        step = decode.step
        assert_cancelled_at(decode, step, range(8, RANKS))
        assert "r" in decode.received
        assert decode.sched._stage3_fold_staging_held == {}
        assert "r" not in decode.folds
        decode.drain()
        assert_cancelled_at(decode, step, range(8, RANKS))
        decode.assert_released("r")
    finally:
        patcher.stop()


def test_lane_smoke_markers_fail_every_rank_or_all_but_the_held_one(lane_patches):
    """The smoke's fault markers on the device: ``foldfailall`` fails the
    landing on every rank, ``foldfailmost`` on every rank but the held one,
    which reports ready late; each failed rank reports the load's whole
    target list, folds with its lane peers and reports received after it."""
    import time

    hooks = {"hold_rank": 15.0, "hold_s": 0.2, "fail_rank": 5.0, "name_delay_s": 0.2}
    decode, patcher = _lane_make(hooks=hooks)
    names = ("a-foldfailall", "b-foldfailmost", "c-foldfail")
    invalid: set[int] = set()
    update = decode._update

    def record_invalid(output):
        invalid.update(output.kv_connector_output.invalid_block_ids or ())
        update(output)

    decode._update = record_invalid
    try:
        for req_id in names:
            decode.admit(req_id)
        decode.run()
        for req_id in names:
            decode.land(req_id, 2)
        decode.run(2)
        failed = {
            req_id: {w.tp_rank for w in decode.ranks if req_id in w._failed_recving}
            for req_id in names
        }
        assert failed == {
            "a-foldfailall": set(range(RANKS)),
            "b-foldfailmost": set(range(RANKS - 1)),
            "c-foldfail": {5},
        }
        for req_id in names:
            assert set(decode.targets[req_id]) <= invalid
        assert "b-foldfailmost" in decode.ranks[15]._stage3_fold_test_held
        assert "b-foldfailmost" not in decode.folds
        _one_step(decode, "a-foldfailall")
        _one_step(decode, "c-foldfail")
        time.sleep(0.25)
        decode.run(3)
        _one_step(decode, "b-foldfailmost")
        for req_id in names:
            decode.done(req_id)
        decode.drain()
        decode.assert_released(*names)
    finally:
        patcher.stop()


def test_state_line_carries_the_allocator_peak_under_the_hbm_account(lane_patches):
    import json

    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.worker import hbm_account

    alloc = {"limit": 100, "in_use": 60, "peak_in_use": 70}
    decode, patcher = _lane_make()
    worker = decode.ranks[3]
    try:
        with (
            patch.object(hbm_account, "enabled", return_value=True),
            patch.object(hbm_account, "allocator_stats", return_value=alloc),
            patch.object(tc.logger, "info") as info,
        ):
            worker._stage3_fold_stats["state_log_t"] = -1e9
            worker._stage3_fold_maybe_log_state()
        line = json.loads(info.call_args.args[1])
        assert line["event"] == "glm_dcp_fold_state"
        assert line["hbm"]["peak_in_use"] == 70 and line["hbm"]["limit"] == 100
        assert line["hbm"]["peak_allocated"] is None
    finally:
        patcher.stop()


def test_scheduler_logs_the_received_aggregate_once(lane_patches):
    import json

    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    decode, patcher = _lane_make()
    try:
        with patch.object(tc.logger, "info") as info:
            decode.admit("r")
            decode.run()
            decode.land("r", 2)
            decode.run(4)
            _one_step(decode, "r")
            decode.done("r")
            decode.drain()
        lines = [
            json.loads(call.args[1])
            for call in info.call_args_list
            if len(call.args) > 1 and '"glm_dcp_fold_received"' in str(call.args[1])
        ]
        assert [line["req_id"] for line in lines] == ["r"]
        assert isinstance(lines[0]["t_us"], int)
        decode.assert_released("r")
    finally:
        patcher.stop()
