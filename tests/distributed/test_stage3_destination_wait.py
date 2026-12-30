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
"""Stage-3 consumer destination-wait tests."""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    LoadMeta,
    TPUConnectorMetadata,
)

from .test_tpu_connector import (
    _MOD,
    _FakeRaidenEngine,
    _flush_stage3_submits,
    _make_raiden_worker,
)

ADDR = "prefill-controller.test:27000"


def _meta(uuid, src, blocks, **kw):
    return LoadMeta(
        uuid=uuid,
        source_req_id=src,
        local_block_ids=list(blocks),
        num_tokens=2048,
        src_controller_address=ADDR,
        src_job_name="prefill",
        src_engine_id="producer-engine",
        src_data_replica_idx=0,
        src_parallelism=8,
        **kw,
    )


def _md(**loads):
    md = TPUConnectorMetadata()
    for dest, meta in loads.items():
        md.reqs_to_load[dest] = meta
    return md


class _Rig:
    def __init__(self, tp_rank=0, no_room=(), budget=150.0):
        self.worker = w = _make_raiden_worker(
            is_producer=False, tp_rank=tp_rank, tp_size=2, block_size=1024
        )
        w._raiden_work_unit = MagicMock()
        w._raiden_transfer_engine = self.engine = _FakeRaidenEngine()
        self.engine.poll_results = []
        self.facade = MagicMock()
        self.facade.start_transfer.return_value = True
        self.facade.cancel_request_blocks_if_unclaimed.return_value = True
        w._stage3_source_facades[ADDR] = self.facade
        self.no_room = set(no_room)
        self.budget = budget
        self.group = SimpleNamespace(
            world_size=2,
            cpu_group=object(),
            broadcast_object=lambda obj, src: obj,
        )

    @contextlib.contextmanager
    def env(self):
        w = self.worker

        def reserve_dest(dest, meta, tp_group):
            return meta.source_req_id not in self.no_room

        with (
            patch(f"{_MOD}.tpu_envs.TPU_KV_RESHARD_TRANSPORT", "raiden", create=True),
            patch(
                f"{_MOD}.dist_utils.get_p2p_wait_pull_timeout",
                return_value=2 * self.budget,
            ),
            patch(f"{_MOD}.get_tp_group", return_value=self.group),
            patch.object(w, "_stage3_tp_group", return_value=self.group),
            patch(
                "torch.distributed.all_reduce",
                side_effect=lambda t, op=None, group=None: None,
            ),
            patch.object(
                w,
                "_require_stage3_controller",
                return_value=(MagicMock(), "10.0.0.2:28000"),
            ),
            patch.object(w, "_stage3_source_work_units", return_value=["src-unit-0"]),
            patch.object(
                w,
                "_raiden_destination_work_units",
                return_value=["dst-unit-0", "dst-unit-1"],
            ),
            patch.object(w, "_raiden_hbm_memory_type", return_value=3),
            patch.object(w, "_stage3_reserve_destination", side_effect=reserve_dest),
        ):
            yield

    def step(self, md):
        self.worker._submit_stage3_loads(md, self.engine)


@pytest.mark.parametrize("batched", [False, True])
def test_destination_wait_park_redrive_and_expire(batched):
    """Exercise destination-wait park, re-drive submit, and expiry failure."""
    now = [1000.0]
    rig = _Rig(no_room={"sWait", "sExpire"}, budget=10.0)
    w = rig.worker

    seen_reduced_free: list[torch.Tensor | None] = []
    ar_calls = 0

    def reserve_reduced(meta, reduced_free):
        seen_reduced_free.append(reduced_free)
        return meta.source_req_id not in rig.no_room

    def reserve_dest_spy(dest, meta, tp_group):
        return meta.source_req_id not in rig.no_room

    seen_ops: list[object] = []

    def fake_all_reduce(t, op=None, group=None):
        nonlocal ar_calls
        ar_calls += 1
        seen_ops.append(op)
        assert op == torch.distributed.ReduceOp.MIN

    with (
        rig.env(),
        patch(f"{_MOD}.time.time", side_effect=lambda: now[0]),
        patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        patch.object(
            w, "_stage3_reserve_destination", side_effect=reserve_dest_spy
        ) as mock_res_dest,
        patch.object(w, "_stage3_batched_admission_enabled", return_value=batched),
        patch.object(
            w,
            "_stage3_admission_free_map",
            side_effect=lambda: torch.ones(4, dtype=torch.int32),
        ),
        patch.object(
            w, "_stage3_reserve_destination_reduced", side_effect=reserve_reduced
        ) as mock_res_red,
    ):
        # 1. Both loads have no room -> parked in _stage3_destination_waits.
        rig.step(_md(dW=_meta(71, "sWait", [1]), dE=_meta(72, "sExpire", [2])))
        _flush_stage3_submits(w)
        assert set(w._stage3_destination_waits) == {"dW", "dE"}
        assert rig.facade.start_transfer.call_count == 0
        assert not w._failed_recving
        if batched:
            assert mock_res_dest.call_count == 0
            assert mock_res_red.call_count == 2
            assert all(rf is not None for rf in seen_reduced_free)
            assert ar_calls == 1
        else:
            assert mock_res_dest.call_count == 2
            assert mock_res_red.call_count == 0
            assert ar_calls == 2

        # 2. Room opens for sWait; re-driven on next pass and submitted.
        rig.no_room.discard("sWait")
        now[0] += 5.0
        rig.step(_md())
        _flush_stage3_submits(w)
        assert "dW" not in w._stage3_destination_waits
        assert "dE" in w._stage3_destination_waits
        assert rig.facade.start_transfer.call_count == 1
        assert "dW" in w._stage3_submitted_loads
        assert not w._failed_recving

        # 3. Budget expires for sExpire -> fails and releases producer.
        now[0] += 10.0
        rig.step(_md())
        _flush_stage3_submits(w)
        assert "dE" not in w._stage3_destination_waits
        assert "dE" in w._failed_recving
        assert rig.facade.cancel_request_blocks_if_unclaimed.call_count == 1
        assert seen_ops == [torch.distributed.ReduceOp.MIN] * ar_calls


@pytest.mark.parametrize("batched", [False, True])
def test_destination_wait_disagreeing_rank_expires_all(batched):
    """If any TP rank reports expiry via MIN reduction, the load expires."""
    now = [1000.0]
    rig = _Rig(no_room={"sExpire"}, budget=10.0)
    w = rig.worker
    peer_expired = False

    def fake_all_reduce(t, op=None, group=None):
        assert op == torch.distributed.ReduceOp.MIN
        if peer_expired:
            t[-1] = 0

    with (
        rig.env(),
        patch(f"{_MOD}.time.time", side_effect=lambda: now[0]),
        patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        patch.object(w, "_stage3_batched_admission_enabled", return_value=batched),
        patch.object(
            w,
            "_stage3_admission_free_map",
            side_effect=lambda: torch.ones(4, dtype=torch.int32),
        ),
        patch.object(w, "_stage3_reserve_destination_reduced", return_value=False),
    ):
        rig.step(_md(dE=_meta(73, "sExpire", [1])))
        _flush_stage3_submits(w)
        assert "dE" in w._stage3_destination_waits
        assert not w._failed_recving

        # Local rank is still well before budget (1005 < 1010), but peer is expired.
        now[0] += 5.0
        peer_expired = True
        rig.step(_md())
        _flush_stage3_submits(w)
        assert "dE" not in w._stage3_destination_waits
        assert "dE" in w._failed_recving
        assert rig.facade.cancel_request_blocks_if_unclaimed.call_count == 1


def test_destination_wait_synchronous_fails_immediately():
    """Synchronous inline loads must not park across steps when no room exists."""
    rig = _Rig(no_room={"sSync"}, budget=10.0)
    w = rig.worker
    with rig.env():
        w._submit_stage3_loads(_md(dS=_meta(81, "sSync", [1])), rig.engine, True)
    assert "dS" not in w._stage3_destination_waits
    assert "dS" in w._failed_recving
    assert rig.facade.start_transfer.call_count == 0
    assert rig.facade.cancel_request_blocks_if_unclaimed.call_count == 1


def test_destination_wait_abort_while_parked_cleanup():
    """Aborting a parked load removes it from waits and releases producer."""
    rig = _Rig(no_room={"sAbort"}, budget=10.0)
    w = rig.worker
    with (
        rig.env(),
        patch.object(w, "_stage3_finish_destination") as mock_finish_dest,
    ):
        rig.step(_md(dA=_meta(82, "sAbort", [1])))
        _flush_stage3_submits(w)
        assert "dA" in w._stage3_destination_waits

        _, done_recving = w.get_finished({"dA"})
        assert "dA" not in w._stage3_destination_waits
        assert done_recving is not None and "dA" in done_recving
        mock_finish_dest.assert_called_once_with("dA", False)
        _flush_stage3_submits(w)
        assert rig.facade.cancel_request_blocks_if_unclaimed.call_count == 1

        # Next step must not re-drive the aborted load even if room opens.
        rig.no_room.discard("sAbort")
        rig.step(_md())
        _flush_stage3_submits(w)
        assert rig.facade.start_transfer.call_count == 0


@pytest.mark.parametrize("report_completion", [False, True])
def test_inline_load_settles_destination_once(report_completion):
    """A landed inline load settles ok=True exactly once, reported or not;
    failed, timed-out, and release-only loads never settle ok=True."""
    rig = _Rig(budget=10.0)
    w = rig.worker
    md = _md(
        dOk=_meta(91, "sOk", [1]),
        dFail=_meta(92, "sFail", [2]),
        dTimeout=_meta(93, "sTimeout", [3]),
        dRelease=_meta(94, "sRelease", [4], release_only=True),
    )
    settled: list[tuple[str, bool]] = []

    def land(_req_ids):
        # Stand-in for _submit_stage3_loads accepting every non-release load.
        for req_id in ("dOk", "dFail", "dTimeout"):
            w._stage3_submitted_loads[req_id] = md.reqs_to_load[req_id].uuid
            w._stage3_submitted_load_metas[req_id] = md.reqs_to_load[req_id]
        w._done_recving.update({"dOk", "dRelease"})
        w._failed_recving.add("dFail")

    with (
        rig.env(),
        patch.object(w, "_submit_stage3_loads"),
        patch.object(w, "_wait_for_recving", side_effect=land),
        patch.object(
            w,
            "_stage3_finish_destination",
            side_effect=lambda req_id, ok: settled.append((req_id, ok)),
        ),
    ):
        w.process_send_load(
            md, wait_for_completion=True, report_completion=report_completion
        )
        w.get_finished()

    assert [s for s in settled if s[1]] == [("dOk", True)]
