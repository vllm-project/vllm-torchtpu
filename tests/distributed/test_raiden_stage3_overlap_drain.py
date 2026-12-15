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
"""CPU tests for TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN.

With the knob on, a packed Stage-3 decode consumer drains its pending loads
once per forward step, from the runner, after the forward is dispatched;
the pre-forward drain in start_load and the drain in get_finished are
skipped for that step. Off, both drains run as before.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from tests.distributed.raiden_test_utils import minimax_m3_vllm_config
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging as ps
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    TAG_MM3_PACKED,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
    TPURaidenConnectorWorker,
    _Stage3LoadMeta,
    _Stage3PendingSubmit,
)
from vllm_torchtpu.offload.raiden_staging import StagingRows

_KNOB = "TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN"


def _configure_env(monkeypatch, overlap: bool) -> None:
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
    monkeypatch.delenv("TPU_RAIDEN_INLINE_LOAD", raising=False)
    if overlap:
        monkeypatch.setenv(_KNOB, "1")
    else:
        monkeypatch.delenv(_KNOB, raising=False)


def _load_meta(src_id: str, uuid: int, blocks: list[int]) -> _Stage3LoadMeta:
    return _Stage3LoadMeta(
        uuid=uuid,
        source_req_id=src_id,
        local_block_ids=blocks,
        num_tokens=len(blocks) * 512,
        src_controller_address="10.0.0.1:47700",
        src_job_name="prefill",
        src_engine_id="prefill-engine",
        src_data_replica_idx=0,
        src_parallelism=1,
        skip_tokens=0,
    )


class _Consumer:
    """A TP1 packed consumer with the controller RPCs and the device faked."""

    def __init__(self, monkeypatch) -> None:
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=False, tp_size=1, packed_staging_rows=4)
        )
        worker.tp_rank = 0
        worker.tp_size = 1
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "dst-unit-0"
        worker._raiden_controller_address = "10.0.0.2:47700"
        worker._raiden_controller_facade = MagicMock()
        self.engine = MagicMock()
        self.engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = self.engine
        worker._stage3_source_facades["10.0.0.1:47700"] = MagicMock()
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _m: ["src-unit-0"]
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: None)
        self.packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["pool0"]),
            rows=StagingRows(4),
        )
        worker._stage3_packed = self.packed
        monkeypatch.setattr(ps, "synchronize_tensors", lambda pools, wait=True: None)
        self.fence_retired = False
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt")
        monkeypatch.setattr(ps, "event_is_retired", lambda _e: self.fence_retired)

        self.dispatched: list[tuple[str, list[int]]] = []

        def _dispatch(pending: _Stage3PendingSubmit, synchronous: bool = False):
            self.dispatched.append(
                (pending.destination_req_id, list(pending.transfer_blocks or []))
            )
            worker._stage3_controller_accepted.add(pending.destination_req_id)

        monkeypatch.setattr(worker, "_dispatch_stage3_load_submit", _dispatch)
        self.released: list[str] = []
        monkeypatch.setattr(
            worker,
            "_stage3_release_producer_registration",
            lambda req_id, _m, synchronous=False: self.released.append(req_id),
        )
        self.drains = 0
        real_drain = worker._drain_stage3_packed_pending_loads

        def _counting_drain(**kw):
            self.drains += 1
            return real_drain(**kw)

        monkeypatch.setattr(worker, "_drain_stage3_packed_pending_loads", _counting_drain)
        self.worker = worker

    def step(
        self,
        loads: dict[str, _Stage3LoadMeta] | None = None,
        finished: set[str] | None = None,
        landed: list[str] | None = None,
        failed: list[str] | None = None,
        forward: bool = True,
    ) -> set[str]:
        """One scheduler step in the runner's call order."""
        meta: Any = TPUConnectorMetadata()
        for req_id, m in (loads or {}).items():
            meta.reqs_to_load[req_id] = m
        self.worker.process_send_load(meta)
        if forward:
            # tpu_runner._sample_tokens: forward in flight, before the wait.
            self.worker.overlap_stage3_load_drain(set(finished or ()))
        self.engine.poll_stats.return_value = ([], list(landed or []), list(failed or []))
        _, done_recving = self.worker.get_finished(finished_req_ids=set(finished or ()))
        self.engine.poll_stats.return_value = ([], [], [])
        return done_recving

    def snapshot(self) -> dict[str, Any]:
        return {
            "dispatched": list(self.dispatched),
            "recv_rows": dict(self.packed.recv_rows),
            "pending": [r for r, _, _ in self.packed.pending_loads],
            "free": self.packed.rows.num_free,
            "released": list(self.released),
            "terminal": set(self.worker._stage3_terminal_loads),
        }


def _script(c: _Consumer) -> list[dict[str, Any]]:
    """Admission, row backpressure, abort while queued, unpack and fence
    retirement. Returns a snapshot after each step."""
    out = []
    done1 = c.step(
        loads={
            "reqA": _load_meta("srcA", 201, [50, 51, 52]),
            "reqB": _load_meta("srcB", 202, [60, 61, 62]),
            "reqC": _load_meta("srcC", 203, [70, 71]),
        },
    )
    out.append({**c.snapshot(), "done": done1})
    # reqC is aborted while it waits for rows; reqA lands.
    done2 = c.step(finished={"reqC"}, landed=["srcA"])
    out.append({**c.snapshot(), "done": done2})
    # reqA's unpack fence retires: its rows return and reqB is dispatched.
    c.fence_retired = True
    done3 = c.step()
    out.append({**c.snapshot(), "done": done3})
    return out


class TestOverlapLoadDrain:
    def test_knob_off_overlap_hook_is_a_noop(self, monkeypatch):
        _configure_env(monkeypatch, overlap=False)
        c = _Consumer(monkeypatch)
        c.packed.pending_loads.append(("reqX", _load_meta("srcX", 1, [1]), False))
        c.worker._load_block_ids["reqX"] = [1]
        c.worker.overlap_stage3_load_drain(set())
        assert c.drains == 0
        assert c.dispatched == []
        assert c.worker._stage3_load_drained_this_step is False

    def test_knob_off_drains_before_forward_and_in_get_finished(self, monkeypatch):
        _configure_env(monkeypatch, overlap=False)
        c = _Consumer(monkeypatch)
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["reqA"] = _load_meta("srcA", 201, [50, 51])
        c.worker.process_send_load(meta)
        # Dispatched before the forward, as before.
        assert c.drains == 1
        assert [r for r, _ in c.dispatched] == ["reqA"]
        c.worker.overlap_stage3_load_drain(set())
        c.worker.get_finished(finished_req_ids=set())
        assert c.drains == 2

    def test_knob_on_one_drain_per_step_after_forward(self, monkeypatch):
        _configure_env(monkeypatch, overlap=True)
        c = _Consumer(monkeypatch)
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["reqA"] = _load_meta("srcA", 201, [50, 51])
        c.worker.process_send_load(meta)
        # Nothing is dispatched before the forward.
        assert c.drains == 0
        assert c.dispatched == []
        assert [r for r, _, _ in c.packed.pending_loads] == ["reqA"]
        c.worker.overlap_stage3_load_drain(set())
        assert c.drains == 1
        assert [r for r, _ in c.dispatched] == ["reqA"]
        c.worker.get_finished(finished_req_ids=set())
        assert c.drains == 1
        assert c.worker._stage3_load_drained_this_step is False
        # The next step drains again.
        c.step()
        assert c.drains == 2

    def test_knob_on_no_forward_step_drains_in_get_finished(self, monkeypatch):
        _configure_env(monkeypatch, overlap=True)
        c = _Consumer(monkeypatch)
        c.step(loads={"reqA": _load_meta("srcA", 201, [50, 51])}, forward=False)
        assert c.drains == 1
        assert [r for r, _ in c.dispatched] == ["reqA"]

    def test_knob_on_matches_knob_off_rows_order_and_aborts(self, monkeypatch):
        _configure_env(monkeypatch, overlap=False)
        off = _script(_Consumer(monkeypatch))
        _configure_env(monkeypatch, overlap=True)
        on = _script(_Consumer(monkeypatch))
        assert on == off
        # Sanity on the shared outcome.
        assert [r for r, _ in on[-1]["dispatched"]] == ["reqA", "reqB"]
        assert "reqC" in on[1]["done"] and "reqA" in on[1]["done"]
        assert on[1]["released"] == ["reqC"]
        assert on[-1]["free"] == 1
        assert on[-1]["pending"] == []

    def test_knob_on_abort_reports_failure_once(self, monkeypatch):
        _configure_env(monkeypatch, overlap=True)
        c = _Consumer(monkeypatch)
        # Fill the rows so reqQ stays queued.
        c.step(loads={"reqA": _load_meta("srcA", 201, [1, 2, 3, 4])})
        c.step(loads={"reqQ": _load_meta("srcQ", 202, [5, 6])})
        assert [r for r, _, _ in c.packed.pending_loads] == ["reqQ"]
        meta: Any = TPUConnectorMetadata()
        c.worker.process_send_load(meta)
        c.worker.overlap_stage3_load_drain({"reqQ"})
        # The drop ran in the overlap drain, before get_finished.
        assert "reqQ" in c.worker._failed_recving
        assert c.released == ["reqQ"]
        results = c.worker.get_transfer_results(finished_req_ids={"reqQ"})
        assert "reqQ" in results.finished_recving
        assert "reqQ" in results.failed_recving
        # Released exactly once, cleaned up, and not reported again.
        assert c.released == ["reqQ"]
        assert "reqQ" not in c.worker._load_block_ids
        assert "reqQ" not in c.worker._stage3_terminal_loads
        assert c.packed.pending_loads == type(c.packed.pending_loads)()
        assert "reqQ" not in c.step()

    def test_knob_on_native_failure_rows_return(self, monkeypatch):
        _configure_env(monkeypatch, overlap=True)
        c = _Consumer(monkeypatch)
        c.step(loads={"reqA": _load_meta("srcA", 201, [1, 2, 3])})
        assert c.packed.rows.num_free == 1
        c.step(failed=["srcA"])
        # The retirement is recorded by get_finished's poll and is synced by
        # the next step's drain, one step later than with the knob off.
        c.step()
        assert "reqA" not in c.packed.recv_rows
        assert c.packed.rows.num_free == 4

    def test_inline_load_keeps_in_step_drain(self, monkeypatch):
        _configure_env(monkeypatch, overlap=True)
        monkeypatch.setenv("TPU_RAIDEN_INLINE_LOAD", "1")
        c = _Consumer(monkeypatch)
        c.worker.overlap_stage3_load_drain(set())
        assert c.drains == 0
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["reqA"] = _load_meta("srcA", 201, [50])
        c.worker._submit_stage3_loads(meta, c.engine, synchronous=False)
        assert c.drains == 1

    def test_synchronous_submit_keeps_in_step_drain(self, monkeypatch):
        _configure_env(monkeypatch, overlap=True)
        c = _Consumer(monkeypatch)
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["reqA"] = _load_meta("srcA", 201, [50])
        c.worker._submit_stage3_loads(meta, c.engine, synchronous=True)
        assert c.drains >= 1
        assert [r for r, _ in c.dispatched] == ["reqA"]


class TestOverlapLoadDrainTpLockstep:
    def test_two_ranks_issue_the_same_collectives_in_the_same_order(
        self, monkeypatch
    ):
        _configure_env(monkeypatch, overlap=True)
        cfg = minimax_m3_vllm_config(
            is_producer=False, tp_size=2, dcp_size=2, packed_staging_rows=4
        )
        calls: dict[int, list[str]] = {0: [], 1: []}
        payload: dict[str, Any] = {}

        def _make(rank: int, rows_obj: Any) -> TPURaidenConnectorWorker:
            monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: rank)
            monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 2)
            w = TPURaidenConnectorWorker(cfg)
            w.tp_rank = rank
            w.tp_size = 2
            w._raiden_work_unit = f"dst-unit-{rank}"
            w._raiden_controller_address = "10.0.0.2:47700"
            w._raiden_controller_facade = MagicMock()
            w._stage3_packed = PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=MagicMock(pools=["pool0"]),
                rows=rows_obj,
            )

            def _bcast(obj, src=0):
                calls[rank].append("broadcast")
                if rank == 0:
                    payload["d"] = obj
                    return obj
                return payload["d"]

            group = SimpleNamespace(world_size=2, cpu_group=f"cpu{rank}")
            group.broadcast_object = _bcast
            monkeypatch.setattr(w, "_stage3_tp_group", lambda: group)
            monkeypatch.setattr(
                w,
                "_dispatch_one_stage3_load",
                lambda **kw: calls[rank].append(f"dispatch:{kw['destination_req_id']}"),
            )
            monkeypatch.setattr(
                w,
                "_stage3_release_producer_registration",
                lambda *a, **k: None,
            )
            return w

        def _all_gather(out, obj, group=None):
            rank = 0 if group == "cpu0" else 1
            calls[rank].append("all_gather")
            for i in range(len(out)):
                out[i] = dict(obj)

        monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather)
        w0 = _make(0, StagingRows(4))
        forbidden = MagicMock()
        forbidden.take.side_effect = AssertionError("rank 1 called take()")
        forbidden.give.side_effect = AssertionError("rank 1 called give()")
        w1 = _make(1, forbidden)

        for w in (w0, w1):
            assert w._stage3_packed is not None
            for req_id, uuid, blocks in [("r1", 1, [1, 2]), ("r2", 2, [3, 4])]:
                meta = _load_meta(f"src-{req_id}", uuid, blocks)
                w._load_block_ids[req_id] = list(blocks)
                w._stage3_submitted_load_metas[req_id] = meta
                w._stage3_packed.pending_loads.append((req_id, meta, False))
            w._stage3_packed.recv_rows["old"] = [9]

        for w in (w0, w1):
            w.overlap_stage3_load_drain({"r2"})
        assert calls[0] == calls[1]
        assert calls[0] == ["all_gather", "broadcast", "dispatch:r1"]
        assert w0._stage3_packed.recv_rows == w1._stage3_packed.recv_rows
        assert w0._failed_recving == w1._failed_recving == {"r2"}
        assert w0._stage3_load_drained_this_step
        assert w1._stage3_load_drained_this_step


class TestRunnerHook:
    @pytest.fixture
    def runner_mod(self):
        from vllm_torchtpu.runner import tpu_runner

        return tpu_runner

    def test_hook_reaches_the_raiden_child_of_a_multi_connector(
        self, monkeypatch, runner_mod
    ):
        monkeypatch.setenv(_KNOB, "1")
        monkeypatch.delenv("TPU_RAIDEN_INLINE_LOAD", raising=False)
        seen: list[set[str]] = []
        raiden_child = SimpleNamespace(overlap_stage3_load_drain=seen.append)
        offload_child = SimpleNamespace()
        multi = SimpleNamespace(_connectors=[offload_child, raiden_child])
        monkeypatch.setattr(runner_mod, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(runner_mod, "get_kv_transfer_group", lambda: multi)
        sched = SimpleNamespace(finished_req_ids={"x"})
        runner_mod.TPUModelRunner.maybe_overlap_kv_connector_drain(
            SimpleNamespace(), sched
        )
        assert seen == [{"x"}]

    def test_hook_is_off_by_default(self, monkeypatch, runner_mod):
        monkeypatch.delenv(_KNOB, raising=False)
        get = MagicMock()
        monkeypatch.setattr(runner_mod, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(runner_mod, "get_kv_transfer_group", get)
        runner_mod.TPUModelRunner.maybe_overlap_kv_connector_drain(
            SimpleNamespace(), SimpleNamespace(finished_req_ids=set())
        )
        get.assert_not_called()
