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
"""CPU unit tests for VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION and
Stage3SendParking."""

from __future__ import annotations

import math
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.distributed.kv_transfer import stage3_send_park, tpu_connector
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPURaidenConnectorWorker,
    _Stage3RegisteredSend,
)


class _FakeEvent:
    def __init__(self, *, ready: bool = True, error: Exception | None = None):
        self._ready = ready
        self._error = error
        self.recorded = False
        self.queried = 0
        self.synchronized = 0

    def record(self) -> None:
        self.recorded = True

    def query(self) -> bool:
        self.queried += 1
        return self._ready

    def synchronize(self) -> None:
        self.synchronized += 1
        if self._error is not None:
            raise self._error


def _send_meta(
    uuid: int, *, registered_ahead: bool = False, num_tokens: int = 16
) -> SendMeta:
    return SendMeta(
        uuid=uuid,
        local_block_ids=[1, 2],
        expiration_time=1_000.0,
        num_tokens=num_tokens,
        registered_ahead=registered_ahead,
    )


def _worker(*, pp: int = 8, spec: object | None = object()) -> TPURaidenConnectorWorker:
    worker = object.__new__(TPURaidenConnectorWorker)
    worker.is_producer = True
    worker.tp_rank = 0
    worker.vllm_config = NS(
        parallel_config=NS(pipeline_parallel_size=pp),
        speculative_config=spec,
    )
    worker._ensure_raiden_transfer_engine = lambda: NS()
    worker._local_raiden_transfer_rank = lambda: 3
    worker._flattened_kv_cache_tensors = lambda: ["kv_tensor_0"]
    worker._stage3_registered_sends = {}
    worker._stage3_pending_submits = {}
    worker._stage3_submitted_loads = {}
    worker._stage3_submitted_load_metas = {}
    worker._stage3_submitted_load_tokens = {}
    worker._stage3_load_start_times = {}
    worker._stage3_load_deadlines = {}
    worker._stage3_source_req_ids = {}
    worker._stage3_destination_req_ids = {}
    worker._stage3_controller_accepted = set()
    worker._stage3_pending_controller_failures = {}
    worker._stage3_tp_submits = set()
    worker._stage3_deferred_native_failures = {}
    worker._stage3_terminal_loads = set()
    worker._stage3_finished_loads_pending_cleanup = set()
    worker._stage3_destination_waits = {}
    worker._stage3_send_park_decided = False
    worker._stage3_send_park = None
    worker._stage3_reported_sends = set()
    worker._done_sending = set()
    worker._done_recving = set()
    worker._failed_recving = set()
    worker._suppress_done_recving = set()
    worker._reported_recving = set()
    worker._load_block_ids = {}
    worker._stage3_sharded_consumer = lambda: False
    worker._poll_finished = lambda _engine: None
    worker._stage3_finish_destination = lambda _req_id, _ok: None
    return worker


def test_default_off_and_compile_cache_ignored():
    assert envs.VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION is False
    assert stage3_send_park.enabled() is False
    assert (
        "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION"
        in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )


def test_stage3_send_parking_fifo_drain_and_finishes():
    park = stage3_send_park.Stage3SendParking(transfer_rank=2)
    assert len(park) == 0
    assert park.parked_req_ids() == set()
    # note_finished on empty parking is a no-op.
    park.note_finished(["r-unknown"])

    m0 = TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(10), "r1": _send_meta(11)})
    m1 = TPUConnectorMetadata(reqs_to_send={"r2": _send_meta(12)})
    ev0 = _FakeEvent(ready=True)
    ev1 = _FakeEvent(ready=False)

    park.park(m0, ev0)
    park.park(m1, ev1)
    assert len(park) == 2
    assert park.parked_req_ids() == {"r0", "r1", "r2"}

    # Finishes arrive out of order + include an unrelated request id.
    park.note_finished(["r2", "r0", "not-parked"])

    events: list[tuple[str, object]] = []

    def register(meta: TPUConnectorMetadata) -> None:
        events.append(("register", sorted(meta.reqs_to_send)))

    def arm_finished(req_id: str) -> None:
        events.append(("arm_finished", req_id))

    drained = park.drain(register, arm_finished)
    assert drained == 2
    assert len(park) == 0
    assert park.parked_req_ids() == set()
    # Both events synchronized (even ready ev0, to surface deferred errors).
    assert ev0.queried == 1 and ev0.synchronized == 1
    assert ev1.queried == 1 and ev1.synchronized == 1
    assert events == [
        ("register", ["r0", "r1"]),
        ("arm_finished", "r0"),
        ("register", ["r2"]),
        ("arm_finished", "r2"),
    ]
    assert park.counts == {
        "parks": 2,
        "sends": 3,
        "drains": 1,
        "ready": 1,
        "waited": 1,
        "finishes": 2,
    }


def test_stage3_send_parking_surfaces_deferred_device_error():
    park = stage3_send_park.Stage3SendParking(transfer_rank=0)
    m0 = TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(10)})
    ev0 = _FakeEvent(ready=True, error=RuntimeError("deferred device failure"))
    park.park(m0, ev0)

    registered: list[TPUConnectorMetadata] = []
    with pytest.raises(RuntimeError, match="deferred device failure"):
        park.drain(registered.append, lambda _r: None)
    assert registered == []
    assert len(park) == 1


def test_worker_default_off_keeps_blocking_sync(monkeypatch):
    monkeypatch.setattr(
        envs, "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION", False, raising=False
    )
    worker = _worker(pp=8, spec=object())
    calls: list[tuple[str, object]] = []
    worker._register_stage3_producer_sends = lambda meta: calls.append(
        ("register", sorted(meta.reqs_to_send))
    )

    meta = TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(1)})
    with patch.object(
        tpu_connector,
        "synchronize_tensors",
        side_effect=lambda ts, *, wait: calls.append(("sync", (list(ts), wait))),
    ):
        worker.process_send_load(meta)

    assert worker._stage3_send_park is None
    assert calls == [
        ("sync", (["kv_tensor_0"], True)),
        ("register", ["r0"]),
    ]


def test_worker_non_pipeline_producer_does_not_engage_parking(monkeypatch):
    monkeypatch.setattr(
        envs, "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION", True, raising=False
    )
    worker = _worker(pp=1, spec=object())
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_connector.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )

    assert worker._stage3_send_parking() is None
    # Decision is cached so the warning logs only once.
    assert worker._stage3_send_parking() is None
    assert len(warnings) == 1
    assert "not a pipeline producer" in warnings[0]


def test_worker_pipeline_producer_parks_drains_and_arms_finished(monkeypatch):
    monkeypatch.setattr(
        envs, "VLLM_TPU_STAGE3_PARK_SEND_REGISTRATION", True, raising=False
    )
    created_events: list[_FakeEvent] = []

    def make_event() -> _FakeEvent:
        ev = _FakeEvent(ready=True)
        created_events.append(ev)
        return ev

    monkeypatch.setattr(torch, "tpu", NS(Event=make_event), raising=False)

    worker = _worker(pp=8, spec=object())
    events: list[tuple[str, object]] = []

    def register(meta: TPUConnectorMetadata) -> None:
        events.append(
            ("register", sorted(meta.reqs_to_send), sorted(meta.reqs_to_release))
        )
        for req_id, send in meta.reqs_to_send.items():
            worker._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=send.uuid,
                local_block_ids=tuple(send.local_block_ids),
                num_tokens=int(send.num_tokens or 0),
                expiration_time=math.inf,
                finish_pending=True,
            )

    worker._register_stage3_producer_sends = register

    step1 = TPUConnectorMetadata(
        reqs_to_send={"r1": _send_meta(101, registered_ahead=False)},
        reqs_to_release={"old": 99},
    )
    with patch.object(
        tpu_connector,
        "synchronize_tensors",
        side_effect=lambda ts, *, wait: events.append(("sync", (list(ts), wait))),
    ):
        worker.process_send_load(step1)

    # Step 1 enqueued non-blocking sync, recorded event, parked metadata.
    assert events == [("sync", (["kv_tensor_0"], False))]
    assert len(created_events) == 1 and created_events[0].recorded
    assert worker._stage3_send_park is not None
    assert len(worker._stage3_send_park) == 1
    assert "r1" not in worker._stage3_registered_sends

    # Mutating caller metadata after park must not affect parked copy.
    step1.reqs_to_send.clear()
    step1.reqs_to_release.clear()

    # Scheduler finishes r1 while step1 is still parked.
    worker.get_finished(finished_req_ids={"r1"})

    # Step 2 has only a registered-ahead send (e.g. next prompt finish):
    # drains step1, registers r1, arms r1's finish transition, then registers r2
    # immediately without syncing.
    step2 = TPUConnectorMetadata(
        reqs_to_send={"r2": _send_meta(102, registered_ahead=True)}
    )
    with patch.object(
        tpu_connector,
        "synchronize_tensors",
        side_effect=lambda ts, *, wait: events.append(("sync", (list(ts), wait))),
    ):
        worker.process_send_load(step2)

    assert created_events[0].synchronized == 1
    assert len(worker._stage3_send_park) == 0
    assert events == [
        ("sync", (["kv_tensor_0"], False)),
        ("register", ["r1"], ["old"]),
        ("register", ["r2"], []),
    ]
    # r1 had its finish armed right after registration; r2 stays finish_pending.
    assert worker._stage3_registered_sends["r1"].finish_pending is False
    assert math.isfinite(worker._stage3_registered_sends["r1"].expiration_time)
    assert worker._stage3_registered_sends["r2"].finish_pending is True
