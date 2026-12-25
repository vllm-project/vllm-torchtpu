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
"""CPU unit tests for parked Stage-3 send registration."""

from __future__ import annotations

import math
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from vllm_torchtpu.additional_config_sections import STAGE3_PARK_SEND_REGISTRATION_KEY
from vllm_torchtpu.distributed.kv_transfer import tpu_connector
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPURaidenConnectorWorker,
    _stage3_send_park_enabled,
    _Stage3ParkedSends,
    _Stage3RegisteredSend,
)
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


class _FakeEvent:
    def __init__(self, *, error: Exception | None = None):
        self._error = error
        self.recorded = False
        self.synchronized = 0

    def record(self) -> None:
        self.recorded = True

    def synchronize(self) -> None:
        self.synchronized += 1
        if self._error is not None:
            raise self._error


def _send_meta(uuid: int, *, registered_ahead: bool = False) -> SendMeta:
    return SendMeta(
        uuid=uuid,
        local_block_ids=[1, 2],
        expiration_time=1_000.0,
        num_tokens=16,
        registered_ahead=registered_ahead,
    )


def _config(*, pp: int = 8, spec: object | None = None, park: bool | None = None):
    additional = {} if park is None else {STAGE3_PARK_SEND_REGISTRATION_KEY: park}
    return NS(
        parallel_config=NS(pipeline_parallel_size=pp),
        speculative_config=spec,
        additional_config=additional,
    )


def _worker(
    *, park: bool, pp: int = 8, spec: object | None = object()
) -> TPURaidenConnectorWorker:
    worker = object.__new__(TPURaidenConnectorWorker)
    worker.is_producer = True
    worker.tp_rank = 0
    worker.vllm_config = _config(pp=pp, spec=spec, park=park)
    worker._ensure_raiden_transfer_engine = lambda: NS()
    worker._flattened_kv_cache_tensors = lambda: ["kv_tensor_0"]
    worker._stage3_send_park_enabled = _stage3_send_park_enabled(
        worker.vllm_config, True
    )
    worker._stage3_parked_sends = None
    worker._stage3_registered_sends = {}
    worker._stage3_pending_submits = {}
    worker._stage3_submitted_loads = {}
    worker._stage3_submitted_load_metas = {}
    worker._stage3_submitted_load_tokens = {}
    worker._stage3_load_start_times = {}
    worker._stage3_source_req_ids = {}
    worker._stage3_destination_req_ids = {}
    worker._stage3_controller_accepted = set()
    worker._stage3_pending_controller_failures = {}
    worker._stage3_tp_submits = set()
    worker._stage3_deferred_native_failures = {}
    worker._stage3_terminal_loads = set()
    worker._stage3_finished_loads_pending_cleanup = set()
    worker._stage3_draining_cancelled_loads = {}
    worker._stage3_draining_cancelled_load_since = {}
    worker._stage3_draining_cancelled_load_logged = set()
    worker._stage3_cancel_receive_error_logged = set()
    worker._stage3_destination_waits = {}
    worker._stage3_receive_waits = {}
    worker._stage3_reported_sends = set()
    worker._done_sending = set()
    worker._done_recving = set()
    worker._failed_recving = set()
    worker._suppress_done_recving = set()
    worker._reported_recving = set()
    worker._pending_failed_recving = set()
    worker._pending_failed_block_ids = set()
    worker._load_block_ids = {}
    worker._stage3_sharded_consumer = lambda: False
    worker._poll_finished = lambda _engine: None
    worker._stage3_finish_destination = lambda _req_id, _ok: None
    return worker


def test_flag_default_off_and_hash_ignored():
    assert _stage3_send_park_enabled(_config(spec=object()), True) is False
    assert _stage3_send_park_enabled(_config(spec=object(), park=True), False) is False
    assert _stage3_send_park_enabled(_config(spec=object(), park=True), True) is True
    assert STAGE3_PARK_SEND_REGISTRATION_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def test_flag_rejects_non_bool():
    cfg = _config()
    cfg.additional_config = {STAGE3_PARK_SEND_REGISTRATION_KEY: "true"}
    with pytest.raises(ValueError, match=STAGE3_PARK_SEND_REGISTRATION_KEY):
        _stage3_send_park_enabled(cfg, True)


def test_non_pipeline_producer_ignores_flag(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_connector.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    assert (
        _stage3_send_park_enabled(_config(pp=1, spec=object(), park=True), True)
        is False
    )
    assert len(warnings) == 1
    assert "not a pipeline producer" in warnings[0]


def test_producer_without_speculative_decoding_ignores_flag(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        tpu_connector.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    assert _stage3_send_park_enabled(_config(spec=None, park=True), True) is False
    assert len(warnings) == 1
    assert "speculative decoding" in warnings[0]


def test_parked_sends_wait_register_then_arm_finishes():
    event = _FakeEvent()
    parked = _Stage3ParkedSends(
        TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(10), "r1": _send_meta(11)}),
        event,
    )
    parked.note_finished(["r1", "not-parked", "r0"])

    calls: list[tuple[str, object]] = []

    def register(meta: TPUConnectorMetadata) -> None:
        calls.append(("register", (event.synchronized, sorted(meta.reqs_to_send))))

    parked.register(register, lambda req_id: calls.append(("finish", req_id)))
    assert calls == [
        ("register", (1, ["r0", "r1"])),
        ("finish", "r0"),
        ("finish", "r1"),
    ]


def test_parked_sends_surface_deferred_device_error():
    parked = _Stage3ParkedSends(
        TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(10)}),
        _FakeEvent(error=RuntimeError("deferred device failure")),
    )
    registered: list[TPUConnectorMetadata] = []
    with pytest.raises(RuntimeError, match="deferred device failure"):
        parked.register(registered.append, lambda _r: None)
    assert registered == []


def _record_calls(worker: TPURaidenConnectorWorker, calls: list):
    def register(meta: TPUConnectorMetadata) -> None:
        calls.append(
            ("register", sorted(meta.reqs_to_send), sorted(meta.reqs_to_release))
        )
        for req_id, uuid in meta.reqs_to_release.items():
            existing = worker._stage3_registered_sends.get(req_id)
            if existing is not None and existing.uuid == int(uuid):
                del worker._stage3_registered_sends[req_id]
        for req_id, send in meta.reqs_to_send.items():
            worker._stage3_registered_sends[req_id] = _Stage3RegisteredSend(
                uuid=send.uuid,
                local_block_ids=tuple(send.local_block_ids),
                num_tokens=int(send.num_tokens or 0),
                expiration_time=math.inf,
                finish_pending=True,
            )

    worker._register_stage3_producer_sends = register
    return (
        patch.object(
            tpu_connector,
            "synchronize_tensors",
            side_effect=lambda ts, *, wait: calls.append(("sync", list(ts), wait)),
        ),
        patch.object(
            tpu_connector,
            "record_fence_event",
            side_effect=lambda: calls.append(("event",)) or _FakeEvent(),
        ),
    )


def test_worker_default_off_keeps_blocking_sync():
    worker = _worker(park=False)
    calls: list[tuple] = []
    sync, event = _record_calls(worker, calls)
    with sync, event:
        worker.process_send_load(
            TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(1)})
        )
    assert worker._stage3_parked_sends is None
    assert calls == [("sync", ["kv_tensor_0"], True), ("register", ["r0"], [])]


def test_worker_without_speculative_config_registers_immediately():
    worker = _worker(park=True, spec=None)
    calls: list[tuple] = []
    sync, event = _record_calls(worker, calls)
    with sync, event:
        worker.process_send_load(
            TPUConnectorMetadata(reqs_to_send={"r0": _send_meta(1)})
        )
    assert worker._stage3_parked_sends is None
    assert calls == [("register", ["r0"], [])]


def test_worker_parks_registers_and_arms_finished():
    worker = _worker(park=True)
    calls: list[tuple] = []
    sync, event = _record_calls(worker, calls)

    step1 = TPUConnectorMetadata(
        reqs_to_send={"r1": _send_meta(101)},
        reqs_to_release={"old": 99},
    )
    with sync, event:
        worker.process_send_load(step1)
    assert calls == [
        ("register", [], ["old"]),
        ("sync", ["kv_tensor_0"], False),
        ("event",),
    ]
    assert worker._stage3_parked_sends is not None
    assert worker._stage3_parked_sends.metadata.reqs_to_release == {}
    assert "r1" not in worker._stage3_registered_sends

    # The parked copy is independent of the caller's metadata.
    step1.reqs_to_send.clear()
    step1.reqs_to_release.clear()

    # The scheduler finishes r1 while its registration is parked.
    worker.get_finished(finished_req_ids={"r1"})

    # A registered-ahead send registers the parked step first, then itself.
    with sync, event:
        worker.process_send_load(
            TPUConnectorMetadata(
                reqs_to_send={"r2": _send_meta(102, registered_ahead=True)}
            )
        )
    assert worker._stage3_parked_sends is None
    assert calls[3:] == [("register", ["r1"], []), ("register", ["r2"], [])]
    assert worker._stage3_registered_sends["r1"].finish_pending is False
    assert math.isfinite(worker._stage3_registered_sends["r1"].expiration_time)
    assert worker._stage3_registered_sends["r2"].finish_pending is True


def test_worker_back_to_back_park_and_empty_drain():
    worker = _worker(park=True)
    calls: list[tuple] = []
    events: list[_FakeEvent] = []
    sync, _ = _record_calls(worker, calls)

    class _TrackedEvent(_FakeEvent):
        def __init__(self, idx: int):
            super().__init__()
            self._idx = idx

        def synchronize(self) -> None:
            calls.append(("sync_event", self._idx))
            super().synchronize()

    def _make_event() -> _FakeEvent:
        ev = _TrackedEvent(len(events) + 1)
        events.append(ev)
        calls.append(("event", len(events)))
        return ev

    with (
        sync,
        patch.object(tpu_connector, "record_fence_event", side_effect=_make_event),
    ):
        worker.process_send_load(
            TPUConnectorMetadata(
                reqs_to_send={"r1": _send_meta(201)},
                reqs_to_release={"rel1": 1},
            )
        )
        assert len(events) == 1
        assert events[0].synchronized == 0
        worker.get_finished(finished_req_ids={"r1"})

        # Back-to-back finish-time send: drains step 1 (syncing event 1 first),
        # arms r1, and parks step 2 behind event 2.
        worker.process_send_load(
            TPUConnectorMetadata(
                reqs_to_send={"r2": _send_meta(202)},
                reqs_to_release={"rel2": 2},
            )
        )
        assert len(events) == 2
        assert events[0].synchronized == 1
        assert events[1].synchronized == 0
        assert worker._stage3_parked_sends is not None
        assert worker._stage3_registered_sends["r1"].finish_pending is False
        assert "r2" not in worker._stage3_registered_sends

        # Empty metadata step (no-forward) drains step 2 and clears the park.
        worker.process_send_load(TPUConnectorMetadata())

    assert worker._stage3_parked_sends is None
    assert events[1].synchronized == 1
    assert "r2" in worker._stage3_registered_sends
    assert [c for c in calls if c[0] in ("sync_event", "register")] == [
        ("register", [], ["rel1"]),
        ("sync_event", 1),
        ("register", ["r1"], []),
        ("register", [], ["rel2"]),
        ("sync_event", 2),
        ("register", ["r2"], []),
        ("register", [], []),
    ]


def test_worker_releases_ahead_entries_before_parking_with_finished_req_ids():
    worker = _worker(park=True)
    calls: list[tuple] = []
    sync, event = _record_calls(worker, calls)

    # Pre-populate two ahead-of-finish registrations: one will be aborted,
    # and one will be replaced by a new finish-time send in the same step.
    worker._stage3_registered_sends["aborted"] = _Stage3RegisteredSend(
        uuid=10,
        local_block_ids=(1, 2),
        num_tokens=16,
        expiration_time=math.inf,
        finish_pending=True,
    )
    worker._stage3_registered_sends["replaced"] = _Stage3RegisteredSend(
        uuid=20,
        local_block_ids=(3, 4),
        num_tokens=16,
        expiration_time=math.inf,
        finish_pending=True,
    )

    with sync, event:
        worker.process_send_load(
            TPUConnectorMetadata(
                reqs_to_send={
                    "replaced": _send_meta(21),
                    "r1": _send_meta(101),
                },
                reqs_to_release={"aborted": 10, "replaced": 20},
            )
        )

    assert calls == [
        ("register", [], ["aborted", "replaced"]),
        ("sync", ["kv_tensor_0"], False),
        ("event",),
    ]
    assert worker._stage3_registered_sends == {}
    assert worker._stage3_parked_sends is not None
    assert worker._stage3_parked_sends.metadata.reqs_to_release == {}

    # Same-step get_finished() must not arm the released stale entries,
    # while deferring finish arming only for the newly parked sends.
    worker.get_finished(finished_req_ids={"aborted", "replaced", "r1"})
    assert worker._stage3_registered_sends == {}
    assert worker._stage3_parked_sends.finished_req_ids == {"replaced", "r1"}

    # Next step drains the parked sends and arms them cleanly.
    with sync, event:
        worker.process_send_load(TPUConnectorMetadata())

    assert worker._stage3_parked_sends is None
    assert "aborted" not in worker._stage3_registered_sends
    assert worker._stage3_registered_sends["replaced"].uuid == 21
    assert worker._stage3_registered_sends["replaced"].finish_pending is False
    assert math.isfinite(worker._stage3_registered_sends["replaced"].expiration_time)
    assert worker._stage3_registered_sends["r1"].uuid == 101
    assert worker._stage3_registered_sends["r1"].finish_pending is False
    assert math.isfinite(worker._stage3_registered_sends["r1"].expiration_time)
