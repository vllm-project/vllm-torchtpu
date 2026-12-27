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
"""CPU tests for `stage3_pull_park_exempt` on a chunked Stage-3 pull.

A chunk whose producer registration is not visible yet parks in
`_stage3_pending_submits`. With the key off it keeps its source's in-flight
budget (head-of-line for every later chunk); with it on, parked chunks are
not counted, and a parked chunk due for a re-attempt takes freed budget
ahead of queued chunks, oldest first.
"""

from __future__ import annotations

import time as _time
from typing import Any

import pytest

from tests.distributed import test_raiden_stage3_chunked_pull as base
from tests.distributed.raiden_test_utils import minimax_m3_vllm_config
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    _Stage3PendingSubmit,
    _Stage3SubmitOutcome,
)

MIB = base.MIB
CHUNK = 4096  # 31.0 MB on PP7: one fits 32 MiB, two do not.


class _Clock:
    """`time` for the connector module with a settable `time()`."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(_time, name)


class _ParkConsumer(base._Consumer):
    """`_Consumer` whose source controller answers "Missing producer block
    registration" for the source requests in `unregistered` (the real outcome
    path parks the chunk), and starts the transfer for every other one."""

    def __init__(self, monkeypatch, exempt: bool, budget: int = 32 * MIB):
        super().__init__(monkeypatch, rows=256, budget=budget)
        self.clock = _Clock()
        monkeypatch.setattr(tc, "time", self.clock)
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_REGISTRATION_WAIT_S", "600")
        monkeypatch.setenv("TPU_P2P_WAIT_PULL_TIMEOUT", "600")
        w = self.worker
        w._stage3_pull_park_exempt = exempt
        self.unregistered: set[str] = set()
        self.attempts: list[str] = []
        self.started: list[str] = []
        self.moving: set[str] = set()
        self.max_moving = 0

        def _dispatch(pending: _Stage3PendingSubmit, synchronous: bool = False):
            task = pending.task or w._stage_stage3_submit_task(pending, synchronous)
            assert task is not None
            pending.task = task
            src = task.call_kwargs["req_id"]
            self.attempts.append(src)
            w._stage3_inflight_submits.add(pending.destination_req_id)
            error = (
                RuntimeError("Missing producer block registration for " + src)
                if src.split(".c")[0] in self.unregistered
                else None
            )
            if error is None:
                self.started.append(src)
                self.moving.add(src)
                self.max_moving = max(self.max_moving, len(self.moving))
            w._apply_stage3_submit_outcome(
                _Stage3SubmitOutcome(
                    task=task,
                    error=error,
                    submit_ms=0.0,
                    attempted_at=self.clock.now,
                )
            )

        monkeypatch.setattr(w, "_dispatch_stage3_load_submit", _dispatch)

    def land(self, *srcs: str):
        for src in srcs:
            self.moving.discard(src)
        return self.step(landed=list(srcs))

    def tick(self, seconds: float = 0.1) -> None:
        self.clock.now += seconds

    @property
    def parked(self) -> set[str]:
        return set(self.worker._stage3_pending_submits)


def _one(src: str, uuid: int, first_block: int, chunks: int = 1):
    return base._meta(src, uuid, chunks * CHUNK, first_block, chunk_tokens=CHUNK)


@pytest.mark.parametrize("exempt", [False, True])
def test_parked_chunk_and_ready_chunk(monkeypatch, exempt):
    c = _ParkConsumer(monkeypatch, exempt)
    c.unregistered.add("srcA")
    c.step(loads={"reqA": _one("srcA", 1, 100), "reqB": _one("srcB", 10, 200)})
    assert c.parked == {"reqA.c0"}
    if not exempt:
        # Legacy: the parked chunk keeps the only slot; srcB waits.
        assert c.started == []
        for _ in range(5):
            c.tick()
            c.step()
        assert c.started == []
        assert c.attempts.count("srcB.c0") == 0
        c.unregistered.clear()
        c.tick()
        c.step()
        assert c.started == ["srcA.c0"]
        c.land("srcA.c0")
        assert c.started == ["srcA.c0", "srcB.c0"]
        return
    # Exempt: srcB moves while srcA is parked.
    assert c.started == ["srcB.c0"]
    # The parked chunk is due but srcB holds the budget: no re-attempt.
    c.tick()
    n = len(c.attempts)
    c.step()
    assert c.attempts[n:] == []
    c.unregistered.clear()
    c.tick()
    c.step()
    assert c.started == ["srcB.c0"]
    c.land("srcB.c0")
    assert c.started == ["srcB.c0", "srcA.c0"]
    assert c.max_moving == 1


def test_budget_still_enforced_for_transfers(monkeypatch):
    c = _ParkConsumer(monkeypatch, exempt=True)
    loads = {f"req{i}": _one(f"src{i}", 10 * i, 100 + 10 * i, chunks=2) for i in range(4)}
    c.unregistered.update({"src0", "src2"})
    c.step(loads=loads)
    for _ in range(40):
        c.tick(0.02)
        if c.moving:
            c.land(sorted(c.moving)[0])
        else:
            c.step()
        if len(c.started) == 4:
            c.unregistered.clear()
        assert len(c.moving) <= 1
    assert sorted(c.started) == sorted(f"src{i}.c{k}" for i in range(4) for k in range(2))
    assert c.max_moving == 1


def test_two_slot_budget(monkeypatch):
    # 64 MiB: two 31 MB chunks; parked ones never take a third.
    c = _ParkConsumer(monkeypatch, exempt=True, budget=64 * MIB)
    c.unregistered.add("srcA")
    loads = {
        "reqA": _one("srcA", 1, 100),
        "reqB": _one("srcB", 10, 200),
        "reqC": _one("srcC", 20, 300),
        "reqD": _one("srcD", 30, 400),
    }
    c.step(loads=loads)
    assert c.parked == {"reqA.c0"}
    assert c.started == ["srcB.c0", "srcC.c0"]
    assert c.moving == {"srcB.c0", "srcC.c0"}
    c.unregistered.clear()
    c.tick()
    c.step()
    assert c.started == ["srcB.c0", "srcC.c0"]
    # One slot frees: the older, now registered srcA takes it, not srcD.
    c.land("srcB.c0")
    assert c.started == ["srcB.c0", "srcC.c0", "srcA.c0"]
    assert c.max_moving == 2


def test_ready_first_in_age_order(monkeypatch):
    c = _ParkConsumer(monkeypatch, exempt=True)
    c.unregistered.update({"srcA", "srcB", "srcC"})
    c.step(
        loads={
            "reqA": _one("srcA", 1, 100),
            "reqB": _one("srcB", 10, 200),
            "reqC": _one("srcC", 20, 300),
        }
    )
    for _ in range(3):
        c.tick()
        c.step()
    assert c.parked == {"reqA.c0", "reqB.c0", "reqC.c0"}
    assert c.started == []
    # C registers before B; A stays unregistered. Among ready chunks the
    # older (B) goes first; A's failed re-attempt does not hold the slot.
    c.unregistered.discard("srcC")
    c.unregistered.discard("srcB")
    for _ in range(4):
        c.tick()
        c.step()
        if c.moving:
            c.land(*sorted(c.moving))
    assert c.started == ["srcB.c0", "srcC.c0"]
    assert c.parked == {"reqA.c0"}
    c.unregistered.clear()
    c.tick()
    c.step()
    assert c.started == ["srcB.c0", "srcC.c0", "srcA.c0"]


def test_no_starvation_behind_a_busy_queue(monkeypatch):
    c = _ParkConsumer(monkeypatch, exempt=True)
    c.unregistered.add("srcA")
    c.step(loads={"reqA": _one("srcA", 1, 100)})
    assert c.parked == {"reqA.c0"}
    # Fresh registered requests keep arriving, and keep the slot busy.
    for i in range(1, 6):
        c.tick()
        c.step(loads={f"req{i}": _one(f"src{i}", 10 * i, 200 + 10 * i)})
        if c.moving:
            c.land(*sorted(c.moving))
    c.unregistered.clear()
    queued_before = {f"src{i}.c0" for i in range(6, 9)}
    c.tick()
    c.step(loads={f"req{i}": _one(f"src{i}", 10 * i, 200 + 10 * i) for i in range(6, 9)})
    for _ in range(6):
        c.tick()
        if c.moving:
            c.land(*sorted(c.moving))
        else:
            c.step()
    # Once ready, A goes ahead of every chunk queued before it was ready.
    idx = c.started.index("srcA.c0")
    assert not queued_before & set(c.started[:idx])
    assert queued_before <= set(c.started)


def _legacy_trace(monkeypatch, exempt: bool) -> tuple[list[str], list[str]]:
    c = _ParkConsumer(monkeypatch, exempt=exempt, budget=64 * MIB)
    c.unregistered.add("srcB")
    c.step(
        loads={
            "reqA": _one("srcA", 1, 100, chunks=3),
            "reqB": _one("srcB", 10, 200, chunks=2),
            "reqC": _one("srcC", 20, 300, chunks=2),
        }
    )
    for t in range(12):
        c.tick(0.03)
        if t == 5:
            c.unregistered.clear()
        if c.moving:
            c.land(sorted(c.moving)[0])
        else:
            c.step()
    return c.attempts, c.started


def test_default_off_matches_legacy_admission(monkeypatch):
    """Key off: the admission order is strict FIFO per source with parked
    chunks holding their budget, as before the key existed."""
    attempts, started = _legacy_trace(monkeypatch, exempt=False)
    assert started == [
        "srcA.c0",
        "srcA.c1",
        "srcA.c2",
        "srcB.c0",
        "srcB.c1",
        "srcC.c0",
        "srcC.c1",
    ]
    # srcB.c0 parks with srcA.c2 in flight; srcB.c1 and srcC wait behind it.
    first_b = attempts.index("srcB.c0")
    assert attempts[:first_b] == ["srcA.c0", "srcA.c1", "srcA.c2"]
    assert attempts.count("srcC.c0") == 1
    assert started.index("srcC.c0") > started.index("srcB.c1")


def test_default_off_without_parking_is_unchanged(monkeypatch):
    """No chunk parks: the key changes nothing."""
    traces = []
    for exempt in (False, True):
        c = _ParkConsumer(monkeypatch, exempt=exempt, budget=64 * MIB)
        c.step(
            loads={
                "reqA": _one("srcA", 1, 100, chunks=3),
                "reqC": _one("srcC", 20, 300, chunks=2),
            }
        )
        for _ in range(8):
            c.tick(0.03)
            if c.moving:
                c.land(sorted(c.moving)[0])
        traces.append((c.attempts, c.started))
    assert traces[0] == traces[1]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), (False, False), (True, True), ("true", True), ("0", False)],
)
def test_key_from_extra_config(value, expected):
    cfg = minimax_m3_vllm_config(
        is_producer=False, tp_size=1, dcp_size=8, packed_staging_rows=64
    )
    if value is not None:
        cfg.kv_transfer_config.kv_connector_extra_config[
            tc.STAGE3_PULL_PARK_EXEMPT_KEY
        ] = value
    assert tc._stage3_pull_park_exempt(cfg) is expected
    assert tc.STAGE3_PULL_PARK_EXEMPT_KEY == "stage3_pull_park_exempt"
