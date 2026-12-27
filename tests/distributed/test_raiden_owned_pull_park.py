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
"""CPU tests for `stage3_pull_park_exempt` on request-owned split chunk
pacing (`_plan_stage3_owned_chunks`, a chunk window per source).

A chunk whose producer registration is not visible yet parks in
`_stage3_pending_submits`. Key off: it keeps its window slot. Key on: it
does not, and a parked chunk due for a re-attempt takes a freed slot ahead
of queued chunks, oldest dispatch first, within the window.
"""

from __future__ import annotations

import dataclasses
import time as _time
from typing import Any

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

from .test_request_owned_connector import (  # noqa: F401 (fixture)
    PAGE,
    _load_meta,
    _oc_terminal,
    _oc_worker,
    mm3_env,
)

CHUNK = 2 * PAGE


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(_time, name)


class _Owned:
    """A leader owned-split decode whose source controller parks the
    chunks of the source requests in `unregistered` and starts the rest."""

    def __init__(self, mm3_env, exempt: bool, window: int = 1):
        w = _oc_worker(mm3_env, 0, window=window)
        w._stage3_pull_park_exempt = exempt
        self.clock = _Clock()
        mm3_env.setattr(tc, "time", self.clock)
        self.unregistered: set[str] = set()
        self.attempts: list[str] = []
        self.started: list[str] = []
        self.moving: set[str] = set()
        self.max_moving = 0
        self.worker = w

        def _attempt(dst: str, src: str) -> bool:
            self.attempts.append(src)
            if src.split(".c")[0] in self.unregistered:
                return False
            self.started.append(src)
            self.moving.add(dst)
            self.max_moving = max(self.max_moving, len(self.moving))
            return True

        def _first(**kw):
            dst, meta = kw["destination_req_id"], kw["req_meta"]
            if not _attempt(dst, meta.source_req_id):
                w._stage3_pending_submits[dst] = tc._Stage3PendingSubmit(
                    req_meta=meta,
                    source_req_id=meta.source_req_id,
                    destination_req_id=dst,
                    uuid=int(meta.uuid),
                    num_tokens=int(meta.num_tokens),
                    local_blocks=list(meta.local_block_ids),
                    dst_controller_address="d:1",
                    dst_units=[],
                    defer_deadline=self.clock.now + 600,
                    first_attempt_s=self.clock.now,
                    last_attempt_s=self.clock.now,
                )

        def _again(pending, synchronous=False):
            if not _attempt(pending.destination_req_id, pending.source_req_id):
                pending.last_attempt_s = self.clock.now
                w._stage3_pending_submits[pending.destination_req_id] = pending

        mm3_env.setattr(w, "_dispatch_one_stage3_load", _first)
        mm3_env.setattr(w, "_dispatch_stage3_load_submit", _again)

    def submit(self, src: str, uuid: int, rank: int, chunks: int) -> None:
        base = 100 * rank
        meta = dataclasses.replace(
            _load_meta(list(range(base, base + 2 * chunks))),
            source_req_id=src,
            uuid=uuid,
            num_tokens=chunks * CHUNK,
            chunk_tokens=CHUNK,
        )
        md = tc.TPUConnectorMetadata()
        md.reqs_to_load["d" + src] = meta
        self.worker._submit_stage3_loads(md, engine=None, synchronous=False)

    def step(self) -> None:
        """get_finished's order: re-attempts, settle, pump, settle."""
        w = self.worker
        if w._stage3_pending_submits:
            w._drain_stage3_pending_submits(set())
        w._settle_stage3_chunked_loads()
        if w._stage3_owned_chunk_queue or (
            w._stage3_pull_park_exempt and w._stage3_pending_submits
        ):
            w._pump_stage3_owned_chunks()
            w._settle_stage3_chunked_loads()

    def land(self, *dsts: str) -> None:
        for dst in dsts:
            self.moving.discard(dst)
            _oc_terminal(self.worker, dst)
        self.step()

    def land_all(self) -> None:
        self.land(*sorted(self.moving))

    def tick(self, s: float = 0.1) -> None:
        self.clock.now += s

    @property
    def parked(self) -> set[str]:
        return set(self.worker._stage3_pending_submits)


@pytest.mark.parametrize("exempt", [False, True])
def test_parked_owned_chunk_and_ready_chunk(mm3_env, exempt):
    o = _Owned(mm3_env, exempt)
    o.unregistered.add("A")
    o.submit("A", 10, 1, 1)
    o.submit("B", 20, 2, 1)
    o.step()
    assert o.parked == {"dA.c0"}
    if not exempt:
        # Legacy: the parked chunk keeps the window; B waits.
        for _ in range(4):
            o.tick()
            o.step()
        assert o.started == [] and "B.c0" not in o.attempts
        o.unregistered.clear()
        o.tick()
        o.step()
        assert o.started == ["A.c0"]
        o.land("dA.c0")
        assert o.started == ["A.c0", "B.c0"]
        return
    assert o.started == ["B.c0"]
    # A is due, but B holds the window: no re-attempt.
    o.tick()
    n = len(o.attempts)
    o.step()
    assert o.attempts[n:] == []
    o.unregistered.clear()
    o.tick()
    o.step()
    assert o.started == ["B.c0"]
    o.land("dB.c0")
    assert o.started == ["B.c0", "A.c0"]
    assert o.max_moving == 1


@pytest.mark.parametrize("window", [1, 2])
def test_window_still_enforced(mm3_env, window):
    o = _Owned(mm3_env, exempt=True, window=window)
    o.unregistered.update({"A", "C"})
    for i, src in enumerate("ABCD"):
        o.submit(src, 10 * (i + 1), i, 2)
    o.step()
    for t in range(40):
        o.tick(0.02)
        if o.moving:
            o.land(sorted(o.moving)[0])
        else:
            o.step()
        if t == 10:
            o.unregistered.clear()
        assert len(o.moving) <= window
    assert sorted(o.started) == sorted(f"{s}.c{k}" for s in "ABCD" for k in range(2))
    assert o.max_moving == window


def test_ready_first_in_age_order(mm3_env):
    o = _Owned(mm3_env, exempt=True)
    o.unregistered.update({"A", "B", "C"})
    for i, src in enumerate("ABC"):
        o.submit(src, 10 * (i + 1), i, 1)
    for _ in range(3):
        o.step()
    assert o.parked == {"dA.c0", "dB.c0", "dC.c0"}
    assert list(o.worker._stage3_chunk_inflight) == ["dA.c0", "dB.c0", "dC.c0"]
    # C and B register; A does not. The older ready chunk (B) goes first.
    o.unregistered -= {"B", "C"}
    for _ in range(4):
        o.tick()
        o.step()
        if o.moving:
            o.land_all()
    assert o.started == ["B.c0", "C.c0"]
    assert o.parked == {"dA.c0"}
    o.unregistered.clear()
    o.tick()
    o.step()
    assert o.started == ["B.c0", "C.c0", "A.c0"]


def test_no_starvation_behind_a_busy_queue(mm3_env):
    o = _Owned(mm3_env, exempt=True)
    o.unregistered.add("A")
    o.submit("A", 10, 0, 1)
    o.step()
    assert o.parked == {"dA.c0"}
    for i in range(1, 5):
        o.tick()
        o.submit(f"R{i}", 10 * (i + 1), i, 1)
        o.step()
        if o.moving:
            o.land_all()
    o.unregistered.clear()
    o.tick()
    for i in range(5, 8):
        o.submit(f"R{i}", 10 * (i + 1), i, 1)
    queued_before = {f"R{i}.c0" for i in range(5, 8)}
    o.step()
    for _ in range(6):
        o.tick()
        if o.moving:
            o.land_all()
        else:
            o.step()
    idx = o.started.index("A.c0")
    assert not queued_before & set(o.started[:idx])
    assert queued_before <= set(o.started)


def _trace(mm3_env, exempt: bool, park: bool) -> tuple[list[str], list[str]]:
    o = _Owned(mm3_env, exempt=exempt, window=2)
    if park:
        o.unregistered.add("B")
    o.submit("A", 10, 0, 3)
    o.submit("B", 20, 1, 2)
    o.submit("C", 30, 2, 2)
    o.step()
    for t in range(14):
        o.tick(0.03)
        if t == 5:
            o.unregistered.clear()
        if o.moving:
            o.land(sorted(o.moving)[0])
        else:
            o.step()
    return o.attempts, o.started


def test_default_off_matches_legacy_fifo(mm3_env):
    attempts, started = _trace(mm3_env, exempt=False, park=True)
    # Strict FIFO per source; parked B.c0 holds its slot while it waits.
    assert started == ["A.c0", "A.c1", "A.c2", "B.c0", "B.c1", "C.c0", "C.c1"]
    assert attempts.index("C.c0") > attempts.index("B.c0")


def test_without_parking_the_key_changes_nothing(mm3_env):
    assert _trace(mm3_env, exempt=False, park=False) == _trace(
        mm3_env, exempt=True, park=False
    )


@pytest.mark.parametrize("tail_first", [False, True])
def test_composes_with_tail_first(mm3_env, tail_first):
    """Both keys on: the tail chunk is dispatched (and so aged) first; while
    it is parked a ready request moves; once it registers it is re-admitted
    ahead of every later chunk."""
    o = _Owned(mm3_env, exempt=True)
    if tail_first:
        o.worker.vllm_config.kv_transfer_config.kv_connector_extra_config[
            "stage3_chunk_tail_first"
        ] = True
    o.unregistered.add("A")
    o.submit("A", 10, 0, 3)
    o.submit("B", 20, 1, 2)
    for _ in range(3):
        o.step()
    a_first = "dA.c2" if tail_first else "dA.c0"
    b_first = "B.c1" if tail_first else "B.c0"
    assert list(o.worker._stage3_chunk_inflight)[0] == a_first
    assert o.parked == {"dA.c0", "dA.c1", "dA.c2"}
    assert o.started == [b_first]
    o.unregistered.clear()
    o.tick()
    o.land("d" + b_first)
    assert o.started == [b_first, a_first[1:]]
    for _ in range(8):
        o.tick()
        if o.moving:
            o.land_all()
        else:
            o.step()
    assert o.max_moving == 1
    assert sorted(o.started) == ["A.c0", "A.c1", "A.c2", "B.c0", "B.c1"]
