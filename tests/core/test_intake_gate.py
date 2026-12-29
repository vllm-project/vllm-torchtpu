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
"""VLLM_TPU_ENGINE_INTAKE_GATE: the input thread waits while the busy loop
runs a step and hands the GIL over while it waits; block hashes and prompt
arrays stay the same.
"""

import queue
import random
import threading
import time
from concurrent.futures import Future

import numpy as np
import pytest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

from vllm_torchtpu.core import compact_prompt_tokens as cpt
from vllm_torchtpu.core import intake_gate as ig


class _Loop:
    """A live thread standing in for the busy loop (thread ids are reused
    once a thread exits)."""

    def __init__(self):
        self._calls = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while (call := self._calls.get()) is not None:
            fn, done = call
            fn()
            done.set()

    def call(self, fn):
        done = threading.Event()
        self._calls.put((fn, done))
        assert done.wait(1.0)

    def stop(self):
        self._calls.put(None)
        self._thread.join()


@pytest.fixture
def gate(monkeypatch):
    g = ig.IntakeGate(hand_over_s=0.0005)
    monkeypatch.setattr(ig, "_gate", g)
    return g


@pytest.fixture
def loop():
    lp = _Loop()
    yield lp
    lp.stop()


def _close_from(gate, loop):
    loop.call(gate.loop_runs)


def _open_from(gate, loop):
    loop.call(gate.loop_waits)


def test_off_watch_returns_the_future_unchanged(monkeypatch):
    monkeypatch.setattr(ig, "_gate", None)
    f = Future()
    assert ig.watch(f) is f


def test_off_install_patches_nothing(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "VLLM_TPU_ENGINE_INTAKE_GATE", False, raising=False)
    monkeypatch.setattr(ig, "_gate", None)
    assert ig.install_engine_core() is False
    assert ig._gate is None


def test_gated_hasher_matches_vllm_and_checks_every_block(gate, monkeypatch):
    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)
    checks = []
    monkeypatch.setattr(gate, "checkpoint", lambda: checks.append(1))
    rng = random.Random(0)
    ids = [rng.randrange(200_000) for _ in range(10 * 1024 + 17)]

    def request(hasher):
        return Request(
            "r",
            ids,
            SamplingParams(max_tokens=1),
            None,
            arrival_time=0.0,
            block_hasher=hasher,
        )

    ref = request(get_request_block_hasher(1024, hash_fn)).block_hashes
    got = request(ig.gated_block_hasher(1024, hash_fn)).block_hashes
    assert got == ref and len(ref) == 10
    assert len(checks) == 10


def test_compaction_checks_between_slices_and_keeps_the_array(monkeypatch):
    calls = []
    monkeypatch.setattr(cpt, "between_slices", lambda: calls.append(1))
    ids = list(range(3 * cpt._SLICE_TOKENS + 5))
    arr = cpt.to_compact(ids, 1)
    np.testing.assert_array_equal(arr, np.asarray(ids, dtype=np.int32))
    assert len(calls) == 3
    assert cpt.to_compact([0, 2**31], 1) is None


def test_closed_gate_holds_the_input_thread_until_the_loop_waits(gate, loop):
    _close_from(gate, loop)
    done = threading.Event()

    def intake():
        gate.checkpoint()
        done.set()

    t = threading.Thread(target=intake)
    t.start()
    assert not done.wait(0.005)
    _open_from(gate, loop)
    assert done.wait(1.0)
    t.join()


def test_closed_gate_lets_intake_through_after_max_closed(gate, loop):
    _close_from(gate, loop)
    start = time.monotonic()
    gate.checkpoint()
    assert ig._MAX_CLOSED_S * 0.9 <= time.monotonic() - start < 0.5
    start = time.monotonic()
    gate.checkpoint()  # the gate closed long ago: the loop is idle
    assert time.monotonic() - start < 0.005


def test_loop_thread_never_waits_on_its_own_gate(gate):
    gate.loop_runs()  # this thread is the loop
    start = time.monotonic()
    gate.checkpoint()
    gate.before_decode(10 << 20)
    assert time.monotonic() - start < 0.005


def test_watch_opens_the_gate_while_waiting(gate):
    inner = Future()
    seen = []

    def finish():
        seen.append(gate._open.is_set())
        inner.set_result(7)

    threading.Timer(0.01, finish).start()
    assert ig.watch(inner).result() == 7
    assert seen == [True]
    assert not gate._open.is_set()


def test_watch_closes_the_gate_when_the_future_raises(gate):
    inner = Future()
    inner.set_exception(RuntimeError("worker failed"))
    with pytest.raises(RuntimeError, match="worker failed"):
        ig.watch(inner).result()
    assert not gate._open.is_set()


def test_large_decode_waits_for_a_wait_it_fits_in(gate, loop):
    _close_from(gate, loop)
    gate._wait_s = 0.02
    started = threading.Event()

    def intake():
        gate.before_decode(int(0.01 / gate._decode_s_per_byte))  # ~10 ms
        started.set()

    t = threading.Thread(target=intake)
    t.start()
    assert not started.wait(0.005)  # loop running
    _open_from(gate, loop)
    assert started.wait(1.0)  # 10 ms fits a fresh 20 ms wait
    t.join()


def test_decode_that_does_not_fit_what_is_left_waits_for_the_next_wait(gate, loop):
    _close_from(gate, loop)
    gate._wait_s = 0.02
    _open_from(gate, loop)
    time.sleep(0.012)  # 8 ms left of a 20 ms wait
    started = threading.Event()

    def intake():
        gate.before_decode(int(0.01 / gate._decode_s_per_byte))
        started.set()

    t = threading.Thread(target=intake)
    t.start()
    assert not started.wait(0.003)
    _close_from(gate, loop)
    _open_from(gate, loop)
    assert started.wait(1.0)
    t.join()


def test_intake_advances_when_the_loop_only_opens_for_an_instant(gate, loop):
    gate._hand_over_s = 0.05
    _close_from(gate, loop)
    done = threading.Event()

    def intake():
        gate.checkpoint()  # waits for the open below
        gate.checkpoint()  # gate closed again: runs within its free interval
        done.set()

    t = threading.Thread(target=intake)
    t.start()
    assert not done.wait(0.005)
    loop.call(lambda: (gate.loop_waits(), gate.loop_runs()))
    assert done.wait(0.01)
    t.join()
