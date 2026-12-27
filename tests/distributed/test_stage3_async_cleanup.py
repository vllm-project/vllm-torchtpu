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
"""pp_stage3_async_cleanup: a producer's Stage-3 complete_request_blocks and
registry status probe RPCs run on the register worker; the step thread does
its bookkeeping without waiting for them."""

import concurrent.futures
import logging
import threading

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)

from .test_raiden_minimax_pipeline import _plan_config
from .test_stage3_pull_chunks import CHUNK, _last_stage, _send

CANCELLED = tc._STAGE3_REGISTRY_STATUS_CANCELLED
UNKNOWN = tc._STAGE3_REGISTRY_STATUS_UNKNOWN
LIVE = 2


@pytest.mark.parametrize(
    ("profile", "pp", "expected"),
    (
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac", 8, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4", 8, False),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-rw4-ac", 1, False),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16-ac", 8, True),
        ("agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs16", 8, False),
    ),
)
def test_async_cleanup_by_profile(profile, pp, expected):
    cfg = _plan_config(profile=profile, pp=pp, packed_staging_rows=16384)
    assert tc._stage3_async_cleanup(cfg) is expected


# ---------------------------------------------------------------------------
# complete_request_blocks (packed producer, through get_finished)
# ---------------------------------------------------------------------------


def _drain_pool(worker):
    if worker._stage3_register_pool is not None:
        worker._stage3_register_pool.shutdown(wait=True)
        worker._stage3_register_pool = None


def test_knob_off_completes_on_the_step_thread(monkeypatch):
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    assert last._stage3_async_cleanup is False
    threads = []
    inner = ctl.complete_request_blocks

    def complete(**kw):
        threads.append(threading.current_thread())
        inner(**kw)

    ctl.complete_request_blocks = complete
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    terminals["done"] = ["r0.c0"]
    last.get_finished(set())
    assert ctl.completed == [("r0.c0", 11)]
    assert threads == [threading.current_thread()]
    assert last._stage3_register_pool is None


def test_knob_on_completes_on_the_pool_without_waiting(monkeypatch):
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    last._stage3_async_cleanup = True
    started, release = threading.Event(), threading.Event()
    threads = []
    inner = ctl.complete_request_blocks

    def complete(**kw):
        threads.append(threading.current_thread().name)
        started.set()
        assert release.wait(10)
        inner(**kw)

    ctl.complete_request_blocks = complete
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    packed = last._stage3_packed
    terminals["done"] = ["r0.c0"]
    last.get_finished(set())  # returns with the RPC still blocked
    assert started.wait(10)
    assert ctl.completed == []
    assert "r0.c0" not in last._stage3_registered_sends
    assert "r0.c0" not in last._stage3_terminal_cleanup
    assert last._stage3_terminal_sends["r0.c0"].uuid == 11
    assert "r0.c0" not in packed.send_rows
    release.set()
    _drain_pool(last)
    assert ctl.completed == [("r0.c0", 11)]
    assert threads[0].startswith("stage3-register")
    # The rest of the request finishes as with the knob off.
    terminals["done"] = ["r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}
    _drain_pool(last)
    assert sorted(ctl.completed) == [("r0.c0", 11), ("r0.c1", 12), ("r0.c2", 13)]
    assert not packed.send_rows


def test_knob_on_complete_failure_is_logged_not_raised(monkeypatch, caplog):
    last, ctl, terminals = _last_stage(monkeypatch, CHUNK)
    last._stage3_async_cleanup = True

    def complete(**kw):
        raise RuntimeError("controller down")

    ctl.complete_request_blocks = complete
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    terminals["done"] = ["r0.c0", "r0.c1"]
    with caplog.at_level(logging.WARNING):
        last.get_finished(set())
        _drain_pool(last)
    assert "r0.c0" not in last._stage3_registered_sends
    assert "r0.c1" not in last._stage3_registered_sends
    warnings = [
        r for r in caplog.records if "complete_request_blocks failed" in r.getMessage()
    ]
    assert len(warnings) == 1  # rate-limited
    assert "controller down" in warnings[0].getMessage()
    assert last._stage3_cleanup_warn[0] == 1  # one suppressed since


# ---------------------------------------------------------------------------
# Registry status probe (bare worker)
# ---------------------------------------------------------------------------


class _ProbeFacade:
    def __init__(self, statuses, gate=None):
        self.statuses = statuses
        self.gate = gate
        self.calls = []
        self.threads = []

    def get_request_block_status(self, keys):
        self.calls.append(list(keys))
        self.threads.append(threading.current_thread())
        if self.gate is not None:
            assert self.gate.wait(10)
        if isinstance(self.statuses, Exception):
            raise self.statuses
        return [self.statuses[req_id] for req_id, _ in keys]


def _reg(uuid):
    return tc._Stage3RegisteredSend(
        uuid=uuid, local_block_ids=[1], num_tokens=1, expiration_time=float("inf")
    )


def _probe_worker(monkeypatch, *, async_on, req_ids=("a", "b", "c")):
    monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 1.0)
    worker = object.__new__(tc.TPURaidenConnectorWorker)
    worker._stage3_registered_sends = {r: _reg(10 + k) for k, r in enumerate(req_ids)}
    worker._stage3_status_probe_next = {r: 0.0 for r in req_ids}  # all due
    worker._stage3_terminal_cleanup = {}
    worker._stage3_send_outcomes = {}
    worker._stage3_async_cleanup = async_on
    worker._stage3_status_probe_job = None
    worker._stage3_register_pool = None
    worker._stage3_register_workers = 1
    worker._local_raiden_transfer_rank = lambda: 3
    return worker


def _wait_probe(worker):
    concurrent.futures.wait([worker._stage3_status_probe_job[0]], timeout=10)


def test_probe_knob_off_applies_in_the_same_call(monkeypatch):
    worker = _probe_worker(monkeypatch, async_on=False)
    facade = _ProbeFacade({"a": CANCELLED, "b": LIVE, "c": UNKNOWN})
    worker._probe_stage3_registrations(facade, 5.0)
    assert facade.calls == [[("a", 10), ("b", 11), ("c", 12)]]
    assert facade.threads == [threading.current_thread()]
    assert worker._stage3_send_outcomes == {"a": "cancelled", "c": "cancelled"}
    assert worker._stage3_register_pool is None


def test_probe_knob_on_applies_on_a_later_poll(monkeypatch):
    worker = _probe_worker(monkeypatch, async_on=True)
    gate = threading.Event()
    facade = _ProbeFacade({"a": CANCELLED, "b": LIVE, "c": UNKNOWN}, gate=gate)
    worker._probe_stage3_registrations(facade, 5.0)  # returns while blocked
    assert worker._stage3_send_outcomes == {}
    assert worker._stage3_status_probe_job is not None
    # Still in flight: no second query, even with more registrations due.
    worker._stage3_registered_sends["d"] = _reg(20)
    worker._stage3_status_probe_next["d"] = 0.0
    worker._probe_stage3_registrations(facade, 50.0)
    assert worker._stage3_send_outcomes == {}
    gate.set()
    _wait_probe(worker)
    assert len(facade.calls) == 1
    assert facade.threads[0].name.startswith("stage3-register")
    facade.statuses["d"] = LIVE
    worker._probe_stage3_registrations(facade, 50.0)
    assert worker._stage3_send_outcomes == {"a": "cancelled", "c": "cancelled"}
    # The poll that applied the result submitted the next due query.
    _wait_probe(worker)
    assert len(facade.calls) == 2
    worker._stage3_register_pool.shutdown(wait=True)


def test_probe_knob_on_skips_stale_results(monkeypatch):
    worker = _probe_worker(monkeypatch, async_on=True, req_ids=("a", "b", "c", "e"))
    gate = threading.Event()
    statuses = {"a": CANCELLED, "b": CANCELLED, "c": CANCELLED, "e": UNKNOWN}
    facade = _ProbeFacade(statuses, gate=gate)
    worker._probe_stage3_registrations(facade, 5.0)
    # Meanwhile: a got a native terminal, b left the registered sends, c got
    # an outcome; e registered anew under another uuid.
    worker._stage3_terminal_cleanup["a"] = True
    del worker._stage3_registered_sends["b"]
    worker._stage3_send_outcomes["c"] = "done"
    worker._stage3_registered_sends["e"] = _reg(99)
    gate.set()
    _wait_probe(worker)
    worker._probe_stage3_registrations(facade, 5.5)
    assert worker._stage3_send_outcomes == {"c": "done"}
    worker._stage3_register_pool.shutdown(wait=True)


def test_probe_knob_on_failure_is_logged_not_raised(monkeypatch, caplog):
    worker = _probe_worker(monkeypatch, async_on=True)
    facade = _ProbeFacade(RuntimeError("store down"))
    worker._probe_stage3_registrations(facade, 5.0)
    _wait_probe(worker)
    with caplog.at_level(logging.WARNING):
        worker._probe_stage3_registrations(facade, 5.5)
    assert worker._stage3_status_probe_job is None
    assert worker._stage3_send_outcomes == {}
    assert any("status probe failed" in r.getMessage() for r in caplog.records)
    worker._stage3_register_pool.shutdown(wait=True)
