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
"""A producer's native send terminal that arrives before the step thread
recorded its registration is held for that registration, not dropped to the
status probe or TTL."""

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc


def _worker():
    worker = object.__new__(tc.TPURaidenConnectorWorker)
    worker._stage3_registered_sends = {}
    worker._stage3_send_outcomes = {}
    worker._stage3_terminal_sends = {}
    worker._stage3_reported_sends = set()
    return worker


def _reg():
    return tc._Stage3RegisteredSend(
        uuid=5, local_block_ids=[1], num_tokens=1, expiration_time=float("inf")
    )


def test_early_done_waits_for_registration():
    worker = _worker()
    worker._stage3_record_producer_send_terminals({"r.c3"}, set())
    assert worker._stage3_send_outcomes == {}
    worker._stage3_registered_sends["r.c3"] = _reg()
    worker._stage3_record_producer_send_terminals(set(), set())
    assert worker._stage3_send_outcomes == {"r.c3": "done"}
    assert worker._stage3_early_terminals == {}


def test_early_failure_keeps_failed():
    worker = _worker()
    worker._stage3_record_producer_send_terminals(set(), {"r.c1"})
    worker._stage3_registered_sends["r.c1"] = _reg()
    worker._stage3_record_producer_send_terminals(set(), set())
    assert worker._stage3_send_outcomes == {"r.c1": "failed"}


def test_unclaimed_early_terminal_expires(monkeypatch):
    worker = _worker()
    clock = [100.0]
    monkeypatch.setattr(tc.time, "monotonic", lambda: clock[0])
    worker._stage3_record_producer_send_terminals({"gone"}, set())
    clock[0] += tc._STAGE3_EARLY_TERMINAL_S + 1
    worker._stage3_record_producer_send_terminals(set(), set())
    assert worker._stage3_early_terminals == {}
    worker._stage3_registered_sends["gone"] = _reg()
    worker._stage3_record_producer_send_terminals(set(), set())
    assert worker._stage3_send_outcomes == {}


def test_replayed_terminal_is_not_held():
    worker = _worker()
    worker._stage3_reported_sends.add("old")
    worker._stage3_record_producer_send_terminals({"old"}, set())
    assert worker._stage3_early_terminals == {}
