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
"""kv_load_pacing: per-pass remote-load starts (VLLM_TPU_KV_LOAD_STARTS_PER_STEP)
and the in-flight remote-load cap (additional_config kv_max_remote_pulls)."""

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core import kv_load_pacing as P
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    KV_MAX_REMOTE_PULLS_KEY,
)


@pytest.fixture
def patched(monkeypatch):
    """Install the pacing wrappers over stub base methods; restore after."""
    monkeypatch.setattr(Scheduler, "schedule", lambda self, *a, **k: None)
    monkeypatch.setattr(
        Scheduler, "_handle_blocked_waiting_request", lambda self, r: True
    )

    def install(starts):
        P.enable_kv_load_pacing(starts)

    return install


def _sched(pulls=0, role="kv_consumer"):
    s = Scheduler.__new__(Scheduler)
    extra = {KV_MAX_REMOTE_PULLS_KEY: pulls} if pulls else {}
    s.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role), additional_config=extra
    )
    s.connector = object()
    s.requests = {}
    s.finished_recving_kv_req_ids = set()
    return s


def _remote(s, rid):
    r = SimpleNamespace(
        request_id=rid,
        status=RequestStatus.WAITING,
        num_computed_tokens=0,
        skip_reading_prefix_cache=False,
        kv_transfer_params={"uuid": 7, "num_tokens": 1000},
    )
    s.requests[rid] = r
    return r


def _start(r):
    # Upstream allocated the blocks and started the load.
    r.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    r.kv_transfer_params["_remote_kv_processed"] = True


def test_key_is_hash_ignored():
    assert KV_MAX_REMOTE_PULLS_KEY == "kv_max_remote_pulls"
    assert KV_MAX_REMOTE_PULLS_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


@pytest.mark.parametrize("starts", [0, 4])
def test_in_flight_cap_holds_until_a_load_lands(patched, starts):
    patched(starts)
    s = _sched(pulls=2)
    rs = [_remote(s, f"r{i}") for i in range(4)]
    local = SimpleNamespace(
        request_id="local", status=RequestStatus.WAITING, num_computed_tokens=0,
        skip_reading_prefix_cache=False, kv_transfer_params=None,
    )
    s.schedule()
    for r in rs[:2]:
        assert s._handle_blocked_waiting_request(r) is True
        _start(r)
    assert s._handle_blocked_waiting_request(rs[2]) is False
    assert s._handle_blocked_waiting_request(local) is True
    s.schedule()
    assert s._handle_blocked_waiting_request(rs[2]) is False
    s.finished_recving_kv_req_ids.add("r0")  # r0 landed
    s.schedule()
    assert s._handle_blocked_waiting_request(rs[2]) is True
    _start(rs[2])
    assert s._handle_blocked_waiting_request(rs[3]) is False
    assert s.__dict__[P._PULLS][2] == 3


def test_first_hold_is_noted_once(patched):
    patched(0)
    s = _sched(pulls=1)
    seen = []
    s.connector = SimpleNamespace(note_pull_pending=lambda r: seen.append(r.request_id))
    a, b, c = _remote(s, "a"), _remote(s, "b"), _remote(s, "c")
    s.schedule()
    assert s._handle_blocked_waiting_request(a) is True
    _start(a)
    for _ in range(3):
        assert s._handle_blocked_waiting_request(b) is False
        assert s._handle_blocked_waiting_request(c) is False
        s.schedule()
    assert seen == ["b", "c"]
    s.finished_recving_kv_req_ids.add("a")
    s.schedule()
    assert s._handle_blocked_waiting_request(b) is True
    _start(b)
    s.schedule()
    assert s.__dict__[P._PULLS][3] == {"c"}


def test_hold_without_note_hook(patched):
    patched(0)
    s = _sched(pulls=1)  # connector = object(): no note_pull_pending
    a, b = _remote(s, "a"), _remote(s, "b")
    s.schedule()
    assert s._handle_blocked_waiting_request(a) is True
    _start(a)
    assert s._handle_blocked_waiting_request(b) is False


def test_skipped_admission_is_pruned(patched):
    patched(0)
    s = _sched(pulls=1)
    a, b = _remote(s, "a"), _remote(s, "b")
    s.schedule()
    assert s._handle_blocked_waiting_request(a) is True
    assert s._handle_blocked_waiting_request(b) is False
    s.schedule()  # a never left WAITING (upstream skipped it)
    assert s._handle_blocked_waiting_request(a) is True


def test_starts_per_pass_still_apply_under_the_in_flight_cap(patched):
    patched(1)
    s = _sched(pulls=8)
    a, b = _remote(s, "a"), _remote(s, "b")
    s.schedule()
    assert s._handle_blocked_waiting_request(a) is True
    _start(a)
    assert s._handle_blocked_waiting_request(b) is False  # 1 start per pass
    s.schedule()
    assert s._handle_blocked_waiting_request(b) is True


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_off_passes_through(patched, role):
    patched(0)
    s = _sched(pulls=0 if role == "kv_consumer" else 1, role=role)
    rs = [_remote(s, f"r{i}") for i in range(16)]
    s.schedule()
    for r in rs:
        assert s._handle_blocked_waiting_request(r) is True
        _start(r)


def test_bad_value_raises(patched):
    patched(0)
    s = _sched()
    s.vllm_config.additional_config = {KV_MAX_REMOTE_PULLS_KEY: -1}
    with pytest.raises(ValueError):
        s.schedule()
