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
"""``tpu_scheduler.prefix_aware_levers``: PrefixAwareScheduler's decode-leg
levers on an engine that is not a KV consumer."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.config import KVTransferConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core.packed_ids import PackedPromptIds
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler

# The engines that are not KV consumers: no KV transfer, a KV producer, and
# kv_both (an offloading connector on an aggregated engine).
OTHER_ROLES = [None, "kv_producer", "kv_both"]

# ---------------- the scheduler ----------------


def _built(monkeypatch, role, section=None, calls=None):
    """Runs PrefixAwareScheduler.__init__ over a stub base __init__ for an
    engine with KV role ``role`` and ``section`` as its tpu_scheduler
    options; ``calls`` records the memo set-up."""
    kv_transfer_config = (
        None
        if role is None
        else KVTransferConfig(kv_connector="TPURaidenConnector", kv_role=role)
    )
    connector = None if role is None else object()

    def fake_init(self, *args, **kwargs):
        self.vllm_config = SimpleNamespace(
            kv_transfer_config=kv_transfer_config,
            additional_config=None if section is None else {"tpu_scheduler": section},
            scheduler_config=SimpleNamespace(max_num_seqs=8),
        )
        self.connector = connector
        self.kv_cache_manager = MagicMock()
        # Enough for decode_inflight_throttle, so only the role refuses it.
        self.dcp_world_size = 4

    calls = [] if calls is None else calls
    monkeypatch.setattr(AsyncScheduler, "__init__", fake_init)
    monkeypatch.setattr(
        PrefixAwareScheduler, "_enable_memo_xstep", lambda self: calls.append("memo")
    )
    return PrefixAwareScheduler()


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("role", OTHER_ROLES)
def test_the_option_turns_the_levers_on_off_a_kv_consumer(monkeypatch, role, on):
    calls = []
    s = _built(monkeypatch, role, {"prefix_aware_levers": on}, calls=calls)
    assert s._is_kv_consumer is False
    assert s._levers_on() is on
    assert calls == (["memo"] if on else [])


@pytest.mark.parametrize("on", [False, True])
def test_on_a_kv_consumer_the_option_changes_nothing(monkeypatch, caplog, on):
    calls = []
    with caplog.at_level("INFO"):
        s = _built(monkeypatch, "kv_consumer", {"prefix_aware_levers": on}, calls=calls)
    # The levers run either way.
    assert s._levers_on() and calls == ["memo"]
    assert s._levers_switch is False
    assert ("adds nothing on a KV consumer" in caplog.text) is on


@pytest.mark.parametrize("option", ["kv_prefetch", "decode_inflight_throttle"])
@pytest.mark.parametrize("role", OTHER_ROLES)
def test_the_levers_leave_the_kv_consumer_refusals(monkeypatch, role, option):
    """The levers do not make an engine a KV consumer: the options that
    start or throttle remote loads stay refused."""
    with pytest.raises(ValueError, match=f"{option} .*needs a KV consumer"):
        _built(monkeypatch, role, {"prefix_aware_levers": True, option: True})


def _make_request(request_id, arrival_time):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=1000,
        arrival_time=arrival_time,
        num_preemptions=0,
        num_computed_tokens=0,
        skip_reading_prefix_cache=False,
        block_hashes=[object()],
        status=RequestStatus.WAITING,
    )


def _running_request(request_id, prompt, computed):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt,
        num_computed_tokens=computed,
        status=RequestStatus.RUNNING,
    )


def _step_ready(s, warmth):
    """Gives a built scheduler two queued and two KV-holding requests (one
    of each cached ``warmth`` tokens deep), a partial prefill ahead of a
    decoder in ``running``, and what the levers' telemetry reads."""
    now = time.time()
    queued = [_make_request("cold", now - 10), _make_request("warm", now - 5)]
    holding = [
        _make_request("hold_cold", now - 10),
        _make_request("hold_warm", now - 5),
    ]
    hits = {"warm": warmth, "hold_warm": warmth}

    def find_hit(block_hashes, max_len):
        for r in queued + holding:
            if r.block_hashes is block_hashes:
                return ({}, hits.get(r.request_id, 0), 0)
        return ({}, 0, 0)

    s.kv_cache_manager.enable_caching = True
    s.kv_cache_manager.coordinator.find_longest_cache_hit.side_effect = find_hit
    s.waiting = FCFSRequestQueue()
    for r in queued:
        s.waiting.add_request(r)
    s.kv_holding_waiting = FCFSRequestQueue()
    for r in holding:
        s.kv_holding_waiting.add_request(r)
    s.policy = SchedulingPolicy.FCFS
    s.running = [
        _running_request("p1", prompt=10_000, computed=640),
        _running_request("d1", prompt=500, computed=501),
    ]
    s._inflight_prefills = set()
    s.max_num_active_reqs = 8
    s.num_waiting_for_streaming_input = 0
    # A list: the stand-in requests are not hashable.
    s.deferred_waiting = []
    s.max_num_scheduled_tokens = 8192
    s.block_size = 16


def _new_request(prompt):
    return SimpleNamespace(
        prompt_token_ids=prompt,
        mm_features=None,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        sampling_params=SimpleNamespace(
            thinking_token_budget=None, prompt_logprobs=None, extra_args=None
        ),
    )


def _fake_cached(self, *args, **kwargs):
    return CachedRequestData(
        req_ids=["a"],
        resumed_req_ids=set(),
        new_token_ids=[],
        all_token_ids={"a": [1, 2, 3, 4, 5]},
        new_block_ids=[None],
        num_computed_tokens=[3],
        num_output_tokens=[2],
    )


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("role", OTHER_ROLES)
def test_schedule_runs_the_decode_leg_levers_with_the_option(monkeypatch, role, on):
    """With the option: decoders ahead of partial prefills, the warmest
    request of both waiting queues promoted, packed prompt ids and the
    trimmed resend. Without it: the warmest-first admission alone."""
    s = _built(monkeypatch, role, {"prefix_aware_levers": on})
    _step_ready(s, warmth=800)
    prompt = list(range(4096))
    new_req = _new_request(prompt)
    out = SimpleNamespace(scheduled_new_reqs=[new_req], total_num_scheduled_tokens=1)
    seen = {}

    def fake_schedule(self, *args, **kwargs):
        seen["running"] = [r.request_id for r in self.running]
        return out

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    monkeypatch.setattr(AsyncScheduler, "_make_cached_request_data", _fake_cached)
    monkeypatch.setattr(Scheduler, "_inflight_prefill_reserved_blocks", lambda s: 0)
    assert s.schedule() is out
    cached = s._make_cached_request_data([], [], {}, {}, {})
    assert [r.request_id for r in s.kv_holding_waiting] == ["hold_warm", "hold_cold"]
    if on:
        assert seen["running"] == ["d1", "p1"]
        assert [r.request_id for r in s.waiting] == ["warm", "cold"]
        assert isinstance(new_req.prompt_token_ids, PackedPromptIds)
        assert cached.all_token_ids == {"a": [4, 5]}
    else:
        assert seen["running"] == ["p1", "d1"]
        assert [r.request_id for r in s.waiting] == ["cold", "warm"]
        assert new_req.prompt_token_ids is prompt
        assert cached.all_token_ids == {"a": [1, 2, 3, 4, 5]}


@pytest.mark.parametrize("on", [False, True])
def test_the_levers_telemetry_records_why_the_waiting_loop_stopped(monkeypatch, on):
    s = _built(monkeypatch, "kv_both", {"prefix_aware_levers": on})
    s._step_wait_event = None
    s._note_waiting_stop(SimpleNamespace(status=RequestStatus.WAITING), "align0")
    assert s._step_wait_event == ("align0" if on else None)
