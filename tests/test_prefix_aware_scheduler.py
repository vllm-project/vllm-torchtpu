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

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core.experimental.srpt_prefill_scheduler import SrptPrefillScheduler
from vllm_torchtpu.core.prefix_aware_scheduler import (
    DEFAULT_PAW_WINDOW,
    PrefixAwareScheduler,
    _window_from_config,
)
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    PAW_WINDOW_KEY,
)


def _make_request(
    request_id: str,
    num_tokens: int = 1000,
    arrival_time: float = 0.0,
    num_preemptions: int = 0,
    num_computed_tokens: int = 0,
    skip_reading_prefix_cache: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        arrival_time=arrival_time,
        num_preemptions=num_preemptions,
        num_computed_tokens=num_computed_tokens,
        skip_reading_prefix_cache=skip_reading_prefix_cache,
        block_hashes=[object()],
    )


def _make_scheduler(
    requests: list[SimpleNamespace],
    warmth_map: dict[str, int],
    window: int = 64,
    enable_caching: bool = True,
    raise_on_lookup: bool = False,
) -> PrefixAwareScheduler:
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    q = FCFSRequestQueue()
    for r in requests:
        q.add_request(r)
    s.waiting = q
    s.kv_holding_waiting = FCFSRequestQueue()
    s._pause_state = PauseState.UNPAUSED
    s.finished_recving_kv_req_ids = set()
    s.policy = SchedulingPolicy.FCFS
    s.WINDOW = window
    s._paw_n = 0
    s._paw_cold_tokens = 0
    s._paw_prompt_tokens = 0
    s._paw_scoring_broken = False

    coordinator = MagicMock()

    def find_hit(block_hashes, max_len):
        if raise_on_lookup:
            raise RuntimeError("simulated coordinator failure")
        for r in requests:
            if r.block_hashes is block_hashes:
                return ({}, warmth_map.get(r.request_id, 0), 0)
        return ({}, 0, 0)

    coordinator.find_longest_cache_hit.side_effect = find_hit

    kvm = MagicMock()
    kvm.enable_caching = enable_caching
    kvm.coordinator = coordinator
    s.kv_cache_manager = kvm
    return s


def test_default_knobs():
    assert PrefixAwareScheduler.WINDOW == 64


def test_promotes_warmest_within_window():
    now = time.time()
    r_cold = _make_request("cold", num_tokens=1000, arrival_time=now - 10)
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r_cold, r_warm], {"cold": 0, "warm": 800})

    expected = object()

    def schedule(throttle_prefills):
        assert throttle_prefills is True
        assert [r.request_id for r in s.waiting] == ["warm", "cold"]
        return expected

    with patch.object(AsyncScheduler, "schedule", side_effect=schedule):
        assert s.schedule(throttle_prefills=True) is expected


def test_ranks_by_uncached_tokens_not_hit_ratio():
    now = time.time()
    # 100k tokens, 90% cached -> 10k uncached tokens
    r_long = _make_request("long", num_tokens=100_000, arrival_time=now - 10)
    # 20k tokens, 80% cached -> 4k uncached tokens (fewer uncached tokens wins)
    r_short = _make_request("short", num_tokens=20_000, arrival_time=now - 5)
    s = _make_scheduler([r_long, r_short], {"long": 90_000, "short": 16_000})

    s._promote_all_waiting()
    assert [r.request_id for r in s.waiting] == ["short", "long"]


def test_fcfs_order_preserved_when_all_cold():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    s._promote_all_waiting()
    order = [r.request_id for r in s.waiting]
    assert order == ["r1", "r2"]


def test_preempted_tier_outranks_normal():
    now = time.time()
    r_preempted = _make_request(
        "preempted", num_tokens=1000, arrival_time=now - 5, num_preemptions=1
    )
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 10)
    s = _make_scheduler([r_preempted, r_warm], {"preempted": 0, "warm": 900})

    s._promote_all_waiting()
    order = [r.request_id for r in s.waiting]
    assert order == ["preempted", "warm"]


def test_window_bounds_evaluation():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 15)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 10)
    r_outside = _make_request("outside", num_tokens=1000, arrival_time=now - 5)
    # window = 2, so r_outside is beyond the inspection window
    s = _make_scheduler(
        [r1, r2, r_outside], {"r1": 100, "r2": 200, "outside": 999}, window=2
    )

    s._promote_all_waiting()
    order = [r.request_id for r in s.waiting]
    assert order[0] == "r2"  # r2 was warmest in window [r1, r2]


def test_single_or_empty_queue_is_noop():
    s = _make_scheduler([_make_request("single")], {"single": 500})
    s._promote_all_waiting()
    assert [r.request_id for r in s.waiting] == ["single"]


def test_uses_num_computed_tokens_when_present():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, num_computed_tokens=900
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    s._promote_all_waiting()
    assert [r.request_id for r in s.waiting] == ["r2", "r1"]


def test_skip_reading_prefix_cache_or_caching_disabled():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, skip_reading_prefix_cache=True
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 900})

    s._promote_all_waiting()
    assert [r.request_id for r in s.waiting] == ["r1", "r2"]

    s_disabled = _make_scheduler(
        [r1, _make_request("r3", num_tokens=1000, arrival_time=now - 5)],
        {"r1": 0, "r3": 900},
        enable_caching=False,
    )
    s_disabled._promote_all_waiting()
    assert [r.request_id for r in s_disabled.waiting] == ["r1", "r3"]


def test_coordinator_failure_falls_back_to_fcfs():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 500}, raise_on_lookup=True)

    s._promote_all_waiting()
    assert [r.request_id for r in s.waiting] == ["r1", "r2"]
    assert s._paw_scoring_broken is True


def test_promotes_waiting_even_when_kv_holding_waiting_is_nonempty():
    now = time.time()
    r_hold_cold = _make_request(
        "hold_cold", num_tokens=1000, arrival_time=now - 20, num_computed_tokens=200
    )
    r_hold_warm = _make_request(
        "hold_warm", num_tokens=1000, arrival_time=now - 15, num_computed_tokens=900
    )
    r_wait_cold = _make_request("wait_cold", num_tokens=1000, arrival_time=now - 10)
    r_wait_warm = _make_request("wait_warm", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler(
        [r_wait_cold, r_wait_warm],
        {"wait_cold": 0, "wait_warm": 800},
    )
    s.kv_holding_waiting.add_request(r_hold_cold)
    s.kv_holding_waiting.add_request(r_hold_warm)

    expected = object()

    def _schedule(throttle_prefills):
        assert [r.request_id for r in s.kv_holding_waiting] == [
            "hold_warm",
            "hold_cold",
        ]
        assert [r.request_id for r in s.waiting] == ["wait_warm", "wait_cold"]
        return expected

    with patch.object(AsyncScheduler, "schedule", side_effect=_schedule):
        assert s.schedule() is expected


def test_external_cache_pruning_keeps_both_waiting_queues():
    now = time.time()
    r_hold_a = _make_request(
        "hold_a", num_tokens=1000, arrival_time=now - 12, num_computed_tokens=200
    )
    r_hold_b = _make_request(
        "hold_b", num_tokens=1000, arrival_time=now - 10, num_computed_tokens=800
    )
    r_wait_a = _make_request("wait_a", num_tokens=1000, arrival_time=now - 8)
    r_wait_b = _make_request("wait_b", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler(
        [r_wait_a, r_wait_b],
        {"wait_a": 0, "wait_b": 500},
        window=2,
    )
    s.kv_holding_waiting.add_request(r_hold_a)
    s.kv_holding_waiting.add_request(r_hold_b)
    # Exceed 4 * WINDOW = 8 entries so cache pruning runs.
    s._paw_external_cache = {
        "hold_a": (0, 1, 500, 1),
        "hold_b": (0, 1, 700, 1),
        "wait_a": (0, 1, 100, 1),
        "wait_b": (0, 1, 200, 1),
        **{f"stale_{i}": (0, 1, 0, 0) for i in range(8)},
    }

    with patch.object(AsyncScheduler, "schedule", return_value=object()):
        s.schedule()
    assert set(s._paw_external_cache) == {"hold_a", "hold_b", "wait_a", "wait_b"}


def test_pause_states_gate_waiting_queues():
    now = time.time()
    r_hold_cold = _make_request(
        "hold_cold", num_tokens=1000, arrival_time=now - 20, num_computed_tokens=200
    )
    r_hold_warm = _make_request(
        "hold_warm", num_tokens=1000, arrival_time=now - 15, num_computed_tokens=900
    )
    r_wait_cold = _make_request("wait_cold", num_tokens=1000, arrival_time=now - 10)
    r_wait_warm = _make_request("wait_warm", num_tokens=1000, arrival_time=now - 5)

    # PAUSED_ALL: neither queue is promoted.
    s_all = _make_scheduler(
        [r_wait_cold, r_wait_warm], {"wait_cold": 0, "wait_warm": 800}
    )
    s_all.kv_holding_waiting.add_request(r_hold_cold)
    s_all.kv_holding_waiting.add_request(r_hold_warm)
    s_all._pause_state = PauseState.PAUSED_ALL
    s_all._promote_all_waiting()
    assert [r.request_id for r in s_all.kv_holding_waiting] == [
        "hold_cold",
        "hold_warm",
    ]
    assert [r.request_id for r in s_all.waiting] == ["wait_cold", "wait_warm"]

    # PAUSED_NEW: kv_holding_waiting IS promoted, waiting is NOT.
    s_new = _make_scheduler(
        [r_wait_cold, r_wait_warm], {"wait_cold": 0, "wait_warm": 800}
    )
    s_new.kv_holding_waiting.add_request(r_hold_cold)
    s_new.kv_holding_waiting.add_request(r_hold_warm)
    s_new._pause_state = PauseState.PAUSED_NEW
    s_new._promote_all_waiting()
    assert [r.request_id for r in s_new.kv_holding_waiting] == [
        "hold_warm",
        "hold_cold",
    ]
    assert [r.request_id for r in s_new.waiting] == ["wait_cold", "wait_warm"]


def test_srpt_prefill_scheduler_scans_both_queues_and_completed_kv_loads():
    s = SrptPrefillScheduler.__new__(SrptPrefillScheduler)
    s.running = []
    s.waiting = FCFSRequestQueue()
    s.kv_holding_waiting = FCFSRequestQueue()
    s._pause_state = PauseState.UNPAUSED
    s.finished_recving_kv_req_ids = set()
    s._stalled_steps = {}
    s._hold_backoff = {"hold": (1, 5), "wait": (1, 5), "gone": (1, 5)}

    r_hold = _make_request("hold", num_tokens=1000)
    r_hold.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    r_wait = _make_request("wait", num_tokens=1000)
    r_wait.status = RequestStatus.WAITING
    s.kv_holding_waiting.add_request(r_hold)
    s.waiting.add_request(r_wait)

    # Unfinished remote KV load is skipped; waiting request is next.
    assert s._next_waiting() is r_wait
    s._prune_hold_state()
    assert set(s._hold_backoff) == {"hold", "wait"}

    # Once remote KV load completes, r_hold becomes next ahead of r_wait.
    s.finished_recving_kv_req_ids.add("hold")
    assert s._next_waiting() is r_hold

    # Under PAUSED_NEW / PAUSED_ALL, _prune_hold_state must preserve backoff
    # entries for still-queued waiting requests (liveness != eligibility).
    s._pause_state = PauseState.PAUSED_NEW
    s._prune_hold_state()
    assert set(s._hold_backoff) == {"hold", "wait"}

    # Under PAUSED_ALL, no waiting request is eligible, yet backoff persists.
    s._pause_state = PauseState.PAUSED_ALL
    assert s._next_waiting() is None
    s._prune_hold_state()
    assert set(s._hold_backoff) == {"hold", "wait"}


def test_window_from_config_defaults_parses_and_validates():
    assert PAW_WINDOW_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert _window_from_config(None) == DEFAULT_PAW_WINDOW
    assert (
        _window_from_config(SimpleNamespace(additional_config={})) == DEFAULT_PAW_WINDOW
    )
    assert _window_from_config(SimpleNamespace(additional_config={}), default=32) == 32
    assert (
        _window_from_config(SimpleNamespace(additional_config={PAW_WINDOW_KEY: 1})) == 1
    )
    assert (
        _window_from_config(SimpleNamespace(additional_config={PAW_WINDOW_KEY: 256}))
        == 256
    )
    assert (
        _window_from_config(SimpleNamespace(additional_config={PAW_WINDOW_KEY: "128"}))
        == 128
    )

    for bad in (True, False, 0, -4, 1.5, 64.0, None, "abc", []):
        with pytest.raises(ValueError, match="paw_window"):
            _window_from_config(
                SimpleNamespace(additional_config={PAW_WINDOW_KEY: bad})
            )
