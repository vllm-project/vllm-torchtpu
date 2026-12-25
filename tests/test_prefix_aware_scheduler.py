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
    DEFAULT_PAW_EXTERNAL_WEIGHT,
    DEFAULT_PAW_MAX_INFLIGHT_LOADS,
    DEFAULT_PAW_WINDOW,
    PrefixAwareScheduler,
    _external_weight_from_config,
    _max_inflight_loads_from_config,
    _window_from_config,
)
from vllm_torchtpu.runner.utils import (
    HASH_IGNORED_ADDITIONAL_CONFIG_KEYS,
    PAW_EXTERNAL_WEIGHT_KEY,
    PAW_MAX_INFLIGHT_LOADS_KEY,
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


def test_external_weight_and_inflight_load_config_validation():
    assert PAW_EXTERNAL_WEIGHT_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert PAW_MAX_INFLIGHT_LOADS_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

    assert _external_weight_from_config(None) == DEFAULT_PAW_EXTERNAL_WEIGHT
    assert (
        _external_weight_from_config(
            SimpleNamespace(additional_config={PAW_EXTERNAL_WEIGHT_KEY: 0.0})
        )
        == 0.0
    )
    assert (
        _external_weight_from_config(
            SimpleNamespace(additional_config={PAW_EXTERNAL_WEIGHT_KEY: "0.75"})
        )
        == 0.75
    )
    for bad in (True, False, -0.1, 1.01, float("nan"), float("inf"), None, "x", []):
        with pytest.raises(ValueError, match="paw_external_weight"):
            _external_weight_from_config(
                SimpleNamespace(additional_config={PAW_EXTERNAL_WEIGHT_KEY: bad})
            )

    assert _max_inflight_loads_from_config(None) == DEFAULT_PAW_MAX_INFLIGHT_LOADS
    assert (
        _max_inflight_loads_from_config(
            SimpleNamespace(additional_config={PAW_MAX_INFLIGHT_LOADS_KEY: 0})
        )
        == 0
    )
    assert (
        _max_inflight_loads_from_config(
            SimpleNamespace(additional_config={PAW_MAX_INFLIGHT_LOADS_KEY: "4"})
        )
        == 4
    )
    for bad in (True, False, -1, 1.5, 4.0, None, "x", []):
        with pytest.raises(ValueError, match="paw_max_inflight_loads"):
            _max_inflight_loads_from_config(
                SimpleNamespace(additional_config={PAW_MAX_INFLIGHT_LOADS_KEY: bad})
            )


def test_external_weight_prioritizes_hbm_over_host_while_beating_cold():
    now = time.time()
    r_cold = _make_request("cold", num_tokens=100_000, arrival_time=now - 30)
    r_ext = _make_request("ext", num_tokens=100_000, arrival_time=now - 20)
    r_hbm = _make_request("hbm", num_tokens=100_000, arrival_time=now - 10)
    r_done = _make_request(
        "done", num_tokens=100_000, arrival_time=now - 5, num_computed_tokens=96_000
    )
    probe = SimpleNamespace(
        peek_external_prefix_tokens=lambda req, local: 96_000
        if req.request_id == "ext"
        else 0
    )

    # Default weight=1.0: older external ties local on cold_tokens=4000 and wins.
    s_eq = _make_scheduler([r_cold, r_ext, r_hbm], {"cold": 0, "ext": 0, "hbm": 96_000})
    s_eq._paw_probe = probe
    s_eq._paw_external_cache = {}
    s_eq._promote_all_waiting()
    assert [r.request_id for r in s_eq.waiting][0] == "ext"

    # Discounted weight=0.8: HBM (4k) beats external (23.2k), which beats cold (100k).
    s_wt = _make_scheduler([r_cold, r_ext, r_hbm], {"cold": 0, "ext": 0, "hbm": 96_000})
    s_wt._paw_probe = probe
    s_wt._paw_external_cache = {}
    s_wt._paw_external_weight = 0.8
    rank_ext, warmth_ext = s_wt._rank_and_warmth(r_ext)
    rank_hbm, warmth_hbm = s_wt._rank_and_warmth(r_hbm)
    rank_cold, _ = s_wt._rank_and_warmth(r_cold)
    rank_done, warmth_done = s_wt._rank_and_warmth(r_done)
    assert warmth_ext == 96_000
    assert warmth_hbm == 96_000
    assert warmth_done == 96_000
    assert rank_hbm < rank_done < rank_ext < rank_cold
    s_wt._promote_all_waiting()
    assert [r.request_id for r in s_wt.waiting][0] == "hbm"


def test_max_inflight_loads_caps_external_starts_and_allows_hbm_and_finished():
    now = time.time()
    r_inf1 = _make_request("inf1", num_tokens=1000, arrival_time=now - 30)
    r_inf1.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    r_pd_other = _make_request("pd_other", num_tokens=1000, arrival_time=now - 28)
    r_pd_other.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    r_fin = _make_request(
        "fin", num_tokens=1000, arrival_time=now - 25, num_computed_tokens=800
    )
    r_fin.status = RequestStatus.WAITING_FOR_REMOTE_KVS

    r_ext1 = _make_request("ext1", num_tokens=1000, arrival_time=now - 20)
    r_ext1.status = RequestStatus.WAITING
    r_ext2 = _make_request("ext2", num_tokens=1000, arrival_time=now - 15)
    r_ext2.status = RequestStatus.WAITING
    r_preempt_ext = _make_request(
        "preempt_ext", num_tokens=1000, arrival_time=now - 12, num_preemptions=1
    )
    r_preempt_ext.status = RequestStatus.PREEMPTED
    r_hbm = _make_request("hbm", num_tokens=1000, arrival_time=now - 10)
    r_hbm.status = RequestStatus.WAITING

    s = _make_scheduler(
        [r_ext1, r_ext2, r_preempt_ext, r_hbm],
        {"ext1": 0, "ext2": 0, "preempt_ext": 0, "hbm": 800},
    )
    s.kv_holding_waiting.add_request(r_inf1)
    s.kv_holding_waiting.add_request(r_pd_other)
    s.kv_holding_waiting.add_request(r_fin)
    s.finished_recving_kv_req_ids.add("fin")
    # Only inf1 and fin were admitted through this host-load gate; pd_other is
    # an unrelated remote KV transfer (e.g. P/D pull) and must not consume cap.
    s._paw_gated_load_ids = {"inf1", "fin", "stale_gone"}
    s._paw_step_has_ext = {}
    s._paw_probe = SimpleNamespace(
        peek_external_prefix_tokens=lambda req, local: 800
        if req.request_id in {"ext1", "ext2", "preempt_ext"}
        else 0
    )
    s._paw_external_cache = {}
    s._paw_max_inflight_loads = 2

    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True
    ):
        s._refresh_inflight_loads()
        # Only gated unfinished inf1 counts; fin, pd_other, and stale_gone do not.
        assert s._paw_inflight_loads == 1
        assert s._paw_gated_load_ids == {"inf1"}
        # Finished load passes without consuming an in-flight slot.
        assert s._handle_blocked_waiting_request(r_fin) is True
        assert s._paw_inflight_loads == 1
        # First new external load takes the remaining slot (1 -> 2).
        assert s._handle_blocked_waiting_request(r_ext1) is True
        assert s._paw_inflight_loads == 2
        assert "ext1" in s._paw_gated_load_ids
        # Both WAITING and PREEMPTED host-load requests are deferred while at cap.
        assert s._handle_blocked_waiting_request(r_ext2) is False
        assert s._handle_blocked_waiting_request(r_preempt_ext) is False
        # HBM-only request still proceeds immediately.
        assert s._handle_blocked_waiting_request(r_hbm) is True


def test_probe_refresh_steps_and_max_probes_per_step_config():
    from vllm_torchtpu.core.prefix_aware_scheduler import (
        DEFAULT_PAW_EXTERNAL_PROBE_REFRESH_STEPS,
        DEFAULT_PAW_MAX_PROBES_PER_STEP,
        _external_probe_refresh_steps_from_config,
        _max_probes_per_step_from_config,
    )
    from vllm_torchtpu.runner.utils import (
        PAW_EXTERNAL_PROBE_REFRESH_STEPS_KEY,
        PAW_MAX_PROBES_PER_STEP_KEY,
    )

    assert (
        _external_probe_refresh_steps_from_config(None)
        == DEFAULT_PAW_EXTERNAL_PROBE_REFRESH_STEPS
    )
    assert _max_probes_per_step_from_config(None) == DEFAULT_PAW_MAX_PROBES_PER_STEP
    assert (
        _external_probe_refresh_steps_from_config(
            SimpleNamespace(
                additional_config={PAW_EXTERNAL_PROBE_REFRESH_STEPS_KEY: 32}
            )
        )
        == 32
    )
    assert (
        _max_probes_per_step_from_config(
            SimpleNamespace(additional_config={PAW_MAX_PROBES_PER_STEP_KEY: "8"})
        )
        == 8
    )
    for bad in (0, -1, True, 1.5, "x"):
        with pytest.raises(ValueError, match="paw_external_probe_refresh_steps"):
            _external_probe_refresh_steps_from_config(
                SimpleNamespace(
                    additional_config={PAW_EXTERNAL_PROBE_REFRESH_STEPS_KEY: bad}
                )
            )
    for bad in (-1, False, 1.5, "x"):
        with pytest.raises(ValueError, match="paw_max_probes_per_step"):
            _max_probes_per_step_from_config(
                SimpleNamespace(additional_config={PAW_MAX_PROBES_PER_STEP_KEY: bad})
            )


def test_max_probes_per_step_bounds_ranking_rpcs_and_preserves_admission_gate():
    now = time.time()
    reqs = [
        _make_request(f"r{i}", num_tokens=10_000, arrival_time=now - (10 - i))
        for i in range(5)
    ]
    for r in reqs:
        r.status = RequestStatus.WAITING
    probe_calls: list[str] = []

    def fake_probe(req, local):
        probe_calls.append(req.request_id)
        return 8_000 if req.request_id in {"r1", "r4"} else 2_000

    s = _make_scheduler(reqs, {r.request_id: 0 for r in reqs})
    s._paw_probe = SimpleNamespace(peek_external_prefix_tokens=fake_probe)
    s._paw_external_cache = {}
    s._paw_external_probe_refresh_steps = 4
    s._paw_max_probes_per_step = 2
    s._paw_max_inflight_loads = 1
    s._paw_step_has_ext = {}

    # Step 1: only 2 probes allowed during ranking (r0, r1); r2..r4 deferred.
    s._promote_all_waiting()
    assert len(probe_calls) == 2
    assert set(probe_calls) == {"r0", "r1"}
    # Deferred uncached r4 must NOT be cached as external=False in _paw_step_has_ext,
    # and with the step budget exhausted the gate conservatively assumes an
    # external load without issuing an extra RPC.
    assert "r4" not in s._paw_step_has_ext
    assert s._would_start_external_load(reqs[4]) is True
    assert len(probe_calls) == 2
    # When step budget still has room, the gate probes r4 exactly.
    s._paw_step_probes = 1
    assert s._would_start_external_load(reqs[4]) is True
    assert probe_calls[-1] == "r4"

    # Step 2: budget resets; r0/r1/r4 are fresh in cache, so r2/r3 get probed.
    probe_calls.clear()
    s._promote_all_waiting()
    assert len(probe_calls) == 2
    assert set(probe_calls) == {"r2", "r3"}

    # Step 3: all 5 are fresh -> 0 probes issued.
    probe_calls.clear()
    s._promote_all_waiting()
    assert probe_calls == []

    # Step 5: r0/r1/r4 expire (step 5 - 1 >= 4), capped at 2 refreshes per step,
    # and deferred stale entries retain their cached warmth for ranking without
    # seeding _paw_step_has_ext.
    probe_calls.clear()
    s._paw_step = 4  # _promote_all_waiting increments to 5
    s._promote_all_waiting()
    assert len(probe_calls) == 2
    # Check local growth adjustment when deferred on stale cache:
    s._paw_step_probes = s._paw_max_probes_per_step
    s._paw_external_cache["r1"] = (1_000, len(reqs[1].block_hashes), 7_000, 0)
    assert s._external_warmth(reqs[1], local=3_000, allow_defer=True) == 5_000
    assert s._external_warmth(reqs[1], local=0, allow_defer=True) == 7_000


def test_max_probes_per_step_bounds_spacing_scheduler_and_stale_gate():
    from vllm_torchtpu.core.prefill_spacing_scheduler import SyncPrefillSpacingScheduler

    class _HashableReq(SimpleNamespace):
        def __hash__(self) -> int:
            return hash(self.request_id)

    now = time.time()
    reqs = [
        _HashableReq(
            request_id=f"s{i}",
            num_tokens=10_000,
            arrival_time=now - (20 - i),
            num_preemptions=0,
            num_computed_tokens=0,
            skip_reading_prefix_cache=False,
            block_hashes=[object()],
            status=RequestStatus.WAITING,
        )
        for i in range(8)
    ]
    ext_map = {r.request_id: 0 for r in reqs}
    probe_calls: list[str] = []

    def fake_probe(req, local):
        probe_calls.append(req.request_id)
        return ext_map[req.request_id]

    base = _make_scheduler(reqs, {r.request_id: 0 for r in reqs})
    s = object.__new__(SyncPrefillSpacingScheduler)
    s.policy = SchedulingPolicy.FCFS
    s.waiting = base.waiting
    s.kv_holding_waiting = FCFSRequestQueue()
    s._pause_state = PauseState.UNPAUSED
    s.running = []
    s.WINDOW = 64
    s.srpt = False
    s._rescue_wait_s = 0.0
    s._sorted_at_step = -1
    s.current_step = 1
    s._paw_scoring_broken = False
    s._paw_probe = SimpleNamespace(peek_external_prefix_tokens=fake_probe)
    s._paw_external_weight = 1.0
    s._paw_external_cache = {}
    s._paw_external_probe_refresh_steps = 4
    s._paw_max_probes_per_step = 2
    s._paw_step_probes = 0
    s._paw_step = 0
    s._paw_max_inflight_loads = 4
    s._paw_inflight_loads = 0
    s._paw_gated_load_ids = set()
    s._paw_step_has_ext = {}
    s._paw_max_wait_s = 0.0
    s._sib_hold = False
    s._sib_max_s = 0.0
    s._sib_first = None
    s._sib_local = None
    s._window_cold = []
    s._window_key = []
    s.finished_recving_kv_req_ids = set()
    s.kv_cache_manager = base.kv_cache_manager

    # With 8 waiting reqs, cap=2, and paw_max_inflight_loads=4,
    # _promote_all_waiting() MUST issue strictly <= 2 probes total (not 8!).
    s._promote_all_waiting()
    assert len(probe_calls) == 2

    # Stale cache gate check (P1-3): s0 was cached at step 1 with ext=0,
    # host later populates 8000 tokens for s0, and at step 6 another req uses
    # the 1-probe budget. s0's stale ext=0 must NOT seed _paw_step_has_ext or
    # bypass the gate.
    s._paw_max_probes_per_step = 1
    s._paw_max_inflight_loads = 1
    s._paw_external_cache = {
        "s0": (0, len(reqs[0].block_hashes), 0, 1),
    }
    ext_map["s0"] = 8_000
    q2 = FCFSRequestQueue()
    q2.add_request(reqs[7])
    q2.add_request(reqs[0])
    s.waiting = q2
    s.current_step = 6
    s._paw_step = 5
    probe_calls.clear()
    s._promote_all_waiting()
    assert probe_calls == ["s7"]
    assert "s0" not in s._paw_step_has_ext
    assert s._would_start_external_load(reqs[0]) is True
    assert probe_calls == ["s7"]


def test_remote_weight_config_validation_and_hash_ignored():
    from vllm_torchtpu.core.prefix_aware_scheduler import _remote_weight_from_config
    from vllm_torchtpu.runner.utils import PAW_REMOTE_WEIGHT_KEY

    assert PAW_REMOTE_WEIGHT_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert _remote_weight_from_config(None) is None
    assert _remote_weight_from_config(SimpleNamespace(additional_config={})) is None
    assert (
        _remote_weight_from_config(
            SimpleNamespace(additional_config={PAW_REMOTE_WEIGHT_KEY: "0.65"})
        )
        == 0.65
    )
    for bad in (True, False, -0.1, 1.05, float("nan"), float("inf"), None, "x"):
        with pytest.raises(ValueError, match="paw_remote_weight"):
            _remote_weight_from_config(
                SimpleNamespace(additional_config={PAW_REMOTE_WEIGHT_KEY: bad})
            )


def test_tiered_probe_weights_local_dram_above_remote_and_handles_erasure_and_rescue():
    from vllm_torchtpu.core.prefill_spacing_scheduler import SyncPrefillSpacingScheduler

    now = time.time()
    r_local_dram = _make_request("local_dram", num_tokens=100_000, arrival_time=now - 5)
    r_mixed = _make_request("mixed", num_tokens=100_000, arrival_time=now - 10)
    r_remote = _make_request("remote", num_tokens=100_000, arrival_time=now - 15)
    r_remote.block_hashes = [b"h0", b"h1"]
    r_local_dram.block_hashes = [b"a0", b"a1"]
    r_mixed.block_hashes = [b"m0", b"m1"]

    tiers = {
        "local_dram": (50_000, 0),
        "mixed": (20_000, 30_000),
        "remote": (0, 50_000),
    }
    erased_batch: list[set[bytes] | None] = [set()]

    class _TieredProbe:
        def peek_external_prefix_tokens(self, req, local):
            loc, rem = tiers[req.request_id]
            return loc + rem

        def peek_external_prefix_tokens_by_tier(self, req, local):
            return tiers[req.request_id]

        def take_erased_block_hashes(self):
            return erased_batch[0]

    s = _make_scheduler(
        [r_remote, r_mixed, r_local_dram],
        {"remote": 0, "mixed": 0, "local_dram": 0},
    )
    s._paw_probe = _TieredProbe()
    s._paw_external_cache = {}
    s._paw_external_remote_cache = {}
    s._paw_external_weight = 0.90
    s._paw_remote_weight = 0.60
    s.requests = {r.request_id: r for r in (r_remote, r_mixed, r_local_dram)}
    s.hash_block_size = 50_000
    s.block_size = 50_000

    # All three have 50k external tokens, but weighted cold is:
    # local_dram = 55k, mixed = 64k, remote = 70k -> local_dram promoted first.
    rank_loc, warmth_loc = s._rank_and_warmth(r_local_dram)
    rank_mix, warmth_mix = s._rank_and_warmth(r_mixed)
    rank_rem, warmth_rem = s._rank_and_warmth(r_remote)
    assert warmth_loc == warmth_mix == warmth_rem == 50_000
    assert rank_loc[1] == pytest.approx(55_000.0)
    assert rank_mix[1] == pytest.approx(64_000.0)
    assert rank_rem[1] == pytest.approx(70_000.0)
    assert rank_loc < rank_mix < rank_rem
    assert s._paw_external_remote_cache == {"mixed": 30_000, "remote": 50_000}

    s._promote_all_waiting()
    assert [r.request_id for r in s.waiting][0] == "local_dram"

    # Erasure invalidates both _paw_external_cache and _paw_external_remote_cache
    # (for both active requests with erased hashes and departed requests).
    s._paw_external_cache["gone"] = (0, 2, 10_000, 1)
    s._paw_external_remote_cache["gone"] = 10_000
    erased_batch[0] = {b"h0"}
    s._drop_erased_external_warmth()
    assert "remote" not in s._paw_external_cache
    assert "remote" not in s._paw_external_remote_cache
    assert "gone" not in s._paw_external_cache
    assert "gone" not in s._paw_external_remote_cache
    assert "mixed" in s._paw_external_remote_cache

    # Overflow erasure clears both caches.
    erased_batch[0] = None
    s._drop_erased_external_warmth()
    assert s._paw_external_cache == {}
    assert s._paw_external_remote_cache == {}

    # PrefillSpacingScheduler._update_rescue uses _paw_remote_weight so a remote
    # request whose weighted cold (70k) > floor (60k) is rescued while local_dram
    # (55k <= 60k) is not.
    r_local_dram.arrival_time = now - 200
    r_remote.arrival_time = now - 150
    r_local_dram.status = RequestStatus.WAITING
    r_remote.status = RequestStatus.WAITING
    sp = object.__new__(SyncPrefillSpacingScheduler)
    sp.kv_cache_manager = s.kv_cache_manager
    sp.requests = {"local_dram": r_local_dram, "remote": r_remote}
    sp._paw_probe = _TieredProbe()
    sp._paw_external_cache = {}
    sp._paw_external_remote_cache = {}
    sp._paw_external_weight = 0.90
    sp._paw_remote_weight = 0.60
    sp._paw_scoring_broken = False
    sp._paw_max_inflight_loads = 0
    sp._paw_step_has_ext = None
    sp._paw_step = 1
    sp._paw_step_probes = 0
    sp._paw_max_probes_per_step = 0
    sp._paw_external_probe_refresh_steps = 8
    sp._sib_hold = False
    sp._sib_local = None
    sp._rescue_id = None
    sp._rescue_tok = 0
    sp._prefill_tok = 100_000
    sp._rescue_frac = 0.1
    sp._rescue_wait_s = 60.0
    sp._rescues = 0
    sp._srpt_now = now
    sp._srpt_aging_floor = 60_000
    sp.finished_recving_kv_req_ids = set()
    sp._is_blocked_waiting_status = lambda _st: False
    q_sp = FCFSRequestQueue()
    q_sp.add_request(r_local_dram)
    q_sp.add_request(r_remote)
    sp._update_rescue((q_sp,))
    assert sp._rescue_id == "remote"


def test_zero_rpc_fast_path_skips_probe_budget_and_never_throttles_full_hbm_hits():
    now = time.time()
    r_ext = _make_request("ext", num_tokens=10_000, arrival_time=now - 30)
    r_hbm_exact = _make_request("hbm_exact", num_tokens=10_000, arrival_time=now - 20)
    r_hbm_block = _make_request("hbm_block", num_tokens=9_500, arrival_time=now - 10)
    for r in (r_ext, r_hbm_exact, r_hbm_block):
        r.status = RequestStatus.WAITING

    probe_calls: list[str] = []

    class _EligibleProbe:
        def has_probeable_external_prefix(self, req, local):
            # 1024-token blocks: r_hbm_block at local=9216 has no full chunk left.
            return (local // 1024 + 1) * 1024 <= req.num_tokens

        def peek_external_prefix_tokens(self, req, local):
            probe_calls.append(req.request_id)
            return 8_192 if req.request_id == "ext" else 0

    r_inf = _make_request("inf", num_tokens=10_000, arrival_time=now - 40)
    r_inf.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    s = _make_scheduler(
        [r_ext, r_hbm_exact, r_hbm_block],
        {"ext": 0, "hbm_exact": 9_999, "hbm_block": 9_216},
    )
    s.kv_holding_waiting.add_request(r_inf)
    s._paw_gated_load_ids = {"inf"}
    s._paw_probe = _EligibleProbe()
    s._paw_external_cache = {}
    s._paw_external_remote_cache = {}
    s._paw_max_probes_per_step = 1
    s._paw_max_inflight_loads = 1
    s._paw_step_has_ext = {}

    s._promote_all_waiting()
    # Only r_ext consumed the 1-probe budget; both HBM-hit requests took 0-RPC path.
    assert probe_calls == ["ext"]
    assert s._paw_step_probes == 1
    assert s._paw_step_has_ext["hbm_exact"] is False
    assert s._paw_step_has_ext["hbm_block"] is False

    # Even with _paw_step_has_ext cleared and step budget exhausted (1/1),
    # _would_start_external_load must return False for both HBM-hit requests so
    # they are NEVER throttled behind paw_max_inflight_loads.
    s._paw_step_has_ext.clear()
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True
    ):
        assert s._would_start_external_load(r_hbm_exact) is False
        assert s._would_start_external_load(r_hbm_block) is False
        assert s._handle_blocked_waiting_request(r_hbm_exact) is True
        assert s._handle_blocked_waiting_request(r_hbm_block) is True
        assert s._handle_blocked_waiting_request(r_ext) is False
    assert probe_calls == ["ext"]


def test_local_hit_respects_draft_swa_prefix_guard_without_mutating_stats():
    from vllm_torchtpu.offload.draft_swa import attach_draft_swa_prefix_guard

    class _DummyKvm:
        enable_caching = True

        def __init__(self, coordinator):
            self.coordinator = coordinator

        def get_computed_blocks(self, request, max_cache_hit_length=None):
            return SimpleNamespace(blocks=()), 0, 0

        def get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
            return SimpleNamespace(blocks=()), 0, 0, False

        def allocate_slots(self, *args, **kwargs):
            return None

    blocks = [SimpleNamespace(block_id=i + 1) for i in range(10)]
    coord = MagicMock()
    coord.find_longest_cache_hit.return_value = ((blocks,), 10_240, 0)
    kvm = _DummyKvm(coord)
    guard = attach_draft_swa_prefix_guard(
        kvm, sliding_window=4096, logical_block_tokens=1024
    )
    # Block at logical index 8 (block_id=9) lacks draft KV and falls inside SWA
    # window for a 10241-token prompt (first_swa = 6).
    guard.mark_draft_missing([9])

    req = _make_request("r_swa", num_tokens=10_241)
    req.kv_transfer_params = None
    s = _make_scheduler([req], {})
    s.kv_cache_manager = kvm

    assert s._local_hit(req) == 8_192
    assert guard.truncations == 0
    assert guard.truncated_blocks == 0


def test_partial_tail_local_hit_aligns_external_warmth_and_load_gate():
    """Mid-block fine prefix hits align down to block_size before probing the
    external tier, matching upstream Scheduler.schedule()."""
    seen_locals: list[tuple[str, int]] = []

    class _AlignedProbe:
        def has_probeable_external_prefix(self, request, num_local_tokens):
            if num_local_tokens % 1024 != 0:
                return False
            return num_local_tokens + 1024 <= request.num_tokens - 1

        def peek_external_prefix_tokens(self, request, num_local_tokens):
            seen_locals.append((request.request_id, num_local_tokens))
            if request.request_id == "ext_supersedes":
                return 6_144
            return 0

    r_sup = _make_request("ext_supersedes", num_tokens=11_200)
    r_miss = _make_request("ext_miss", num_tokens=11_200)
    r_tail = _make_request("final_block_tail", num_tokens=4_700)
    for r in (r_sup, r_miss, r_tail):
        r.status = RequestStatus.WAITING
    s = _make_scheduler(
        [r_sup, r_miss, r_tail],
        {"ext_supersedes": 4_608, "ext_miss": 4_608, "final_block_tail": 4_608},
    )
    s.block_size = 1024
    s._paw_probe = _AlignedProbe()
    s._paw_external_cache = {}
    s._paw_external_remote_cache = {}
    s._paw_max_inflight_loads = 4
    s._paw_step_has_ext = {}

    # External hit (6144 > partial_tail=512) supersedes local partial tail.
    assert s._prefix_warmth_tiers(r_sup) == (4_096, 6_144, 0)
    assert s._paw_step_has_ext["ext_supersedes"] is True

    # No external hit: keep local 4608 partial tail, skip external loading.
    assert s._prefix_warmth_tiers(r_miss) == (4_608, 0, 0)
    assert s._paw_step_has_ext["ext_miss"] is False

    # Prompt ends inside the same block (4700 < 4096 + 1024): 0-RPC skip.
    assert s._prefix_warmth_tiers(r_tail) == (4_608, 0, 0)
    assert seen_locals == [("ext_supersedes", 4_096), ("ext_miss", 4_096)]

    # _would_start_external_load agrees when _paw_step_has_ext is cold.
    s._paw_step_has_ext.clear()
    assert s._would_start_external_load(r_sup) is True
    assert s._would_start_external_load(r_miss) is False
    assert s._would_start_external_load(r_tail) is False


def test_external_warmth_cache_skips_eligibility_until_refresh_and_respects_limit():
    elig_calls: list[tuple[str, int]] = []
    probe_calls: list[tuple[str, int]] = []
    allow_elig = True
    tiers = (2_048, 1_024)

    class _CountingProbe:
        def has_probeable_external_prefix(self, request, local):
            elig_calls.append((request.request_id, local))
            return allow_elig

        def peek_external_prefix_tokens_by_tier(self, request, local):
            probe_calls.append((request.request_id, local))
            return tiers

        def peek_external_prefix_tokens(self, request, local):
            return sum(tiers)

    req = _make_request("r_cached", num_tokens=10_000)
    s = _make_scheduler([req], {"r_cached": 0})
    s._paw_probe = _CountingProbe()
    s._paw_external_cache = {}
    s._paw_external_remote_cache = {}
    s._paw_external_probe_refresh_steps = 4
    s._paw_step = 1

    # Step 1 (cache miss): checks eligibility and probes once.
    assert s._external_warmth_tiers_with_status(req, 0) == (2_048, 1_024, False)
    assert elig_calls == [("r_cached", 0)]
    assert probe_calls == [("r_cached", 0)]

    # Steps 2..4 (cache fresh): skips BOTH eligibility and connector probe.
    for step in (2, 3, 4):
        s._paw_step = step
        assert s._external_warmth_tiers_with_status(req, 0) == (2_048, 1_024, False)
    assert len(elig_calls) == 1
    assert len(probe_calls) == 1

    # Token-limit edge case: local >= num_tokens - 1 still returns (0, 0, False)
    # immediately even when a fresh cache entry exists at that local count.
    req.num_tokens = 1
    assert s._external_warmth_tiers_with_status(req, 0) == (0, 0, False)
    assert len(elig_calls) == 1
    assert len(probe_calls) == 1
    req.num_tokens = 10_000

    # Step 5 (cache expired): re-checks eligibility and refreshes probe.
    s._paw_step = 5
    tiers = (4_096, 0)
    assert s._external_warmth_tiers_with_status(req, 0) == (4_096, 0, False)
    assert len(elig_calls) == 2
    assert len(probe_calls) == 2

    # Step 9 (expired + ineligible): checks eligibility, skips probe.
    s._paw_step = 9
    allow_elig = False
    assert s._external_warmth_tiers_with_status(req, 0) == (0, 0, False)
    assert len(elig_calls) == 3
    assert len(probe_calls) == 2


def test_dynamic_paw_probe_swap_refreshes_cached_capabilities():
    req = _make_request("r_swap", num_tokens=10_000)
    req.block_hashes = [b"h0", b"h1"]
    s = _make_scheduler([req], {"r_swap": 0})
    s.requests = {"r_swap": req}
    s.block_size = 1024
    s.hash_block_size = 1024
    s._paw_external_cache = {}
    s._paw_external_remote_cache = {}
    s._paw_step = 1

    # 1. Plain ExternalPrefixProbe (no eligibility, no tiers, no erasure tracker).
    plain_calls: list[str] = []

    class _PlainProbe:
        def peek_external_prefix_tokens(self, request, local):
            plain_calls.append(request.request_id)
            return 3_072

    s._paw_probe = _PlainProbe()
    assert s._can_have_external_prefix(req, 0) is True
    assert s._external_warmth_tiers_with_status(req, 0) == (3_072, 0, False)
    assert plain_calls == ["r_swap"]
    s._drop_erased_external_warmth()
    assert "r_swap" in s._paw_external_cache

    # 2. Swap to full capability probe (eligibility + tiered + erasure tracker).
    elig_result = True
    tiered_calls: list[str] = []
    erased_batch: list[set[bytes]] = [{b"h0"}]

    class _FullProbe:
        def has_probeable_external_prefix(self, request, local):
            return elig_result

        def peek_external_prefix_tokens_by_tier(self, request, local):
            tiered_calls.append(request.request_id)
            return (1_024, 2_048)

        def peek_external_prefix_tokens(self, request, local):
            return 3_072

        def take_erased_block_hashes(self):
            return erased_batch[0]

    s._paw_probe = _FullProbe()
    s._drop_erased_external_warmth()
    assert "r_swap" not in s._paw_external_cache
    assert s._external_warmth_tiers_with_status(req, 0) == (1_024, 2_048, False)
    assert tiered_calls == ["r_swap"]
    elig_result = False
    assert s._can_have_external_prefix(req, 0) is False

    # 3. Swap back to plain probe: stale capabilities must not linger.
    s._paw_probe = _PlainProbe()
    s._paw_external_cache.clear()
    assert s._can_have_external_prefix(req, 0) is True
    assert s._external_warmth_tiers_with_status(req, 0) == (3_072, 0, False)
    assert plain_calls == ["r_swap", "r_swap"]
    assert tiered_calls == ["r_swap"]


def test_local_hit_draft_swa_guard_lookup_is_cached_per_kvm(monkeypatch):
    from vllm_torchtpu.core import prefix_aware_scheduler as paw_mod
    from vllm_torchtpu.offload.draft_swa import (
        attach_draft_swa_prefix_guard,
        get_draft_swa_prefix_guard,
    )

    class _DummyKvm:
        enable_caching = True

        def __init__(self, coordinator):
            self.coordinator = coordinator

        def get_computed_blocks(self, request, max_cache_hit_length=None):
            return SimpleNamespace(blocks=()), 0, 0

        def get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
            return SimpleNamespace(blocks=()), 0, 0, False

        def allocate_slots(self, *args, **kwargs):
            return None

    blocks = [SimpleNamespace(block_id=i + 1) for i in range(10)]
    coord = MagicMock()
    coord.find_longest_cache_hit.return_value = ((blocks,), 10_240, 0)
    kvm = _DummyKvm(coord)
    req = _make_request("r_guard_cache", num_tokens=10_241)
    req.kv_transfer_params = None
    s = _make_scheduler([req], {})
    s.kv_cache_manager = kvm

    lookup_calls = 0

    def _counting_lookup(m):
        nonlocal lookup_calls
        lookup_calls += 1
        return get_draft_swa_prefix_guard(m)

    monkeypatch.setattr(paw_mod, "get_draft_swa_prefix_guard", _counting_lookup)

    # Before guard attachment: returns full hit and does not cache stale None.
    assert s._local_hit(req) == 10_240
    assert lookup_calls == 1

    # Dynamically attaching a guard is observed immediately and cached across steps.
    guard = attach_draft_swa_prefix_guard(
        kvm, sliding_window=4096, logical_block_tokens=1024
    )
    guard.mark_draft_missing([9])
    assert s._local_hit(req) == 8_192
    assert lookup_calls == 2
    assert s._local_hit(req) == 8_192
    assert lookup_calls == 2

    # Next step (_refresh_inflight_loads) retains the cached guard for the same kvm.
    s._refresh_inflight_loads()
    assert s._local_hit(req) == 8_192
    assert lookup_calls == 2

    # Swapping kv_cache_manager invalidates the cache and re-queries the registry.
    other_kvm = _DummyKvm(coord)
    s.kv_cache_manager = other_kvm
    assert s._local_hit(req) == 10_240
    assert lookup_calls == 3


def test_max_ext_penalty_config_validation_and_hash_ignored():
    from vllm_torchtpu.core.prefix_aware_scheduler import (
        DEFAULT_PAW_MAX_EXT_PENALTY,
        _max_ext_penalty_from_config,
    )
    from vllm_torchtpu.runner.utils import PAW_MAX_EXT_PENALTY_KEY

    assert DEFAULT_PAW_MAX_EXT_PENALTY == 0
    assert PAW_MAX_EXT_PENALTY_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert _max_ext_penalty_from_config(None) == 0
    assert _max_ext_penalty_from_config(SimpleNamespace(additional_config={})) == 0
    assert (
        _max_ext_penalty_from_config(
            SimpleNamespace(additional_config={PAW_MAX_EXT_PENALTY_KEY: 8192})
        )
        == 8192
    )
    assert (
        _max_ext_penalty_from_config(
            SimpleNamespace(additional_config={PAW_MAX_EXT_PENALTY_KEY: "8192"})
        )
        == 8192
    )
    for bad in (True, False, -1, 1.5, None, "abc"):
        with pytest.raises(ValueError, match="paw_max_ext_penalty"):
            _max_ext_penalty_from_config(
                SimpleNamespace(additional_config={PAW_MAX_EXT_PENALTY_KEY: bad})
            )


def test_max_ext_penalty_bounds_warm_giant_below_cold_while_protecting_hbm():
    from vllm_torchtpu.core.prefill_spacing_scheduler import SyncPrefillSpacingScheduler

    now = time.time()
    r_hbm = _make_request("hbm_hot", num_tokens=200_000, arrival_time=now - 5)
    r_small_dram = _make_request("small_dram", num_tokens=11_000, arrival_time=now - 8)
    r_giant = _make_request("warm_giant", num_tokens=200_000, arrival_time=now - 10)
    r_cold = _make_request("cold_turn0", num_tokens=30_000, arrival_time=now - 20)

    tiers = {
        "hbm_hot": (0, 0),
        "small_dram": (10_000, 0),
        "warm_giant": (139_760, 49_000),
        "cold_turn0": (0, 0),
    }

    class _TieredProbe:
        def peek_external_prefix_tokens(self, req, local):
            loc, rem = tiers[req.request_id]
            return loc + rem

        def peek_external_prefix_tokens_by_tier(self, req, local):
            return tiers[req.request_id]

    s = _make_scheduler(
        [r_cold, r_giant, r_hbm, r_small_dram],
        {"hbm_hot": 197_000, "small_dram": 0, "warm_giant": 10_240, "cold_turn0": 0},
    )
    s._paw_probe = _TieredProbe()
    s._paw_external_weight = 0.90
    s._paw_remote_weight = 0.65
    s._paw_max_ext_penalty = 0
    s.block_size = 1024

    # Uncapped (0): 200k warm giant (10,240 HBM + 139,760 DRAM + 49,000 remote)
    # penalty = 0.10*139,760 + 0.35*49,000 = 31,126 -> total 32,126, losing to
    # 30k cold Turn-0.
    rank_giant_uncapped, warmth_giant_uncapped = s._rank_and_warmth(r_giant)
    rank_cold_uncapped, _ = s._rank_and_warmth(r_cold)
    assert warmth_giant_uncapped == 199_000
    assert rank_giant_uncapped[1] == pytest.approx(32_126.0)
    assert rank_cold_uncapped[1] == pytest.approx(30_000.0)
    assert rank_cold_uncapped < rank_giant_uncapped

    # Capped (8192): giant drops to 1,000 + 8,192 = 9,192 (beats 30k cold Turn-0),
    # while HBM-hot (3,000) and below-cap small DRAM (1,000 + 1,000 = 2,000) stay ahead.
    s._paw_max_ext_penalty = 8192
    rank_hbm, warmth_hbm = s._rank_and_warmth(r_hbm)
    rank_small, warmth_small = s._rank_and_warmth(r_small_dram)
    rank_giant, warmth_giant = s._rank_and_warmth(r_giant)
    rank_cold, _ = s._rank_and_warmth(r_cold)
    assert warmth_hbm == 197_000
    assert warmth_small == 10_000
    assert warmth_giant == 199_000
    assert rank_small[1] == pytest.approx(2_000.0)
    assert rank_hbm[1] == pytest.approx(3_000.0)
    assert rank_giant[1] == pytest.approx(9_192.0)
    assert rank_cold[1] == pytest.approx(30_000.0)
    assert rank_small < rank_hbm < rank_giant < rank_cold

    order = []
    while s.waiting:
        s._promote_all_waiting()
        order.append(s.waiting.pop_request().request_id)
    assert order == [
        "small_dram",
        "hbm_hot",
        "warm_giant",
        "cold_turn0",
    ]

    # _update_rescue also respects the cap: warm giant (9,192 <= 16,384) is not
    # rescued as a cold prompt, while cold Turn-0 (30,000 > 16,384) is rescued.
    r_giant.arrival_time = now - 300
    r_cold.arrival_time = now - 200
    r_giant.status = RequestStatus.WAITING
    r_cold.status = RequestStatus.WAITING
    sp = object.__new__(SyncPrefillSpacingScheduler)
    sp.kv_cache_manager = s.kv_cache_manager
    sp._paw_probe = _TieredProbe()
    sp._paw_external_weight = 0.90
    sp._paw_remote_weight = 0.65
    sp._paw_max_ext_penalty = 8192
    sp._rescue_id = None
    sp._rescue_tok = 0
    sp._prefill_tok = 100_000
    sp._rescue_frac = 0.1
    sp._rescue_wait_s = 60.0
    sp._rescues = 0
    sp._srpt_now = now
    sp._srpt_aging_floor = 16_384
    q_sp = FCFSRequestQueue()
    q_sp.add_request(r_giant)
    q_sp.add_request(r_cold)
    sp._update_rescue((q_sp,))
    assert sp._rescue_id == "cold_turn0"
