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


def test_warmth_is_scoped_to_the_owner_partition():
    """Request-owned KV: a prefix cached on another partition is not warmth."""
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.core import partitioned_block_pool as pbp

    pool = pbp.PartitionedBlockPool(64, True, 16, partitions=4)

    class Coord:
        def find_longest_cache_hit(self, hashes, max_len):
            n = 0
            for h in hashes:
                if (n + 1) * 16 > max_len or pool.get_cached_block(h, [0]) is None:
                    break
                n += 1
            return (), n * 16, 0

    kvm = SimpleNamespace(block_pool=pool, enable_caching=True, coordinator=Coord())
    pbp._attach_prefix_lookup(pool, kvm, kvm.coordinator)
    hashes = [bytes([i]) * 32 for i in range(4)]
    with pool._scope(2):
        for h, blk in zip(hashes[:3], pool.get_new_blocks(3)):
            pool.cached_block_hash_to_block.insert(make_block_hash_with_group_id(h, 0), blk)

    req = _make_request("t", num_tokens=70)
    req.block_hashes = hashes
    s = _make_scheduler([req], {})
    s.kv_cache_manager = kvm
    # Unscoped the lookup sees partition 2's blocks.
    assert Coord().find_longest_cache_hit(hashes, 69)[1] == 48
    # Least-loaded owner (no affinity) would be partition 1: no warmth.
    pool.affinity_slack = pbp.AFFINITY_OFF
    assert s._prefix_warmth_parts(req) == (0, 0)
    # With affinity the would-be owner is partition 2: its hit counts.
    pool.affinity_slack = 2
    assert s._prefix_warmth_parts(req) == (48, 0)
    assert "t" not in pool.owner  # scoring assigns nothing
    # An owner already bound elsewhere sees none of it.
    pool.owner["t"] = 3
    pool.requests[3] += 1
    assert s._prefix_warmth_parts(req) == (0, 0)


def _remote(request_id: str, arrival_time: float, *, uuid: int = 7):
    r = _make_request(request_id, arrival_time=arrival_time)
    r.status = RequestStatus.WAITING
    r.kv_transfer_params = {"uuid": uuid, "num_tokens": 1000}
    return r


def test_remote_fifo_knob():
    from vllm_torchtpu.core.prefix_aware_scheduler import _remote_fifo_from_config
    from vllm_torchtpu.runner.utils import PAW_REMOTE_FIFO_KEY

    assert PAW_REMOTE_FIFO_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert _remote_fifo_from_config(SimpleNamespace(additional_config={})) is False
    on = SimpleNamespace(additional_config={PAW_REMOTE_FIFO_KEY: True})
    assert _remote_fifo_from_config(on) is True
    with pytest.raises(ValueError):
        _remote_fifo_from_config(
            SimpleNamespace(additional_config={PAW_REMOTE_FIFO_KEY: "yes"})
        )


@pytest.mark.parametrize("fifo", [False, True])
def test_remote_fifo_never_passes_over_an_older_remote_request(fifo):
    # old's owner partition is full this step (any skip after this gate);
    # young came later from the same prefill.
    old, young = _remote("old", 1.0), _remote("young", 2.0)
    local = _make_request("local", arrival_time=3.0)
    local.status = RequestStatus.WAITING
    local.kv_transfer_params = None
    s = _make_scheduler([old, young, local], {})
    s._fifo_on = fifo
    s._paw_max_inflight_loads = 0
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True
    ):
        if fifo:
            s._fifo_begin_step()
        assert s._handle_blocked_waiting_request(old) is True
        # The scheduler skips old later (e.g. no room on its partition): it
        # stays WAITING, so young must wait too; a local request does not.
        assert s._handle_blocked_waiting_request(young) is (not fifo)
        assert s._handle_blocked_waiting_request(local) is True
        # old admitted (it left WAITING): young is next.
        old.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        assert s._handle_blocked_waiting_request(young) is True


def test_remote_fifo_follows_arrival_not_queue_order():
    old, young = _remote("old", 1.0), _remote("young", 2.0)
    # Warmest-first promoted young to the queue front.
    s = _make_scheduler([young, old], {})
    s._fifo_on = True
    s._paw_max_inflight_loads = 0
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True
    ):
        s._fifo_begin_step()
        assert s._handle_blocked_waiting_request(young) is False
        assert s._handle_blocked_waiting_request(old) is True
        # A request that arrived after the step began is not held back by
        # requests that already left.
        old.status = RequestStatus.RUNNING
        late = _remote("late", 3.0)
        assert s._handle_blocked_waiting_request(young) is True
        young.num_computed_tokens = 1000
        assert s._handle_blocked_waiting_request(late) is True


def test_remote_fifo_does_not_burn_kv_load_pacing_tokens_or_livelock():
    """Regression test: paw_remote_fifo + VLLM_TPU_KV_LOAD_STARTS_PER_STEP must
    not burn pacing tokens on younger skipped requests or let warmest-first
    reorder younger remote requests ahead of the oldest remote request."""
    from vllm_torchtpu.core import kv_load_pacing

    old = _remote("old", 1.0)
    old.num_tokens = 120_000
    youngs = []
    for i in range(6):
        y = _remote(f"young_{i}", 2.0 + i)
        y.num_tokens = 4000 + i * 500
        youngs.append(y)

    # Put 6 younger requests ahead of old (simulating out-of-order queue).
    s = _make_scheduler([*youngs, old], {})
    s._fifo_on = True
    s._paw_max_inflight_loads = 0
    # Simulate kv_load_pacing state [cap=4, used=0] checked by base Scheduler.
    pacing = [4, 0]
    s.__dict__[kv_load_pacing._STATE] = pacing

    def paced_super(request):
        if pacing[1] >= pacing[0]:
            return False
        pacing[1] += 1
        return True

    with patch.object(
        AsyncScheduler,
        "_handle_blocked_waiting_request",
        side_effect=paced_super,
        create=True,
    ):
        # _promote_all_waiting must not reorder waiting when _fifo_on is True,
        # and _fifo_begin_step restores arrival order for fresh remote requests.
        s._promote_all_waiting()
        s._fifo_begin_step()
        assert [r.request_id for r in s.waiting][:2] == ["old", "young_0"]

        # Even if younger requests are queried first directly, they must not
        # consume any kv_load_pacing tokens before old is evaluated.
        for y in youngs:
            assert s._handle_blocked_waiting_request(y) is False
        assert pacing[1] == 0

        # Old is admitted and consumes exactly 1 pacing token; up to cap=4
        # oldest remote requests admit in a single step.
        assert s._handle_blocked_waiting_request(old) is True
        assert pacing[1] == 1
        old.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        for idx in range(3):
            assert s._handle_blocked_waiting_request(youngs[idx]) is True
            youngs[idx].status = RequestStatus.WAITING_FOR_REMOTE_KVS
        assert pacing[1] == 4
        # 5th request hits the cap cleanly.
        assert s._handle_blocked_waiting_request(youngs[3]) is False


def test_guard2_inflight_reserve_with_max_inflight_14():
    """dw1024v24: with max_inflight=14, Guard 2 reserves 4 slots (1 drain) and
    6 slots (2 drains) while still permitting 10 / 8 active loads to saturate
    12-chunk TargetLanding."""
    from vllm_torchtpu.core import kv_load_pacing
    from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool

    old = _remote("old", 1.0)
    young = _remote("young", 2.0)
    s = _make_scheduler([old, young], {})
    s._fifo_on = True
    s._paw_max_inflight_loads = 0
    s.num_spec_tokens = 0
    pool = PartitionedBlockPool(128, False, 16, partitions=8, max_requests_per_partition=16)
    s.kv_cache_manager.block_pool = pool
    pool._drain_targets["old"] = 0
    pool._drain_reserved[0] = "old"
    s._fifo_begin_step()
    s._fifo_step_skipped.add("old")

    # 1 drain target -> reserve = max(4, 2*1+2) = 4 -> allowed up to 14-4 = 10.
    s.__dict__[kv_load_pacing._STATE] = [4, 0, 14, 9]
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True, create=True
    ):
        assert s._handle_blocked_waiting_request(young) is True
    s.__dict__[kv_load_pacing._STATE] = [4, 0, 14, 10]
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True, create=True
    ):
        assert s._handle_blocked_waiting_request(young) is False

    # 2 drain targets -> reserve = max(4, 2*2+2) = 6 -> allowed up to 14-6 = 8.
    pool._drain_targets["old2"] = 1
    pool._drain_reserved[1] = "old2"
    s.__dict__[kv_load_pacing._STATE] = [4, 0, 14, 7]
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True, create=True
    ):
        assert s._handle_blocked_waiting_request(young) is True
    s.__dict__[kv_load_pacing._STATE] = [4, 0, 14, 8]
    with patch.object(
        AsyncScheduler, "_handle_blocked_waiting_request", return_value=True, create=True
    ):
        assert s._handle_blocked_waiting_request(young) is False

