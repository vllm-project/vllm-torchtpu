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

import dataclasses
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import KVTransferConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import RequestStatus

from tests.platforms.same_step_prefix_hits_test_utils import apply_patch
from tests.scheduler_test_utils import (
    BLOCK_SIZE,
    _build_real_scheduler,
    _local_model_config,
    _make_real_request,
)
from vllm_torchtpu.core import prefix_aware_scheduler
from vllm_torchtpu.core.prefix_aware_scheduler import PrefixAwareScheduler


def _make_request(
    request_id: str,
    num_tokens: int = 1000,
    arrival_time: float = 0.0,
    num_preemptions: int = 0,
    num_computed_tokens: int = 0,
    skip_reading_prefix_cache: bool = False,
    prefix_cache_hit_limit: int | None = None,
) -> SimpleNamespace:
    request = SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        arrival_time=arrival_time,
        num_preemptions=num_preemptions,
        num_computed_tokens=num_computed_tokens,
        prefix_cache_hit_limit=0
        if skip_reading_prefix_cache
        else prefix_cache_hit_limit,
        block_hashes=[object()],
    )
    # Same as vllm.v1.request.Request.skip_reading_external_kv.
    request.skip_reading_external_kv = request.prefix_cache_hit_limit is not None

    def get_max_cache_hit_length(bound: int | None = None) -> int:
        # Same as vllm.v1.request.Request.get_max_cache_hit_length.
        limits = (request.num_tokens - 1, request.prefix_cache_hit_limit, bound)
        return min(limit for limit in limits if limit is not None)

    request.get_max_cache_hit_length = get_max_cache_hit_length
    return request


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
    s.async_kv_waiting = FCFSRequestQueue()
    s.running = []
    s.policy = SchedulingPolicy.FCFS
    s.WINDOW = window
    s._is_kv_consumer = False
    s.current_step = 0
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
                # Like the real coordinator, a hit never exceeds max_len.
                return ({}, min(warmth_map.get(r.request_id, 0), max_len), 0)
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

    s._reorder_waiting_by_cached_prefix()
    assert [r.request_id for r in s.waiting] == ["warm", "cold"]


def test_promotes_waiting_while_kv_holding_waiting_is_not_empty():
    now = time.time()
    r_cold = _make_request("cold", num_tokens=1000, arrival_time=now - 10)
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 5)
    hold_cold = _make_request("hold_cold", arrival_time=now - 10)
    hold_warm = _make_request("hold_warm", arrival_time=now - 5)
    s = _make_scheduler(
        [r_cold, r_warm, hold_cold, hold_warm],
        {"cold": 0, "warm": 800, "hold_warm": 800},
    )
    for r in (hold_cold, hold_warm):
        s.waiting.remove(r)
        s.kv_holding_waiting.add_request(r)

    q = s._select_waiting_queue_for_scheduling()
    assert q is s.kv_holding_waiting
    # Both queues come back warm-first.
    assert [r.request_id for r in s.kv_holding_waiting] == ["hold_warm", "hold_cold"]
    assert [r.request_id for r in s.waiting] == ["warm", "cold"]


@pytest.mark.parametrize("running_full", [False, True], ids=["slot-free", "full"])
def test_a_decode_leg_promotes_the_async_kv_waiting_queue(running_full):
    """With --max-num-inflight-kv-loads, vLLM queues a request it may load
    asynchronously in ``async_kv_waiting``, and while no running slot is free
    (``loads_only``) it starts loads from that queue alone. The warmest
    request moves to its head as in the other two queues, also at a full
    running set."""
    now = time.time()
    queued = [
        _make_request("cold", arrival_time=now - 10),
        _make_request("warm", arrival_time=now - 5),
    ]
    s = _make_scheduler(queued, {"warm": 800})
    for r in queued:
        s.waiting.remove(r)
        s.async_kv_waiting.add_request(r)
    s._is_kv_consumer = True
    s.max_num_active_reqs = 1
    s.num_waiting_for_streaming_input = 0
    if running_full:
        s.running = [_running_request("d1", prompt=500, computed=501)]

    assert s._select_waiting_queue_for_scheduling() is s.waiting
    assert [r.request_id for r in s.async_kv_waiting] == ["warm", "cold"]


def test_a_decode_leg_step_promotes_both_queues_in_vllms_reorder_hook(monkeypatch):
    """On a KV consumer, the warmest request of both waiting queues is
    promoted inside vLLM's schedule(), from the reorder hook it calls after
    new_step_starts(), and not before vLLM's schedule() starts."""
    now = time.time()
    queued = [
        _make_request("cold", arrival_time=now - 10),
        _make_request("warm", arrival_time=now - 5),
    ]
    holding = [
        _make_request("hold_cold", arrival_time=now - 10),
        _make_request("hold_warm", arrival_time=now - 5),
    ]
    template = _make_scheduler(queued + holding, {"warm": 800, "hold_warm": 800})
    s, _ = _make_step_scheduler([], monkeypatch)
    s.kv_cache_manager = template.kv_cache_manager
    s.waiting = template.waiting
    for r in holding:
        s.waiting.remove(r)
        s.kv_holding_waiting.add_request(r)
    s.policy = SchedulingPolicy.FCFS
    s.current_step = 0
    s._paw_scoring_broken = False
    s._paw_n = s._paw_cold_tokens = s._paw_prompt_tokens = 0
    # vLLM's scheduler state a step reads around vLLM's own schedule().
    s.max_num_active_reqs = 32
    s.num_waiting_for_streaming_input = 0
    # vLLM's is a set; the stand-in requests are not hashable.
    s.deferred_waiting = []
    s.block_size = BLOCK_SIZE
    out = _step_output()
    seen = {}

    def fake_schedule(self, *args, **kwargs):
        seen["entry"] = (
            [r.request_id for r in self.kv_holding_waiting],
            [r.request_id for r in self.waiting],
        )
        # Where vLLM's schedule() calls it, before its waiting scan.
        self._reorder_waiting_by_cached_prefix()
        seen["scan"] = (
            [r.request_id for r in self.kv_holding_waiting],
            [r.request_id for r in self.waiting],
        )
        return out

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    assert s.schedule() is out
    assert seen == {
        "entry": (["hold_cold", "hold_warm"], ["cold", "warm"]),
        "scan": (["hold_warm", "hold_cold"], ["warm", "cold"]),
    }


def test_the_promotion_replaces_vllms_cache_aware_reorder():
    """vLLM's reorder would put the deepest cached prefix first (``big``);
    the promotion puts the fewest uncached tokens first (``small``)."""
    now = time.time()
    big = _make_request("big", num_tokens=4000, arrival_time=now - 10)
    small = _make_request("small", num_tokens=1000, arrival_time=now - 5)
    warmth = {"big": 900, "small": 800}
    s = _make_scheduler([big, small], warmth)
    # What vLLM's own reorder reads, so that it would run if not replaced.
    for r in (big, small):
        r.status = RequestStatus.WAITING
    s.cache_aware_window = 64
    s.cache_aware_threshold = 0.0
    s.kv_cache_manager.usage = 1.0
    s.kv_cache_manager.get_num_cached_tokens.side_effect = lambda r: warmth[
        r.request_id
    ]

    s._reorder_waiting_by_cached_prefix()
    assert [r.request_id for r in s.waiting] == ["small", "big"]


def test_ranks_by_uncached_tokens_not_hit_ratio():
    now = time.time()
    # 100k tokens, 90% cached -> 10k uncached tokens
    r_long = _make_request("long", num_tokens=100_000, arrival_time=now - 10)
    # 20k tokens, 80% cached -> 4k uncached tokens (fewer uncached tokens wins)
    r_short = _make_request("short", num_tokens=20_000, arrival_time=now - 5)
    s = _make_scheduler([r_long, r_short], {"long": 90_000, "short": 16_000})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["short", "long"]


def test_fcfs_order_preserved_when_all_cold():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order == ["r1", "r2"]


def test_preempted_tier_outranks_normal():
    now = time.time()
    r_preempted = _make_request(
        "preempted", num_tokens=1000, arrival_time=now - 5, num_preemptions=1
    )
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 10)
    s = _make_scheduler([r_preempted, r_warm], {"preempted": 0, "warm": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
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

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    order = [r.request_id for r in q]
    assert order[0] == "r2"  # r2 was warmest in window [r1, r2]


def test_single_or_empty_queue_is_noop():
    s = _make_scheduler([_make_request("single")], {"single": 500})
    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["single"]


def test_uses_num_computed_tokens_when_present():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, num_computed_tokens=900
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 0})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r2", "r1"]


def test_skip_reading_prefix_cache_or_caching_disabled():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, skip_reading_prefix_cache=True
    )
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]

    s_disabled = _make_scheduler(
        [r1, _make_request("r3", num_tokens=1000, arrival_time=now - 5)],
        {"r1": 0, "r3": 900},
        enable_caching=False,
    )
    q_disabled = s_disabled._select_waiting_queue_for_scheduling()
    assert q_disabled is not None
    assert [r.request_id for r in q_disabled] == ["r1", "r3"]


def test_positive_prefix_cache_hit_limit_caps_warmth():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    # 900 tokens are cached, but only the first 100 may be read (as for a
    # prompt-scoring request), so 900 tokens are uncached against r1's 700.
    r2 = _make_request(
        "r2", num_tokens=1000, arrival_time=now - 5, prefix_cache_hit_limit=100
    )
    s = _make_scheduler([r1, r2], {"r1": 300, "r2": 900})

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]
    s.kv_cache_manager.coordinator.find_longest_cache_hit.assert_any_call(
        r2.block_hashes, 100
    )


def test_coordinator_failure_falls_back_to_fcfs():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 500}, raise_on_lookup=True)

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r1", "r2"]
    assert s._paw_scoring_broken is True


def _running_request(
    request_id: str, prompt: int, computed: int, num_tokens: int | None = None
) -> SimpleNamespace:
    """A running request after its last scheduled chunk; ``num_tokens``
    (prompt plus outputs) defaults to the prompt."""
    num_tokens = prompt if num_tokens is None else num_tokens
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt,
        num_computed_tokens=computed,
        # As vLLM's Scheduler._update_after_schedule sets it (no placeholders).
        is_prefill_chunk=computed < num_tokens,
    )


def _step_output(**fields) -> SchedulerOutput:
    """vLLM's SchedulerOutput as its scheduler returns it, with ``fields``."""
    out = dataclasses.replace(SchedulerOutput.make_empty(), preempted_req_ids=set())
    return dataclasses.replace(out, **fields)


def _make_step_scheduler(running, monkeypatch, budget=8192):
    """A PrefixAwareScheduler whose vLLM schedule() records what it saw."""
    seen = {"out": _step_output()}

    def fake_schedule(self, *args, **kwargs):
        seen["order"] = [r.request_id for r in self.running]
        seen["budget"] = self.max_num_scheduled_tokens
        seen["args"] = (args, kwargs)
        return seen["out"]

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s._is_kv_consumer = True
    s.running = list(running)
    s.waiting = FCFSRequestQueue()
    s.kv_holding_waiting = FCFSRequestQueue()
    s.async_kv_waiting = FCFSRequestQueue()
    s.max_num_scheduled_tokens = budget
    s.kv_cache_manager = _kv_manager_with_free_blocks(4321)
    return s, seen


def _kv_manager_with_free_blocks(num_free: int) -> SimpleNamespace:
    """A KV cache manager stand-in whose block pool has ``num_free`` free
    blocks, read as vLLM's ``BlockPool.get_num_free_blocks``."""
    return SimpleNamespace(
        block_pool=SimpleNamespace(get_num_free_blocks=lambda: num_free)
    )


def test_decoders_first_moves_decoders_ahead_of_partial_prefills(monkeypatch):
    running = [
        _running_request("p1", prompt=100_000, computed=7680),
        _running_request("d1", prompt=500, computed=501),
        _running_request("new", prompt=2000, computed=0),
        _running_request("d2", prompt=800, computed=800),
        _running_request("p2", prompt=50_000, computed=640),
    ]
    s, seen = _make_step_scheduler(running, monkeypatch)
    running_list = s.running

    assert s.schedule(True) is seen["out"]

    # Decoders come first in stable order; prefilling requests keep FCFS order.
    assert seen["order"] == ["d1", "d2", "p1", "new", "p2"]
    assert s.running is running_list
    assert seen["args"] == ((True,), {})


def test_a_resumed_request_replaying_its_outputs_is_not_a_decoder(monkeypatch):
    """A preempted request resumes from 0 computed tokens and recomputes its
    prompt and then its earlier outputs. Past the prompt it is still in a
    prefill chunk, so it stays behind the decoders, as vLLM counts it."""
    running = [
        _running_request("resumed", prompt=500, computed=550, num_tokens=600),
        _running_request("d1", prompt=500, computed=501, num_tokens=501),
    ]
    assert running[0].num_computed_tokens >= running[0].num_prompt_tokens
    s, seen = _make_step_scheduler(running, monkeypatch)
    s.schedule()
    assert seen["order"] == ["d1", "resumed"]


@pytest.mark.parametrize(
    "running",
    [
        [_running_request("d1", 10, 10), _running_request("d2", 10, 12)],
        [_running_request("p1", 10, 5), _running_request("p2", 10, 0)],
        [],
    ],
    ids=["all-decoding", "all-prefilling", "empty"],
)
def test_decoders_first_is_noop_without_a_mix(monkeypatch, running):
    s, seen = _make_step_scheduler(running, monkeypatch)
    s.schedule()
    assert seen["order"] == [r.request_id for r in running]


def test_no_step_token_cap_with_many_decoders(monkeypatch):
    """Decoders first leaves the step budget at max_num_scheduled_tokens
    however many requests decode."""
    running = [_running_request(f"d{i}", 100, 100) for i in range(24)]
    running.append(_running_request("p", 100_000, 0))
    s, seen = _make_step_scheduler(running, monkeypatch, budget=8192)
    s.schedule()
    assert seen["budget"] == 8192
    assert s.max_num_scheduled_tokens == 8192


def _init_with(monkeypatch, kv_transfer_config, cache_aware_window=0):
    def fake_init(self, *args, **kwargs):
        self.vllm_config = SimpleNamespace(
            kv_transfer_config=kv_transfer_config, additional_config=None
        )
        self.connector = None if kv_transfer_config is None else object()
        self.kv_cache_manager = MagicMock()
        # What vLLM's __init__ sets from --cache-aware-admission-window and
        # --cache-aware-admission-threshold (their defaults: 0 and 0.5).
        self.cache_aware_window = cache_aware_window
        self.cache_aware_threshold = 0.5

    monkeypatch.setattr(AsyncScheduler, "__init__", fake_init)
    return PrefixAwareScheduler()


def _kv_transfer_config(role):
    if role is None:
        return None
    return KVTransferConfig(kv_connector="TPURaidenConnector", kv_role=role)


@pytest.mark.parametrize(
    ("role", "consumer"),
    [(None, False), ("kv_producer", False), ("kv_both", False), ("kv_consumer", True)],
)
def test_decode_leg_levers_only_on_a_kv_consumer(monkeypatch, role, consumer):
    s = _init_with(monkeypatch, _kv_transfer_config(role))
    assert s._is_kv_consumer is consumer


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_both", "kv_consumer"])
def test_init_sets_the_window_vllm_calls_the_reorder_hook_with(monkeypatch, role):
    s = _init_with(monkeypatch, _kv_transfer_config(role))
    assert s.cache_aware_window == PrefixAwareScheduler.WINDOW


@pytest.mark.parametrize(
    ("vllm_window", "window", "threshold"),
    [(0, 64, 0.0), (16, 16, 0.5), (128, 128, 0.5)],
)
def test_init_reads_the_cache_aware_options_as_vllms_reorder_does(
    monkeypatch, vllm_window, window, threshold
):
    """--cache-aware-admission-window sizes the promotion and
    --cache-aware-admission-threshold (0.5 here) gates it, as they do vLLM's
    reorder, so nothing warns that they are ignored; with the window unset
    the promotion scores WINDOW requests on every step."""
    warnings = []
    monkeypatch.setattr(
        prefix_aware_scheduler.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args),
    )
    s = _init_with(monkeypatch, None, cache_aware_window=vllm_window)
    assert (s.WINDOW, s._paw_threshold, s.cache_aware_window) == (
        window,
        threshold,
        window,
    )
    assert PrefixAwareScheduler.WINDOW == 64
    assert warnings == []


@pytest.mark.parametrize(
    ("usage", "threshold", "promoted"),
    [(0.4, 0.5, False), (0.5, 0.5, True), (0.9, 0.5, True), (0.0, 0.0, True)],
)
def test_the_cache_aware_threshold_gates_the_promotion(usage, threshold, promoted):
    """Below the threshold no queue is promoted, as vLLM's reorder does not
    run below it; at or above it, or with no threshold, the warmest goes first."""
    now = time.time()
    holding = [
        _make_request("hold_cold", arrival_time=now - 10),
        _make_request("hold_warm", arrival_time=now - 5),
    ]
    queued = [
        _make_request("cold", arrival_time=now - 10),
        _make_request("warm", arrival_time=now - 5),
    ]
    s = _make_scheduler(holding + queued, {"hold_warm": 900, "warm": 900}, window=16)
    s.waiting = FCFSRequestQueue()
    for r in queued:
        s.waiting.add_request(r)
    for r in holding:
        s.kv_holding_waiting.add_request(r)
    s._is_kv_consumer = True
    s._paw_threshold = threshold
    s.kv_cache_manager.usage = usage

    s._reorder_waiting_by_cached_prefix()
    order = (
        [r.request_id for r in s.kv_holding_waiting],
        [r.request_id for r in s.waiting],
    )
    if promoted:
        assert order == (["hold_warm", "hold_cold"], ["warm", "cold"])
    else:
        assert order == (["hold_cold", "hold_warm"], ["cold", "warm"])


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_both"])
def test_off_a_decode_leg_schedule_is_the_warmest_first_admission(monkeypatch, role):
    """No decoders first, and only the first non-empty waiting queue promoted."""
    s = _init_with(monkeypatch, _kv_transfer_config(role))
    now = time.time()
    queued = [
        _make_request("cold", arrival_time=now - 10),
        _make_request("warm", arrival_time=now - 5),
    ]
    holding = [
        _make_request("hold_cold", arrival_time=now - 10),
        _make_request("hold_warm", arrival_time=now - 5),
    ]
    template = _make_scheduler(queued + holding, {"warm": 800, "hold_warm": 800})
    s.kv_cache_manager = template.kv_cache_manager
    s.waiting = template.waiting
    s.kv_holding_waiting = FCFSRequestQueue()
    for r in holding:
        s.waiting.remove(r)
        s.kv_holding_waiting.add_request(r)
    s.policy = SchedulingPolicy.FCFS
    s._paw_scoring_broken = False
    s._paw_n = s._paw_cold_tokens = s._paw_prompt_tokens = 0
    s.running = [
        _running_request("p1", prompt=10_000, computed=640),
        _running_request("d1", prompt=500, computed=501),
    ]
    out = SimpleNamespace()
    seen = {}

    def fake_schedule(self, *args, **kwargs):
        seen["running"] = [r.request_id for r in self.running]
        self._reorder_waiting_by_cached_prefix()
        return out

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    assert s.schedule() is out
    assert seen["running"] == ["p1", "d1"]
    assert [r.request_id for r in s.kv_holding_waiting] == ["hold_warm", "hold_cold"]
    assert [r.request_id for r in s.waiting] == ["cold", "warm"]


class _Probe:
    """An ExternalPrefixProbe connector with a fixed host-resident map."""

    def __init__(self, external: dict[str, int]):
        self.external = external
        self.calls: list[tuple[str, int]] = []

    def peek_external_prefix_tokens(self, request, num_local_tokens):
        self.calls.append((request.request_id, num_local_tokens))
        return self.external.get(request.request_id, 0)


def test_probe_protocol_recognized():
    from vllm_torchtpu.core.external_prefix_probe import ExternalPrefixProbe

    assert isinstance(_Probe({}), ExternalPrefixProbe)
    assert not isinstance(object(), ExternalPrefixProbe)


def test_connector_resident_prefix_counts_as_warm():
    now = time.time()
    r_local = _make_request("local", num_tokens=10_000, arrival_time=now - 10)
    r_host = _make_request("host", num_tokens=10_000, arrival_time=now - 5)
    s = _make_scheduler([r_local, r_host], {"local": 5_000, "host": 1_000})
    probe = _Probe({"host": 8_000})
    s._paw_probe = probe

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    # host: 1k local + 8k loadable = 9k warm beats local's 5k.
    assert [r.request_id for r in q] == ["host", "local"]
    assert ("host", 1_000) in probe.calls


def test_connector_probe_is_cached_and_clamped():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1_000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 100, "r2": 0})
    probe = _Probe({"r2": 50_000})
    s._paw_probe = probe

    # Clamped to the longest cache hit: the prompt minus its last token.
    assert s._prefix_warmth(r2) == 999
    s._prefix_warmth(r2)
    assert len(probe.calls) == 1
    s.current_step += 100  # refresh window passed
    s._prefix_warmth(r2)
    assert len(probe.calls) == 2


def test_connector_probe_ages_with_scheduler_steps_not_ranking_passes():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    s = _make_scheduler([r1], {"r1": 100})
    probe = _Probe({"r1": 300})
    s._paw_probe = probe
    assert s._prefix_warmth(r1) == 400
    # One waiting request: no ranking pass, but the scheduler steps still
    # count, so the cached probe expires after the refresh window.
    for _ in range(7):
        s.current_step += 1
        s._promote_warmest(s.waiting)
        s._prefix_warmth(r1)
    assert len(probe.calls) == 1
    s.current_step += 1
    s._prefix_warmth(r1)
    assert len(probe.calls) == 2


def test_connector_probe_reruns_when_the_local_hit_or_hashes_change():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    warmth = {"r1": 100}
    s = _make_scheduler([r1], warmth)
    probe = _Probe({"r1": 300})
    s._paw_probe = probe

    assert s._prefix_warmth(r1) == 400
    # More of the prompt got cached locally: probed again from the new hit.
    warmth["r1"] = 200
    assert s._prefix_warmth(r1) == 500
    assert probe.calls == [("r1", 100), ("r1", 200)]
    # A new block hash (the prompt grew): probed again.
    r1.block_hashes.append(object())
    s._prefix_warmth(r1)
    assert probe.calls[-1] == ("r1", 200) and len(probe.calls) == 3
    # Unchanged inside the refresh window: cached.
    s._prefix_warmth(r1)
    assert len(probe.calls) == 3


def test_external_warmth_respects_the_cache_hit_limit():
    now = time.time()
    # A prompt-scoring request (positive hit limit) reads no external KV,
    # so the connector's estimate is not counted.
    r1 = _make_request(
        "r1", num_tokens=1_000, arrival_time=now - 10, prefix_cache_hit_limit=100
    )
    s = _make_scheduler([r1], {"r1": 100})
    probe = _Probe({"r1": 900})
    s._paw_probe = probe
    assert s._prefix_warmth(r1) == 100
    assert probe.calls == []


@pytest.mark.parametrize(
    "connector, additional_config, on",
    [
        (_Probe({}), {"paw_connector_warmth": True}, True),
        (_Probe({}), {}, False),
        (_Probe({}), {"paw_connector_warmth": False}, False),
        (object(), {"paw_connector_warmth": True}, False),
        (None, {"paw_connector_warmth": True}, False),
    ],
)
def test_init_probes_the_connector_only_when_the_key_is_set(
    connector, additional_config, on
):
    def base_init(self, *args, **kwargs):
        self.connector = connector
        self.vllm_config = SimpleNamespace(
            additional_config=additional_config, kv_transfer_config=None
        )
        self.cache_aware_window = 0

    with patch.object(AsyncScheduler, "__init__", base_init):
        s = PrefixAwareScheduler()
    assert (s._paw_probe is connector) if on else (s._paw_probe is None)


def test_init_rejects_a_non_bool_connector_warmth_value():
    def base_init(self, *args, **kwargs):
        self.connector = None
        self.vllm_config = SimpleNamespace(
            additional_config={"paw_connector_warmth": "yes"},
            kv_transfer_config=None,
        )
        self.cache_aware_window = 0

    with (
        patch.object(AsyncScheduler, "__init__", base_init),
        pytest.raises(ValueError, match="paw_connector_warmth"),
    ):
        PrefixAwareScheduler()


def test_connector_probe_failure_disables_probe():
    now = time.time()
    r1 = _make_request("r1", num_tokens=1_000, arrival_time=now - 10)
    s = _make_scheduler([r1], {"r1": 100})

    class _Broken:
        def peek_external_prefix_tokens(self, request, num_local_tokens):
            raise RuntimeError("boom")

    s._paw_probe = _Broken()
    assert s._prefix_warmth(r1) == 100
    assert s._paw_probe is None


@pytest.fixture(scope="module")
def shared_model_config(tmp_path_factory):
    return _local_model_config(tmp_path_factory)


@pytest.mark.parametrize("decode_leg", [False, True], ids=["admission", "decode-leg"])
def test_the_promotion_sees_the_blocks_the_previous_step_hashed(
    shared_model_config, monkeypatch, decode_leg
):
    """With the TPU patch that keeps prefix hits off blocks the current step
    has not written, a block hashed in one step counts as a miss until
    new_step_starts() opens the next step. The promotion runs after that
    call, so ``warm``, whose prefix the first step computed, ranks warm and
    is admitted ahead of the older ``cold``. Ranked before that call, both
    would count as cold and ``cold`` would be admitted."""
    apply_patch(monkeypatch)
    scheduler, hasher = _build_real_scheduler(
        shared_model_config, scheduler_cls=PrefixAwareScheduler, max_num_seqs=2
    )
    scheduler._is_kv_consumer = decode_leg
    prefix = list(range(2 * BLOCK_SIZE))
    first = _make_real_request(
        "first", 3 * BLOCK_SIZE, hasher, seed=1, shared_prefix=prefix
    )
    scheduler.add_request(first)
    assert set(scheduler.schedule().num_scheduled_tokens) == {"first"}
    scheduler.add_request(_make_real_request("cold", 3 * BLOCK_SIZE, hasher, seed=2))
    scheduler.add_request(
        _make_real_request("warm", 3 * BLOCK_SIZE, hasher, seed=3, shared_prefix=prefix)
    )

    out = scheduler.schedule()
    assert [r.req_id for r in out.scheduled_new_reqs] == ["warm"]
    assert out.num_scheduled_tokens["warm"] == BLOCK_SIZE
