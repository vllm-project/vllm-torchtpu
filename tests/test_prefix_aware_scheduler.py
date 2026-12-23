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
import enum
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.config import KVTransferConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_torchtpu.core import prefix_change_log
from vllm_torchtpu.core.packed_ids import PackedPromptIds
from vllm_torchtpu.core.prefix_aware_scheduler import (
    PrefixAwareScheduler,
    is_waiting_status,
)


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
    s._promote_warmest_switch = True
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

    expected = object()

    def schedule(throttle_prefills):
        assert throttle_prefills is True
        assert [r.request_id for r in s.waiting] == ["warm", "cold"]
        return expected

    with patch.object(AsyncScheduler, "schedule", side_effect=schedule):
        assert s.schedule(throttle_prefills=True) is expected


def test_promotes_waiting_while_kv_holding_waiting_is_not_empty():
    now = time.time()
    r_cold = _make_request("cold", num_tokens=1000, arrival_time=now - 10)
    r_warm = _make_request("warm", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r_cold, r_warm], {"cold": 0, "warm": 800})
    loading = _make_request("loading", num_computed_tokens=900)
    s.kv_holding_waiting.add_request(loading)

    q = s._select_waiting_queue_for_scheduling()
    assert q is s.kv_holding_waiting
    assert [r.request_id for r in s.waiting] == ["warm", "cold"]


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


def test_a_failing_memo_recheck_falls_back_to_fcfs(monkeypatch):
    """A cross-step memo reuse recomputes the lookup to verify it; if that
    lookup fails, warmth scoring falls back to FCFS as a fresh lookup does."""
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 0, "r2": 500}, raise_on_lookup=True)
    monkeypatch.setattr(s, "_get_prefix_cache_epoch", lambda: 2)
    monkeypatch.setattr(s, "_memo_still_exact", lambda cached, epoch: True)
    s._memo_xstep = True
    s._memo_verify_left = 64
    for r in (r1, r2):
        # A still-exact memo from epoch 1 for this request's lookup length.
        r._paw_hit_cache = (1, 999, ({}, 500, 0), 500, frozenset(), 1)

    q = s._select_waiting_queue_for_scheduling()
    assert [r.request_id for r in q] == ["r1", "r2"]
    assert s._paw_scoring_broken is True


def test_epoch_cache_reuses_longest_cache_hit_and_invalidates_on_epoch_change(
    monkeypatch,
):
    now = time.time()
    r1 = _make_request("r1", num_tokens=1000, arrival_time=now - 10)
    r2 = _make_request("r2", num_tokens=1000, arrival_time=now - 5)
    s = _make_scheduler([r1, r2], {"r1": 128, "r2": 640})
    monkeypatch.setattr(prefix_change_log, "epoch_installed", lambda: True)

    class DummyBlockPool:
        def __init__(self):
            self.cached_block_hash_to_block = {}
            self._tpu_prefix_cache_epoch = 1

    pool = DummyBlockPool()
    s.kv_cache_manager.block_pool = pool
    s.kv_cache_manager.enable_kv_cache_events = False
    s.kv_cache_manager.prefix_cache_lookup_enabled = lambda req: True
    s.kv_cache_manager.create_kv_cache_blocks = lambda blocks: blocks
    s.connector = None

    q = s._select_waiting_queue_for_scheduling()
    assert q is not None
    assert [r.request_id for r in q] == ["r2", "r1"]
    assert s.kv_cache_manager.coordinator.find_longest_cache_hit.call_count == 2

    # _get_local_prefix_cache_hit on the promoted request reuses _paw_hit_cache
    blocks, num_local, boundary, diverged = s._get_local_prefix_cache_hit(r2)
    assert num_local == 640
    assert diverged is False
    assert s.kv_cache_manager.coordinator.find_longest_cache_hit.call_count == 2

    # Repeated scheduling step with unchanged epoch does not re-invoke coordinator
    s._select_waiting_queue_for_scheduling()
    assert s.kv_cache_manager.coordinator.find_longest_cache_hit.call_count == 2

    # Advancing _tpu_prefix_cache_epoch invalidates _paw_hit_cache
    pool._tpu_prefix_cache_epoch += 1
    s._select_waiting_queue_for_scheduling()
    assert s.kv_cache_manager.coordinator.find_longest_cache_hit.call_count == 4


def test_waiting_statuses_are_vllms_waiting_and_preempted():
    assert is_waiting_status(SimpleNamespace(status=RequestStatus.WAITING))
    assert is_waiting_status(SimpleNamespace(status=RequestStatus.PREEMPTED))
    assert not is_waiting_status(SimpleNamespace(status=RequestStatus.RUNNING))
    # A member of another enum is not one of vLLM's, whatever its name.
    other = enum.Enum("Other", ["WAITING", "PREEMPTED"])
    assert not is_waiting_status(SimpleNamespace(status=other.WAITING))
    with pytest.raises(AttributeError):
        is_waiting_status(SimpleNamespace())


def _running_request(request_id: str, prompt: int, computed: int) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt,
        num_computed_tokens=computed,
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
    # Read by the admission telemetry's inflight_reserved field.
    s._inflight_prefills = set()
    s._parked_reservations = {}
    s._parked_reserved_blocks = 0
    s._decode_throttle_switch = False
    s._kv_prefetch_n = 0
    s._kv_prefetch_cap = None
    s._promote_warmest_switch = True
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


def test_a_decode_leg_step_ships_long_new_prompts_packed(monkeypatch):
    """On a kv_consumer, schedule() packs the prompt ids of the step's new
    requests from 1024 tokens on (and their prefill ids, the same list in
    vLLM 0.34), and leaves shorter prompts as lists."""

    def text_request(num_tokens):
        prompt = list(range(num_tokens))
        return SimpleNamespace(
            prompt_token_ids=prompt,
            prefill_token_ids=prompt,
            mm_features=None,
            prompt_embeds=None,
            prompt_is_token_ids=None,
            sampling_params=SimpleNamespace(
                thinking_token_budget=None, prompt_logprobs=None, extra_args=None
            ),
        )

    s, _ = _make_step_scheduler([], monkeypatch)
    long_req, short_req = text_request(4096), text_request(100)
    out = _step_output(scheduled_new_reqs=[long_req, short_req])
    monkeypatch.setattr(
        AsyncScheduler, "schedule", lambda self, *a, **k: out, raising=False
    )
    assert s.schedule() is out
    assert isinstance(long_req.prompt_token_ids, PackedPromptIds)
    assert long_req.prefill_token_ids is long_req.prompt_token_ids
    assert long_req.prompt_token_ids.tolist() == list(range(4096))
    assert type(short_req.prompt_token_ids) is list


def test_a_step_that_drains_kv_holding_waiting_is_not_idle(monkeypatch):
    """A decode-leg step that admits the only waiting request, from
    ``kv_holding_waiting``, counts as a step with requests waiting, and the
    telemetry line counts decoding and prefilling requests after the step,
    as it counts running ones."""
    from vllm_torchtpu.core import prefix_aware_scheduler

    s, _ = _make_step_scheduler([_running_request("d1", 500, 501)], monkeypatch)
    s.max_num_active_reqs = 32
    s.num_waiting_for_streaming_input = 0
    s.deferred_waiting = set()
    s.block_size = 640
    s._last_sched_log_t = float("-inf")
    loading = _make_request("loading", num_tokens=4000, num_computed_tokens=2048)
    loading.num_prompt_tokens = 4000
    s.kv_holding_waiting.add_request(loading)
    out = _step_output(total_num_scheduled_tokens=96)

    def fake_schedule(self, *args, **kwargs):
        self.kv_holding_waiting.remove(loading)
        self.running.append(loading)
        return out

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    lines = []
    monkeypatch.setattr(
        prefix_aware_scheduler.logger, "info", lambda msg, *a: lines.append(msg % a)
    )
    assert s.schedule() is out
    (line,) = [x for x in lines if x.startswith("prefix-scheduler telemetry:")]
    assert line.startswith("prefix-scheduler telemetry: decoding=1 prefilling=1 ")
    assert "stop=drained " in line
    # vLLM's own stats logger reports running, waiting and KV cache usage.
    for field in ("running=", "waiting=", "pool_free="):
        assert f" {field}" not in line
    assert "min_steps=1 min_small_steps_waiting=0 min_stops=drained:1" in line


def test_a_step_with_requests_only_in_async_kv_waiting_is_waiting(monkeypatch):
    """vLLM 0.34 keeps requests that may load KV asynchronously in
    ``async_kv_waiting`` (with --max-num-inflight-kv-loads). A step that
    leaves one there undeferred counts as a step with requests waiting: its
    stop is not ``idle`` or ``drained``, and a short step is a small step."""
    s, _ = _make_step_scheduler([_running_request("d1", 500, 501)], monkeypatch)
    s.max_num_active_reqs = 32
    s.num_waiting_for_streaming_input = 0
    s.deferred_waiting = set()
    s.block_size = 640
    s._last_sched_log_t = float("inf")  # no telemetry line resets the counters
    # vLLM's requests are hashable, as the deferred set needs.
    s.async_kv_waiting.add_request(object())
    assert s.get_request_counts() == (1, 1)
    s.schedule()
    assert s._tm["stops"] == {"other": 1}
    assert s._tm["small_steps_waiting"] == 1


@pytest.mark.parametrize(
    "field", ["scheduled_new_reqs", "preempted_req_ids", "total_num_scheduled_tokens"]
)
def test_a_decode_leg_step_reads_vllms_scheduler_output_fields(monkeypatch, field):
    """schedule() reads the step's new requests, preempted ids and scheduled
    tokens from vLLM's SchedulerOutput directly, so a renamed field raises
    instead of silently turning off packing or the ``preempted`` and
    ``budget`` stops."""
    assert field in {f.name for f in dataclasses.fields(SchedulerOutput)}
    s, seen = _make_step_scheduler([_running_request("d1", 500, 501)], monkeypatch)
    s.max_num_active_reqs = 32
    s.num_waiting_for_streaming_input = 0
    s.deferred_waiting = set()
    s.block_size = 640
    s.kv_holding_waiting.add_request(_make_request("w", num_tokens=4000))
    fields = vars(_step_output(total_num_scheduled_tokens=96))
    seen["out"] = SimpleNamespace(**{k: v for k, v in fields.items() if k != field})
    with pytest.raises(AttributeError, match=field):
        s.schedule()


def test_waiting_loop_stop_reason_and_admission_telemetry():
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s._is_kv_consumer = True
    s.running = []
    s.waiting = [object()]
    s.kv_holding_waiting = []
    s.async_kv_waiting = []
    s.max_num_scheduled_tokens = 8192
    s.max_num_active_reqs = 32
    s.num_waiting_for_streaming_input = 0
    s.deferred_waiting = set()
    s.block_size = 640
    s._inflight_prefills = set()
    s._parked_reservations = {}
    s._parked_reserved_blocks = 0
    s._decode_throttle_switch = False
    s._kv_prefetch_cap = None
    s.kv_cache_manager = _kv_manager_with_free_blocks(250)
    out = _step_output(total_num_scheduled_tokens=640)

    s._step_wait_event = None
    assert s._waiting_loop_stop_reason(out, 1) == "other"
    preempted = _step_output(total_num_scheduled_tokens=640, preempted_req_ids={"r"})
    assert s._waiting_loop_stop_reason(preempted, 1) == "preempted"

    # The first stop of a waiting request wins; running requests are ignored.
    s._note_waiting_stop(SimpleNamespace(status=RequestStatus.RUNNING), "align0")
    assert s._step_wait_event is None
    s._note_waiting_stop(SimpleNamespace(status=RequestStatus.WAITING), "align0")
    s._note_waiting_stop(SimpleNamespace(status=RequestStatus.WAITING), "later")
    assert s._waiting_loop_stop_reason(out, 1) == "align0"

    s._step_wait_event = None
    assert s._waiting_loop_stop_reason(out, 1) == "other"
    full = _step_output(total_num_scheduled_tokens=8192)
    assert s._waiting_loop_stop_reason(full, 1) == "budget"
    # A skipped request back in `waiting` is deferred, not unreached.
    s.deferred_waiting = set(s.waiting)
    assert s._waiting_loop_stop_reason(out, 1) == "drained"
    s.deferred_waiting = set()
    s.running = [object()] * 32
    assert s._waiting_loop_stop_reason(out, 1) == "max_running"
    # On a KV prefetch step the cap is lifted (here by 8) until the step
    # ends; a full running set still stops the loop at the cap.
    s._kv_prefetch_cap, s.max_num_active_reqs = 32, 40
    assert s._waiting_loop_stop_reason(out, 1) == "max_running"
    s._kv_prefetch_cap, s.max_num_active_reqs = None, 32
    s.running = []
    s.waiting = []
    assert s._waiting_loop_stop_reason(out, 0) == "idle"
    # Undeferred requests in the other two queues are still waiting.
    for queue in ("kv_holding_waiting", "async_kv_waiting"):
        setattr(s, queue, [object()])
        assert s._waiting_loop_stop_reason(out, 1) == "other"
        s.deferred_waiting = set(getattr(s, queue))
        assert s._waiting_loop_stop_reason(out, 1) == "drained"
        s.deferred_waiting = set()
        setattr(s, queue, [])

    s.waiting = [object()]
    s._record_step_telemetry(out, 3, "align0")
    s._record_step_telemetry(out, 3, "align0")
    s._record_step_telemetry(full, 0, "idle")
    # Every waiting request got in: a short step is not a small step then.
    s.waiting = []
    s._record_step_telemetry(out, 2, "drained")
    text = s._admission_telemetry("align0")
    assert "stop=align0" in text
    assert "inflight_reserved=0" in text
    assert "pool_free=" not in text
    assert "min_steps=4 min_small_steps_waiting=2" in text
    assert "min_stops=align0:2,drained:1" in text
    # The per-minute counters restart after each telemetry line.
    text = s._admission_telemetry("idle")
    assert "min_steps=0" in text and "min_stops=-" in text


def test_admission_telemetry_reads_the_throttle_not_the_prefetch_hook(monkeypatch):
    """With KV prefetch at the cap and its held slots full, the prefetch-aware
    hook refuses loads and counts the refusal; the telemetry must report the
    throttle's reservation and count nothing."""
    monkeypatch.setattr(Scheduler, "_inflight_prefill_reserved_blocks", lambda self: 0)
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s.running = []
    s.num_waiting_for_streaming_input = 0
    s._decode_throttle_switch = False
    # One held load, parked as vLLM 0.34 parks it.
    s._parked_reservations = {MagicMock(status=RequestStatus.WAITING_FOR_REMOTE_KVS): 4}
    s._inflight_prefills = set()
    s._kv_prefetch_in_waiting = True
    s._kv_prefetch_cap = 0
    s._kv_prefetch_n = 1
    s._kv_prefetch_full_refusals = 0
    s.kv_cache_manager = _kv_manager_with_free_blocks(0)
    assert s._inflight_prefill_reserved_blocks() == 1 << 30
    assert s._kv_prefetch_full_refusals == 1

    assert "inflight_reserved=0 " in s._admission_telemetry("budget")
    assert s._kv_prefetch_full_refusals == 1


@pytest.mark.parametrize("chunk", [0, 640])
def test_a_zero_mamba_aligned_chunk_is_the_waiting_stop(monkeypatch, chunk):
    """The override returns vLLM's block-aligned chunk with every argument
    passed on, and names ``align0`` as the step's waiting stop only when that
    chunk is 0 tokens."""
    from vllm.v1.core.sched.scheduler import Scheduler

    seen = []

    def base_split(self, *args):
        seen.append(args)
        return chunk

    monkeypatch.setattr(Scheduler, "_mamba_block_aligned_split", base_split)
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s._is_kv_consumer = True
    s._step_wait_event = None
    request = SimpleNamespace(status=RequestStatus.WAITING)
    assert s._mamba_block_aligned_split(request, 1000, 64, 128) == chunk
    assert seen == [(request, 1000, 64, 128)]
    assert s._step_wait_event == (None if chunk else "align0")


def test_a_zero_lookahead_chunk_is_not_a_waiting_stop(monkeypatch):
    """vLLM 0.34 requeues a request whose chunk comes out 0 tokens after the
    MTP lookahead reserve and keeps scanning, so that names no waiting stop:
    the scheduler takes vLLM's reserve as is."""
    from vllm.v1.core.sched.scheduler import Scheduler

    monkeypatch.setattr(Scheduler, "_reserve_prefill_lookahead", lambda *a: 0)
    s = PrefixAwareScheduler.__new__(PrefixAwareScheduler)
    s._is_kv_consumer = True
    s._step_wait_event = None
    s._kv_prefetch_in_waiting = False
    request = SimpleNamespace(status=RequestStatus.WAITING)
    assert s._reserve_prefill_lookahead(request, 2048, 1000) == 0
    assert s._step_wait_event is None


def test_local_prefix_hit_forwards_max_cache_hit_length(monkeypatch):
    """vLLM 0.34 passes ``max_cache_hit_length`` (an aux-output connector's
    bound); the override must take it, pass it on, and never reuse a memo
    computed for a different bound."""
    seen = []

    def base_hit(self, request, max_cache_hit_length=None):
        seen.append(max_cache_hit_length)
        return "blocks", 7, 0, False

    monkeypatch.setattr(Scheduler, "_get_local_prefix_cache_hit", base_hit)
    monkeypatch.setattr(prefix_change_log, "epoch_installed", lambda: True)
    r = _make_request("r", num_tokens=1000)
    s = _make_scheduler([r], {"r": 640})
    s.connector = None
    pool = SimpleNamespace(cached_block_hash_to_block={}, _tpu_prefix_cache_epoch=3)
    s.kv_cache_manager.block_pool = pool
    s.kv_cache_manager.enable_kv_cache_events = False
    s.kv_cache_manager.prefix_cache_lookup_enabled = lambda req: True
    s.kv_cache_manager.create_kv_cache_blocks = lambda blocks: blocks

    # A memo for the default bound (num_tokens - 1) exists ...
    assert s._prefix_warmth(r) == 640
    # ... so the default lookup reuses it without calling the base ...
    assert s._get_local_prefix_cache_hit(r)[1] == 640
    assert seen == []
    # ... but a lookup with another bound goes to the base with that bound.
    assert s._get_local_prefix_cache_hit(r, 500)[1] == 7
    assert seen == [500]


def test_the_memo_skips_full_kv_event_reports_and_reads_the_event_switch(
    monkeypatch,
):
    """With KV-cache events on, a request in ``full`` report mode goes to
    vLLM's lookup, which emits its events. A request without the field (vLLM
    sets it only for sampling requests, and reads it with the default
    ``incremental``) reuses the memo. ``enable_kv_cache_events`` is read
    directly, so a renamed field raises instead of serving the memo."""
    from vllm.v1.core.sched.scheduler import Scheduler

    seen = []

    def base_hit(self, request, max_cache_hit_length=None):
        seen.append(request.request_id)
        return "blocks", 7, 0, False

    monkeypatch.setattr(Scheduler, "_get_local_prefix_cache_hit", base_hit)
    monkeypatch.setattr(prefix_change_log, "epoch_installed", lambda: True)
    full = _make_request("full")
    full.kv_cache_report_mode = "full"
    pooling = _make_request("pooling")
    s = _make_scheduler([full, pooling], {"full": 640, "pooling": 640})
    s.connector = None
    pool = SimpleNamespace(cached_block_hash_to_block={}, _tpu_prefix_cache_epoch=3)
    s.kv_cache_manager.block_pool = pool
    s.kv_cache_manager.enable_kv_cache_events = True
    s.kv_cache_manager.prefix_cache_lookup_enabled = lambda req: True
    s.kv_cache_manager.create_kv_cache_blocks = lambda blocks: blocks

    assert s._prefix_warmth(full) == 640
    assert s._prefix_warmth(pooling) == 640
    assert s._get_local_prefix_cache_hit(full)[1] == 7
    assert s._get_local_prefix_cache_hit(pooling)[1] == 640
    assert seen == ["full"]
    del s.kv_cache_manager.enable_kv_cache_events
    with pytest.raises(AttributeError):
        s._get_local_prefix_cache_hit(pooling)


def test_the_memo_never_serves_a_hit_past_the_prefix_cache_hit_limit(monkeypatch):
    """vLLM 0.34 bounds a request's prefix cache hit by its
    ``prefix_cache_hit_limit`` (a prompt-scoring request reads only up to its
    first scored row). The memoised warmth lookup takes that bound, and the
    admission lookup never returns a longer hit from the memo. The admission
    lookup bounds the hit as ``get_computed_blocks`` does, so every bound at
    or above the limit reuses the warmth memo, and a tighter bound goes to
    vLLM's lookup."""
    from vllm.v1.core.sched.scheduler import Scheduler

    seen = []

    def base_hit(self, request, max_cache_hit_length=None):
        # vLLM's own lookup applies the request's limit.
        seen.append(max_cache_hit_length)
        hit = request.get_max_cache_hit_length(max_cache_hit_length)
        return "blocks", hit, 0, False

    monkeypatch.setattr(Scheduler, "_get_local_prefix_cache_hit", base_hit)
    monkeypatch.setattr(prefix_change_log, "epoch_installed", lambda: True)
    r = _make_request("r", num_tokens=1000, prefix_cache_hit_limit=100)
    s = _make_scheduler([r], {"r": 900})
    s.connector = None
    pool = SimpleNamespace(cached_block_hash_to_block={}, _tpu_prefix_cache_epoch=3)
    s.kv_cache_manager.block_pool = pool
    s.kv_cache_manager.enable_kv_cache_events = False
    s.kv_cache_manager.prefix_cache_lookup_enabled = lambda req: True
    s.kv_cache_manager.create_kv_cache_blocks = lambda blocks: blocks

    assert s._prefix_warmth(r) == 100
    s.kv_cache_manager.coordinator.find_longest_cache_hit.assert_called_once_with(
        r.block_hashes, 100
    )
    for bound in (None, 100, 500, 5000):
        assert s._get_local_prefix_cache_hit(r, bound)[1] == 100
    # Every one of them came from the memo.
    assert seen == []
    s.kv_cache_manager.coordinator.find_longest_cache_hit.assert_called_once()
    assert s._get_local_prefix_cache_hit(r, 50)[1] == 50
    assert seen == [50]


def _init_with(monkeypatch, kv_transfer_config, calls=None, additional_config=None):
    def fake_init(self, *args, **kwargs):
        self.vllm_config = SimpleNamespace(
            kv_transfer_config=kv_transfer_config, additional_config=additional_config
        )
        self.connector = None if kv_transfer_config is None else object()
        self.kv_cache_manager = MagicMock()

    calls = [] if calls is None else calls
    monkeypatch.setattr(AsyncScheduler, "__init__", fake_init)
    monkeypatch.setattr(
        PrefixAwareScheduler, "_enable_memo_xstep", lambda self: calls.append("memo")
    )
    return PrefixAwareScheduler()


def _kv_transfer_config(role):
    if role is None:
        return None
    return KVTransferConfig(kv_connector="TPURaidenConnector", kv_role=role)


@pytest.mark.parametrize("promote", [True, False])
@pytest.mark.parametrize(
    ("role", "consumer"),
    [(None, False), ("kv_producer", False), ("kv_both", False), ("kv_consumer", True)],
)
def test_decode_leg_levers_only_on_a_kv_consumer(monkeypatch, role, consumer, promote):
    """The lookup memo only serves the promotion: promote_warmest=false
    leaves it off on a KV consumer too."""

    def fail():
        raise AssertionError("the scheduler must not install patches")

    monkeypatch.setattr(prefix_change_log, "install_epoch", fail)
    monkeypatch.setattr(prefix_change_log, "install", fail)
    calls = []
    section = {"tpu_scheduler": {"promote_warmest": promote}}
    s = _init_with(monkeypatch, _kv_transfer_config(role), calls, section)
    assert s._is_kv_consumer is consumer
    assert calls == (["memo"] if consumer and promote else [])


@pytest.mark.parametrize("role", [None, "kv_producer", "kv_both"])
def test_off_a_decode_leg_schedule_is_the_warmest_first_admission(monkeypatch, role):
    """No decoders first, only the first non-empty waiting queue promoted and
    no packed prompt ids."""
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
    prompt = list(range(4096))
    new_req = SimpleNamespace(
        prompt_token_ids=prompt,
        mm_features=None,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        sampling_params=SimpleNamespace(
            thinking_token_budget=None, prompt_logprobs=None, extra_args=None
        ),
    )
    out = SimpleNamespace(scheduled_new_reqs=[new_req])
    seen = {}

    def fake_schedule(self, *args, **kwargs):
        seen["running"] = [r.request_id for r in self.running]
        return out

    monkeypatch.setattr(AsyncScheduler, "schedule", fake_schedule, raising=False)
    assert s.schedule() is out
    assert seen["running"] == ["p1", "d1"]
    assert [r.request_id for r in s.kv_holding_waiting] == ["hold_warm", "hold_cold"]
    assert [r.request_id for r in s.waiting] == ["cold", "warm"]
    assert new_req.prompt_token_ids is prompt
