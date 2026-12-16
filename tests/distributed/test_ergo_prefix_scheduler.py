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
"""Unit tests for ErgoPrefixScheduler (S2)."""

from __future__ import annotations

import collections
import types

import pytest

from vllm_torchtpu.distributed import ergo_prefix_scheduler as eps


class _FakeReq:
    def __init__(
        self,
        req_id: str,
        num_prompt: int,
        num_computed: int = 0,
        *,
        arrival_time: float = 1000.0,
        max_tokens: int = 256,
        num_output: int = 0,
        num_preemptions: int = 0,
        warmth: int = 0,
    ) -> None:
        self.request_id = req_id
        self.num_prompt_tokens = num_prompt
        self.num_tokens = num_prompt + num_output
        self.num_tokens_with_spec = self.num_tokens + 1
        self.num_output_placeholders = 0
        self.num_computed_tokens = num_computed
        self.arrival_time = arrival_time
        self.max_tokens = max_tokens
        self.num_output_tokens = num_output
        self.num_preemptions = num_preemptions
        self.block_hashes = [warmth]  # sentinel read by _FakeCoord

    def get_max_cache_hit_length(self) -> int:
        return max(self.num_prompt_tokens - 1, 0)


class _FakeQueue:
    def __init__(self, items: list[_FakeReq]) -> None:
        self._dq = collections.deque(items)

    def __len__(self) -> int:
        return len(self._dq)

    def __iter__(self):
        return iter(self._dq)

    def pop_request(self) -> _FakeReq:
        return self._dq.popleft()

    def prepend_request(self, req: _FakeReq) -> None:
        self._dq.appendleft(req)

    def remove(self, req: _FakeReq) -> None:
        self._dq.remove(req)


def _make_sched(**env_overrides) -> eps.ErgoPrefixScheduler:
    sched = object.__new__(eps.ErgoPrefixScheduler)
    sched.policy = eps.SchedulingPolicy.FCFS
    sched.cache_config = types.SimpleNamespace(block_size=128)
    sched.kv_cache_manager = types.SimpleNamespace(
        enable_caching=True,
        coordinator=types.SimpleNamespace(
            find_longest_cache_hit=lambda hashes, max_hit: ([], min(hashes[0], max_hit))
        ),
    )
    sched.max_num_scheduled_tokens = 2048
    sched.max_num_running_reqs = 32
    sched.num_spec_tokens = 8
    sched.running = []
    sched.waiting = _FakeQueue([])
    sched._paw_window = env_overrides.get("window", 128)
    sched._paw_sort_waiting = env_overrides.get("sort_waiting", True)
    sched._srpf_running = env_overrides.get("srpf", True)
    sched._cold_threshold = env_overrides.get("cold_threshold", 2048)
    sched._step_total_cap = env_overrides.get("step_total_cap", 2048)
    sched._cold_chunk_cap = env_overrides.get("cold_chunk_cap", 1024)
    sched._cold_min_decoders = env_overrides.get("cold_min_decoders", 4)
    sched._finish_decode_steps = env_overrides.get("finish_steps", 8)
    sched._finish_decode_max_defer = env_overrides.get("finish_max_defer", 2)
    sched._finish_decode_min_tokens = env_overrides.get("finish_min_tokens", 1024)
    sched._paw_aging_tok_per_s = env_overrides.get("aging", 4000.0)
    sched._paw_max_wait_s = env_overrides.get("max_wait", 4.0)
    sched._step_wall_time = 1001.0
    sched._step_num_decoding = 0
    sched._step_decode_tokens = 0
    sched._step_prefill_tokens_by_req = {}
    sched._step_has_near_finish_decoder = False
    sched._step_finish_decode_deferred = False
    sched._finish_decode_defer_streak = 0
    sched._paw_scoring_broken = False
    sched._paw_steps = 0
    sched._kv_prefetch_n = env_overrides.get("kv_prefetch_n", 0)
    sched._kv_prefetch_reserve = env_overrides.get("kv_prefetch_reserve", 512)
    sched._kv_prefetch_cap = None
    sched._kv_prefetch_in_waiting = False
    sched._kv_prefetch_cands = set()
    sched._kv_prefetch_before = set()
    sched._kv_prefetch_started = 0
    sched._kv_prefetch_steps = 0
    sched._kv_prefetch_held_skips = 0
    sched._kv_prefetch_full_refusals = 0
    sched._max_async_load_reqs = env_overrides.get("max_async_load_reqs", 0)
    sched._kv_load_cap_refusals = 0
    sched._kv_prefetch_log_t = 0.0
    sched.max_num_active_reqs = env_overrides.get("max_num_active_reqs", 32)
    sched._inflight_prefills = set()
    sched._parked_reserved_blocks = 0
    sched._request_remaining_blocks = lambda r: 0
    return sched


def test_sort_waiting_promotes_warm_ahead_of_60k_cold():
    sched = _make_sched()
    cold_60k = _FakeReq("cold", 60000, arrival_time=1000.0, warmth=0)
    warm_1k = _FakeReq("warm", 60000, arrival_time=1000.5, warmth=59000)
    mid_8k = _FakeReq("mid", 60000, arrival_time=1000.2, warmth=52000)
    q = _FakeQueue([cold_60k, mid_8k, warm_1k])
    sched._sort_or_promote_waiting(q, now=1001.0)
    assert [r.request_id for r in q] == ["warm", "mid", "cold"]


def test_starvation_max_wait_exempts_aged_cold():
    sched = _make_sched(max_wait=4.0)
    old_cold = _FakeReq("old_cold", 60000, arrival_time=995.0, warmth=0)
    fresh_warm = _FakeReq("fresh_warm", 60000, arrival_time=1000.9, warmth=59500)
    q = _FakeQueue([fresh_warm, old_cold])
    sched._sort_or_promote_waiting(q, now=1001.0)
    assert [r.request_id for r in q] == ["old_cold", "fresh_warm"]


def test_cold_chunk_cap_blocks_aligned_with_active_decoders():
    sched = _make_sched(cold_chunk_cap=1024, cold_min_decoders=4, cold_threshold=2048)
    sched._step_num_decoding = 8
    sched._step_decode_tokens = 72
    cold = _FakeReq("cold", 60000, num_computed=0, arrival_time=1000.5)
    capped = sched._cap_prefill_tokens(cold, 0, 2048)
    # 1024 - 72 = 952 -> block-aligned down to 7 * 128 = 896
    assert capped == 896


def test_near_finish_decode_defers_large_cold_prefill_bounded():
    sched = _make_sched(finish_steps=8, finish_max_defer=2, finish_min_tokens=1024)
    sched._step_has_near_finish_decoder = True
    cold = _FakeReq("cold", 60000, num_computed=0, arrival_time=1000.5)
    assert sched._cap_prefill_tokens(cold, 0, 2048) == 0
    assert sched._step_finish_decode_deferred is True
    # Once streak hits max_defer, prefill is no longer deferred
    sched._finish_decode_defer_streak = 2
    sched._step_finish_decode_deferred = False
    assert sched._cap_prefill_tokens(cold, 0, 2048) == 2048


def test_sort_waiting_demotes_requests_exceeding_free_hbm():
    sched = _make_sched()
    # block_size=128, 200 free blocks = 25,600 tokens capacity
    sched.kv_cache_manager.block_pool = types.SimpleNamespace(
        get_num_free_blocks=lambda: 200
    )
    huge_unfit = _FakeReq("huge_unfit", 60000, arrival_time=1000.0, warmth=0)
    fits_small = _FakeReq("fits_small", 20000, arrival_time=1000.5, warmth=0)
    q = _FakeQueue([huge_unfit, fits_small])
    sched._sort_or_promote_waiting(q, now=1001.0)
    assert [r.request_id for r in q] == ["fits_small", "huge_unfit"]


def test_kv_prefetch_lifts_and_restores_cap_and_blocks_local_admission():
    sched = _make_sched(kv_prefetch_n=4, kv_prefetch_reserve=256, max_num_active_reqs=2)
    r0 = _FakeReq("r0", 1000, num_computed=1000)
    r1 = _FakeReq("r1", 1000, num_computed=1000)
    w0 = _FakeReq("w0", 4000, num_computed=0)
    w0.status = eps.RequestStatus.WAITING
    sched.running = [r0, r1]
    sched.waiting = _FakeQueue([w0])

    assert sched._kv_prefetch_begin_step() is True
    assert sched.max_num_active_reqs == 6
    assert sched._kv_prefetch_at_cap() is True

    # Simulate entering waiting loop at cap
    sched._kv_prefetch_in_waiting = True
    # Local-hit / non-async request must not join running past cap
    assert sched._reserve_prefill_lookahead(w0, 0, 1024) == 0

    # When held < max_held, reserve_blocks is added on top of base (0)
    sched._kv_prefetch_cap = 2
    assert sched._inflight_prefill_reserved_blocks() == 256

    # When held >= max_held, refuse new async loads with 1 << 30
    held_reqs = []
    for i in range(4):
        hr = _FakeReq(f"h{i}", 4000)
        hr.status = eps.RequestStatus.WAITING_FOR_REMOTE_KVS
        held_reqs.append(hr)
    sched._inflight_prefills = set(held_reqs)
    assert sched._inflight_prefill_reserved_blocks() == (1 << 30)
    assert sched._kv_prefetch_full_refusals == 1

    # End step restores original cap cleanly
    sched._kv_prefetch_end_step()
    assert sched.max_num_active_reqs == 2
    assert sched._kv_prefetch_cap is None


def test_kv_prefetch_skips_held_requests_at_cap():
    sched = _make_sched(kv_prefetch_n=2, max_num_active_reqs=1)
    r0 = _FakeReq("r0", 1000, num_computed=1000)
    w_held = _FakeReq("w_held", 4000)
    w_held.status = eps.RequestStatus.WAITING_FOR_REMOTE_KVS
    sched.running = [r0]
    sched.waiting = _FakeQueue([w_held])
    sched._holds_kv_blocks = lambda req: req is w_held

    assert sched._kv_prefetch_begin_step() is True
    # Already-held request at cap is skipped (returns False) instead of admitted
    assert sched._handle_blocked_waiting_request(w_held) is False
    assert sched._kv_prefetch_held_skips == 1
    sched._kv_prefetch_end_step()
    assert sched.max_num_active_reqs == 1


def test_max_async_load_reqs_caps_concurrent_remote_kv_loads():
    sched = _make_sched(max_async_load_reqs=2)
    h0 = _FakeReq("h0", 4000)
    h0.status = eps.RequestStatus.WAITING_FOR_REMOTE_KVS
    h1 = _FakeReq("h1", 4000)
    h1.status = eps.RequestStatus.WAITING_FOR_REMOTE_KVS
    sched._inflight_prefills = {h0}
    assert sched._inflight_prefill_reserved_blocks() == 0
    sched._inflight_prefills = {h0, h1}
    assert sched._inflight_prefill_reserved_blocks() == (1 << 30)
    assert sched._kv_load_cap_refusals == 1


def test_sla_budgeted_decode_first_defers_fresh_prefill_then_admits():
    sched = _make_sched()
    sched._prefill_defer_max_s = 2.0
    sched._prefill_defer_min_decoders = 1
    sched._prefill_defer_min_tokens = 256
    sched._prefill_defer_count = 0
    sched._step_num_decoding = 1
    sched._step_wall_time = 1001.0

    # Fresh sibling prefill (waited 0.5s < 2.0s) is deferred -> pure decode step!
    fresh_sib = _FakeReq("sib_fresh", 8192, num_computed=0, arrival_time=1000.5)
    assert sched._cap_prefill_tokens(fresh_sib, 0, 2048) == 0
    assert sched._prefill_defer_count == 1

    # Once wait_s >= 2.0s, prefill is immediately admitted (protects p90 TTFT < 10s)
    aged_sib = _FakeReq("sib_aged", 8192, num_computed=0, arrival_time=998.5)
    assert sched._cap_prefill_tokens(aged_sib, 0, 2048) == 2048

    # Preempted request is never deferred
    preempted = _FakeReq(
        "preempted", 8192, num_computed=0, arrival_time=1000.9, num_preemptions=1
    )
    assert sched._cap_prefill_tokens(preempted, 0, 2048) == 2048


def test_cold_chunk_cap_never_starves_block_512_when_decoders_active():
    sched = _make_sched(cold_chunk_cap=512, cold_min_decoders=1, cold_threshold=2048)
    sched.cache_config = types.SimpleNamespace(block_size=512)
    sched._step_num_decoding = 8
    sched._step_decode_tokens = 72
    r0 = _FakeReq("r0", 60000, num_computed=0, arrival_time=1000.5)
    # First prefill gets 1 full 512-token block instead of 0 (which caused 4s stalls)
    assert sched._cap_prefill_tokens(r0, 0, 2048) == 512

    # At c=64 (576 decode tokens) with cold_chunk_cap=1024 and block_size=512:
    sched2 = _make_sched(cold_chunk_cap=1024, cold_min_decoders=1, step_total_cap=2048)
    sched2.cache_config = types.SimpleNamespace(block_size=512)
    sched2._step_num_decoding = 64
    sched2._step_decode_tokens = 576
    assert sched2._cap_prefill_tokens(r0, 0, 2048) == 512
    # Second prefill in the same step still respects step_total_cap / prior prefill
    sched2._step_prefill_tokens_by_req[id(r0)] = 512
    r1 = _FakeReq("r1", 60000, num_computed=0, arrival_time=1000.5)
    assert sched2._cap_prefill_tokens(r1, 0, 2048) == 0


def test_hold_long_prefill_default_off_and_paw_warm_cut_ahead(monkeypatch):
    # Pin time so arrival_time wait calculations are deterministic.
    now = 1000.0
    monkeypatch.setattr(eps.time, "time", lambda: now)

    # Default OFF: never holds a running cold prefill.
    sched = _make_sched()
    sched.cache_config = types.SimpleNamespace(block_size=512)
    sched.max_num_active_reqs = 64
    sched.max_num_running_reqs = 64
    sched.kv_cache_manager.block_pool = types.SimpleNamespace(
        get_num_free_blocks=lambda: 10000
    )
    sched.kv_cache_manager.watermark_blocks = 16
    cold_722k = _FakeReq("cold_722k", 722000, num_computed=4096, arrival_time=990.0)
    warm_500 = _FakeReq("warm_500", 140000, num_computed=0, warmth=139500, arrival_time=999.9)
    cold_300k = _FakeReq("cold_300k", 300000, num_computed=0, warmth=0, arrival_time=998.0)
    sched.running = [cold_722k]
    sched.waiting = _FakeQueue([cold_300k, warm_500])
    assert sched._select_long_prefills_to_hold() == ([], [])

    # Opt-in ON: after PAW puts warm_500 ahead of cold_300k, cold_722k is held
    # cleanly without losing KV blocks, and anti-starvation un-holds after 4 steps.
    sched._hold_long_prefill = True
    sched._hold_max_consecutive = 4
    sched._hold_min_remaining = 4096
    sched._hold_target_max_tokens = 8192
    sched._hold_min_free_blocks = 256
    sched._hold_stalled_steps = {}
    sched._hold_total_holds = 0

    seen_running_in_super: list[list[str]] = []
    seen_waiting_head_in_super: list[str] = []
    seen_caps_in_super: list[tuple[int, int]] = []

    def fake_super_schedule(self_arg, throttle_prefills=False):
        seen_running_in_super.append([r.request_id for r in self_arg.running])
        seen_waiting_head_in_super.append(next(iter(self_arg.waiting)).request_id)
        seen_caps_in_super.append(
            (self_arg.max_num_running_reqs, self_arg.max_num_active_reqs)
        )
        # Simulate warm turn finishing when running is empty, or cold advancing 4096.
        if not self_arg.running:
            return types.SimpleNamespace(num_scheduled_tokens={"warm_500": 500})
        return types.SimpleNamespace(num_scheduled_tokens={"cold_722k": 4096})

    monkeypatch.setattr(eps.AsyncScheduler, "schedule", fake_super_schedule)

    # Steps 1..4: cold_722k held back; caps lowered to 63 during super().schedule and restored after.
    for step in range(4):
        sched.schedule()
        assert seen_running_in_super[-1] == []
        assert seen_waiting_head_in_super[-1] == "warm_500"
        assert seen_caps_in_super[-1] == (63, 63)
        assert sched.max_num_running_reqs == 64
        assert sched.max_num_active_reqs == 64
        assert [r.request_id for r in sched.running] == ["cold_722k"]
        assert sched._hold_stalled_steps["cold_722k"] == step + 1

    # Step 5: anti-starvation kicks in (>= 4 consecutive holds) -> cold_722k runs 4096 tokens!
    sched.schedule()
    assert seen_running_in_super[-1] == ["cold_722k"]
    assert seen_caps_in_super[-1] == (64, 64)
    assert "cold_722k" not in sched._hold_stalled_steps

    # Aged _TIER_EXEMPT cold_300k (>4s wait) at waiting[0] MUST NOT HoL-block warm_500
    # while cold_722k is already running; warm_500 is promoted ahead on the hold step.
    aged_cold_300k = _FakeReq("aged_cold_300k", 300000, num_computed=0, warmth=0, arrival_time=990.0)
    sched.waiting = _FakeQueue([aged_cold_300k, warm_500])
    sched.schedule()
    assert seen_running_in_super[-1] == []
    assert seen_waiting_head_in_super[-1] == "warm_500"

    # Once cold_722k finishes (no long running prefill), aged_cold_300k stays at waiting[0]
    # and is NEVER starved!
    sched.running = []
    sched.waiting = _FakeQueue([warm_500, aged_cold_300k])
    sched.schedule()
    assert seen_waiting_head_in_super[-1] == "aged_cold_300k"

    # Does NOT hold cold_722k for another cold 300K waiting request (prevents cold thrashing).
    sched.running = [cold_722k]
    sched._hold_stalled_steps = {}
    sched.waiting = _FakeQueue([aged_cold_300k])
    assert sched._select_long_prefills_to_hold() == ([], [])

    # Respects KV free-block headroom guard (prevents preemption).
    sched.waiting = _FakeQueue([warm_500])
    sched.kv_cache_manager.block_pool = types.SimpleNamespace(
        get_num_free_blocks=lambda: 100
    )
    assert sched._select_long_prefills_to_hold() == ([], [])

    # Empty-hold safety: if super().schedule() schedules 0 tokens while holding,
    # cold_722k immediately marks stalled so the very next step un-holds it.
    sched.kv_cache_manager.block_pool = types.SimpleNamespace(
        get_num_free_blocks=lambda: 10000
    )
    monkeypatch.setattr(
        eps.AsyncScheduler,
        "schedule",
        lambda self_arg, throttle_prefills=False: types.SimpleNamespace(
            num_scheduled_tokens={}
        ),
    )
    sched.schedule()
    assert sched._is_hold_stalled(cold_722k)


def test_min_first_step_tokens2_caps_local_prefix_hit(monkeypatch):
    """#1906: a 1-token first step (rem=1) corrupts token 0 at T>0. With
    TPU_SCHED_MIN_FIRST_STEP_TOKENS2=1 (no KV connector, spec decode on) a new
    request's local prefix hit is capped at num_tokens - 2, so a block-aligned
    hit always leaves >= 2 tokens. Off by default and with a KV connector."""
    added: list[object] = []
    monkeypatch.setattr(
        eps.AsyncScheduler, "add_request", lambda self, req: added.append(req)
    )

    def req(num_tokens, limit=None):
        return types.SimpleNamespace(num_tokens=num_tokens, prefix_cache_hit_limit=limit)

    sched = _make_sched()
    sched.connector = None
    sched.num_spec_tokens = 8
    sched._min_first_step_tokens2 = False
    r = req(3073)
    sched.add_request(r)
    assert r.prefix_cache_hit_limit is None and added[-1] is r

    sched._min_first_step_tokens2 = True
    r = req(3073)
    sched.add_request(r)
    assert r.prefix_cache_hit_limit == 3071  # hit <= 3071 -> 512-aligned 2560
    # Explicit limits (prompt logprobs / skip cache) are left alone.
    r = req(3073, limit=0)
    sched.add_request(r)
    assert r.prefix_cache_hit_limit == 0
    # P->D decode engines (KV connector) keep their external hits.
    sched.connector = object()
    r = req(3073)
    sched.add_request(r)
    assert r.prefix_cache_hit_limit is None
    # No spec decode: unchanged.
    sched.connector = None
    sched.num_spec_tokens = 0
    r = req(3073)
    sched.add_request(r)
    assert r.prefix_cache_hit_limit is None


def test_no_pad_spec_decode_sets_neutral_dynamic_lookup():
    """#2018: vLLM pads a 1-token first step to 1+K dummy [-1] drafts unless a
    dynamic spec lookup is set. TPU_SCHED_NO_PAD_SPEC_DECODE=1 installs a lookup
    that always returns K (static schedule otherwise unchanged)."""
    sched = _make_sched()
    sched.num_spec_tokens = 8
    sched.scheduler_config = types.SimpleNamespace(max_num_seqs=64)
    sched.dynamic_sd_lookup = None
    sched._no_pad_spec_decode = False
    sched._apply_no_pad_spec_decode()
    assert sched.dynamic_sd_lookup is None
    sched._no_pad_spec_decode = True
    sched._apply_no_pad_spec_decode()
    assert sched.dynamic_sd_lookup == [8] * 65
    # Never overrides a configured dynamic schedule, or acts without spec.
    sched.dynamic_sd_lookup = [1, 2, 3]
    sched._apply_no_pad_spec_decode()
    assert sched.dynamic_sd_lookup == [1, 2, 3]
    sched.dynamic_sd_lookup = None
    sched.num_spec_tokens = 0
    sched._apply_no_pad_spec_decode()
    assert sched.dynamic_sd_lookup is None


def test_pdi_steps_cadence_and_sla_backstop():
    """W16-C1: TPU_SCHED_PDI_STEPS enforces N consecutive pure-decode steps
    between prefill chunks when >= pdi_min_bs decoders are active, while
    allowing immediate admission below min_bs or past pdi_max_wait_s."""
    sched = _make_sched()
    sched._pdi_steps = 3
    sched._pdi_min_bs = 4
    sched._pdi_max_wait_s = 5.0
    sched._pdi_decode_streak = 0
    sched._prefill_defer_max_s = 0.0
    sched._finish_decode_steps = 0
    sched._cold_chunk_cap = 0
    sched._step_total_cap = 0
    sched._step_wall_time = 100.0
    sched._step_decode_tokens = 36
    sched._step_prefill_tokens_by_req = {}

    prefill_req = types.SimpleNamespace(
        request_id="p1",
        num_prompt_tokens=8192,
        num_tokens=8192,
        num_computed_tokens=0,
        num_preemptions=0,
        arrival_time=99.0,  # wait_s = 1.0 < 5.0
    )

    # Below pdi_min_bs -> prefill admitted immediately.
    sched._step_num_decoding = 3
    assert sched._cap_prefill_tokens(prefill_req, 0, 2048) == 2048

    # At/above pdi_min_bs -> deferred for streak 0, 1, 2; admitted at streak 3.
    sched._step_num_decoding = 4
    for streak in (0, 1, 2):
        sched._pdi_decode_streak = streak
        assert sched._cap_prefill_tokens(prefill_req, 0, 2048) == 0
    sched._pdi_decode_streak = 3
    assert sched._cap_prefill_tokens(prefill_req, 0, 2048) == 2048

    # Optional SLA backstop: wait_s >= pdi_max_wait_s admits even at streak 0.
    sched._pdi_decode_streak = 0
    stale_req = types.SimpleNamespace(
        request_id="p2",
        num_prompt_tokens=8192,
        num_tokens=8192,
        num_computed_tokens=0,
        num_preemptions=0,
        arrival_time=94.0,  # wait_s = 6.0 >= 5.0
    )
    assert sched._cap_prefill_tokens(stale_req, 0, 2048) == 2048

    # Disabled (pdi_steps=0): always admits.
    sched._pdi_steps = 0
    assert sched._cap_prefill_tokens(prefill_req, 0, 2048) == 2048


def test_prefill_coalesce_defers_solo_and_flushes_pair(monkeypatch):
    """Opt-in TPU_SCHED_PREFILL_COALESCE_MIN_REQS=2 defers a solo large prefill
    below defer_max_s while decoders are active, then immediately flushes BOTH
    requests together as soon as a 2nd large prefill arrives (or oldest ages out)."""
    sched = _make_sched(cold_chunk_cap=0, step_total_cap=17408, finish_steps=0)
    sched.max_num_scheduled_tokens = 17408
    sched._prefill_defer_max_s = 1.2
    sched._prefill_defer_min_decoders = 1
    sched._prefill_defer_min_tokens = 2048
    sched._prefill_coalesce_min_reqs = 2
    sched._prefill_no_partial_after_prior = False
    sched._prefill_defer_count = 0
    sched._prefill_coalesce_flushes = 0
    sched._step_coalesce_ready = False

    dec = _FakeReq("dec0", 8192, num_computed=8192, arrival_time=900.0)
    p1 = _FakeReq("p1", 8192, num_computed=0, arrival_time=1000.8)
    p2 = _FakeReq("p2", 8192, num_computed=0, arrival_time=1000.95)
    short_q = _FakeReq("short", 256, num_computed=0, arrival_time=1000.99)

    monkeypatch.setattr(eps.time, "time", lambda: 1001.0)
    monkeypatch.setattr(
        eps.AsyncScheduler,
        "schedule",
        lambda self_arg, throttle_prefills=False: types.SimpleNamespace(
            num_scheduled_tokens={}
        ),
    )

    # 1. Solo 8K prefill (wait=0.2s < 1.2s) with active decoder -> deferred!
    sched.running = [dec]
    sched.waiting = _FakeQueue([p1])
    sched.schedule()
    assert sched._step_coalesce_ready is False
    assert sched._cap_prefill_tokens(p1, 0, 8192) == 0
    # Short prompts (< min_tokens=2048) are never deferred.
    assert sched._cap_prefill_tokens(short_q, 0, 256) == 256

    # 2. 2nd 8K prefill arrives (wait_1=0.2s, wait_2=0.05s) -> pair flushes immediately!
    sched.waiting = _FakeQueue([p1, p2])
    sched.schedule()
    assert sched._step_coalesce_ready is True
    assert sched._prefill_coalesce_flushes == 1
    assert sched._cap_prefill_tokens(p1, 0, 8192) == 8192
    sched._step_prefill_tokens_by_req[id(p1)] = 8192
    assert sched._cap_prefill_tokens(p2, 0, 8192) == 8192

    # 3. Solo 8K prefill hits defer_max_s (wait=1.3s >= 1.2s) -> fires & allows piggyback!
    p1_aged = _FakeReq("p1_aged", 8192, num_computed=0, arrival_time=999.7)
    sched.waiting = _FakeQueue([p1_aged])
    sched.schedule()
    assert sched._step_coalesce_ready is True
    assert sched._cap_prefill_tokens(p1_aged, 0, 8192) == 8192
    # Even with coalesce_min_reqs=0, has_prior_prefill allows a younger request to piggyback.
    sched._prefill_coalesce_min_reqs = 0
    sched._step_coalesce_ready = False
    sched._step_prefill_tokens_by_req = {id(p1_aged): 8192}
    assert sched._cap_prefill_tokens(p2, 0, 8192) == 8192

    # 4. Zero active decoders -> never deferred.
    sched._prefill_coalesce_min_reqs = 2
    sched.running = []
    sched.waiting = _FakeQueue([p1])
    sched.schedule()
    assert sched._cap_prefill_tokens(p1, 0, 8192) == 8192


def test_prefill_no_partial_after_prior_avoids_fragmenting_3rd_prompt():
    """TPU_SCHED_PREFILL_NO_PARTIAL_AFTER_PRIOR=1 stops slicing a whole-fittable
    3rd 8K prompt into a leftover partial chunk after 2x8K already filled mbt=17408,
    while still chunking oversized prompts (> fresh step capacity)."""
    sched = _make_sched(cold_chunk_cap=0, step_total_cap=17408, finish_steps=0)
    sched.max_num_scheduled_tokens = 17408
    sched.cache_config = types.SimpleNamespace(block_size=512)
    sched._prefill_defer_max_s = 0.0
    sched._prefill_no_partial_after_prior = True
    sched._step_num_decoding = 32
    sched._step_decode_tokens = 288

    p1 = _FakeReq("p1", 8192, num_computed=0)
    p2 = _FakeReq("p2", 8192, num_computed=0)
    p3 = _FakeReq("p3", 8192, num_computed=0)
    huge = _FakeReq("huge", 32768, num_computed=0)

    # First two 8K prompts fit cleanly (288 + 16384 = 16672 <= 17408).
    assert sched._cap_prefill_tokens(p1, 0, 8192) == 8192
    sched._step_prefill_tokens_by_req[id(p1)] = 8192
    assert sched._cap_prefill_tokens(p2, 0, 8192) == 8192
    sched._step_prefill_tokens_by_req[id(p2)] = 8192

    # Only 736 tokens left: p3 (8192 <= 17120 fresh avail) is deferred cleanly (returns 0)
    # instead of being chopped into 512 + 7680.
    assert sched._cap_prefill_tokens(p3, 0, 736) == 0

    # Oversized prompt (32768 > 17120 fresh avail) cannot fit whole anyway -> still chunks!
    assert sched._cap_prefill_tokens(huge, 0, 736) == 736

    # Default off -> preserves existing behavior.
    sched._prefill_no_partial_after_prior = False
    assert sched._cap_prefill_tokens(p3, 0, 736) == 736
