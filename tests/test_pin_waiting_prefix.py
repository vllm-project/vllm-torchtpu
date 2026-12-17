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
"""VLLM_TPU_PIN_WAITING_PREFIX (core/pin_waiting_prefix.py) on a real BlockPool."""

from types import SimpleNamespace as NS

from vllm_torchtpu.core import pin_waiting_prefix as pw

BS = 16


def _request(req_id, n_tokens, seed=0):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    return Request(
        req_id,
        prompt_token_ids=[seed * 100_000 + i for i in range(n_tokens)],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
    )


class _Coordinator:
    """Single full-attention group: the contiguous cached run of block hashes."""

    def __init__(self, pool):
        self.pool = pool

    def find_longest_cache_hit(self, hashes, max_len):
        out = []
        for h in hashes[: max_len // BS]:
            got = self.pool.get_cached_block(h, [0])
            if got is None:
                break
            out.append(got[0])
        return (out,), len(out) * BS, 0


def _setup(n_blocks=10):
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(num_gpu_blocks=n_blocks, enable_caching=True, hash_block_size=BS)
    manager = NS(block_pool=pool, enable_caching=True, coordinator=_Coordinator(pool))
    return pool, manager


def _cache_and_free(pool, req, n):
    blocks = pool.get_new_blocks(n)
    pool.cache_full_blocks(req, blocks, 0, n, BS, 0)
    pool.free_blocks(blocks)
    # The same-step-hit patch (if another test installed it) hides blocks cached
    # in the current step until Scheduler.schedule clears the set; a scheduler
    # step has passed here.
    pool.__dict__.get("_tpu_unwritten_block_ids", set()).clear()
    return blocks


def test_a_waiting_request_keeps_its_prefix_until_scheduled():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup()
    old = _request("old", 3 * BS + 1, seed=1)
    _cache_and_free(pool, old, 3)  # the session's previous turn, now free
    pins = pw._Pins(0.5)
    old.status = RequestStatus.WAITING
    pw.pin_new(pins, [old], manager)
    assert pins.by_req["old"] and pins.blocks == 3
    # Fill the pool with other work: the pinned prefix cannot be evicted.
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert all(pool.get_cached_block(h, [0]) is not None for h in old.block_hashes[:3])
    # Scheduled: the pin goes back at the next step.
    old.status = RequestStatus.RUNNING
    pw.release_done(pins, {"old": old}, pool)
    assert pins.blocks == 0 and not pins.by_req
    assert pins.counts["released_reqs"] == 1


def test_without_a_pin_the_queued_prefix_is_evicted():
    pool, _ = _setup()
    old = _request("old", 3 * BS + 1, seed=1)
    _cache_and_free(pool, old, 3)
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert pool.get_cached_block(old.block_hashes[0], [0]) is None


def test_budget_and_try_once():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup(n_blocks=10)  # 9 usable; budget 0.3 -> 3 blocks
    a, b = _request("a", 3 * BS + 1, seed=1), _request("b", 3 * BS + 1, seed=2)
    _cache_and_free(pool, a, 3)
    _cache_and_free(pool, b, 3)
    pins = pw._Pins(0.3)
    for r in (a, b):
        r.status = RequestStatus.WAITING
    pw.pin_new(pins, [a, b], manager)
    assert list(pins.by_req) == ["a"] and pins.counts["over_budget"] == 1
    # a leaves; b is pinned next time; a is not tried again.
    a.status = RequestStatus.FINISHED_ABORTED
    pw.release_done(pins, {"a": a, "b": b}, pool)
    pw.pin_new(pins, [a, b], manager)
    assert list(pins.by_req) == ["b"]
    cold = _request("cold", 2 * BS + 1, seed=3)
    cold.status = RequestStatus.WAITING
    fresh = pw._Pins(0.5)
    pw.pin_new(fresh, [cold], manager)
    assert "cold" not in fresh.by_req and fresh.counts["zero_hit"] == 1


def test_a_request_gone_from_the_scheduler_releases():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup()
    r = _request("r", 2 * BS + 1, seed=4)
    _cache_and_free(pool, r, 2)
    r.status = RequestStatus.WAITING
    pins = pw._Pins(0.5)
    pw.pin_new(pins, [r], manager)
    free_before = pool.get_num_free_blocks()
    pw.release_done(pins, {}, pool)
    assert pool.get_num_free_blocks() == free_before + 2


def test_reserve_releases_latest_queued_pins_first():
    """Below the free reserve, the latest-queued pins are released first."""
    from vllm.v1.request import RequestStatus

    pool, manager = _setup(n_blocks=13)  # 12 usable
    a, b = _request("a", 3 * BS + 1, seed=1), _request("b", 3 * BS + 1, seed=2)
    _cache_and_free(pool, a, 3)
    _cache_and_free(pool, b, 3)
    for r in (a, b):
        r.status = RequestStatus.WAITING
    pins = pw._Pins(1.0)
    pw.pin_new(pins, [a, b], manager)
    assert set(pins.by_req) == {"a", "b"} and pool.get_num_free_blocks() == 6
    taken = pool.get_new_blocks(4)  # running work leaves 2 free
    pw.keep_reserve(pins, [a, b], pool, reserve_frac=4 / 13)  # need 4 free
    assert list(pins.by_req) == ["a"] and pool.get_num_free_blocks() == 5
    pool.free_blocks(taken)
    # With the reserve not met, nothing new is pinned.
    c = _request("c", 2 * BS + 1, seed=5)
    _cache_and_free(pool, c, 2)
    c.status = RequestStatus.WAITING
    pool.get_new_blocks(pool.get_num_free_blocks() - 1)
    pw.pin_new(pins, [c], manager, reserve_frac=0.5)
    assert "c" not in pins.by_req


def test_pin_new_skips_prefix_exceeding_remaining_headroom():
    """A single prefix larger than remaining budget or reserve headroom is skipped."""
    from vllm.v1.request import RequestStatus

    # 10 blocks -> 9 usable; budget=3 (0.35), reserve=5 (0.5).
    pool, manager = _setup(n_blocks=10)
    big = _request("big", 5 * BS + 1, seed=10)
    _cache_and_free(pool, big, 5)
    big.status = RequestStatus.WAITING
    # Exceeds budget (5 > 3).
    pins = pw._Pins(0.35)
    pw.pin_new(pins, [big], manager, reserve_frac=0.0)
    assert "big" not in pins.by_req and pins.counts["over_budget"] == 1
    assert pool.get_num_free_blocks() == 9

    # Fits budget (1.0 -> 10) but would drop free blocks below reserve (9 - 5 = 4 < 5).
    pins_res = pw._Pins(1.0)
    pw.pin_new(pins_res, [big], manager, reserve_frac=0.5)
    assert "big" not in pins_res.by_req and pins_res.counts["over_budget"] == 1
    assert pool.get_num_free_blocks() == 9


def test_waiting_for_remote_kvs_releases_pin():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup()
    r = _request("r", 2 * BS + 1, seed=11)
    _cache_and_free(pool, r, 2)
    r.status = RequestStatus.WAITING
    pins = pw._Pins(0.5)
    pw.pin_new(pins, [r], manager)
    assert "r" in pins.by_req
    r.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    pw.release_done(pins, {"r": r}, pool)
    assert "r" not in pins.by_req and pins.blocks == 0


def test_pin_new_respects_computed_tokens_and_max_cache_hit():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup()
    r_computed = _request("computed", 3 * BS + 1, seed=12)
    _cache_and_free(pool, r_computed, 3)
    r_computed.status = RequestStatus.WAITING
    r_computed.num_computed_tokens = BS

    r_skip = _request("skip", 3 * BS + 1, seed=13)
    _cache_and_free(pool, r_skip, 3)
    r_skip.status = RequestStatus.WAITING
    r_skip.skip_reading_prefix_cache = True

    pins = pw._Pins(1.0)
    pw.pin_new(pins, [r_computed, r_skip], manager)
    assert not pins.by_req and pins.counts["zero_hit"] == 2


def test_pin_new_bypasses_same_step_unwritten_filter():
    """Blocks hashed in the previous step are still visible before new_step_starts()."""
    from vllm.v1.request import RequestStatus

    pool, manager = _setup()
    r = _request("r", 2 * BS + 1, seed=14)
    blocks = _cache_and_free(pool, r, 2)
    # Simulate _patch_vllm_same_step_prefix_hits hiding unwritten blocks.
    orig_get = pool.get_cached_block

    def filtered_get(block_hash, gids):
        found = orig_get(block_hash, gids)
        unwritten = pool.__dict__.get("_tpu_unwritten_block_ids")
        if found and unwritten and any(b.block_id in unwritten for b in found):
            return None
        return found

    pool.get_cached_block = filtered_get
    pool.__dict__["_tpu_unwritten_block_ids"] = {b.block_id for b in blocks}
    r.status = RequestStatus.WAITING
    pins = pw._Pins(0.5)
    pw.pin_new(pins, [r], manager)
    assert "r" in pins.by_req and pins.blocks == 2
    # Unwritten set is restored for orig_schedule() / new_step_starts().
    assert pool.__dict__["_tpu_unwritten_block_ids"] == {b.block_id for b in blocks}


def test_patch_pin_waiting_prefix_flag_and_schedule_wrapper(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    # Inert when flag is off.
    monkeypatch.delenv("VLLM_TPU_PIN_WAITING_PREFIX", raising=False)
    monkeypatch.delattr(Scheduler, "_tpu_pin_waiting_patch", raising=False)
    monkeypatch.delattr(Scheduler, "_tpu_pin_waiting_params", raising=False)
    orig = Scheduler.schedule
    pw.patch_pin_waiting_prefix()
    assert Scheduler.schedule is orig

    # Active when flag is on: pins before orig_schedule and releases on next step.
    events: list[tuple[str, int]] = []

    def fake_schedule(self):
        pins = self.__dict__["_tpu_pin_waiting"]
        events.append(("schedule", pins.blocks))
        return "ok"

    monkeypatch.setattr(Scheduler, "schedule", fake_schedule)
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_PREFIX", "1")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_MAX_FRAC", "0.5")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "0.2")
    pw.patch_pin_waiting_prefix()

    pool, manager = _setup(n_blocks=10)
    r = _request("r", 2 * BS + 1, seed=15)
    _cache_and_free(pool, r, 2)
    r.status = RequestStatus.WAITING

    sched = Scheduler.__new__(Scheduler)
    sched.kv_cache_manager = manager
    sched.requests = {"r": r}
    sched.waiting = [r]

    assert sched.schedule() == "ok"
    assert events == [("schedule", 2)]
    assert sched.__dict__["_tpu_pin_waiting"].blocks == 2

    # Move to RUNNING -> released before next orig_schedule.
    r.status = RequestStatus.RUNNING
    sched.waiting = []
    assert sched.schedule() == "ok"
    assert events == [("schedule", 2), ("schedule", 0)]
    assert sched.__dict__["_tpu_pin_waiting"].blocks == 0


def test_pin_waiting_frac_env_validation(monkeypatch):
    import pytest

    from vllm_torchtpu import envs

    for name in (
        "VLLM_TPU_PIN_WAITING_MAX_FRAC",
        "VLLM_TPU_PIN_WAITING_RESERVE_FRAC",
    ):
        for bad in ("-0.1", "1.5", "nan", "inf"):
            monkeypatch.setenv(name, bad)
            with pytest.raises(ValueError):
                getattr(envs, name)


def test_srpt_runs_pin_step_before_hold_selection(monkeypatch):
    """SrptPrefillScheduler runs the pin step before _select_chunks_to_hold so
    hold-admission sees the post-pin free block count and does not double-pin."""
    from types import SimpleNamespace

    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.core.experimental.srpt_prefill_scheduler import (
        SrptPrefillScheduler,
    )

    pool, manager = _setup(n_blocks=10)  # 9 usable
    req = _request("w1", 3 * BS + 1, seed=12)
    _cache_and_free(pool, req, 3)
    req.status = RequestStatus.WAITING

    observed_free_at_hold = []

    def fake_orig_schedule(self, *args, **kwargs):
        return SimpleNamespace(num_scheduled_tokens={})

    monkeypatch.setattr(Scheduler, "schedule", fake_orig_schedule)
    monkeypatch.setattr(Scheduler, "_tpu_pin_waiting_patch", False, raising=False)
    monkeypatch.setattr(Scheduler, "_tpu_pin_waiting_params", None, raising=False)
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_PREFIX", "1")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_MAX_FRAC", "0.5")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "0.2")
    pw.patch_pin_waiting_prefix()

    sched = SrptPrefillScheduler.__new__(SrptPrefillScheduler)
    sched.kv_cache_manager = manager
    sched.requests = {"w1": req}
    sched.waiting = [req]
    sched.running = []
    sched.policy = SchedulingPolicy.FCFS
    sched.attn_work_cap = 0
    sched._other_rank_decoding = False
    sched.max_num_running_reqs = 4
    sched.max_num_active_reqs = 4
    sched._attn_capped = set()
    sched.cache_config = SimpleNamespace(block_size=BS)
    sched._prune_hold_state = lambda: None
    sched._order_running = lambda: None

    def spy_select_holds():
        observed_free_at_hold.append(pool.get_num_free_blocks())
        return [], None

    sched._select_chunks_to_hold = spy_select_holds

    assert pool.get_num_free_blocks() == 9
    sched.schedule()
    # Pinning took 3 blocks BEFORE _select_chunks_to_hold ran, leaving 6 free.
    assert observed_free_at_hold == [6]
    assert sched.__dict__["_tpu_pin_waiting"].blocks == 3
    assert "_tpu_pin_waiting_ran" not in sched.__dict__
