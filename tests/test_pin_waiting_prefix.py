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

import pytest

from vllm_torchtpu import envs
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
    """Pins never squeeze scheduling: below reserve, last-queued pins go first."""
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


def test_patch_is_inert_by_default(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    monkeypatch.delenv("VLLM_TPU_PIN_WAITING_PREFIX", raising=False)
    orig = Scheduler.schedule
    assert pw.enabled() is False
    pw.patch_pin_waiting_prefix()
    assert Scheduler.schedule is orig


def test_preempted_request_keeps_pin_and_reserve_blocks_oversized_pin():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup(n_blocks=10)  # 9 usable
    r = _request("r", 3 * BS + 1, seed=1)
    _cache_and_free(pool, r, 3)
    r.status = RequestStatus.PREEMPTED
    pins = pw._Pins(0.5)
    pw.pin_new(pins, [r], manager, reserve_frac=0.5)
    # 9 free - 3 needed = 6 >= 5 (reserve) -> pinned.
    assert list(pins.by_req) == ["r"]
    # PREEMPTED stays pinned across release_done.
    pw.release_done(pins, {"r": r}, pool)
    assert list(pins.by_req) == ["r"]

    # A single request whose prefix would push free blocks below reserve is skipped.
    big = _request("big", 3 * BS + 1, seed=2)
    _cache_and_free(pool, big, 3)
    big.status = RequestStatus.WAITING
    # Currently 6 free; pinning 3 would leave 3 < 5 reserve.
    pw.pin_new(pins, [big], manager, reserve_frac=0.5)
    assert "big" not in pins.by_req
    assert "big" not in pins.tried


def test_patched_schedule_pins_and_releases_with_same_step_patch(monkeypatch):
    """End-to-end check of the Scheduler.schedule wrapper on a real KVCacheManager
    with _patch_vllm_same_step_prefix_hits active."""
    import torch
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.request import RequestStatus

    from tests.platforms.same_step_prefix_hits_test_utils import apply_patch

    apply_patch(monkeypatch)

    spec = FullAttentionSpec(
        block_size=BS, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    kv_cfg = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["attn"], spec)],
    )
    manager = KVCacheManager(
        kv_cfg,
        max_model_len=256,
        scheduler_block_size=BS,
        hash_block_size=BS,
        enable_caching=True,
    )

    # Seed blocks in step 1 without clearing _tpu_unwritten_block_ids manually:
    # the patched schedule wrapper must clear them via manager.new_step_starts().
    req = _request("w1", 3 * BS + 1, seed=7)
    blocks = manager.block_pool.get_new_blocks(3)
    manager.block_pool.cache_full_blocks(req, blocks, 0, 3, BS, 0)
    manager.block_pool.free_blocks(blocks)
    assert manager.block_pool.__dict__.get("_tpu_unwritten_block_ids")

    sched = Scheduler.__new__(Scheduler)
    sched.kv_cache_manager = manager
    req.status = RequestStatus.WAITING
    sched.requests = {"w1": req}
    sched.waiting = [req]

    schedule_calls = 0

    def fake_orig_schedule(self, *args, **kwargs):
        nonlocal schedule_calls
        schedule_calls += 1
        self.kv_cache_manager.new_step_starts()
        return f"step-{schedule_calls}"

    monkeypatch.setattr(Scheduler, "schedule", fake_orig_schedule)
    monkeypatch.setattr(Scheduler, "_tpu_pin_waiting_patch", False, raising=False)
    monkeypatch.setattr(Scheduler, "_tpu_pin_waiting_params", None, raising=False)
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_PREFIX", "1")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_MAX_FRAC", "0.5")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "0.2")
    pw.patch_pin_waiting_prefix()

    # Step 2: wrapper clears unwritten IDs, pins w1's 3 cached blocks, then runs orig.
    assert sched.schedule() == "step-1"
    pins = sched.__dict__["_tpu_pin_waiting"]
    assert list(pins.by_req) == ["w1"] and pins.blocks == 3

    # Pool pressure cannot evict w1's pinned blocks.
    pressure = manager.block_pool.get_new_blocks(
        manager.block_pool.get_num_free_blocks()
    )
    assert all(
        manager.block_pool.get_cached_block(h, [0]) is not None
        for h in req.block_hashes[:3]
    )
    manager.block_pool.free_blocks(pressure)

    # Once w1 leaves WAITING (scheduled as RUNNING), the next step releases its pin.
    req.status = RequestStatus.RUNNING
    sched.waiting = []
    assert sched.schedule() == "step-2"
    assert pins.blocks == 0 and not pins.by_req
    assert pins.counts["released_reqs"] == 1


def test_single_prefix_exceeding_budget_is_not_pinned():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup(n_blocks=10)  # budget 0.3 -> 3 blocks
    big = _request("big", 4 * BS + 1, seed=10)
    _cache_and_free(pool, big, 4)
    big.status = RequestStatus.WAITING
    pins = pw._Pins(0.3)
    pw.pin_new(pins, [big], manager)
    assert pins.blocks == 0
    assert "big" not in pins.by_req
    assert pins.counts["over_budget"] == 1


def test_prefix_cache_hit_limit_zero_skips_pinning():
    from vllm.v1.request import RequestStatus

    pool, manager = _setup(n_blocks=10)
    req = _request("no_hit", 3 * BS + 1, seed=11)
    _cache_and_free(pool, req, 3)
    req.status = RequestStatus.WAITING
    req.prefix_cache_hit_limit = 0
    pins = pw._Pins(0.5)
    pw.pin_new(pins, [req], manager)
    assert pins.blocks == 0
    assert "no_hit" not in pins.by_req
    assert pins.counts["zero_hit"] == 1


@pytest.mark.parametrize(
    "var_name,bad_value",
    [
        ("VLLM_TPU_PIN_WAITING_MAX_FRAC", "-0.1"),
        ("VLLM_TPU_PIN_WAITING_MAX_FRAC", "1.5"),
        ("VLLM_TPU_PIN_WAITING_MAX_FRAC", "inf"),
        ("VLLM_TPU_PIN_WAITING_MAX_FRAC", "nan"),
        ("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "-0.1"),
        ("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "1.5"),
        ("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "inf"),
        ("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "nan"),
    ],
)
def test_pin_waiting_frac_knobs_reject_out_of_range(monkeypatch, var_name, bad_value):
    monkeypatch.setenv(var_name, bad_value)
    with pytest.raises(ValueError, match=var_name):
        getattr(envs, var_name)


def test_srpt_runs_pin_step_before_hold_selection(monkeypatch):
    """SrptPrefillScheduler runs the pin step before _select_chunks_to_hold so
    hold-admission sees the post-pin free block count and does not double-pin."""
    from vllm.v1.core.sched.request_queue import SchedulingPolicy
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.core.experimental.srpt_prefill_scheduler import (
        SrptPrefillScheduler,
    )

    pool, manager = _setup(n_blocks=10)  # 9 usable
    manager.new_step_starts = lambda: None
    req = _request("w1", 3 * BS + 1, seed=12)
    _cache_and_free(pool, req, 3)
    req.status = RequestStatus.WAITING

    observed_free_at_hold = []

    def fake_orig_schedule(self, *args, **kwargs):
        return NS(num_scheduled_tokens={"other": 1})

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
    sched.cache_config = NS(block_size=BS)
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


def test_idle_no_progress_releases_pins_and_allows_head_admission(monkeypatch):
    """When idle FCFS head cannot fit because later waiting pins hold blocks,
    pins release after the no-progress step and stay suppressed until admission."""
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    pool, manager = _setup(n_blocks=100)  # 99 usable
    manager.new_step_starts = lambda: None
    head = _request("head", 80 * BS, seed=1)
    later = _request("later", 30 * BS + 1, seed=2)
    _cache_and_free(pool, later, 30)
    head.status = RequestStatus.WAITING
    later.status = RequestStatus.WAITING

    def fake_orig_schedule(self, *args, **kwargs):
        if pool.get_num_free_blocks() >= 80:
            head.status = RequestStatus.RUNNING
            self.waiting.remove(head)
            self.running.append(head)
            return NS(num_scheduled_tokens={"head": 80 * BS})
        return NS(num_scheduled_tokens={})

    monkeypatch.setattr(Scheduler, "schedule", fake_orig_schedule)
    monkeypatch.setattr(Scheduler, "_tpu_pin_waiting_patch", False, raising=False)
    monkeypatch.setattr(Scheduler, "_tpu_pin_waiting_params", None, raising=False)
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_PREFIX", "1")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_MAX_FRAC", "0.35")
    monkeypatch.setenv("VLLM_TPU_PIN_WAITING_RESERVE_FRAC", "0.25")
    pw.patch_pin_waiting_prefix()

    sched = Scheduler.__new__(Scheduler)
    sched.kv_cache_manager = manager
    sched.requests = {"head": head, "later": later}
    sched.waiting = [head, later]
    sched.running = []

    # Step 1: pins take 30 blocks (69 free < 80 needed), no progress -> releases pins.
    out1 = sched.schedule()
    assert out1.num_scheduled_tokens == {}
    assert pool.get_num_free_blocks() == 99
    assert sched.__dict__["_tpu_pin_waiting"].blocks == 0
    assert sched.__dict__["_tpu_pin_waiting"].skip_pin_until_progress is True

    # Step 2: re-pinning is suppressed while idle, so head is admitted.
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens == {"head": 80 * BS}
    assert sched.running == [head]
    assert sched.__dict__["_tpu_pin_waiting"].skip_pin_until_progress is False
