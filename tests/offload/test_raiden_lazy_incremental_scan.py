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
"""TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN against the full lazy scan.

- Differential: randomized allocate / prefix-hit / free / rehash / fence /
  save / fail / evict traces drive a full-scan and an incremental-scan
  scheduler in lockstep. When every loss of a key from the host pool fires the
  store's eviction callback, the two create the same store jobs (keys, blocks,
  order), make the same refresh calls, and cancel and drain the same jobs.
- Silent displacement (the pool drops a key without a callback): the
  incremental scan offers the key again within its re-probe period while the
  block stays in the window.
- Per-step cost of both scans on the mock store at several window sizes
  (reported).
"""

import random
import statistics
import time

import pytest
import test_raiden_store_offload as rso  # noqa: E402

from vllm_torchtpu.offload import raiden_connector as rc
from vllm_torchtpu.offload import raiden_store

TPC = rso.TestLazyOffload.TPC


@pytest.fixture(autouse=True)
def _short_drain_timeout(monkeypatch):
    # The traces land a store's DMA before its block is reused (as the
    # drain test does); a drain that still waits gives up quickly instead of
    # after the 30 s default. Both arms see the same deterministic fake.
    monkeypatch.setattr(raiden_store, "_DRAIN_TIMEOUT_S", 0.05)


def _land_saves_of(arm, block_id):
    """A launched store's DMA lands while the scheduler drains it, before the
    allocator hands its block on."""
    sched, manager, store = arm.sched, arm.h.manager, arm.h.store
    for job_id in sorted(sched._block_id_to_pending_jobs.get(block_id, ())):
        job = sched._jobs.get(job_id)
        if job is None or not manager.is_job_launched(job_id):
            continue
        saving = set(store._saving)
        hashes = [h for key in job.keys for h in rso.sub_hashes(key) if h in saving]
        if hashes:
            store.complete_save(hashes)


class _CallbackLruStore(rso.LruFakeKVCacheStore):
    """An LRU host pool whose displacements fire the eviction callback at
    once, the case where every loss of lookup visibility is reported."""

    def insert(self, block_hashes, slices, on_host) -> bool:
        before = {h for h, e in self.entries.items() if e.is_candidate}
        if not super().insert(block_hashes, slices, on_host):
            return False
        displaced = [
            h for h, e in self.entries.items() if e.is_candidate and h not in before
        ]
        if displaced:
            self.simulate_evict(displaced)
        return True


class _Arm:
    """One lazy scheduler over its own free queue, store and manager."""

    def __init__(self, incremental, store, num_blocks, window, refresh):
        self.h = rso.TestLazyOffload()
        self.sched = self.h._make(num_blocks=num_blocks, window=window, store=store)
        self.sched._lazy.refresh_resident = refresh
        if incremental:
            assert self.h.manager.track_lost_keys()
            self.sched._lazy.incremental = rc._IncrementalScan()
        self.refreshes: list[list] = []
        manager = self.h.manager
        original = manager.refresh_resident

        def record(keys):
            keys = list(keys)
            self.refreshes.append(keys)
            return original(keys)

        manager.refresh_resident = record
        self.allocated: list[int] = []
        self.echo: list[int] = []

    @property
    def queue(self):
        return self.h.queue

    def free_ids(self):
        return [b.block_id for b in self.queue.iter_blocks_after(None)]

    def step(self):
        """One scheduler step; returns what the step decided."""
        sched = self.sched
        before = set(sched._fence_pending)
        refresh_mark = len(self.refreshes)
        meta = self.h._step(sched)
        new = sorted(set(sched._fence_pending) - before)
        self.echo = sorted(meta.finished_store_job_ids)
        stats = sched._lazy.stats
        return (
            [
                (
                    j,
                    tuple(sched._fence_pending[j].device_block_ids),
                    tuple(sched._fence_pending[j].keys),
                )
                for j in new
            ],
            [tuple(k) for k in self.refreshes[refresh_mark:]],
            sorted(meta.fence_job_ids),
            self.echo,
            {k: stats[k] for k in ("stored", "cancelled", "drained", "failed")},
            stats["refreshed"],
        )


def _apply_ops(rng, arms, vocab, min_moves=0):
    """The same random operations on every arm (they hold the same state).
    `min_moves` blocks at least are allocated from the head and freed to the
    tail each step, so the window drifts every step."""
    a0 = arms[0]
    free = a0.free_ids()
    # The allocator takes blocks from the head and drops their cached hash.
    for _ in range(rng.randint(min_moves, 2)):
        if not free:
            break
        bid = free.pop(0)
        for arm in arms:
            _land_saves_of(arm, bid)
            arm.h.blocks[bid].reset_hash()
            arm.h._allocate(arm.sched, bid)
            arm.allocated.append(bid)
    # A prefix hit takes a cached block from the middle and keeps its hash.
    if free and rng.random() < 0.2:
        bid = rng.choice(free)
        if a0.h.blocks[bid].block_hash is not None:
            free.remove(bid)
            for arm in arms:
                _land_saves_of(arm, bid)
                arm.h._allocate(arm.sched, bid)
                arm.allocated.append(bid)
    # Requests finish: their blocks go back to the tail with computed KV.
    for _ in range(rng.randint(min_moves, 2)):
        if not a0.allocated:
            break
        bid = rng.choice(a0.allocated)
        name = rng.choice(vocab)
        for arm in arms:
            block = arm.h.blocks[bid]
            arm.allocated.remove(bid)
            block.ref_cnt = 0
            if block.block_hash is not None:
                block.reset_hash()
            arm.h._cache(bid, name, TPC)
            arm.queue.append(block)
    # Every rank fences some parked stores: they launch.
    parked = sorted(a0.sched._fence_pending)
    fenced = [j for j in parked if rng.random() < 0.5]
    # Some launched saves land, a few fail.
    landing = sorted(a0.h.store._saving)
    done = [h for h in landing if rng.random() < 0.6]
    fail = rng.random() < 0.05
    for arm in arms:
        if arm.echo:
            arm.sched.update_connector_output(arm.h._worker_output(completed=arm.echo))
        if fenced:
            arm.sched.update_connector_output(arm.h._worker_output(fenced=fenced))
        if done:
            arm.h.store.complete_save(done, success=not fail)


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_matches_the_full_scan_when_evictions_are_reported(seed, refresh):
    rng = random.Random(seed)
    vocab = [b"k%02d" % i for i in range(24)]
    arms = [
        _Arm(inc, _CallbackLruStore(capacity=6 * 4), 40, 12, refresh)
        for inc in (False, True)
    ]
    differing = []
    for step in range(300):
        _apply_ops(rng, arms, vocab)
        full, inc = (arm.step() for arm in arms)
        if full != inc:
            differing.append((step, full, inc))
    assert not differing, differing[:2]
    # The trace exercised what it is meant to: stores, reuse cancels, pool
    # evictions reported through the callback, and fewer directory probes.
    stats = arms[0].sched._lazy.stats
    assert stats["stored"] > 20 and stats["cancelled"] > 0
    assert arms[1].h.manager.host_evicted_keys > 0
    assert arms[1].h.manager.store_lookups < arms[0].h.manager.store_lookups


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_silent_displacement_is_offered_again_within_the_period(seed, refresh):
    """The pool displaces keys with no callback. While a displaced key's
    block stays in the window, the incremental scan parks a store for it
    within its re-probe period. The window drifts every step (at least one
    block allocated from the head and one freed to the tail), so the bound is
    checked against a moving window: the re-probe is keyed by offload key and
    its last probe step, not by window position."""
    rng = random.Random(seed)
    vocab = [b"k%02d" % i for i in range(24)]
    arm = _Arm(True, rso.LruFakeKVCacheStore(capacity=6 * 4), 40, 12, refresh)
    incremental = arm.sched._lazy.incremental
    store = arm.h.store
    manager = arm.h.manager
    # key -> [step displaced, largest re-probe period since]
    watch: dict = {}
    checked = 0
    for step in range(400):
        candidates_before = {h for h, e in store.entries.items() if e.is_candidate}
        _apply_ops(rng, [arm], vocab, min_moves=1)
        displaced = {
            h for h, e in store.entries.items() if e.is_candidate
        } - candidates_before
        for sub_hash in displaced:
            parsed = manager._sub_hash_to_offload_key(sub_hash)
            if parsed is not None and parsed[0] in incremental.probed_at:
                watch.setdefault(parsed[0], [step, incremental.period])
        arm.step()
        parked = {k for p in arm.sched._fence_pending.values() for k in p.keys}
        for key, entry in list(watch.items()):
            since = entry[0]
            entry[1] = period = max(entry[1], incremental.period)
            if key in parked:
                # Offered again within the period.
                assert step - since <= period, (key, since, step, period)
                checked += 1
                del watch[key]
            elif key not in incremental.probed_at:
                # Its block left the window (or another block's store of the
                # same key is in flight): nothing for this scan to offer.
                del watch[key]
            else:
                # Still answered from memory: only inside the period.
                assert step - since < period, (key, since, step, period)
    assert checked > 0


def _bench_arm(incremental, window, resident_share=0.9, seed=0):
    """A lazy scheduler at steady state: a full window of cached blocks,
    `resident_share` of whose keys the tier holds."""
    rng = random.Random(seed)
    store = rso.FakeKVCacheStore()
    h = rso.TestLazyOffload()
    sched = h._make(num_blocks=window + 400, window=window, store=store)
    manager = rso.make_manager(store, num_blocks=4 * window)
    manager.disable_request_stores()
    h.manager = sched.manager = sched._raiden_manager = manager
    sched._lazy.refresh_resident = True
    if incremental:
        assert manager.track_lost_keys()
        sched._lazy.incremental = rc._IncrementalScan()
    sched._tier_counters = rc._TierCounters(interval_s=1e9, start=time.perf_counter())
    counter = iter(range(10**9))

    def fresh(bid):
        name = b"b%09d" % next(counter)
        h._cache(bid, name, TPC)
        if rng.random() < resident_share:
            rso.seed_host_entries(store, h._okey(name))

    for bid in range(1, window + 400):
        fresh(bid)
    return h, sched, fresh


@pytest.mark.parametrize("window", [1024, 2048, 4448, 8192])
def test_per_step_scan_cost(window, capsys):
    """Median scan ms and directory probes per step, full vs incremental, on
    the mock store (reported; the real KVCacheStore needs registered workers
    and does not run on CPU here)."""
    a = 72  # blocks allocated per step, J6's measured rate
    out = {}
    for incremental in (False, True):
        h, sched, fresh = _bench_arm(incremental, window)
        tier = sched._tier_counters
        times, probes = [], []
        for step in range(80):
            for _ in range(a):
                head = next(iter(h.queue.iter_blocks_after(None)))
                head.reset_hash()
                h._allocate(sched, head.block_id)
                h.queue.append(head)  # the request finishes at once
                h.blocks[head.block_id].ref_cnt = 0
                fresh(head.block_id)
            scan0, lookups0 = tier.scan_s, tier.counts["scan_lookups"]
            h._step(sched)
            if step >= 20:
                times.append(1e3 * (tier.scan_s - scan0))
                probes.append(tier.counts["scan_lookups"] - lookups0)
        out[incremental] = (statistics.median(times), statistics.mean(probes))
        if incremental:
            period = sched._lazy.incremental.period
    with capsys.disabled():
        print(
            f"\nlazy scan W={window} a={a}: full {out[False][0]:.2f} ms "
            f"{out[False][1]:.0f} probes/step; incremental {out[True][0]:.2f} ms "
            f"{out[True][1]:.0f} probes/step (period {period})"
        )
    assert out[True][1] < out[False][1]


def test_period_follows_the_runway():
    inc = rc._IncrementalScan()
    inc.note_allocations(72)
    inc.set_period(4448)  # runway 61.8 steps
    assert inc.period == 15
    inc.set_period(64)  # a short window: runway < 4 steps
    assert inc.period == 1
    idle = rc._IncrementalScan()
    idle.note_allocations(0)
    idle.set_period(4448)
    assert idle.period == rc._INCREMENTAL_MAX_PERIOD


@pytest.mark.parametrize("first", [1, 100])
@pytest.mark.parametrize("window", [4524, 50_000])
def test_period_survives_a_long_allocation_lull(first, window):
    # After a lull the average decays toward 0 without reaching it, so
    # window / average overflows to inf; inf // 4 is nan in Python, and the
    # old int() raised ValueError (seen in a serving run on 2026-12-07).
    inc = rc._IncrementalScan()
    inc.note_allocations(first)
    overflowed = 0  # calls in the old crash state: average > 0, window / average == inf
    for _ in range(10_000):
        inc.note_allocations(0)
        a = inc.alloc_per_step
        overflowed += bool(a and window / a == float("inf"))
        inc.set_period(window)
        assert 1 <= inc.period <= rc._INCREMENTAL_MAX_PERIOD
    assert overflowed > 0  # the lull reached the state that crashed
    assert inc.runway == float("inf")
    assert inc.period == rc._INCREMENTAL_MAX_PERIOD
    for _ in range(100):  # allocations resume: the average and the period follow again
        inc.note_allocations(72)
    inc.set_period(
        4448
    )  # runway about 61.8 steps, as in test_period_follows_the_runway
    assert inc.period == 15


def test_rolling_reprobe_covers_every_cached_key_within_the_period():
    inc = rc._IncrementalScan()
    keys = [b"k%03d" % i for i in range(100)]
    inc.period = 10
    inc.update(inc.select(keys), set(keys))  # all cached at step 1
    last = {k: inc.step for k in keys}
    per_step = []
    for _ in range(40):
        probe = inc.select(keys)
        per_step.append(len(probe))
        for k in probe:
            last[k] = inc.step
        inc.update(probe, set(probe))
        assert all(inc.step - s <= inc.period for s in last.values())
    # No spike: the re-probes spread over the period.
    assert max(per_step) <= 10 + 1


def test_lost_keys_are_reprobed_next_step():
    inc = rc._IncrementalScan()
    inc.period = 64
    keys = [b"a", b"b", b"c"]
    inc.update(inc.select(keys), set(keys))  # all three held
    probe = inc.select(keys)
    assert probe == [b"a"]  # only the rolling quota, ceil(3 / 64), oldest first
    inc.update(probe, set(probe))
    inc.forget({b"b"})  # the eviction callback reported b
    assert inc.select(keys) == [b"b", b"c"]  # b at once, plus the quota
    assert inc.lost == 1


def test_enable_needs_lazy_offload_and_the_eviction_callback(caplog):
    h = rso.TestLazyOffload()
    sched = h._make()
    sched._enable_incremental_scan()
    assert isinstance(sched._lazy.incremental, rc._IncrementalScan)

    sched2 = h._make()
    sched2._raiden_manager._supports_eviction_callback = False
    sched2._enable_incremental_scan()
    assert sched2._lazy.incremental is None

    sched3 = h._make()
    sched3._lazy = None
    sched3._enable_incremental_scan()  # warns, no state
    assert sched3._lazy is None


def test_switch_is_off_by_default(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.delenv("TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN", raising=False)
    assert envs.environment_variables["TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN"]() is False


def test_compile_key_ignores_the_switch():
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm_torchtpu.compilation.tpu_compiler import compute_tpu_compilation_hash

    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.9,
            num_gpu_blocks=1024,
            num_gpu_blocks_override=None,
        ),
        model_config=SimpleNamespace(max_model_len=4096),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=16),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=None,
    )
    with patch(
        "vllm_torchtpu.compilation.tpu_compiler._iter_runtime_cache_key_files",
        return_value=[],
    ):
        keys = {}
        for name, value in (
            ("TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN", "0"),
            ("TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN", "1"),
            # Control: a knob in the key changes it in this same harness.
            ("ONEHOT_MOE_PERMUTE_THRESHOLD", "0"),
            ("ONEHOT_MOE_PERMUTE_THRESHOLD", "4096"),
        ):
            with patch.dict(os.environ, {name: value}):
                keys[(name, value)] = compute_tpu_compilation_hash(config)
    scan = "TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN"
    control = "ONEHOT_MOE_PERMUTE_THRESHOLD"
    assert keys[(scan, "0")] == keys[(scan, "1")]
    assert keys[(control, "0")] != keys[(control, "4096")]
