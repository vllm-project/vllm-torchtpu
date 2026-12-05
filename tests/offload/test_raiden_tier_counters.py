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
"""TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S: each host-tier counter moves on a
scripted store / cancel / drain / load / evict / lookup / scan sequence, the
engine-thread cost fields (directory lookups, drains, build_connector_meta and
completion-poll time) move with them, the interval line carries them and
resets, and the knob stays out of the compile key."""

import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import test_raiden_store_offload as rso  # noqa: E402

from vllm_torchtpu.offload import raiden_connector as rc


def _counters(interval_s: float = 1e9) -> rc._TierCounters:
    return rc._TierCounters(interval_s=interval_s, start=time.perf_counter())


def _fence_flow():
    return rso.TestSchedulerFenceFlow()


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S", raising=False)
    assert rc._TierCounters.from_env() is None
    monkeypatch.setenv("TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S", "1")
    counters = rc._TierCounters.from_env()
    assert counters is not None and counters.interval_s == 1.0


def test_store_created_launched_completed():
    flow = _fence_flow()
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    manager.prepare_store([rso._key(0)], rso._ctx())
    sched = flow._make_scheduler(manager)
    sched._tier_counters = tier = _counters()

    flow._build_meta(
        sched, flow._stock_meta(store_jobs={7: flow._store_job([rso._key(0)], [5])})
    )
    assert (tier.counts["store_jobs"], tier.counts["store_blocks"]) == (1, 1)
    assert tier.counts["store_launched"] == 0
    flow._ack(sched, [7])
    assert tier.counts["store_launched"] == 0  # one rank of two
    flow._ack(sched, [7])
    assert tier.counts["store_launched"] == 1
    assert tier.counts["store_launched_blocks"] == 1  # one block, for the DMA bytes
    store.complete_save(rso.sub_hashes(rso._key(0)))
    flow._build_meta(sched, flow._stock_meta())
    assert tier.counts["store_completed"] == 1
    assert tier.counts["store_failed"] == 0


def test_store_cancelled_before_launch_and_drained_after():
    flow = _fence_flow()
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    manager.prepare_store([rso._key(0), rso._key(1)], rso._ctx())
    sched = flow._make_scheduler(manager)
    sched._tier_counters = tier = _counters()

    flow._build_meta(
        sched,
        flow._stock_meta(
            store_jobs={
                7: flow._store_job([rso._key(0)], [5]),
                8: flow._store_job([rso._key(1)], [6]),
            }
        ),
    )
    flow._ack(sched, [8], count=2)  # job 8 launches; job 7 stays parked
    store.complete_save(rso.sub_hashes(rso._key(1)))  # so the drain returns
    flow._build_meta(sched, flow._stock_meta(jobs_to_flush={7, 8}))
    assert tier.counts["store_cancelled"] == 1
    assert tier.counts["store_drained"] == 1
    # One synchronous drain call, timed (the cancel alone is not a drain).
    assert tier.counts["drains"] == 1
    assert tier.drain_max_s >= 0.0 and tier.drain_s == tier.drain_max_s
    # Every build_connector_meta call is timed; its vLLM base part is inside.
    assert tier.counts["bcm_calls"] == 2
    assert 0.0 <= tier.bcm_base_s <= tier.bcm_s
    assert tier.bcm_max_s <= tier.bcm_s


def test_no_drain_when_nothing_launched_is_flushed():
    flow = _fence_flow()
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    manager.prepare_store([rso._key(0)], rso._ctx())
    sched = flow._make_scheduler(manager)
    sched._tier_counters = tier = _counters()

    flow._build_meta(
        sched, flow._stock_meta(store_jobs={7: flow._store_job([rso._key(0)], [5])})
    )
    flow._build_meta(sched, flow._stock_meta(jobs_to_flush={7}))
    assert tier.counts["store_cancelled"] == 1
    assert tier.counts["drains"] == 0 and tier.drain_s == 0.0


def test_completion_poll_is_timed():
    flow = _fence_flow()
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    sched = flow._make_scheduler(manager)
    sched._tier_counters = tier = _counters()
    assert sched.poll_and_complete_transfers(SimpleNamespace()) == 0
    assert sched.poll_and_complete_transfers(SimpleNamespace()) == 0
    assert tier.counts["poll_calls"] == 2
    assert 0.0 <= tier.poll_max_s <= tier.poll_s


def test_load_submitted_and_completed():
    flow = _fence_flow()
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    rso.seed_host_entries(store, rso._key(0))
    manager.prepare_load([rso._key(0)], rso._ctx("r1"))
    sched = flow._make_scheduler(manager)
    sched._tier_counters = tier = _counters()

    flow._build_meta(
        sched, flow._stock_meta(load_jobs={3: flow._load_job([rso._key(0)], [10])})
    )
    assert (tier.counts["load_jobs"], tier.counts["load_blocks"]) == (1, 1)
    store.complete_load(rso.sub_hashes(rso._key(0)))
    flow._build_meta(sched, flow._stock_meta())
    assert tier.counts["load_completed"] == 1
    assert tier.counts["load_failed"] == 0


def test_host_evictions_are_counted_and_reported_as_deltas():
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    rso.seed_host_entries(store, rso._key(0))
    rso.seed_host_entries(store, rso._key(1))
    subs = rso.sub_hashes(rso._key(0))
    store.simulate_evict(subs[:1])  # the key stops being whole on its first loss
    assert (manager.host_evicted_keys, manager.host_evicted_sub_hashes) == (1, 1)
    store.simulate_evict(subs[1:])
    assert (manager.host_evicted_keys, manager.host_evicted_sub_hashes) == (
        1,
        len(subs),
    )

    tier = _counters()
    lines = []
    with patch.object(rc.logger, "info", lambda fmt, *a: lines.append(fmt % a)):
        tier.emit(time.perf_counter(), manager, None)
        store.simulate_evict(rso.sub_hashes(rso._key(1)))
        tier.emit(time.perf_counter(), manager, None)
    assert f"host_evict keys=1 sub_blocks={len(subs)} " in lines[0]
    assert (
        f"host_evict keys=1 sub_blocks={len(rso.sub_hashes(rso._key(1)))} " in lines[1]
    )


def test_lookups_count_first_hits_and_deferrals():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    sched = object.__new__(rc.TPURaidenOffloadingScheduler)
    sched._tier_counters = tier = _counters()
    req = SimpleNamespace(request_id="r1", arrival_time=time.time() - 0.5)
    other = SimpleNamespace(request_id="r2", arrival_time=time.time())
    with patch.object(
        OffloadingConnectorScheduler,
        "get_num_new_matched_tokens",
        side_effect=[(None, False), (512, True), (512, True), (0, False)],
    ):
        assert sched.get_num_new_matched_tokens(req, 256) == (None, False)
        assert sched.get_num_new_matched_tokens(req, 256) == (512, True)
        assert sched.get_num_new_matched_tokens(req, 256) == (512, True)  # repeat
        assert sched.get_num_new_matched_tokens(other, 1024) == (0, False)
    counts = tier.counts
    assert counts["lookup_calls"] == 4
    assert counts["lookup_deferred"] == 1
    assert counts["lookup_first"] == 2
    assert counts["hbm_hit_tokens"] == 256 + 1024
    assert counts["tier_hit_tokens"] == 512
    assert tier.first_delay_s >= 0.5


def test_lazy_scan_is_timed_and_its_stores_counted():
    lazy_case = rso.TestLazyOffload()
    sched = lazy_case._make(num_blocks=8, window=4)
    sched._tier_counters = tier = _counters()
    for block_id, name in ((1, b"a"), (2, b"b"), (3, b"c")):
        lazy_case._cache(block_id, name, rso.TestLazyOffload.TPC)
    manager = sched._raiden_manager
    lookups0 = manager.store_lookups
    lazy_case._step(sched)
    assert tier.counts["scan_steps"] == 1
    assert sched._lazy.scanned == 3
    assert tier.counts["store_jobs"] == len(sched._lazy.jobs) == 3
    assert tier.scan_s > 0.0
    # The scan's directory probes: one lookup per candidate key it admitted,
    # counted inside the scan and in the manager's totals.
    assert tier.counts["scan_lookups"] >= 3
    assert tier.counts["scan_lookup_keys"] >= tier.counts["scan_lookups"]
    assert manager.store_lookups - lookups0 >= tier.counts["scan_lookups"]


def test_manager_counts_every_directory_lookup():
    store = rso.FakeKVCacheStore()
    manager = rso.make_manager(store)
    rso.seed_host_entries(store, rso._key(0))
    subs = len(rso.sub_hashes(rso._key(0)))
    assert (manager.store_lookups, manager.store_lookup_keys) == (0, 0)
    manager.refresh_resident([rso._key(0)])
    assert (manager.store_lookups, manager.store_lookup_keys) == (1, subs)
    manager.touch([rso._key(0)], rso._ctx())
    assert (manager.store_lookups, manager.store_lookup_keys) == (2, 2 * subs)


def test_interval_line_carries_counts_and_resets():
    tier = _counters(interval_s=1e-9)
    tier.note_drain(0.004)
    tier.note_build_meta(0.003, 0.001)
    tier.note_poll(0.002)
    tier.counts.update(
        scan_lookups=5,
        scan_lookup_keys=40,
        store_jobs=3,
        store_blocks=5,
        store_launched=2,
        store_completed=1,
        store_cancelled=1,
        store_drained=1,
        load_jobs=2,
        load_blocks=4,
        load_completed=2,
        lookup_calls=6,
        lookup_deferred=1,
        lookup_first=4,
        hbm_hit_tokens=1024,
        tier_hit_tokens=2048,
        scan_steps=7,
    )
    manager = SimpleNamespace(
        host_evicted_keys=0,
        host_evicted_sub_hashes=0,
        store_lookups=9,
        store_lookup_keys=72,
    )
    tier.counts.update(store_launched_blocks=3)
    lines = []
    with (
        patch.object(rc.logger, "info", lambda fmt, *a: lines.append(fmt % a)),
        patch.object(rc, "all_ranks_kv_bytes_per_block", return_value=8_000_000),
        patch.object(rc, "per_rank_kv_bytes_per_block", return_value=(1_500_000,) * 4),
    ):
        tier.maybe_emit(manager, None)
        manager.store_lookups, manager.store_lookup_keys = 10, 80
        tier.emit(time.perf_counter(), manager, None)
    line, second = lines
    for part in (
        "store jobs=3 blocks=5 launched=2 completed=1 failed=0 cancelled=1 drained=1",
        "load jobs=2 blocks=4 completed=2 failed=0",
        "lookup calls=6 deferred=1 first=4 hbm_hit_tokens=1024 tier_hit_tokens=2048",
        "scan steps=7 blocks=0",
        "probes lookups=9 keys=72 scan_lookups=5 scan_keys=40",
        "drains n=1 wait_sum=4.000ms wait_max=4.000ms",
        "host build_meta calls=1 sum=3.000ms max=3.000ms base_sum=1.000ms",
        "poll calls=1 sum=2.000ms max=2.000ms",
        # Derived DMA bytes: blocks x bytes per block, all ranks and the
        # rank with the largest share.
        "dma store_blocks=3 store_all=24.0MB store_max_rank=4.5MB "
        "load_blocks=4 load_all=32.0MB load_max_rank=6.0MB",
    ):
        assert part in line, (part, line)
    # The next interval reports deltas and zeroed sums.
    for part in (
        "probes lookups=1 keys=8 scan_lookups=0 scan_keys=0",
        "drains n=0 wait_sum=0.000ms wait_max=0.000ms",
        "host build_meta calls=0 sum=0.000ms max=0.000ms base_sum=0.000ms",
    ):
        assert part in second, (part, second)
    assert not tier.counts


def test_emit_cost_per_line():
    """Host cost of one interval line, through the real logger (reported)."""
    manager = SimpleNamespace(
        host_evicted_keys=0, host_evicted_sub_hashes=0, store_lookups=0
    )
    tier = _counters()
    n = 2000
    for i in range(n):
        tier.counts.update(store_jobs=i, lookup_calls=i, scan_steps=1)
        tier.emit(time.perf_counter(), manager, None)
    per_line_us = tier.emit_s / tier.emits * 1e6
    print(f"tier counters: {per_line_us:.1f} us per interval line over {n} lines")
    assert per_line_us < 1000.0


def test_compile_key_ignores_the_counter_interval():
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
        with patch.dict(os.environ, {"TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S": "0"}):
            off = compute_tpu_compilation_hash(config)
        with patch.dict(os.environ, {"TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S": "1"}):
            on = compute_tpu_compilation_hash(config)
        # Control: a knob in the key changes it in this same harness, so the
        # equality above can fail (as tests/compilation/test_tpu_compiler.py).
        with patch.dict(os.environ, {"ONEHOT_MOE_PERMUTE_THRESHOLD": "0"}):
            control_a = compute_tpu_compilation_hash(config)
        with patch.dict(os.environ, {"ONEHOT_MOE_PERMUTE_THRESHOLD": "4096"}):
            control_b = compute_tpu_compilation_hash(config)
    assert off == on
    assert control_a != control_b


def test_per_rank_bytes_per_block_are_recorded(monkeypatch):
    from vllm_torchtpu.offload import raiden_store

    # Module-level records: restore them for the tests that follow.
    monkeypatch.setattr(raiden_store, "_all_ranks_kv_bytes_per_block", None)
    monkeypatch.setattr(raiden_store, "_per_rank_kv_bytes_per_block", ())

    def cfg(tensor_bytes, blocks):
        return SimpleNamespace(
            num_blocks=blocks, kv_cache_tensors=[SimpleNamespace(size=tensor_bytes)]
        )

    # Pipeline stages hold different layers: different shares per rank.
    total = raiden_store.record_all_ranks_kv_bytes_per_block(
        [cfg(1000 * 10, 10), cfg(1500 * 10, 10), cfg(0, 0)]
    )
    assert total == 2500
    assert raiden_store.per_rank_kv_bytes_per_block() == (1000, 1500, 0)
    assert raiden_store.all_ranks_kv_bytes_per_block() == 2500
