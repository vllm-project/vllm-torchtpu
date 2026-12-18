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
"""Victim host-tier policy (VLLM_TPU_OFFLOAD_TIER_POLICY=victim): the BlockPool hooks,
the young-block guard, and the manager's store admission."""

from types import SimpleNamespace as NS

import pytest

from vllm_torchtpu.offload import victim

BS = 16  # tokens per block in the BlockPool tests


@pytest.fixture(autouse=True)
def _no_tap_leaks(monkeypatch):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue

    from vllm_torchtpu.offload import raiden_connector

    for name in ("get_new_blocks", "_maybe_evict_cached_block", "get_num_free_blocks"):
        monkeypatch.setattr(BlockPool, name, getattr(BlockPool, name))
    for marker in ("_tpu_victim_patch", "_tpu_vasync_patch"):
        monkeypatch.setattr(
            BlockPool, marker, BlockPool.__dict__.get(marker, False), raising=False
        )
    for name in ("append", "append_n", "prepend_n"):
        monkeypatch.setattr(
            FreeKVCacheBlockQueue, name, getattr(FreeKVCacheBlockQueue, name)
        )
    monkeypatch.setattr(
        FreeKVCacheBlockQueue,
        "_tpu_victim_stamp",
        FreeKVCacheBlockQueue.__dict__.get("_tpu_victim_stamp", False),
        raising=False,
    )

    victim.deactivate()
    if raiden_connector._VASYNC is not None:
        raiden_connector._VASYNC.deactivate()
    yield
    if raiden_connector._VASYNC is not None:
        raiden_connector._VASYNC.deactivate()
    victim.deactivate()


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


def _pool(n=8):
    from vllm.v1.core.block_pool import BlockPool

    victim.patch_block_pool_victims()
    return BlockPool(num_gpu_blocks=n, enable_caching=True, hash_block_size=BS)


def _cached(pool, req, n_blocks, group=0):
    """Allocate n_blocks, cache them under req's hashes (group), return them (ref 1)."""
    blocks = pool.get_new_blocks(n_blocks)
    pool.cache_full_blocks(req, blocks, 0, n_blocks, BS, group)
    return blocks


def _hash(req, i, group=0):
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    return make_block_hash_with_group_id(req.block_hashes[i], group)


# -- BlockPool hooks -------------------------------------------------------------------


def test_eviction_for_reuse_records_each_victim_with_its_hash_and_free_step():
    pool, tap = _pool(), victim.VictimTap()
    victim.activate(tap)
    req = _request("r", 3 * BS)
    blocks = _cached(pool, req, 3)
    assert tap.pending == []  # caching and fresh allocation evict nothing
    tap.step = 4
    pool.free_blocks(blocks)
    assert {b.block_id: tap.freed_at[b.block_id] for b in blocks} == {
        b.block_id: 4 for b in blocks
    }
    tap.step = 9
    pool.get_new_blocks(
        pool.get_num_free_blocks()
    )  # takes every free block: the 3 cached ones are evicted
    got = {(v.block_id, v.block_hash, v.freed_step) for v in tap.take()}
    assert got == {(b.block_id, _hash(req, i), 4) for i, b in enumerate(blocks)}
    assert tap.take() == []
    # Eviction consumes the free stamp so a later eviction without a fresh free
    # cannot inherit the stale step and bypass the young-block guard.
    assert all(b.block_id not in tap.freed_at for b in blocks)


def test_evictions_outside_an_allocation_are_not_victims():
    """Superseded-checkpoint eviction and failed-load invalidation clear hashes outside
    get_new_blocks; such blocks must never be stored (their bytes are stale or
    deliberately dropped)."""
    pool, tap = _pool(), victim.VictimTap()
    victim.activate(tap)
    req = _request("r", 3 * BS)
    superseded, failed, plain = _cached(pool, req, 3)
    # Direct eviction outside get_new_blocks (e.g. superseded checkpoint or failed
    # load).
    pool.evict_blocks({superseded.block_id})
    pool.free_blocks([superseded])
    assert superseded.block_hash is None and superseded.ref_cnt == 0
    pool.evict_blocks({failed.block_id})
    assert failed.block_hash is None
    assert tap.take() == []
    pool.free_blocks([failed, plain])
    tap.step = 50
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert [v.block_id for v in tap.take()] == [
        plain.block_id
    ]  # only the still-cached block


def test_hooks_are_inert_without_a_tap():
    pool = _pool()
    req = _request("r", 2 * BS)
    blocks = _cached(pool, req, 2)
    pool.free_blocks(blocks)
    tap = victim.VictimTap()  # not active
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert tap.pending == [] and tap.freed_at == {}


def test_unpin_blocks_stamps_the_free_step():
    """The PD producer releases held blocks with unpin_blocks (reaching ref 0)."""
    from vllm.v1.core.block_pool import BlockPool

    if "unpin_blocks" not in BlockPool.__dict__:
        pytest.skip("this vLLM has no unpin_blocks")
    pool, tap = _pool(), victim.VictimTap()
    victim.activate(tap)
    req = _request("r", 2 * BS)
    blocks = _cached(pool, req, 2)
    tap.step = 7
    pool.unpin_blocks(blocks, on_reuse=lambda b: None)
    assert all(tap.freed_at[b.block_id] == 7 for b in blocks)


# -- young-block guard and selection ---------------------------------------------------


def test_young_unstamped_foreign_group_and_duplicate_victims_are_not_stored():
    from vllm.v1.kv_offload.base import make_offload_key

    req = _request("r", 6 * BS)
    step, age = 20, 10
    vs = [
        victim.Victim(
            1, _hash(req, 0), freed_step=step - age
        ),  # exactly old enough: kept
        victim.Victim(
            2, _hash(req, 1), freed_step=step - age + 1
        ),  # one step too young
        victim.Victim(
            3, _hash(req, 2), freed_step=None
        ),  # unstamped: never stored blind
        victim.Victim(
            4, _hash(req, 3, group=5), freed_step=0
        ),  # group 5 is not offloaded
        victim.Victim(5, _hash(req, 4), freed_step=0, extra_hashes=2),
        victim.Victim(6, _hash(req, 4), freed_step=0),  # same key again
    ]
    keep, counts = victim.select_victims(vs, step, age, offload_groups={0})
    assert keep == [
        (make_offload_key(req.block_hashes[0], 0), 1),
        (make_offload_key(req.block_hashes[4], 0), 5),
    ]
    assert counts == {
        "victim_seen": 6,
        "victim_young": 1,
        "victim_unstamped": 1,
        "victim_not_offloaded": 1,
        "victim_duplicate": 1,
        "victim_extra_hashes": 2,
    }


def test_policy_env(monkeypatch):
    monkeypatch.delenv(victim.POLICY_ENV, raising=False)
    assert victim.host_tier_policy() == "write_through"
    monkeypatch.setenv(victim.POLICY_ENV, "victim")
    assert victim.host_tier_policy() == "victim"
    monkeypatch.setenv(victim.POLICY_ENV, "VICTIM")
    assert victim.host_tier_policy() == "victim"
    monkeypatch.setenv(victim.POLICY_ENV, "exclusive")
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_TIER_POLICY"):
        victim.host_tier_policy()


# -- manager admission -----------------------------------------------------------------


def _manager():
    from tests.offload.test_raiden_store_offload import FakeKVCacheStore, make_manager

    store = FakeKVCacheStore()
    return make_manager(
        store, device_block_size_factor=1, num_blocks=8, world_size=1
    ), store


def test_victim_mode_stores_nothing_on_compute():
    from vllm.v1.kv_offload.base import OffloadKey

    manager, _ = _manager()
    k = OffloadKey(b"k" * 36)
    ctx = NS(req_id="req-0")
    out = manager.prepare_store([k], ctx)
    assert out.keys_to_store == [k]
    manager.on_store_job_cancelled([k])
    manager.set_victim_mode(True)
    out = manager.prepare_store([k], ctx)
    assert out.keys_to_store == [] and k not in manager._inflight_store_keys


def test_prepare_victim_store_skips_resident_and_in_flight_keys():
    from vllm.v1.kv_offload.base import OffloadKey

    from tests.offload.test_raiden_store_offload import seed_host_entries

    manager, store = _manager()
    manager.set_victim_mode(True)
    resident, fresh = OffloadKey(b"a" * 36), OffloadKey(b"b" * 36)
    seed_host_entries(store, resident, device_block_size_factor=1)
    assert manager.prepare_victim_store([resident, fresh]) == [fresh]
    assert manager.prepare_victim_store([fresh]) == []  # already in flight


_SERVED_ORDER = r"""
import json
from vllm_torchtpu.offload import victim
from vllm.v1.core.block_pool import BlockPool
_orig_free = BlockPool.free_blocks
victim.patch_block_pool_victims()
def _late_replacement_free(self, ordered_blocks):
    # Simulate a later patch replacing BlockPool.free_blocks (e.g. LIFO free)
    # without chaining through any wrapper installed on free_blocks.
    return _orig_free(self, ordered_blocks)
BlockPool.free_blocks = _late_replacement_free
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request
init_none_hash(sha256)
req = Request(
    "r", prompt_token_ids=list(range(48)),
    sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
              block_hasher=get_request_block_hasher(16, sha256))
tap = victim.VictimTap(); victim.activate(tap)
pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
blocks = pool.get_new_blocks(3); pool.cache_full_blocks(req, blocks, 0, 3, 16, 0)
tap.step = 4; pool.free_blocks(blocks)
tap.step = 9; pool.get_new_blocks(pool.get_num_free_blocks())
res = sorted((v.block_id, v.freed_step) for v in tap.take())
print("VICTIM_SERVED " + json.dumps(res))
"""


def test_victims_are_stamped_when_the_lifo_patch_lands_after_the_hook():
    """Stamping must survive any later replacement of BlockPool.free_blocks after
    victim.patch_block_pool_victims() has already been installed."""
    import os
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-c", _SERVED_ORDER],
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    line = next(
        (s for s in r.stdout.splitlines() if s.startswith("VICTIM_SERVED ")), None
    )
    assert line is not None, r.stderr[-2000:]
    import json

    got = json.loads(line[len("VICTIM_SERVED ") :])
    assert len(got) == 3 and all(step == 4 for _, step in got), got


def test_store_victims_counts_stored_keys_by_group():
    """The telemetry line splits victim_store_keys by KV cache group, so checkpoint
    stores count apart from
    attention blocks."""
    from vllm.v1.kv_offload.base import get_offload_group_idx

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    req = _request("r", 4 * BS)
    resident = set()

    class _Manager:
        def prepare_victim_store(self, keys):
            return [k for k in keys if k not in resident]

        def submit_store_job(self, job_id, keys, block_ids):
            self.job = (job_id, list(keys), list(block_ids))

        def drain_jobs(self, job_ids):
            return [NS(job_id=j, success=True) for j in job_ids]

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = _Manager()
    sched._generate_job_id = lambda: 11
    sched._fence_pending = {}
    sched._victim_tap = tap = victim.VictimTap()
    sched._victim_min_age, sched._victim_groups = 2, {0, 1, 3}
    tap.step = 10
    groups = [0, 0, 1, 3, 3, 3]
    tap.pending = [
        victim.Victim(i + 1, _hash(req, i % 4, group=g), freed_step=0)
        for i, g in enumerate(groups)
    ]
    sched._store_victims()
    _, keys, _ = sched._raiden_manager.job
    stored = [get_offload_group_idx(k) for k in keys]
    tel = sched.telemetry
    assert tel["victim_store_keys"] == len(keys) == len(groups)
    assert (
        {k: v for k, v in tel.items() if k.startswith("victim_store_keys_g")}
        == {f"victim_store_keys_g{g}": stored.count(g) for g in set(stored)}
        == {
            "victim_store_keys_g0": 2,
            "victim_store_keys_g1": 1,
            "victim_store_keys_g3": 3,
        }
    )
    assert "victim_store_keys_g3=3" in sched.telemetry_line()

    # A second step adds to the per-group counters; keys already on the host are not
    # counted.
    resident.update(keys)
    tap.pending = [
        victim.Victim(9, _hash(req, 0, group=0), freed_step=0),
        victim.Victim(10, _hash(req, 3, group=1), freed_step=0),
    ]
    tap.step = 12
    sched._store_victims()
    assert tel["victim_store_keys_g1"] == 2 and tel["victim_store_keys_g0"] == 2
    assert tel["victim_store_keys"] == len(groups) + 1


# -- asynchronous victim evict-ahead (VLLM_TPU_OFFLOAD_VICTIM_ASYNC) -------------------


class _FakeAsyncManager:
    def __init__(self, *, resident=None, drain_succeeds=True):
        self.resident = set(resident or ())
        self.drain_succeeds = drain_succeeds
        self.submitted: list[tuple[int, list, list[int]]] = []
        self.ready: list[NS] = []
        self.drained: list[set[int]] = []

    def prepare_victim_store(self, keys):
        return [k for k in keys if k not in self.resident]

    def submit_store_job(self, job_id, keys, block_ids):
        self.submitted.append((job_id, list(keys), list(block_ids)))

    def poll_finished_jobs(self):
        out, self.ready = self.ready, []
        return out

    def drain_jobs(self, job_ids):
        self.drained.append(set(job_ids))
        if not self.drain_succeeds:
            return []
        return [NS(job_id=j, success=True) for j in job_ids]


def _make_vasync_sched(
    manager, *, reserve: int = 3, min_age: int = 2, groups=None, fatal: bool = False
):
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    next_id = [100]

    def gen_id():
        next_id[0] += 1
        return next_id[0]

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = manager
    sched._generate_job_id = gen_id
    sched._fence_pending = {}
    sched._victim = True
    sched._fatal_drain = fatal
    sched._victim_min_age = min_age
    sched._victim_groups = set(groups if groups is not None else {0})
    sched._victim_tap = victim.VictimTap()
    victim.activate(sched._victim_tap)
    sched._enable_victim_async(reserve)
    return sched


def test_victim_async_requires_victim_policy():
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    sched = object.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = _FakeAsyncManager()
    with pytest.raises(ValueError, match="VLLM_TPU_OFFLOAD_VICTIM_ASYNC"):
        sched._enable_victim_async(4)


def test_victim_async_top_up_parks_reclaims_and_routes_finished_jobs():
    from vllm_torchtpu.offload import raiden_connector

    pool = _pool(n=8)
    mgr = _FakeAsyncManager()
    sched = _make_vasync_sched(mgr, reserve=3, min_age=2)
    tap = sched._victim_tap

    req = _request("r-va", 6 * BS)
    blocks = _cached(pool, req, 6)
    tap.step = 1
    pool.free_blocks(blocks)
    # Trigger one eviction so the pool registers with _VictimAsync.
    tap.step = 5
    taken = pool.get_new_blocks(2)  # 1 fresh + 1 evicted cached block
    assert len(taken) == 2
    assert id(pool) in sched._vasync.pools

    # _store_victims drains this step's 1 evicted block, then top_up parks up to 3
    # eligible cached blocks from the free-queue head asynchronously.
    sched._store_victims()
    assert len(mgr.submitted) == 2  # sync victim store + async top_up store
    async_job_id, async_keys, async_bids = mgr.submitted[1]
    assert len(async_keys) == 3
    assert len(async_bids) == 3
    # Parked blocks are out of the free queue and prefix cache, yet still count
    # toward get_num_free_blocks().
    assert sched._vasync.parked_blocks(pool) == 3
    assert pool.free_block_queue.num_free_blocks == 2
    assert pool.get_num_free_blocks() == 5
    assert "victim_async_parked=3" in sched.telemetry_line()
    assert "victim_async_jobs=1" in sched.telemetry_line()
    assert "victim_async_reserve=3" in sched.telemetry_line()

    # Manager finishes both the async victim job and an unrelated load job:
    # _route releases the parked blocks hashless and forwards only the load job.
    other_job = NS(job_id=999, success=True)
    mgr.ready.extend([NS(job_id=async_job_id, success=True), other_job])
    forwarded = mgr.poll_finished_jobs()
    assert forwarded == [other_job]
    assert sched._vasync.parked_blocks(pool) == 0
    assert pool.free_block_queue.num_free_blocks == 5
    assert sched.telemetry["victim_async_done"] == 1
    assert sched.telemetry["victim_async_released_blocks"] == 3

    # Re-allocating 3 blocks now takes the clean hashless blocks with 0 new victims.
    tap.step = 10
    reused = pool.get_new_blocks(3)
    assert [b.block_id for b in reused] == async_bids
    assert tap.take() == []

    sched._vasync.deactivate()
    assert raiden_connector._VASYNC is None


def test_victim_async_skips_young_resident_watched_and_superseded_blocks():
    from vllm.v1.kv_offload.base import make_offload_key

    # 1 null block + 5 usable blocks so all 5 cached blocks sit at the queue head.
    pool = _pool(n=6)
    req = _request("r-skip", 5 * BS)
    k0 = make_offload_key(req.block_hashes[0], 0)
    k1 = make_offload_key(req.block_hashes[1], 0)
    mgr = _FakeAsyncManager(resident={k0})
    sched = _make_vasync_sched(mgr, reserve=5, min_age=3)
    tap = sched._victim_tap

    # Mark k1 as superseded via SupersededCheckpointTracker.
    tracker = victim.SupersededCheckpointTracker()
    tracker.record_resume("req-s", BS, [k1])
    tracker.on_request_finished("req-s", 2 * BS, completed_prompt=True)
    sched._superseded_tracker = tracker

    blocks = _cached(pool, req, 5)
    # Free first 4 at step 1 (old enough at step 5), last 1 at step 4 (too young).
    tap.step = 1
    pool.free_blocks(blocks[:4])
    tap.step = 4
    pool.free_blocks([blocks[4]])
    # Watch blocks[2] as if unpin_blocks has a reuse watcher on it.
    pool._reuse_watchers = {blocks[2].block_id: object()}
    sched._vasync.pools[id(pool)] = pool

    sched._vasync.top_up(step=5)
    # blocks[0] resident -> returned hashless, counted in victim_async_resident.
    # blocks[1] superseded -> returned hashless, counted in ck_skip_superseded.
    # blocks[2] watched -> left untouched.
    # blocks[3] eligible -> parked and submitted.
    # blocks[4] young -> left untouched.
    assert len(mgr.submitted) == 1
    _, stored_keys, stored_bids = mgr.submitted[0]
    assert stored_bids == [blocks[3].block_id]
    assert len(stored_keys) == 1
    assert sched.telemetry["victim_async_resident"] == 1
    assert sched.telemetry["ck_skip_superseded"] == 1
    assert blocks[2].block_hash is not None
    assert blocks[4].block_hash is not None
    assert blocks[0].block_hash is None
    assert blocks[1].block_hash is None


def test_victim_async_before_alloc_fallback_drain_and_timeout():
    # Case 1: synchronous fallback succeeds when free queue alone is short.
    pool = _pool(n=6)
    mgr = _FakeAsyncManager(drain_succeeds=True)
    sched = _make_vasync_sched(mgr, reserve=3, min_age=1, fatal=False)
    tap = sched._victim_tap
    req = _request("r-fb", 5 * BS)
    blocks = _cached(pool, req, 5)
    tap.step = 1
    pool.free_blocks(blocks)
    sched._vasync.pools[id(pool)] = pool

    tap.step = 5
    sched._vasync.top_up(step=5)
    assert sched._vasync.parked_blocks(pool) == 3
    assert pool.free_block_queue.num_free_blocks == 2

    # Requesting 4 blocks > 2 free triggers fallback drain of the parked job.
    got = pool.get_new_blocks(4)
    assert len(got) == 4
    assert sched._vasync.parked_blocks(pool) == 0
    assert sched.telemetry["victim_async_fallbacks"] == 1
    assert sched.telemetry["victim_async_fallback_jobs"] == 1
    sched._vasync.deactivate()
    victim.deactivate()

    # Case 2: non-fatal drain timeout abandons the job and drops late completion.
    pool2 = _pool(n=6)
    mgr2 = _FakeAsyncManager(drain_succeeds=False)
    sched2 = _make_vasync_sched(mgr2, reserve=3, min_age=1, fatal=False)
    blocks2 = _cached(pool2, req, 5)
    sched2._victim_tap.step = 1
    pool2.free_blocks(blocks2)
    sched2._vasync.pools[id(pool2)] = pool2
    sched2._victim_tap.step = 5
    sched2._vasync.top_up(step=5)
    (timed_out_id, _, _) = mgr2.submitted[0]

    got2 = pool2.get_new_blocks(4)
    assert len(got2) == 4
    assert timed_out_id in sched2._vasync.abandoned
    assert sched2.telemetry["victim_async_failed"] == 1
    # Late terminal record for the abandoned job is silently swallowed.
    mgr2.ready.append(NS(job_id=timed_out_id, success=False))
    assert mgr2.poll_finished_jobs() == []
    assert timed_out_id not in sched2._vasync.abandoned
    sched2._vasync.deactivate()
    victim.deactivate()

    # Case 3: fatal drain timeout raises RuntimeError and keeps blocks parked.
    pool3 = _pool(n=6)
    mgr3 = _FakeAsyncManager(drain_succeeds=False)
    sched3 = _make_vasync_sched(mgr3, reserve=3, min_age=1, fatal=True)
    blocks3 = _cached(pool3, req, 5)
    sched3._victim_tap.step = 1
    pool3.free_blocks(blocks3)
    sched3._vasync.pools[id(pool3)] = pool3
    sched3._victim_tap.step = 5
    sched3._vasync.top_up(step=5)
    with pytest.raises(RuntimeError, match="VLLM_TPU_OFFLOAD_VICTIM_ASYNC"):
        pool3.get_new_blocks(4)
    assert sched3._vasync.parked_blocks(pool3) == 3


def test_scheduler_init_rejects_incompatible_victim_combinations_and_wires_flags(
    monkeypatch,
):
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_scheduler_args,
        make_manager,
    )
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_POLICY", "victim")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_VICTIM_ASYNC", "0")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED", "0")

    # 1. victim + write_back rejected
    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(FakeKVCacheStore()), block_size=BS
    )
    spec.extra_config = {"store_policy": "write_back"}
    with pytest.raises(ValueError, match="write_back"):
        TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)

    # 2. victim + staged offload (staging_blocks > 0) rejected
    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(FakeKVCacheStore()), block_size=BS
    )
    spec.staging_blocks = 8
    with pytest.raises(ValueError, match="staging_blocks"):
        TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)

    # 3. Real __init__ wires victim, victim_async, and skip_superseded flags
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_VICTIM_ASYNC", "4")
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED", "1")
    spec, vllm_config, kv_cache_config = _make_scheduler_args(
        make_manager(FakeKVCacheStore()), block_size=BS
    )
    sched = TPURaidenOffloadingScheduler(spec, vllm_config, kv_cache_config)
    assert sched._victim is True
    assert sched._vasync is not None and sched._vasync.reserve == 4
    assert sched._superseded_tracker is not None


def test_host_resident_tokens_handles_windowed_mamba_and_eagle():
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_hashed_request,
        _make_real_scheduler,
        make_manager,
        make_offload_key,
        seed_host_entries,
    )

    store = FakeKVCacheStore()
    manager = make_manager(store)
    sched = _make_real_scheduler(manager, block_size=BS, hybrid=True)
    req = _make_hashed_request("hrt", 5 * BS + 1, block_size=BS)

    # Attention (group 0) has blocks 1..4; Mamba state (group 1, window=1) has
    # checkpoints at blocks 1 and 4 -> full 4*BS host hit past local (1*BS).
    for b in (1, 2, 3, 4):
        seed_host_entries(store, make_offload_key(req.block_hashes[b], 0))
    for b in (1, 4):
        seed_host_entries(store, make_offload_key(req.block_hashes[b], 1))

    assert sched.host_resident_tokens(req, num_local_tokens=BS) == 4 * BS

    # EAGLE group drops its trailing chunk: 4 resident chunks past local
    # (blocks 1..4) become 3 chunks -> end=4*BS; Mamba has no checkpoint at
    # block 3 or 2, so the boundary drops to block 1 -> 2*BS total (1*BS past
    # local).
    g0, g1 = sched.config.kv_group_configs
    eagle_g0 = NS(
        group_idx=g0.group_idx,
        tokens_per_chunk=g0.tokens_per_chunk,
        hashes_per_chunk=g0.hashes_per_chunk,
        sliding_window_size_in_chunks=g0.sliding_window_size_in_chunks,
        is_eagle_group=True,
    )
    sched.config = NS(kv_group_configs=(eagle_g0, g1))
    assert sched.host_resident_tokens(req, num_local_tokens=BS) == 1 * BS


def test_sync_victim_drain_timeout_suppresses_late_completion_from_meta(monkeypatch):
    """A synchronous victim store whose drain times out never enters upstream
    `_jobs`; its late completion must not leak into `finished_store_job_ids`."""
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        _make_real_scheduler,
        make_manager,
    )
    from vllm_torchtpu.offload.raiden_store import AdmissionOp, FinishedJob

    store = FakeKVCacheStore()
    manager = make_manager(store)
    sched = _make_real_scheduler(manager, block_size=BS)
    tap = victim.VictimTap()
    sched._victim = True
    sched._victim_tap = tap
    sched._victim_min_age = 0
    sched._victim_groups = {0}
    sched._abandoned_victim_store_ids = set()

    req = _request("sync_timeout", 2 * BS)
    h0 = _hash(req, 0)
    tap.pending.append(victim.Victim(block_id=7, block_hash=h0, freed_step=0))

    submitted: list[int] = []
    late_ready: list[FinishedJob] = []

    monkeypatch.setattr(manager, "prepare_victim_store", lambda keys: list(keys))
    monkeypatch.setattr(
        manager,
        "submit_store_job",
        lambda jid, keys, blocks: submitted.append(jid),
    )
    # Simulate synchronous drain timeout returning no completion for this job.
    monkeypatch.setattr(manager, "drain_jobs", lambda jids: [])
    monkeypatch.setattr(
        manager,
        "poll_finished_jobs",
        lambda: [late_ready.pop(0)] if late_ready else [],
    )

    sched._store_victims()
    assert len(submitted) == 1
    timed_out_id = submitted[0]
    assert timed_out_id in sched._abandoned_victim_store_ids

    # Late completion arrives on a subsequent poll; build_connector_meta must
    # swallow it rather than echo it back to upstream `update_connector_output`.
    from vllm.v1.core.sched.output import SchedulerOutput

    late_ready.append(
        FinishedJob(job_id=timed_out_id, op=AdmissionOp.STORE, success=True)
    )
    meta = sched.build_connector_meta(SchedulerOutput.make_empty())
    assert timed_out_id not in meta.finished_store_job_ids
    assert timed_out_id not in sched._abandoned_victim_store_ids
