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
"""Raiden host-store tuning keys (`HostStoreTuning`): parsing, host-order
DMA and consecutive-run block allocation."""

import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request

from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _key,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.offload import contiguous_alloc
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_store import (
    HostStoreTuning,
    RaidenLoadStoreSpec,
    _dma_order,
)


def test_defaults_are_off():
    tuning = HostStoreTuning.from_extra_config({})
    assert tuning == HostStoreTuning()
    assert tuning.host_order_dma is False
    assert tuning.contiguous_alloc_scan_factor <= 1
    assert tuning.non_default() == {}


def test_parse_like_env_vars():
    tuning = HostStoreTuning.from_extra_config(
        {"host_order_dma": "1", "contiguous_alloc_scan_factor": "3"}
    )
    assert tuning.host_order_dma is True
    assert tuning.contiguous_alloc_scan_factor == 3
    tuning = HostStoreTuning.from_extra_config(
        {"host_order_dma": True, "contiguous_alloc_scan_factor": 3}
    )
    assert tuning.host_order_dma is True
    assert tuning.contiguous_alloc_scan_factor == 3
    assert HostStoreTuning.from_extra_config({"host_order_dma": ""}) == (
        HostStoreTuning()
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"host_order_dma": "maybe"},
        {"contiguous_alloc_scan_factor": "three"},
        {"contiguous_alloc_scan_factor": True},
        {"contiguous_alloc_scan_factor": 2.5},
        {"contiguous_alloc_scan_factor": "+3"},
    ],
)
def test_bad_values_raise(extra):
    with pytest.raises(ValueError, match="kv_connector_extra_config"):
        HostStoreTuning.from_extra_config(extra)


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"contiguous_alloc_scan_factor": "-3"}, "contiguous_alloc_scan_factor"),
    ],
)
def test_values_that_cannot_take_effect_raise(extra, match):
    with pytest.raises(ValueError, match=match):
        HostStoreTuning.from_extra_config(extra)


def test_dma_order_returns_host_ids_sorted():
    hashes, dev, host = _dma_order([b"a", b"b", b"c"], [7, 8, 9], [5, 3, 4])
    assert hashes == [b"b", b"c", b"a"] and dev == [8, 9, 7] and host == [3, 4, 5]


def _seed_host(store, key, host_ids):
    from tests.offload.test_raiden_store_offload import FakeBlockStatus, _Entry

    for sub_hash in sub_hashes(key):
        store.entries[sub_hash] = _Entry(status=FakeBlockStatus.HOST)
    host_of = dict(zip(sub_hashes(key), host_ids))
    lookup = store.lookup

    def lookup_with_host_ids(*args, **kwargs):
        out = lookup(*args, **kwargs)
        for sub_hash, block in out:
            if sub_hash in host_of:
                block.host_block_id = host_of[sub_hash]
        return out

    store.lookup = lookup_with_host_ids


@pytest.mark.parametrize("on", [False, True])
def test_prepare_load_reports_host_blocks_only_when_on(on):
    store = FakeKVCacheStore()
    m = make_manager(store, host_order_dma=on)
    key = _key(1)
    _seed_host(store, key, [13, 12, 11, 10])
    spec = m.prepare_load([key], SimpleNamespace(req_id="r"))
    assert spec.pinned
    assert spec.host_block_ids == ([13, 12, 11, 10] if on else None)


def test_local_load_runs_in_host_block_order():
    store = FakeKVCacheStore()
    m = make_manager(store, host_order_dma=True)
    key = _key(1)
    _seed_host(store, key, [13, 12, 11, 10])
    spec = m.prepare_load([key], SimpleNamespace(req_id="r"))
    m.submit_load_job(1, [key], [5], "r", host_block_ids=spec.host_block_ids)
    (load,) = [c for c in store.calls if c.name == "load"]
    assert load.args[0] == sub_hashes(key)[::-1]
    assert load.args[1] == [23, 22, 21, 20]


@pytest.mark.parametrize("on", [False, True])
def test_store_runs_in_device_block_order_only_when_on(on):
    store = FakeKVCacheStore()
    m = make_manager(store, host_order_dma=on)
    keys = [_key(1), _key(2)]
    m.prepare_store(keys, SimpleNamespace(req_id="r"))
    m.submit_store_job(1, keys, [6, 2])
    (insert,) = [c for c in store.calls if c.name == "insert"]
    # Each key keeps its own device block: key 1 sits in block 6, key 2 in 2.
    first, second = (keys[1], keys[0]) if on else (keys[0], keys[1])
    assert insert.args[0] == sub_hashes(first) + sub_hashes(second)
    device = [s.device_block_id for s in insert.args[1]]
    by_key = {keys[0]: [24, 25, 26, 27], keys[1]: [8, 9, 10, 11]}
    assert device == by_key[first] + by_key[second]


def _bare_scheduler():
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        GroupOffloadConfig,
        SchedulerOffloadConfig,
    )

    s = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    s.config = SchedulerOffloadConfig(
        kv_group_configs=(
            GroupOffloadConfig(
                group_idx=0,
                tokens_per_block=16,
                tokens_per_chunk=16,
                hashes_per_chunk=1,
                kv_event_group_spec=MagicMock(),
                sliding_window_size_in_chunks=None,
                kv_cache_spec=MagicMock(),
                manager_cls=MagicMock(),
            ),
        ),
        blocks_per_chunk=1,
        tokens_per_hash=16,
        num_workers=1,
        offload_prompt_only=False,
        supports_partial_tail=False,
    )
    return s


def test_align_load_blocks_to_host_order():
    s = _bare_scheduler()
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    fresh = pool.get_new_blocks(3)  # ids 1, 2, 3
    keys = [_key(i) for i in range(3)]
    # Host blocks per key (factor 1): key 0 -> 30, key 1 -> 10, key 2 -> 20.
    src = RaidenLoadStoreSpec(keys, host_block_ids=[30, 10, 20])
    dst = SimpleNamespace(
        block_ids=np.array([b.block_id for b in fresh]), block_indices=[0]
    )
    s._req_status = {"r": SimpleNamespace(transfer_jobs={7})}
    s._current_batch_load_jobs = {7: SimpleNamespace(src_spec=src, dst_spec=dst)}
    group = list(fresh)
    s._align_load_blocks_to_host_order(
        SimpleNamespace(request_id="r"), SimpleNamespace(blocks=(group,))
    )
    # Lowest device block to the lowest host block.
    assert dst.block_ids.tolist() == [3, 1, 2]
    assert [b.block_id for b in group] == [3, 1, 2]


def test_align_permutes_the_kv_cache_managers_own_block_list():
    """The async-load path end to end: vLLM's `KVCacheManager.allocate_slots`
    allocates the load's blocks, the scheduler hands `get_blocks()` to the
    connector, and after alignment the manager's own block ids for the
    request match the blocks each key loads into (`dst_spec.block_ids`)."""
    init_none_hash(sha256)
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    manager = KVCacheManager(
        KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
        ),
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    request = Request(
        "r",
        list(range(3 * 16 + 1)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    # Three blocks loaded from the host, nothing computed on device yet.
    assert (
        manager.allocate_slots(
            request, 0, num_external_computed_tokens=3 * 16, delay_cache_blocks=True
        )
        is not None
    )
    (allocated,) = manager.get_block_ids("r")
    assert allocated == [1, 2, 3]
    s = _bare_scheduler()
    # Host blocks per key: key 0 -> 30, key 1 -> 10, key 2 -> 20.
    src = RaidenLoadStoreSpec([_key(i) for i in range(3)], host_block_ids=[30, 10, 20])
    dst = SimpleNamespace(block_ids=np.array(allocated), block_indices=[0])
    s._req_status = {"r": SimpleNamespace(transfer_jobs={7})}
    s._current_batch_load_jobs = {7: SimpleNamespace(src_spec=src, dst_spec=dst)}
    s._align_load_blocks_to_host_order(request, manager.get_blocks("r"))
    (aligned,) = manager.get_block_ids("r")
    assert aligned == dst.block_ids.tolist() == [3, 1, 2]


@pytest.mark.parametrize("on", [False, True])
def test_update_state_after_alloc_aligns_a_load_past_an_hbm_hit(on):
    """The real scheduler path: block 0 is an HBM prefix hit, blocks 1..3 load
    from the host (host blocks 30, 10 and 20 per key). With the key on,
    `update_state_after_alloc` hands the fresh blocks out in host order from
    `block_indices[0]` = 1; off, `prepare_load` reports no host blocks and the
    allocation order stays."""
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_offload.base import make_offload_key

    from tests.offload.test_raiden_store_offload import (
        _make_hashed_request,
        _make_real_scheduler,
        seed_host_entries,
    )

    store = FakeKVCacheStore()
    manager = make_manager(store, host_order_dma=on)
    sched = _make_real_scheduler(manager, block_size=16)
    req = _make_hashed_request("req", 4 * 16 + 1, 16)
    sched.on_new_request(req)
    for i in (1, 2, 3):
        seed_host_entries(store, make_offload_key(req.block_hashes[i], 0))
    ext, _ = sched.get_num_new_matched_tokens(req, 16)
    assert ext == 3 * 16
    prepare_load = manager.prepare_load

    def with_host_blocks(keys, req_context):
        # The fake store has no host blocks; give each key's sub-blocks the
        # host blocks a real store would report.
        spec = prepare_load(keys, req_context)
        assert (spec.host_block_ids is not None) == on
        if on:
            spec.host_block_ids = [
                h for host in (30, 10, 20) for h in range(4 * host, 4 * host + 4)
            ]
        return spec

    manager.prepare_load = with_host_blocks
    group = [KVCacheBlock(b) for b in (10, 11, 12, 13)]
    for b in group:
        b.ref_cnt = 1
    sched.update_state_after_alloc(req, KVCacheBlocks(blocks=(group,)), ext)
    (job,) = sched._current_batch_load_jobs.values()
    assert job.dst_spec.block_indices[0] == 1
    want = [13, 11, 12] if on else [11, 12, 13]
    assert job.dst_spec.block_ids.tolist() == want
    assert [b.block_id for b in group] == [10, *want]


def test_align_skips_and_logs_with_more_than_one_kv_group(monkeypatch):
    from unittest.mock import MagicMock

    from vllm_torchtpu.offload import raiden_connector

    s = _bare_scheduler()
    group = s.config.kv_group_configs[0]
    s.config = s.config._replace(kv_group_configs=(group, group))
    s._host_store = HostStoreTuning(host_order_dma=True)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    fresh = pool.get_new_blocks(3)
    src = RaidenLoadStoreSpec([_key(i) for i in range(3)], host_block_ids=[30, 10, 20])
    dst = SimpleNamespace(
        block_ids=np.array([b.block_id for b in fresh]), block_indices=[0]
    )
    s._req_status = {"r": SimpleNamespace(transfer_jobs={7})}
    s._current_batch_load_jobs = {7: SimpleNamespace(src_spec=src, dst_spec=dst)}
    log = MagicMock()
    monkeypatch.setattr(raiden_connector, "logger", log)
    s._align_load_blocks_to_host_order(
        SimpleNamespace(request_id="r"), SimpleNamespace(blocks=(list(fresh),) * 2)
    )
    assert dst.block_ids.tolist() == [1, 2, 3]
    log.info_once.assert_called_once()


def test_align_is_a_noop_without_host_blocks():
    s = _bare_scheduler()
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    fresh = pool.get_new_blocks(3)
    src = RaidenLoadStoreSpec([_key(i) for i in range(3)])
    dst = SimpleNamespace(
        block_ids=np.array([b.block_id for b in fresh]), block_indices=[0]
    )
    s._req_status = {"r": SimpleNamespace(transfer_jobs={7})}
    s._current_batch_load_jobs = {7: SimpleNamespace(src_spec=src, dst_spec=dst)}
    s._align_load_blocks_to_host_order(
        SimpleNamespace(request_id="r"), SimpleNamespace(blocks=(list(fresh),))
    )
    assert dst.block_ids.tolist() == [1, 2, 3]


@pytest.fixture
def restore_block_pool(monkeypatch):
    """`contiguous_alloc` patches vLLM's `BlockPool` class and records bound
    pools: undo both after the test, so no later test allocates through the
    wrapper or sees a stale patch marker."""
    monkeypatch.setattr(BlockPool, "get_new_blocks", BlockPool.get_new_blocks)
    monkeypatch.setattr(BlockPool, "_tpu_contiguous_alloc_patch", False, raising=False)
    monkeypatch.setattr(contiguous_alloc, "_bound_pools", weakref.WeakKeyDictionary())


def _scatter(pool):
    """Free blocks 1..12 in a scattered order: odd ids first, then even."""
    blocks = pool.get_new_blocks(12)
    by_id = {b.block_id: b for b in blocks}
    pool.free_blocks([by_id[i] for i in (1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12)])


def test_contiguous_alloc_takes_runs_from_the_oldest_blocks(restore_block_pool):
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    _scatter(pool)
    # Free queue: 1 3 5 7 9 11 2 4 ...; the oldest 12 hold the run 1..12.
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    assert [b.block_id for b in pool.get_new_blocks(4)] == [1, 2, 3, 4]


def test_patched_block_pool_leaves_unbound_pools_alone(restore_block_pool):
    contiguous_alloc.patch_block_pool()
    bound = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    unbound = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    _scatter(bound)
    _scatter(unbound)
    contiguous_alloc.install(bound, scan_factor=3, max_scan=64)
    # Unbound: vLLM's own order (freed blocks without a hash come first).
    assert [b.block_id for b in unbound.get_new_blocks(4)] == [1, 3, 5, 7]
    assert [b.block_id for b in bound.get_new_blocks(4)] == [1, 2, 3, 4]


def test_install_keeps_the_first_binding(restore_block_pool):
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    contiguous_alloc.install(pool, scan_factor=5, max_scan=8)
    assert contiguous_alloc._bound_pools[pool] == (3, 64)


def _queue(order, cached=()):
    """vLLM's free queue handing out `order` (oldest first); `cached` ids
    hold a prefix-cache hash."""
    blocks = [KVCacheBlock(bid) for bid in order]
    for block in blocks:
        if block.block_id in cached:
            block.block_hash = b"h"
    return FreeKVCacheBlockQueue(blocks)


def test_oldest_runs_never_looks_past_the_scan_window():
    # The run 20..23 sits just past the 4-block window: not chosen.
    got = contiguous_alloc.oldest_runs(_queue([1, 3, 5, 7, 20, 21, 22, 23]), 2, 4)
    assert [b.block_id for b in got] == [1, 3]


def test_oldest_runs_evicts_no_more_cached_blocks_than_the_oldest_n():
    # The oldest two hold one cached block (3). The longest run 3..5 is all
    # cached: it may take one cached block, the rest comes from other runs.
    got = contiguous_alloc.oldest_runs(
        _queue([10, 3, 4, 20, 5], cached={3, 4, 5}), 2, 5
    )
    assert [b.block_id for b in got] == [3, 10]
    assert sum(b.block_hash is not None for b in got) == 1


def test_oldest_runs_takes_the_longest_run_first_and_returns_id_order():
    # Runs [1] [5] [20, 21]: the longest goes first, then the lowest id.
    got = contiguous_alloc.oldest_runs(_queue([1, 20, 21, 5]), 3, 4)
    assert [b.block_id for b in got] == [1, 20, 21]
    got = contiguous_alloc.oldest_runs(_queue([9, 30, 31, 32, 1, 2]), 3, 6)
    assert [b.block_id for b in got] == [30, 31, 32]


def test_oldest_runs_leaves_the_pool_order_when_the_scan_has_no_choice():
    assert contiguous_alloc.oldest_runs(_queue([1, 2]), 2, 4) is None
    assert contiguous_alloc.oldest_runs(_queue([5, 1, 3]), 3, 3) is None


def test_oldest_runs_skips_cached_blocks_over_the_budget():
    # No cached block among the oldest two: the run 1..4 skips cached 1..3
    # and takes 4, then the next run gives 7.
    got = contiguous_alloc.oldest_runs(_queue([7, 4, 1, 2, 3], cached={1, 2, 3}), 2, 5)
    assert [b.block_id for b in got] == [4, 7]
    assert all(b.block_hash is None for b in got)


def test_oldest_runs_keeps_the_uncached_tail_of_a_run():
    # The run 1..4 starts with cached 1 and the budget is 0: 1 is skipped and
    # 2..4 are still taken, not the scattered 10, 20, 30.
    got = contiguous_alloc.oldest_runs(
        _queue([10, 20, 30, 1, 2, 3, 4], cached={1}), 3, 7
    )
    assert [b.block_id for b in got] == [2, 3, 4]
    # A cached block inside a run splits it the same way.
    got = contiguous_alloc.oldest_runs(
        _queue([10, 20, 30, 40, 1, 2, 3, 4, 5], cached={3}), 4, 9
    )
    assert [b.block_id for b in got] == [1, 2, 4, 5]


@pytest.mark.parametrize("factor", [None, 1, 3])
def test_scheduler_installs_contiguous_alloc_only_when_asked(
    factor, restore_block_pool
):
    s = _bare_scheduler()
    extra = {} if factor is None else {"contiguous_alloc_scan_factor": factor}
    s._host_store = HostStoreTuning.from_extra_config(extra)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    assert contiguous_alloc.is_installed(pool) == (factor == 3)
    if factor == 3:
        # No write-back: the default window bounds the scan.
        assert contiguous_alloc._bound_pools[pool] == (3, 1024)


def test_scheduler_bounds_the_scan_by_the_write_back_window(restore_block_pool):
    from vllm_torchtpu.offload.raiden_write_back import WriteBackPolicy

    s = _bare_scheduler()
    s._host_store = HostStoreTuning(contiguous_alloc_scan_factor=3)
    s._write_back = SimpleNamespace(
        policy=WriteBackPolicy(window_blocks=64), bind_block_pool=lambda pool: None
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    assert contiguous_alloc._bound_pools[pool] == (3, 64)


# Every host-store key set, as the MiniMax M3 config hook sets them at 32
# concurrent clients.
_SERVED = {
    "host_order_dma": True,
    "contiguous_alloc_scan_factor": 3,
}


def test_spec_parses_the_keys_and_hands_them_to_the_manager():
    from unittest.mock import MagicMock, patch

    from vllm_torchtpu.offload import raiden_store as rs

    vllm_config = MagicMock()
    vllm_config.model_config.is_hybrid = False
    vllm_config.additional_config = {}
    kv_cache_config = MagicMock()
    kv_cache_config.kv_cache_groups = []
    config = MagicMock()
    config.cache.blocks_per_chunk = 1
    config.parallel.dcp_size = 1
    config.parallel.pcp_size = 1
    config.parallel.world_size = 1
    config.parallel.pp_size = 1
    config.extra_config = {"cpu_bytes_to_use": 1 << 30, **_SERVED}
    config.worker_kv_bytes_per_block = 1 << 20
    config.groups = []
    with (
        patch.object(
            rs, "resolve_kernel_geometry", return_value=(16, (1, 1), None, 16)
        ),
        patch.object(rs, "resolve_block_major_contract", return_value=None),
        patch.object(rs, "derive_offload_namespace", return_value=b"ns"),
    ):
        spec = rs.TPURaidenStoreOffloadingSpec(config, vllm_config, kv_cache_config)
    assert spec.host_store == HostStoreTuning(**_SERVED)
    with patch.object(rs, "RaidenOffloadingManager") as manager_cls:
        spec.get_manager()
    kwargs = manager_cls.call_args.kwargs
    assert kwargs["host_order_dma"] is True


def test_staged_load_takes_rows_in_host_block_order():
    """With staging rows a load lands in rows, not in its device blocks: its
    keys go to the rows in host-block order and the rows in id order, so
    host runs land in consecutive rows; the unpack still moves each key to
    its own device block."""
    from vllm_torchtpu.offload import raiden_staging as rs

    store = FakeKVCacheStore()
    m = make_manager(
        store, host_order_dma=True, device_block_size_factor=1, num_blocks=64
    )
    keys = [_key(i) for i in range(4)]
    for key, host in zip(keys, [41, 40, 11, 10]):
        _seed_host(store, key, [host])
    spec = m.prepare_load(keys, SimpleNamespace(req_id="r"))
    assert spec.host_block_ids == [41, 40, 11, 10]
    staged = rs.StagedTransferScheduler(m, 8, 1, host_order=True)
    # Leave the free rows out of id order.
    taken = staged.rows.take(3)
    staged.rows.give([taken[2], taken[0], taken[1]])
    staged.add_load_job(
        1,
        keys,
        [30, 31, 32, 33],
        "r",
        pinned=spec.pinned,
        host_block_ids=spec.host_block_ids,
    )
    staged.step(rs.StagedStepOutput())
    (load,) = store.calls_named("load")
    by_host = [keys[3], keys[2], keys[1], keys[0]]
    assert load.args[0] == [sub_hashes(k)[0] for k in by_host]
    assert load.args[1] == [0, 1, 2, 3]
    store.complete_load(load.args[0])
    out = rs.StagedStepOutput()
    staged.step(out)
    ((_, (rows, blocks)),) = out.unpacks.items()
    assert (rows, blocks) == ([0, 1, 2, 3], [33, 32, 31, 30])


def test_staged_load_without_host_blocks_keeps_key_order():
    from vllm_torchtpu.offload import raiden_staging as rs

    store = FakeKVCacheStore()
    m = make_manager(store, device_block_size_factor=1, num_blocks=64)
    keys = [_key(i) for i in range(3)]
    for key, host in zip(keys, [12, 11, 10]):
        _seed_host(store, key, [host])
    spec = m.prepare_load(keys, SimpleNamespace(req_id="r"))
    assert spec.host_block_ids is None
    staged = rs.StagedTransferScheduler(m, 8, 1)
    staged.add_load_job(1, keys, [30, 31, 32], "r", host_block_ids=None)
    staged.step(rs.StagedStepOutput())
    (load,) = store.calls_named("load")
    assert load.args[0] == [sub_hashes(k)[0] for k in keys]
