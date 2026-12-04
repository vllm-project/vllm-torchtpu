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


def test_non_default_names_the_keys_the_startup_log_reports():
    tuning = HostStoreTuning.from_extra_config(
        {"host_order_dma": True, "lru_refresh": 2, "max_inflight_store_mib": 0}
    )
    assert tuning.non_default() == {"host_order_dma": True, "lru_refresh": 2}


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
        {"max_inflight_load_mib": "1.0"},
    ],
)
def test_bad_values_raise(extra):
    with pytest.raises(ValueError, match="kv_connector_extra_config"):
        HostStoreTuning.from_extra_config(extra)


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"max_inflight_store_mib": -1}, "max_inflight_store_mib must be >= 0"),
        ({"contiguous_alloc_scan_factor": "-3"}, "contiguous_alloc_scan_factor"),
        ({"lru_refresh": 3}, "lru_refresh must be 0, 1 or 2"),
        ({"staged_rescue_split": True}, "staged_rescue_split needs staged_rescue"),
        ({"max_inflight_load_runs": 12}, "max_inflight_load_runs needs"),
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
    first = keys[1] if on else keys[0]
    assert insert.args[0][:4] == sub_hashes(first)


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


def _scatter(pool):
    """Free blocks 1..12 in a scattered order: odd ids first, then even."""
    blocks = pool.get_new_blocks(12)
    by_id = {b.block_id: b for b in blocks}
    pool.free_blocks([by_id[i] for i in (1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12)])


def test_contiguous_alloc_takes_runs_from_the_oldest_blocks():
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    _scatter(pool)
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    got = [b.block_id for b in pool.get_new_blocks(4)]
    ids = sorted(got)
    assert ids == list(range(ids[0], ids[0] + 4))


def test_patched_block_pool_leaves_unbound_pools_alone():
    contiguous_alloc.patch_block_pool()
    bound = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    unbound = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    _scatter(bound)
    _scatter(unbound)
    contiguous_alloc.install(bound, scan_factor=3, max_scan=64)
    # Unbound: vLLM's own order (freed blocks without a hash come first).
    assert [b.block_id for b in unbound.get_new_blocks(4)] == [1, 3, 5, 7]
    ids = sorted(b.block_id for b in bound.get_new_blocks(4))
    assert ids == list(range(ids[0], ids[0] + 4))


def test_install_keeps_the_first_binding():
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


@pytest.mark.parametrize("factor", [None, 1, 3])
def test_scheduler_installs_contiguous_alloc_only_when_asked(factor):
    s = _bare_scheduler()
    extra = {} if factor is None else {"contiguous_alloc_scan_factor": factor}
    s._host_store = HostStoreTuning.from_extra_config(extra)
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    s.bind_gpu_block_pool(pool)
    assert contiguous_alloc.is_installed(pool) == (factor == 3)


# Every host-store key set, as the MiniMax M3 config hook sets them at 32
# concurrent clients.
_SERVED = {
    "host_order_dma": True,
    "contiguous_alloc_scan_factor": 3,
    "max_inflight_load_mib": 128,
    "max_inflight_store_mib": 16,
    "max_inflight_load_runs": 12,
    "lru_refresh": 2,
    "touch_on_finish": True,
    "flush_real_reuse": True,
    "staged_rescue": True,
    "staged_rescue_split": True,
}


def test_spec_parses_the_keys_and_hands_them_to_the_manager():
    from unittest.mock import MagicMock, patch

    from vllm_torchtpu.offload import raiden_store as rs

    vllm_config = MagicMock()
    vllm_config.model_config.is_hybrid = False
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
    sub_block = spec._sub_block_bytes
    assert kwargs["host_order_dma"] is True
    assert kwargs["lru_refresh_on_store"] is True
    assert kwargs["max_inflight_load_sub_blocks"] == (128 << 20) // sub_block
    assert kwargs["max_inflight_store_sub_blocks"] == (16 << 20) // sub_block
    assert kwargs["max_inflight_load_runs"] == 12
