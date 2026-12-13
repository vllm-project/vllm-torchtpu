# SPDX-License-Identifier: Apache-2.0
"""TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR (fresh blocks as consecutive runs)
and the host-order load copy-run counter."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock

from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    _Entry,
    _key,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnector,
    _ascending_runs,
)
from vllm_torchtpu.offload import contiguous_alloc, raiden_store
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_store import _copy_runs


@pytest.mark.parametrize(
    "flag",
    [
        "TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR",
        "TPU_RAIDEN_CONTIGUOUS_ALLOC_SCAN_FACTOR",
    ],
)
def test_flag_is_off_by_default_and_compile_ignored(flag):
    assert getattr(envs, flag) == 1
    assert flag in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def _pool():
    return BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)


def _scatter(pool):
    """Free blocks 1..12 in a scattered order: odd ids first, then even."""
    blocks = pool.get_new_blocks(12)
    by_id = {b.block_id: b for b in blocks}
    pool.free_blocks([by_id[i] for i in (1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12)])


def test_contiguous_alloc_takes_runs_from_the_oldest_blocks():
    pool = _pool()
    _scatter(pool)
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    ids = sorted(b.block_id for b in pool.get_new_blocks(4))
    assert ids == list(range(ids[0], ids[0] + 4))


def test_patched_block_pool_leaves_unbound_pools_alone():
    contiguous_alloc.patch_block_pool()
    bound, unbound = _pool(), _pool()
    _scatter(bound)
    _scatter(unbound)
    expected = [
        b.block_id for b in list(unbound.free_block_queue.iter_blocks_after(None))[:4]
    ]
    contiguous_alloc.install(bound, scan_factor=3, max_scan=64)
    # Unbound: vLLM's own order (the free queue's head).
    assert [b.block_id for b in unbound.get_new_blocks(4)] == expected
    ids = sorted(b.block_id for b in bound.get_new_blocks(4))
    assert ids == list(range(ids[0], ids[0] + 4))


def test_install_keeps_the_first_binding_and_ignores_factor_one():
    pool = _pool()
    contiguous_alloc.install(pool, scan_factor=1, max_scan=64)
    assert not contiguous_alloc.is_installed(pool)
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    contiguous_alloc.install(pool, scan_factor=5, max_scan=8)
    assert contiguous_alloc._bound_pools[pool] == (3, 64)


def _queue(order, cached=()):
    """vLLM's free queue handing out `order` (oldest first); `cached` ids
    hold a prefix-cache hash."""
    blocks = [KVCacheBlock(bid) for bid in order]
    for block in blocks:
        if block.block_id in cached:
            # This vLLM keeps the hash behind a read-only property.
            block._block_hash = b"h"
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


def _bare_scheduler(lazy_window=None):
    s = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    if lazy_window is not None:
        s._lazy = SimpleNamespace(window_blocks=lazy_window, gpu_block_pool=None)
    return s


@pytest.mark.parametrize("factor, installed", [("1", False), ("3", True)])
def test_scheduler_installs_contiguous_alloc_only_when_asked(
    monkeypatch, factor, installed
):
    monkeypatch.setenv("TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR", factor)
    pool = _pool()
    _bare_scheduler().bind_gpu_block_pool(pool)
    assert contiguous_alloc.is_installed(pool) is installed
    if installed:
        assert contiguous_alloc._bound_pools[pool] == (
            3,
            contiguous_alloc.DEFAULT_MAX_SCAN,
        )


def test_lazy_scheduler_caps_the_scan_at_the_lazy_window(monkeypatch):
    monkeypatch.setenv("TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR", "3")
    pool = _pool()
    s = _bare_scheduler(lazy_window=8)
    s.bind_gpu_block_pool(pool)
    assert s._lazy.gpu_block_pool is pool
    assert contiguous_alloc._bound_pools[pool] == (3, 8)


def _bare_stage3_connector(is_kv_producer=False):
    c = TPUConnector.__new__(TPUConnector)
    c.use_raiden = True
    c._kv_transfer_config = SimpleNamespace(is_kv_producer=is_kv_producer)
    return c


@pytest.mark.parametrize(
    "transport, producer, factor, installed",
    [
        ("raiden", False, "3", True),
        ("raiden", False, "1", False),
        ("raiden", True, "3", False),
        ("zmq", False, "3", False),
    ],
)
def test_stage3_consumer_installs_contiguous_alloc_only_when_asked(
    monkeypatch, transport, producer, factor, installed
):
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", transport)
    monkeypatch.setenv("TPU_RAIDEN_CONTIGUOUS_ALLOC_SCAN_FACTOR", factor)
    pool = _pool()
    _bare_stage3_connector(is_kv_producer=producer).bind_gpu_block_pool(pool)
    assert contiguous_alloc.is_installed(pool) is installed
    if installed:
        assert contiguous_alloc._bound_pools[pool] == (
            3,
            contiguous_alloc.DEFAULT_MAX_SCAN,
        )


@pytest.mark.parametrize(
    "block_ids, runs",
    [([], 0), ([7], 1), ([3, 4, 5], 1), ([3, 4, 6, 7, 2], 3), ([5, 4, 3], 3)],
)
def test_ascending_runs(block_ids, runs):
    assert _ascending_runs(block_ids) == runs


@pytest.mark.parametrize(
    "host, dev, runs",
    [
        ([], [], 0),
        ([4, 5, 6], [10, 11, 12], 1),
        ([4, 5, 6], [10, 12, 13], 2),
        ([4, 6, 7], [10, 11, 12], 2),
        ([7, 6, 5], [12, 11, 10], 3),
    ],
)
def test_copy_runs_counts_breaks_on_either_side(host, dev, runs):
    assert _copy_runs(host, dev) == runs


def _seed_host(store, key, host_ids):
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


def test_host_order_load_logs_its_copy_runs(monkeypatch):
    monkeypatch.setattr(raiden_store, "_LOAD_RUNS_LOG_INTERVAL_S", 0.0)
    log = MagicMock()
    monkeypatch.setattr(raiden_store, "logger", log)
    store = FakeKVCacheStore()
    m = make_manager(store)
    m._host_order_dma = True
    key = _key(1)
    # Sub-blocks of one key on host 13, 12, 11, 10; device block 5 -> 20..23.
    _seed_host(store, key, [13, 12, 11, 10])
    spec = m.prepare_load([key], SimpleNamespace(req_id="r"))
    m.submit_load_job(1, [key], [5], "r", host_block_ids=spec.host_block_ids)
    lines = [c for c in log.info.call_args_list if "load copy runs" in c.args[0]]
    assert len(lines) == 1
    # loads, sub_blocks, runs (as issued), runs_submitted.
    assert lines[0].args[2:6] == (1, 4, 4, 4)
