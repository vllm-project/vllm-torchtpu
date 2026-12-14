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
from vllm_torchtpu.offload import contiguous_alloc, raiden_store
from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
from vllm_torchtpu.offload.raiden_store import _copy_runs


def test_flag_is_off_by_default_and_compile_ignored():
    assert envs.TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR == 1
    assert (
        "TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR"
        in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )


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


# ---------------------------------------------------------------------------
# VLLM_TPU_KV_ALLOC_ASCENDING: unbound pools hand out their blocks by id.
# ---------------------------------------------------------------------------


def test_ascending_flag_is_off_by_default_and_compile_ignored():
    assert envs.VLLM_TPU_KV_ALLOC_ASCENDING is False
    assert "VLLM_TPU_KV_ALLOC_ASCENDING" in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def _reversed_free(pool):
    """Free blocks 1..8 tail first, as vLLM frees a request: the queue's head
    then holds them in descending id order."""
    blocks = pool.get_new_blocks(8)
    pool.free_blocks(list(reversed(blocks)))


@pytest.mark.parametrize("ascending", [False, True])
def test_ascending_sorts_an_unbound_pool_without_changing_which_blocks(
    monkeypatch, ascending
):
    contiguous_alloc.patch_block_pool()
    monkeypatch.setattr(contiguous_alloc, "_ascending", ascending)
    pool = _pool()
    _reversed_free(pool)
    oldest = [
        b.block_id for b in list(pool.free_block_queue.iter_blocks_after(None))[:5]
    ]
    got = [b.block_id for b in pool.get_new_blocks(5)]
    assert sorted(got) == sorted(oldest)
    assert got == (sorted(oldest) if ascending else oldest)


def test_ascending_leaves_a_bound_pool_to_oldest_runs(monkeypatch):
    contiguous_alloc.patch_block_pool()
    monkeypatch.setattr(contiguous_alloc, "_ascending", True)
    pool = _pool()
    _scatter(pool)
    contiguous_alloc.install(pool, scan_factor=3, max_scan=64)
    ids = [b.block_id for b in pool.get_new_blocks(4)]
    assert ids == list(range(ids[0], ids[0] + 4))


@pytest.mark.parametrize(
    ("ids", "runs"),
    [([], 0), ([7], 1), ([3, 4, 5], 1), ([5, 4, 3], 3), ([1, 2, 9, 10, 4], 3)],
)
def test_ascending_runs_counts_maximal_ascending_runs(ids, runs):
    assert contiguous_alloc.ascending_runs(ids) == runs


# ---------------------------------------------------------------------------
# VLLM_TPU_KV_ALLOC_RUN_WINDOW: big requests on unbound pools take runs.
# ---------------------------------------------------------------------------


def test_run_window_is_off_by_default_and_compile_ignored():
    assert envs.VLLM_TPU_KV_ALLOC_RUN_WINDOW == 0.0
    assert "VLLM_TPU_KV_ALLOC_RUN_WINDOW" in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def _big_pool():
    return BlockPool(num_gpu_blocks=256, enable_caching=True, hash_block_size=16)


def _interleave(pool, n):
    """Free blocks 1..n odd ids first, then even. Empty blocks go back to the
    head of the free queue, so the oldest n/2 are the odd ids: one-block runs."""
    blocks = pool.get_new_blocks(n)
    by_id = {b.block_id: b for b in blocks}
    odd = [by_id[i] for i in range(1, n + 1, 2)]
    even = [by_id[i] for i in range(2, n + 1, 2)]
    pool.free_blocks(odd + even)


@pytest.mark.parametrize("window", [0.0, 2.0])
def test_run_window_takes_runs_for_big_requests(monkeypatch, window):
    contiguous_alloc.patch_block_pool()
    monkeypatch.setattr(contiguous_alloc, "_run_window", window)
    monkeypatch.setattr(contiguous_alloc, "_ascending", bool(window))
    pool = _big_pool()
    n = contiguous_alloc.RUN_MIN_BLOCKS
    _interleave(pool, 2 * n)
    ids = [b.block_id for b in pool.get_new_blocks(n)]
    runs = contiguous_alloc.ascending_runs(ids)
    if window:
        # The 2n oldest hold every id 1..2n: one run.
        assert ids == sorted(ids)
        assert runs == 1
    else:
        assert runs == n  # the oldest n are all odd: one-block runs


def test_run_window_leaves_small_requests_to_the_oldest_blocks(monkeypatch):
    contiguous_alloc.patch_block_pool()
    monkeypatch.setattr(contiguous_alloc, "_run_window", 2.0)
    monkeypatch.setattr(contiguous_alloc, "_ascending", True)
    pool = _big_pool()
    _interleave(pool, 2 * contiguous_alloc.RUN_MIN_BLOCKS)
    n = contiguous_alloc.RUN_MIN_BLOCKS - 1
    oldest = [
        b.block_id for b in list(pool.free_block_queue.iter_blocks_after(None))[:n]
    ]
    got = [b.block_id for b in pool.get_new_blocks(n)]
    assert got == sorted(oldest)


@pytest.mark.parametrize("bad", ["0.5", "nan", "-1"])
def test_run_window_rejects_values_below_one(monkeypatch, bad):
    monkeypatch.setenv("VLLM_TPU_KV_ALLOC_RUN_WINDOW", bad)
    monkeypatch.delattr(BlockPool, "_tpu_contiguous_alloc_patch", raising=False)
    with pytest.raises(ValueError, match="RUN_WINDOW"):
        contiguous_alloc.patch_block_pool()
