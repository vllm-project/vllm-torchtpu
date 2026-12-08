# SPDX-License-Identifier: Apache-2.0
import pytest
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
)

from vllm_torchtpu.core import ascending_block_alloc
from vllm_torchtpu.core.ascending_block_alloc import ascending_runs


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(BlockPool, "get_new_blocks", BlockPool.get_new_blocks)
    return lambda: BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)


def _ids(blocks):
    return [b.block_id for b in blocks]


def _free_request(pool, blocks):
    # SingleTypeKVCacheManager.free: tail first.
    pool.free_blocks(reversed(blocks))


def test_ascending_runs():
    assert ascending_runs([]) == 0
    assert ascending_runs([5]) == 1
    assert ascending_runs([1, 2, 3, 7, 8]) == 2
    assert ascending_runs([3, 2, 1]) == 3


def test_reused_blocks_come_back_descending_without_patch(pool, monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_ALLOC_ASCENDING", raising=False)
    ascending_block_alloc.patch_ascending_block_alloc()
    p = pool()
    first = p.get_new_blocks(15)
    assert _ids(first) == list(range(1, 16))
    _free_request(p, first)
    assert _ids(p.get_new_blocks(4)) == [15, 14, 13, 12]


def test_patch_sorts_new_blocks_and_keeps_the_eviction_set(pool, monkeypatch):
    monkeypatch.setenv("VLLM_TPU_KV_ALLOC_ASCENDING", "1")
    ascending_block_alloc.patch_ascending_block_alloc()
    ascending_block_alloc.patch_ascending_block_alloc()  # idempotent
    p = pool()
    first = p.get_new_blocks(15)
    _free_request(p, first)
    again = p.get_new_blocks(4)
    assert _ids(again) == [12, 13, 14, 15]
    assert ascending_runs(_ids(again)) == 1
    assert all(b.ref_cnt == 1 for b in again)
    assert p.get_num_free_blocks() == 11


def test_longest_runs_first_prefers_long_then_old_runs():
    blocks = [KVCacheBlock(i) for i in range(1, 41)]
    # Eviction order: one-block runs 1, 3, 5, 7 first, then 20..29, then 10..12.
    order = [blocks[i - 1] for i in (1, 3, 5, 7, *range(20, 30), 10, 11, 12)]
    got = _ids(ascending_block_alloc._longest_runs_first(order, 12))
    assert got == sorted(got)
    assert set(range(20, 30)) <= set(got)  # the longest run first
    assert {10, 11} <= set(got)  # then the next longest
    assert ascending_runs(got) == 2


def test_run_window_allocates_within_the_window(monkeypatch):
    monkeypatch.setattr(BlockPool, "get_new_blocks", BlockPool.get_new_blocks)
    monkeypatch.setenv("VLLM_TPU_KV_ALLOC_RUN_WINDOW", "1.5")
    ascending_block_alloc.patch_ascending_block_alloc()
    p = BlockPool(num_gpu_blocks=201, enable_caching=True, hash_block_size=16)
    n = ascending_block_alloc.RUN_MIN_BLOCKS
    queue = list(p.free_block_queue.iter_blocks_after(None))
    window = {b.block_id for b in queue[: int(1.5 * n) + 1]}
    got = p.get_new_blocks(n)
    assert len(got) == n and {b.block_id for b in got} <= window
    assert _ids(got) == sorted(_ids(got))
    assert all(b.ref_cnt == 1 for b in got)
    assert p.get_num_free_blocks() == 200 - n
    small = p.get_new_blocks(3)  # below RUN_MIN_BLOCKS: the oldest, sorted
    assert _ids(small) == sorted(_ids(small))


def test_run_window_evicts_cached_blocks_it_takes(monkeypatch):
    monkeypatch.setattr(BlockPool, "get_new_blocks", BlockPool.get_new_blocks)
    monkeypatch.setenv("VLLM_TPU_KV_ALLOC_RUN_WINDOW", "2")
    ascending_block_alloc.patch_ascending_block_alloc()
    p = BlockPool(num_gpu_blocks=129, enable_caching=True, hash_block_size=16)
    n = ascending_block_alloc.RUN_MIN_BLOCKS
    blocks = p.get_new_blocks(128)
    hashes = [BlockHash(k.to_bytes(2, "big")) for k in range(128)]
    for block, block_hash in zip(blocks, hashes):
        block.set_block_hash(make_block_hash_with_group_id(block_hash, 0))
        p.cached_block_hash_to_block.insert(block.block_hash, block)
    # Interleaved frees fragment the oldest blocks into one-block runs; a
    # 40-block run of cached blocks sits deeper in the queue, inside 2n.
    p.free_blocks([b for b in blocks[:48] if b.block_id % 2])
    p.free_blocks(blocks[48:88])
    p.free_blocks([b for b in blocks[:48] if not b.block_id % 2])
    p.free_blocks(blocks[88:])
    window = list(p.free_block_queue.iter_blocks_after(None))[: 2 * n]
    got = p.get_new_blocks(n)
    assert {b.block_id for b in got} <= {b.block_id for b in window}
    assert ascending_runs(_ids(got)) == 1  # all from the 40-block run
    for block in got:
        assert block.block_hash is None
        assert p.get_cached_block(hashes[block.block_id - 1], [0]) is None
    kept = blocks[0]  # an older one-block run the window passed over
    assert p.get_cached_block(hashes[0], [0]) == [kept]


@pytest.mark.parametrize("window", ["0.5", "nan", "inf"])
def test_bad_run_window_is_refused(monkeypatch, window):
    monkeypatch.setattr(BlockPool, "get_new_blocks", BlockPool.get_new_blocks)
    monkeypatch.setenv("VLLM_TPU_KV_ALLOC_RUN_WINDOW", window)
    with pytest.raises(ValueError, match="RUN_WINDOW"):
        ascending_block_alloc.patch_ascending_block_alloc()
