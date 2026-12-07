# SPDX-License-Identifier: Apache-2.0
import pytest
from vllm.v1.core.block_pool import BlockPool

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
