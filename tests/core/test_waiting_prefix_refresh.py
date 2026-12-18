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
"""A waiting request's cached prefix moves to the tail of the free queue."""

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.core import waiting_prefix_refresh

pytestmark = pytest.mark.cpu_test

BLOCK = 16


@pytest.fixture(autouse=True)
def none_hash(monkeypatch):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    kv_cache_utils.init_none_hash(sha256)


def make_manager(num_blocks=64):
    spec = dict(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float32)
    groups = [
        KVCacheGroupSpec(["full"], FullAttentionSpec(**spec)),
        KVCacheGroupSpec(["swa"], SlidingWindowSpec(**spec, sliding_window=BLOCK)),
    ]
    return KVCacheManager(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        max_model_len=1024,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_caching=True,
    )


def make_request(request_id, tokens):
    params = SamplingParams(max_tokens=4)
    params.update_from_generation_config({}, 2)
    return Request(
        request_id,
        tokens,
        params,
        None,
        block_hasher=kv_cache_utils.get_request_block_hasher(BLOCK, sha256),
    )


def prefill_and_free(manager, request):
    blocks, hit, _ = manager.get_computed_blocks(request)
    n = request.num_tokens
    assert manager.allocate_slots(request, n - hit, hit, blocks) is not None
    request.num_computed_tokens = n
    held = list(
        manager.coordinator.single_type_managers[0].req_to_blocks[request.request_id]
    )
    manager.free(request)
    return held


def free_order(manager):
    queue = manager.coordinator.block_pool.free_block_queue
    return [b.block_id for b in queue.get_all_free_blocks()]


def test_cached_prefix_moves_to_the_tail_last_block_first():
    manager = make_manager()
    pool = manager.coordinator.block_pool
    old = prefill_and_free(manager, make_request("old", list(range(4 * BLOCK))))
    newer = prefill_and_free(
        manager, make_request("newer", list(range(10_000, 10_000 + 4 * BLOCK)))
    )
    # LRU: the older request's blocks are evicted first.
    order = free_order(manager)
    assert order.index(old[0].block_id) < order.index(newer[0].block_id)

    # A new turn of `old` waits: its cached prefix is all 4 of `old`'s blocks
    # (its prompt is 5 blocks; the last prompt token is always recomputed).
    waiting = make_request("next", list(range(4 * BLOCK)) + [7] * BLOCK)
    blocks, hit, _ = manager.get_computed_blocks(waiting)
    assert hit == 4 * BLOCK
    moved = waiting_prefix_refresh.refresh(pool, blocks.blocks)

    order = free_order(manager)
    full_hit = [b.block_id for b in blocks.blocks[0]]
    assert full_hit == [b.block_id for b in old[:4]]
    # The full-attention prefix sits behind every other free block, its last
    # block first, as a free would leave it; the window group's hit pages
    # follow it.
    assert order[-moved:][: len(full_hit)] == full_hit[::-1]
    assert order.index(newer[0].block_id) < order.index(full_hit[-1])
    # Nothing was allocated or pinned.
    assert all(b.ref_cnt == 0 for b in old)
    assert pool.get_num_free_blocks() == len(order)


def test_held_and_uncached_blocks_keep_their_place():
    manager = make_manager()
    pool = manager.coordinator.block_pool
    old = prefill_and_free(manager, make_request("old", list(range(4 * BLOCK))))
    waiting = make_request("next", list(range(4 * BLOCK)) + [7] * BLOCK)
    blocks, _, _ = manager.get_computed_blocks(waiting)
    pool.touch([old[1]])  # another running request holds it
    before = free_order(manager)
    moved = waiting_prefix_refresh.refresh(pool, blocks.blocks)
    after = free_order(manager)
    assert old[1].block_id not in after
    assert old[1].ref_cnt == 1
    assert sorted(before) == sorted(after)
    # Blocks 3, 2 and 0 moved (block 1 is held), then the window group's pages.
    assert after[-moved:][:3] == [old[3].block_id, old[2].block_id, old[0].block_id]
