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
"""CPU unit tests for VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT."""

from __future__ import annotations

import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_torchtpu.core import prefix_cache_policy as policy


def _drain_ids(queue: FreeKVCacheBlockQueue) -> list[int]:
    out = []
    node = queue.fake_free_list_head.next_free_block
    while node is not None and node is not queue.fake_free_list_tail:
        out.append(node.block_id)
        node = node.next_free_block
    return out


class TestPrefixCachePolicyHelpers:
    def test_queue_contract_ok(self):
        assert policy.queue_contract_ok() is True

    def test_free_evict_first_under_pressure_and_no_pressure(self):
        free0, cached1, cached2, stale1, stale2 = (
            KVCacheBlock(block_id=i) for i in (1, 2, 3, 4, 5)
        )
        for b, h in (
            (cached1, b"c1"),
            (cached2, b"c2"),
            (stale1, b"s1"),
            (stale2, b"s2"),
        ):
            policy.set_hash(b, h, num_tokens=64)
        stale1.ref_cnt = 1
        stale2.ref_cnt = 1
        q = FreeKVCacheBlockQueue([free0, cached1, cached2])
        demoted = policy.free_evict_first(q, [stale1, stale2], max_walk=10)
        assert demoted == [stale1, stale2]
        assert _drain_ids(q) == [1, 4, 5, 2, 3]

        # When hashless head exceeds max_walk (no pressure), fall back to MRU.
        free_a, free_b, cached_c, stale_d = (
            KVCacheBlock(block_id=i) for i in (10, 11, 12, 13)
        )
        policy.set_hash(cached_c, b"cc", num_tokens=64)
        policy.set_hash(stale_d, b"sd", num_tokens=64)
        stale_d.ref_cnt = 1
        q2 = FreeKVCacheBlockQueue([free_a, free_b, cached_c])
        assert policy.free_evict_first(q2, [stale_d], max_walk=1) == []
        assert _drain_ids(q2) == [10, 11, 12, 13]

    def test_live_boundary_and_split_stale(self):
        assert policy.live_boundary([], 64) is None
        assert policy.live_boundary([150, 200], 64) == 128

        own_blk = KVCacheBlock(block_id=1)
        stale_blk = KVCacheBlock(block_id=2)
        live_blk = KVCacheBlock(block_id=3)
        hashless = KVCacheBlock(block_id=4)
        policy.set_hash(own_blk, b"o", num_tokens=64)
        policy.set_hash(stale_blk, b"s", num_tokens=64)
        policy.set_hash(live_blk, b"l", num_tokens=128)

        keep, stale, live = policy.split_stale(
            own={1: own_blk},
            blocks=[own_blk, stale_blk, live_blk, hashless],
            live_from=128,
        )
        assert keep == [own_blk, live_blk, hashless]
        assert stale == [stale_blk]
        assert live == 1

    def test_split_stale_unwraps_weakref_pool_and_skips_foreign(self):
        pool_a = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
        pool_b = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
        local_stale = pool_a.get_new_blocks(1)[0]
        foreign_stale = pool_b.get_new_blocks(1)[0]
        policy.set_hash(local_stale, BlockHash(b"loc"), num_tokens=16)
        policy.set_hash(foreign_stale, BlockHash(b"for"), num_tokens=16)
        keep, stale, live = policy.split_stale(
            own={}, blocks=[local_stale, foreign_stale], pool=pool_a, live_from=32
        )
        assert stale == [local_stale]
        assert keep == [foreign_stale]
        assert live == 0


class TestMambaManagerDemotionIntegration:
    def test_patch_demotes_superseded_hit_and_keeps_live(self, monkeypatch):
        monkeypatch.setenv("VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", "1")
        orig_cache = MambaManager.cache_blocks
        orig_range = MambaManager._remove_blocks_in_range
        orig_skip = MambaManager.remove_skipped_blocks
        orig_pop = MambaManager.pop_blocks_for_free
        try:
            policy.patch_demote_stale_checkpoints()

            block_size = 16
            pool = BlockPool(
                num_gpu_blocks=10,
                enable_caching=True,
                hash_block_size=block_size,
            )
            spec = MambaSpec(
                shapes=((2, 4),),
                dtypes=(torch.float32,),
                block_size=block_size,
                mamba_cache_mode="align",
            )
            mgr = MambaManager(
                kv_cache_spec=spec,
                block_pool=pool,
                enable_caching=True,
                kv_cache_group_id=0,
                scheduler_block_size=block_size,
                dcp_world_size=1,
                pcp_world_size=1,
            )

            # Empty out the hashless blocks except one so queue is under pressure.
            held = pool.get_new_blocks(5)
            # Mark one free block as an existing cached block in the queue.
            cached_peer = pool.get_new_blocks(1)[0]
            policy.set_hash(cached_peer, BlockHash(b"peer"), num_tokens=16)
            pool.free_blocks([cached_peer])

            # Hit-on checkpoint at token 16 (published by a previous turn, NOT own).
            hit_stale = held[0]
            policy.set_hash(hit_stale, BlockHash(b"turn1"), num_tokens=16)
            # Hit-on checkpoint at token 32 (at live_from=32, still live!).
            hit_live = held[1]
            policy.set_hash(hit_live, BlockHash(b"turn2"), num_tokens=32)

            req_id = "conv-1"
            mgr.req_to_blocks[req_id] = [hit_stale, hit_live, held[2]]
            policy._live_from(mgr)[req_id] = 32
            policy._own(mgr)[req_id] = {}

            # Retiring [0, 2) frees hit_stale (evict-first) and hit_live (MRU).
            mgr._remove_blocks_in_range(req_id, 0, 2)
            order = _drain_ids(pool.free_block_queue)
            assert order.index(hit_stale.block_id) < order.index(cached_peer.block_id)
            assert order.index(hit_live.block_id) > order.index(cached_peer.block_id)

            mgr.pop_blocks_for_free(req_id)
            assert req_id not in policy._live_from(mgr)
            assert req_id not in policy._own(mgr)
        finally:
            MambaManager.cache_blocks = orig_cache
            MambaManager._remove_blocks_in_range = orig_range
            MambaManager.remove_skipped_blocks = orig_skip
            MambaManager.pop_blocks_for_free = orig_pop

    def test_cache_blocks_tracks_own_and_remove_skipped_demotes(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setenv("VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", "1")
        orig_cache = MambaManager.cache_blocks
        orig_range = MambaManager._remove_blocks_in_range
        orig_skip = MambaManager.remove_skipped_blocks
        orig_pop = MambaManager.pop_blocks_for_free
        try:
            policy.patch_demote_stale_checkpoints()

            block_size = 16
            pool = BlockPool(
                num_gpu_blocks=12,
                enable_caching=True,
                hash_block_size=block_size,
            )
            spec = MambaSpec(
                shapes=((2, 4),),
                dtypes=(torch.float32,),
                block_size=block_size,
                mamba_cache_mode="align",
            )
            mgr = MambaManager(
                kv_cache_spec=spec,
                block_pool=pool,
                enable_caching=True,
                kv_cache_group_id=0,
                scheduler_block_size=block_size,
                dcp_world_size=1,
                pcp_world_size=1,
            )

            # Peer block sitting in the free queue to check MRU vs LRU placement.
            cached_peer = pool.get_new_blocks(1)[0]
            policy.set_hash(cached_peer, BlockHash(b"peer2"), num_tokens=16)
            pool.free_blocks([cached_peer])

            # 1. Drive real cache_blocks so _own and _live_from are populated
            #    by the patched wrapper.
            req_id = "own-req"
            req_blocks = pool.get_new_blocks(3)
            mgr.req_to_blocks[req_id] = list(req_blocks)
            fake_req = SimpleNamespace(
                request_id=req_id,
                block_hashes=[
                    BlockHash(b"own0"),
                    BlockHash(b"own1"),
                    BlockHash(b"own2"),
                ],
                num_prompt_tokens=48,
                num_computed_tokens=48,
                shared_prefix_boundary=0,
            )
            mgr.cache_blocks(fake_req, 32, replay_boundaries=[32])
            assert policy._live_from(mgr)[req_id] == 32
            assert req_blocks[0].block_id in policy._own(mgr)[req_id]

            # Retiring own block below live_from keeps MRU placement (not demoted).
            mgr._remove_blocks_in_range(req_id, 0, 1)
            order = _drain_ids(pool.free_block_queue)
            assert order.index(req_blocks[0].block_id) > order.index(
                cached_peer.block_id
            )
            mgr.pop_blocks_for_free(req_id)

            # 2. Drive remove_skipped_blocks on a superseded hit-on block.
            skip_id = "skip-req"
            skip_blocks = pool.get_new_blocks(3)
            policy.set_hash(skip_blocks[0], BlockHash(b"skip-stale"), num_tokens=16)
            mgr.req_to_blocks[skip_id] = list(skip_blocks)
            mgr.last_state_block_idx[skip_id] = 0
            policy._live_from(mgr)[skip_id] = 32
            policy._own(mgr)[skip_id] = {}
            mgr.remove_skipped_blocks(skip_id, processed_computed_tokens=48)
            order2 = _drain_ids(pool.free_block_queue)
            assert order2.index(skip_blocks[0].block_id) < order2.index(
                cached_peer.block_id
            )
            mgr.pop_blocks_for_free(skip_id)
        finally:
            MambaManager.cache_blocks = orig_cache
            MambaManager._remove_blocks_in_range = orig_range
            MambaManager.remove_skipped_blocks = orig_skip
            MambaManager.pop_blocks_for_free = orig_pop
