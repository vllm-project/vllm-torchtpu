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

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request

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
        free0, cached1, cached2, stale1, stale2, shared, hashless_freed = (
            KVCacheBlock(block_id=i) for i in (1, 2, 3, 4, 5, 6, 7)
        )
        for b, h in (
            (cached1, b"c1"),
            (cached2, b"c2"),
            (stale1, b"s1"),
            (stale2, b"s2"),
            (shared, b"sh"),
        ):
            b.set_block_hash(BlockHashWithGroupId(h), num_tokens=64)
        stale1.ref_cnt = 1
        stale2.ref_cnt = 1
        shared.ref_cnt = 2
        hashless_freed.ref_cnt = 1
        q = FreeKVCacheBlockQueue([free0, cached1, cached2])
        demoted = policy.free_evict_first(
            q, [stale1, stale2, shared, hashless_freed], max_walk=10
        )
        assert demoted == [stale1, stale2]
        assert shared.ref_cnt == 1
        # Hashless freed block goes to the head, shared block stays out of queue,
        # and stale blocks land between the hashless run and cached1.
        assert _drain_ids(q) == [7, 1, 4, 5, 2, 3]
        assert q.num_free_blocks == 6

        # Removing a demoted block verifies prev_free_block reverse-link integrity.
        q.remove(stale1)
        assert _drain_ids(q) == [7, 1, 5, 2, 3]
        assert q.num_free_blocks == 5

        # When hashless head exceeds max_walk (no pressure), fall back to MRU.
        free_a, free_b, cached_c, stale_d = (
            KVCacheBlock(block_id=i) for i in (10, 11, 12, 13)
        )
        cached_c.set_block_hash(BlockHashWithGroupId(b"cc"), num_tokens=64)
        stale_d.set_block_hash(BlockHashWithGroupId(b"sd"), num_tokens=64)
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
        own_blk.set_block_hash(BlockHashWithGroupId(b"o"), num_tokens=64)
        stale_blk.set_block_hash(BlockHashWithGroupId(b"s"), num_tokens=64)
        live_blk.set_block_hash(BlockHashWithGroupId(b"l"), num_tokens=128)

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
        local_stale.set_block_hash(BlockHashWithGroupId(b"loc"), num_tokens=16)
        foreign_stale.set_block_hash(BlockHashWithGroupId(b"for"), num_tokens=16)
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
            cached_peer.set_block_hash(BlockHashWithGroupId(b"peer"), num_tokens=16)
            pool.free_blocks([cached_peer])

            # Hit-on checkpoint at token 16 (published by a previous turn, NOT own).
            hit_stale = held[0]
            hit_stale.set_block_hash(BlockHashWithGroupId(b"turn1"), num_tokens=16)
            # Hit-on checkpoint at token 32 (at live_from=32, still live!).
            hit_live = held[1]
            hit_live.set_block_hash(BlockHashWithGroupId(b"turn2"), num_tokens=32)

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
            cached_peer.set_block_hash(BlockHashWithGroupId(b"peer2"), num_tokens=16)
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
            skip_blocks[0].set_block_hash(
                BlockHashWithGroupId(b"skip-stale"), num_tokens=16
            )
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

    def test_flag_off_noop_and_contract_failure_raises(self, monkeypatch):
        orig_cache = MambaManager.cache_blocks
        orig_range = MambaManager._remove_blocks_in_range
        orig_skip = MambaManager.remove_skipped_blocks
        orig_pop = MambaManager.pop_blocks_for_free
        try:
            monkeypatch.setenv("VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", "0")
            policy.patch_demote_stale_checkpoints()
            assert MambaManager.cache_blocks is orig_cache
            assert MambaManager._remove_blocks_in_range is orig_range

            monkeypatch.setenv("VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", "1")
            monkeypatch.setattr(policy, "queue_contract_ok", lambda: False)
            with pytest.raises(RuntimeError, match="linked-list contract"):
                policy.patch_demote_stale_checkpoints()
            assert MambaManager.cache_blocks is orig_cache
        finally:
            MambaManager.cache_blocks = orig_cache
            MambaManager._remove_blocks_in_range = orig_range
            MambaManager.remove_skipped_blocks = orig_skip
            MambaManager.pop_blocks_for_free = orig_pop

    def test_non_align_mode_passes_through(self, monkeypatch):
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
                num_gpu_blocks=10,
                enable_caching=True,
                hash_block_size=block_size,
            )
            spec = MambaSpec(
                shapes=((2, 4),),
                dtypes=(torch.float32,),
                block_size=block_size,
                mamba_cache_mode="none",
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
            cached_peer = pool.get_new_blocks(1)[0]
            cached_peer.set_block_hash(
                BlockHashWithGroupId(b"peer-none"), num_tokens=16
            )
            pool.free_blocks([cached_peer])

            req_id = "none-req"
            req_blocks = pool.get_new_blocks(3)
            mgr.req_to_blocks[req_id] = list(req_blocks)
            fake_req = SimpleNamespace(
                request_id=req_id,
                block_hashes=[
                    BlockHash(b"n0"),
                    BlockHash(b"n1"),
                    BlockHash(b"n2"),
                ],
                num_prompt_tokens=48,
                num_computed_tokens=48,
                shared_prefix_boundary=0,
            )
            mgr.cache_blocks(fake_req, 32, replay_boundaries=[32])
            assert req_id not in policy._live_from(mgr)
            assert req_id not in policy._own(mgr)

            # _remove_blocks_in_range and remove_skipped_blocks pass through to
            # stock MRU placement in non-"align" mode.
            mgr._remove_blocks_in_range(req_id, 0, 1)
            order = _drain_ids(pool.free_block_queue)
            assert order.index(req_blocks[0].block_id) > order.index(
                cached_peer.block_id
            )
            mgr.remove_skipped_blocks(req_id, processed_computed_tokens=32)
            mgr.pop_blocks_for_free(req_id)
        finally:
            MambaManager.cache_blocks = orig_cache
            MambaManager._remove_blocks_in_range = orig_range
            MambaManager.remove_skipped_blocks = orig_skip
            MambaManager.pop_blocks_for_free = orig_pop

    def test_kv_cache_manager_multiturn_demotes_stale_checkpoint_and_stays_hittable(
        self, monkeypatch
    ):
        monkeypatch.setenv("VLLM_TPU_PREFIX_DEMOTE_STALE_CHECKPOINT", "1")
        orig_cache = MambaManager.cache_blocks
        orig_range = MambaManager._remove_blocks_in_range
        orig_skip = MambaManager.remove_skipped_blocks
        orig_pop = MambaManager.pop_blocks_for_free
        try:
            policy.patch_demote_stale_checkpoints()
            init_none_hash(sha256)
            block_size = 16
            mamba_spec = MambaSpec(
                block_size=block_size,
                shapes=((1,), (1,)),
                dtypes=(torch.float32, torch.float32),
                mamba_cache_mode="align",
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=1,
            )
            attn_spec = FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            )
            kv_cfg = KVCacheConfig(
                num_blocks=32,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroupSpec(["attn"], attn_spec),
                    KVCacheGroupSpec(["gdn"], mamba_spec),
                ],
            )
            kv_mgr = KVCacheManager(
                kv_cfg,
                max_model_len=1024,
                scheduler_block_size=block_size,
                hash_block_size=block_size,
                enable_caching=True,
                use_eagle=False,
            )
            pool = kv_mgr.block_pool
            mamba = kv_mgr.coordinator.single_type_managers[1]

            def make_req(req_id: str, token_ids: list[int]) -> Request:
                return Request(
                    req_id,
                    token_ids,
                    SamplingParams(max_tokens=8),
                    None,
                    block_hasher=get_request_block_hasher(block_size, sha256),
                )

            conv_tokens = list(range(100, 164))
            peer_tokens = list(range(1000, 1032))

            # Turn 1: prefill 32 tokens (2 blocks) and free so its checkpoint at
            # token 32 is cached in the free queue.
            turn1 = make_req("turn1", conv_tokens[:32])
            hit_blocks1, num_hit1, _ = kv_mgr.get_computed_blocks(turn1)
            assert num_hit1 == 0
            assert (
                kv_mgr.allocate_slots(
                    turn1,
                    32,
                    num_new_computed_tokens=0,
                    new_computed_blocks=hit_blocks1,
                )
                is not None
            )
            turn1.num_computed_tokens = 32
            turn1_mamba_blocks = [
                b for b in mamba.req_to_blocks["turn1"] if not b.is_null
            ]
            assert len(turn1_mamba_blocks) >= 1
            turn1_ckpt = turn1_mamba_blocks[-1]
            kv_mgr.new_step_starts()
            kv_mgr.free(turn1)

            # Turn 2: 64-token prompt sharing Turn 1's 32-token prefix.
            # Step 1 hits Turn 1's checkpoint (touching it out of free_block_queue)
            # and prefills 16 new tokens (to 48).
            turn2 = make_req("turn2", conv_tokens[:64])
            hit_blocks2, num_hit2, _ = kv_mgr.get_computed_blocks(turn2)
            assert num_hit2 == 32
            assert (
                kv_mgr.allocate_slots(
                    turn2,
                    16,
                    num_new_computed_tokens=num_hit2,
                    new_computed_blocks=hit_blocks2,
                )
                is not None
            )
            turn2.num_computed_tokens = 48
            kv_mgr.new_step_starts()

            # Meanwhile, an unrelated peer request caches and frees a block so it
            # sits in the cached segment of free_block_queue.
            peer = make_req("peer", peer_tokens)
            peer_hits, peer_num_hit, _ = kv_mgr.get_computed_blocks(peer)
            assert peer_num_hit == 0
            assert (
                kv_mgr.allocate_slots(
                    peer,
                    32,
                    num_new_computed_tokens=0,
                    new_computed_blocks=peer_hits,
                )
                is not None
            )
            peer.num_computed_tokens = 32
            peer_mamba_ckpt = [b for b in mamba.req_to_blocks["peer"] if not b.is_null][
                -1
            ]
            kv_mgr.new_step_starts()
            kv_mgr.free(peer)

            # Turn 2 step 2: advance past Turn 1's checkpoint to 64 tokens so
            # MambaManager retires turn1_ckpt while publishing Turn 2's checkpoint.
            assert kv_mgr.allocate_slots(turn2, 16) is not None
            turn2.num_computed_tokens = 64
            kv_mgr.new_step_starts()

            # Under demotion, turn1_ckpt is placed evict-first (before peer's
            # cached checkpoint), instead of MRU tail (after peer's checkpoint).
            order = _drain_ids(pool.free_block_queue)
            assert turn1_ckpt.block_id in order
            assert peer_mamba_ckpt.block_id in order
            assert order.index(turn1_ckpt.block_id) < order.index(
                peer_mamba_ckpt.block_id
            )

            # Demoted checkpoint remains cached and hittable until evicted.
            # Add a diverging token past the 32-token prefix so vLLM can match
            # all 32 tokens (get_computed_blocks leaves at least 1 token unhit).
            rehit = make_req("turn1-rehit", conv_tokens[:32] + [9999])
            rehit_blocks, rehit_tokens, _ = kv_mgr.get_computed_blocks(rehit)
            assert rehit_tokens == 32
            assert rehit_blocks.blocks[1][-1] is turn1_ckpt

            kv_mgr.free(turn2)
        finally:
            MambaManager.cache_blocks = orig_cache
            MambaManager._remove_blocks_in_range = orig_range
            MambaManager.remove_skipped_blocks = orig_skip
            MambaManager.pop_blocks_for_free = orig_pop
