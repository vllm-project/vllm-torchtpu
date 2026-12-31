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
"""CPU unit tests for prefix_demote_stale_checkpoint."""

from __future__ import annotations

import hashlib
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.platforms
from vllm.config import CacheConfig
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.v1 import kv_cache_spec_registry
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from tests.mamba_manager_test_utils import (
    Geometry,
    make_kv_cache_manager,
    make_request,
)
from tests.model_features_test_utils import turn_on
from vllm_torchtpu.additional_config_flags import PREFIX_DEMOTE_STALE_CHECKPOINT_KEY
from vllm_torchtpu.core import prefix_cache_policy as policy
from vllm_torchtpu.core.mamba_checkpoint_retention import RetainedCheckpointMambaSpec
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.kv_cache_manager import KVCacheManager as RunnerKVCacheManager
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

PINNED_SOURCE_HASHES = {
    "_remove_blocks_in_range": (
        "61e23635ecb503e5b36b5346de470b6aa80816e278480ae532042d5419ce6800"
    ),
    "remove_skipped_blocks": (
        "915e3f478aba9de5f871229c84be4effdc83d48dcc34661afa3f59c3db2647ec"
    ),
}


@pytest.mark.parametrize(
    ("name", "fn"),
    [
        ("_remove_blocks_in_range", MambaManager._remove_blocks_in_range),
        ("remove_skipped_blocks", MambaManager.remove_skipped_blocks),
    ],
)
def test_upstream_sources_unchanged(name, fn):
    """Fail when upstream vLLM changes the MambaManager methods mirrored here."""
    digest = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    assert digest == PINNED_SOURCE_HASHES[name], (
        f"Upstream MambaManager.{name} has drifted; re-sync "
        "src/vllm_torchtpu/core/mamba_release_hook.py."
    )


def _drain_ids(queue: FreeKVCacheBlockQueue) -> list[int]:
    out = []
    node = queue.fake_free_list_head.next_free_block
    while node is not None and node is not queue.fake_free_list_tail:
        out.append(node.block_id)
        node = node.next_free_block
    return out


@pytest.fixture
def demote_stale_registered():
    """Load vLLM's built-in specs before registering DemoteStaleCheckpointMambaSpec."""
    KVCacheSpecRegistry.get_manager_class(
        FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    )
    policy.register_demote_stale_checkpoint_mamba_spec()


class TestPrefixCachePolicyHelpers:
    def test_live_boundary_and_split_stale(self):
        assert policy.live_boundary([], 64) is None
        assert policy.live_boundary([150, 200], 64) == 128

        own_blk = KVCacheBlock(block_id=1)
        stale_blk = KVCacheBlock(block_id=2)
        live_blk = KVCacheBlock(block_id=3)
        hashless = KVCacheBlock(block_id=4)
        own_blk.set_block_hash(BlockHashWithGroupId(b"o"), num_tokens=128)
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

        # Empty _own skips demotion even when live_from is set.
        keep_empty, stale_empty, live_empty = policy.split_stale(
            own={},
            blocks=[stale_blk, live_blk],
            live_from=128,
        )
        assert keep_empty == [stale_blk, live_blk]
        assert stale_empty == []
        assert live_empty == 2

        # Stale threshold is capped at highest block_hash_num_tokens in _own.
        own_64 = KVCacheBlock(block_id=5)
        own_64.set_block_hash(BlockHashWithGroupId(b"o64"), num_tokens=64)
        older_32 = KVCacheBlock(block_id=6)
        older_32.set_block_hash(BlockHashWithGroupId(b"old32"), num_tokens=32)
        keep_cap, stale_cap, live_cap = policy.split_stale(
            own={5: own_64},
            blocks=[older_32, stale_blk],
            live_from=128,
        )
        assert keep_cap == [stale_blk]
        assert stale_cap == [older_32]
        assert live_cap == 1

        # Block at shared_prefix_boundary keeps stock placement.
        keep_shared, stale_shared, live_shared = policy.split_stale(
            own={1: own_blk},
            blocks=[stale_blk],
            live_from=128,
            shared_boundary=64,
        )
        assert keep_shared == [stale_blk]
        assert stale_shared == []
        assert live_shared == 1

    def test_split_stale_unwraps_weakref_pool_and_skips_foreign(self):
        pool_a = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
        pool_b = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
        own_a = pool_a.get_new_blocks(1)[0]
        local_stale = pool_a.get_new_blocks(1)[0]
        foreign_stale = pool_b.get_new_blocks(1)[0]
        own_a.set_block_hash(BlockHashWithGroupId(b"own"), num_tokens=32)
        local_stale.set_block_hash(BlockHashWithGroupId(b"loc"), num_tokens=16)
        foreign_stale.set_block_hash(BlockHashWithGroupId(b"for"), num_tokens=16)
        keep, stale, live = policy.split_stale(
            own={own_a.block_id: own_a},
            blocks=[local_stale, foreign_stale],
            pool=pool_a,
            live_from=32,
        )
        assert stale == [local_stale]
        assert keep == [foreign_stale]
        assert live == 0

    def test_maybe_spec_and_hash_ignored_key(self):
        assert PREFIX_DEMOTE_STALE_CHECKPOINT_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS

        align_spec = MambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=16,
            mamba_cache_mode="align",
        )
        none_spec = MambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=16,
            mamba_cache_mode="none",
        )
        cfg_off = SimpleNamespace(additional_config={})
        cfg_false = SimpleNamespace(
            additional_config={PREFIX_DEMOTE_STALE_CHECKPOINT_KEY: False}
        )
        cfg_on = SimpleNamespace(
            additional_config={PREFIX_DEMOTE_STALE_CHECKPOINT_KEY: True}
        )
        cfg_bad = SimpleNamespace(
            additional_config={PREFIX_DEMOTE_STALE_CHECKPOINT_KEY: "yes"}
        )

        assert (
            policy.maybe_demote_stale_checkpoint_mamba_spec(align_spec, cfg_off)
            is align_spec
        )
        assert (
            policy.maybe_demote_stale_checkpoint_mamba_spec(align_spec, cfg_false)
            is align_spec
        )
        wrapped = policy.maybe_demote_stale_checkpoint_mamba_spec(align_spec, cfg_on)
        assert isinstance(wrapped, policy.DemoteStaleCheckpointMambaSpec)
        with patch.object(policy.logger, "warning_once") as warn:
            assert (
                policy.maybe_demote_stale_checkpoint_mamba_spec(none_spec, cfg_on)
                is none_spec
            )
        warn.assert_called_once()
        assert "MambaSpec" in warn.call_args.args[1]
        assert warn.call_args.args[2] == "none"
        with pytest.raises(ValueError, match="must be a bool"):
            policy.maybe_demote_stale_checkpoint_mamba_spec(align_spec, cfg_bad)

    def test_tpu_platform_register_custom_kv_cache_specs_registers_demote_spec(
        self, monkeypatch
    ):
        monkeypatch.setattr(kv_cache_spec_registry, "_REGISTRY_KVCACHESPEC_LIST", {})
        monkeypatch.setattr(kv_cache_spec_registry, "_REGISTRY_ROLE_MANAGERS", {})
        monkeypatch.setattr(vllm.platforms, "_current_platform", TpuPlatform)
        hook = MagicMock(wraps=TpuPlatform.register_custom_kv_cache_specs)
        monkeypatch.setattr(TpuPlatform, "register_custom_kv_cache_specs", hook)

        demote_spec = policy.DemoteStaleCheckpointMambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=16,
            mamba_cache_mode="align",
        )
        stock_spec = MambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=16,
            mamba_cache_mode="align",
        )
        assert (
            KVCacheSpecRegistry.get_manager_class(demote_spec)
            is policy.DemoteStaleCheckpointMambaManager
        )
        hook.assert_called_once()
        assert KVCacheSpecRegistry.get_uniform_type_base_spec(demote_spec) is MambaSpec
        assert KVCacheSpecRegistry.get_manager_class(stock_spec) is MambaManager

    @staticmethod
    def _make_mamba_runner() -> tuple[MagicMock, MagicMock]:
        runner = MagicMock(spec=TPUModelRunner)
        runner.block_size = 16
        runner.kv_cache_dtype = torch.bfloat16
        runner.vllm_config = MagicMock()
        runner.vllm_config.additional_config = {
            PREFIX_DEMOTE_STALE_CHECKPOINT_KEY: True
        }
        runner.vllm_config.speculative_config = None
        runner.vllm_config.kv_transfer_config = None
        runner.vllm_config.attention_config = None
        runner.model_config = runner.vllm_config.model_config
        runner.model_config.is_attention_free = True
        runner.cache_config = runner.vllm_config.cache_config = CacheConfig(
            block_size=16,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            mamba_cache_mode="align",
        )
        runner.scheduler_config = runner.vllm_config.scheduler_config = SimpleNamespace(
            disable_hybrid_kv_cache_manager=False
        )
        runner.use_spmd = False
        runner._hybrid_uniform_page_size_bytes = None
        runner._subpage_kernel_block_size = None
        runner._unified_kv_layout = True
        runner._mamba_num_blocks = None
        runner._uniform_mamba_layout = False
        runner.shared_kv_cache_layers = {}
        runner.runner_only_attn_layers = set()
        runner.speculative_config = None
        runner.drafter = None
        runner.pcp_manager = None
        runner.kv_cache_manager = RunnerKVCacheManager(runner)

        mamba_layer = MagicMock(spec=MambaBase)
        mamba_layer.get_kv_cache_spec.return_value = MambaSpec(
            shapes=((2, 4), (4, 8)),
            dtypes=(torch.float32, torch.float32),
            block_size=16,
            mamba_cache_mode="align",
        )
        return runner, mamba_layer

    def test_runner_get_kv_cache_spec_wires_demote_spec_through_normalizer_and_groups(
        self, demote_stale_registered
    ):
        runner, mamba_layer = self._make_mamba_runner()
        with patch(
            "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
            return_value={"gdn_0": mamba_layer},
        ):
            specs = runner.kv_cache_manager.get_kv_cache_spec()

        assert type(specs["gdn_0"]) is policy.DemoteStaleCheckpointMambaSpec
        groups = kv_cache_planning.get_kv_cache_groups(runner.vllm_config, specs)
        assert len(groups) == 1
        assert type(groups[0].kv_cache_spec) is policy.DemoteStaleCheckpointMambaSpec

    def test_runner_get_kv_cache_spec_keeps_retained_spec_over_demote_flag(
        self, monkeypatch
    ):
        turn_on(monkeypatch, mamba_checkpoint_retention="own")
        runner, mamba_layer = self._make_mamba_runner()
        with (
            patch(
                "vllm_torchtpu.runner.kv_cache_manager.get_layers_from_vllm_config",
                return_value={"gdn_0": mamba_layer},
            ),
            patch.object(policy.logger, "warning_once") as warn,
        ):
            specs = runner.kv_cache_manager.get_kv_cache_spec()

        assert type(specs["gdn_0"]) is RetainedCheckpointMambaSpec
        warn.assert_called_once()
        assert warn.call_args.args[1] == "RetainedCheckpointMambaSpec"


class TestDemoteStaleCheckpointMambaManager:
    def test_demotes_superseded_hit_and_keeps_live(self):
        block_size = 16
        pool = BlockPool(
            num_gpu_blocks=10,
            enable_caching=True,
            hash_block_size=block_size,
        )
        spec = policy.DemoteStaleCheckpointMambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=block_size,
            mamba_cache_mode="align",
        )
        mgr = policy.DemoteStaleCheckpointMambaManager(
            kv_cache_spec=spec,
            block_pool=pool,
            enable_caching=True,
            kv_cache_group_id=0,
            scheduler_block_size=block_size,
            dcp_world_size=1,
            pcp_world_size=1,
        )

        held = pool.get_new_blocks(5)
        cached_peer = pool.get_new_blocks(1)[0]
        cached_peer.set_block_hash(BlockHashWithGroupId(b"peer"), num_tokens=16)
        pool.free_blocks([cached_peer])

        hit_stale = held[0]
        hit_stale.set_block_hash(BlockHashWithGroupId(b"turn1"), num_tokens=16)
        hit_live = held[1]
        hit_live.set_block_hash(BlockHashWithGroupId(b"turn2"), num_tokens=32)
        own_ckpt = held[2]
        own_ckpt.set_block_hash(BlockHashWithGroupId(b"own2"), num_tokens=32)

        req_id = "conv-1"
        mgr.req_to_blocks[req_id] = [hit_stale, hit_live, own_ckpt]
        mgr._live_from[req_id] = 32
        mgr._own_checkpoints[req_id] = {own_ckpt.block_id: own_ckpt}

        mgr._remove_blocks_in_range(req_id, 0, 2)
        order = _drain_ids(pool.free_block_queue)
        assert order[0] == hit_stale.block_id
        assert order.index(hit_stale.block_id) < order.index(cached_peer.block_id)
        assert order.index(hit_live.block_id) > order.index(cached_peer.block_id)

        mgr.pop_blocks_for_free(req_id)
        assert req_id not in mgr._live_from
        assert req_id not in mgr._own_checkpoints
        assert req_id not in mgr._shared_boundary

    def test_cache_blocks_tracks_own_and_remove_skipped_demotes(self):
        block_size = 16
        pool = BlockPool(
            num_gpu_blocks=12,
            enable_caching=True,
            hash_block_size=block_size,
        )
        spec = policy.DemoteStaleCheckpointMambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=block_size,
            mamba_cache_mode="align",
        )
        mgr = policy.DemoteStaleCheckpointMambaManager(
            kv_cache_spec=spec,
            block_pool=pool,
            enable_caching=True,
            kv_cache_group_id=0,
            scheduler_block_size=block_size,
            dcp_world_size=1,
            pcp_world_size=1,
        )

        cached_peer = pool.get_new_blocks(1)[0]
        cached_peer.set_block_hash(BlockHashWithGroupId(b"peer2"), num_tokens=16)
        pool.free_blocks([cached_peer])

        # 1. Drive real cache_blocks so _own_checkpoints and _live_from are populated.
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
        assert mgr._live_from[req_id] == 32
        assert req_blocks[0].block_id in mgr._own_checkpoints[req_id]

        # Retiring own block below live_from keeps MRU placement (not demoted).
        mgr._remove_blocks_in_range(req_id, 0, 1)
        order = _drain_ids(pool.free_block_queue)
        assert order.index(req_blocks[0].block_id) > order.index(cached_peer.block_id)
        mgr.pop_blocks_for_free(req_id)

        # 2. Drive remove_skipped_blocks so the last_state_block_idx branch
        #    (not _remove_blocks_in_range) frees and demotes skip_blocks[0].
        skip_id = "skip-req"
        skip_blocks = pool.get_new_blocks(3)
        skip_blocks[0].set_block_hash(
            BlockHashWithGroupId(b"skip-stale"), num_tokens=16
        )
        skip_blocks[1].set_block_hash(BlockHashWithGroupId(b"skip-own"), num_tokens=32)
        mgr.req_to_blocks[skip_id] = list(skip_blocks)
        mgr.last_state_block_idx[skip_id] = 0
        mgr._num_retired_blocks[skip_id] = 1
        mgr._live_from[skip_id] = 32
        mgr._own_checkpoints[skip_id] = {skip_blocks[1].block_id: skip_blocks[1]}
        mgr.remove_skipped_blocks(skip_id, processed_computed_tokens=48)
        assert mgr.req_to_blocks[skip_id][0] is mgr._null_block
        order2 = _drain_ids(pool.free_block_queue)
        assert order2[0] == skip_blocks[0].block_id
        assert order2.index(skip_blocks[0].block_id) < order2.index(
            cached_peer.block_id
        )
        mgr.pop_blocks_for_free(skip_id)

    def test_non_align_mode_passes_through(self):
        block_size = 16
        pool = BlockPool(
            num_gpu_blocks=10,
            enable_caching=False,
            hash_block_size=block_size,
        )
        spec = policy.DemoteStaleCheckpointMambaSpec(
            shapes=((2, 4),),
            dtypes=(torch.float32,),
            block_size=block_size,
            mamba_cache_mode="none",
        )
        mgr = policy.DemoteStaleCheckpointMambaManager(
            kv_cache_spec=spec,
            block_pool=pool,
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=block_size,
            dcp_world_size=1,
            pcp_world_size=1,
        )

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
        assert req_id not in mgr._live_from
        assert req_id not in mgr._own_checkpoints
        assert req_id not in mgr._shared_boundary

        mgr._remove_blocks_in_range(req_id, 0, 1)
        mgr.remove_skipped_blocks(req_id, processed_computed_tokens=32)
        mgr.pop_blocks_for_free(req_id)

    def test_kv_cache_manager_multiturn_demotes_stale_checkpoint(
        self, demote_stale_registered
    ):
        geom = Geometry(
            block=16,
            hash_block=16,
            spec_blocks=0,
            eagle=False,
            budget=64,
            retention=None,
        )
        kv_mgr = make_kv_cache_manager(
            geom,
            num_blocks=32,
            mamba_spec_cls=policy.DemoteStaleCheckpointMambaSpec,
        )
        pool = kv_mgr.block_pool
        mamba = kv_mgr.coordinator.single_type_managers[1]
        assert isinstance(mamba, policy.DemoteStaleCheckpointMambaManager)

        conv_tokens = list(range(100, 164))
        peer_tokens = list(range(1000, 1032))

        # Turn 1: prefill 32 tokens and free so its checkpoint at 32 is cached.
        turn1 = make_request("turn1", conv_tokens[:32], geom.hash_block)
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
        turn1_ckpt = [b for b in mamba.req_to_blocks["turn1"] if not b.is_null][-1]
        kv_mgr.new_step_starts()
        kv_mgr.free(turn1)

        # Turn 2 step 1: hit Turn 1's checkpoint and prefill 16 new tokens (to 48),
        # publishing an own checkpoint at 48.
        turn2 = make_request("turn2", conv_tokens[:64], geom.hash_block)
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

        # Unrelated peer request caches and frees a checkpoint.
        peer = make_request("peer", peer_tokens, geom.hash_block)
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
        peer_mamba_ckpt = [b for b in mamba.req_to_blocks["peer"] if not b.is_null][-1]
        kv_mgr.new_step_starts()
        kv_mgr.free(peer)

        assert turn1_ckpt.block_id not in _drain_ids(pool.free_block_queue)

        # Turn 2 step 2: remove_skipped_blocks frees turn1_ckpt with evict_first=True
        # (queue head, ahead of hashless blocks), so allocate_new_blocks in the same
        # allocate_slots call immediately reuses turn1_ckpt while peer_mamba_ckpt
        # stays cached in the free queue.
        assert kv_mgr.allocate_slots(turn2, 16) is not None
        turn2.num_computed_tokens = 64
        kv_mgr.new_step_starts()

        free_ids = _drain_ids(pool.free_block_queue)
        assert turn1_ckpt.block_id not in free_ids
        assert turn1_ckpt.ref_cnt == 1
        assert peer_mamba_ckpt.block_id in free_ids

        kv_mgr.free(turn2)

    def test_sibling_requests_keep_shared_prefix_boundary_checkpoint(
        self, demote_stale_registered
    ):
        geom = Geometry(
            block=16,
            hash_block=16,
            spec_blocks=0,
            eagle=False,
            budget=64,
            retention=None,
        )
        kv_mgr = make_kv_cache_manager(
            geom,
            num_blocks=32,
            mamba_spec_cls=policy.DemoteStaleCheckpointMambaSpec,
        )
        pool = kv_mgr.block_pool
        mamba = kv_mgr.coordinator.single_type_managers[1]

        sys_prefix = list(range(200, 232))
        seed = make_request("seed", sys_prefix, geom.hash_block)
        seed_hits, seed_num_hit, _ = kv_mgr.get_computed_blocks(seed)
        assert seed_num_hit == 0
        assert (
            kv_mgr.allocate_slots(
                seed,
                32,
                num_new_computed_tokens=0,
                new_computed_blocks=seed_hits,
            )
            is not None
        )
        seed.num_computed_tokens = 32
        shared_ckpt = [b for b in mamba.req_to_blocks["seed"] if not b.is_null][-1]
        kv_mgr.new_step_starts()
        kv_mgr.free(seed)

        # Sibling 1 hits the shared prefix junction (32) and advances to 64.
        sib1 = make_request("sib1", sys_prefix + list(range(300, 332)), geom.hash_block)
        sib1.shared_prefix_boundary = 32
        sib1_hits, sib1_num_hit, _ = kv_mgr.get_computed_blocks(sib1)
        assert sib1_num_hit == 32
        assert (
            kv_mgr.allocate_slots(
                sib1,
                16,
                num_new_computed_tokens=sib1_num_hit,
                new_computed_blocks=sib1_hits,
            )
            is not None
        )
        sib1.num_computed_tokens = 48
        kv_mgr.new_step_starts()

        assert kv_mgr.allocate_slots(sib1, 16) is not None
        sib1.num_computed_tokens = 64
        kv_mgr.new_step_starts()

        # shared_ckpt kept stock MRU placement (not evict-first reused).
        assert shared_ckpt.block_id in _drain_ids(pool.free_block_queue)

        # Sibling 2 still hits the shared prefix checkpoint.
        sib2 = make_request("sib2", sys_prefix + list(range(400, 432)), geom.hash_block)
        sib2.shared_prefix_boundary = 32
        sib2_hits, sib2_num_hit, _ = kv_mgr.get_computed_blocks(sib2)
        assert sib2_num_hit == 32
        assert sib2_hits.blocks[1][-1] is shared_ckpt

        kv_mgr.free(sib1)

    def test_chunked_prefill_retention_zero_skips_demotion_when_own_empty(
        self, demote_stale_registered
    ):
        geom = Geometry(
            block=16,
            hash_block=16,
            spec_blocks=0,
            eagle=False,
            budget=64,
            retention=0,
        )
        kv_mgr = make_kv_cache_manager(
            geom,
            num_blocks=32,
            mamba_spec_cls=policy.DemoteStaleCheckpointMambaSpec,
        )
        pool = kv_mgr.block_pool
        mamba = kv_mgr.coordinator.single_type_managers[1]

        conv_tokens = list(range(500, 565))

        # Turn 1: 33 tokens so replay boundary (32) caches a checkpoint at 32.
        turn1 = make_request("r0-turn1", conv_tokens[:33], geom.hash_block)
        hit1, num_hit1, _ = kv_mgr.get_computed_blocks(turn1)
        assert num_hit1 == 0
        assert (
            kv_mgr.allocate_slots(
                turn1,
                33,
                num_new_computed_tokens=0,
                new_computed_blocks=hit1,
            )
            is not None
        )
        turn1.num_computed_tokens = 33
        turn1_ckpt = [
            b
            for b in mamba.req_to_blocks["r0-turn1"]
            if not b.is_null and b.block_hash_num_tokens == 32
        ][-1]
        kv_mgr.new_step_starts()
        kv_mgr.free(turn1)

        # Turn 2 chunk 1: hits 32 tokens and prefills 16 tokens (to 48).
        # With retention=0, no intermediate checkpoint is published so _own stays empty.
        turn2 = make_request("r0-turn2", conv_tokens, geom.hash_block)
        hit2, num_hit2, _ = kv_mgr.get_computed_blocks(turn2)
        assert num_hit2 == 32
        assert (
            kv_mgr.allocate_slots(
                turn2,
                16,
                num_new_computed_tokens=num_hit2,
                new_computed_blocks=hit2,
            )
            is not None
        )
        turn2.num_computed_tokens = 48
        kv_mgr.new_step_starts()
        assert not mamba._own_checkpoints.get("r0-turn2")

        # Turn 2 chunk 2: remove_skipped_blocks retires turn1_ckpt while _own is
        # empty, so turn1_ckpt keeps stock MRU placement and is not reused/evicted.
        assert kv_mgr.allocate_slots(turn2, 17) is not None
        turn2.num_computed_tokens = 65
        kv_mgr.new_step_starts()

        assert turn1_ckpt.block_id in _drain_ids(pool.free_block_queue)
        rehit = make_request("r0-rehit", conv_tokens[:32] + [9999], geom.hash_block)
        rehit_blocks, rehit_tokens, _ = kv_mgr.get_computed_blocks(rehit)
        assert rehit_tokens == 32
        assert rehit_blocks.blocks[1][-1] is turn1_ckpt

        kv_mgr.free(turn2)
