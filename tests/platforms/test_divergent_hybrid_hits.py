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
"""Unit tests for core/divergent_hybrid_hits.py."""

from __future__ import annotations

import inspect

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.core import divergent_hybrid_hits as dhh

B = 16


def _manager(num_attn_groups: int = 2, num_state_groups: int = 1) -> KVCacheManager:
    init_none_hash(sha256)
    # Give every group its own distinct lookup key so HybridKVCacheCoordinator
    # looks up each group's prefix-cache hit independently.
    state_groups = [
        KVCacheGroup.from_layers(
            {
                f"state_{i}" if i else "state": MambaManager.layer_config(
                    MambaSpec(
                        block_size=B,
                        shapes=((1, 64 * (i + 1)),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_speculative_blocks=i,
                )
            }
        )
        for i in range(num_state_groups)
    ]
    attn_groups = [
        KVCacheGroup.from_layers(
            {
                f"attn_{i}": FullAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=B,
                        num_kv_heads=1,
                        head_size=64 * (i + 1),
                        dtype=torch.float32,
                        dcp_sharded=bool(i % 2),
                    )
                )
            }
        )
        for i in range(num_attn_groups)
    ]
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=state_groups + attn_groups,
        prefix_cache_retention_interval=0,
    )
    return KVCacheManager(
        config,
        max_model_len=512,
        scheduler_block_size=B,
        hash_block_size=B,
        enable_caching=True,
    )


def _request(
    req_id: str,
    tokens: list[int],
    kv_transfer_params: dict | None = None,
) -> Request:
    req = Request(
        req_id,
        tokens,
        SamplingParams(max_tokens=16),
        None,
        block_hasher=get_request_block_hasher(B, sha256),
    )
    req.kv_transfer_params = kv_transfer_params
    return req


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(
        KVCacheManager,
        "get_computed_blocks_for_connector",
        inspect.unwrap(KVCacheManager.get_computed_blocks_for_connector),
    )
    monkeypatch.setattr(
        BlockPool, "get_cached_block", inspect.unwrap(BlockPool.get_cached_block)
    )
    monkeypatch.setattr(
        BlockPool, "_insert_block_hash", inspect.unwrap(BlockPool._insert_block_hash)
    )
    dhh.patch_divergent_hybrid_hits()


def _seed_group(manager: KVCacheManager, req: Request, gid: int, num_blocks: int):
    blocks = manager.block_pool.get_new_blocks(num_blocks)
    manager.block_pool.cache_full_blocks(req, blocks, 0, num_blocks, B, gid)
    manager.block_pool.free_blocks(blocks)
    return blocks


@pytest.mark.parametrize(("gid1_blocks", "gid2_blocks"), [(3, 2), (2, 3)])
def test_takes_shortest_token_group_hit_and_flags_divergent_state(
    patched, gid1_blocks, gid2_blocks
):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    # One full-attention group cached 3 blocks (48 tokens), the other only 2 (32).
    # State group 0 cached only block 0 (16 tokens) -> does not match hit=32.
    _seed_group(manager, req, gid=0, num_blocks=1)
    _seed_group(manager, req, gid=1, num_blocks=gid1_blocks)
    _seed_group(manager, req, gid=2, num_blocks=gid2_blocks)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(req)
    assert hit == 2 * B
    assert boundary == 0
    assert diverged is True
    # No state block adopted when state does not align with the shortest hit.
    assert len(blocks.blocks[0]) == 0
    assert len(blocks.blocks[1]) == 2
    assert len(blocks.blocks[2]) == 2


def test_convergent_when_state_matches_shortest_token_hit(patched):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    # State group 0 cached up to 2 blocks (32 tokens), matching shortest attn hit=32.
    _seed_group(manager, req, gid=0, num_blocks=2)
    _seed_group(manager, req, gid=1, num_blocks=3)
    _seed_group(manager, req, gid=2, num_blocks=2)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(req)
    assert hit == 2 * B
    assert boundary == 0
    assert diverged is False
    assert len(blocks.blocks[0]) > 0
    assert len(blocks.blocks[1]) == 2
    assert len(blocks.blocks[2]) == 2


def test_transfer_extent_caps_local_hit_below_published_extent(patched):
    manager = _manager(num_attn_groups=2)
    req = _request(
        "r1",
        list(range(4 * B + 1)),
        kv_transfer_params={"num_tokens": 2 * B},
    )
    _seed_group(manager, req, gid=1, num_blocks=3)
    _seed_group(manager, req, gid=2, num_blocks=3)

    blocks, hit, _, diverged = manager.get_computed_blocks_for_connector(req)
    # max_length = min(64, 32 - 1) = 31 -> 1 full block (16 tokens), leaving
    # tokens for the connector to load.
    assert hit == B
    assert diverged is True
    assert len(blocks.blocks[1]) == 1
    assert len(blocks.blocks[2]) == 1


def test_single_token_group_hybrid_delegates_to_upstream(patched, monkeypatch):
    manager = _manager(num_attn_groups=1)
    req = _request("r1", list(range(3 * B + 1)))
    _seed_group(manager, req, gid=0, num_blocks=3)
    _seed_group(manager, req, gid=1, num_blocks=3)
    called = []
    monkeypatch.setattr(
        dhh,
        "divergent_local_hit",
        lambda m, r, *a: called.append(r.request_id),
    )
    upstream = inspect.unwrap(KVCacheManager.get_computed_blocks_for_connector)
    assert upstream is not KVCacheManager.get_computed_blocks_for_connector
    expected = upstream(manager, req, 2 * B)
    assert expected[1] == 2 * B
    assert manager.get_computed_blocks_for_connector(req, 2 * B) == expected
    assert called == []


def test_sliding_window_group_delegates_to_upstream(patched, monkeypatch):
    """A sliding-window hit is not downward-closed; upstream reconciles it."""
    init_none_hash(sha256)
    attn_spec = AttentionSpec(
        block_size=B, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    attn = FullAttentionManager.layer_config(attn_spec)
    other = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=B,
            num_kv_heads=1,
            head_size=32,
            dtype=torch.float32,
            dcp_sharded=True,
        )
    )
    window = SlidingWindowManager.layer_config(attn_spec, sliding_window=2 * B)
    state = MambaManager.layer_config(
        MambaSpec(
            block_size=B,
            shapes=((1, 64),),
            dtypes=(torch.float32,),
            page_size_padded=attn_spec.page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"state": state}),
            KVCacheGroup.from_layers({"attn_0": attn}),
            KVCacheGroup.from_layers({"attn_1": other}),
            KVCacheGroup.from_layers({"window": window}),
        ],
        prefix_cache_retention_interval=0,
    )
    assert dhh.token_groups(config, None) is None
    manager = KVCacheManager(
        config,
        max_model_len=512,
        scheduler_block_size=B,
        hash_block_size=B,
        enable_caching=True,
    )
    req = _request("r1", list(range(4 * B + 1)))
    for gid in range(4):
        _seed_group(manager, req, gid=gid, num_blocks=3)
    called = []
    monkeypatch.setattr(
        dhh, "divergent_local_hit", lambda m, r, *a: called.append(r.request_id)
    )
    upstream = inspect.unwrap(KVCacheManager.get_computed_blocks_for_connector)
    assert upstream is not KVCacheManager.get_computed_blocks_for_connector
    expected = upstream(manager, req, 2 * B)
    assert expected[1] == 2 * B
    assert manager.get_computed_blocks_for_connector(req, 2 * B) == expected
    assert called == []


def test_max_cache_hit_length_caps_divergent_hit(patched):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    _seed_group(manager, req, gid=0, num_blocks=1)
    _seed_group(manager, req, gid=1, num_blocks=3)
    _seed_group(manager, req, gid=2, num_blocks=3)

    # Positional 2nd argument matches Scheduler._get_local_prefix_cache_hit.
    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(
        req, 2 * B
    )
    assert hit == 2 * B
    assert boundary == 0
    assert diverged is True
    assert len(blocks.blocks[0]) == 0
    assert len(blocks.blocks[1]) == 2
    assert len(blocks.blocks[2]) == 2

    # Bound of 1 block hits the aligned state checkpoint (convergent).
    blocks_1, hit_1, _, diverged_1 = manager.get_computed_blocks_for_connector(req, B)
    assert hit_1 == B
    assert diverged_1 is False
    assert len(blocks_1.blocks[0]) == 1


def test_multi_state_group_clears_all_state_groups_when_one_diverges(patched):
    manager = _manager(num_attn_groups=2, num_state_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    # State group 0 aligns with hit=32, but state group 1 lags at 16.
    _seed_group(manager, req, gid=0, num_blocks=2)
    _seed_group(manager, req, gid=1, num_blocks=1)
    _seed_group(manager, req, gid=2, num_blocks=3)
    _seed_group(manager, req, gid=3, num_blocks=2)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(req)
    assert hit == 2 * B
    assert boundary == 0
    assert diverged is True
    assert len(blocks.blocks[0]) == 0
    assert len(blocks.blocks[1]) == 0
    assert len(blocks.blocks[2]) == 2
    assert len(blocks.blocks[3]) == 2


def test_target_miss_returns_zero_and_not_diverged(patched):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    # State and attn_0 have cached blocks, but attn_1 misses completely.
    _seed_group(manager, req, gid=0, num_blocks=2)
    _seed_group(manager, req, gid=1, num_blocks=2)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(req)
    assert (hit, boundary, diverged) == (0, 0, False)
    assert all(len(g) == 0 for g in blocks.blocks)


def test_state_ahead_of_shortest_token_hit_flags_divergent(patched):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    # State group hit (3 blocks) exceeds shortest token hit (2 blocks).
    _seed_group(manager, req, gid=0, num_blocks=3)
    _seed_group(manager, req, gid=1, num_blocks=3)
    _seed_group(manager, req, gid=2, num_blocks=2)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(req)
    assert (hit, boundary, diverged) == (2 * B, 0, True)
    assert len(blocks.blocks[0]) == 0
    assert len(blocks.blocks[1]) == 2
    assert len(blocks.blocks[2]) == 2


@pytest.mark.parametrize(
    ("kv_transfer_params", "max_hit", "lookup_enabled"),
    [
        ({"num_tokens": 1}, None, True),
        (None, 0, True),
        (None, None, False),
    ],
)
def test_zero_max_length_or_disabled_lookup_returns_empty(
    patched, monkeypatch, kv_transfer_params, max_hit, lookup_enabled
):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)), kv_transfer_params=kv_transfer_params)
    _seed_group(manager, req, gid=0, num_blocks=2)
    _seed_group(manager, req, gid=1, num_blocks=2)
    _seed_group(manager, req, gid=2, num_blocks=2)
    if not lookup_enabled:
        monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda _r: False)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(
        req, max_hit
    )
    assert (hit, boundary, diverged) == (0, 0, False)
    assert all(len(g) == 0 for g in blocks.blocks)


def test_non_prefix_cacheable_group_returns_empty_blocks(patched):
    class _UncacheableAttentionManager(FullAttentionManager):
        @classmethod
        def prefix_cacheable(cls, config) -> bool:
            return False

    init_none_hash(sha256)
    attn_spec = AttentionSpec(
        block_size=B, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    attn_0 = FullAttentionManager.layer_config(attn_spec)
    attn_1 = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=B,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float32,
            dcp_sharded=True,
        )
    )
    state = MambaManager.layer_config(
        MambaSpec(
            block_size=B,
            shapes=((1, 64),),
            dtypes=(torch.float32,),
            page_size_padded=attn_spec.page_size_bytes,
        ),
        enable_prefix_caching=True,
    )
    uncacheable_group = KVCacheGroup.from_layers(
        {"uncacheable": _UncacheableAttentionManager.layer_config(attn_spec)}
    )
    assert not uncacheable_group.prefix_cacheable
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"state": state}),
            KVCacheGroup.from_layers({"attn_0": attn_0}),
            KVCacheGroup.from_layers({"attn_1": attn_1}),
            uncacheable_group,
        ],
        prefix_cache_retention_interval=0,
    )
    manager = KVCacheManager(
        config,
        max_model_len=512,
        scheduler_block_size=B,
        hash_block_size=B,
        enable_caching=True,
    )
    req = _request("r1", list(range(4 * B + 1)))
    _seed_group(manager, req, gid=0, num_blocks=2)
    _seed_group(manager, req, gid=1, num_blocks=2)
    _seed_group(manager, req, gid=2, num_blocks=2)

    blocks, hit, boundary, diverged = manager.get_computed_blocks_for_connector(req)
    assert (hit, boundary, diverged) == (2 * B, 0, False)
    assert len(blocks.blocks[0]) > 0
    assert len(blocks.blocks[1]) == 2
    assert len(blocks.blocks[2]) == 2
    assert len(blocks.blocks[3]) == 0


def test_non_mamba_manager_delegates_to_upstream(patched, monkeypatch):
    manager = _manager(num_attn_groups=2, num_state_groups=0)
    req = _request("r1", list(range(3 * B + 1)))
    _seed_group(manager, req, gid=0, num_blocks=3)
    _seed_group(manager, req, gid=1, num_blocks=3)
    called = []
    monkeypatch.setattr(
        dhh, "divergent_local_hit", lambda m, r, *a: called.append(r.request_id)
    )
    blocks, hit, _, diverged = manager.get_computed_blocks_for_connector(req, 2 * B)
    # Upstream's lookup, capped at 2 blocks.
    assert (hit, diverged) == (2 * B, False)
    assert [len(g) for g in blocks.blocks] == [2, 2]
    assert called == []


def test_draft_module_is_resolved_once_at_patch_time(monkeypatch):
    monkeypatch.setattr(
        KVCacheManager,
        "get_computed_blocks_for_connector",
        inspect.unwrap(KVCacheManager.get_computed_blocks_for_connector),
    )
    loads = []
    monkeypatch.setattr(dhh, "_load_draft_module", lambda: loads.append(1))
    dhh.patch_divergent_hybrid_hits()
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    for _ in range(3):
        manager.get_computed_blocks_for_connector(req)
    assert loads == [1]
