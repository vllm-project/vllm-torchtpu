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
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.core import divergent_hybrid_hits as dhh

B = 16


def _manager(num_attn_groups: int = 2, num_state_groups: int = 1) -> KVCacheManager:
    init_none_hash(sha256)
    attn = FullAttentionSpec(
        block_size=B, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    state = MambaSpec(
        block_size=B,
        shapes=((1, 64),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        page_size_padded=attn.page_size_bytes,
    )
    groups = [
        KVCacheGroupSpec([f"state_{i}" if i else "state"], state)
        for i in range(num_state_groups)
    ] + [KVCacheGroupSpec([f"attn_{i}"], attn) for i in range(num_attn_groups)]
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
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


def test_takes_shortest_token_group_hit_and_flags_divergent_state(patched):
    manager = _manager(num_attn_groups=2)
    req = _request("r1", list(range(4 * B + 1)))
    # Group 1 (attn_0) cached 3 blocks (48 tokens), group 2 (attn_1) only 2 (32).
    # State group 0 cached only block 0 (16 tokens) -> does not match hit=32.
    _seed_group(manager, req, gid=0, num_blocks=1)
    _seed_group(manager, req, gid=1, num_blocks=3)
    _seed_group(manager, req, gid=2, num_blocks=2)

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
    called = []
    monkeypatch.setattr(
        dhh,
        "divergent_local_hit",
        lambda m, r, *a: called.append(r.request_id),
    )
    manager.get_computed_blocks_for_connector(req, None)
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
