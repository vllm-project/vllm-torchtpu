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
"""Unit tests for VLLM_TPU_ARRIVAL_TOUCH (core/arrival_touch.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import make_offload_key

from vllm_torchtpu.core import arrival_touch
from vllm_torchtpu.offload import victim as offload_victim


class _FakeFreeBlock:
    def __init__(
        self,
        block_id: int,
        block_hash: bytes = b"h",
        ref_cnt: int = 0,
        is_null: bool = False,
        linked: bool = True,
    ) -> None:
        self.block_id = block_id
        self.block_hash = block_hash
        self.ref_cnt = ref_cnt
        self.is_null = is_null
        self.prev_free_block = object() if linked else None
        self.next_free_block = object() if linked else None


class _FakeFreeQueue:
    def __init__(
        self,
        blocks: list[_FakeFreeBlock],
        tap: SimpleNamespace | None = None,
        fail_on_id: int | None = None,
    ) -> None:
        self.items: list[_FakeFreeBlock] = list(blocks)
        self.tap = tap
        self.fail_on_id = fail_on_id

    def remove(self, block: _FakeFreeBlock) -> None:
        if self.fail_on_id is not None and block.block_id == self.fail_on_id:
            raise RuntimeError("injected queue error")
        self.items.remove(block)

    def append_n(self, blocks: list[_FakeFreeBlock]) -> None:
        for b in blocks:
            self.items.append(b)
            if self.tap is not None and not b.is_null:
                self.tap.freed_at[b.block_id] = self.tap.step


def test_hbm_touch_order_refcnt_without_offload_victim():
    a0 = _FakeFreeBlock(10)
    a1 = _FakeFreeBlock(11)
    a2 = _FakeFreeBlock(12)
    pinned_a = _FakeFreeBlock(13, ref_cnt=1)
    unlinked = _FakeFreeBlock(14, linked=False)
    old_ckpt = _FakeFreeBlock(20)
    new_ckpt = _FakeFreeBlock(22)
    other = _FakeFreeBlock(99)

    fq = _FakeFreeQueue([a0, a1, a2, old_ckpt, new_ckpt, other])
    cached = {
        (b"h0", (1,)): [a0],
        (b"h1", (1,)): [a1],
        (b"h2", (1,)): [a2],
        (b"h0", (2,)): [pinned_a],
        (b"h1", (2,)): [unlinked],
        (b"h0", (0,)): [old_ckpt],
        (b"h2", (0,)): [new_ckpt],
    }
    pool = SimpleNamespace(
        hash_block_size=16,
        free_block_queue=fq,
        get_cached_block=lambda h, gids: cached.get((h, tuple(gids))),
    )
    moved, conv_tok, attn_tok = arrival_touch._touch_hbm_blocks(
        pool,
        [b"h0", b"h1", b"h2"],
        num_tokens=3 * 16 + 1,
        attn_gids=[1, 2],
        state_gids=[0],
    )
    # min_attn_hit is 2 (group 2 stopped at index 2); rightmost ckpt in [0, 2) is h0.
    assert attn_tok == 2 * 16
    assert conv_tok == 1 * 16
    # Moved blocks: a2, a1, a0 (tail-first), old_ckpt (last -> MRU).
    assert moved == 4
    assert [b.block_id for b in fq.items] == [22, 99, 12, 11, 10, 20]
    for b in (a0, a1, a2, old_ckpt, new_ckpt, other):
        assert b.ref_cnt == 0
    assert pinned_a.ref_cnt == 1


def test_hbm_touch_preserves_optional_victim_stamps(monkeypatch):
    tap = SimpleNamespace(step=50, freed_at={10: 3, 11: 4, 22: 5})
    monkeypatch.setattr(offload_victim, "active_tap", lambda: tap)

    a0, a1, a2 = _FakeFreeBlock(10), _FakeFreeBlock(11), _FakeFreeBlock(12)
    other = _FakeFreeBlock(22)
    fq = _FakeFreeQueue([a0, a1, a2, other], tap=tap)
    moved = arrival_touch._requeue_tail_preserving_stamps(fq, [a2, a1, a0])
    assert moved == 3
    assert [b.block_id for b in fq.items] == [22, 12, 11, 10]
    assert tap.freed_at[10] == 3
    assert tap.freed_at[11] == 4
    assert tap.freed_at[22] == 5
    assert 12 not in tap.freed_at


def test_rollback_restores_removed_blocks_on_exception():
    b0, b1, b2 = _FakeFreeBlock(1), _FakeFreeBlock(2), _FakeFreeBlock(3)
    fq = _FakeFreeQueue([b0, b1, b2], fail_on_id=2)
    with pytest.raises(RuntimeError, match="injected queue error"):
        arrival_touch._requeue_tail_preserving_stamps(fq, [b0, b1])
    assert sorted(b.block_id for b in fq.items) == [1, 2, 3]


def _make_offload_connector(offload_sched):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingConnector

    child = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    child.connector_scheduler = offload_sched
    multi = MultiConnector.__new__(MultiConnector)
    multi._connectors = [SimpleNamespace(), child]
    return multi


def test_host_tier_touch_calls_manager_touch():
    touched: list[bytes] = []
    manager = SimpleNamespace(touch=lambda keys, ctx: touched.extend(keys))
    attn_cfg = SimpleNamespace(
        group_idx=4,
        tokens_per_chunk=16,
        hashes_per_chunk=1,
        sliding_window_size_in_chunks=None,
        is_eagle_group=False,
    )
    state_cfg = SimpleNamespace(
        group_idx=0,
        tokens_per_chunk=16,
        hashes_per_chunk=1,
        sliding_window_size_in_chunks=1,
        is_eagle_group=False,
    )
    offload_sched = SimpleNamespace(
        _raiden_manager=manager,
        config=SimpleNamespace(kv_group_configs=(attn_cfg, state_cfg)),
        host_resident_tokens=lambda req, local: 32 if local == 16 else 0,
    )
    multi = _make_offload_connector(offload_sched)
    req = SimpleNamespace(
        request_id="r1",
        num_tokens=50,
        block_hashes=[b"b0", b"b1", b"b2"],
    )
    n = arrival_touch.touch_host_tier_prefix(multi, req, convergent_tokens=16)
    assert n == 3
    assert touched == [
        make_offload_key(b"b1", 4),
        make_offload_key(b"b2", 4),
        make_offload_key(b"b2", 0),
    ]


def test_host_tier_touch_divergent_hits_and_fallback(monkeypatch):
    touched: list[bytes] = []
    manager = SimpleNamespace(touch=lambda keys, ctx: touched.extend(keys))
    attn_cfg = SimpleNamespace(
        group_idx=4,
        tokens_per_chunk=16,
        hashes_per_chunk=1,
        sliding_window_size_in_chunks=None,
        is_eagle_group=False,
    )
    req = SimpleNamespace(
        request_id="r1",
        num_tokens=66,
        block_hashes=[b"b0", b"b1", b"b2", b"b3"],
    )
    monkeypatch.setenv("VLLM_TPU_OFFLOAD_DIVERGENT_HITS", "1")

    # Divergent hit: host_resident_tokens(req, attn_tokens=32) -> 32, starts at chunk 2.
    offload_sched = SimpleNamespace(
        _raiden_manager=manager,
        config=SimpleNamespace(kv_group_configs=(attn_cfg,)),
        host_resident_tokens=lambda r, local: 32 if local == 32 else 16,
    )
    multi = _make_offload_connector(offload_sched)
    n = arrival_touch.touch_host_tier_prefix(
        multi, req, convergent_tokens=16, attn_tokens=32
    )
    assert n == 2
    assert touched == [
        make_offload_key(b"b2", 4),
        make_offload_key(b"b3", 4),
    ]

    # Fallback: host_resident_tokens(req, 32) == 0 -> uses convergent_tokens=16.
    touched.clear()
    offload_sched_fb = SimpleNamespace(
        _raiden_manager=manager,
        config=SimpleNamespace(kv_group_configs=(attn_cfg,)),
        host_resident_tokens=lambda r, local: 0 if local == 32 else 16,
    )
    multi_fb = _make_offload_connector(offload_sched_fb)
    n_fb = arrival_touch.touch_host_tier_prefix(
        multi_fb, req, convergent_tokens=16, attn_tokens=32
    )
    assert n_fb == 1
    assert touched == [make_offload_key(b"b1", 4)]


def test_hbm_touch_sliding_window_group_probes_trailing_window():
    """Sliding-window groups with block 0 absent must not zero out hits."""
    a0, a1, a2 = _FakeFreeBlock(10), _FakeFreeBlock(11), _FakeFreeBlock(12)
    sw2 = _FakeFreeBlock(32)
    ckpt = _FakeFreeBlock(20)
    other = _FakeFreeBlock(99)
    fq = _FakeFreeQueue([a0, a1, a2, sw2, ckpt, other])
    cached = {
        (b"h0", (1,)): [a0],
        (b"h1", (1,)): [a1],
        (b"h2", (1,)): [a2],
        # Sliding-window group 2 only caches trailing block h2 (h0/h1 dropped).
        (b"h2", (2,)): [sw2],
        (b"h2", (0,)): [ckpt],
    }
    pool = SimpleNamespace(
        hash_block_size=16,
        free_block_queue=fq,
        get_cached_block=lambda h, gids: cached.get((h, tuple(gids))),
    )
    moved, conv_tok, attn_tok = arrival_touch._touch_hbm_blocks(
        pool,
        [b"h0", b"h1", b"h2"],
        num_tokens=3 * 16 + 1,
        attn_gids=[1],
        state_gids=[0],
        sw_groups=[(2, 1)],
    )
    assert attn_tok == 3 * 16
    assert conv_tok == 3 * 16
    assert moved == 5
    assert [b.block_id for b in fq.items] == [99, 12, 32, 11, 10, 20]


def test_patch_inert_when_default_off(monkeypatch):
    monkeypatch.setattr(Scheduler, "add_request", Scheduler.add_request)
    orig = Scheduler.add_request
    monkeypatch.delenv("VLLM_TPU_ARRIVAL_TOUCH", raising=False)
    arrival_touch.patch_arrival_touch()
    assert Scheduler.add_request is orig


def test_patch_add_request_skips_duplicate(monkeypatch):
    calls: list[str] = []

    def _stub_add(self, r):
        self.requests[r.request_id] = r
        self.waiting.append(r)

    monkeypatch.setattr(Scheduler, "add_request", _stub_add)
    monkeypatch.setattr(
        arrival_touch,
        "touch_on_arrival",
        lambda s, r: (calls.append(r.request_id) or (2, 1)),
    )
    monkeypatch.setenv("VLLM_TPU_ARRIVAL_TOUCH", "1")
    arrival_touch.patch_arrival_touch()

    sched = Scheduler.__new__(Scheduler)
    sched.requests = {}
    sched.waiting = []
    r1 = SimpleNamespace(request_id="r1")
    sched.add_request(r1)
    sched.add_request(r1)  # duplicate -> must NOT re-touch
    assert calls == ["r1"]
    stats = sched.__dict__[arrival_touch._STATE_ATTR]
    assert stats["reqs"] == 1
    assert stats["hbm_blocks"] == 2
    assert stats["tier_keys"] == 1


def test_touch_on_arrival_real_kv_cache_manager_rotates_free_queue():
    """Real KVCacheManager + FreeKVCacheBlockQueue: touch_on_arrival moves
    cached attention blocks tail-first and checkpoint last without touching ref_cnt."""
    import inspect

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

    block_size = 16
    init_none_hash(sha256)
    attn = FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    state = MambaSpec(
        block_size=block_size,
        shapes=((1, 64),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        page_size_padded=attn.page_size_bytes,
    )
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["state"], state),
            KVCacheGroupSpec(["attn"], attn),
        ],
        prefix_cache_retention_interval=0,
    )
    manager = KVCacheManager(
        cfg,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    pool = manager.block_pool
    # Ensure cached blocks are visible regardless of prior same-step patch state.
    orig_get = inspect.unwrap(BlockPool.get_cached_block)
    pool.get_cached_block = orig_get.__get__(pool, BlockPool)

    req = Request(
        "r1",
        list(range(2 * block_size + 1)),
        SamplingParams(max_tokens=4),
        None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    # Seed 2 attention blocks and 1 checkpoint at block index 1, then free all.
    attn_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, attn_blocks, 0, 2, block_size, 1)
    ckpt_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, ckpt_blocks, 0, 2, block_size, 0)
    pool.free_blocks([*attn_blocks, *ckpt_blocks])
    # Add an unrelated cached block at the MRU tail afterwards.
    other = Request(
        "other",
        list(range(1000, 1000 + block_size + 1)),
        SamplingParams(max_tokens=4),
        None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    other_blocks = pool.get_new_blocks(1)
    pool.cache_full_blocks(other, other_blocks, 0, 1, block_size, 1)
    pool.free_blocks(other_blocks)

    sched = SimpleNamespace(kv_cache_manager=manager, connector=None)
    moved, tier_keys = arrival_touch.touch_on_arrival(sched, req)
    assert moved == 3  # attn[1], attn[0], ckpt[1]
    assert tier_keys == 0

    free_ids = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    # Tail of the real FreeKVCacheBlockQueue is [attn_1, attn_0, ckpt_1].
    assert free_ids[-3:] == [
        attn_blocks[1].block_id,
        attn_blocks[0].block_id,
        ckpt_blocks[1].block_id,
    ]
    for b in (*attn_blocks, *ckpt_blocks, *other_blocks):
        assert b.ref_cnt == 0
