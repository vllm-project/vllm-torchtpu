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
"""Unit and real-KVCacheManager tests for arrival-time HBM prefix touch."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import arrival_touch
from vllm_torchtpu.core.arrival_touch import install_arrival_touch, touch_hbm_prefix
from vllm_torchtpu.core.reuse_aware_eviction import SegmentedFreeBlockQueue
from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import TPUMultiConnector
from vllm_torchtpu.offload.draft_swa import (
    _ATTACHED_PREFIX_GUARDS,
    DraftHbmSlotDirectory,
    DraftSwaPrefixGuard,
    attach_draft_swa_prefix_guard,
)
from vllm_torchtpu.offload.raiden_connector import (
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
)


def _make_blocks(n: int) -> list[KVCacheBlock]:
    blocks = [KVCacheBlock(block_id=i) for i in range(n)]
    for i, b in enumerate(blocks):
        b.set_block_hash(
            make_block_hash_with_group_id((i + 1).to_bytes(8, "little"), 0)
        )
    return blocks


def _make_req(
    num_tokens: int,
    num_blocks: int,
    *,
    skip: bool = False,
    computed: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens,
        num_computed_tokens=computed,
        skip_reading_prefix_cache=skip,
        block_hashes=[f"h{i}" for i in range(num_blocks)],
    )


class _FakeKvm:
    def __init__(self, *, enable_caching: bool, block_pool, coordinator) -> None:
        self.enable_caching = enable_caching
        self.block_pool = block_pool
        self.coordinator = coordinator


def _queue_ids(q: FreeKVCacheBlockQueue) -> list[int]:
    out: list[int] = []
    cur = q.fake_free_list_head.next_free_block
    while cur is not None and cur is not q.fake_free_list_tail:
        out.append(cur.block_id)
        cur = cur.next_free_block
    return out


def _make_real_raiden_connector() -> tuple[
    TPURaidenOffloadingConnector, TPURaidenOffloadingScheduler
]:
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched._wb_window_stale = False
    sched.config = SimpleNamespace(kv_group_configs=(), sync_load_budget_bytes=0)
    sched._raiden_manager = None  # type: ignore[assignment]
    conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    conn.connector_scheduler = sched
    return conn, sched


def test_arrival_touch_rotates_head_newest_and_notifies_writeback() -> None:
    blocks = _make_blocks(6)
    q = FreeKVCacheBlockQueue(blocks)
    q.remove(blocks[1])
    blocks[1].ref_cnt = 1
    # Also verify a referenced block with stale links is never rotated.
    blocks[3].ref_cnt = 1

    coord = SimpleNamespace(
        find_longest_cache_hit=lambda hashes, max_tok: (
            [[blocks[0], blocks[1], blocks[2], blocks[3]]],
            4096,
            0,
        )
    )
    kvm = _FakeKvm(
        enable_caching=True,
        block_pool=SimpleNamespace(free_block_queue=q),
        coordinator=coord,
    )
    conn, sched = _make_real_raiden_connector()
    req = _make_req(5120, 5)

    moved, draft_touched = touch_hbm_prefix(kvm, req, connector=conn)
    assert moved == 2
    assert draft_touched == 0
    assert sched._wb_window_stale is True
    assert _queue_ids(q) == [3, 4, 5, 2, 0]
    assert blocks[0].ref_cnt == 0 and blocks[2].ref_cnt == 0
    assert blocks[1].ref_cnt == 1 and blocks[3].ref_cnt == 1


def test_arrival_touch_preserves_segmented_slru_and_touches_draft_tail() -> None:
    blocks = _make_blocks(10)
    q = SegmentedFreeBlockQueue(
        blocks,
        num_pool_blocks=10,
        protect_hits=2,
        protected_frac=0.5,
        protect_prefix_blocks=0,
    )
    q.hits[0] = 2
    q.hits[1] = 2
    for b in (blocks[0], blocks[1]):
        q.remove(b)
    q.append_n([blocks[0], blocks[1]])
    assert q.protected_ids == {0, 1}

    slot_dir = DraftHbmSlotDirectory(
        capacity=8, sliding_window=4096, logical_block_tokens=1024
    )
    slot_dir.pin_request_window("init_a", [1, 2, 3, 4], window_start=0)
    slot_dir.unpin_request("init_a")
    slot_dir.pin_request_window("init_b", [5, 6, 7, 8], window_start=0)
    slot_dir.unpin_request("init_b")
    assert list(slot_dir._block_to_slot.keys())[:4] == [1, 2, 3, 4]

    guard = DraftSwaPrefixGuard(
        sliding_window=4096,
        logical_block_tokens=1024,
        hbm_slot_dir=slot_dir,
    )
    hit_chain = [blocks[0], blocks[1], blocks[2], blocks[3], blocks[4], blocks[5]]
    coord = SimpleNamespace(
        find_longest_cache_hit=lambda hashes, max_tok: ([hit_chain], 6144, 0)
    )
    kvm = _FakeKvm(
        enable_caching=True,
        block_pool=SimpleNamespace(free_block_queue=q),
        coordinator=coord,
    )
    _ATTACHED_PREFIX_GUARDS[kvm] = guard

    conn, sched = _make_real_raiden_connector()
    req = _make_req(6144, 6)
    moved, draft_touched = touch_hbm_prefix(kvm, req, connector=conn)

    assert moved == 6
    assert draft_touched == 4  # first_swa(6144, 4096, 1024) == 2 -> [2, 3, 4, 5]
    assert sched._wb_window_stale is True
    assert q.protected_ids == {0, 1}
    assert _queue_ids(q) == [6, 7, 8, 9, 5, 4, 3, 2, 1, 0]
    assert list(slot_dir._block_to_slot.keys()) == [1, 6, 7, 8, 2, 3, 4, 5]
    assert slot_dir.allocations == 8
    assert not slot_dir._req_pinned_blocks


def test_arrival_touch_skips_when_already_computed_or_caching_disabled() -> None:
    blocks = _make_blocks(4)
    q = FreeKVCacheBlockQueue(blocks)
    coord = SimpleNamespace(
        find_longest_cache_hit=lambda hashes, max_tok: ([blocks[:2]], 2048, 0)
    )
    kvm = _FakeKvm(
        enable_caching=True,
        block_pool=SimpleNamespace(free_block_queue=q),
        coordinator=coord,
    )
    conn, sched = _make_real_raiden_connector()
    res_computed = touch_hbm_prefix(
        kvm, _make_req(4096, 4, computed=1024), connector=conn
    )
    res_skip = touch_hbm_prefix(kvm, _make_req(4096, 4, skip=True), connector=conn)
    assert res_computed == (0, 0)
    assert res_skip == (0, 0)
    assert sched._wb_window_stale is False
    assert _queue_ids(q) == [0, 1, 2, 3]


def test_arrival_touch_forwards_reorder_through_multi_connector() -> None:
    conn, sched = _make_real_raiden_connector()
    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [object(), conn]
    blocks = _make_blocks(4)
    q = FreeKVCacheBlockQueue(blocks)
    coord = SimpleNamespace(
        find_longest_cache_hit=lambda hashes, max_tok: ([blocks[:2]], 2048, 0)
    )
    kvm = _FakeKvm(
        enable_caching=True,
        block_pool=SimpleNamespace(free_block_queue=q),
        coordinator=coord,
    )
    moved, _ = touch_hbm_prefix(kvm, _make_req(4096, 4), connector=multi)
    assert moved == 2
    assert sched._wb_window_stale is True


def test_arrival_touch_real_vllm_kv_cache_manager_and_scheduler_patch(
    monkeypatch,
) -> None:
    """End-to-end regression for P0-1: exercises the real vLLM 0.33
    KVCacheManager (3-tuple find_longest_cache_hit), real DraftSwaPrefixGuard,
    real TPUMultiConnector -> TPURaidenOffloadingScheduler, and Scheduler patch."""
    init_none_hash(sha256)
    block_tokens = 128
    spec = FullAttentionSpec(
        block_size=block_tokens,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.attn"], spec)],
    )
    mgr = KVCacheManager(
        kv_cfg,
        max_model_len=4096,
        scheduler_block_size=block_tokens,
        hash_block_size=block_tokens,
        enable_caching=True,
        use_eagle=False,
    )
    attach_draft_swa_prefix_guard(
        mgr, sliding_window=512, logical_block_tokens=block_tokens, hbm_slot_capacity=16
    )
    hasher = get_request_block_hasher(block_tokens, sha256)
    prompt = list(range(640))  # 5 full blocks
    req_a = Request(
        request_id="req-a",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )
    # Allocate & cache 4 prefix blocks for req-a, then free them so they sit
    # near the eviction head of the real free_block_queue.
    computed, _, _ = mgr.get_computed_blocks(req_a)
    allocated = mgr.allocate_slots(req_a, 512, new_computed_blocks=computed)
    assert allocated is not None
    cached_ids = [b.block_id for b in allocated.blocks[0]]
    mgr.free(req_a)
    assert all(mgr.block_pool.blocks[bid].ref_cnt == 0 for bid in cached_ids)

    # Allocate & free a cold request so cached_ids sit behind newer free blocks
    # (near the eviction head).
    req_cold = Request(
        request_id="req-cold",
        prompt_token_ids=list(range(10000, 10512)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )
    c_comp, _, _ = mgr.get_computed_blocks(req_cold)
    c_alloc = mgr.allocate_slots(req_cold, 512, new_computed_blocks=c_comp)
    assert c_alloc is not None
    mgr.free(req_cold)

    # Install arrival-touch on real vLLM Scheduler and invoke add_request for a
    # returning turn sharing prompt[:512].
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_add = Scheduler.add_request
    added: list[str] = []

    def _stub_add(self, request):
        added.append(request.request_id)

    monkeypatch.setattr(Scheduler, "add_request", _stub_add)
    monkeypatch.setattr(arrival_touch, "enabled", lambda: True)
    install_arrival_touch()

    conn, sched = _make_real_raiden_connector()
    multi = TPUMultiConnector.__new__(TPUMultiConnector)
    multi._connectors = [conn]
    fake_sched = SimpleNamespace(kv_cache_manager=mgr, connector=multi)
    num_free_before = mgr.block_pool.free_block_queue.num_free_blocks

    # A shorter request (513 tok -> first_swa=0) requires draft KV on block 0,
    # which was outside req_a's 640-tok SWA window (first_swa=1). DraftSWA guard
    # must suppress touching the unsafe prefix (0 blocks moved).
    req_short = Request(
        request_id="req-short",
        prompt_token_ids=prompt[:512] + [99999],
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )
    Scheduler.add_request(fake_sched, req_short)
    assert added == ["req-short"]
    assert sched._wb_window_stale is False
    assert mgr.block_pool.free_block_queue.num_free_blocks == num_free_before

    # A returning multi-turn request (712 tok -> first_swa=1) has valid draft
    # slots on cached blocks [1, 2, 3], so arrival-touch rotates all 4 HBM
    # prefix blocks head-newest and notifies write-back.
    req_b = Request(
        request_id="req-b",
        prompt_token_ids=prompt[:512] + list(range(50000, 50200)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=hasher,
    )
    Scheduler.add_request(fake_sched, req_b)

    assert added == ["req-short", "req-b"]
    assert sched._wb_window_stale is True
    assert mgr.block_pool.free_block_queue.num_free_blocks == num_free_before
    # Block 0 of cached_ids must now be the very last (newest MRU) free block.
    tail_ids = _queue_ids(mgr.block_pool.free_block_queue)[-len(cached_ids) :]
    assert tail_ids == list(reversed(cached_ids))
    assert all(mgr.block_pool.blocks[bid].ref_cnt == 0 for bid in cached_ids)
    # Restore original unbound method hygiene.
    monkeypatch.setattr(Scheduler, "add_request", orig_add)


def test_arrival_touch_env_var_ignored_for_compile_cache_key() -> None:
    assert "VLLM_TPU_ARRIVAL_TOUCH" in tpu_compiler._TPU_COMPILE_ENV_IGNORED


def test_arrival_touch_add_request_survives_touch_local_exception(
    monkeypatch, caplog
) -> None:
    """An exception inside touch_local_on_arrival must be logged and never
    crash Scheduler.add_request."""
    from vllm.v1.core.sched.scheduler import Scheduler

    added: list[str] = []

    def _stub_add(self, request):
        added.append(request.request_id)

    class _FailingToucher:
        def touch_local_on_arrival(
            self, request, num_local_tokens: int
        ) -> tuple[int, int]:
            raise RuntimeError("injected arrival-touch failure")

    monkeypatch.setattr(Scheduler, "add_request", _stub_add)
    monkeypatch.setattr(arrival_touch, "enabled", lambda: True)
    install_arrival_touch()

    kvm = _FakeKvm(
        enable_caching=True,
        block_pool=SimpleNamespace(free_block_queue=FreeKVCacheBlockQueue([])),
        coordinator=SimpleNamespace(find_longest_cache_hit=lambda _h, _n: ([], 0, 0)),
    )
    fake_sched = SimpleNamespace(kv_cache_manager=kvm, connector=_FailingToucher())
    req = SimpleNamespace(
        request_id="req-boom",
        num_tokens=512,
        num_prompt_tokens=512,
        num_computed_tokens=0,
        skip_reading_prefix_cache=False,
        block_hashes=[b"h0", b"h1"],
    )
    with caplog.at_level("ERROR"):
        Scheduler.add_request(fake_sched, req)

    assert added == ["req-boom"]
    assert "touch_local_on_arrival failed" in caplog.text
