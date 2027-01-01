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
"""Host-only tests for HybridStateRetention free-queue reordering and
cross-turn Mamba boundary + partial-tail LRU retention."""

import functools
import inspect
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from mamba_manager_test_utils import make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinatorNoPrefixCache,
    UnitaryKVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    get_mamba_prefill_checkpoint_position,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.core import hybrid_retention
from vllm_torchtpu.core.hybrid_retention import (
    _MIN_FORK_ANCHORS_KEPT,
    HybridRetentionMambaManager,
    HybridRetentionMambaSpec,
    HybridStateRetention,
    _ConvLRUEntry,
    _ForkLRUEntry,
    register_hybrid_retention_mamba_spec,
    retention_kv_cache_config,
    retention_wanted,
)
from vllm_torchtpu.core.scheduler_utils import is_waiting_status
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5.retention import SAFE_TAIL_OFFSET

# Every retention in this file runs with Qwen3.5's safe-tail offset (4).
_retention = functools.partial(HybridStateRetention, safe_tail_offset=SAFE_TAIL_OFFSET)

BS = 256  # attention / mamba block size
HB = 128  # hash block size (fine-grained partial hits)


def _attn_spec(block_size: int = BS) -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )


def _mamba_spec(block_size: int = BS) -> MambaSpec:
    return MambaSpec(
        block_size=block_size,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )


class SpecGroup(NamedTuple):
    spec: object
    group_ids: list
    manager_cls: type
    use_eagle: bool


class _Req(SimpleNamespace):
    """A Request stand-in with the attributes the retention reads: no
    shared-prefix junction unless a test sets one, and finished when freed."""

    def __init__(self, **attrs):
        attrs.setdefault("shared_prefix_boundary", 0)
        super().__init__(**attrs)

    def is_finished(self) -> bool:
        return True


class _FakeHybridCoordinator(HybridKVCacheCoordinator):
    """A HybridKVCacheCoordinator with only the attributes the retention
    reads (vLLM's constructor is not run), for tests whose managers and pool
    are stand-ins."""

    # vLLM derives it from the block sizes; 0 makes the retention use the
    # Mamba block size. The stand-ins set their own.
    _cache_hit_alignment_tokens = 0

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class Block:
    def __init__(self, bid, block_hash=None, is_null=False):
        self.block_id = bid
        self.block_hash = block_hash
        self.ref_cnt = 0
        self.is_null = is_null

    def __repr__(self):
        return f"B{self.block_id}"


class FreeQueue:
    def __init__(self):
        self.q = []

    def remove(self, b):
        self.q.remove(b)

    def append(self, b):
        self.q.append(b)

    def prepend_n(self, bs):
        self.q[:0] = bs

    def popleft_n(self, n):
        out = self.q[:n]
        del self.q[:n]
        return out


class Pool:
    num_hash_lookahead_tokens = 0

    def __init__(self):
        self.free_block_queue = FreeQueue()
        self.cached = {}  # (hash_idx, gid) -> block
        self.null = Block(-1, is_null=True)

    def get_num_free_blocks(self):
        return len(self.free_block_queue.q)

    def get_new_blocks(self, num_blocks):
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        ret = self.free_block_queue.popleft_n(num_blocks)
        for b in ret:
            assert b.ref_cnt == 0
            b.ref_cnt += 1
        return ret

    def touch(self, blocks):
        for b in blocks:
            if b.ref_cnt == 0 and not b.is_null:
                self.free_block_queue.remove(b)
            b.ref_cnt += 1

    def free_blocks(self, blocks):
        first, last = [], []
        for b in blocks:
            b.ref_cnt -= 1
            if b.ref_cnt == 0 and not b.is_null:
                (first if b.block_hash is None else last).append(b)
        self.free_block_queue.prepend_n(first)
        for b in last:
            self.free_block_queue.append(b)

    def reset_prefix_cache(self):
        return True


class _FakeRetentionMambaManager(HybridRetentionMambaManager):
    """A HybridRetentionMambaManager with only the attributes the retention
    reads (vLLM's constructor is not run): the type retention requires of the
    Mamba groups, for tests whose pool and hits are stand-ins."""

    def __init__(self, **attrs):
        self.retention = None
        self.drop_eagle_checkpoint_block = False
        self.dcp_world_size = 1
        self.pcp_world_size = 1
        self.cached_blocks_this_step = set()
        self.__dict__.update(attrs)


def _mamba_manager(**attrs):
    return _FakeRetentionMambaManager(**attrs)


def _no_blocks_needed(**kwargs):
    return 0


def _never_allocates(*args, **kwargs):
    return None


class FakeMambaManager:
    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        dcp_world_size=1,
        pcp_world_size=1,
    ):
        for fine_idx in range(min(max_length // HB, len(block_hashes)) - 1, -1, -1):
            found = [
                block_pool.cached.get((block_hashes[fine_idx], g))
                for g in kv_cache_group_ids
            ]
            if all(found):
                n = (fine_idx * HB) // BS
                return tuple([block_pool.null] * n + [b] for b in found), (
                    fine_idx + 1
                ) * HB
        return tuple([] for _ in kv_cache_group_ids), 0


class FakeAttnManager:
    pass


def _setup(
    prompt=1000,
    osl=600,
    mamba=True,
    max_conversations=None,
    bs=BS,
    max_pinned_blocks=None,
):
    pool = Pool()
    attn_mgr = SimpleNamespace(block_size=bs, req_to_blocks={}, dcp_world_size=1)
    mamba_mgr = _mamba_manager(block_size=bs, req_to_blocks={}, dcp_world_size=1)
    groups = [SpecGroup(_attn_spec(), [0], FakeAttnManager, False)]
    managers = [attn_mgr]
    if mamba:
        groups.append(SpecGroup(_mamba_spec(), [1], FakeMambaManager, False))
        managers.append(mamba_mgr)
    coord = _FakeHybridCoordinator(
        attention_groups=groups,
        single_type_managers=managers,
        block_pool=pool,
        _cache_hit_alignment_tokens=HB,
        scheduler_block_size=bs,
        get_num_blocks_to_allocate=_no_blocks_needed,
    )
    kvm = SimpleNamespace(
        coordinator=coord,
        enable_caching=True,
        watermark_blocks=0,
        allocate_slots=_never_allocates,
    )
    total = prompt + osl
    req = _Req(
        request_id="r",
        num_prompt_tokens=prompt,
        num_tokens=total,
        num_computed_tokens=total,
        block_hashes=list(range(total // HB)),
    )
    # Attention blocks: all full blocks hashed, owned by the request.
    attn = [Block(i, block_hash=("a", i)) for i in range(-(-total // bs))]
    for b in attn:
        b.ref_cnt = 1
    attn_mgr.req_to_blocks["r"] = attn
    # Boundary snapshot at floor128(prompt) (partial tail), already released.
    state = Block(100, block_hash=("s", prompt // HB - 1))
    pool.cached[(prompt // HB - 1, 1)] = state
    other = Block(200, block_hash=("x", 0))  # someone else's cached block
    pool.free_block_queue.q = [state, other]  # state is OLD (freed at prefill end)
    ret = _retention(
        kvm, max_conversations=max_conversations, max_pinned_blocks=max_pinned_blocks
    )
    return ret, pool, req, attn, state, other


def _scheduler_free(pool, attn):
    # vLLM frees a finished request's blocks tail-first (reversed).
    pool.free_blocks(list(reversed(attn)))


def test_disabled_without_mamba():
    r, *_ = _setup(mamba=False)
    assert not r.enabled


def test_spec_groups_are_found_by_type_not_by_name():
    lookalike = type("MambaSpec", (), {})  # vLLM's class name, not its class
    r, *_ = _setup()
    assert r.enabled and r.mamba_groups
    groups = r.coordinator.attention_groups
    groups[1] = groups[1]._replace(spec=lookalike())
    assert not _retention(r.kvm).enabled


def test_pin_then_release_puts_state_after_attention_and_demotes_output():
    r, pool, req, attn, state, other = _setup(prompt=1000, osl=600)
    r.pin_running([req])
    assert state.ref_cnt == 1 and state not in pool.free_block_queue.q
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    q = pool.free_block_queue.q
    # Hit = floor128(1000) = 896 -> attention blocks 0..3 needed (+1 eagle) ->
    # blocks >= 5 are unreachable output blocks and go to the head.
    hit_blocks = -(-896 // BS) + 1
    dead = attn[hit_blocks:]
    assert set(q[: len(dead)]) == set(dead) and len(dead) == 2
    assert q.index(other) < q.index(attn[0])
    # Cross-turn LRU keeps the boundary snapshot pinned until evicted.
    assert state.ref_cnt == 1 and state not in q
    r.evict_all_conversations()
    assert q[-1] is state  # snapshot is MRU: evicted after its attention blocks
    assert state.ref_cnt == 0


def test_unreleased_state_is_not_pinned_until_released():
    r, pool, req, attn, state, other = _setup()
    pool.free_block_queue.q.remove(state)
    state.ref_cnt = 1  # still owned (CoW retention / skipped-block not yet freed)
    r.pin_running([req])
    assert state.ref_cnt == 1 and "r" not in r._pinned
    pool.free_blocks([state])  # owner releases it
    r.pin_running([req])
    assert state.ref_cnt == 1 and "r" in r._pinned


def test_refresh_without_pin_moves_state_to_mru():
    r, pool, req, attn, state, other = _setup()
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    assert state.ref_cnt == 1 and state not in pool.free_block_queue.q
    r.evict_all_conversations()
    assert pool.free_block_queue.q[-1] is state


def test_prefilling_request_is_not_probed():
    r, pool, req, attn, state, other = _setup()
    req.num_computed_tokens = 500
    r.pin_running([req])
    assert state.ref_cnt == 0 and "r" not in r._missed


def test_junction_hit_does_not_demote():
    r, pool, req, attn, state, other = _setup(prompt=4000, osl=600)
    # Only an old shared-prefix junction state exists (at 512 tokens).
    pool.cached.clear()
    pool.free_block_queue.q.remove(state)
    junction = Block(300, block_hash=("j", 3))
    pool.cached[(3, 1)] = junction
    pool.free_block_queue.q.insert(0, junction)
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    q = pool.free_block_queue.q
    assert q[0] is junction  # untouched
    assert q[-1] is attn[0]  # attention order unchanged (tail-first free)


def test_missing_state_gives_up_after_bounded_probes():
    r, pool, req, attn, state, other = _setup()
    pool.cached.clear()
    for _ in range(10):
        r.pin_running([req])
    assert "r" in r._gave_up and r._missed["r"] == 3


def test_dense_retention_demotes_nothing():
    r, pool, req, attn, state, other = _setup(prompt=1000, osl=600)
    # A decode-time snapshot at the last full hash unit is cached too.
    last = len(req.block_hashes) - 1
    pool.cached[(last, 1)] = Block(400, block_hash=("s", last))
    pool.free_block_queue.q.append(pool.cached[(last, 1)])
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    q = pool.free_block_queue.q
    assert q.index(other) < min(q.index(b) for b in attn)


def test_pins_both_full_boundary_and_partial_tail_blocks():
    # BS=640, HB=128, prompt=800 -> full boundary at 640 (idx 4), partial tail at
    # 768 (idx 5).
    r, pool, req, attn, partial_state, other = _setup(prompt=800, osl=200, bs=640)
    full_state = Block(99, block_hash=("s_full", 640 // HB - 1))
    pool.cached[(640 // HB - 1, 1)] = full_state
    pool.free_block_queue.q.insert(0, full_state)

    # Suppose full_state is released at prefill end, while partial_state is held 1
    # step by CoW.
    pool.free_block_queue.q.remove(partial_state)
    partial_state.ref_cnt = 1

    r.pin_running([req])
    # full_state is pinned immediately; req stays in _pending_partial waiting for
    # partial_state.
    assert full_state.ref_cnt == 1 and full_state not in pool.free_block_queue.q
    assert "r" in r._pinned and "r" in r._pending_partial

    # Next step: CoW retention releases partial_state.
    pool.free_blocks([partial_state])
    r.pin_running([req])
    assert partial_state.ref_cnt == 1 and partial_state not in pool.free_block_queue.q
    assert r._pinned["r"][0] == [full_state, partial_state]
    assert "r" not in r._pending_partial

    # On request finish, both blocks transfer to _conv_lru (max 2 blocks).
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    assert full_state.ref_cnt == 1 and partial_state.ref_cnt == 1
    conv_entry = next(iter(r._conv_lru.values()))
    assert conv_entry.blocks == [full_state, partial_state]


def test_cross_turn_lru_replaces_old_turn_and_auto_evicts_on_get_new_blocks():
    r, pool, req1, attn1, state1, other = _setup(
        prompt=1000, osl=600, max_conversations=2
    )
    req1.request_id = "convA_turn1"
    r.coordinator.single_type_managers[0].req_to_blocks["convA_turn1"] = attn1

    r.pin_running([req1])
    snap1 = r.snapshot_attention_blocks(req1)
    _scheduler_free(pool, attn1)
    r.on_request_freed(req1, snap1)
    assert state1.ref_cnt == 1 and len(r._conv_lru) == 1

    # Turn 2 of convA finishes at a deeper boundary: state1 is unpinned, state2 is
    # retained.
    prompt2, total2 = 2000, 2400
    req2 = _Req(
        request_id="convA_turn2",
        num_prompt_tokens=prompt2,
        num_tokens=total2,
        num_computed_tokens=total2,
        block_hashes=list(range(total2 // HB)),
    )
    state2 = Block(102, block_hash=("s", prompt2 // HB - 1))
    pool.cached[(prompt2 // HB - 1, 1)] = state2
    pool.free_block_queue.q.append(state2)
    r.pin_running([req2])
    r.on_request_freed(req2, [])
    assert state1.ref_cnt == 0 and state1 in pool.free_block_queue.q
    assert state2.ref_cnt == 1 and len(r._conv_lru) == 1

    # Allocating all blocks in the pool (+1 for state2) automatically evicts
    # state2 from _conv_lru.
    total_available_with_lru = pool.get_num_free_blocks() + 1
    allocated = pool.get_new_blocks(total_available_with_lru)
    assert len(allocated) == total_available_with_lru
    assert len(r._conv_lru) == 0
    assert state2 in allocated


def test_safe_prompt_tail_offset_handles_qwen_think_4_token_overwrite():
    # prompt=3201 (3201 % 640 == 1 < 4): eff_prompt=3197 -> full=2560, fine=3072,
    # pre_full=1920.
    r, pool, req, attn, _, _ = _setup(prompt=3201, osl=200, bs=640)
    req.shared_prefix_boundary = 0
    pre_state = Block(301, block_hash=("s_pre", 1920 // HB - 1))
    full_state = Block(302, block_hash=("s_full", 2560 // HB - 1))
    fine_state = Block(303, block_hash=("s_fine", 3072 // HB - 1))
    pool.cached[(1920 // HB - 1, 1)] = pre_state
    pool.cached[(2560 // HB - 1, 1)] = full_state
    pool.cached[(3072 // HB - 1, 1)] = fine_state
    pool.free_block_queue.q.extend([pre_state, full_state, fine_state])

    # 1. Prefill split stops at pre_full=1920, then full=2560, then fine=3072.
    r.prepare_prefill_split(req, 0, 3201)
    assert req.shared_prefix_boundary == 1920
    assert r.adjust_prefill_split(req, 0, 3200) == 1920

    r.prepare_prefill_split(req, 1920, 1281)
    assert req.shared_prefix_boundary == 2560
    assert r.adjust_prefill_split(req, 1920, 1280) == 640

    assert r.adjust_prefill_split(req, 2560, 640) == 512  # 2560 -> 3072

    # 2. Pin running and release retains untainted full_state (2560) + fine_state (3072)
    #    in _conv_lru and pre_state (1920) in _fork_lru.
    r.pin_running([req])
    assert r._pinned["r"][0] == [full_state, fine_state]
    assert r._fork_pinned["r"][0] == [pre_state]

    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    assert full_state.ref_cnt == 1 and fine_state.ref_cnt == 1
    assert pre_state.ref_cnt == 1
    assert len(r._conv_lru) == 1 and len(r._fork_lru) == 1


def test_smart_fork_checkpoints_pre_final_block_and_promotes_root_anchor():
    r, pool, req1, attn1, _, _ = _setup(prompt=19900, osl=200, bs=640)
    req1.request_id = "req-0"
    r.coordinator.single_type_managers[0].req_to_blocks[req1.request_id] = attn1
    pre_19200 = Block(501, block_hash=("s", 19200 // HB - 1))
    full_19840 = Block(502, block_hash=("s", 19840 // HB - 1))
    pool.cached[(19200 // HB - 1, 1)] = pre_19200
    pool.cached[(19840 // HB - 1, 1)] = full_19840
    pool.free_block_queue.q.extend([pre_19200, full_19840])

    r.pin_running([req1])
    snap1 = r.snapshot_attention_blocks(req1)
    _scheduler_free(pool, attn1)
    r.on_request_freed(req1, snap1)
    assert pre_19200.ref_cnt == 1 and full_19840.ref_cnt == 1

    # When subagent_001 advances through turn1 and turn2, turn0's root full_19840
    # is promoted into _fork_lru rather than unpinned.
    for t_idx, prm in [(1, 21200), (2, 22500)]:
        tot = prm + 200
        req_t = _Req(
            request_id=f"req-{t_idx}",
            num_prompt_tokens=prm,
            num_tokens=tot,
            num_computed_tokens=tot,
            block_hashes=list(range(tot // HB)),
        )
        f640 = (prm // 640) * 640
        st = Block(510 + t_idx, block_hash=("s", f640 // HB - 1))
        pool.cached[(f640 // HB - 1, 1)] = st
        pool.free_block_queue.q.append(st)
        r.pin_running([req_t])
        r.on_request_freed(req_t, [])

    assert full_19840.ref_cnt == 1
    assert any(full_19840 in e.blocks for e in r._fork_lru.values())


def test_compact_prior_turn_retains_full_block_and_frees_partial_tail():
    # Turn 1 has full_state (640) + partial_state (768).
    r, pool, req1, attn1, partial1, _ = _setup(prompt=800, osl=200, bs=640)
    req1.request_id = "convB_turn1"
    r.coordinator.single_type_managers[0].req_to_blocks["convB_turn1"] = attn1
    full1 = Block(601, block_hash=("s_full1", 640 // HB - 1))
    pool.cached[(640 // HB - 1, 1)] = full1
    pool.free_block_queue.q.insert(0, full1)

    r.pin_running([req1])
    snap1 = r.snapshot_attention_blocks(req1)
    _scheduler_free(pool, attn1)
    r.on_request_freed(req1, snap1)
    assert full1.ref_cnt == 1 and partial1.ref_cnt == 1
    assert r.num_pinned_blocks() == 2

    # Turn 2 of convB finishes at 1440 (full2=1280, partial2=1408):
    # Turn 1 is compacted in-place -> partial1 is freed (ref_cnt=0), full1 stays
    # pinned (ref_cnt=1).
    prm2, tot2 = 1440, 1640
    req2 = _Req(
        request_id="convB_turn2",
        num_prompt_tokens=prm2,
        num_tokens=tot2,
        num_computed_tokens=tot2,
        block_hashes=list(range(tot2 // HB)),
    )
    full2 = Block(602, block_hash=("s_full2", 1280 // HB - 1))
    partial2 = Block(603, block_hash=("s_part2", 1408 // HB - 1))
    pool.cached[(1280 // HB - 1, 1)] = full2
    pool.cached[(1408 // HB - 1, 1)] = partial2
    pool.free_block_queue.q.extend([full2, partial2])

    r.pin_running([req2])
    r.on_request_freed(req2, [])
    assert partial1.ref_cnt == 0 and partial1 in pool.free_block_queue.q
    assert full1.ref_cnt == 1
    assert full2.ref_cnt == 1 and partial2.ref_cnt == 1
    assert r.num_pinned_blocks() == 3

    # Enforcing max_pinned_blocks=2 evicts the compacted prior-turn entry (full1) first,
    # keeping the active latest turn (full2, partial2) intact.
    r.max_pinned_blocks = 2
    r._enforce_pinned_block_cap()
    assert full1.ref_cnt == 0
    assert full2.ref_cnt == 1 and partial2.ref_cnt == 1
    assert r.num_pinned_blocks() == 2


# ---------------------------------------------------------------- fork
# candidate and fork key decisions use cache state only, never the request id.


def _fork_setup(prompt=6500, bs=640):
    r, pool, req, attn, _, _ = _setup(prompt=prompt, osl=200, bs=bs)
    req.shared_prefix_boundary = 0
    return r, pool, req, attn


def _req(rid, prompt, osl=200, hashes=None):
    tot = prompt + osl
    return _Req(
        request_id=rid,
        num_prompt_tokens=prompt,
        num_tokens=tot,
        num_computed_tokens=0,
        shared_prefix_boundary=0,
        block_hashes=list(hashes if hashes is not None else range(tot // HB)),
    )


def _finish(r, pool, req, states):
    """Run a request's lifecycle after prefill: its Mamba snapshots
    (``states``: token offset -> block) are cached and released, it decodes
    and finishes."""
    for off, blk in states.items():
        pool.cached[(req.block_hashes[off // HB - 1], 1)] = blk
        pool.free_block_queue.q.append(blk)
    req.num_computed_tokens = req.num_tokens
    req.is_finished = lambda: True
    r.pin_running([req])
    r.on_request_freed(req, [])


def _decisions_and_keys(rids):
    """Replay the same cache-state sequence with the given request ids:
    a cold root (prompt 6500), its continuation (extends the root's tail),
    a second request extending the root's tail, and a request that shares
    only the root's first 3840 tokens."""
    r, pool, _, _ = _fork_setup()
    out = []
    bid = iter(range(1000, 2000))

    root = _req(rids[0], 6500)
    out.append(r._is_fork_candidate(root, 0))
    r.prepare_prefill_split(root, 0, 6500)
    out.append(root.shared_prefix_boundary)
    _finish(
        r, pool, root, {o: Block(next(bid), block_hash=("s", o)) for o in (5760, 6400)}
    )

    cont = _req(rids[1], 8000)  # same prefix as root, more tokens
    out.append(r._is_fork_candidate(cont, 6400))
    sib = _req(rids[2], 9000)  # also extends root's tail (6400)
    out.append(r._is_fork_candidate(sib, 6400))
    hashes = list(range(30)) + [("other", i) for i in range(30, 60)]
    inner = _req(rids[3], 7300, hashes=hashes)
    out.append(r._is_fork_candidate(inner, 3840))
    for q, stops in ((cont, (7680, 7936)), (sib, (8960,))):
        out.append(r.prefill_checkpoint_stops(q, 6400))
        _finish(r, pool, q, {o: Block(next(bid), block_hash=("s", o)) for o in stops})
    return out, list(r._fork_lru.keys()), list(r._conv_lru.keys())


def test_fork_decisions_and_keys_independent_of_request_id_format():
    agentx_like = [
        "rootA_turn0",
        "rootA_turn1",
        "rootA::sa:subagent_001_103f4c24_turn0",
        "rootA::aux:001_turn0",
    ]
    generic = [
        "chatcmpl-1f0e6c5a",
        "chatcmpl-9b2d7e41",
        "chatcmpl-77aa0c13",
        "cmpl-0c4e8d2f-0",
    ]
    a = _decisions_and_keys(agentx_like)
    b = _decisions_and_keys(generic)
    assert a == b
    decisions, fork_keys, _ = a
    # cold root (start == 0): candidate, checkpoints pre_full = 6400 - 640.
    assert decisions[0] is True and decisions[1] == 5760
    # partial prefix hits (start > 0): not fork candidates.
    assert decisions[2:5] == [False, False, False]
    assert decisions[5] == [7680, 7936]
    assert decisions[6] == [8960]
    # Fork anchors are keyed by block hash: root's pre_full 5760 (idx 44)
    # and root's tail 6400 (idx 49), promoted from the conversation LRU once
    # it fell beyond keep_prior.
    assert fork_keys == [("fork_hash", 44, 44), ("fork_hash", 49, 49)]


def test_fork_decision_is_taken_at_first_chunk_and_dropped_at_finish():
    r, pool, _, _ = _fork_setup()
    req = _req("x", 6500)
    assert r._is_fork_candidate(req, 0) is True
    # Later chunks (start > 0) reuse the first-chunk decision.
    assert r._is_fork_candidate(req, 2560) is True
    assert r.prefill_checkpoint_stops(req, 2560)[0] == 5760
    # Preemption keeps it; finishing drops it.
    req.is_finished = lambda: False
    r.on_request_freed(req, [])
    assert r._fork_decision == {"x": True}
    req.is_finished = lambda: True
    r.on_request_freed(req, [])
    assert r._fork_decision == {}


def test_fork_candidate_off_without_smart_fork():
    r, pool, _, _ = _fork_setup()
    r.smart_fork = False
    assert r._is_fork_candidate(_req("y", 6500), 0) is False
    assert r._fork_decision == {}


class _GuardPool:
    num_gpu_blocks = 8000
    num_hash_lookahead_tokens = 0

    def __init__(self, free: int):
        self.free = free

    def get_num_free_blocks(self) -> int:
        return self.free

    def free_blocks(self, blocks) -> None:
        for b in blocks:
            b.ref_cnt -= 1
            if b.ref_cnt == 0:
                self.free += 1

    def get_new_blocks(self, num_blocks):
        assert num_blocks <= self.free
        self.free -= num_blocks
        return [SimpleNamespace(ref_cnt=1, is_null=False) for _ in range(num_blocks)]

    def reset_prefix_cache(self) -> bool:
        return True


class _GuardKVM:
    """KVCacheManager stand-in with vLLM's two allocate_slots refusals."""

    def __init__(self, free: int, need: int, watermark: int = 0):
        self.pool = _GuardPool(free)
        self.need = need
        self.mamba_mgr = _mamba_manager(block_size=640, cached_blocks_this_step=set())
        groups = [
            SimpleNamespace(spec=_attn_spec(640), group_ids=[0]),
            SimpleNamespace(spec=_mamba_spec(640), group_ids=[1]),
        ]
        self.coordinator = _FakeHybridCoordinator(
            attention_groups=groups,
            single_type_managers=[SimpleNamespace(block_size=640), self.mamba_mgr],
            block_pool=self.pool,
            scheduler_block_size=640,
            get_num_blocks_to_allocate=self._need,
        )
        self.enable_caching = True
        self.watermark_blocks = watermark
        self.calls = 0

    def _need(self, **kwargs) -> int:
        blocks = kwargs.get("new_computed_blocks") or ((), ())
        mamba = blocks[1] if len(blocks) > 1 else ()
        if mamba and mamba[-1].block_hash in self.mamba_mgr.cached_blocks_this_step:
            return self.pool.num_gpu_blocks + 1
        return self.need

    def allocate_slots(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        delay_cache_blocks=False,
        num_encoder_tokens=0,
        full_sequence_must_fit=False,
        reserved_blocks=0,
        has_scheduled_reqs=True,
        skip_zeroing_group_ids=(),
    ):
        """vLLM's signature, so a call can pass any argument by position."""
        self.calls += 1
        need = self.coordinator.get_num_blocks_to_allocate(
            new_computed_blocks=getattr(new_computed_blocks, "blocks", None)
        )
        # As vLLM: the watermark applies to a waiting or preempted request,
        # and only when another request is already scheduled.
        watermark = 0
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark = self.watermark_blocks
        if need + watermark > self.pool.get_num_free_blocks() - reserved_blocks:
            return None
        self.pool.free -= need
        return "blocks"


def _guarded(
    free: int,
    need: int,
    n_convs: int = 10,
    blocks_per_conv: int = 5,
    watermark: int = 0,
):
    kvm = _GuardKVM(free, need, watermark)
    ret = _retention(kvm, max_conversations=256)
    assert ret.enabled
    for i in range(n_convs):
        blocks = [
            SimpleNamespace(ref_cnt=1, is_null=False) for _ in range(blocks_per_conv)
        ]
        ret._conv_lru[("c", i)] = _ConvLRUEntry(
            conv_key=("c", i),
            req_id=f"r{i}",
            first_hash=None,
            boundary_idx=0,
            boundary_hash=None,
            blocks=blocks,
            hit=640,
        )
    return kvm, ret


def _waiting_req(request_id: str = "w") -> SimpleNamespace:
    return SimpleNamespace(request_id=request_id, status=RequestStatus.WAITING)


def test_retention_guard_keeps_lru_when_refused_by_inflight_reservation():
    kvm, ret = _guarded(free=7000, need=350)
    ret.begin_step()
    res = kvm.allocate_slots(
        _waiting_req(), 0, delay_cache_blocks=True, reserved_blocks=6900
    )
    assert res is None
    assert len(ret._conv_lru) == 10
    assert ret.alloc_none["inflight_reserve"] == 1
    assert ret.alloc_none_evicted["no_blocks"] == 0
    assert ret.step_waiting_none == ["inflight_reserve"]
    assert kvm.calls == 1


def test_retention_guard_evicts_only_the_shortfall():
    # 112 needed, 100 free: three 5-block conversations cover the 12 missing.
    kvm, ret = _guarded(free=100, need=112)
    ret.begin_step()
    assert kvm.allocate_slots(_waiting_req(), 640) == "blocks"
    assert len(ret._conv_lru) == 7
    assert ret.alloc_none_evicted["no_blocks"] == 3
    assert sum(ret.alloc_none.values()) == 0
    assert ret.step_admits == 1 and ret.step_async_admits == 0


def test_retention_guard_shortfall_then_reservation_stops_after_shortfall():
    kvm, ret = _guarded(free=100, need=112)
    ret.begin_step()
    res = kvm.allocate_slots(
        _waiting_req(), 0, delay_cache_blocks=True, reserved_blocks=50
    )
    assert res is None
    assert len(ret._conv_lru) == 7
    assert ret.alloc_none_evicted["no_blocks"] == 3
    assert ret.alloc_none["inflight_reserve"] == 1


def test_retention_guard_ignores_same_step_mamba_refusal():
    kvm, ret = _guarded(free=7000, need=10)
    mamba_block = SimpleNamespace(block_hash="h-mamba")
    kvm.mamba_mgr.cached_blocks_this_step.add("h-mamba")
    attn_block = SimpleNamespace(block_hash="h-attn")
    hit = SimpleNamespace(blocks=((attn_block,), (mamba_block,)))
    ret.begin_step()
    assert kvm.allocate_slots(_waiting_req(), 640, new_computed_blocks=hit) is None
    assert len(ret._conv_lru) == 10
    assert ret.alloc_none["same_step"] == 1
    assert ret.step_waiting_none == ["same_step"]


def test_guard_stand_in_takes_vllms_allocate_slots_arguments():
    vllm_params = inspect.signature(KVCacheManager.allocate_slots).parameters
    stand_in = inspect.signature(_GuardKVM.allocate_slots).parameters
    assert [(p.name, p.default) for p in stand_in.values()] == [
        (p.name, p.default) for p in vllm_params.values()
    ]


def _positional(request, num_new_tokens, **named) -> list:
    """allocate_slots arguments in vLLM's order, up to the last one named,
    with vLLM's defaults in between."""
    params = list(inspect.signature(KVCacheManager.allocate_slots).parameters.values())
    values = {"request": request, "num_new_tokens": num_new_tokens, **named}
    params = params[1:]  # self
    last = max(i for i, p in enumerate(params) if p.name in values)
    return [values.get(p.name, p.default) for p in params[: last + 1]]


@pytest.mark.parametrize("passed", ["by_keyword", "by_position"])
def test_retention_guard_reads_positional_arguments(passed):
    """The refusal reasons and the async admission come from the call's
    arguments however they are passed: new_computed_blocks (a same-step
    hit), delay_cache_blocks and reserved_blocks (the in-flight
    reservation)."""

    def call(kvm, request, num_new_tokens, **named):
        if passed == "by_keyword":
            return kvm.allocate_slots(request, num_new_tokens, **named)
        return kvm.allocate_slots(*_positional(request, num_new_tokens, **named))

    kvm, ret = _guarded(free=7000, need=10)
    kvm.mamba_mgr.cached_blocks_this_step.add("h-mamba")
    hit = SimpleNamespace(
        blocks=(
            (SimpleNamespace(block_hash="h-attn"),),
            (SimpleNamespace(block_hash="h-mamba"),),
        )
    )
    ret.begin_step()
    assert call(kvm, _waiting_req(), 640, new_computed_blocks=hit) is None
    assert ret.alloc_none["same_step"] == 1 and ret.alloc_none["no_blocks"] == 0

    kvm, ret = _guarded(free=7000, need=350)
    ret.begin_step()
    res = call(kvm, _waiting_req(), 0, delay_cache_blocks=True, reserved_blocks=6900)
    assert res is None
    assert ret.alloc_none["inflight_reserve"] == 1 and len(ret._conv_lru) == 10

    kvm, ret = _guarded(free=5, need=3, n_convs=0)
    ret.begin_step()
    assert call(kvm, _waiting_req(), 0, delay_cache_blocks=True) == "blocks"
    assert ret.step_admits == 1 and ret.step_async_admits == 1


@pytest.mark.parametrize("passed", ["by_keyword", "by_position"])
@pytest.mark.parametrize(
    ("status", "scheduled", "evicted"),
    [
        # 105 needed + 12 watermark, 100 free: four 5-block conversations.
        (RequestStatus.WAITING, True, 4),
        # No other request scheduled: no watermark, one conversation.
        (RequestStatus.WAITING, False, 1),
        # A running request never gets the watermark.
        (RequestStatus.RUNNING, True, 1),
    ],
    ids=["waiting-scheduled", "waiting-alone", "running"],
)
def test_retention_guard_evicts_for_the_watermark_as_vllm_applies_it(
    passed, status, scheduled, evicted
):
    """The shortfall the guard evicts for includes vLLM's watermark exactly
    when vLLM applies it: for a waiting request with has_scheduled_reqs."""
    kvm, ret = _guarded(free=100, need=105, watermark=12)
    request = SimpleNamespace(request_id="w", status=status)
    ret.begin_step()
    if passed == "by_keyword":
        res = kvm.allocate_slots(request, 640, has_scheduled_reqs=scheduled)
    else:
        res = kvm.allocate_slots(
            *_positional(request, 640, has_scheduled_reqs=scheduled)
        )
    assert res == "blocks"
    assert ret.alloc_none_evicted["no_blocks"] == evicted
    assert len(ret._conv_lru) == 10 - evicted
    assert sum(ret.alloc_none.values()) == 0


def test_retention_guard_counts_async_admission_and_running_refusals():
    kvm, ret = _guarded(free=5, need=3, n_convs=0)
    ret.begin_step()
    assert kvm.allocate_slots(_waiting_req(), 0, delay_cache_blocks=True) == "blocks"
    assert ret.step_admits == 1 and ret.step_async_admits == 1
    running = SimpleNamespace(request_id="r", status=RequestStatus.RUNNING)
    assert kvm.allocate_slots(running, 640) is None
    assert ret.alloc_none["no_blocks"] == 1
    # A running request's refusal does not end the waiting loop.
    assert ret.step_waiting_none == []


def _no_caching_kvm() -> SimpleNamespace:
    """A KVCacheManager stand-in without prefix caching, whose coordinator
    vLLM does not group by spec type."""
    return SimpleNamespace(
        enable_caching=False, coordinator=SimpleNamespace(block_pool=None)
    )


def test_retention_is_for_a_kv_producer():
    def cfg(role):
        kv = None if role is None else SimpleNamespace(kv_role=role)
        return SimpleNamespace(kv_transfer_config=kv)

    assert retention_wanted(cfg("kv_producer"))
    assert not retention_wanted(cfg("kv_consumer"))
    assert not retention_wanted(cfg("kv_both"))
    assert not retention_wanted(cfg(None))


def test_a_kv_transfer_config_without_kv_role_raises():
    """The role is read from vLLM's KVTransferConfig directly: a renamed
    field fails instead of reading as "not a producer"."""
    with pytest.raises(AttributeError, match="kv_role"):
        retention_wanted(SimpleNamespace(kv_transfer_config=SimpleNamespace()))


@pytest.mark.parametrize(
    ("owner", "field"),
    [
        ("kvm", "coordinator"),
        ("kvm", "enable_caching"),
        ("coordinator", "attention_groups"),
        ("coordinator", "block_pool"),
    ],
)
def test_a_missing_vllm_field_fails_at_construction(owner, field):
    """The constructor reads vLLM's KVCacheManager and hybrid coordinator
    fields directly, so a renamed one fails here instead of leaving retention
    off with nothing logged."""
    kvm = _GuardKVM(free=100, need=1)
    delattr(kvm if owner == "kvm" else kvm.coordinator, field)
    with pytest.raises(AttributeError, match=field):
        _retention(kvm, max_conversations=256)


@pytest.mark.parametrize("groups", ["attention_only", "no_prefix_caching"])
def test_retention_stays_off_where_vllm_has_no_hybrid_coordinator(groups):
    """vLLM's unitary coordinator (one spec type) and its coordinator without
    prefix caching have no attention_groups; retention is off with them and
    reads nothing more."""
    specs = [KVCacheGroupSpec(["full"], _attn_spec(_REAL_BS))]
    if groups == "no_prefix_caching":
        specs.append(KVCacheGroupSpec(["mamba"], _mamba_spec(_REAL_BS)))
    cfg = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=specs)
    kvm = KVCacheManager(
        retention_kv_cache_config(cfg),
        max_model_len=4096,
        scheduler_block_size=_REAL_BS,
        hash_block_size=_REAL_BS,
        enable_caching=groups == "attention_only",
    )
    expected = {
        "attention_only": UnitaryKVCacheCoordinator,
        "no_prefix_caching": KVCacheCoordinatorNoPrefixCache,
    }[groups]
    assert type(kvm.coordinator) is expected
    ret = _retention(kvm)
    assert not ret.enabled
    assert ret.block_pool is kvm.block_pool


def test_logs_through_vllm_torchtpus_logger():
    """As the other core/ modules do; the logger keeps the "vllm." name
    vLLM's logging configuration covers."""
    assert type(hybrid_retention.logger) is type(init_logger("probe"))
    assert hybrid_retention.logger.name == "vllm.vllm_torchtpu.core.hybrid_retention"


def test_default_bounds():
    ret = _retention(_no_caching_kvm())
    assert (ret.max_conversations, ret.max_pinned_blocks) == (96, 360)
    assert (ret.smart_fork, ret.safe_tail_offset) == (True, 4)
    assert ret._get_keep_prior_turns() == 1
    assert not ret.enabled


def test_only_waiting_and_preempted_requests_are_waiting():
    waiting = {s for s in RequestStatus if is_waiting_status(SimpleNamespace(status=s))}
    assert waiting == {RequestStatus.WAITING, RequestStatus.PREEMPTED}


_HOOK_TARGETS = [
    ("pool", "get_new_blocks", "BlockPool.get_new_blocks"),
    ("pool", "reset_prefix_cache", "BlockPool.reset_prefix_cache"),
    (
        "coordinator",
        "get_num_blocks_to_allocate",
        "KVCacheCoordinator.get_num_blocks_to_allocate",
    ),
    ("kvm", "allocate_slots", "KVCacheManager.allocate_slots"),
]


@pytest.mark.parametrize(
    ("owner", "missing", "named"), _HOOK_TARGETS, ids=[t[1] for t in _HOOK_TARGETS]
)
def test_missing_vllm_method_turns_retention_off_with_a_warning(
    monkeypatch, owner, missing, named
):
    warnings = []
    monkeypatch.setattr(
        hybrid_retention.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )
    kvm = _GuardKVM(free=100, need=1)
    owners = {
        "pool": kvm.pool,
        "coordinator": kvm.coordinator,
        "kvm": kvm,
    }
    setattr(owners[owner], missing, None)
    before = {(key, name): getattr(owners[key], name) for key, name, _ in _HOOK_TARGETS}
    ret = _retention(kvm, max_conversations=256)
    assert not ret.enabled
    assert len(warnings) == 1 and named in warnings[0]
    # Nothing is installed: every target keeps what it had, no guard or hook
    # marker is set, so no hook runs while retention is off.
    for (key, name), value in before.items():
        assert getattr(owners[key], name) == value, name
    for obj in owners.values():
        assert not getattr(obj, "_hybrid_retention_guarded", False)
    assert kvm.mamba_mgr.retention is None


def test_a_stock_mamba_manager_turns_retention_off_with_a_warning(monkeypatch):
    """Without HybridRetentionMambaManager on a Mamba group nothing records the
    partial-tail blocks, so retention stays off and installs nothing."""
    warnings = []
    monkeypatch.setattr(
        hybrid_retention.logger,
        "warning_once",
        lambda msg, *args: warnings.append(msg % args),
    )
    kvm = _GuardKVM(free=100, need=1)
    kvm.coordinator.single_type_managers[1] = SimpleNamespace(block_size=640)
    pool_get = kvm.pool.get_new_blocks
    ret = _retention(kvm)
    assert not ret.enabled
    assert len(warnings) == 1
    assert "groups 1 do not use HybridRetentionMambaManager" in warnings[0]
    assert kvm.pool.get_new_blocks == pool_get
    assert not getattr(kvm.pool, "_hybrid_retention_guarded", False)


def test_retention_kv_cache_config_swaps_only_align_mamba_specs():
    groups = [
        KVCacheGroupSpec(["full"], _attn_spec()),
        KVCacheGroupSpec(["mamba"], _mamba_spec()),
        KVCacheGroupSpec(
            ["mamba_none"],
            MambaSpec(block_size=BS, shapes=(1, 1), dtypes=(torch.float32,)),
        ),
    ]
    cfg = KVCacheConfig(num_blocks=10, kv_cache_tensors=[], kv_cache_groups=groups)
    out = retention_kv_cache_config(cfg)
    assert [type(g.kv_cache_spec) for g in out.kv_cache_groups] == [
        FullAttentionSpec,
        HybridRetentionMambaSpec,
        MambaSpec,
    ]
    # Same fields (the workers' MambaSpec describes the same memory), and the
    # caller's config is left as it was.
    retained = out.kv_cache_groups[1].kv_cache_spec
    assert vars(retained) == vars(groups[1].kv_cache_spec)
    assert type(cfg.kv_cache_groups[1].kv_cache_spec) is MambaSpec
    assert out.num_blocks == cfg.num_blocks
    assert KVCacheSpecRegistry.get_manager_class(retained) is (
        HybridRetentionMambaManager
    )
    assert KVCacheSpecRegistry.get_uniform_type_base_spec(retained) is MambaSpec


def test_safe_tail_offset_is_required():
    """The offset is the model's chat template's, so a caller must name it."""
    kvm = _no_caching_kvm()
    with pytest.raises(TypeError, match="safe_tail_offset"):
        HybridStateRetention(kvm)
    assert HybridStateRetention(kvm, safe_tail_offset=0).safe_tail_offset == 0


def test_compacted_prior_turn_is_evicted_before_the_oldest_conversation():
    kvm, ret = _guarded(free=100, need=1, n_convs=2)
    newer = ("c", 1)
    ret._conv_lru[newer] = ret._conv_lru[newer]._replace(is_prior=True)
    assert ret.evict_oldest_conversation()
    assert list(ret._conv_lru) == [("c", 0)]


# ---------------------------------------------- the pinned vLLM's own classes

_REAL_BS = 16


@pytest.fixture(autouse=True)
def _retention_spec_registered():
    """Registers HybridRetentionMambaSpec as TpuPlatform does. vLLM's built-in
    specs are loaded first: a registration into the empty registry would keep
    them from ever loading. Registering twice is a no-op. Also sets the block
    hash seed the requests below hash with."""
    KVCacheSpecRegistry.get_manager_class(_attn_spec())
    register_hybrid_retention_mamba_spec()
    init_none_hash(sha256)


def _vllm_manager(
    block: int,
    hash_block: int,
    num_blocks: int,
    max_model_len: int,
    *,
    retention: bool = True,
    drop: bool = False,
    checkpoint_blocks: int = 0,
    lookahead: int = 0,
    retention_interval: int | None = None,
) -> KVCacheManager:
    """vLLM's hybrid KVCacheManager: a full-attention group and an align-mode
    Mamba group of ``block`` tokens, hashed every ``hash_block`` tokens, with
    the EAGLE block drop on or off (``drop``), ``lookahead`` hash lookahead
    tokens and ``checkpoint_blocks`` prefill checkpoint blocks; built from
    retention_kv_cache_config() when ``retention``.

    mamba_manager_test_utils.make_kv_cache_manager builds vLLM's stock
    MambaSpec with a prefill checkpoint block and KV cache events; the
    retention needs its own spec and geometries without either."""
    mamba = MambaSpec(
        block_size=block,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_prefill_checkpoint_blocks=checkpoint_blocks,
        prefill_checkpoint_alignment=1 if checkpoint_blocks else None,
    )
    cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], _attn_spec(block), is_eagle_group=drop),
            KVCacheGroupSpec(["mamba"], mamba),
        ],
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        retention_kv_cache_config(cfg) if retention else cfg,
        max_model_len=max_model_len,
        scheduler_block_size=block,
        hash_block_size=hash_block,
        enable_caching=True,
        use_eagle=drop,
        num_hash_lookahead_tokens=lookahead,
    )


def _real_manager(num_blocks: int, retention: bool = True) -> KVCacheManager:
    """Hash block = Mamba block, vLLM's default retention interval."""
    return _vllm_manager(_REAL_BS, _REAL_BS, num_blocks, 4096, retention=retention)


def _run_turn(mgr, ret, request_id: str, prompt, decode_tokens: int):
    """Prefill ``prompt`` in block-aligned chunks, as the scheduler splits an
    align-mode prompt, decode, then free the request the way the scheduler
    does. Each allocation is its own step, opened with ``new_step_starts`` as
    ``Scheduler.schedule`` opens every step: vLLM's MambaManager and the TPU
    same-step prefix-hit patch (installed process-wide once a test activates
    the platform) both hide blocks cached in the current step until the next
    one starts. With a retention, its hooks run where the scheduler calls them
    (``pin_running`` once the first decode step released the boundary state,
    ``on_request_freed`` after the free). Returns the boundary state block."""
    req = make_request(request_id, prompt, _REAL_BS)
    boundary = (len(prompt) // _REAL_BS) * _REAL_BS
    for chunk in (boundary, len(prompt) - boundary):
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, chunk) is not None
        req.num_computed_tokens += chunk
    mamba_blocks = mgr.coordinator.single_type_managers[1].req_to_blocks[request_id]
    state = mamba_blocks[boundary // _REAL_BS - 1]
    assert state.block_hash is not None
    for i in range(decode_tokens):
        req.append_output_token_ids(5000 + i)
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
        if i == 0 and ret is not None:
            ret.pin_running([req])
    attn = None if ret is None else ret.snapshot_attention_blocks(req)
    mgr.free(req)
    if ret is not None:
        ret.on_request_freed(req, attn)
    return state


def _first_cached_free_block(pool):
    """(position, block) of the first free block that still holds a cached
    prefix: the next one an allocation from the free queue evicts."""
    queue = pool.free_block_queue
    block = queue.fake_free_list_head.next_free_block
    position = 0
    while block is not queue.fake_free_list_tail:
        if block.block_hash is not None:
            return position, block
        block = block.next_free_block
        position += 1
    raise AssertionError("no free block holds a cached prefix")


def _evict_one_and_look_up(mgr, prompt):
    """Allocate every free block up to and including the first one holding a
    cached prefix, free them again, and look up a request that shares only
    ``prompt``. Returns the evicted block and the lookup."""
    pool = mgr.block_pool
    position, victim = _first_cached_free_block(pool)
    pool.free_blocks(pool.get_new_blocks(position + 1))
    nxt = make_request("next", prompt + list(range(7000, 7020)), _REAL_BS)
    mgr.new_step_starts()
    return victim, nxt, mgr.get_computed_blocks(nxt)


def test_retention_on_the_pinned_vllm_kv_cache_manager():
    """On vLLM's own KVCacheManager, MambaManager and BlockPool: allocation
    pressure that evicts the released boundary state without retention leaves
    it pinned with retention, so the next turn hits at it; under full pressure
    the pool guard gives it up, and the reset guard lets vLLM's reset run."""
    prompt = list(range(1000, 1088))

    # Without retention the boundary state, released at the first decode step,
    # is the oldest cached free block: the first one pressure evicts.
    control = _real_manager(48, retention=False)
    assert type(control.coordinator.single_type_managers[1]) is MambaManager
    state = _run_turn(control, None, "turn0", prompt, decode_tokens=40)
    victim, _, (_, hit, _) = _evict_one_and_look_up(control, prompt)
    assert victim is state and hit == 0

    mgr = _real_manager(48)
    pool = mgr.block_pool
    ret = _retention(mgr)
    state = _run_turn(mgr, ret, "turn0", prompt, decode_tokens=40)
    victim, nxt, (blocks, hit, _) = _evict_one_and_look_up(mgr, prompt)
    # The same pressure leaves the pinned state, and the next turn's hit ends
    # on it (BlockPool.touch took the flat block list).
    assert hit == 80 and victim is not state
    assert blocks.blocks[1][-1] is state
    assert state.ref_cnt == 1 and ret.num_pinned_blocks() == 1
    assert [e.blocks for e in ret._conv_lru.values()] == [[state]]
    # vLLM built the Mamba group's manager from the registered spec, and the
    # guards wrap vLLM's own instances.
    mamba = mgr.coordinator.single_type_managers[1]
    assert type(mamba) is HybridRetentionMambaManager and mamba.retention is ret
    for owner, name in (
        (pool, "get_new_blocks"),
        (pool, "reset_prefix_cache"),
        (mgr.coordinator, "get_num_blocks_to_allocate"),
        (mgr, "allocate_slots"),
    ):
        assert name in vars(owner), name

    # Full pressure: the get_new_blocks guard evicts the retained entry so a
    # request for every block, the pinned one included, succeeds.
    need = pool.get_num_free_blocks() + 1
    taken = pool.get_new_blocks(need)
    assert len(taken) == need
    assert ret.num_pinned_blocks() == 0 and not ret._conv_lru
    pool.free_blocks(taken)
    assert mgr.get_computed_blocks(nxt)[1] == 0

    # A retained entry holds a block, which vLLM's reset refuses; the reset
    # guard evicts every retained entry first.
    _run_turn(mgr, ret, "other", list(range(3000, 3088)), decode_tokens=4)
    assert ret.num_pinned_blocks() == 1
    assert mgr.reset_prefix_cache()
    assert ret.num_pinned_blocks() == 0 and not ret._conv_lru


# ------------------------------------------- the review's semantics fixes


class _Tail(NamedTuple):
    eff: int
    fine: int
    full: int
    fork: int


def _tail(prompt: int, drop: bool, bs: int, hb: int = HB, lookahead: int = 0) -> _Tail:
    """The checkpoints the retention should use, derived here from vLLM's
    get_mamba_prefill_checkpoint_position (not from the module under test):
    the safe prompt drops the last SAFE_TAIL_OFFSET tokens when a longer
    prompt ends that close above a hash or Mamba block boundary; the hash-block
    checkpoint is vLLM's own unless that covers a token past the safe prompt."""

    def pos(n: int, unit: int) -> int:
        return get_mamba_prefill_checkpoint_position(n, unit, drop, lookahead)

    in_window = prompt % hb < SAFE_TAIL_OFFSET or prompt % bs < SAFE_TAIL_OFFSET
    eff = (
        prompt - SAFE_TAIL_OFFSET if in_window and prompt > SAFE_TAIL_OFFSET else prompt
    )
    raw_fine = pos(prompt, hb)
    fine = raw_fine if raw_fine <= eff else pos(eff, hb)
    full = pos(eff, bs)
    return _Tail(eff, fine, full, full - bs)


def test_retention_guard_skips_eviction_that_cannot_cover_the_shortfall():
    # 200 needed, 100 free, 50 retained: evicting every entry still leaves the
    # request refused, so nothing is evicted.
    kvm, ret = _guarded(free=100, need=200)
    ret.begin_step()
    assert kvm.allocate_slots(_waiting_req(), 640) is None
    assert len(ret._conv_lru) == 10 and ret.num_pinned_blocks() == 50
    assert ret.alloc_none == {**dict.fromkeys(ret.alloc_none, 0), "no_blocks": 1}
    assert ret.alloc_none_evicted["no_blocks"] == 0
    # 150 needed: the 50 retained blocks cover the shortfall, so all go.
    kvm.need = 150
    assert kvm.allocate_slots(_waiting_req(), 640) == "blocks"
    assert not ret._conv_lru and ret.alloc_none_evicted["no_blocks"] == 10


def test_retention_guard_counts_only_blocks_a_release_would_free():
    # 100 free and 50 retained, but a request also holds the blocks of the 6
    # newest entries: releasing every pin frees only 20 blocks. 130 needed is
    # out of reach, so nothing is evicted; 120 needed is covered by the 4
    # oldest entries, which go, and the request is admitted.
    kvm, ret = _guarded(free=100, need=130)
    for key in list(ret._conv_lru)[4:]:
        for b in ret._conv_lru[key].blocks:
            b.ref_cnt = 2
    assert ret.num_pinned_blocks() == 50 and ret._num_releasable_blocks() == 20
    ret.begin_step()
    assert kvm.allocate_slots(_waiting_req(), 640) is None
    assert len(ret._conv_lru) == 10 and ret.alloc_none_evicted["no_blocks"] == 0
    kvm.need = 120
    assert kvm.allocate_slots(_waiting_req(), 640) == "blocks"
    assert list(ret._conv_lru) == [("c", i) for i in range(4, 10)]
    assert ret.alloc_none_evicted["no_blocks"] == 4


def _running_pin(ret, rid: str, n: int) -> list:
    blocks = [SimpleNamespace(ref_cnt=1, is_null=False) for _ in range(n)]
    ret._pinned[rid] = (blocks, 640)
    return blocks


def test_retention_guard_releases_running_pins_before_a_refusal():
    # No retained entry is left, and the 5 blocks a running request's pin
    # holds cover the 3 missing: the pin is released instead of a refusal.
    kvm, ret = _guarded(free=100, need=103, n_convs=0)
    blocks = _running_pin(ret, "a", 5)
    ret.begin_step()
    assert kvm.allocate_slots(_waiting_req(), 640) == "blocks"
    assert not ret._pinned and "a" in ret._gave_up
    assert all(b.ref_cnt == 0 for b in blocks)
    assert ret.alloc_none_evicted["no_blocks"] == 1
    # Retained entries go before running pins.
    kvm, ret = _guarded(free=100, need=103, n_convs=1)
    _running_pin(ret, "a", 5)
    assert kvm.allocate_slots(_waiting_req(), 640) == "blocks"
    assert not ret._conv_lru and list(ret._pinned) == ["a"]


def test_pool_guard_releases_running_pins():
    kvm, ret = _guarded(free=100, need=1, n_convs=0)
    _running_pin(ret, "a", 5)
    assert ret.num_pinned_blocks() == 5
    assert len(kvm.pool.get_new_blocks(105)) == 105
    assert not ret._pinned and ret.num_pinned_blocks() == 0


def test_guards_release_fork_checkpoints_before_lookup_junctions():
    # Two running requests hold a fork-checkpoint pin and a lookup-junction
    # pin each, and one a snapshot pin. A shortage of 3 blocks releases both
    # fork checkpoints, then the older request's junction; the newer
    # request's junction and the snapshot stay.
    kvm, ret = _guarded(free=100, need=1, n_convs=0)
    _running_pin(ret, "a", 1)
    for rid in ("a", "b"):
        ret._fork_pinned[rid] = ([SimpleNamespace(ref_cnt=1, is_null=False)], 512)
        ret._junction_pinned[rid] = (
            [SimpleNamespace(ref_cnt=1, is_null=False)],
            128,
        )
    assert ret.num_pinned_blocks() == 5
    assert len(kvm.pool.get_new_blocks(103)) == 103
    assert not ret._fork_pinned and list(ret._junction_pinned) == ["b"]
    assert list(ret._pinned) == ["a"] and ret.num_pinned_blocks() == 2


def test_running_pins_count_against_the_cap():
    # A retained conversation fills the 1-block cap; pinning a running
    # request's released boundary state evicts it to make room.
    r, pool, req, attn, state, _ = _setup(max_pinned_blocks=1)
    old = Block(900, block_hash=("old", 0))
    old.ref_cnt = 1
    r._conv_lru[("c", 0)] = _ConvLRUEntry(
        conv_key=("c", 0),
        req_id="old",
        first_hash=None,
        boundary_idx=0,
        boundary_hash=None,
        blocks=[old],
        hit=128,
    )
    r.pin_running([req])
    assert r._pinned["r"][0] == [state] and state.ref_cnt == 1
    assert not r._conv_lru and old.ref_cnt == 0
    assert r.num_pinned_blocks() == 1


def test_running_pin_waits_for_room_under_the_cap():
    # Two running requests, each with a released boundary state, and a
    # 1-block cap: the second is not pinned, and gives up after three tries.
    r, pool, req, attn, state, _ = _setup(max_pinned_blocks=1)
    req2 = _Req(**{**vars(req), "request_id": "r2"})
    req2.block_hashes = [("r2", i) for i in range(len(req.block_hashes))]
    state2 = Block(101, block_hash=("s2", 0))
    pool.cached[(req2.block_hashes[1000 // HB - 1], 1)] = state2
    pool.free_block_queue.q.append(state2)
    for _ in range(3):
        r.pin_running([req, req2])
    assert list(r._pinned) == ["r"] and state2.ref_cnt == 0
    assert r.num_pinned_blocks() == 1 and "r2" in r._gave_up


def test_max_pinned_blocks_zero_keeps_nothing():
    r, pool, req, attn, state, _ = _setup(max_pinned_blocks=0)
    r.pin_running([req])
    assert not r._pinned and state.ref_cnt == 0
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    assert not r._conv_lru and not r._fork_lru
    assert state.ref_cnt == 0 and r.num_pinned_blocks() == 0
    assert r._n_conv_retained == 0 and r._n_fork_retained == 0


def test_lowering_the_cap_to_zero_evicts_every_retained_entry():
    kvm, ret = _guarded(free=100, need=1, n_convs=3)
    ret.max_pinned_blocks = 0
    ret._enforce_pinned_block_cap()
    assert not ret._conv_lru and ret.num_pinned_blocks() == 0


@pytest.mark.parametrize(
    ("anchors", "evicted"),
    [(_MIN_FORK_ANCHORS_KEPT + 1, "oldest anchor"), (_MIN_FORK_ANCHORS_KEPT, "conv")],
)
def test_the_cap_keeps_the_newest_fork_anchors_before_a_conversation(anchors, evicted):
    """Over the pinned block cap, fork anchors beyond the newest
    _MIN_FORK_ANCHORS_KEPT go before a latest-turn conversation entry; at
    that count the conversation entry goes first."""
    kvm, ret = _guarded(free=100, need=1, n_convs=1, blocks_per_conv=1)
    for i in range(anchors):
        ret._fork_lru[("f", i)] = _ForkLRUEntry(
            fork_key=("f", i),
            req_id=f"f{i}",
            boundary_idx=0,
            boundary_hash=None,
            blocks=[SimpleNamespace(ref_cnt=1, is_null=False)],
            hit=640,
        )
    assert ret.num_pinned_blocks() == anchors + 1
    ret.max_pinned_blocks = anchors
    ret._enforce_pinned_block_cap()
    assert ret.num_pinned_blocks() == anchors
    if evicted == "conv":
        assert not ret._conv_lru
        assert list(ret._fork_lru) == [("f", i) for i in range(anchors)]
    else:
        assert list(ret._conv_lru) == [("c", 0)]
        assert list(ret._fork_lru) == [("f", i) for i in range(1, anchors)]


def test_fork_checkpoint_is_not_taken_as_this_turns_boundary():
    # prompt 3201, safe prompt 3197 (EAGLE block drop off): full boundary 2560,
    # fork checkpoint 1920. Only the fork checkpoint is cached: it is kept as
    # a fork anchor, not as this turn's conversation entry.
    r, pool, req, attn, raw_tail, _ = _setup(prompt=3201, osl=200, bs=640)
    del pool.cached[(3201 // HB - 1, 1)]
    pool.free_block_queue.remove(raw_tail)
    tail = _tail(3201, drop=False, bs=640)
    assert (tail.eff, tail.full, tail.fork) == (3197, 2560, 1920)
    fork = Block(301, block_hash=("s_fork", 1920 // HB - 1))
    pool.cached[(1920 // HB - 1, 1)] = fork
    pool.free_block_queue.q.append(fork)
    assert not r._is_own_boundary(req, 1920)
    assert r._probe_own(req)[:2] == ([], 0)
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    assert not r._conv_lru
    assert [(e.hit, e.blocks) for e in r._fork_lru.values()] == [(1920, [fork])]
    assert fork.ref_cnt == 1


@pytest.mark.parametrize("drop", [False, True], ids=["drop_off", "drop_on"])
def test_prompt_tail_is_vllms_checkpoint_position(drop):
    """prompt_tail gives vLLM's checkpoint positions (with the safe prompt
    where vLLM's own covers a rewritten token), for every prompt length up to
    8 Mamba blocks, with the EAGLE block drop off and on."""
    r, *_ = _setup(prompt=1000, osl=0, bs=640)
    r.coordinator.single_type_managers[1].drop_eagle_checkpoint_block = drop
    for prompt in range(1, 8 * 640 + 1):
        got = r.prompt_tail(prompt)
        want = _tail(prompt, drop, bs=640)
        assert (got.eff, got.fine, got.full, got.fork) == want, prompt


@pytest.mark.parametrize("drop", [False, True], ids=["drop_off", "drop_on"])
def test_own_boundary_rule_separates_own_checkpoints_from_the_fork(drop):
    """For every prompt length from 2 to 8 Mamba blocks, this turn's full and
    fine checkpoints count as its own and its fork checkpoint does not."""
    r, *_ = _setup(prompt=1000, osl=0, bs=640)
    r.coordinator.single_type_managers[1].drop_eagle_checkpoint_block = drop
    for prompt in range(2 * 640, 8 * 640 + 1):
        tail = _tail(prompt, drop, bs=640)
        req = SimpleNamespace(num_prompt_tokens=prompt)
        if tail.full >= 640:
            assert r._is_own_boundary(req, tail.full), prompt
        assert r._is_own_boundary(req, tail.fine), prompt
        assert not r._is_own_boundary(req, tail.fork), prompt
        assert tail.fork <= prompt - SAFE_TAIL_OFFSET - (2 if drop else 1) * 640


# (EAGLE block drop, prompt, full boundary, partial tail). With the drop on,
# 2200 tokens checkpoint at 2048 and keep the full block at 1280, one Mamba
# block below the block 2048 ends in.
@pytest.mark.parametrize(
    ("drop", "prompt", "full_at", "tail_at"),
    [(False, 800, 640, 768), (True, 2200, 1280, 2048)],
    ids=["drop_off", "drop_on"],
)
def test_promoted_root_anchor_has_the_key_of_a_fork_anchor_at_its_boundary(
    drop, prompt, full_at, tail_at
):
    # A root turn with a partial tail.
    r, pool, req, attn, raw_tail, _ = _setup(prompt=prompt, osl=200, bs=640)
    r.coordinator.single_type_managers[1].drop_eagle_checkpoint_block = drop
    assert (_tail(prompt, drop, bs=640).full, _tail(prompt, drop, bs=640).fine) == (
        full_at,
        tail_at,
    )
    del pool.cached[(prompt // HB - 1, 1)]
    pool.free_block_queue.remove(raw_tail)
    full = Block(601, block_hash=("s_full", full_at // HB - 1))
    partial = Block(602, block_hash=("s_tail", tail_at // HB - 1))
    pool.cached[(full_at // HB - 1, 1)] = full
    pool.cached[(tail_at // HB - 1, 1)] = partial
    pool.free_block_queue.q[:0] = [full, partial]
    r.pin_running([req])
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    (entry,) = r._conv_lru.values()
    assert (entry.hit, entry.is_root, entry.full_blocks) == (tail_at, True, (full,))
    del r._conv_lru[entry.conv_key]
    assert r._promote_entry_to_fork_lru(entry)
    # The key a sibling's fork anchor at the same boundary gets.
    idx = full_at // HB - 1
    sibling_key = ("fork_hash", idx, req.block_hashes[idx])
    assert list(r._fork_lru) == [sibling_key]
    assert (entry.full_hit, entry.full_boundary_hash) == (full_at, sibling_key[2])
    assert r._fork_lru[sibling_key].blocks == [full] and partial.ref_cnt == 0
    # ... so a sibling's anchor at that boundary replaces the promoted one.
    sibling = SimpleNamespace(request_id="sib", block_hashes=req.block_hashes)
    sibling_state = Block(700, block_hash=("s_sib", idx))
    pool.free_block_queue.q.append(sibling_state)
    r._store_in_fork_lru(sibling, [sibling_state], full_at)
    assert list(r._fork_lru) == [sibling_key]
    assert r._fork_lru[sibling_key].blocks == [sibling_state]
    assert full.ref_cnt == 0 and sibling_state.ref_cnt == 1


# ---------------------------- vLLM's MambaManager with a finer hash block

_FINE_BS = 64  # Mamba and attention block
_FINE_HB = 16  # hash block


def _fine_manager(
    drop: bool,
    retention: bool = True,
    checkpoint_blocks: int = 0,
    lookahead: int = 0,
) -> KVCacheManager:
    """Hash blocks finer than the Mamba block and
    ``--prefix-cache-retention-interval 0`` (vLLM runs a hash lookahead only
    with the EAGLE block drop off)."""
    mgr = _vllm_manager(
        _FINE_BS,
        _FINE_HB,
        400,
        8192,
        retention=retention,
        drop=drop,
        checkpoint_blocks=checkpoint_blocks,
        lookahead=lookahead,
        retention_interval=0,
    )
    assert mgr.coordinator.single_type_managers[1].drop_eagle_checkpoint_block is drop
    assert mgr.block_pool.num_hash_lookahead_tokens == lookahead
    return mgr


def _fine_request(request_id: str, token_ids, lookahead: int = 0) -> Request:
    return make_request(request_id, list(token_ids), _FINE_HB, lookahead)


def _prefill(mgr, ret, req, budget: int = 128) -> tuple[set, list]:
    """Prefill ``req`` in chunks the way vLLM's align-mode split ends them: at
    most ``budget`` tokens, block-aligned unless it is the last chunk, and
    stopped at vLLM's own tail checkpoint and at a block-floored junction;
    with a retention, its ``prepare_prefill_split`` runs before the split and
    its ``adjust_prefill_split`` after it, as the pipeline chunk scheduler
    calls them. Returns (retention stops seen, chunk ends)."""
    prompt = req.num_prompt_tokens
    mamba = mgr.coordinator.single_type_managers[1]
    vllm_tail = get_mamba_prefill_checkpoint_position(
        prompt,
        _FINE_HB,
        mamba.drop_eagle_checkpoint_block,
        mgr.block_pool.num_hash_lookahead_tokens,
    )
    stops_seen: set = set()
    ends = []
    start = req.num_computed_tokens
    while start < prompt:
        n = prompt - start
        if ret is not None:
            ret.prepare_prefill_split(req, start, n)
        end = min(start + budget, prompt)
        if end < prompt and end // _FINE_BS * _FINE_BS > start:
            end = end // _FINE_BS * _FINE_BS
        junction = req.shared_prefix_boundary
        floored = start + (junction - start) // _FINE_BS * _FINE_BS
        stops = [vllm_tail, floored if start < junction < end else 0]
        end = min((s for s in stops if start < s < end), default=end)
        if ret is not None:
            stops_seen.update(ret.prefill_checkpoint_stops(req, start))
            end = start + ret.adjust_prefill_split(req, start, end - start)
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, end - start) is not None
        req.num_computed_tokens = end
        ends.append(end)
        start = end
    return stops_seen, ends


def _decode_and_free(mgr, ret, req, decode_tokens: int) -> None:
    for i in range(decode_tokens):
        req.append_output_token_ids(5000 + i)
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
        if ret is not None:
            ret.pin_running([req])
    attn = None if ret is None else ret.snapshot_attention_blocks(req)
    mgr.free(req)
    if ret is not None:
        ret.on_request_freed(req, attn)


def _cached_mamba_states(mgr, req) -> set:
    """Token counts at which vLLM's MambaManager has the request's state, as
    the next step's lookups see them: the TPU same-step prefix-hit patch
    (installed process-wide once a test activates the platform) hides blocks
    cached in the current step until the next one starts."""
    mamba = mgr.coordinator.single_type_managers[1]
    mgr.new_step_starts()
    found = set()
    for length in range(_FINE_HB, req.num_prompt_tokens + 1, _FINE_HB):
        _, hit = type(mamba).find_longest_cache_hit(
            req.block_hashes,
            length,
            [1],
            mgr.block_pool,
            mamba.kv_cache_spec,
            False,
            mamba.cache_hit_alignment_tokens,
        )
        if hit == length:
            found.add(length)
    return found


def _next_turn_hit(mgr, tokens) -> int:
    """The prefix hit of the next turn: the prompt without the 4 tokens the
    chat template rewrites, then new tokens."""
    nxt = _fine_request(
        "next",
        tokens[:-SAFE_TAIL_OFFSET] + list(range(9000, 9100)),
        mgr.block_pool.num_hash_lookahead_tokens,
    )
    mgr.new_step_starts()
    return mgr.get_computed_blocks(nxt)[1]


# (EAGLE block drop, hash lookahead tokens): vLLM runs a lookahead only with
# the drop off; 5 lookahead tokens move its checkpoint below the prompt's last
# hash block for 292 tokens.
_MODES = {"drop_off": (False, 0), "drop_on": (True, 0), "lookahead5": (False, 5)}


# 258 ends 2 tokens into a Mamba block, 290 two tokens into a hash block
# (both in the safe-tail window); 292 and 300 are outside it.
@pytest.mark.parametrize("prompt", [258, 290, 292, 300])
@pytest.mark.parametrize("mode", list(_MODES))
def test_safe_tail_on_vllms_mamba_manager_with_a_finer_hash_block(mode, prompt):
    drop, lookahead = _MODES[mode]
    tokens = list(range(1000, 1000 + prompt))
    control = _fine_manager(drop, retention=False, lookahead=lookahead)
    creq = _fine_request("t0", tokens, lookahead)
    _prefill(control, None, creq)
    control_states = _cached_mamba_states(control, creq)
    _decode_and_free(control, None, creq, 2 * _FINE_BS)
    control_hit = _next_turn_hit(control, tokens)

    mgr = _fine_manager(drop, lookahead=lookahead)
    ret = _retention(mgr)
    assert ret.enabled
    tail = _tail(prompt, drop, _FINE_BS, _FINE_HB, lookahead)
    req = _fine_request("t0", tokens, lookahead)
    stops, _ = _prefill(mgr, ret, req)
    states = _cached_mamba_states(mgr, req)
    # Every chunk end retention asks for is a state vLLM keeps ...
    assert stops and stops <= states, (stops, states)
    # ... and retention loses no state vLLM keeps without it, up to the
    # safe prompt.
    assert {s for s in control_states if s <= tail.eff} <= states
    assert tail.fine in states and tail.fine <= tail.eff

    _decode_and_free(mgr, ret, req, 2 * _FINE_BS)
    # The conversation entry holds the safe tail's state; the next turn hits at
    # least as far as without retention, and at least at the full boundary
    # when that is below the raw prompt's last full block.
    (entry,) = ret._conv_lru.values()
    assert entry.hit == tail.fine
    assert all(b.ref_cnt == 1 for b in entry.blocks)
    hit = _next_turn_hit(mgr, tokens)
    assert hit >= control_hit
    if tail.full < prompt // _FINE_BS * _FINE_BS:
        assert hit >= tail.full
    if prompt == 258 and not lookahead:
        # The safe prompt ends a Mamba block lower: only retention's state
        # there lets the next turn hit at all.
        assert control_hit == 0 and hit == tail.full


@pytest.mark.parametrize(
    ("drop", "prompt", "checkpoint_blocks", "expected_position"),
    [
        # Partial tail: the chunk ends at the safe tail inside a Mamba block;
        # vLLM keys the block it ends in, and a copy-on-write moves the key.
        (False, 290, 0, 272),
        # Block-aligned boundary: with the EAGLE drop vLLM's own tail
        # checkpoint for 274 tokens is 256, the end of Mamba block 3.
        (True, 274, 0, 256),
        # Internal checkpoint: vLLM keys its reserved block at its own position
        # (288 for a 290-token prompt), whatever the chunk end is.
        (False, 290, 1, 288),
    ],
    ids=["partial_tail", "block_aligned", "internal_checkpoint"],
)
def test_tracked_block_is_the_block_vllm_keyed(
    drop, prompt, checkpoint_blocks, expected_position
):
    mgr = _fine_manager(drop, checkpoint_blocks=checkpoint_blocks)
    ret = _retention(mgr)
    mamba = mgr.coordinator.single_type_managers[1]
    req = _fine_request("t0", range(1000, 1000 + prompt))
    if checkpoint_blocks:
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, prompt) is not None
        req.num_computed_tokens = prompt
        assert mamba._checkpoints["t0"][0] == expected_position
    else:
        _prefill(mgr, ret, req)
    ((key, (block, position)),) = ret._tracked_blocks["t0"].items()
    assert key == (1, expected_position) and position == expected_position
    # The tracked block is the one vLLM's cache returns at that position, from
    # the next step on (see _cached_mamba_states).
    assert block.block_hash_num_tokens == expected_position
    mgr.new_step_starts()
    hit_blocks, hit = type(mamba).find_longest_cache_hit(
        req.block_hashes,
        expected_position,
        [1],
        mgr.block_pool,
        mamba.kv_cache_spec,
        False,
        mamba.cache_hit_alignment_tokens,
    )
    assert hit == expected_position and hit_blocks[0][-1] is block


@pytest.mark.parametrize("prefilled", [True, False], ids=["with_a_safe_state", "alone"])
def test_a_tracked_state_past_the_safe_prompt_counts_only_without_a_safe_one(
    prefilled,
):
    """A tracked block past the safe prompt (as an internal prefill
    checkpoint at 288 for a 290-token prompt, safe prompt 286, would be) is
    this turn's state only when the turn has none at or below the safe
    prompt. The tracked block is seeded: vLLM keys it, retention only records
    it."""
    mgr = _fine_manager(False)
    ret = _retention(mgr)
    tail = _tail(290, False, _FINE_BS, _FINE_HB)
    req = _fine_request("t0", range(1000, 1290))
    if prefilled:
        _prefill(mgr, ret, req)
        mgr.new_step_starts()
    past = SimpleNamespace(is_null=False, block_hash="past the safe prompt")
    ret._tracked_blocks.setdefault("t0", {})[(1, 288)] = (past, 288)
    states, hit, full_blocks, full_hit, safe_hit = ret._probe_own(req)
    if prefilled:
        assert all(b is not past for b in states)
        assert tail.fork < hit <= tail.eff, (hit, tail)
        assert full_hit <= tail.eff, (full_hit, tail)
        assert safe_hit == hit
    else:
        assert states == [past] and hit == 288
        assert safe_hit == 0
        assert full_blocks == () and full_hit == 0


def _past_the_safe_prompt_pinned():
    """A 3201-token prompt (safe prompt 3197, full boundary 2560, fine 3072)
    whose only state is a tracked block at 3200, as an internal prefill
    checkpoint past the safe prompt would be (seeded: vLLM keys it, retention
    only records it), pinned before the safe states land. Also returns the
    two safe states and a function that lands them."""
    r, pool, req, attn, _, other = _setup(prompt=3201, osl=200, bs=640)
    pool.cached.clear()
    past = Block(400, block_hash=("past", 0))
    pool.free_block_queue.q = [other, past]
    r._tracked_blocks["r"] = {(1, 3200): (past, 3200)}
    r.pin_running([req])
    assert r._pinned["r"] == ([past], 3200) and past.ref_cnt == 1
    full_state = Block(302, block_hash=("s_full", 2560 // HB - 1))
    fine_state = Block(303, block_hash=("s_fine", 3072 // HB - 1))

    def land(fine=True):
        pool.cached[(2560 // HB - 1, 1)] = full_state
        pool.free_block_queue.q.append(full_state)
        if fine:
            pool.cached[(3072 // HB - 1, 1)] = fine_state
            pool.free_block_queue.q.append(fine_state)

    return r, pool, req, attn, past, (full_state, fine_state), land


def _retained_after_free(r, pool, req, attn):
    snap = r.snapshot_attention_blocks(req)
    _scheduler_free(pool, attn)
    r.on_request_freed(req, snap)
    (entry,) = r._conv_lru.values()
    return entry


def test_a_pin_past_the_safe_prompt_goes_when_the_safe_state_lands():
    """The pin waits for the safe states; the probe that finds them drops
    the pin past the safe prompt and its hit, so the turn keeps only the
    safe states."""
    r, pool, req, attn, past, safe, land = _past_the_safe_prompt_pinned()
    assert "r" in r._pending_partial
    land()
    r.pin_running([req])
    assert r._pinned["r"] == (list(safe), 3072)
    assert past.ref_cnt == 0 and "r" not in r._pending_partial
    entry = _retained_after_free(r, pool, req, attn)
    assert entry.blocks == list(safe) and entry.hit == 3072
    assert entry.boundary_idx == 3072 // HB - 1


@pytest.mark.parametrize("fine", [True, False], ids=["full_and_fine", "full_only"])
def test_freeing_drops_a_pin_past_the_safe_prompt_for_the_safe_state(fine):
    """When the safe states land after the last pin, the free path drops the
    pin past the safe prompt and its hit. With the full state alone, the
    per-turn cap of two blocks would keep the pin, so only the free path's
    filter leaves it out."""
    r, pool, req, attn, past, safe, land = _past_the_safe_prompt_pinned()
    land(fine)
    entry = _retained_after_free(r, pool, req, attn)
    kept, hit = (list(safe), 3072) if fine else ([safe[0]], 2560)
    assert entry.blocks == kept and entry.hit == hit
    assert entry.boundary_idx == hit // HB - 1
    assert past.ref_cnt == 0


# 128: the chunk after the junction ends a block later; 512: it starts at the
# junction (``cur_spb == start``) and runs to the fork checkpoint.
@pytest.mark.parametrize("budget", [128, 512], ids=["one_block", "to_fork"])
def test_a_passed_vllm_junction_moves_to_the_fork_checkpoint(budget):
    """vLLM sets ``shared_prefix_boundary`` from a lookup (here at 128 tokens,
    where an attention-only shared prefix ends). Once the prefill has passed
    it, retention moves it to the fork checkpoint, so vLLM's cache_blocks
    keeps that state under retention interval 0. The junction's own state,
    which vLLM kept when the chunk ended there, stays pinned through decode
    and is kept as a fork anchor too, after the fork checkpoint's."""
    mgr = _fine_manager(drop=False)
    ret = _retention(mgr)
    req = _fine_request("t0", range(1000, 1600))
    tail = _tail(600, drop=False, bs=_FINE_BS, hb=_FINE_HB)
    assert (tail.full, tail.fork) == (576, 512)
    req.shared_prefix_boundary = 128
    stops, ends = _prefill(mgr, ret, req, budget)
    assert 128 in ends and tail.fork in ends
    if budget == 512:
        assert ends.index(tail.fork) == ends.index(128) + 1
    assert req.shared_prefix_boundary >= tail.fork
    assert ret._lookup_junction == {"t0": 128}
    assert {128, tail.fork} <= _cached_mamba_states(mgr, req)
    # The first decode step pins both junction states ...
    req.append_output_token_ids(5000)
    mgr.new_step_starts()
    assert mgr.allocate_slots(req, 1) is not None
    req.num_computed_tokens += 1
    ret.pin_running([req])
    assert ret._junction_pinned["t0"][1] == 128
    assert ret._fork_pinned["t0"][1] == tail.fork
    _decode_and_free(mgr, ret, req, 0)
    # ... and both are fork anchors after the request is freed, the junction
    # as the newer one.
    anchors = [(e.hit, e.blocks) for e in ret._fork_lru.values()]
    assert [hit for hit, _ in anchors] == [tail.fork, 128]
    assert all(b.ref_cnt == 1 for _, blocks in anchors for b in blocks)
    assert not ret._lookup_junction and not ret._junction_pinned


# Three siblings: a 374-token shared prefix, then 82 tokens of their own (456
# tokens each). The first leaves no Mamba state inside the prefix, so vLLM's
# lookup for the second finds the shared attention blocks without a state
# and sets the junction at 320, the end of the last shared Mamba block.
_SHARED = list(range(1000, 1374))


def _sibling_tokens(sibling: int) -> list:
    return _SHARED + list(range(400_000 + 10_000 * sibling, 400_082 + 10_000 * sibling))


def _run_sibling(mgr, ret, sibling: int, decode_tokens: int = 1) -> int:
    """Look up, prefill, decode and free a sibling as the scheduler does,
    with the junction vLLM's lookup sets. Returns that junction."""
    req = _fine_request(f"s{sibling}", _sibling_tokens(sibling))
    mgr.new_step_starts()
    _, hit, junction = mgr.get_computed_blocks(req)
    assert hit == 0
    req.shared_prefix_boundary = junction
    _prefill(mgr, ret, req)
    _decode_and_free(mgr, ret, req, decode_tokens)
    return junction


def test_a_siblings_shared_prefix_hit_lasts_as_long_as_its_attention_blocks():
    """vLLM keeps the second sibling's state at the junction it set from the
    lookup, and the prefill frees it long before the attention blocks. After
    the second sibling finishes, pressure evicts the oldest cached free
    blocks one at a time: the third sibling hits the shared prefix as long as
    its attention blocks are cached, because retention keeps that state as a
    fork anchor (it is never the block pressure evicts first)."""
    mgr = _fine_manager(drop=False)
    ret = _retention(mgr)
    assert _run_sibling(mgr, ret, 0) == 0
    junction = _run_sibling(mgr, ret, 1)
    assert junction == 320
    pool = mgr.block_pool
    attn = mgr.coordinator.single_type_managers[0]
    evictions = 0
    while True:
        third = _fine_request("s2", _sibling_tokens(2))
        mgr.new_step_starts()
        hit = mgr.get_computed_blocks(third)[1]
        _, attention_hit = type(attn).find_longest_cache_hit(
            third.block_hashes,
            junction,
            [0],
            pool,
            attn.kv_cache_spec,
            False,
            attn.cache_hit_alignment_tokens,
        )
        if attention_hit < junction:
            break
        assert hit == junction, (evictions, hit)
        position, _ = _first_cached_free_block(pool)
        pool.free_blocks(pool.get_new_blocks(position + 1))
        evictions += 1
    # Pressure did reach the shared prefix's attention blocks.
    assert evictions >= 5


def _held_only_by_retention(mgr, running_ids) -> list:
    """Referenced blocks that neither a running request nor a pending vLLM
    copy-on-write holds: the references retention holds."""
    held = set()
    for manager in mgr.coordinator.single_type_managers:
        for rid in running_ids:
            held.update(id(b) for b in manager.req_to_blocks.get(rid, ()))
        if isinstance(manager, MambaManager):
            for pair in manager._pending_cow_copies:
                held.update(id(b) for b in pair)
    return [
        b
        for b in mgr.block_pool.blocks
        if b.ref_cnt > 0 and not b.is_null and id(b) not in held
    ]


def _decode_step_and_pin(mgr, ret, req, token: int) -> None:
    req.append_output_token_ids(token)
    mgr.new_step_starts()
    assert mgr.allocate_slots(req, 1) is not None
    req.num_computed_tokens += 1
    ret.pin_running([req])


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_fork_pins_count_against_and_make_room_under_the_cap(cap):
    """Another conversation's entries fill the cap, then a fork candidate
    decodes. Its fork checkpoint's pin is counted by ``num_pinned_blocks()``
    and makes room under the cap like its boundary state's pin: the blocks
    retention holds always match the count and never exceed the cap. With a
    cap of 1 the boundary state takes the only pin; from 2 on, the fork
    checkpoint is pinned too."""
    mgr = _fine_manager(drop=False)
    ret = _retention(mgr, max_pinned_blocks=cap)
    other = _fine_request("B", range(50_000, 50_300))
    _prefill(mgr, ret, other)
    _decode_and_free(mgr, ret, other, 2)
    assert ret.num_pinned_blocks() == min(cap, 2)
    tail = _tail(600, drop=False, bs=_FINE_BS, hb=_FINE_HB)
    req = _fine_request("A", range(1000, 1600))
    _prefill(mgr, ret, req)
    for i in range(6):
        _decode_step_and_pin(mgr, ret, req, 5000 + i)
        held = _held_only_by_retention(mgr, ["A"])
        assert ret.num_pinned_blocks() == len(held) <= cap, (i, len(held))
    assert len(held) == cap
    assert len(ret._pinned["A"][0]) == 1
    fork_pins = ret._fork_pinned.get("A")
    if cap == 1:
        assert fork_pins is None
    else:
        assert fork_pins[1] == tail.fork and len(fork_pins[0]) == 1


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_lookup_junction_is_pinned_before_the_fork_checkpoint(cap):
    """The second sibling has two fork junctions: vLLM's lookup junction (320)
    and its own fork checkpoint (384). Its boundary state takes the first pin;
    with room for one more, the lookup junction has it, and only a third pin
    covers the fork checkpoint. Every pin is counted and stays under the cap.
    After the request is freed, the junction is the newer fork anchor, so the
    cap evicts the fork checkpoint first."""
    mgr = _fine_manager(drop=False)
    ret = _retention(mgr, max_pinned_blocks=cap)
    _run_sibling(mgr, ret, 0)
    req = _fine_request("s1", _sibling_tokens(1))
    mgr.new_step_starts()
    _, _, junction = mgr.get_computed_blocks(req)
    req.shared_prefix_boundary = junction
    _prefill(mgr, ret, req)
    for i in range(3):
        _decode_step_and_pin(mgr, ret, req, 5000 + i)
        held = _held_only_by_retention(mgr, ["s1"])
        assert ret.num_pinned_blocks() == len(held) <= cap, (i, len(held))
    pinned = {
        name: pins["s1"][1]
        for name, pins in (
            ("own", ret._pinned),
            ("junction", ret._junction_pinned),
            ("fork", ret._fork_pinned),
        )
        if "s1" in pins
    }
    assert pinned == {1: {"own": 448}, 2: {"own": 448, "junction": 320}}.get(
        cap, {"own": 448, "junction": 320, "fork": 384}
    )
    _decode_and_free(mgr, ret, req, 0)
    hits = [e.hit for e in ret._fork_lru.values()]
    assert hits == ([320] if cap == 1 else [384, 320])
    assert ret.num_pinned_blocks() <= cap


def _free_copies(mgr) -> None:
    """Frees the copy-on-write endpoints vLLM's KV cache manager hands over at
    the end of a step, which the scheduler frees once the copies have run."""
    _, retained = mgr.take_kv_cache_block_copies()
    if retained:
        mgr.block_pool.free_blocks(retained)


def _start_turn_freeing_copies(mgr, ret, rid: str, tokens, budget: int = 128):
    """Looks up and prefills one turn as the scheduler does: the lookup sets
    the hit and the junction, and each chunk ends where vLLM's align-mode split
    ends it (block-aligned unless it is the last, and stopped at the next block
    boundary when it starts inside a block, at the last cacheable boundary, at
    the prompt's tail checkpoint and at a block-floored junction), then where
    the retention's adjust_prefill_split ends it. Unlike _prefill, it starts
    at a prefix hit and frees the copy-on-write endpoints after every step, so
    a partial tail is released the way vLLM releases it. Returns the request."""
    req = _fine_request(rid, tokens)
    prompt = req.num_prompt_tokens
    bs = _FINE_BS
    tail_stop = get_mamba_prefill_checkpoint_position(prompt, _FINE_HB, False, 0)
    last_cache = get_mamba_prefill_checkpoint_position(prompt, bs, False, 0)
    mgr.new_step_starts()
    computed, hit, junction = mgr.get_computed_blocks(req)
    req.shared_prefix_boundary = junction
    start = hit
    while start < prompt:
        if start > hit:
            mgr.new_step_starts()
        ret.prepare_prefill_split(req, start, prompt - start)
        end = min(start + budget, prompt)
        if end < prompt:
            end = end // bs * bs
        junction = req.shared_prefix_boundary
        stops = [
            (start // bs + 1) * bs if start % bs else 0,
            last_cache,
            tail_stop if last_cache < tail_stop < prompt else 0,
            start + (junction - start) // bs * bs if start < junction < end else 0,
        ]
        end = min((s for s in stops if start < s < end), default=end)
        end = start + ret.adjust_prefill_split(req, start, end - start)
        if start == hit:
            allocated = mgr.allocate_slots(
                req,
                end - start,
                num_new_computed_tokens=hit,
                new_computed_blocks=computed,
            )
        else:
            allocated = mgr.allocate_slots(req, end - start)
        assert allocated is not None
        req.num_computed_tokens = end
        start = end
        _free_copies(mgr)
    return req


def _decode_freeing_copies(mgr, ret, req, decode_tokens: int, free: bool = True):
    """Decodes with pin_running at the start of every step, freeing the
    copy-on-write endpoints after each, then frees the request. Returns
    num_pinned_blocks() after each step's pin_running."""
    pinned = []
    for i in range(decode_tokens):
        mgr.new_step_starts()
        ret.pin_running([req])
        pinned.append(ret.num_pinned_blocks())
        req.append_output_token_ids(5000 + i)
        assert mgr.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
        _free_copies(mgr)
    if free:
        _decode_and_free(mgr, ret, req, 0)
    return pinned


def _other_conversation(mgr, ret, c: int) -> None:
    first = 100_000 * (c + 1)
    req = _start_turn_freeing_copies(mgr, ret, f"o{c}", range(first, first + 100))
    _decode_freeing_copies(mgr, ret, req, 2)


def test_a_state_claimed_from_a_conversation_entry_counts_toward_the_cap():
    """Other conversations fill a 6-block cap. A conversation's third turn
    (150, 214 and 238 tokens, each the previous prompt without the 4
    rewritten tokens plus new ones) has the same full-boundary state as its
    second turn, which only that turn's conversation entry holds, and a new
    partial tail. pin_running claims the held state from the entry and pins
    the new tail. The claimed state must be counted when room is made for the
    tail, so that the total stays within the cap."""
    cap = 6
    mgr = _fine_manager(drop=False)
    ret = _retention(mgr, max_pinned_blocks=cap)
    for c in range(cap):
        _other_conversation(mgr, ret, c)
    assert ret.num_pinned_blocks() == cap
    tokens = list(range(9_000_000, 9_000_150))
    for rid, new in (("a0", 0), ("a1", 68), ("a2", 28)):
        if new:
            tokens = tokens[:-SAFE_TAIL_OFFSET] + list(
                range(9_500_000 + new, 9_500_000 + 2 * new)
            )
        if rid == "a2":
            # One more conversation (2 blocks) fills the cap again.
            assert ret.num_pinned_blocks() == cap - 2
            _other_conversation(mgr, ret, cap)
            assert ret.num_pinned_blocks() == cap
        req = _start_turn_freeing_copies(mgr, ret, rid, tokens)
        if rid != "a2":
            _decode_freeing_copies(mgr, ret, req, 2)
    assert len(tokens) == 238
    # Only the second turn's conversation entry holds the third turn's
    # full-boundary state.
    tail = _tail(238, drop=False, bs=_FINE_BS, hb=_FINE_HB)
    held = {id(b) for e in ret._conv_lru.values() for b in e.blocks}
    states, _ = ret._probe(req, tail.full)
    assert states and all(id(b) in held and b.ref_cnt == 1 for b in states)
    pinned = _decode_freeing_copies(mgr, ret, req, 4, free=False)
    # The third turn pins that claimed state and its new partial tail.
    assert len(ret._pinned["a2"][0]) == 2 and states[0] in ret._pinned["a2"][0]
    assert max(pinned) <= cap, pinned
    _decode_and_free(mgr, ret, req, 0)


def test_two_running_requests_keep_their_own_lookup_junctions():
    """Two siblings of two different shared prefixes prefill before either is
    freed: each keeps its own recorded junction, pins its state and leaves it
    as a fork anchor."""
    mgr = _fine_manager(drop=False)
    ret = _retention(mgr)
    prefixes = (_SHARED, list(range(20_000, 20_374)))
    running = []
    for sibling in (0, 1):
        for p, prefix in enumerate(prefixes):
            tail = list(
                range(
                    400_000 + 1000 * (2 * sibling + p),
                    400_082 + 1000 * (2 * sibling + p),
                )
            )
            req = _fine_request(f"p{p}s{sibling}", prefix + tail)
            mgr.new_step_starts()
            _, hit, junction = mgr.get_computed_blocks(req)
            assert hit == 0 and junction == (320 if sibling else 0)
            req.shared_prefix_boundary = junction
            _prefill(mgr, ret, req)
            if sibling == 0:
                _decode_and_free(mgr, ret, req, 1)
            else:
                running.append(req)
    assert ret._lookup_junction == {"p0s1": 320, "p1s1": 320}
    for i, req in enumerate(running):
        req.append_output_token_ids(5000 + i)
    mgr.new_step_starts()
    for req in running:
        assert mgr.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
    ret.pin_running(running)
    assert {rid: hit for rid, (_, hit) in ret._junction_pinned.items()} == {
        "p0s1": 320,
        "p1s1": 320,
    }
    for req in running:
        _decode_and_free(mgr, ret, req, 0)
    assert [e.hit for e in ret._fork_lru.values()].count(320) == 2
    assert not ret._lookup_junction and not ret._junction_pinned
