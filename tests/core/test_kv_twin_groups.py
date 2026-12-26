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
"""CPU unit tests for KV twin groups (core/kv_twin_groups.py)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.additional_config_flags import KV_TWIN_GROUPS_KEY
from vllm_torchtpu.core import kv_twin_groups
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS


def _make_vllm_config(enabled: bool | object | None = None) -> SimpleNamespace:
    if enabled is None:
        return SimpleNamespace(additional_config={})
    return SimpleNamespace(additional_config={KV_TWIN_GROUPS_KEY: enabled})


@dataclass
class _FakeSpec:
    block_size: int = 16
    head_size: int = 64


class _FakeHashMap:
    def insert(self, *args, **kwargs):
        pass

    def pop(self, *args, **kwargs):
        pass


class _FakePool:
    def __init__(self):
        self.next_id = 1
        self.cached_block_hash_to_block = _FakeHashMap()

    def get_new_blocks(self, n: int):
        ids = list(range(self.next_id, self.next_id + n))
        self.next_id += n
        return ids

    def free_blocks(self, blocks):
        pass

    def cache_full_blocks(self, *args, **kwargs):
        pass

    def touch(self, *args, **kwargs):
        pass

    def evict_blocks(self, *args, **kwargs):
        pass

    def reset_prefix_cache(self):
        self.cached_block_hash_to_block = _FakeHashMap()


class _FakeManager:
    def __init__(
        self,
        gid: int,
        pool: _FakePool,
        call_log: dict[int, list[str]],
        block_size: int = 16,
        head_size: int = 64,
        enable_caching: bool = True,
    ):
        self.kv_cache_group_id = gid
        self.kv_cache_spec = _FakeSpec(block_size=block_size, head_size=head_size)
        self.block_pool = pool
        self.enable_caching = enable_caching
        self.req_to_blocks: dict[str, list[int]] = {}
        self._call_log = call_log

    def remove_skipped_blocks(self, request_id, num_computed_tokens):
        self._call_log[self.kv_cache_group_id].append("remove_skipped_blocks")

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks):
        self._call_log[self.kv_cache_group_id].append("get_num_blocks_to_allocate")
        have = len(self.req_to_blocks.get(request_id, ())) + len(new_computed_blocks)
        need = (num_tokens + self.kv_cache_spec.block_size - 1) // (
            self.kv_cache_spec.block_size
        )
        return max(0, need - have)

    def allocate_new_blocks(self, request_id, num_tokens):
        self._call_log[self.kv_cache_group_id].append("allocate_new_blocks")
        have = len(self.req_to_blocks.get(request_id, ()))
        need = (num_tokens + self.kv_cache_spec.block_size - 1) // (
            self.kv_cache_spec.block_size
        )
        if need <= have:
            return []
        blks = self.block_pool.get_new_blocks(need - have)
        self.req_to_blocks.setdefault(request_id, []).extend(blks)
        return blks

    def cache_blocks(self, request, num_computed_tokens):
        self._call_log[self.kv_cache_group_id].append("cache_blocks")


class _FakeCoordinator:
    def __init__(self, managers):
        self.single_type_managers = managers

    def remove_skipped_blocks(self, request_id, num_computed_tokens):
        for m in self.single_type_managers:
            m.remove_skipped_blocks(request_id, num_computed_tokens)

    def get_num_blocks_to_allocate(self, request_id, num_tokens, new_computed_blocks):
        return sum(
            m.get_num_blocks_to_allocate(request_id, num_tokens, new_computed_blocks[i])
            for i, m in enumerate(self.single_type_managers)
        )

    def allocate_new_blocks(self, request_id, num_tokens):
        return tuple(
            m.allocate_new_blocks(request_id, num_tokens)
            for m in self.single_type_managers
        )

    def cache_blocks(self, request, num_computed_tokens):
        for m in self.single_type_managers:
            m.cache_blocks(request, num_computed_tokens)


def test_kv_twin_groups_off_and_on():
    assert kv_twin_groups.patch_kv_cache_manager_for_twins(None) is None
    assert (
        kv_twin_groups.patch_kv_cache_manager_for_twins(_make_vllm_config(False))
        is None
    )

    pool = _FakePool()
    call_log: dict[int, list[str]] = {i: [] for i in range(4)}
    managers = [_FakeManager(i, pool, call_log) for i in range(4)]
    coord = _FakeCoordinator(managers)
    tc = kv_twin_groups.install(coord, allowed_types=(_FakeManager,))
    assert tc is not None
    assert len(tc.classes) == 1

    # Need 1 block per group -> total 4; twins skipped for pure read query.
    assert coord.get_num_blocks_to_allocate("r1", 10, ([], [], [], [])) == 4
    assert len(call_log[0]) == 1
    assert all(len(call_log[i]) == 0 for i in range(1, 4))

    # Allocate 1 block -> rep mutates pool, so all 3 twins must also run.
    allocated = coord.allocate_new_blocks("r1", 10)
    assert all(len(g) == 1 for g in allocated)
    assert all(len(m.req_to_blocks["r1"]) == 1 for m in managers)

    # Next decode token still fits in block 0 -> rep does nothing, twins skipped.
    prev_skipped = tc.skipped
    allocated2 = coord.allocate_new_blocks("r1", 11)
    assert allocated2 == ([], [], [], [])
    assert tc.skipped == prev_skipped + 3


def test_kv_twin_groups_skips_zero_groups_and_no_twins():
    # Zero groups (e.g. KVCacheCoordinatorNoPrefixCache with empty groups).
    empty_cfg = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[])
    no_prefix_coord = KVCacheCoordinatorNoPrefixCache(
        kv_cache_config=empty_cfg,
        max_model_len=64,
        max_in_flight_tokens=64,
        use_eagle=False,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    assert kv_twin_groups.install(no_prefix_coord) is None
    assert not hasattr(no_prefix_coord, "_tpu_twins")

    # Different spec fields (including head_size), different scalar settings,
    # or different pools -> no twins, so coordinator and pools remain untouched.
    pool_a, pool_b = _FakePool(), _FakePool()
    orig_get_a = pool_a.get_new_blocks
    call_log: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    managers = [
        _FakeManager(0, pool_a, call_log, head_size=64, enable_caching=True),
        _FakeManager(1, pool_a, call_log, head_size=64, enable_caching=False),
        _FakeManager(2, pool_a, call_log, head_size=128, enable_caching=True),
        _FakeManager(3, pool_b, call_log, head_size=64, enable_caching=True),
    ]
    coord = _FakeCoordinator(managers)
    orig_alloc = coord.allocate_new_blocks
    assert kv_twin_groups.install(coord, allowed_types=(_FakeManager,)) is None
    assert coord.allocate_new_blocks == orig_alloc
    assert pool_a.get_new_blocks == orig_get_a


def test_kv_twin_groups_wraps_every_distinct_pool_and_enforces_allowlist():
    pool_a, pool_b = _FakePool(), _FakePool()
    call_log: dict[int, list[str]] = {i: [] for i in range(4)}

    class _OtherManager(_FakeManager):
        pass

    managers = [
        _FakeManager(0, pool_a, call_log),
        _FakeManager(1, pool_a, call_log),
        _FakeManager(2, pool_b, call_log),
        _OtherManager(3, pool_b, call_log),
    ]
    coord = _FakeCoordinator(managers)
    # Only exact _FakeManager is allowlisted; _OtherManager stays singleton.
    tc = kv_twin_groups.install(coord, allowed_types=(_FakeManager,))
    assert tc is not None
    assert len(tc.pools) == 2
    assert len(tc.classes) == 3
    assert len(tc.classes[0].twins) == 1
    assert len(tc.classes[1].twins) == 0
    assert len(tc.classes[2].twins) == 0

    before = tc.mutations
    pool_b.get_new_blocks(1)
    assert tc.mutations == before + 1

    # reset_prefix_cache bumps mutations and rewraps the replaced hash map.
    before_reset = tc.mutations
    pool_b.reset_prefix_cache()
    assert tc.mutations == before_reset + 1
    pool_b.cached_block_hash_to_block.insert("k", "v")
    assert tc.mutations == before_reset + 2

    # Exercise singleton classes (`if not c.twins:` in TwinCoordinator._run)
    # alongside the twin class across all four coordinator loops.
    assert coord.get_num_blocks_to_allocate("r1", 10, ([], [], [], [])) == 4
    assert "get_num_blocks_to_allocate" in call_log[2]
    assert "get_num_blocks_to_allocate" in call_log[3]
    allocated = coord.allocate_new_blocks("r1", 10)
    assert len(allocated) == 4
    assert all(len(g) == 1 for g in allocated)
    assert allocated[2] == managers[2].req_to_blocks["r1"]
    assert allocated[3] == managers[3].req_to_blocks["r1"]
    coord.remove_skipped_blocks("r1", 10)
    assert "remove_skipped_blocks" in call_log[2]
    assert "remove_skipped_blocks" in call_log[3]
    coord.cache_blocks(SimpleNamespace(request_id="r1"), 10)
    assert "cache_blocks" in call_log[2]
    assert "cache_blocks" in call_log[3]

    # Two identical non-allowlisted subclass managers sharing spec/pool/attrs
    # must NOT be twinned: install() returns None and leaves coord/pool intact.
    sub_pool = _FakePool()
    orig_sub_get = sub_pool.get_new_blocks
    sub_log: dict[int, list[str]] = {0: [], 1: []}
    sub_coord = _FakeCoordinator(
        [_OtherManager(0, sub_pool, sub_log), _OtherManager(1, sub_pool, sub_log)]
    )
    orig_sub_alloc = sub_coord.allocate_new_blocks
    assert kv_twin_groups.install(sub_coord, allowed_types=(_FakeManager,)) is None
    assert sub_coord.allocate_new_blocks == orig_sub_alloc
    assert sub_pool.get_new_blocks == orig_sub_get
    assert not hasattr(sub_coord, "_tpu_twins")


def test_kv_twin_groups_rejects_non_contiguous_classes_without_wrapping():
    pool = _FakePool()
    orig_get = pool.get_new_blocks
    call_log: dict[int, list[str]] = {0: [], 1: [], 2: []}
    # Interleaved [A, B, A] layout: class A is not contiguous.
    managers = [
        _FakeManager(0, pool, call_log, block_size=16),
        _FakeManager(1, pool, call_log, block_size=32),
        _FakeManager(2, pool, call_log, block_size=16),
    ]
    coord = _FakeCoordinator(managers)
    orig_alloc = coord.allocate_new_blocks
    with pytest.raises(ValueError, match="not a contiguous run"):
        kv_twin_groups.install(coord, allowed_types=(_FakeManager,))
    assert coord.allocate_new_blocks == orig_alloc
    assert pool.get_new_blocks == orig_get
    assert not hasattr(coord, "_tpu_twins")


def test_kv_twin_groups_real_kv_cache_manager(monkeypatch):
    """Twins on vs off produce identical allocations on a real hybrid KVCacheManager."""
    init_none_hash(sha256)
    block_size = 16

    def _run_trace(enable_twins: bool):
        orig_init = KVCacheManager.__init__
        monkeypatch.setattr(KVCacheManager, "__init__", orig_init)
        monkeypatch.setattr(KVCacheManager, "_tpu_twin_patch", False, raising=False)
        if enable_twins:
            assert (
                kv_twin_groups.patch_kv_cache_manager_for_twins(_make_vllm_config(True))
                is True
            )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    [f"full_{i}"],
                    FullAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=2,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                )
                for i in range(3)
            ]
            + [
                KVCacheGroupSpec(
                    [f"swa_{i}"],
                    SlidingWindowSpec(
                        block_size=block_size,
                        num_kv_heads=2,
                        head_size=64,
                        dtype=torch.bfloat16,
                        sliding_window=block_size,
                    ),
                )
                for i in range(2)
            ],
        )
        mgr = KVCacheManager(
            kv_cache_config=config,
            max_model_len=256,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )
        hasher = get_request_block_hasher(block_size, sha256)
        prompt = list(range(32))

        def _snapshot(req_ids: tuple[str, ...]):
            return (
                mgr.block_pool.get_num_free_blocks(),
                {
                    rid: tuple(
                        [b.block_id for b in m.req_to_blocks.get(rid, ())]
                        for m in mgr.coordinator.single_type_managers
                    )
                    for rid in req_ids
                },
            )

        trace: list[object] = []
        # 1. Prefill r1 (2 full blocks)
        mgr.new_step_starts()
        r1 = Request(
            "r1",
            list(prompt),
            SamplingParams(max_tokens=32),
            None,
            block_hasher=hasher,
        )
        computed, num_hit = mgr.get_computed_blocks(r1)[:2]
        assert num_hit == 0
        assert mgr.allocate_slots(r1, len(prompt), num_hit, computed) is not None
        r1.num_computed_tokens = len(prompt)
        trace.append(("prefill_r1", _snapshot(("r1",))))

        # 2. Decode r1 across a block boundary + sliding-window skip
        for step in range(20):
            mgr.new_step_starts()
            r1.append_output_token_ids(100 + step)
            assert mgr.allocate_slots(r1, 1) is not None
            r1.num_computed_tokens += 1
            trace.append((f"decode_r1_{step}", _snapshot(("r1",))))

        # 3. Prefill r2 sharing r1's 32-token prefix (prefix hit) + decode
        mgr.new_step_starts()
        r2 = Request(
            "r2",
            list(prompt) + [200, 201, 202, 203],
            SamplingParams(max_tokens=8),
            None,
            block_hasher=hasher,
        )
        computed2, num_hit2 = mgr.get_computed_blocks(r2)[:2]
        assert num_hit2 > 0
        assert (
            mgr.allocate_slots(
                r2, len(r2.prompt_token_ids) - num_hit2, num_hit2, computed2
            )
            is not None
        )
        r2.num_computed_tokens = len(r2.prompt_token_ids)
        trace.append(("prefill_r2_hit", num_hit2, _snapshot(("r1", "r2"))))

        # 4. Free both requests
        mgr.free(r1)
        mgr.free(r2)
        trace.append(("after_free", _snapshot(("r1", "r2"))))
        return trace, getattr(mgr.coordinator, "_tpu_twins", None)

    off_trace, off_tc = _run_trace(False)
    on_trace, on_tc = _run_trace(True)
    assert off_tc is None
    assert on_tc is not None
    assert len(on_tc.classes) == 2
    assert on_tc.skipped > 0
    assert on_tc.ran > 0
    assert on_trace == off_trace


def test_kv_twin_groups_additional_config_flag():
    assert KV_TWIN_GROUPS_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
    assert kv_twin_groups.enabled(None) is False
    assert kv_twin_groups.enabled(_make_vllm_config()) is False
    assert kv_twin_groups.enabled(_make_vllm_config(False)) is False
    assert kv_twin_groups.enabled(_make_vllm_config(True)) is True
    with pytest.raises(ValueError, match="must be a bool"):
        kv_twin_groups.enabled(_make_vllm_config("true"))


def test_kv_twin_groups_prefix_hit_runs_original_loop():
    pool = _FakePool()
    call_log: dict[int, list[str]] = {i: [] for i in range(4)}
    managers = [_FakeManager(i, pool, call_log) for i in range(4)]
    coord = _FakeCoordinator(managers)

    # Non-empty per-group prefix hits with distinct lengths across groups.
    hits = ([1, 2], [1], [], [1, 2, 3])
    expected = coord.get_num_blocks_to_allocate("r1", 48, hits)
    assert expected == (3 - 2) + (3 - 1) + (3 - 0) + (3 - 3)
    for log in call_log.values():
        log.clear()

    tc = kv_twin_groups.install(coord, allowed_types=(_FakeManager,))
    assert tc is not None
    actual = coord.get_num_blocks_to_allocate("r1", 48, hits)
    assert actual == expected
    assert all(call_log[i] == ["get_num_blocks_to_allocate"] for i in range(4))


def test_kv_twin_groups_container_mutation_tracking_and_idempotent_writes():
    from collections import defaultdict

    class _ContainerManager(_FakeManager):
        def __init__(self, gid: int, pool: _FakePool, call_log: dict[int, list[str]]):
            super().__init__(gid, pool, call_log)
            self.meta: dict[str, int] = {"a": 1}
            self.counts: defaultdict[str, int] = defaultdict(int, {"a": 1})
            self.tags: set[str] = {"x"}
            self.pending: list[int] = []
            self.action = "noop"

        def remove_skipped_blocks(self, request_id, num_computed_tokens):
            super().remove_skipped_blocks(request_id, num_computed_tokens)
            act = self.action
            if act == "dict_same":
                self.meta["a"] = 1
            elif act == "dict_pop_absent":
                self.meta.pop("missing", None)
            elif act == "set_add_present":
                self.tags.add("x")
            elif act == "set_discard_absent":
                self.tags.discard("missing")
            elif act == "dict_write":
                self.meta["b"] = 2
            elif act == "defaultdict_write":
                self.counts["b"] = 3
            elif act == "set_add_new":
                self.tags.add("y")
            elif act == "set_discard_present":
                self.tags.discard("y")
            elif act == "list_append":
                self.pending.append(1)

    pool = _FakePool()
    call_log: dict[int, list[str]] = {0: [], 1: []}
    managers = [
        _ContainerManager(0, pool, call_log),
        _ContainerManager(1, pool, call_log),
    ]
    coord = _FakeCoordinator(managers)
    tc = kv_twin_groups.install(coord, allowed_types=(_ContainerManager,))
    assert tc is not None

    # Idempotent container writes must NOT trigger twins.
    for action in (
        "dict_same",
        "dict_pop_absent",
        "set_add_present",
        "set_discard_absent",
    ):
        for m in managers:
            m.action = action
        prev_skipped = tc.skipped
        prev_twin_calls = len(call_log[1])
        coord.remove_skipped_blocks("r1", 16)
        assert tc.skipped == prev_skipped + 1
        assert len(call_log[1]) == prev_twin_calls

    # Real container writes (without pool mutations) MUST trigger twins.
    for action in (
        "dict_write",
        "defaultdict_write",
        "set_add_new",
        "set_discard_present",
        "list_append",
    ):
        for m in managers:
            m.action = action
        prev_ran = tc.ran
        prev_twin_calls = len(call_log[1])
        coord.remove_skipped_blocks("r1", 16)
        assert tc.ran == prev_ran + 1
        assert len(call_log[1]) == prev_twin_calls + 1


def test_kv_twin_groups_partial_tail_block_caching(monkeypatch):
    """Partial-tail block caching (block_size = 2 * hash_block_size under
    DCP + Mamba align, prompt ending mid-block) must register entries for all
    twin groups so a subsequent request gets the same prefix hit and events as
    with twins off."""
    init_none_hash(sha256)
    hash_block_size = 16
    dcp_world_size = 2

    def _run_partial_tail(enable_twins: bool):
        orig_init = KVCacheManager.__init__
        monkeypatch.setattr(KVCacheManager, "__init__", orig_init)
        monkeypatch.setattr(KVCacheManager, "_tpu_twin_patch", False, raising=False)
        if enable_twins:
            assert (
                kv_twin_groups.patch_kv_cache_manager_for_twins(_make_vllm_config(True))
                is True
            )
        attn_spec = FullAttentionSpec(
            block_size=hash_block_size,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.bfloat16,
            dcp_sharded=True,
        )
        mamba_spec = MambaSpec(
            block_size=hash_block_size,
            shapes=((1, 64),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
            page_size_padded=attn_spec.page_size_bytes,
        )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec([f"full_{i}"], attn_spec) for i in range(3)
            ]
            + [KVCacheGroupSpec(["mamba_0"], mamba_spec)],
        )
        mgr = KVCacheManager(
            kv_cache_config=config,
            max_model_len=256,
            scheduler_block_size=dcp_world_size * hash_block_size,
            hash_block_size=hash_block_size,
            enable_caching=True,
            enable_kv_cache_events=True,
            dcp_world_size=dcp_world_size,
        )
        assert mgr.coordinator.enable_partial_hash_hits
        assert mgr.coordinator.single_type_managers[0].block_size == (
            dcp_world_size * hash_block_size
        )

        hasher = get_request_block_hasher(hash_block_size, sha256)
        prompt = list(range(20))  # Ends mid-block (16 < 20 < 32).

        mgr.new_step_starts()
        r1 = Request(
            "r1",
            list(prompt),
            SamplingParams(max_tokens=8),
            None,
            block_hasher=hasher,
        )
        computed1, num_hit1 = mgr.get_computed_blocks(r1)[:2]
        assert num_hit1 == 0
        # Prefill stopping at hash_block_size (16) then the remaining 4 tokens
        # so the Mamba align group checkpoints at 16 and the FullAttention twin
        # groups register their partial tail entry at 16 without changing
        # num_cached_block.
        assert mgr.allocate_slots(r1, hash_block_size, num_hit1, computed1) is not None
        r1.num_computed_tokens = hash_block_size
        mgr.new_step_starts()
        assert mgr.allocate_slots(r1, len(prompt) - hash_block_size) is not None
        r1.num_computed_tokens = len(prompt)
        events = mgr.take_events()

        mgr.new_step_starts()
        r2 = Request(
            "r2",
            list(prompt),
            SamplingParams(max_tokens=8),
            None,
            block_hasher=hasher,
        )
        computed2, num_hit2 = mgr.get_computed_blocks(r2)[:2]
        mgr.free(r1)
        return num_hit2, events, getattr(mgr.coordinator, "_tpu_twins", None)

    off_hit, off_events, off_tc = _run_partial_tail(False)
    on_hit, on_events, on_tc = _run_partial_tail(True)
    assert off_tc is None
    assert on_tc is not None
    assert off_hit == hash_block_size
    assert on_hit == off_hit
    assert on_events == off_events
