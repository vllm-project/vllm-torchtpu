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

import inspect
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu import model_features
from vllm_torchtpu.core import kv_coord_replay, kv_twin_groups

_ABSENT = object()
_TOUCHED = (
    (Scheduler, "__init__"),
    (Scheduler, "_tpu_twin_patch"),
    (KVCacheCoordinator, "__init__"),
    (HybridKVCacheCoordinator, "remove_skipped_blocks"),
    (HybridKVCacheCoordinator, "get_num_blocks_to_allocate"),
    (HybridKVCacheCoordinator, "allocate_new_blocks"),
    (HybridKVCacheCoordinator, "cache_blocks"),
    (HybridKVCacheCoordinator, "free"),
    (HybridKVCacheCoordinator, "pop_blocks_for_free"),
)


@pytest.fixture(autouse=True)
def _restore_patched_classes():
    saved = [(o, n, o.__dict__.get(n, _ABSENT)) for o, n in _TOUCHED]
    for owner, name, raw in saved:
        if raw is not _ABSENT and inspect.isfunction(raw):
            setattr(owner, name, inspect.unwrap(raw))
    if "_tpu_twin_patch" in Scheduler.__dict__:
        delattr(Scheduler, "_tpu_twin_patch")
    yield
    for owner, name, raw in saved:
        if raw is _ABSENT:
            if name in owner.__dict__:
                delattr(owner, name)
        else:
            setattr(owner, name, raw)


def _make_vllm_config(flag: object) -> SimpleNamespace:
    return SimpleNamespace(additional_config={"tpu_kv_twin_groups": flag})


def _make_full_swa_manager(block_size: int = 16, num_blocks: int = 64):
    config = KVCacheConfig(
        num_blocks=num_blocks,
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
    return KVCacheManager(
        kv_cache_config=config,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )


def _snapshot(mgr: KVCacheManager, req_ids: tuple[str, ...]):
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


def test_kv_twin_groups_flag_validation():
    assert kv_twin_groups.enabled(None) is False
    assert kv_twin_groups.enabled(SimpleNamespace(additional_config={})) is False
    assert kv_twin_groups.enabled(_make_vllm_config(False)) is False
    assert kv_twin_groups.enabled(_make_vllm_config(True)) is True
    with pytest.raises(ValueError, match="tpu_kv_twin_groups"):
        kv_twin_groups.enabled(_make_vllm_config("true"))


def test_kv_twin_groups_matches_baseline():
    init_none_hash(sha256)
    block_size = 16

    def _run(enable_twins: bool):
        mgr = _make_full_swa_manager(block_size=block_size)
        plan = kv_twin_groups.install(mgr.coordinator) if enable_twins else None
        if enable_twins:
            assert plan is not None
            assert plan.groups == [(0, [1, 2]), (3, [4])]

        hasher = get_request_block_hasher(block_size, sha256)
        prompt = list(range(32))
        trace: list[object] = []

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
        trace.append(("prefill_r1", _snapshot(mgr, ("r1",))))

        for step in range(20):
            mgr.new_step_starts()
            r1.append_output_token_ids(100 + step)
            assert mgr.allocate_slots(r1, 1) is not None
            r1.num_computed_tokens += 1
            trace.append((f"decode_r1_{step}", _snapshot(mgr, ("r1",))))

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
        trace.append(("prefill_r2_hit", num_hit2, _snapshot(mgr, ("r1", "r2"))))

        mgr.free(r1)
        mgr.free(r2)
        trace.append(("after_free", _snapshot(mgr, ("r1", "r2"))))
        return trace, plan

    off_trace, off_plan = _run(False)
    on_trace, on_plan = _run(True)
    assert off_plan is None
    assert on_plan is not None
    assert on_plan.skips > 0
    assert on_trace == off_trace


def test_kv_twin_groups_composes_with_mamba_align_replay(monkeypatch):
    """Enabling both kv_coord_group_replay (Mamba align) and tpu_kv_twin_groups
    (FullAttention twins) merges both into one shared _Plan with exact results."""
    init_none_hash(sha256)
    block_size = 16
    attn_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((1, 64),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        page_size_padded=attn_spec.page_size_bytes,
    )

    def _run(enable_both: bool):
        features = model_features.SharedFeatures(kv_coord_group_replay=enable_both)
        monkeypatch.setattr(model_features, "current", lambda: features)
        if enable_both:
            kv_coord_replay.patch_kv_coord()
        config = KVCacheConfig(
            num_blocks=128,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec([f"full_{i}"], attn_spec) for i in range(3)
            ]
            + [KVCacheGroupSpec([f"mamba_{i}"], mamba_spec) for i in range(3)],
        )
        mgr = KVCacheManager(
            kv_cache_config=config,
            max_model_len=256,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )
        plan = kv_twin_groups.install(mgr.coordinator) if enable_both else None
        if enable_both:
            assert plan is not None
            assert plan.groups == [(0, [1, 2]), (3, [4, 5])]

        hasher = get_request_block_hasher(block_size, sha256)
        prompt = list(range(32))
        mgr.new_step_starts()
        r1 = Request(
            "r1",
            list(prompt),
            SamplingParams(max_tokens=20),
            None,
            block_hasher=hasher,
        )
        computed, num_hit = mgr.get_computed_blocks(r1)[:2]
        assert mgr.allocate_slots(r1, len(prompt), num_hit, computed) is not None
        r1.num_computed_tokens = len(prompt)
        trace = [_snapshot(mgr, ("r1",))]
        for step in range(12):
            mgr.new_step_starts()
            r1.append_output_token_ids(100 + step)
            assert mgr.allocate_slots(r1, 1) is not None
            r1.num_computed_tokens += 1
            trace.append(_snapshot(mgr, ("r1",)))
        mgr.free(r1)
        trace.append(_snapshot(mgr, ("r1",)))
        return trace, plan

    off_trace, off_plan = _run(False)
    on_trace, on_plan = _run(True)
    assert off_plan is None
    assert on_plan is not None
    assert on_plan.skips > 0
    assert on_trace == off_trace


def test_kv_twin_groups_does_not_enable_mamba_replay_when_feature_off(monkeypatch):
    """Enabling tpu_kv_twin_groups when model_features.kv_coord_group_replay is
    False must include only FullAttention/SlidingWindow twins, not Mamba align."""
    init_none_hash(sha256)
    block_size = 16
    features = model_features.SharedFeatures(kv_coord_group_replay=False)
    monkeypatch.setattr(model_features, "current", lambda: features)
    attn_spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((1, 64),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        page_size_padded=attn_spec.page_size_bytes,
    )
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([f"full_{i}"], attn_spec) for i in range(3)]
        + [KVCacheGroupSpec([f"mamba_{i}"], mamba_spec) for i in range(3)],
    )
    mgr = KVCacheManager(
        kv_cache_config=config,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    plan = kv_twin_groups.install(mgr.coordinator)
    assert plan is not None
    assert plan.groups == [(0, [1, 2])]


def test_kv_twin_groups_scheduler_transitions_disabled_and_enabled(monkeypatch):
    """patch_scheduler_for_twins wraps Scheduler.__init__ once and respects
    tpu_kv_twin_groups per engine across disabled->enabled and enabled->disabled."""
    init_none_hash(sha256)
    created_order: list[str] = []

    def fake_scheduler_init(self, vllm_config, *args, **kwargs):
        self.vllm_config = vllm_config
        self.kv_cache_manager = _make_full_swa_manager()
        # Simulate connector.bind_kv_cache_manager running inside orig_init.
        created_order.append("orig_init")

    monkeypatch.setattr(Scheduler, "__init__", fake_scheduler_init)
    kv_twin_groups.patch_scheduler_for_twins()
    wrapped = Scheduler.__init__
    # Second call is a no-op (idempotent).
    kv_twin_groups.patch_scheduler_for_twins()
    assert Scheduler.__init__ is wrapped
    assert Scheduler.__dict__.get("_tpu_twin_patch") is True

    # Transition 1: disabled -> enabled
    s_off_1 = Scheduler(_make_vllm_config(False))  # type: ignore[call-arg]
    assert getattr(s_off_1.kv_cache_manager.coordinator, "_tpu_twins", None) is None
    assert kv_coord_replay._plan(s_off_1.kv_cache_manager.coordinator) is None

    s_on = Scheduler(_make_vllm_config(True))  # type: ignore[call-arg]
    plan_on = getattr(s_on.kv_cache_manager.coordinator, "_tpu_twins", None)
    assert plan_on is not None
    assert plan_on.groups == [(0, [1, 2]), (3, [4])]

    # Transition 2: enabled -> disabled (must not leak twins onto s_off_2)
    s_off_2 = Scheduler(_make_vllm_config(False))  # type: ignore[call-arg]
    assert getattr(s_off_2.kv_cache_manager.coordinator, "_tpu_twins", None) is None
    assert kv_coord_replay._plan(s_off_2.kv_cache_manager.coordinator) is None
    assert len(created_order) == 3


def test_kv_twin_groups_preserves_existing_pool_get_new_blocks_wrapper():
    """Twin installation never mutates vars(block_pool) (compatible with #2428's
    bind_gpu_block_pool) and preserves pre-existing get_new_blocks wrappers
    across both admission and tracked replay decode steps."""
    init_none_hash(sha256)

    # First check an unwrapped pool keeps "get_new_blocks" out of vars(pool).
    unwrapped_mgr = _make_full_swa_manager()
    assert "get_new_blocks" not in vars(unwrapped_mgr.block_pool)
    assert kv_twin_groups.install(unwrapped_mgr.coordinator) is not None
    assert "get_new_blocks" not in vars(unwrapped_mgr.block_pool)

    # Now wrap pool.get_new_blocks BEFORE install() (as #2428's
    # bind_gpu_block_pool does during Scheduler.__init__) and verify both
    # admission and a tracked block-boundary decode invoke the wrapper for all
    # 5 groups (3 full + 2 SWA).
    mgr = _make_full_swa_manager()
    pool = mgr.block_pool
    calls = 0
    orig_get = pool.get_new_blocks

    def counting_get_new_blocks(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_get(*args, **kwargs)

    pool.get_new_blocks = counting_get_new_blocks  # type: ignore[method-assign]
    plan = kv_twin_groups.install(mgr.coordinator)
    assert plan is not None
    assert pool.get_new_blocks is counting_get_new_blocks

    hasher = get_request_block_hasher(16, sha256)
    mgr.new_step_starts()
    r1 = Request(
        "r1", list(range(16)), SamplingParams(max_tokens=8), None, block_hasher=hasher
    )
    computed, num_hit = mgr.get_computed_blocks(r1)[:2]
    assert mgr.allocate_slots(r1, 16, num_hit, computed) is not None
    r1.num_computed_tokens = 16
    assert calls == 5
    assert plan.tracks("r1")

    # Decode across the block boundary (token 17 -> block 1) via plan.drive()
    # and _CountingPool: all 5 groups must allocate through counting_get_new_blocks.
    mgr.new_step_starts()
    r1.append_output_token_ids(100)
    assert mgr.allocate_slots(r1, 1) is not None
    r1.num_computed_tokens += 1
    assert calls == 10
    mgr.free(r1)


def test_kv_twin_groups_remove_skipped_blocks_shared_prefix():
    """Shared-prefix SWA requests decrement ref_cnt > 1 without changing
    get_num_free_blocks(); twins must still run so blocks are freed on time."""
    init_none_hash(sha256)
    bs = 16

    def _run(enable_twins: bool) -> list[int]:
        full_spec = FullAttentionSpec(
            block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
        )
        swa_spec = SlidingWindowSpec(
            block_size=bs,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.bfloat16,
            sliding_window=64,
        )
        config = KVCacheConfig(
            num_blocks=200,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["full"], full_spec)]
            + [KVCacheGroupSpec([f"swa_{i}"], swa_spec) for i in range(3)],
        )
        mgr = KVCacheManager(
            kv_cache_config=config,
            max_model_len=512,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
        )
        plan = None
        if enable_twins:
            plan = kv_twin_groups.install(mgr.coordinator)
            assert plan is not None
            assert plan.groups == [(1, [2, 3])]

        hasher = get_request_block_hasher(bs, sha256)
        reqs = [
            Request(
                rid,
                list(range(129)),
                SamplingParams(max_tokens=99),
                None,
                block_hasher=hasher,
            )
            for rid in ("A", "B")
        ]
        for r in reqs:
            mgr.new_step_starts()
            blocks, hit = mgr.get_computed_blocks(r)[:2]
            if r.request_id == "B":
                assert hit > 0
            assert mgr.allocate_slots(r, r.num_tokens - hit, hit, blocks) is not None
            r.num_computed_tokens = r.num_tokens

        free: list[int] = []
        for step in range(96):
            mgr.new_step_starts()
            for i, r in enumerate(reqs):
                r.append_output_token_ids(1000 * (i + 1) + step)
                assert mgr.allocate_slots(r, 1) is not None
                r.num_computed_tokens += 1
            free.append(mgr.block_pool.get_num_free_blocks())
        if enable_twins:
            assert plan is not None and plan.skips > 0
        for r in reqs:
            mgr.free(r)
        return free

    assert _run(enable_twins=True) == _run(enable_twins=False)


def test_kv_twin_groups_partial_tail_block_caching():
    """Partial-tail block caching (block_size = 2 * hash_block_size under
    DCP + Mamba align, prompt ending mid-block) must register entries for all
    twin groups so a subsequent request gets the same prefix hit and events as
    with twins off."""
    init_none_hash(sha256)
    hash_block_size = 16
    dcp_world_size = 2

    def _run_partial_tail(enable_twins: bool):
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
        plan = kv_twin_groups.install(mgr.coordinator) if enable_twins else None

        hasher = get_request_block_hasher(hash_block_size, sha256)
        prompt = list(range(20))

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
        return num_hit2, events, plan

    off_hit, off_events, off_plan = _run_partial_tail(False)
    on_hit, on_events, on_plan = _run_partial_tail(True)
    assert off_plan is None
    assert on_plan is not None
    assert off_hit == hash_block_size
    assert on_hit == off_hit
    assert on_events == off_events


def test_kv_twin_groups_allowlist_and_scalar_eligibility():
    """Only exact allowlisted manager classes matching spec, pool, and scalar
    attributes (excluding kv_cache_group_id) are eligible as twins."""

    class _FullSub(FullAttentionManager):
        pass

    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    diff_head_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16
    )
    pool_a = object()
    pool_b = object()

    def _stub(
        cls,
        gid: int,
        pool: object,
        extra_flag: bool = False,
        kv_spec: object = spec,
    ):
        m = object.__new__(cls)
        m.kv_cache_group_id = gid
        m.kv_cache_spec = kv_spec
        m.block_pool = pool
        m.extra_flag = extra_flag
        return m

    coord = SimpleNamespace(
        single_type_managers=[
            _stub(FullAttentionManager, 0, pool_a),
            _stub(FullAttentionManager, 1, pool_a),
            _stub(FullAttentionManager, 2, pool_a, extra_flag=True),
            _stub(FullAttentionManager, 3, pool_a, kv_spec=diff_head_spec),
            _stub(FullAttentionManager, 4, pool_b),
            _stub(_FullSub, 5, pool_a),
            _stub(_FullSub, 6, pool_a),
            _stub(SlidingWindowManager, 7, pool_a),
        ]
    )
    assert kv_twin_groups.eligible_twin_groups(coord) == [(0, [1])]
    # Single group or no twins -> install returns None.
    single_coord = SimpleNamespace(
        single_type_managers=[_stub(FullAttentionManager, 0, pool_a)]
    )
    assert kv_twin_groups.install(single_coord) is None


def test_kv_twin_groups_install_bailouts(monkeypatch):
    """install() returns None and leaves coordinator unmutated when prefix
    caching is off (KVCacheCoordinatorNoPrefixCache) or when upstream source
    hashes mismatch."""
    init_none_hash(sha256)
    block_size = 16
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
            for i in range(2)
        ],
    )

    # 1. Non-Hybrid coordinator (prefix caching disabled).
    no_pc_mgr = KVCacheManager(
        kv_cache_config=config,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=False,
    )
    assert not isinstance(no_pc_mgr.coordinator, HybridKVCacheCoordinator)
    assert kv_twin_groups.install(no_pc_mgr.coordinator) is None
    assert kv_coord_replay._EXTRA_GROUPS_ATTR not in no_pc_mgr.coordinator.__dict__
    assert kv_coord_replay._PLAN_ATTR not in no_pc_mgr.coordinator.__dict__

    # 2. Hybrid coordinator with mismatched upstream source hashes.
    hybrid_mgr = _make_full_swa_manager(block_size=block_size)
    monkeypatch.setitem(
        kv_coord_replay._UPSTREAM_SOURCES, "remove_skipped_blocks", "0" * 16
    )
    assert kv_twin_groups.install(hybrid_mgr.coordinator) is None
    assert kv_coord_replay._EXTRA_GROUPS_ATTR not in hybrid_mgr.coordinator.__dict__
    assert kv_coord_replay._PLAN_ATTR not in hybrid_mgr.coordinator.__dict__
