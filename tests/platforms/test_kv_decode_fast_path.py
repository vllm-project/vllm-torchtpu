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
"""Steady decode steps skip the per-group KV bookkeeping and change nothing.

See `vllm_torchtpu.core.kv_decode_fast_path`. Two scheduler-side KV cache
managers with the served Qwen3.8-Flash decode groups (65 groups) replay the
same async-scheduler trace in lock step, one with the fast path and one
without: admissions with local prefix hits and connector loads, MTP decode
with rejected drafts, finishes, preemption and re-prefill under memory
pressure. After every step the block tables, the per-group bookkeeping, the
free-block queue order, every block's reference count and hash, the
prefix-cache maps and the same-step unwritten set must be equal, and so must
every ``allocate_slots`` result.
"""

import inspect
import sys

import pytest
import torch
from model_features_test_utils import turn_on
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputSchedulerConnector,
)
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from tests.platforms import kv_decode_replay as replay
from vllm_torchtpu.core import internal_dcp_fine_prefix
from vllm_torchtpu.core import kv_decode_fast_path as fast_path
from vllm_torchtpu.core import mamba_checkpoint_retention as mcr

# Class attributes the engine-core patches below replace; restored after
# each test.
_PATCHED = (
    (BlockPool, "free_blocks"),
    (BlockPool, "_tpu_lifo_free_patch"),
    (BlockPool, "_insert_block_hash"),
    (BlockPool, "get_cached_block"),
    (KVCacheManager, "new_step_starts"),
    (AuxOutputSchedulerConnector, "_gpu_cached"),
    (kv_cache_utils, "resolve_cache_hit_alignment_tokens"),
    (HybridKVCacheCoordinator, "__init__"),
    (KVCacheCoordinator, "free"),
    (KVCacheCoordinator, "pop_blocks_for_free"),
    (KVCacheManager, "allocate_slots"),
    (KVCacheManager, "cache_blocks"),
    (KVCacheManager, "free"),
    (KVCacheManager, "pop_blocks_for_free"),
    (KVCacheManager, "remove_skipped_blocks"),
)


@pytest.fixture(
    params=[
        pytest.param((mcr.OFF, False), id="retention_off"),
        pytest.param((mcr.OWN, False), id="retention_on"),
        pytest.param((mcr.OWN_AND_HIT, False), id="pin_hit"),
        pytest.param((mcr.OWN, True), id="partial_hits"),
    ]
)
def served_patches(request, monkeypatch):
    """The engine core's KV patches as served, plus the fast path."""
    import vllm_torchtpu

    retention_mode, partial_hits = request.param
    for owner, name in _PATCHED:
        cur = getattr(owner, name, False)
        monkeypatch.setattr(
            owner,
            name,
            inspect.unwrap(cur) if callable(cur) else cur,
            raising=False,
        )
    monkeypatch.setattr(internal_dcp_fine_prefix, "_installed", False)
    engine_core = sys.modules.get("vllm.v1.engine.core")
    if engine_core is not None and hasattr(
        engine_core, "resolve_cache_hit_alignment_tokens"
    ):
        monkeypatch.setattr(
            engine_core,
            "resolve_cache_hit_alignment_tokens",
            inspect.unwrap(engine_core.resolve_cache_hit_alignment_tokens),
        )
    turn_on(
        monkeypatch,
        mamba_checkpoint_retention=retention_mode,
        internal_dcp_fine_prefix=partial_hits,
        internal_dcp_fine_prefix_seq_tail=partial_hits,
    )
    KVCacheSpecRegistry.get_manager_class(
        FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    )
    mcr.register_retained_checkpoint_mamba_spec()
    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    internal_dcp_fine_prefix.patch_internal_dcp_fine_prefix_hits()
    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    mcr.patch_mamba_checkpoint_free_order()
    assert fast_path.check_fingerprints() == []
    fast_path.patch_kv_decode_fast_path()
    assert getattr(KVCacheManager.allocate_slots, fast_path._PATCH_FLAG, False)
    return partial_hits


def _count_coordinator_calls(manager) -> dict:
    """Counts the manager's per-group walks (instance attributes only)."""
    counts = {"cache_blocks": 0, "get_num_blocks_to_allocate": 0}
    coordinator = manager.coordinator
    for name in counts:
        method = getattr(coordinator, name)

        def counted(*args, _method=method, _name=name, **kwargs):
            counts[_name] += 1
            return _method(*args, **kwargs)

        setattr(coordinator, name, counted)
    return counts


@pytest.mark.parametrize(
    "seed,max_num_seqs,num_blocks,steps",
    [
        # Under memory pressure: preemption and local re-prefill.
        (1, 24, 9_000, 300),
        # No pressure: long steady decode runs and many finishes.
        (2, 32, 40_000, 400),
    ],
)
def test_fast_path_replay_matches_upstream_every_step(
    served_patches, monkeypatch, seed, max_num_seqs, num_blocks, steps
):
    config, scheduler_block, hash_block = replay.served_kv_cache_config(
        monkeypatch,
        num_blocks,
        cache_hit_alignment_tokens=512 if served_patches else None,
    )
    worlds = []
    for enabled in (True, False):
        manager = replay.make_manager(config, scheduler_block, hash_block)
        if not enabled:
            manager.__dict__[fast_path._STATE] = None
        world = replay.World(
            manager,
            seed=seed,
            max_num_seqs=max_num_seqs,
            hash_block=hash_block,
            scheduler_block=scheduler_block,
        )
        worlds.append((world, _count_coordinator_calls(manager)))
    (fast, fast_calls), (base, base_calls) = worlds
    state = fast_path._state(fast.kv)
    assert state is not None
    assert state.partial_hits is served_patches
    for step in range(steps):
        fast.step()
        base.step()
        fast_state = replay.snapshot(fast)
        base_state = replay.snapshot(base)
        if fast_state != base_state:
            diff = [key for key in base_state if fast_state[key] != base_state[key]]
            pytest.fail(f"step {step}: state differs in {diff}")
    assert base.finished > 0 and base.loads > 0
    if num_blocks < 10_000:
        assert base.preemptions > 0
    # The fast path took most steady calls.
    assert fast_calls["cache_blocks"] < base_calls["cache_blocks"] / 4
    assert (
        fast_calls["get_num_blocks_to_allocate"]
        < base_calls["get_num_blocks_to_allocate"] / 4
    )


def test_fingerprints_cover_every_function_the_thresholds_encode(monkeypatch):
    import vllm_torchtpu

    for owner, name in _PATCHED:
        cur = getattr(owner, name, False)
        monkeypatch.setattr(
            owner,
            name,
            inspect.unwrap(cur) if callable(cur) else cur,
            raising=False,
        )
    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    mcr.patch_mamba_checkpoint_free_order()
    assert fast_path._FINGERPRINTS
    assert all(value for value in fast_path._FINGERPRINTS.values())
    assert set(fast_path._analysed_functions()) == set(fast_path._FINGERPRINTS)


def test_fingerprints_match_installed_vllm(monkeypatch):
    import vllm_torchtpu

    for owner, name in _PATCHED:
        cur = getattr(owner, name, False)
        monkeypatch.setattr(
            owner,
            name,
            inspect.unwrap(cur) if callable(cur) else cur,
            raising=False,
        )
    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    mcr.patch_mamba_checkpoint_free_order()
    assert fast_path.check_fingerprints() == []


def test_patch_is_inert_when_off_and_fails_closed_on_mismatch(monkeypatch):
    for owner, name in _PATCHED:
        cur = getattr(owner, name, False)
        monkeypatch.setattr(
            owner,
            name,
            inspect.unwrap(cur) if callable(cur) else cur,
            raising=False,
        )
    orig = KVCacheManager.allocate_slots

    monkeypatch.delenv("VLLM_TPU_KV_DECODE_FAST_PATH", raising=False)
    fast_path.patch_kv_decode_fast_path()
    assert KVCacheManager.allocate_slots is orig

    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    monkeypatch.setattr(
        fast_path, "check_fingerprints", lambda: ["KVCacheManager.allocate_slots"]
    )
    fast_path.patch_kv_decode_fast_path()
    assert KVCacheManager.allocate_slots is orig


def test_patch_allows_qsa_seq_tail_free_wrapper_and_rejects_unknown(monkeypatch):
    from functools import wraps

    for owner, name in _PATCHED:
        cur = getattr(owner, name, False)
        monkeypatch.setattr(
            owner,
            name,
            inspect.unwrap(cur) if callable(cur) else cur,
            raising=False,
        )
    orig_allocate = KVCacheManager.allocate_slots
    orig_free = KVCacheManager.free

    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    monkeypatch.setattr(fast_path, "check_fingerprints", lambda: [])

    @wraps(orig_free)
    def unknown_free(self, *args, **kwargs):
        return orig_free(self, *args, **kwargs)

    monkeypatch.setattr(KVCacheManager, "free", unknown_free)
    fast_path.patch_kv_decode_fast_path()
    assert KVCacheManager.allocate_slots is orig_allocate

    # An unknown wrapper hidden underneath an allowed wrapper must still fail closed.
    @wraps(unknown_free)
    def allowed_over_unknown(self, *args, **kwargs):
        return unknown_free(self, *args, **kwargs)

    allowed_over_unknown._tpu_internal_dcp_fine_prefix_patch = True
    monkeypatch.setattr(KVCacheManager, "free", allowed_over_unknown)
    fast_path.patch_kv_decode_fast_path()
    assert KVCacheManager.allocate_slots is orig_allocate

    # An unknown wrapper placed on top of an allowed wrapper inherits the
    # inner flag via functools.wraps and must still fail closed.
    @wraps(orig_free)
    def fine_prefix_free(self, *args, **kwargs):
        return orig_free(self, *args, **kwargs)

    fine_prefix_free._tpu_internal_dcp_fine_prefix_patch = True

    @wraps(fine_prefix_free)
    def unknown_over_allowed(self, *args, **kwargs):
        return fine_prefix_free(self, *args, **kwargs)

    monkeypatch.setattr(KVCacheManager, "free", unknown_over_allowed)
    fast_path.patch_kv_decode_fast_path()
    assert KVCacheManager.allocate_slots is orig_allocate

    # A two-level chain of allowed wrappers must be accepted.
    @wraps(fine_prefix_free)
    def qsa_free(self, *args, **kwargs):
        return fine_prefix_free(self, *args, **kwargs)

    qsa_free._tpu_qsa_seq_tail_patch = True
    monkeypatch.setattr(KVCacheManager, "free", qsa_free)
    fast_path.patch_kv_decode_fast_path()
    assert getattr(KVCacheManager.allocate_slots, fast_path._PATCH_FLAG, False)


@pytest.mark.parametrize("prompt_len", [6_000, 6_144, 6_145, 7_000])
def test_fast_path_single_token_steps_match_at_every_boundary(
    served_patches, monkeypatch, prompt_len
):
    """One-token steps reach every threshold exactly, tail on and off.

    6,145 has ``(prompt_len - 1) // 512 * 512 == 6,144``, a scheduler-block
    multiple (no prompt-tail entry). The others (including exact 6,144, whose
    resend limit is 5,632) leave the prompt's last hash block inside a
    main-KV block.
    """
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request, RequestStatus

    config, scheduler_block, hash_block = replay.served_kv_cache_config(
        monkeypatch,
        4_000,
        cache_hit_alignment_tokens=512 if served_patches else None,
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(hash_block, sha256)
    managers, requests = [], []
    for enabled in (True, False):
        manager = replay.make_manager(config, scheduler_block, hash_block)
        if not enabled:
            manager.__dict__[fast_path._STATE] = None
        managers.append(manager)
        requests.append(
            Request(
                "r",
                list(range(prompt_len)),
                SamplingParams(max_tokens=5_000),
                None,
                block_hasher=hasher,
            )
        )
    state = fast_path._state(managers[0])
    assert state is not None
    assert state.partial_hits is served_patches
    counts = _count_coordinator_calls(managers[0])

    def check(where):
        world_states = []
        for manager in managers:
            world = replay.World.__new__(replay.World)
            world.kv, world.log = manager, []
            world_states.append(replay.snapshot(world))
        assert world_states[0] == world_states[1], where

    for manager, request in zip(managers, requests):
        start = 0
        while start < prompt_len:
            end = min(prompt_len, start + scheduler_block)
            blocks = manager.allocate_slots(
                request, end - start, num_lookahead_tokens=3
            )
            assert blocks is not None
            request.num_computed_tokens = start = end
        request.status = RequestStatus.RUNNING
        request.append_output_token_ids(10_000)
    check("prefill")
    for step in range(2_300):
        results = []
        for manager, request in zip(managers, requests):
            blocks = manager.allocate_slots(request, 1, num_lookahead_tokens=3)
            results.append(tuple(tuple(b.block_id for b in g) for g in blocks.blocks))
            request.num_computed_tokens += 1
            request.append_output_token_ids(10_001 + step)
            manager.cache_blocks(request, request.num_computed_tokens)
        assert results[0] == results[1], step
        check(step)
    # Every threshold was crossed and most steps skipped the groups.
    assert counts["get_num_blocks_to_allocate"] < 2_300 / 4


def test_pop_blocks_for_free_and_remove_skipped_blocks_invalidate_plan(
    served_patches, monkeypatch
):
    """Explicit plan invalidation on remove_skipped_blocks and pop_blocks_for_free."""
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request, RequestStatus

    config, scheduler_block, hash_block = replay.served_kv_cache_config(
        monkeypatch, 4_000
    )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(hash_block, sha256)
    managers, requests = [], []
    for enabled in (True, False):
        manager = replay.make_manager(config, scheduler_block, hash_block)
        if not enabled:
            manager.__dict__[fast_path._STATE] = None
        managers.append(manager)
        requests.append(
            Request(
                "r",
                list(range(6_000)),
                SamplingParams(max_tokens=100),
                None,
                block_hasher=hasher,
            )
        )

    for manager, req in zip(managers, requests):
        start = 0
        while start < 6_000:
            end = min(6_000, start + scheduler_block)
            assert (
                manager.allocate_slots(req, end - start, num_lookahead_tokens=3)
                is not None
            )
            req.num_computed_tokens = start = end
        req.status = RequestStatus.RUNNING
        req.append_output_token_ids(10_000)
        manager.cache_blocks(req, req.num_computed_tokens)

    state = fast_path._state(managers[0])
    assert state is not None
    # One steady decode step ensures the plan is cached in every retention mode.
    for manager, req in zip(managers, requests):
        assert manager.allocate_slots(req, 1, num_lookahead_tokens=3) is not None
        req.num_computed_tokens += 1
        req.append_output_token_ids(10_001)
        manager.cache_blocks(req, req.num_computed_tokens)
    assert "r" in state.plans

    for manager, req in zip(managers, requests):
        manager.remove_skipped_blocks(req.request_id, req.num_computed_tokens)
    assert "r" not in state.plans

    for manager, req in zip(managers, requests):
        assert manager.allocate_slots(req, 1, num_lookahead_tokens=3) is not None
        req.num_computed_tokens += 1
        req.append_output_token_ids(10_002)
        manager.cache_blocks(req, req.num_computed_tokens)
    assert "r" in state.plans

    world_states = []
    for manager in managers:
        world = replay.World.__new__(replay.World)
        world.kv, world.log = manager, []
        world_states.append(replay.snapshot(world))
    assert world_states[0] == world_states[1]

    blocks_fast = managers[0].pop_blocks_for_free(requests[0])
    blocks_base = managers[1].pop_blocks_for_free(requests[1])
    assert "r" not in state.plans
    assert [b.block_id for b in blocks_fast] == [b.block_id for b in blocks_base]


@pytest.mark.parametrize(
    "case,expected_reason",
    [
        ("non_hybrid_coordinator", "coordinator UnitaryKVCacheCoordinator"),
        ("caching_disabled", "prefix caching off"),
        ("use_eagle", "EAGLE block drop"),
        ("mamba_mode_all", "mamba_cache_mode all"),
        ("mamba_prefill_checkpoints", "Mamba prefill checkpoint blocks"),
        ("mamba_block_larger_than_hash", "Mamba block larger than the hash block"),
        ("unsupported_manager_type", "manager SlidingWindowManager"),
    ],
)
def test_build_state_rejects_unsupported_managers_and_delegates_to_upstream(
    monkeypatch, case, expected_reason
):
    """Every fail-closed gate in _build_state disables the fast path cleanly."""
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
        SlidingWindowSpec,
    )
    from vllm.v1.request import Request, RequestStatus

    for owner, name in _PATCHED:
        cur = getattr(owner, name, False)
        monkeypatch.setattr(
            owner,
            name,
            inspect.unwrap(cur) if callable(cur) else cur,
            raising=False,
        )
    monkeypatch.setenv("VLLM_TPU_KV_DECODE_FAST_PATH", "1")
    fast_path.patch_kv_decode_fast_path()
    assert getattr(KVCacheManager.allocate_slots, fast_path._PATCH_FLAG, False)

    page_bytes = 64 * 1 * 64 * 2
    attn_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
        page_size_padded=page_bytes,
    )
    mamba_align = MambaSpec(
        block_size=16,
        shapes=((1, 64),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        page_size_padded=page_bytes,
    )
    scheduler_block = 16
    hash_block = 16
    enable_caching = True
    use_eagle = False
    if case == "non_hybrid_coordinator":
        groups = [KVCacheGroupSpec(["attn"], attn_spec)]
    elif case == "caching_disabled":
        groups = [
            KVCacheGroupSpec(["attn"], attn_spec),
            KVCacheGroupSpec(["mamba"], mamba_align),
        ]
        enable_caching = False
    elif case == "use_eagle":
        groups = [
            KVCacheGroupSpec(["attn"], attn_spec),
            KVCacheGroupSpec(["mamba"], mamba_align),
        ]
        use_eagle = True
    elif case in ("mamba_mode_all", "mamba_prefill_checkpoints"):
        groups = [
            KVCacheGroupSpec(["attn"], attn_spec),
            KVCacheGroupSpec(["mamba"], mamba_align),
        ]
    elif case == "mamba_block_larger_than_hash":
        attn_32 = FullAttentionSpec(
            block_size=32,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
            page_size_padded=page_bytes,
        )
        mamba_32 = MambaSpec(
            block_size=32,
            shapes=((1, 64),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
            page_size_padded=page_bytes,
        )
        groups = [
            KVCacheGroupSpec(["attn"], attn_32),
            KVCacheGroupSpec(["mamba"], mamba_32),
        ]
        scheduler_block = 32
        hash_block = 16
    elif case == "unsupported_manager_type":
        swa_spec = SlidingWindowSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
            sliding_window=32,
            page_size_padded=page_bytes,
        )
        groups = [
            KVCacheGroupSpec(["attn"], attn_spec),
            KVCacheGroupSpec(["swa"], swa_spec),
        ]
    else:
        raise AssertionError(case)

    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )
    manager = KVCacheManager(
        kv_cache_config=config,
        max_model_len=1024,
        scheduler_block_size=scheduler_block,
        hash_block_size=hash_block,
        enable_caching=enable_caching,
        use_eagle=use_eagle,
    )
    if case == "mamba_mode_all":
        manager.coordinator.single_type_managers[1].mamba_cache_mode = "all"
    elif case == "mamba_prefill_checkpoints":
        manager.coordinator.single_type_managers[1].has_prefill_checkpoint_blocks = True

    reasons: list[str] = []
    monkeypatch.setattr(
        fast_path.logger,
        "info_once",
        lambda msg, *args: reasons.append(msg % args if args else msg),
    )
    assert fast_path._state(manager) is None
    assert reasons == [f"KV decode fast path off for this engine: {expected_reason}."]
    init_none_hash(sha256)
    req = Request(
        "r",
        list(range(20)),
        SamplingParams(max_tokens=8),
        None,
        block_hasher=get_request_block_hasher(hash_block, sha256),
    )
    blocks = manager.allocate_slots(req, 20)
    assert blocks is not None
    req.num_computed_tokens = 20
    req.status = RequestStatus.RUNNING
    req.append_output_token_ids(100)
    manager.cache_blocks(req, req.num_computed_tokens)
    assert manager.allocate_slots(req, 1) is not None
    manager.free(req)
