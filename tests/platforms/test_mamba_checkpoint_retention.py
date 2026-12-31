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
"""Unit tests for core/mamba_checkpoint_retention.py: a hybrid hit needs the
attention KV of the prefix and the state block at the hit boundary, so both
must stay usable together through prefill, decode and free."""

import inspect
from unittest.mock import MagicMock

import pytest
import torch
from mamba_manager_test_utils import Geometry, make_kv_cache_manager, make_request
from model_features_test_utils import turn_on
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    create_single_type_manager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpecKind,
    MambaSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu import model_features, patch_registry
from vllm_torchtpu.core import mamba_checkpoint_retention as mcr
from vllm_torchtpu.core.runner_slot_mamba import RunnerSlotMambaManager

B = 16
ATTN, STATE = 0, 1  # Group ids in make_kv_cache_manager.
PROMPT = list(range(40))
# Replay boundary of a 40-token prompt: (40 - 1) // 16 * 16 = 32.
BOUNDARY = 32
PLAIN = Geometry(block=B, hash_block=B, spec_blocks=0, budget=512, retention=0)
GEOMETRIES = [
    PLAIN,
    Geometry(block=B, hash_block=B, spec_blocks=2, budget=512, retention=0),
    Geometry(
        block=B, hash_block=B, spec_blocks=1, budget=512, retention=0, lookahead=1
    ),
]
_PATCHED = ((KVCacheCoordinator, "free"), (KVCacheCoordinator, "pop_blocks_for_free"))


def _unpatch(monkeypatch):
    # Start from upstream. The same-step hit patch, if another test in this
    # process installed it, would hide every hit since no `schedule()` runs.
    for owner, name in (
        *_PATCHED,
        (BlockPool, "get_cached_block"),
        (BlockPool, "_insert_block_hash"),
    ):
        monkeypatch.setattr(owner, name, inspect.unwrap(getattr(owner, name)))


def _enable(monkeypatch, mode: str) -> None:
    _unpatch(monkeypatch)
    turn_on(monkeypatch, mamba_checkpoint_retention=mode)
    mcr.patch_mamba_checkpoint_free_order()


@pytest.fixture
def own(monkeypatch):
    _enable(monkeypatch, mcr.OWN)


@pytest.fixture
def own_and_hit(monkeypatch):
    _enable(monkeypatch, mcr.OWN_AND_HIT)


def _manager(geometry: Geometry = PLAIN) -> KVCacheManager:
    manager = make_kv_cache_manager(
        geometry, num_blocks=96, mamba_manager_cls=mcr.RetainedCheckpointMambaManager
    )
    assert isinstance(_state(manager), mcr.RetainedCheckpointMambaManager)
    return manager


def _request(request_id: str, tokens: list[int], lookahead: int = 0) -> Request:
    return make_request(request_id, tokens, B, lookahead=lookahead)


def _run(
    manager: KVCacheManager, request: Request, num_decode: int, chunk: int = 0
) -> int:
    """Admit, prefill in chunks of `chunk` tokens (0: one chunk), then decode
    one token a step. Returns the prefix hit."""
    manager.new_step_starts()
    blocks, hit = manager.get_computed_blocks(request)[:2]
    start, first = hit, True
    while start < request.num_tokens:
        end = min(request.num_tokens, start + chunk) if chunk else request.num_tokens
        manager.new_step_starts()
        assert (
            manager.allocate_slots(
                request,
                end - start,
                hit if first else 0,
                blocks if first else None,
            )
            is not None
        )
        first = False
        request.num_computed_tokens = start = end
    request.append_output_token_ids(10_000)
    for i in range(num_decode):
        manager.new_step_starts()
        assert manager.allocate_slots(request, 1) is not None
        request.num_computed_tokens += 1
        request.append_output_token_ids(10_001 + i)
    return hit


def _state(manager: KVCacheManager) -> MambaManager:
    return manager.coordinator.single_type_managers[STATE]


def _cached_state_block(manager: KVCacheManager, request: Request, tokens: int):
    """The state block cached at token boundary `tokens`, if any."""
    blocks = manager.block_pool.get_cached_block(
        request.block_hashes[tokens // B - 1], [STATE]
    )
    return None if blocks is None else blocks[0]


def _free_queue_ids(manager: KVCacheManager) -> list[int]:
    return [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ]


def _attention_ids(manager: KVCacheManager, request_id: str) -> list[int]:
    blocks = manager.coordinator.single_type_managers[ATTN].req_to_blocks[request_id]
    return [b.block_id for b in blocks if b.block_hash is not None]


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_published_checkpoints_stay_pinned_and_leave_after_the_kv(own, geometry):
    manager = _manager(geometry)
    request = _request("r", PROMPT, lookahead=geometry.lookahead)
    _run(manager, request, num_decode=5)
    pinned = list(_state(manager)._pinned_checkpoints["r"])
    assert pinned
    for block in pinned:
        assert block.block_hash is not None and block.ref_cnt == 1
        assert block.block_id not in _free_queue_ids(manager)
    kv = _attention_ids(manager, "r")

    manager.free(request)

    queue = _free_queue_ids(manager)
    for block in pinned:
        assert block.block_hash is not None
        assert all(queue.index(block.block_id) > queue.index(k) for k in kv)
    # Tail first: the prompt's last cached KV block goes before its first.
    assert queue.index(kv[-1]) < queue.index(kv[0])


@pytest.mark.parametrize("chunk", [0, B])
def test_prompt_checkpoint_stays_pinned_through_decode(own, monkeypatch, chunk):
    warn = MagicMock(wraps=mcr.logger.warning)
    monkeypatch.setattr(mcr.logger, "warning", warn)
    manager = _manager()
    request = _request("r", PROMPT)
    _run(manager, request, num_decode=5, chunk=chunk)
    checkpoint = _cached_state_block(manager, request, BOUNDARY)
    assert checkpoint is not None
    # Upstream frees it at decode start (ref_cnt 0, evictable).
    assert checkpoint.ref_cnt == 1
    assert checkpoint.block_id not in _free_queue_ids(manager)
    warn.assert_not_called()


@pytest.mark.parametrize("mode", [mcr.OWN, mcr.OWN_AND_HIT])
@pytest.mark.parametrize("retention", [None, 2 * B])
def test_nonzero_retention_interval_pins_nothing(monkeypatch, mode, retention):
    _enable(monkeypatch, mode)
    warn = MagicMock(wraps=mcr.logger.warning)
    monkeypatch.setattr(mcr.logger, "warning", warn)
    geometry = Geometry(
        block=B,
        hash_block=B,
        spec_blocks=0,
        budget=512,
        retention=retention,
    )
    manager = _manager(geometry)
    request = _request("r", PROMPT)
    _run(manager, request, num_decode=5)
    assert not _state(manager)._pinned_checkpoints
    checkpoint = _cached_state_block(manager, request, BOUNDARY)
    assert checkpoint is None or checkpoint.ref_cnt == 0
    warn.assert_called_once()
    assert warn.call_args.args[1:] == (mode, retention)


def test_pop_for_free_matches_free_order(own):
    freed, popped = _manager(), _manager()
    freed_req, popped_req = _request("r", PROMPT), _request("r", PROMPT)
    _run(freed, freed_req, num_decode=5)
    _run(popped, popped_req, num_decode=5)
    freed.free(freed_req)
    popped.block_pool.free_blocks(
        reversed(popped.coordinator.pop_blocks_for_free(popped_req))
    )
    assert _free_queue_ids(freed) == _free_queue_ids(popped)


def test_retry_of_previous_prompt_still_hits_prompt_checkpoint(own):
    manager = _manager()
    first = _request("turn1", PROMPT)
    _run(manager, first, num_decode=30)
    manager.free(first)

    retry = _request("retry", PROMPT + [5])
    assert _run(manager, retry, num_decode=1) == BOUNDARY


def test_decode_resume_boundary_held_until_free(own):
    """Under sparse retention, remove_skipped_blocks retains the latest
    decode-crossed boundary state until cache_blocks_on_free hashes it."""
    manager = _manager()
    request = _request("r", PROMPT)
    _run(manager, request, num_decode=10)
    state = _state(manager)
    resume_idx = 48 // B - 1
    held = state.req_to_blocks["r"][resume_idx]
    assert not held.is_null and held.block_hash is None
    manager.remove_skipped_blocks(
        "r", request.num_computed_tokens, request.num_prompt_tokens
    )
    assert state.req_to_blocks["r"][resume_idx] is held
    assert held.ref_cnt == 1
    manager.free(request)
    assert _cached_state_block(manager, request, 48) is held


def test_groups_with_different_block_sizes_free_by_block_end(own):
    """Attention groups with 16- and 32-token blocks interleave by the token
    each block ends at, so the common hit shrinks evenly from the tail."""
    init_none_hash(sha256)
    small = FullAttentionManager.layer_config(
        AttentionSpec(block_size=B, num_kv_heads=1, head_size=1, dtype=torch.float32)
    )
    large = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=2 * B, num_kv_heads=1, head_size=2, dtype=torch.float32
        )
    )
    state = mcr.RetainedCheckpointMambaManager.layer_config(
        MambaSpec(block_size=2 * B, shapes=((1,),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )
    config = KVCacheConfig(
        num_blocks=96,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"state": state}),
            KVCacheGroup.from_layers({"small": small}),
            KVCacheGroup.from_layers({"large": large}),
        ],
        prefix_cache_retention_interval=0,
    )
    manager = KVCacheManager(
        config,
        max_model_len=1024,
        scheduler_block_size=2 * B,
        hash_block_size=B,
        enable_caching=True,
    )
    request = _request("r", list(range(130)))
    _run(manager, request, num_decode=5, chunk=2 * B)
    managers = manager.coordinator.single_type_managers
    end_token = {
        block.block_id: (i + 1) * managers[gid].block_size
        for gid in (1, 2)
        for i, block in enumerate(managers[gid].req_to_blocks["r"])
    }
    pinned_ids = {block.block_id for block in managers[0]._pinned_checkpoints["r"]}
    assert pinned_ids

    manager.free(request)

    queue = _free_queue_ids(manager)
    ends = [end_token[b] for b in queue if b in end_token]
    assert len(ends) == len(end_token)
    assert ends == sorted(ends, reverse=True)
    last_attn_pos = max(queue.index(b) for b in end_token)
    assert all(queue.index(b) > last_attn_pos for b in pinned_ids)


def test_unpinned_hashed_state_blocks_leave_after_attention(own):
    """A hashed state block still in the table (not yet pinned) frees after
    every attention block, not ahead of or interleaved with them."""
    manager = _manager()
    request = _request("r", PROMPT)
    _run(manager, request, num_decode=0)
    state = _state(manager)
    assert not state._pinned_checkpoints.get("r")
    hashed_state_ids = {
        b.block_id
        for b in state.req_to_blocks["r"]
        if not b.is_null and b.block_hash is not None
    }
    assert hashed_state_ids
    kv = _attention_ids(manager, "r")
    assert len(kv) >= 2

    manager.free(request)

    queue = _free_queue_ids(manager)
    last_attn_pos = max(queue.index(b) for b in kv)
    assert all(queue.index(b) > last_attn_pos for b in hashed_state_ids)


def test_spec_swap_follows_the_feature(monkeypatch):
    base = MambaSpec(block_size=B, shapes=((1,),), dtypes=(torch.float32,))
    align = MambaManager.layer_config(base, enable_prefix_caching=True)
    none = MambaManager.layer_config(base, enable_prefix_caching=False)
    runner_slot = RunnerSlotMambaManager.layer_config(base)
    assert mcr.maybe_retained_checkpoint_mamba_spec(align) is align

    turn_on(monkeypatch, mamba_checkpoint_retention=mcr.OWN)
    swapped = mcr.maybe_retained_checkpoint_mamba_spec(align)
    assert swapped.manager_cls is mcr.RetainedCheckpointMambaManager
    assert swapped.spec.page_size_bytes == align.spec.page_size_bytes
    assert mcr.maybe_retained_checkpoint_mamba_spec(none) is none
    assert mcr.maybe_retained_checkpoint_mamba_spec(runner_slot) is runner_slot


def test_layer_config_creates_retained_checkpoint_manager(monkeypatch):
    """A swapped layer config builds RetainedCheckpointMambaManager and keeps
    KVCacheSpecKind.MAMBA, while unswapped layers stay MambaManager."""
    turn_on(monkeypatch, mamba_checkpoint_retention=mcr.OWN)
    base = MambaSpec(block_size=B, shapes=((1,),), dtypes=(torch.float32,))
    align = MambaManager.layer_config(base, enable_prefix_caching=True)
    retained = mcr.maybe_retained_checkpoint_mamba_spec(align)
    align_group = KVCacheGroup.from_layers({"m": align})
    retained_group = KVCacheGroup.from_layers({"m": retained})
    assert (
        get_kv_cache_kind(retained_group.manager_config, retained_group.distinct_specs)
        is KVCacheSpecKind.MAMBA
    )
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=B)
    retained_mgr = create_single_type_manager(
        retained_group,
        max_in_flight_tokens=64,
        max_model_len=256,
        block_pool=pool,
        kv_cache_group_id=0,
        scheduler_block_size=B,
        dcp_world_size=1,
        enable_caching=True,
    )
    align_mgr = create_single_type_manager(
        align_group,
        max_in_flight_tokens=64,
        max_model_len=256,
        block_pool=pool,
        kv_cache_group_id=0,
        scheduler_block_size=B,
        dcp_world_size=1,
        enable_caching=True,
    )
    assert type(retained_mgr) is mcr.RetainedCheckpointMambaManager
    assert type(align_mgr) is MambaManager


def test_free_order_patch_is_inert_when_off(monkeypatch):
    _unpatch(monkeypatch)
    model_features.configure(None)
    before = [getattr(owner, name) for owner, name in _PATCHED]
    assert mcr.patch_mamba_checkpoint_free_order() is None
    assert [getattr(owner, name) for owner, name in _PATCHED] != before
    # Without RetainedCheckpointMambaManager, both wrappers delegate to upstream.
    monkeypatch.setattr(mcr, "_eviction_order", MagicMock(side_effect=AssertionError))
    manager = make_kv_cache_manager(PLAIN, num_blocks=96)
    assert not mcr._retains(manager.coordinator)
    free_before = manager.block_pool.get_num_free_blocks()
    r1 = _request("r1", PROMPT)
    _run(manager, r1, num_decode=1)
    assert manager.block_pool.get_num_free_blocks() < free_before
    manager.free(r1)
    assert manager.block_pool.get_num_free_blocks() == free_before
    r2 = _request("r2", PROMPT + [99])
    _run(manager, r2, num_decode=1)
    blocks = manager.coordinator.pop_blocks_for_free(r2)
    assert blocks
    manager.block_pool.free_blocks(reversed(blocks))
    assert manager.block_pool.get_num_free_blocks() == free_before


def test_patch_registry_applies_free_order_patch_when_off(monkeypatch):
    _unpatch(monkeypatch)
    target = (
        "vllm_torchtpu.core.mamba_checkpoint_retention:"
        "patch_mamba_checkpoint_free_order"
    )
    entry = next(p for p in patch_registry.PATCHES if p.target == target)
    monkeypatch.setattr(patch_registry, "PATCHES", (entry,))
    monkeypatch.setattr(patch_registry, "_applied", set())
    before = [getattr(owner, name) for owner, name in _PATCHED]

    # Even before model_features.configure (mode is OFF), the wrappers install
    # so patch_registry marks the engine_core target applied.
    model_features.configure(None)
    patch_registry.apply("engine_core")
    assert target in patch_registry._applied
    assert [getattr(owner, name) for owner, name in _PATCHED] != before


@pytest.mark.parametrize("mode", [mcr.OWN, mcr.OWN_AND_HIT])
def test_feature_is_graph_neutral_for_compile_key(monkeypatch, mode):
    turn_on(monkeypatch, mamba_checkpoint_retention=mode)
    assert model_features.non_default() == {"mamba_checkpoint_retention": mode}
    assert model_features.compile_key_features() == {}


def test_free_order_patch_is_idempotent(own):
    methods = [getattr(owner, name) for owner, name in _PATCHED]
    mcr.patch_mamba_checkpoint_free_order()
    assert [getattr(owner, name) for owner, name in _PATCHED] == methods


def test_unknown_mode_is_rejected(monkeypatch):
    turn_on(monkeypatch, mamba_checkpoint_retention="always")
    with pytest.raises(ValueError, match="mamba_checkpoint_retention"):
        mcr.mode()


# -- "own_and_hit": the checkpoint a request resumed from ---------------------


# A producer turn: prefill only. The next turn ends in the same 16-token block,
# so its replay boundary (42 // 16 * 16 = 32) is the one it resumes from and it
# publishes no checkpoint of its own.
NEXT_IN_BLOCK = PROMPT + [1, 2, 3]


def _finish(manager: KVCacheManager, request: Request) -> None:
    """Producer finish: `Scheduler._connector_finished` drops the skipped
    blocks before the connector takes the table, then the blocks are freed."""
    manager.remove_skipped_blocks(
        request.request_id, request.num_computed_tokens, request.num_prompt_tokens
    )
    manager.free(request)


def _previous_turn(manager: KVCacheManager):
    first = _request("turn1", PROMPT)
    _run(manager, first, num_decode=0)
    _finish(manager, first)
    checkpoint = _cached_state_block(manager, first, BOUNDARY)
    assert checkpoint is not None and checkpoint.ref_cnt == 0
    return checkpoint


def _resumed_order(manager: KVCacheManager):
    checkpoint = _previous_turn(manager)
    turn = _request("turn2", NEXT_IN_BLOCK)
    assert _run(manager, turn, num_decode=0) == BOUNDARY
    kv = _attention_ids(manager, "turn2")
    manager.remove_skipped_blocks(
        "turn2", turn.num_computed_tokens, turn.num_prompt_tokens
    )
    held_after_finish = checkpoint.block_id not in _free_queue_ids(manager)
    manager.free(turn)
    queue = _free_queue_ids(manager)
    return checkpoint, kv, queue, held_after_finish


def test_resumed_checkpoint_leaves_after_the_turns_kv(own_and_hit):
    checkpoint, kv, queue, held = _resumed_order(_manager())
    assert held
    assert all(queue.index(checkpoint.block_id) > queue.index(k) for k in kv)
    assert checkpoint.ref_cnt == 0 and checkpoint.block_hash is not None


def test_own_mode_keeps_the_resumed_checkpoint_ahead_of_the_kv(own):
    """With "own" the resumed checkpoint is freed at finish, before the KV,
    which waits for the free."""
    checkpoint, kv, queue, held = _resumed_order(_manager())
    assert not held
    assert all(queue.index(checkpoint.block_id) < queue.index(k) for k in kv)


def test_hit_mode_changes_nothing_without_a_resumed_checkpoint(monkeypatch):
    queues = []
    for mode in (mcr.OWN, mcr.OWN_AND_HIT):
        _enable(monkeypatch, mode)
        manager = _manager()
        request = _request("r", PROMPT)
        _run(manager, request, num_decode=30)
        _finish(manager, request)
        queues.append(_free_queue_ids(manager))
    assert queues[0] == queues[1]


def test_resumed_checkpoint_reference_after_abort_while_waiting(own_and_hit):
    manager = _manager()
    checkpoint = _previous_turn(manager)
    turn = _request("turn2", NEXT_IN_BLOCK)
    manager.new_step_starts()
    blocks, hit = manager.get_computed_blocks(turn)[:2]
    assert hit == BOUNDARY
    assert manager.allocate_slots(turn, turn.num_tokens - hit, hit, blocks) is not None
    assert checkpoint.ref_cnt == 1
    manager.free(turn)  # aborted before its first forward
    assert checkpoint.ref_cnt == 0 and checkpoint.block_id in _free_queue_ids(manager)


def _first_chunk_then_pass(manager: KVCacheManager, turn: Request):
    """Two chunks (32-64, 64-70): the second allocation moves the state column
    past the resumed checkpoint, which then leaves the table."""
    manager.new_step_starts()
    blocks, hit = manager.get_computed_blocks(turn)[:2]
    assert hit == BOUNDARY
    assert manager.allocate_slots(turn, 64 - hit, hit, blocks) is not None
    turn.num_computed_tokens = 64
    manager.new_step_starts()
    assert manager.allocate_slots(turn, turn.num_prompt_tokens - 64) is not None


def test_resumed_checkpoint_reference_after_abort_mid_prefill(own_and_hit):
    manager = _manager()
    checkpoint = _previous_turn(manager)
    turn = _request("turn2", PROMPT + list(range(500, 530)))
    _first_chunk_then_pass(manager, turn)
    state = _state(manager)
    assert checkpoint in state._pinned_checkpoints["turn2"]
    assert checkpoint.ref_cnt == 1
    assert checkpoint.block_id not in _free_queue_ids(manager)
    manager.free(turn)
    assert checkpoint.ref_cnt == 0 and checkpoint.block_id in _free_queue_ids(manager)
    assert "turn2" not in state._pinned_checkpoints


def test_resumed_checkpoint_reference_after_preemption(own_and_hit):
    manager = _manager()
    checkpoint = _previous_turn(manager)
    turn = _request("turn2", PROMPT + list(range(500, 530)))
    _first_chunk_then_pass(manager, turn)
    manager.free(turn)  # preempted: the scheduler frees and recomputes
    turn.num_computed_tokens = 0
    assert checkpoint.ref_cnt == 0
    # The preempted first chunk published the state at its replay boundary.
    assert _run(manager, turn, num_decode=0) == 64
    _finish(manager, turn)
    assert checkpoint.ref_cnt == 0 and checkpoint.block_id in _free_queue_ids(manager)
    assert "turn2" not in _state(manager)._pinned_checkpoints


def test_two_requests_resuming_from_one_checkpoint_free_it_once(own_and_hit):
    manager = _manager()
    checkpoint = _previous_turn(manager)
    a, b = _request("a", PROMPT + [1, 2, 3]), _request("b", PROMPT + [4, 5, 6])
    assert _run(manager, a, num_decode=0) == BOUNDARY
    assert _run(manager, b, num_decode=0) == BOUNDARY
    assert checkpoint.ref_cnt == 2
    _finish(manager, a)
    assert checkpoint.ref_cnt == 1
    assert checkpoint.block_id not in _free_queue_ids(manager)
    _finish(manager, b)
    assert checkpoint.ref_cnt == 0
    assert _free_queue_ids(manager).count(checkpoint.block_id) == 1


@pytest.mark.parametrize("mode", [mcr.OWN, mcr.OWN_AND_HIT])
@pytest.mark.parametrize("use_pop", [False, True])
def test_pinned_checkpoints_leave_older_boundary_first(monkeypatch, mode, use_pop):
    """Pinned checkpoints leave older boundary first, whatever order they left
    the table in (one range removal releases its blocks highest first), and
    after the request's KV."""
    _enable(monkeypatch, mode)
    manager = _manager()
    resumed = _previous_turn(manager)
    turn = _request("turn2", PROMPT + list(range(500, 530)))
    assert _run(manager, turn, num_decode=0) == BOUNDARY
    own = _cached_state_block(manager, turn, 64)
    kv = _attention_ids(manager, "turn2")
    manager.remove_skipped_blocks(
        "turn2", turn.num_computed_tokens, turn.num_prompt_tokens
    )
    pinned = _state(manager)._pinned_checkpoints["turn2"]
    if mode == mcr.OWN:
        # Only the request's own checkpoint is pinned; hold the resumed one
        # too, newest first, as one range removal would.
        assert pinned == [own]
        resumed.ref_cnt += 1
        if resumed in manager.block_pool.free_block_queue.get_all_free_blocks():
            manager.block_pool.free_block_queue.remove(resumed)
        pinned.append(resumed)
    else:
        assert {b.block_id for b in pinned} == {resumed.block_id, own.block_id}
        pinned.sort(key=lambda b: -b.block_hash_num_tokens)
    if use_pop:
        blocks = manager.coordinator.pop_blocks_for_free(turn)
        manager.block_pool.free_blocks(reversed(blocks))
    else:
        manager.free(turn)
    queue = _free_queue_ids(manager)
    assert queue.index(resumed.block_id) < queue.index(own.block_id)
    assert all(queue.index(resumed.block_id) > queue.index(k) for k in kv)
