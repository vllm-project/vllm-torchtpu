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
"""Verifies that worker GDN prefill checkpoints match MambaManager reservations."""

from types import SimpleNamespace

import numpy as np
import pytest
from mamba_manager_test_utils import (
    Geometry,
    Lockstep,
    make_request,
    pin_upstream_block_pool,
    run_scenario,
)
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu import _patch_vllm_mamba_split_scheduler_block_size
from vllm_torchtpu.gdn_pool_layout import (
    PrefillCheckpointUnits,
    prefill_checkpoint_enabled,
)

# PP4xPCP8 with --block-size 384: one logical block is 384 x 8 tokens.
RANK_BLOCK = 384
BLOCK = 3072
BUDGET = 16384
MAMBA_GROUP = 1


def _offsets(seq_lens, query_lens, *, alignment=64, num_hash_lookahead_tokens=0):
    units = PrefillCheckpointUnits(
        hash_block_size=BLOCK,
        cache_hit_alignment_tokens=BLOCK,
        mamba_block_size=BLOCK,
        alignment=alignment,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )
    out = np.zeros(len(seq_lens), dtype=np.int32)
    units.fill_offsets(out, np.array(seq_lens), np.array(query_lens))
    return out


@pytest.mark.parametrize(
    ("num_hash_lookahead_tokens", "offset"), [(0, 6144), (1, 6144), (2048, 3072)]
)
def test_one_chunk_prompt_checkpoints_below_its_last_full_block(
    num_hash_lookahead_tokens, offset
):
    # The checkpoint's hash covers the lookahead tokens past it, so a long
    # lookahead moves it down a block.
    offsets = _offsets(
        [8191], [8191], num_hash_lookahead_tokens=num_hash_lookahead_tokens
    )
    assert offsets.dtype == np.int32
    assert offsets.tolist() == [offset]


def test_each_chunk_ending_on_a_valid_position_checkpoints():
    # 19456 tokens in 16K-budget chunks: 15360 then 4096. The first chunk has
    # a valid checkpoint at 12288 as well; whether the manager reserves it is
    # checked against the block table (see the lockstep tests).
    offsets = _offsets([15360, 19456], [15360, 4096])
    assert offsets.tolist() == [12288, 3072]


def test_rows_without_a_valid_checkpoint_get_zero():
    offsets = _offsets(
        # A decode row, a chunk starting mid-block, a chunk too short to hold
        # a checkpoint, and a fresh 8191-token prefill.
        [9001, 4000, 6000, 8191],
        [1, 2000, 2928, 8191],
    )
    assert offsets.tolist() == [0, 0, 0, 6144]


def test_no_alignment_means_no_checkpoints():
    offsets = _offsets([8191, 19456], [8191, 4096], alignment=None)
    assert offsets.tolist() == [0, 0]


def _vllm_config(
    enable_prefix_caching=True,
    architecture="Qwen3_5MoeForConditionalGeneration",
    decode_context_parallel_size=1,
    prefix_match_unit=None,
    mamba_block_size=384,
    prefill_context_parallel_size=8,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
            prefix_match_unit=prefix_match_unit,
            mamba_block_size=mamba_block_size,
        ),
        model_config=SimpleNamespace(architecture=architecture),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=decode_context_parallel_size,
            prefill_context_parallel_size=prefill_context_parallel_size,
        ),
    )


@pytest.fixture
def default_pool(monkeypatch):
    """Leaves the unified-pool choice to the architecture."""
    monkeypatch.delenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", raising=False)
    monkeypatch.delenv("TPU_GDN_PREFILL_CHECKPOINT", raising=False)
    return monkeypatch


def test_checkpoints_are_on_for_unified_pool_gdn(default_pool):
    assert prefill_checkpoint_enabled(_vllm_config())


@pytest.mark.parametrize(
    "config",
    [
        _vllm_config(enable_prefix_caching=False),
        _vllm_config(decode_context_parallel_size=2),
        # Hybrid families on the per-layer KV caches.
        _vllm_config(architecture="NemotronHForCausalLM"),
        _vllm_config(architecture="FalconH1ForCausalLM"),
    ],
)
def test_checkpoints_need_prefix_caching_the_unified_pool_and_no_dcp(
    default_pool, config
):
    assert not prefill_checkpoint_enabled(config)


@pytest.mark.parametrize(
    ("prefix_match_unit", "mamba_block_size", "pcp", "enabled"),
    [
        (None, 384, 8, True),
        (3072, 384, 8, True),
        (1536, 384, 8, False),
        (128, 1024, 1, False),
        (1024, 1024, 1, True),
    ],
)
def test_checkpoints_need_a_hash_block_covering_the_mamba_block(
    default_pool, prefix_match_unit, mamba_block_size, pcp, enabled
):
    config = _vllm_config(
        prefix_match_unit=prefix_match_unit,
        mamba_block_size=mamba_block_size,
        prefill_context_parallel_size=pcp,
    )
    assert prefill_checkpoint_enabled(config) is enabled


def test_checkpoints_follow_the_unified_pool_override(default_pool):
    default_pool.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "0")
    assert not prefill_checkpoint_enabled(_vllm_config())


def test_checkpoints_follow_the_env_switch(default_pool):
    default_pool.setenv("TPU_GDN_PREFILL_CHECKPOINT", "0")
    assert not prefill_checkpoint_enabled(_vllm_config())
    default_pool.setenv("TPU_GDN_PREFILL_CHECKPOINT", "1")
    assert prefill_checkpoint_enabled(_vllm_config())


# Lockstep tests: the patched scheduler split selects each chunk, KVCacheManager
# allocates blocks with the scratch-hash shim installed, and the worker exports
# checkpoints from its append-only block table into the reserved blocks.


@pytest.fixture
def scheduler_split(monkeypatch):
    monkeypatch.setattr(
        Scheduler, "_mamba_block_aligned_split", Scheduler._mamba_block_aligned_split
    )
    _patch_vllm_mamba_split_scheduler_block_size()
    return Scheduler._mamba_block_aligned_split


@pytest.fixture
def upstream_block_pool(monkeypatch):
    pin_upstream_block_pool(monkeypatch)


def _geometry(num_speculative_blocks: int, *, lookahead: int = 0) -> Geometry:
    return Geometry(
        block=BLOCK,
        hash_block=BLOCK,
        spec_blocks=num_speculative_blocks,
        budget=BUDGET,
        retention=0,
        lookahead=lookahead,
    )


def _token_ids(num_tokens: int) -> list[int]:
    return [i % 30000 + 1 for i in range(num_tokens)]


def _expected_reservations(geometry: Geometry, worker_positions: list) -> list:
    """The manager reserves every worker position, or under vLLM #59175 and
    retention 0 only the prefill-end chunk's."""
    if geometry.reserves_every_chunk():
        return worker_positions
    return [None] * (len(worker_positions) - 1) + worker_positions[-1:]


def _reservations(lockstep: Lockstep, request) -> tuple[list, list]:
    """Prefills request and returns its chunk lengths and reserved positions."""
    chunks, reserved = [], []
    lockstep.admit(request)
    mamba = lockstep.mamba
    while request.request_id in lockstep._admitted or (
        request.num_computed_tokens < request.num_tokens
    ):
        ((_, start, end),) = lockstep.step([request])
        chunks.append(end - start)
        checkpoint = mamba._checkpoints.get(request.request_id)
        reserved.append(None if checkpoint is None else checkpoint[0])
    return chunks, reserved


@pytest.mark.parametrize(
    ("num_tokens", "num_speculative_blocks", "lookahead", "chunks", "worker_positions"),
    [
        (8191, 0, 0, [8191], [6144]),
        (8191, 1, 0, [8191], [6144]),
        (19456, 0, 0, [15360, 4096], [12288, 18432]),
        # The checkpoint keeps the first chunk's speculative block in place.
        (19456, 1, 0, [15360, 4096], [12288, 18432]),
        # The second chunk's checkpoint takes the first chunk's speculative
        # block, which the worker table also holds one column lower.
        (22000, 1, 0, [15360, 6640], [12288, 21504]),
        # MTP hashes one lookahead token alongside its speculative block.
        (22000, 1, 1, [15360, 6640], [12288, 21504]),
        # The checkpoint keeps the first chunk's second speculative block in
        # place.
        (22000, 2, 0, [15360, 6640], [12288, 21504]),
    ],
)
def test_worker_offsets_match_manager_reservations(
    scheduler_split,
    upstream_block_pool,
    num_tokens,
    num_speculative_blocks,
    lookahead,
    chunks,
    worker_positions,
):
    geometry = _geometry(num_speculative_blocks, lookahead=lookahead)
    lockstep = Lockstep(geometry, scheduler_split)
    request = make_request("r", _token_ids(num_tokens), BLOCK, lookahead=lookahead)
    scheduled, reserved = _reservations(lockstep, request)
    assert scheduled == chunks
    ends = np.cumsum(chunks).tolist()
    starts = [0, *ends[:-1]]
    offsets = _offsets(ends, chunks, num_hash_lookahead_tokens=lookahead).tolist()
    assert [s + o if o else None for s, o in zip(starts, offsets)] == (worker_positions)
    assert reserved == _expected_reservations(geometry, worker_positions)


@pytest.mark.parametrize("num_speculative_blocks", [0, 1, 2])
def test_worker_table_matches_manager_after_a_prefix_hit(
    scheduler_split, upstream_block_pool, num_speculative_blocks
):
    lockstep = Lockstep(_geometry(num_speculative_blocks), scheduler_split)
    first = make_request("r", _token_ids(22000), BLOCK)
    lockstep.prefill(first)
    lockstep.free(first)
    # A longer prompt with the same prefix resumes from the cached checkpoint
    # at 21504 and reserves one of its own in the one remaining chunk.
    resend = make_request("resend", _token_ids(30000), BLOCK)
    assert lockstep.admit(resend) == 21504
    ((_, start, end),) = lockstep.step([resend])
    assert (start, end) == (21504, 30000)
    assert lockstep.mamba._checkpoints["resend"][0] == 27648


@pytest.mark.parametrize("num_speculative_blocks", [1, 2])
def test_worker_skips_chunks_the_manager_did_not_reserve(
    scheduler_split, upstream_block_pool, num_speculative_blocks
):
    """Under vLLM #59175 with retention=0, MambaManager only reserves a
    checkpoint on the final prefill chunk. From the second chunk on, the
    checkpoint column in the worker's append-only table still holds the prior
    chunk's relocated speculative block, which the worker must ignore."""
    geometry = Geometry(
        block=BLOCK,
        hash_block=BLOCK,
        spec_blocks=num_speculative_blocks,
        budget=8192,
        retention=0,
    )
    lockstep = Lockstep(geometry, scheduler_split)
    chunks = lockstep.prefill(make_request("r", _token_ids(26000), BLOCK))
    assert chunks == [(0, 6144), (6144, 12288), (12288, 18432), (18432, 26000)]
    moved = sum(
        count for kind, count in lockstep.stats.items() if "own block, moved" in kind
    )
    assert moved == (0 if geometry.reserves_every_chunk() else 2)


@pytest.mark.parametrize("retention", [0, None])
@pytest.mark.parametrize(
    ("num_tokens", "chunks", "checkpoint"),
    [(2507, [1872, 635], 2496), (6007, [1872, 1872, 1872, 391], 5824)],
)
def test_chunk_plan_at_a_208_token_block(
    scheduler_split, upstream_block_pool, retention, num_tokens, chunks, checkpoint
):
    """The #5133 setup: a 208-token block and hash block, 2048-token chunks
    and no MTP. test_resumed_chunk_checkpoint_matches_two_call_split in
    tests/kernels/test_v3_pool_state_seam.py runs the kernel on each prompt's
    last chunk, with the earlier chunks as its prefix and the checkpoint row
    off the 64-row tile grid. This pins that chunk plan, and that a resend
    hits the cache at the checkpoint, as the issue's warm runs did."""
    geometry = Geometry(
        block=208,
        hash_block=208,
        spec_blocks=0,
        budget=2048,
        retention=retention,
    )
    lockstep = Lockstep(geometry, scheduler_split)
    request = make_request("r", _token_ids(num_tokens), 208)
    scheduled, reserved = _reservations(lockstep, request)
    assert scheduled == chunks
    assert reserved[-1] == checkpoint
    lockstep.free(request)
    assert lockstep.admit(make_request("resend", _token_ids(num_tokens), 208)) == (
        checkpoint
    )


GEOMETRIES = [
    Geometry(block, hash_block, spec_blocks, budget, retention, lookahead=lookahead)
    # 208: a block the TPU size derivation produces (#5133). It is not a
    # multiple of 64, so chunk ends and checkpoints fall off the kernel's
    # 64-row tile grid.
    for block, hash_block in [(3072, 3072), (1024, 128), (2048, 1024), (208, 208)]
    for spec_blocks in (0, 1, 2)
    for budget in (16384, 8192, 4096)
    for retention in (0, None)
    for lookahead in (0, 1)
]


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=str)
def test_worker_and_manager_agree_in_random_prefills(
    scheduler_split, upstream_block_pool, geometry
):
    """Fuzzes prompts, two copies at once, decode steps and prefix-hit
    resends (same prompt, a prefix, an extension, another prompt). Every step
    the worker writes only blocks the request owns, every checkpoint into the
    block the manager reserved, and every Mamba prefix-cache entry and
    boundary-state offload offer names a block holding its key's state."""
    for seed in range(2):
        run_scenario(Lockstep(geometry, scheduler_split), seed)


@pytest.fixture
def internal_dcp_fine_prefix(monkeypatch):
    """Turns on `internal_dcp_fine_prefix` and installs its patch on fresh
    copies of the vLLM attributes it wraps."""
    from model_features_test_utils import turn_on
    from vllm.v1.core import kv_cache_coordinator, kv_cache_utils
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.engine import core as engine_core

    from vllm_torchtpu.core import internal_dcp_fine_prefix as fine_prefix

    cls = kv_cache_coordinator.HybridKVCacheCoordinator
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(KVCacheManager, "free", KVCacheManager.free)
    monkeypatch.setattr(
        kv_cache_utils,
        "resolve_cache_hit_alignment_tokens",
        kv_cache_utils.resolve_cache_hit_alignment_tokens,
    )
    monkeypatch.setattr(
        engine_core,
        "resolve_cache_hit_alignment_tokens",
        engine_core.resolve_cache_hit_alignment_tokens,
    )
    monkeypatch.setattr(fine_prefix, "_installed", False)
    fine_prefix.patch_internal_dcp_fine_prefix_hits()
    turn_on(monkeypatch, internal_dcp_fine_prefix=True)


INTERNAL_DCP_GEOMETRIES = [
    Geometry(
        1024,
        1024,
        spec_blocks,
        budget,
        retention,
        lookahead=lookahead,
        attention_block=dcp * 1024,
    )
    for dcp in (2, 4)
    for spec_blocks in (0, 1)
    for lookahead in (0, 1)
    for budget in (16384, 4096)
    for retention in (0, None)
]


@pytest.mark.parametrize("geometry", INTERNAL_DCP_GEOMETRIES, ids=str)
def test_internal_dcp_fine_prefix_worker_and_manager_agree(
    scheduler_split, upstream_block_pool, internal_dcp_fine_prefix, geometry
):
    """Main-KV block D times the Mamba block with vLLM DCP size 1: the engine
    core resolves one hit alignment, the hash block, for MambaManager and the
    worker's checkpoint units, so every checkpoint lands in the block the
    manager reserved at the boundary it keyed."""
    lockstep = Lockstep(geometry, scheduler_split)
    assert lockstep.manager.coordinator.enable_partial_hash_hits
    assert lockstep.units.cache_hit_alignment_tokens == geometry.hash_block
    assert lockstep.mamba.cache_hit_alignment_tokens == geometry.hash_block
    for seed in range(2):
        run_scenario(Lockstep(geometry, scheduler_split), seed)
