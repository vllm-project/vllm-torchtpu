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
"""The steady-decode shortcut of `KVCacheManager.allocate_slots`
(core/steady_decode_slots.py) against vLLM's own allocate_slots, on a hybrid
layout of full-attention, sliding-window and runner-slot mamba groups. No
model weights or TPU execution."""

from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.core import runner_slot_mamba, steady_decode_slots
from vllm_torchtpu.core.runner_slot_mamba import RunnerSlotMambaSpec

MAX_MODEL_LEN = 512
BLOCK = 16
WINDOW = 40
PROMPT = 37
NUM_REQS = 6
DECODE_STEPS = 120


def _full() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )


def _window() -> SlidingWindowSpec:
    return SlidingWindowSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=WINDOW,
    )


def _runner_slot() -> RunnerSlotMambaSpec:
    return RunnerSlotMambaSpec(
        shapes=((3, 64),),
        dtypes=(torch.bfloat16,),
        block_size=MAX_MODEL_LEN,
        mamba_type=MambaAttentionBackendEnum.LINEAR,
        mamba_cache_mode="none",
    )


@pytest.fixture(scope="module", autouse=True)
def patched():
    # vLLM's built-in specs load first; registering twice is a no-op.
    KVCacheSpecRegistry.get_manager_class(_full())
    runner_slot_mamba.register_runner_slot_mamba_spec()
    steady_decode_slots.patch_allocate_slots()
    steady_decode_slots.patch_allocate_slots()  # idempotent


def _manager(specs, enable_caching: bool = False) -> KVCacheManager:
    groups = [KVCacheGroupSpec([f"l{i}"], s) for i, s in enumerate(specs)]
    config = KVCacheConfig(num_blocks=400, kv_cache_tensors=[], kv_cache_groups=groups)
    return KVCacheManager(
        kv_cache_config=config,
        max_model_len=MAX_MODEL_LEN,
        scheduler_block_size=MAX_MODEL_LEN,
        hash_block_size=BLOCK if enable_caching else MAX_MODEL_LEN,
        enable_caching=enable_caching,
    )


def _request(i: int) -> Request:
    return Request(
        request_id=f"r{i}",
        prompt_token_ids=list(range(PROMPT)),
        sampling_params=MagicMock(),
        pooling_params=None,
    )


HYBRID = [_runner_slot(), _full(), _window(), _window(), _runner_slot()]


def _decode(
    manager: KVCacheManager, allocate, in_flight: int = 0, lookahead: int = 0
) -> list:
    """Prefill NUM_REQS requests, then decode them one token per step through
    `allocate`, with `in_flight` tokens scheduled but not yet processed (async
    scheduling) and `lookahead` slots per step (spec decode). Returns, per
    call, the new block counts per group and the pool's free blocks after the
    call."""
    reqs = [_request(i) for i in range(NUM_REQS)]
    for r in reqs:
        assert allocate(manager, r, PROMPT) is not None
        r.status = RequestStatus.RUNNING
        r.num_computed_tokens = PROMPT
        r.num_in_flight_tokens = in_flight
    trace = []
    for _ in range(DECODE_STEPS):
        for r in reqs:
            blocks = allocate(manager, r, 1, num_lookahead_tokens=lookahead)
            assert blocks is not None
            r.append_output_token_ids(1)
            r.num_computed_tokens += 1
            trace.append(
                (
                    tuple(len(ids) for ids in blocks.get_block_ids()),
                    manager.block_pool.get_num_free_blocks(),
                )
            )
    for r in reqs:
        manager.free(r)
    return trace


@pytest.mark.parametrize(
    "in_flight, lookahead",
    [(0, 0), (1, 0), (0, 3)],
    ids=["sync", "one-step-in-flight", "lookahead"],
)
def test_matches_vllm_allocation_and_frees(in_flight, lookahead):
    stock = KVCacheManager.allocate_slots.__wrapped__
    fast = _manager(HYBRID)
    reference = _manager(HYBRID)
    trace = _decode(fast, KVCacheManager.allocate_slots, in_flight, lookahead)
    # Blocks are allocated, and window blocks freed, on the same calls.
    assert trace == _decode(reference, stock, in_flight, lookahead)
    assert len({free for _, free in trace}) > 2 * DECODE_STEPS // BLOCK
    assert fast.block_pool.get_num_free_blocks() == 399


def test_shortcut_skips_the_group_walk():
    manager = _manager(HYBRID)
    r = _request(0)
    manager.allocate_slots(r, PROMPT)
    r.status = RequestStatus.RUNNING
    r.num_computed_tokens = PROMPT
    # 37 -> 38 slots fits the 3 blocks of 16 every group holds.
    assert manager.allocate_slots(r, 1) is manager.empty_kv_cache_blocks
    manager.coordinator = MagicMock(wraps=manager.coordinator)
    assert manager.allocate_slots(r, 1) is manager.empty_kv_cache_blocks
    manager.coordinator.allocate_new_blocks.assert_not_called()
    r.num_computed_tokens = 3 * BLOCK
    assert any(manager.allocate_slots(r, 1).get_block_ids())
    manager.coordinator.allocate_new_blocks.assert_called_once()


def test_prefix_caching_takes_the_full_call():
    manager = _manager([_full(), _window()], enable_caching=True)
    assert steady_decode_slots._slot_counted_managers(manager) is None


def test_unknown_manager_takes_the_full_call():
    manager = _manager(HYBRID)
    manager.coordinator.single_type_managers = (
        *manager.coordinator.single_type_managers,
        MagicMock(),
    )
    assert steady_decode_slots._slot_counted_managers(manager) is None
