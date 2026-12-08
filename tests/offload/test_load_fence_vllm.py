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
"""VLLM_TPU_OFFLOAD_LOAD_FENCE's hooks over the installed vLLM classes.

test_load_fence.py drives the connector over stand-ins for the coordinator's
release calls and the engine's output call; here the hooks wrap vLLM's own
``KVCacheCoordinator.free``, ``BlockPool.free_blocks``, the free queue and
``Scheduler.update_from_output``, and a request's blocks freed through a real
``KVCacheManager`` take its last scheduled pass."""

import inspect
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.offload import load_fence

BS = 16


@pytest.fixture
def hooks(monkeypatch):
    """The fence's class patches, undone at teardown. The engine's output call
    is a stand-in that records the pass it takes, so the hook runs without a
    scheduler."""
    for cls, names in (
        (FreeKVCacheBlockQueue, ("append", "append_n", "prepend_n")),
        (BlockPool, ("__init__",)),
        (KVCacheCoordinator, ("free", "remove_skipped_blocks")),
    ):
        for name in names:
            monkeypatch.setattr(cls, name, cls.__dict__[name])
    taken = []
    monkeypatch.setattr(
        Scheduler, "update_from_output", lambda self, so, output: taken.append(so)
    )
    for cls, flag in (
        (FreeKVCacheBlockQueue, "_tpu_load_fence_stamp"),
        (BlockPool, "_tpu_load_fence_pool"),
        (KVCacheCoordinator, "_tpu_load_fence_release"),
        (Scheduler, "_tpu_load_fence_output"),
    ):
        monkeypatch.setattr(cls, flag, False, raising=False)
    fence = load_fence.LoadFence("on")
    load_fence.patch_engine_core()
    load_fence.activate(fence)
    yield fence, taken
    load_fence.deactivate(fence)


def test_patched_vllm_methods_keep_the_signatures_the_hooks_assume():
    def params(fn):
        return list(inspect.signature(fn).parameters)

    assert params(KVCacheCoordinator.free)[:2] == ["self", "request_id"]
    assert params(KVCacheCoordinator.remove_skipped_blocks)[:2] == [
        "self",
        "request_id",
    ]
    assert params(BlockPool.free_blocks)[:2] == ["self", "ordered_blocks"]
    assert params(Scheduler.update_from_output)[:2] == ["self", "scheduler_output"]
    for name in ("append", "append_n", "prepend_n"):
        assert name in FreeKVCacheBlockQueue.__dict__


def test_a_real_request_free_stamps_its_blocks_with_its_last_pass(hooks):
    fence, taken = hooks
    spec = FullAttentionSpec(
        block_size=BS, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["l0"], spec)],
    )
    manager = KVCacheManager(
        cfg,
        max_model_len=1024,
        scheduler_block_size=BS,
        hash_block_size=BS,
        enable_caching=False,
    )
    request = Request("A", list(range(3 * BS)), SamplingParams(max_tokens=4), None)
    assert manager.allocate_slots(request, 3 * BS) is not None
    (block_ids,) = manager.get_block_ids("A")
    assert len(block_ids) == 3

    for _ in range(3):
        fence.tag(NS(num_scheduled_tokens={}))
        fence.end_pass()
    fence.tag(NS(num_scheduled_tokens={"A": 3 * BS}))  # pass 3 runs A
    fence.end_pass()
    fence.tag(NS(num_scheduled_tokens={}))
    manager.free(request)  # in pass 4's schedule
    assert {fence.used_at[b] for b in block_ids} == {3}
    assert "A" not in fence.last_pass
    assert {fence.freed_at[b] for b in block_ids} == {4}
    assert fence.young(block_ids) == 3

    # The engine takes pass 3's output: A's blocks are no longer young.
    so = fence.outstanding[3][0]
    Scheduler.update_from_output(NS(), so, None)
    assert taken == [so]
    assert fence.done == 4 and fence.young(block_ids) == 0
