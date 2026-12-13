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
"""A finished request's cached output blocks are evicted before its prompt's."""

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu.core import decode_first_eviction

pytestmark = pytest.mark.cpu_test

BLOCK = 16


@pytest.fixture(autouse=True)
def none_hash(monkeypatch):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    kv_cache_utils.init_none_hash(sha256)


def make_manager(num_blocks=64):
    spec = dict(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float32)
    groups = [
        KVCacheGroupSpec(["full"], FullAttentionSpec(**spec)),
        KVCacheGroupSpec(["swa"], SlidingWindowSpec(**spec, sliding_window=BLOCK)),
    ]
    return KVCacheManager(
        KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        max_model_len=1024,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_caching=True,
    )


def run(manager, request_id, prompt_len, output_len):
    """Prefill a prompt, decode ``output_len`` tokens, and return the request
    with the blocks each group held by position."""
    params = SamplingParams(max_tokens=output_len)
    params.update_from_generation_config({}, 2)
    request = Request(
        request_id,
        list(range(1000, 1000 + prompt_len)),
        params,
        None,
        block_hasher=kv_cache_utils.get_request_block_hasher(BLOCK, sha256),
    )
    blocks, hit, _ = manager.get_computed_blocks(request)
    assert manager.allocate_slots(request, prompt_len - hit, hit, blocks) is not None
    request.num_computed_tokens = prompt_len
    for i in range(output_len):
        request.append_output_token_ids([7 + i])
        assert manager.allocate_slots(request, 1) is not None
        request.num_computed_tokens += 1
    held = [
        list(m.req_to_blocks[request_id])
        for m in manager.coordinator.single_type_managers
    ]
    return request, held


def test_output_blocks_start_at_the_block_holding_the_first_generated_token():
    manager = make_manager()
    request, held = run(manager, "r", 3 * BLOCK + 5, 2 * BLOCK)
    full, swa = held
    out = decode_first_eviction.output_blocks(manager, request)
    # Full attention: blocks 3 (prompt end + output) to 5; the window group
    # holds only its last pages, the earlier ones are null.
    assert out[: len(full) - 3] == full[3:]
    assert out[len(full) - 3 :] == [b for b in swa[3:] if not b.is_null]


def test_freed_output_blocks_go_to_the_head_of_the_queue():
    manager = make_manager()
    request, (full, _) = run(manager, "r", 3 * BLOCK + 5, 2 * BLOCK + 3)
    out = decode_first_eviction.output_blocks(manager, request)
    pool = manager.coordinator.block_pool
    manager.free(request)
    queue = pool.free_block_queue
    cached_out = {b.block_id for b in full[3:] if b.block_hash is not None}
    assert cached_out  # two full output blocks were hashed

    def order():
        return [b.block_id for b in queue.get_all_free_blocks()]

    # vLLM's order: cached blocks at the tail of the queue.
    assert cached_out <= set(order()[-len(full) :])
    decode_first_eviction.evict_first(pool, out)
    assert set(order()[: len(cached_out)]) == cached_out
    # The prompt blocks stay cached at the tail.
    assert order()[-3:] == [b.block_id for b in reversed(full[:3])]
    assert all(b.block_hash is not None for b in full[:3])


def test_held_output_blocks_keep_their_place():
    manager = make_manager()
    request, (full, _) = run(manager, "r", 3 * BLOCK, 2 * BLOCK)
    out = decode_first_eviction.output_blocks(manager, request)
    pool = manager.coordinator.block_pool
    pool.touch([full[3]])  # another request hit it
    manager.free(request)
    decode_first_eviction.evict_first(pool, out)
    assert full[3].ref_cnt == 1
    assert full[3] not in pool.free_block_queue.get_all_free_blocks()
