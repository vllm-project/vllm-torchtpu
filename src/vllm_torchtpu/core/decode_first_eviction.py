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
"""Evict a finished request's output blocks before any prompt block
(VLLM_TPU_EVICT_DECODE_FIRST_MIN_LOAD).

vLLM appends every freed cached block to the tail of the free queue, so a
request's blocks from the one holding its first generated token on stay
cached as long as its prompt. A client that never sends the output back
verbatim cannot hit them: a reasoning model's chat template re-renders a past
assistant turn without its thinking, so the next turn's prompt differs from
the generated tokens from their first one. Those blocks then only take pool
capacity from conversation prefixes that will be hit. Moved to the head of
the free queue, a finished request's freed output blocks are reused first, as
hashless blocks are. Blocks a request still references when it finishes
(another request's hit, or a connector's deferred free) keep vLLM's order.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request


def output_blocks(
    kv_cache_manager: "KVCacheManager", request: "Request"
) -> list["KVCacheBlock"]:
    """The request's blocks, in every KV cache group, from the one holding
    its first generated token on."""
    blocks = []
    for manager in kv_cache_manager.coordinator.single_type_managers:
        held = manager.req_to_blocks.get(request.request_id, ())
        first = request.num_prompt_tokens // manager.block_size
        blocks.extend(b for b in held[first:] if not b.is_null)
    return blocks


def evict_first(block_pool: "BlockPool", blocks: Iterable["KVCacheBlock"]) -> None:
    """Move the freed cached blocks among ``blocks`` to the head of the free
    queue. Blocks another request still holds, and blocks of another pool,
    keep their place."""
    freed = [
        b
        for b in blocks
        if b.ref_cnt == 0 and b.block_hash is not None and b.pool in (None, block_pool)
    ]
    queue = block_pool.free_block_queue
    for block in freed:
        queue.remove(block)
    queue.prepend_n(freed)
