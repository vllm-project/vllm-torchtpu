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
"""Keep a waiting request's cached prefix at the most recently used end of
the free queue (VLLM_TPU_PREFIX_REFRESH_MIN_LOAD).

A request in the waiting queue holds no KV blocks, and vLLM looks its prefix
up only to admit it, so the cached blocks it will hit keep the LRU position
of their last free. When requests queue for longer than the free queue takes
to turn over, those blocks are evicted by requests admitted ahead of it, and
the request recomputes a prefix that was cached when it arrived. Moving the
free blocks of its cached prefix to the tail of the free queue, when it
arrives and again every ``REFRESH_INTERVAL_S`` while it waits, keeps them as
the last to be evicted. Nothing is pinned: the blocks stay free, so the pool's
capacity and admission are unchanged.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

# Well under the free queue's turnover where eviction binds (DeepSeek-V4.1
# AgentX on a 2x2x1 host: cached prompt blocks are evicted 90-500 s after
# their last free at client concurrency 320).
REFRESH_INTERVAL_S = 30.0


def refresh(block_pool: "BlockPool", blocks: Sequence[Sequence["KVCacheBlock"]]) -> int:
    """Move the free cached blocks among ``blocks`` (a prefix hit, one list
    per KV cache group) to the tail of the free queue, each group's last block
    first as a free orders them. Blocks a request holds, and blocks of another
    pool, keep their place. Returns the number moved."""
    queue = block_pool.free_block_queue
    moved = [
        b
        for group in blocks
        for b in reversed(group)
        if b.ref_cnt == 0
        and not b.is_null
        and b.block_hash is not None
        and b.pool in (None, block_pool)
    ]
    for block in moved:
        queue.remove(block)
    queue.append_n(moved)
    return len(moved)
