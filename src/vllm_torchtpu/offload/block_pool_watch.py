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
"""Watch the blocks vLLM's scheduler `BlockPool` hands out.

Raiden write-back with ``late_store`` stores a held chunk in the step that
reallocates one of its blocks, so it must see every block
`BlockPool.get_new_blocks` returns. `patch_block_pool_new_blocks` (registered
in `patch_registry` at the engine-core stages) wraps that method once for the class;
the wrapper reports the blocks to the observer `watch_new_blocks` set for that
pool and does nothing else. A pool without an observer runs vLLM's method
unchanged.
"""

import weakref
from collections.abc import Callable
from typing import Any

# One observer per pool; a pool that goes away drops its entry.
_observers: "weakref.WeakKeyDictionary[Any, Callable[[list[Any]], None]]" = (
    weakref.WeakKeyDictionary()
)
_installed = False


def patch_block_pool_new_blocks() -> None:
    """Report `BlockPool.get_new_blocks` results to the pool's observer."""
    global _installed
    if _installed:
        return
    from vllm.v1.core.block_pool import BlockPool

    original = BlockPool.get_new_blocks

    def get_new_blocks(self: BlockPool, num_blocks: int) -> list:
        blocks = original(self, num_blocks)
        observer = _observers.get(self)
        if observer is not None:
            observer(blocks)
        return blocks

    BlockPool.get_new_blocks = get_new_blocks  # type: ignore[method-assign]
    _installed = True


def watch_new_blocks(block_pool: Any, observer: Callable[[list[Any]], None]) -> None:
    """Call `observer(blocks)` for every `get_new_blocks` of `block_pool`
    (replaces an earlier observer of that pool). Raises when the class patch
    is not installed, which would drop the blocks silently."""
    if not _installed:
        raise RuntimeError(
            "BlockPool.get_new_blocks is not patched: "
            "patch_block_pool_new_blocks (patch_registry, engine-core stages) "
            "must run before a connector watches a block pool"
        )
    _observers[block_pool] = observer
