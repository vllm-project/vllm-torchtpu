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
"""Shared align-mode MambaManager base that routes block frees through `_release`."""

from __future__ import annotations

from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import MambaSpec


class ReleaseHookMambaManager(MambaManager):
    """MambaManager base that tracks own checkpoints and frees via `_release`."""

    def __init__(
        self, kv_cache_spec: MambaSpec, block_pool: BlockPool, **kwargs: Any
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self._own_checkpoints: dict[str, dict[int, KVCacheBlock]] = {}

    def _record_own_checkpoints(self, request_id: str, before: int) -> None:
        """Record checkpoints newly cached by `request_id` since `before`."""
        after = self.num_cached_block.get(request_id, 0)
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return
        own = self._own_checkpoints.setdefault(request_id, {})
        for idx in range(before, min(after, len(blocks))):
            block = blocks[idx]
            if not block.is_null and block.block_hash is not None:
                own[block.block_id] = block
        checkpoint = self._checkpoints.get(request_id)
        if checkpoint is not None and 0 <= checkpoint[1] < len(blocks):
            block = blocks[checkpoint[1]]
            if not block.is_null and block.block_hash is not None:
                own.setdefault(block.block_id, block)

    def _release(self, request_id: str, blocks: list[KVCacheBlock]) -> None:
        """Free blocks leaving the request's table. Subclasses override this hook."""
        self.block_pool.free_blocks(blocks)

    # Mirrors MambaManager._remove_blocks_in_range in
    # vllm.v1.core.single_type_kv_cache_manager (vLLM v0.34.0). Cannot call
    # super() because it calls self.block_pool.free_blocks(freed) inline.
    def _remove_blocks_in_range(
        self, request_id: str, first_block: int, last_block: int
    ) -> None:
        if self.mamba_cache_mode != "align":
            return super()._remove_blocks_in_range(request_id, first_block, last_block)
        blocks = self.req_to_blocks.get(request_id, [])
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))
        if first_block >= last_block:
            return
        removed: list[KVCacheBlock] = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i].is_null:
                continue
            removed.append(blocks[i])
            blocks[i] = self._null_block
        if removed:
            self._release(request_id, removed)
        self._num_retired_blocks[request_id] = last_block

    # Mirrors MambaManager.remove_skipped_blocks in
    # vllm.v1.core.single_type_kv_cache_manager (vLLM v0.34.0) for
    # mamba_cache_mode == "align". Cannot call super() because it frees
    # blocks[last_state_block_idx] inline.
    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        if self.mamba_cache_mode != "align":
            return super().remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
        SingleTypeKVCacheManager.remove_skipped_blocks(
            self, request_id, processed_computed_tokens, num_prompt_tokens
        )
        last = self.last_state_block_idx.get(request_id)
        if (
            last is not None
            and last < cdiv(processed_computed_tokens, self.block_size) - 1
        ):
            blocks = self.req_to_blocks[request_id]
            if blocks[last] != self._null_block:
                block = blocks[last]
                blocks[last] = self._null_block
                self._release(request_id, [block])
