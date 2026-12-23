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
"""Demote superseded align-mode Mamba checkpoints to evict-first on retirement.

Invariant: never alters cached block contents or computation; only frees
superseded hit-on checkpoints via ``BlockPool.free_blocks(..., evict_first=True)``.
"""

from __future__ import annotations

import dataclasses
import time
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from vllm_torchtpu.additional_config_flags import (
    PREFIX_DEMOTE_STALE_CHECKPOINT_KEY,
    additional_config_bool,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

_LOG_EVERY_S = 60.0

STATS: dict[str, Any] = {
    "demoted": 0,
    "demote_calls": 0,
    "kept_live": 0,
    "logged_at": 0.0,
}


def _maybe_log(now: float) -> None:
    if now - STATS["logged_at"] >= _LOG_EVERY_S:
        STATS["logged_at"] = now
        logger.info(
            "prefix cache policy: demoted=%d (calls %d) kept_live=%d",
            STATS["demoted"],
            STATS["demote_calls"],
            STATS["kept_live"],
        )


def live_boundary(replay_boundaries: Sequence[int], block_size: int) -> int | None:
    """Lowest block-aligned position at which this request publishes a checkpoint."""
    if not replay_boundaries or block_size <= 0:
        return None
    return min(b // block_size * block_size for b in replay_boundaries)


def split_stale(
    own: dict[int, Any] | None,
    blocks: Sequence[Any],
    pool: Any = None,
    live_from: int | None = None,
    shared_boundary: int = 0,
) -> tuple[list[Any], list[Any], int]:
    """Split retiring blocks into ``(keep, stale, live_count)``.

    Demotes only hashed, non-owned, non-foreign blocks strictly below
    ``min(live_from, max_own_tokens)`` and not at ``shared_boundary``.
    """
    max_own = max(
        (
            b.block_hash_num_tokens
            for b in (own or {}).values()
            if b.block_hash_num_tokens is not None
        ),
        default=None,
    )
    threshold = (
        min(live_from, max_own)
        if live_from is not None and max_own is not None
        else None
    )
    keep, stale, live = [], [], 0
    for block in blocks:
        owned = own.get(block.block_id) if own else None
        is_own = owned is block
        block_pool = block.pool
        if isinstance(block_pool, weakref.ReferenceType):
            block_pool = block_pool()
        foreign = pool is not None and block_pool not in (None, pool)
        if (
            not is_own
            and not foreign
            and block.block_hash is not None
            and not block.is_null
        ):
            position = block.block_hash_num_tokens
            if (
                threshold is not None
                and position is not None
                and position < threshold
                and not (shared_boundary > 0 and position == shared_boundary)
            ):
                stale.append(block)
                continue
            live += 1
        keep.append(block)
    return keep, stale, live


# TODO(https://github.com/vllm-project/vllm/pull/69626): Remove this spec/manager
# subclass and the `prefix_demote_stale_checkpoint` additional_config key once
# vllm-torchtpu pins a vLLM release that includes upstream superseded Mamba
# state deprioritization.
@dataclasses.dataclass(frozen=True)
class DemoteStaleCheckpointMambaSpec(MambaSpec):
    """Align-mode MambaSpec that demotes superseded hit-on checkpoints."""


class DemoteStaleCheckpointMambaManager(MambaManager):
    """MambaManager subclass that frees superseded hit-on checkpoints evict-first."""

    def __init__(
        self, kv_cache_spec: MambaSpec, block_pool: BlockPool, **kwargs: Any
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self._own_checkpoints: dict[str, dict[int, KVCacheBlock]] = {}
        self._live_from: dict[str, int | None] = {}
        self._shared_boundary: dict[str, int] = {}

    def _release_with_demote(
        self, request_id: str, blocks: list[KVCacheBlock]
    ) -> None:
        keep, stale, live = split_stale(
            self._own_checkpoints.get(request_id),
            blocks,
            self.block_pool,
            self._live_from.get(request_id),
            shared_boundary=self._shared_boundary.get(request_id, 0),
        )
        STATS["kept_live"] += live
        if keep:
            self.block_pool.free_blocks(keep)
        if stale:
            demoted = sum(1 for b in stale if not b.is_null and b.ref_cnt == 1)
            self.block_pool.free_blocks(stale, evict_first=True)
            STATS["demote_calls"] += 1
            STATS["demoted"] += demoted
            _maybe_log(time.monotonic())

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        if self.mamba_cache_mode != "align":
            return super().cache_blocks(
                request,
                num_tokens,
                retention_interval,
                replay_boundaries=replay_boundaries,
            )
        request_id = request.request_id
        self._live_from[request_id] = live_boundary(replay_boundaries, self.block_size)
        self._shared_boundary[request_id] = request.shared_prefix_boundary
        before = self.num_cached_block.get(request_id, 0)
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )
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
            self._release_with_demote(request_id, removed)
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
                self._release_with_demote(request_id, [block])

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._live_from.pop(request_id, None)
        self._own_checkpoints.pop(request_id, None)
        self._shared_boundary.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)


def maybe_demote_stale_checkpoint_mamba_spec(
    spec: KVCacheSpec, vllm_config: "VllmConfig | None"
) -> KVCacheSpec:
    """Wrap an align-mode ``MambaSpec`` when stale-checkpoint demotion is enabled."""
    if not additional_config_bool(vllm_config, PREFIX_DEMOTE_STALE_CHECKPOINT_KEY):
        return spec
    if type(spec) is not MambaSpec or spec.mamba_cache_mode != "align":
        if isinstance(spec, MambaSpec):
            logger.warning_once(
                "prefix_demote_stale_checkpoint has no effect: needs align-mode "
                "MambaSpec, got %s/%r",
                type(spec).__name__,
                spec.mamba_cache_mode,
            )
        return spec
    return DemoteStaleCheckpointMambaSpec(
        **{f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.init}
    )


def register_demote_stale_checkpoint_mamba_spec() -> None:
    """Register ``DemoteStaleCheckpointMambaSpec`` in vLLM's KV cache registry."""
    KVCacheSpecRegistry.register(
        DemoteStaleCheckpointMambaSpec,
        DemoteStaleCheckpointMambaManager,
        uniform_type_base_spec=MambaSpec,
    )
