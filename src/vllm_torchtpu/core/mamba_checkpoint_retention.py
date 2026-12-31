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
"""Keeps Mamba "align" prefix-cache checkpoints until their request is freed,
and frees them after the request's attention KV (engine core). Rationale:
``docs/developers_guide/hybrid_prefix_caching.md``."""

from collections.abc import Sequence
from functools import wraps
from typing import Any, cast

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec

from vllm_torchtpu import model_features
from vllm_torchtpu.core.kv_cache_compat import (
    KVCacheLayerEntry,
    is_layer_config,
    replace_layer_manager_cls,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Values of SharedFeatures.mamba_checkpoint_retention.
OFF = "off"
# Pin the checkpoints a request publishes itself.
OWN = "own"
# Also pin every hashed state block leaving the request's table, the
# checkpoint it resumed from included.
OWN_AND_HIT = "own_and_hit"
MODES = (OFF, OWN, OWN_AND_HIT)

_PATCH_FLAG = "_tpu_mamba_checkpoint_free_order_patch"


def mode() -> str:
    value = model_features.current().mamba_checkpoint_retention
    if value not in MODES:
        raise ValueError(
            f"shared feature mamba_checkpoint_retention must be one of {MODES}, "
            f"got {value!r}"
        )
    return value


class RetainedCheckpointMambaManager(MambaManager):
    """A MambaManager that holds a request's checkpoints until it is freed.

    Checkpoints are pinned only under ``prefix_cache_retention_interval=0``,
    which bounds them to the request's replay boundaries.
    """

    def __init__(self, kv_cache_group: KVCacheGroup, block_pool, **kwargs) -> None:
        super().__init__(kv_cache_group, block_pool, **kwargs)
        assert self.prefix_caching
        self._retention_mode = mode()
        self._pin_hit = self._retention_mode == OWN_AND_HIT
        # Set from the coordinator's retention interval on the first cache.
        self._pins_checkpoints = False
        self._warned_non_zero_retention = False
        # Request id -> {block id: block} it published itself.
        self._own_checkpoints: dict[str, dict[int, Any]] = {}
        # Request id -> checkpoints that left its table and are still held.
        self._pinned_checkpoints: dict[str, list] = {}

    def cache_blocks(
        self,
        request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        self._pins_checkpoints = retention_interval == 0
        if not self._pins_checkpoints and not self._warned_non_zero_retention:
            self._warned_non_zero_retention = True
            logger.warning(
                "mamba_checkpoint_retention=%r requires "
                "prefix_cache_retention_interval=0; got %r, so checkpoint "
                "pinning is disabled.",
                self._retention_mode,
                retention_interval,
            )
        request_id = request.request_id
        before = self.num_cached_block.get(request_id, 0)
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )
        if not self._pins_checkpoints:
            return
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

    def _release(self, request_id: str, blocks: list) -> None:
        """Frees blocks leaving the table, holding the pinned checkpoints."""
        own = self._own_checkpoints.get(request_id) or {}
        freed = []
        for block in blocks:
            if (
                self._pins_checkpoints
                and block.block_hash is not None
                and (self._pin_hit or own.get(block.block_id) is block)
            ):
                self._pinned_checkpoints.setdefault(request_id, []).append(block)
            else:
                freed.append(block)
        if freed:
            self.block_pool.free_blocks(freed)

    def take_pinned(self, request_id: str) -> list:
        """Pops the request's pinned checkpoints, older boundary first."""
        self._own_checkpoints.pop(request_id, None)
        pinned = self._pinned_checkpoints.pop(request_id, [])
        pinned.sort(key=lambda b: b.block_hash_num_tokens or 0)
        return pinned

    def _remove_blocks_in_range(
        self, request_id: str, first_block: int, last_block: int
    ) -> None:
        # Mirrors MambaManager._remove_blocks_in_range (vLLM v0.35.0), freeing
        # through _release.
        blocks = self.req_to_blocks.get(request_id, [])
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))
        if first_block >= last_block:
            return
        removed = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i].is_null:
                continue
            removed.append(blocks[i])
            blocks[i] = self._null_block
        if removed:
            self._release(request_id, removed)
        self._num_retired_blocks[request_id] = last_block

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        # Mirrors MambaManager.remove_skipped_blocks (vLLM v0.35.0), freeing
        # through _release.
        if self.keep_decode_resume_state and num_prompt_tokens is not None:
            resume_idx = self._decode_resume_block_idx(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            if resume_idx is not None:
                processed_computed_tokens = resume_idx * self.block_size + 1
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

    def pop_blocks_for_free(self, request_id: str):
        # Callers free the list reversed: the pinned checkpoints go last,
        # older boundary first.
        pinned = self.take_pinned(request_id)[::-1]
        return pinned + super().pop_blocks_for_free(request_id)


def _pop_table(manager, request_id: str) -> list[tuple[int, Any]]:
    """Pops the request's table as (block end token, block) pairs."""
    num_blocks = len(manager.req_to_blocks.get(request_id, ()))
    blocks = manager.pop_blocks_for_free(request_id)
    # pop_blocks_for_free drops leading null blocks.
    first = num_blocks - len(blocks)
    return [
        ((first + i + 1) * manager.block_size, block) for i, block in enumerate(blocks)
    ]


def _tail_first(tables: Sequence[list[tuple[int, Any]]]) -> list:
    """Interleaves the groups' tables by block end token, last first."""
    keyed = [
        (end, gid, block) for gid, table in enumerate(tables) for end, block in table
    ]
    keyed.sort(key=lambda entry: (-entry[0], entry[1]))
    return [block for _, _, block in keyed]


def _eviction_order(coordinator, request) -> list:
    """Pops the request's blocks in eviction order (first = evicted first)."""
    request_id = request.request_id
    attention, state, pinned = [], [], []
    for manager in coordinator.single_type_managers:
        manager.cache_blocks_on_free(request)
        if isinstance(manager, RetainedCheckpointMambaManager):
            pinned.append(manager.take_pinned(request_id))
        if isinstance(manager, MambaManager):
            state.append(_pop_table(manager, request_id))
        else:
            attention.append(_pop_table(manager, request_id))
    order = _tail_first(attention) + _tail_first(state)
    # Pinned checkpoints last, the newest boundary of each group at the end.
    for pos in range(max((len(p) for p in pinned), default=0)):
        order.extend(p[pos] for p in pinned if pos < len(p))
    return order


def _retains(coordinator) -> bool:
    return any(
        isinstance(m, RetainedCheckpointMambaManager)
        for m in coordinator.single_type_managers
    )


def maybe_retained_checkpoint_mamba_spec[T: KVCacheLayerEntry](spec: T) -> T:
    """Returns a prefix-caching Mamba layer config with
    RetainedCheckpointMambaManager when the served model turns the feature on,
    otherwise `spec` unchanged."""
    if mode() == OFF or not is_layer_config(spec):
        return spec
    if (
        type(spec.spec) is not MambaSpec
        or spec.manager_cls is not MambaManager
        or not isinstance(spec.manager_config.params, MambaManager.Params)
        or not spec.manager_config.params.enable_prefix_caching
    ):
        return cast(T, spec)
    return cast(T, replace_layer_manager_cls(spec, RetainedCheckpointMambaManager))


def patch_mamba_checkpoint_free_order() -> None:
    """Frees a request's blocks position by position across groups, tail
    first, with state blocks after attention and pinned checkpoints last."""
    # TODO(vllm-project/vllm#61281): Remove this patch and the manager above
    # once the pinned vLLM keeps the prompt-boundary state until the request
    # ends and frees it after its attention blocks (vllm-project/vllm#61282).
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

    original_free = KVCacheCoordinator.free
    if getattr(original_free, _PATCH_FLAG, False):
        return
    original_pop = KVCacheCoordinator.pop_blocks_for_free

    @wraps(original_free)
    def free(self, request) -> None:
        if not _retains(self):
            return original_free(self, request)
        self.block_pool.free_blocks(_eviction_order(self, request))

    @wraps(original_pop)
    def pop_blocks_for_free(self, request):
        if not _retains(self):
            return original_pop(self, request)
        # Callers free the returned list reversed.
        return _eviction_order(self, request)[::-1]

    for fn in (free, pop_blocks_for_free):
        setattr(fn, _PATCH_FLAG, True)
    KVCacheCoordinator.free = free
    KVCacheCoordinator.pop_blocks_for_free = pop_blocks_for_free
    logger.info("Applied TPU patch: Mamba align checkpoints freed after their KV.")
