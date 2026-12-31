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
"""Hash-unit prefix hits when a KV group's block is D times the hash block with
vLLM DCP size 1. Each rank's page holds its rows of a block, so a partial hit is
copied on write page-locally. See docs/developers_guide/internal_dcp_fine_prefix.md."""

import functools
import inspect
import sys
import weakref

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Coordinators whose partial hash hits this module turned on.
_enabled_coordinators: "weakref.WeakSet" = weakref.WeakSet()
_installed = False
_FREE_PATCH_FLAG = "_tpu_internal_dcp_fine_prefix_patch"


def _fine_prefix_applies(
    kv_cache_config, vllm_config, scheduler_block_size: int, hash_block_size: int
) -> bool:
    """Upstream's DCP conditions for partial hash hits, with the DCP factor
    taken from the group blocks instead of vLLM's DCP size."""
    from vllm.v1.core.kv_cache_utils import partial_hash_hits_enabled
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    parallel_config = vllm_config.parallel_config
    groups = kv_cache_config.kv_cache_groups
    if (
        not vllm_config.cache_config.enable_prefix_caching
        or len(groups) <= 1
        or parallel_config.decode_context_parallel_size != 1
        or parallel_config.prefill_context_parallel_size != 1
        # Connectors consume block hashes at block granularity.
        or vllm_config.kv_transfer_config is not None
        or scheduler_block_size <= hash_block_size
        or scheduler_block_size % hash_block_size != 0
    ):
        return False
    manager_classes = []
    for group in groups:
        manager_cls = KVCacheSpecRegistry.get_manager_class(
            group.kv_cache_spec, group.role
        )
        assert manager_cls is not None, group.kv_cache_spec
        manager_classes.append(manager_cls)
    return partial_hash_hits_enabled(
        groups,
        hash_block_size,
        scheduler_block_size // hash_block_size,
        manager_classes,
    )


def split_block_size(scheduler) -> int | None:
    """The Mamba block (the hash block) for the prefill split of a scheduler
    whose coordinator this module enabled, else None."""
    if not scheduler.mamba_partial_cache_hit:
        return None
    coordinator = scheduler.kv_cache_manager.coordinator
    if coordinator in _enabled_coordinators:
        return coordinator.hash_block_size
    return None


def patch_internal_dcp_fine_prefix_hits() -> None:
    """Install the alignment, coordinator and ``KVCacheManager.free``
    wrappers (once)."""
    global _installed
    if _installed:
        return
    from vllm.v1.core import kv_cache_coordinator, kv_cache_utils
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    # (1) Resolve the hit alignment once, in the engine core, for the
    # scheduler and the workers alike (kv_cache_config.cache_hit_alignment_tokens).
    previous_resolve = kv_cache_utils.resolve_cache_hit_alignment_tokens

    @functools.wraps(previous_resolve)
    def resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    ):
        tokens = previous_resolve(
            kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
        )
        if (
            tokens == hash_block_size
            or not model_features.current().internal_dcp_fine_prefix
        ):
            return tokens
        if not _fine_prefix_applies(
            kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
        ):
            logger.warning(
                "Internal DCP fine prefix hits are on but not applied (needs a "
                "group block a multiple of the hash block, vLLM DCP and PCP "
                "size 1, prefix caching, no KV connector and a Mamba align "
                "group); hits stay %d-token aligned.",
                tokens,
            )
            return tokens
        logger.info(
            "Internal DCP fine prefix hits: %d-token hits inside %d-token blocks.",
            hash_block_size,
            scheduler_block_size,
        )
        return hash_block_size

    kv_cache_utils.resolve_cache_hit_alignment_tokens = (
        resolve_cache_hit_alignment_tokens
    )
    # EngineCore imports it by name.
    engine_core = sys.modules.get("vllm.v1.engine.core")
    if engine_core is not None:
        # pyrefly: ignore[missing-attribute]
        engine_core.resolve_cache_hit_alignment_tokens = (
            resolve_cache_hit_alignment_tokens
        )

    # (2) The coordinator follows the resolved alignment.
    cls = kv_cache_coordinator.HybridKVCacheCoordinator
    original_init = cls.__init__
    init_signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        hash_block_size = self.hash_block_size
        if (
            self.enable_partial_hash_hits
            or self.scheduler_block_size == hash_block_size
            or self.kv_cache_config.cache_hit_alignment_tokens != hash_block_size
            or not model_features.current().internal_dcp_fine_prefix
        ):
            return
        bound = init_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        if (
            not bound.arguments["enable_caching"]
            or not bound.arguments["allow_partial_hash_hits"]
        ):
            return
        self.enable_partial_hash_hits = True
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = hash_block_size
        _enabled_coordinators.add(self)

    cls.__init__ = __init__

    # (3) Sequence-tail entries: upstream registers a partial entry only at the
    # prompt's last hash boundary. A next turn that resumes past the previous
    # output needs the boundaries inside the request's last D*B block too; at
    # free, register each of them up to the computed tokens (metadata only:
    # the block is append-only below them, and a reuser copies it on write).
    original_free = KVCacheManager.free

    @functools.wraps(original_free)
    def free(self, request):
        coordinator = self.coordinator
        if (
            coordinator in _enabled_coordinators
            and model_features.current().internal_dcp_fine_prefix_seq_tail
        ):
            _register_sequence_tail_entries(coordinator, request, FullAttentionManager)
        return original_free(self, request)

    setattr(free, _FREE_PATCH_FLAG, True)
    KVCacheManager.free = free
    _installed = True
    logger.info("Applied TPU patch: internal DCP hash-unit prefix hits.")


def _register_sequence_tail_entries(coordinator, request, full_attention_cls) -> None:
    hash_block_size = coordinator.hash_block_size
    boundary = request.num_computed_tokens // hash_block_size * hash_block_size
    boundary = min(boundary, len(request.block_hashes) * hash_block_size)
    for manager in coordinator.single_type_managers:
        block_size = manager.block_size
        if (
            not isinstance(manager, full_attention_cls)
            or not manager.enable_caching
            or manager.use_eagle
            or block_size <= hash_block_size
            or boundary % block_size == 0
        ):
            continue
        blocks = manager.req_to_blocks.get(request.request_id)
        idx = boundary // block_size
        if not blocks or idx >= len(blocks) or blocks[idx].is_null:
            continue
        # Largest boundary first: cache_partial_block drops a block's hashes
        # when a new entry is larger than its primary one.
        for tokens in range(boundary, idx * block_size, -hash_block_size):
            manager.block_pool.cache_partial_block(
                request=request,
                block=blocks[idx],
                num_tokens=tokens,
                kv_cache_group_id=manager.kv_cache_group_id,
                block_size=block_size,
            )
