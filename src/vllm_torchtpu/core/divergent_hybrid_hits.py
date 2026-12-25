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
"""Bounds a connector-backed hybrid prefix hit by every full-attention group,
not one reference group. Rationale:
``docs/developers_guide/hybrid_prefix_caching.md``."""

import importlib
import types
from functools import wraps

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_divergent_hybrid_hits_patch"
_DRAFT_MODULE = "vllm_torchtpu.core.producer_draft_cache"


def _load_draft_module() -> types.ModuleType | None:
    """The optional producer draft-KV cache module, or None if absent."""
    try:
        return importlib.import_module(_DRAFT_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != _DRAFT_MODULE:
            raise
        return None


def token_groups(kv_cache_config, draft: types.ModuleType | None) -> list[int] | None:
    """The full-attention groups that bound the hit, or None when a
    prefix-cacheable non-Mamba group is not full attention (upstream then
    reconciles it, e.g. a sliding window)."""
    draft_ids = set(draft.draft_group_ids(kv_cache_config)) if draft else set()
    groups = []
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        if not spec.prefix_cacheable or isinstance(spec, MambaSpec):
            continue
        if not isinstance(spec, FullAttentionSpec):
            return None
        if gid not in draft_ids:
            groups.append(gid)
    return groups


def _transfer_extent(request) -> int | None:
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, dict):
        return None
    extent = params.get("num_tokens")
    if type(extent) is not int or extent <= 0:
        return None
    return extent


def divergent_local_hit(
    manager,
    request,
    max_cache_hit_length: int | None,
    groups: list[int],
    draft: types.ModuleType | None,
):
    """``get_computed_blocks_for_connector`` bounded by every group in
    `groups`; returns ``(blocks, num_local_tokens, 0, diverged)``."""

    def fill_draft(blocks, max_length: int):
        # Cached producer draft KV is filled in separately (draft module).
        if draft is None:
            return blocks
        return draft.fill_draft_blocks(manager, request, blocks, max_length)

    coordinator = manager.coordinator
    config = manager.kv_cache_config
    if not manager.prefix_cache_lookup_enabled(request):
        return manager.empty_kv_cache_blocks, 0, 0, False
    max_length = request.get_max_cache_hit_length(max_cache_hit_length)
    extent = _transfer_extent(request)
    if extent is not None:
        max_length = min(max_length, extent - 1)
    if max_length <= 0:
        return manager.empty_kv_cache_blocks, 0, 0, False
    computed, per_group = coordinator.find_longest_cache_hit_per_group(
        request.block_hashes, max_length
    )
    hit = min(per_group[gid] for gid in groups)
    if hit <= 0:
        return fill_draft(manager.empty_kv_cache_blocks, max_length), 0, 0, False
    diverged = any(
        per_group[gid] != hit
        for gid, group in enumerate(config.kv_cache_groups)
        if group.kv_cache_spec.prefix_cacheable
        and isinstance(group.kv_cache_spec, MambaSpec)
    )
    blocks = []
    managers = coordinator.single_type_managers
    for gid, group in enumerate(config.kv_cache_groups):
        group_blocks = list(computed[gid])
        spec = group.kv_cache_spec
        if not spec.prefix_cacheable:
            group_blocks = []
        elif isinstance(spec, MambaSpec):
            if diverged:
                # Every state group, or none: the connector load supplies them.
                group_blocks = []
        else:
            del group_blocks[cdiv(hit, managers[gid].block_size) :]
        blocks.append(group_blocks)
    result = manager.create_kv_cache_blocks(tuple(blocks))
    return fill_draft(result, max_length), hit, 0, diverged


def patch_divergent_hybrid_hits() -> None:
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    original = KVCacheManager.get_computed_blocks_for_connector
    if getattr(original, _PATCH_FLAG, False):
        return
    draft = _load_draft_module()

    @wraps(original)
    def get_computed_blocks_for_connector(
        self, request, max_cache_hit_length: int | None = None
    ):
        groups = None
        if self.kv_cache_config.has_mamba_layers and isinstance(
            self.coordinator, HybridKVCacheCoordinator
        ):
            groups = token_groups(self.kv_cache_config, draft)
        if groups is None or len(groups) <= 1:
            return original(self, request, max_cache_hit_length)
        return divergent_local_hit(self, request, max_cache_hit_length, groups, draft)

    setattr(get_computed_blocks_for_connector, _PATCH_FLAG, True)
    KVCacheManager.get_computed_blocks_for_connector = get_computed_blocks_for_connector
    logger.info(
        "Applied TPU patch: connector-backed hybrid prefix hits take the "
        "shortest hit over every full-attention group."
    )
