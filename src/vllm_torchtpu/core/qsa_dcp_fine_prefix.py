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
"""Hash-unit prefix hits for hybrid models under model-internal DCP.

A model whose main-KV group is split over D ranks inside the model (Qwen3.8's
main-KV DCP) gives that group (and any other token-split
group) a block of D*B tokens while the other groups, the Mamba "align"
group included, keep B. vLLM sees ``dcp_world_size == 1``,
so ``HybridKVCacheCoordinator`` leaves partial hash hits off (it accepts
a Mamba block equal to the hash block only for its own DCP) and every hit
rounds down to the D*B scheduler block. That is upstream's DCP hybrid
layout with the DCP factor inside the spec, so with
``SharedFeatures.qsa_dcp_fine_prefix`` (a model directory turns it on)
this enables partial hash hits under the
same conditions upstream uses for ``dcp_world_size > 1``. Upstream then
probes interior hash boundaries of the D*B blocks, registers the prompt-tail
partial entry, and copy-on-writes a partially hit block; the runner applies
those copies page-locally on every rank, and each rank's page holds that
rank's rows of the block.
"""

import functools
import inspect

from vllm_torchtpu import model_features
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def patch_qsa_dcp_fine_prefix_hits() -> None:
    """Install the coordinator and ``KVCacheManager.free`` wrappers (once)."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.core import kv_cache_coordinator
    from vllm.v1.kv_cache_interface import MambaSpec

    cls = kv_cache_coordinator.HybridKVCacheCoordinator
    if getattr(cls, "_tpu_qsa_dcp_fine_prefix_patch", False):
        return
    original_init = cls.__init__
    init_signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if (
            self.enable_partial_hash_hits
            or not model_features.current().qsa_dcp_fine_prefix
        ):
            return
        bound = init_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        init_args = bound.arguments
        vllm_config = get_current_vllm_config_or_none()
        groups = self.kv_cache_config.kv_cache_groups
        hash_block_size = self.hash_block_size
        if (
            not init_args["enable_caching"]
            or not init_args["allow_partial_hash_hits"]
            or init_args["dcp_world_size"] != 1
            or init_args["pcp_world_size"] != 1
            or self.scheduler_block_size == hash_block_size
            # Connectors consume block hashes at block granularity.
            or (vllm_config is not None and vllm_config.kv_transfer_config is not None)
            or not any(
                isinstance(g.kv_cache_spec, MambaSpec)
                and g.kv_cache_spec.mamba_cache_mode == "align"
                and g.kv_cache_spec.block_size == hash_block_size
                for g in groups
            )
        ):
            logger.warning(
                "QSA DCP fine prefix hits are on but not applied (needs "
                "blocks split inside the model, prefix caching, no KV connector "
                "and a Mamba align group at the hash block); hits stay "
                "%d-token aligned.",
                self.scheduler_block_size,
            )
            return
        unsupported = sorted(
            {
                type(manager).__name__
                for manager, group in zip(self.single_type_managers, groups)
                if group.kv_cache_spec.prefix_cacheable
                and not manager.supports_fine_grained_hash_lookup
                and manager.block_size != hash_block_size
            }
        )
        if unsupported:
            logger.warning(
                "QSA DCP fine prefix hits not applied: these KV cache "
                "managers need block-aligned lookups: %s.",
                ", ".join(unsupported),
            )
            return
        self.enable_partial_hash_hits = True
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = hash_block_size
        logger.info(
            "QSA DCP fine prefix hits: %d-token hits inside %d-token blocks.",
            hash_block_size,
            self.scheduler_block_size,
        )

    cls.__init__ = __init__
    cls._tpu_qsa_dcp_fine_prefix_patch = True

    # Sequence-tail entries: upstream registers a partial entry only at the
    # prompt's last hash boundary. A next turn that resumes past the previous
    # output needs the boundaries inside the request's last D*B block too; at
    # free, register each of them up to the computed tokens (metadata only:
    # the block is append-only below them, and a reuser copies it on write).
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    original_free = KVCacheManager.free
    if getattr(original_free, "_tpu_qsa_seq_tail_patch", False):
        return

    @functools.wraps(original_free)
    def free(self, request):
        coordinator = self.coordinator
        if (
            model_features.current().qsa_dcp_fine_prefix_seq_tail
            and getattr(coordinator, "enable_partial_hash_hits", False)
            and getattr(cls, "_tpu_qsa_dcp_fine_prefix_patch", False)
        ):
            _register_sequence_tail_entries(coordinator, request, FullAttentionManager)
        return original_free(self, request)

    free.__dict__["_tpu_qsa_seq_tail_patch"] = True
    KVCacheManager.free = free
    logger.info("Applied TPU patch: QSA DCP hash-unit prefix hits.")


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
        for tokens in range(
            idx * block_size + hash_block_size, boundary + 1, hash_block_size
        ):
            manager.block_pool.cache_partial_block(
                request=request,
                block=blocks[idx],
                num_tokens=tokens,
                kv_cache_group_id=manager.kv_cache_group_id,
                block_size=block_size,
            )
