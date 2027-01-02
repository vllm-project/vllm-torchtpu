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
"""Prefix-cache hits finer than the DCP logical block (single-group and hybrid).

Under DCP a full-attention manager block spans ``block_size * dcp`` tokens.
This module contains the shared gating logic used by both the scheduler patch
(``patch_vllm_dcp_fine_prefix_hits``) and ``TPUModelRunner``'s dense CoW copy
path, so both sides always agree on whether fine hits are enabled and how many
groups can emit CoW copies per request.
"""

import functools
import inspect
import math
import sys
import weakref

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Maps id(kv_cache_config) -> (weakref, approved_unit) for multi-group configs
# evaluated by resolve_kv_cache_block_sizes. KVCacheConfig is an unhashable
# dataclass, so WeakKeyDictionary cannot be used directly; the weakref callback
# prevents leaks and checks object identity if an id is reused.
_HYBRID_FINE_PREFIX_UNITS: dict[int, tuple[weakref.ReferenceType, int]] = {}


def _record_hybrid_fine_prefix_unit(kv_cache_config, unit: int | None) -> None:
    key = id(kv_cache_config)
    if unit is None:
        _HYBRID_FINE_PREFIX_UNITS.pop(key, None)
        return

    def _cleanup(ref: weakref.ReferenceType, k: int = key) -> None:
        entry = _HYBRID_FINE_PREFIX_UNITS.get(k)
        if entry is not None and entry[0] is ref:
            _HYBRID_FINE_PREFIX_UNITS.pop(k, None)

    _HYBRID_FINE_PREFIX_UNITS[key] = (weakref.ref(kv_cache_config, _cleanup), unit)


def _get_hybrid_fine_prefix_unit(kv_cache_config) -> int | None:
    entry = _HYBRID_FINE_PREFIX_UNITS.get(id(kv_cache_config))
    if entry is None:
        return None
    ref, unit = entry
    return unit if ref() is kv_cache_config else None


def _dcp_hybrid_fine_prefix_match_unit(groups, vllm_config) -> int | None:
    """Return the fine prefix-hit unit for a hybrid attention DCP model, or None.

    Opt-in via ``TPU_DCP_HYBRID_FINE_PREFIX_HITS``. Requires no Mamba groups,
    ``FullAttentionManager`` on every cacheable group larger than the unit, and
    ``FullAttentionManager`` or ``SlidingWindowManager`` on groups equal to it.
    """
    from vllm.v1.core.kv_cache_utils import iter_layer_specs, resolve_dcp_kv_block_size
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    if not envs.TPU_DCP_HYBRID_FINE_PREFIX_HITS:
        return None
    # Mamba align mode uses upstream partial_hash_hits_enabled.
    if any(
        isinstance(leaf, MambaSpec)
        for group in groups
        for leaf in iter_layer_specs(group.kv_cache_spec)
    ):
        return None

    parallel_config = vllm_config.parallel_config
    dcp = parallel_config.decode_context_parallel_size
    group_block_sizes = [
        resolve_dcp_kv_block_size(g.kv_cache_spec, dcp) for g in groups
    ]
    cacheable = [
        (g, bs)
        for g, bs in zip(groups, group_block_sizes)
        if g.kv_cache_spec.prefix_cacheable
    ]
    if not cacheable:
        return None

    unit = vllm_config.cache_config.prefix_match_unit
    if unit is None:
        unit = math.gcd(*(bs for _, bs in cacheable))
    if unit <= 0 or unit >= math.lcm(*group_block_sizes):
        return None
    if any(bs % unit != 0 for _, bs in cacheable):
        raise ValueError(
            f"Invalid prefix_match_unit={unit}; all cacheable hybrid DCP KV "
            f"cache group block sizes {[bs for _, bs in cacheable]} must be "
            "divisible by it."
        )
    if unit % (parallel_config.cp_kv_cache_interleave_size * dcp) != 0:
        return None

    has_sub_block_full = False
    for group, bs in cacheable:
        for leaf in iter_layer_specs(group.kv_cache_spec):
            mgr_cls = KVCacheSpecRegistry.get_manager_class(leaf)
            if bs > unit:
                if mgr_cls is not FullAttentionManager:
                    return None
                has_sub_block_full = True
            elif mgr_cls not in (FullAttentionManager, SlidingWindowManager):
                return None
    return unit if has_sub_block_full else None


def dcp_fine_prefix_match_unit(kv_cache_config, vllm_config) -> int | None:
    """Return the fine prefix-hit unit for a DCP model, or None.

    Opt-in: a single full-attention (incl. MLA) group under DCP with
    prefix caching, no PCP, no KV connector other than a CPU offloading one,
    and an explicit ``--prefix-match-unit`` smaller than the logical block
    (block_size * dcp); or a multi-group hybrid attention model when
    ``TPU_DCP_HYBRID_FINE_PREFIX_HITS`` is set. Everything else keeps upstream
    behavior (hash == scheduler block).

    Offloading connectors chunk at the logical block and key each chunk by its
    last fine hash, so they work with a finer hash unit; see
    ``_patch_vllm_offload_fine_prefix_alignment`` for the one load case that
    needs care.
    """
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    from vllm_torchtpu import _is_offloading_connector

    cache_config = vllm_config.cache_config
    parallel_config = vllm_config.parallel_config
    unit = cache_config.prefix_match_unit
    dcp = parallel_config.decode_context_parallel_size
    groups = kv_cache_config.kv_cache_groups
    if (
        not cache_config.enable_prefix_caching
        or dcp <= 1
        or parallel_config.prefill_context_parallel_size != 1
        # P/D connectors consume block hashes at block granularity.
        or (
            vllm_config.kv_transfer_config is not None
            and not _is_offloading_connector(vllm_config.kv_transfer_config)
        )
        or not groups
    ):
        return None
    if len(groups) > 1:
        return _dcp_hybrid_fine_prefix_match_unit(groups, vllm_config)
    if unit is None:
        return None
    spec = groups[0].kv_cache_spec
    leaves = (
        spec.kv_cache_specs.values()
        if isinstance(spec, UniformTypeKVCacheSpecs)
        else (spec,)
    )
    # Only layers managed by FullAttentionManager (full attention and MLA,
    # incl. the DSA indexer cache), which implements fine-grained lookup and
    # partial-hit CoW. SWA / R-SWA / chunked-local / mamba are excluded.
    if not all(
        KVCacheSpecRegistry.get_manager_class(leaf) is FullAttentionManager
        for leaf in leaves
    ):
        return None
    logical_block = cache_config.block_size * dcp
    if unit >= logical_block:
        return None
    if logical_block % unit != 0:
        raise ValueError(
            f"Invalid prefix_match_unit={unit}; the DCP logical block size "
            f"block_size*dcp={logical_block} must be divisible by it."
        )
    return unit


def count_dcp_cow_eligible_groups(kv_cache_config, vllm_config, unit: int) -> int:
    """Return how many cacheable KV groups can emit a CoW pair per request.

    A group emits a CoW copy only when its resolved DCP block size is strictly
    larger than the fine prefix-match ``unit`` (for example, full-attention
    groups in a hybrid full-attention + unsharded SWA model).
    """
    from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size

    dcp = vllm_config.parallel_config.decode_context_parallel_size
    count = sum(
        1
        for group in kv_cache_config.kv_cache_groups
        if group.kv_cache_spec.prefix_cacheable
        and resolve_dcp_kv_block_size(group.kv_cache_spec, dcp) > unit
    )
    return max(1, count)


def _patch_hybrid_dcp_coordinator(kv_cache_coordinator) -> None:
    """Enable partial hash hits on HybridKVCacheCoordinator for hybrid DCP.

    Upstream ``partial_hash_hits_enabled`` only activates for Mamba align
    groups; this turns on the same path for full-attention + SWA layouts when
    ``resolve_kv_cache_block_sizes`` approved ``self.kv_cache_config`` with a
    matching fine prefix-hit unit (keeping scheduler and runner gated by one
    check in ``dcp_fine_prefix_match_unit``).
    """
    hybrid_cls = kv_cache_coordinator.HybridKVCacheCoordinator
    if getattr(hybrid_cls, "_tpu_dcp_fine_prefix_patch", False):
        return
    original_init = hybrid_cls.__init__
    init_signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.enable_partial_hash_hits:
            return
        hash_bs = self.hash_block_size
        approved_unit = _get_hybrid_fine_prefix_unit(self.kv_cache_config)
        if approved_unit is None or approved_unit != hash_bs:
            return
        bound = init_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        init_args = bound.arguments
        if (
            not init_args["allow_partial_hash_hits"]
            or not init_args["enable_caching"]
            or init_args["dcp_world_size"] <= 1
            or init_args["pcp_world_size"] != 1
        ):
            return
        sched_bs = self.scheduler_block_size
        if hash_bs <= 0 or hash_bs >= sched_bs or sched_bs % hash_bs != 0:
            return
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            MambaManager,
            SlidingWindowManager,
        )

        if any(isinstance(m, MambaManager) for m in self.single_type_managers):
            return
        has_sub_block_full = False
        for mgr, group in zip(
            self.single_type_managers, self.kv_cache_config.kv_cache_groups
        ):
            if not group.kv_cache_spec.prefix_cacheable:
                continue
            if mgr.block_size > hash_bs:
                if not (
                    isinstance(mgr, FullAttentionManager)
                    and type(mgr).supports_fine_grained_hash_lookup
                    and mgr.block_size % hash_bs == 0
                ):
                    return
                has_sub_block_full = True
            elif not (
                mgr.block_size == hash_bs
                and isinstance(mgr, (FullAttentionManager, SlidingWindowManager))
            ):
                return
        if not has_sub_block_full:
            return
        num_prefill_lookahead = init_args["num_prefill_lookahead"]
        if self.drop_eagle_group_ids and hash_bs < num_prefill_lookahead:
            raise ValueError(
                f"prefix_match_unit={hash_bs} must be >= "
                f"num_speculative_tokens={num_prefill_lookahead}."
            )
        self.enable_partial_hash_hits = True
        alignment = self._cache_hit_alignment_tokens
        for mgr in self.single_type_managers:
            mgr.cache_hit_alignment_tokens = alignment
        logger.info(
            "DCP hybrid fine-grained prefix hits enabled: "
            "scheduler_block_size=%d alignment_tokens=%d groups=%d",
            sched_bs,
            alignment,
            len(self.single_type_managers),
        )

    hybrid_cls.__init__ = __init__
    hybrid_cls._tpu_dcp_fine_prefix_patch = True


def patch_vllm_dcp_fine_prefix_hits() -> None:
    """Prefix-cache hits finer than the DCP logical block (single-group and hybrid).

    Under DCP a full-attention manager block is ``block_size * dcp`` tokens
    (e.g. 256 * 16 = 4096), and upstream hashes at that granularity for
    single-group models (and disables partial hash hits on non-Mamba hybrid
    models). With ``--prefix-match-unit U`` (single-group) or
    ``TPU_DCP_HYBRID_FINE_PREFIX_HITS=1`` (hybrid full-attention + unsharded
    SWA, defaulting ``U`` to the GCD of cacheable group block sizes) this patch:

    1. resolves ``(scheduler_block_size, hash_block_size)`` to
       ``(block_size * dcp, U)`` for eligible single-group configs, and for
       multi-group configs delegates sizing to the previous resolver while
       recording the ``dcp_fine_prefix_match_unit`` gate decision for
       ``HybridKVCacheCoordinator``;
    2. enables fine-grained partial hash hits at ``U`` alignment on both
       ``HybridKVCacheCoordinator`` (when approved in step 1) and
       ``UnitaryKVCacheCoordinator`` (single-group DCP with ``hash < block``).
       ``FullAttentionManager`` implements the fine-grained probe, prompt-tail
       partial entry, one-hash-unit EAGLE/MTP drop, and copy-on-write of the
       shared tail block; the scheduler forwards those CoW pairs as
       ``kv_cache_block_copies``, which the TPU runner applies per layer (see
       ``TPUModelRunner._apply_dense_kv_cache_block_copies``).

    The physical block size and allocation are unchanged.
    """
    from vllm.v1.core import kv_cache_coordinator, kv_cache_utils

    # (1) Block-size resolution. Wrap whatever is installed (the hybrid PCP
    # wrapper runs first in the registry) and republish the direct-name
    # imports, as EngineCore imports the function by name.
    resolve = kv_cache_utils.resolve_kv_cache_block_sizes
    if not getattr(resolve, "_tpu_dcp_fine_prefix_patch", False):
        previous_resolve = resolve

        @functools.wraps(previous_resolve)
        def resolve_kv_cache_block_sizes(kv_cache_config, vllm_config):
            unit = dcp_fine_prefix_match_unit(kv_cache_config, vllm_config)
            if len(kv_cache_config.kv_cache_groups) > 1:
                # Multi-group sizing stays with the previous resolver; record
                # the gate result so HybridKVCacheCoordinator.__init__ (which
                # does not receive vllm_config) shares this exact decision with
                # the runner.
                _record_hybrid_fine_prefix_unit(kv_cache_config, unit)
                return previous_resolve(kv_cache_config, vllm_config)
            if unit is None:
                if (
                    vllm_config.cache_config.prefix_match_unit is not None
                    and vllm_config.parallel_config.decode_context_parallel_size > 1
                    and len(kv_cache_config.kv_cache_groups) == 1
                ):
                    logger.warning(
                        "prefix_match_unit=%s is not applied under DCP for this "
                        "config (needs prefix caching, no PCP, no KV connector, "
                        "a single full-attention/MLA group, and a unit smaller "
                        "than block_size*dcp); prefix hits stay block-aligned.",
                        vllm_config.cache_config.prefix_match_unit,
                    )
                    orig_unit = vllm_config.cache_config.prefix_match_unit
                    try:
                        vllm_config.cache_config.prefix_match_unit = None
                        return previous_resolve(kv_cache_config, vllm_config)
                    finally:
                        vllm_config.cache_config.prefix_match_unit = orig_unit
                return previous_resolve(kv_cache_config, vllm_config)
            dcp = vllm_config.parallel_config.decode_context_parallel_size
            scheduler_block_size = vllm_config.cache_config.block_size * dcp
            logger.info(
                "DCP fine-grained prefix hits: scheduler_block_size=%d "
                "hash_block_size=%d (dcp=%d)",
                scheduler_block_size,
                unit,
                dcp,
            )
            return scheduler_block_size, unit

        # pyrefly: ignore[missing-attribute]
        resolve_kv_cache_block_sizes._tpu_dcp_fine_prefix_patch = True
        kv_cache_utils.resolve_kv_cache_block_sizes = resolve_kv_cache_block_sizes
        resolve = resolve_kv_cache_block_sizes
    # The offloading config builder imports it by name too; its tokens_per_hash
    # must match the scheduler's hash unit or offload keys land on the wrong
    # hash boundaries.
    for module_name in (
        "vllm.v1.engine.core",
        "vllm.v1.kv_offload.base",
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.config",
    ):
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, "resolve_kv_cache_block_sizes"):
            # pyrefly: ignore[missing-attribute]
            module.resolve_kv_cache_block_sizes = resolve

    # (2) Coordinators. Patch the classes (not the factory, which the hybrid PCP
    # patch owns): HybridKVCacheCoordinator handles multi-group configs approved
    # by the resolver above, and UnitaryKVCacheCoordinator handles the DCP
    # single-group case; otherwise upstream __init__ runs as-is.
    _patch_hybrid_dcp_coordinator(kv_cache_coordinator)

    cls = kv_cache_coordinator.UnitaryKVCacheCoordinator
    if getattr(cls, "_tpu_dcp_fine_prefix_patch", False):
        return
    original_init = cls.__init__
    original_find = cls.find_longest_cache_hit
    base_init = kv_cache_coordinator.KVCacheCoordinator.__init__
    # Bind by name instead of restating upstream's parameter list, so a new
    # upstream parameter is forwarded rather than breaking this wrapper.
    init_signature = inspect.signature(original_init)

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        bound = init_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        init_args = dict(bound.arguments)
        del init_args["self"]
        kv_cache_config = init_args["kv_cache_config"]
        hash_block_size = init_args["hash_block_size"]
        num_prefill_lookahead = init_args.get("num_prefill_lookahead", 0)
        fine = (
            init_args["enable_caching"]
            and init_args["dcp_world_size"] > 1
            and init_args["pcp_world_size"] == 1
            and len(kv_cache_config.kv_cache_groups) == 1
            and hash_block_size < init_args["scheduler_block_size"]
        )
        if not fine:
            original_init(self, *args, **kwargs)
            return
        # Upstream's __init__ forwards all of its arguments to the base
        # __init__, then sets the attributes below. Mirror that minus its
        # hash_block_size == block_size assert.
        base_init(self, **init_args)
        manager = self.single_type_managers[0]
        self.kv_cache_spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.dcp_world_size = manager.dcp_world_size
        self.pcp_world_size = init_args["pcp_world_size"]
        self.block_size = manager.block_size
        self.hash_block_size = hash_block_size
        manager.use_eagle = 0 in self.drop_eagle_group_ids
        if not type(manager).supports_fine_grained_hash_lookup:
            raise ValueError(
                f"{type(manager).__name__} does not support prefix hits finer "
                "than its block; unset --prefix-match-unit."
            )
        if self.block_size % hash_block_size != 0:
            raise ValueError(
                f"prefix_match_unit={hash_block_size} must divide the DCP "
                f"manager block size {self.block_size}."
            )
        # EAGLE/MTP drops one hash unit (not a whole block) from each hit; it
        # must still cover the multi-module prefill lookahead.
        if self.drop_eagle_group_ids and hash_block_size < num_prefill_lookahead:
            raise ValueError(
                f"prefix_match_unit={hash_block_size} must be >= "
                f"num_speculative_tokens={num_prefill_lookahead}."
            )
        self.enable_partial_hash_hits = True
        # Lets cache_blocks' reachability mask and the partial-tail entry use
        # hash-unit boundaries.
        manager.cache_hit_alignment_tokens = hash_block_size

    @functools.wraps(original_find)
    def find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
        if not self.enable_partial_hash_hits:
            return original_find(self, block_hashes, max_cache_hit_length)
        # Same as upstream but aligned to the hash unit, which switches
        # FullAttentionManager to its fine-grained probe; a hit ending inside
        # a block is then CoW-copied by the manager on allocation.
        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            kv_cache_spec=self.kv_cache_spec,
            drop_eagle_block=0 in self.drop_eagle_group_ids,
            alignment_tokens=self.hash_block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        return hit_blocks, hit_length, 0

    cls.__init__ = __init__
    cls.find_longest_cache_hit = find_longest_cache_hit
    cls._tpu_dcp_fine_prefix_patch = True
    logger.info(
        "Applied TPU patch: DCP fine-grained prefix hits (single-group and hybrid)."
    )
