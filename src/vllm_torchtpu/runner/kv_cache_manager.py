# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""KV-cache spec derivation, page-size padding, budgeting and allocation.

Moved verbatim out of `TPUModelRunner`; see vllm-project/vllm-torchtpu#713.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import torch
from vllm.config import get_layers_from_vllm_config, set_current_vllm_config
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.model_executor.layers.attention import (
    Attention,
    ChunkedLocalAttention,
    MLAAttention,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.models.deepseek_v4.attention import (
    DeepseekV4Attention,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v4.compressor import CompressorStateCache
from vllm.v1.attention.backend import AttentionLayer, AttentionType
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_builder,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout
from vllm.v1.worker.utils import (
    AttentionGroup,
    add_kv_sharing_layers_to_kv_cache_groups,
    prepare_kernel_block_sizes,
)

from vllm_torchtpu import envs, model_features, utils
from vllm_torchtpu.block_major_pool import (
    BlockMajorPoolBindable,
    BlockMajorPoolLayout,
    unified_block_major_enabled,
)
from vllm_torchtpu.core.kv_cache_compat import (
    KVCacheLayerEntry,
    group_block_size,
    group_leaf_specs,
    group_named_specs,
    group_representative_entry,
    group_representative_spec,
    group_spec_for_builder,
    is_full_attention_entry,
    make_full_attention_entry,
    make_mla_entry,
    make_sliding_window_entry,
    mark_entry_as_draft,
    replace_layer_spec,
    unwrap_layer_spec,
)
from vllm_torchtpu.core.mamba_checkpoint_retention import (
    maybe_retained_checkpoint_mamba_spec,
)
from vllm_torchtpu.core.runner_slot_mamba import (
    check_runner_slot_groups,
    maybe_runner_slot_mamba_spec,
)
from vllm_torchtpu.kernels.mla import dispatch as mla_dispatch
from vllm_torchtpu.kv_cache_materializer import (
    LayerKVCache,
    build_kernel_block_size_by_group_id,
    can_share_attention_cache,
    format_kv_cache_layout_summary,
    materialize_kv_cache_tensors,
    materialize_shared_attention_cache,
)
from vllm_torchtpu.kv_cache_spec_normalizer import (
    _is_deepseek_v32_indexer_spec,
    normalize_kv_cache_specs_for_tpu,
    resolve_subpage_packing_block_size,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
    PallasMLAttentionBackend,
    VllmTPUDeepseekV32IndexerBackend,
)
from vllm_torchtpu.layers.adapter.owned_kv_cache import TpuOwnedKVCache
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadataBuilder
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform
from vllm_torchtpu.runner.kv_cache_dsv4 import DsV4KVCacheAllocator
from vllm_torchtpu.runner.kv_group_size import (
    kv_cache_group_size,
    kv_cache_layer_buckets,
)
from vllm_torchtpu.runner.kv_page_runs import bind_kv_page_runs
from vllm_torchtpu.runner.model_adapters import ModelAdapter
from vllm_torchtpu.utils import synchronize_tensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_torchtpu.kernels.mla.kv_cache_utils import SparseMLAKVCacheSpec
    from vllm_torchtpu.models.deepseek_v41.kv_cache import DsV41KVCacheAllocator
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    class _TpuKVCacheBackend(Protocol):
        """Typing-only view of the KV cache methods on TPU attention backends."""

        @staticmethod
        def get_kv_cache_shape(
            num_blocks: int,
            block_size: int,
            num_kv_heads: int,
            head_size: int,
            cache_dtype_str: str | torch.dtype = "auto",
        ) -> tuple[int, ...]: ...

        @staticmethod
        def get_kv_cache_page_size_bytes(
            block_size: int,
            num_kv_heads: int,
            head_size: int,
            cache_dtype_str: str | torch.dtype = "auto",
        ) -> int: ...

        @staticmethod
        def get_name() -> str: ...


logger = init_logger(__name__)


def dcp_replicated_page_tokens(
    attn_module: object, block_size: int, vllm_config: VllmConfig
) -> int:
    """Tokens per physical page of an attention layer.

    Under DCP every attention spec in a group is DCP-sharded, so the manager
    block is ``block_size * dcp`` tokens. A layer that keeps its KV whole on
    every rank (`PallasAttentionBackendImpl.kv_replicated_over_dcp`, e.g. a
    drafter next to a DCP-sharded target) stores that whole logical block in
    one page: its spec keeps ``block_size`` (so it groups with the sharded
    layers) and budgets ``dcp`` times the page bytes, and it is allocated
    with ``block_size * dcp``-token pages that the logical block table
    addresses directly.

    Why the spec keeps the default ``dcp_sharded=True`` instead of
    ``dcp_sharded=False`` (which vLLM's Model Runner V2 sets on a draft that
    runs at DCP 1): a spec whose ``dcp_sharded`` differs from the target's is
    not uniform with it (``UniformTypeKVCacheSpecs.is_uniform_type``), so vLLM
    would give the draft its own KV cache group and block table. The TPU
    drafter reads its KV through the target's block table (one group, which
    also keeps the drafter usable with ``--disable-hybrid-kv-cache-manager``).
    The spec therefore counts ``block_size`` tokens per page like the target's
    sharded specs, and only the page bytes (``page_size_padded``) and the
    allocated tensor hold the ``block_size * dcp`` tokens of the whole block.
    """
    dcp = vllm_config.parallel_config.decode_context_parallel_size
    if dcp > 1 and isinstance(attn_module, Attention):
        impl = cast("Attention", attn_module).impl
        if isinstance(impl, PallasAttentionBackendImpl) and impl.kv_replicated_over_dcp:
            return block_size * dcp
    return block_size


def _reject_dcp_draft_layout(
    layer_name: str, *, hma_enabled: bool, has_mamba: bool, unified_kv_layout: bool
) -> None:
    """A drafter layer under DCP (kept whole on every rank, or DCP-sharded
    through `enable_sharded_draft_dcp`) gets an exact spec in the target's
    single KV cache group and its own page size. The hybrid KV cache manager
    (several groups), Mamba layers and the unified KV layout (which allocates
    ``block_size``-token pages for every layer) do not keep that layout:
    reject them at startup."""
    if hma_enabled or has_mamba or unified_kv_layout:
        raise NotImplementedError(
            f"Draft layer {layer_name} under decode context parallelism needs "
            "--disable-hybrid-kv-cache-manager, no Mamba layers and no unified "
            f"KV layout (hybrid manager on: {hma_enabled}, Mamba layers: "
            f"{has_mamba}, unified KV layout: {unified_kv_layout})."
        )


def is_cache_for_ds_v4(attn_module: AttentionLayerBase) -> bool:
    """Whether this module owns one of DeepSeek-V4's custom KV caches.

    These build their own specs in the TPU's packed layout, so the specs must
    reach vLLM verbatim rather than through `_normalize_one_spec`.
    """
    return isinstance(
        attn_module,
        (
            DeepseekV4Attention,
            DeepseekV4SWACache,
            DeepseekV4IndexerCache,
            CompressorStateCache,
        ),
    )


# TODO(#5335): Move is_cache_for_ds_v41 and KVCacheManager.ds_v41 behind
# ModelHooks once model-owned KV-cache runner hooks (#4540) land on main.
def is_cache_for_ds_v41(module: object) -> bool:
    """Whether this module owns a DeepSeek-V4.1 word-pool KV cache.

    Looks up the already-imported `models.deepseek_v41.kv_cache` module in
    `sys.modules` so non-DSv4.1 models keep the model directory completely lazy
    while preserving exact `isinstance` semantics.
    """
    kv_cache_mod = sys.modules.get("vllm_torchtpu.models.deepseek_v41.kv_cache")
    if kv_cache_mod is None:
        return False
    return isinstance(module, kv_cache_mod.DsV41CacheLayer)


def _mla_with_full_attention_only(layers: dict[str, AttentionLayerBase]) -> bool:
    """Whether `layers` are full-attention MLA layers plus full-attention
    `Attention` layers only (e.g. an MLA target with a plain-attention drafter).

    vLLM groups their `MLAAttentionSpec` and `FullAttentionSpec` (one block
    size) as one `UniformTypeKVCacheSpecs`, so the layers need no common page.
    """
    attention = [m for m in layers.values() if isinstance(m, Attention)]
    mla = [m for m in layers.values() if isinstance(m, MLAAttention)]
    return (
        bool(mla)
        and bool(attention)
        and all(m.sliding_window is None for m in attention)
        and all(m.sliding_window is None for m in mla)
        and not any(
            isinstance(m, MambaBase) or is_cache_for_ds_v4(m) or is_cache_for_ds_v41(m)
            for m in layers.values()
        )
    )


def sparse_mla_page_size_bytes(
    attn_module: MLAAttention, block_size: int, kv_cache_dtype: torch.dtype
) -> int | None:
    """A sparse MLA layer's page bytes from its (nope, rope) layout specs.

    None when the layer is not sparse, so dense MLA keeps the padded
    `PallasMLAttentionBackend.get_kv_cache_page_size_bytes`.
    """
    if getattr(attn_module, "use_sparse", False) is not True:
        return None
    return PallasMLAttentionBackend.get_sparse_kv_cache_page_size_bytes(
        block_size, attn_module.head_size, kv_cache_dtype
    )


def check_kv_caches_cover_block_ids(
    kv_caches: Mapping[str, torch.Tensor | tuple[torch.Tensor, ...]],
    kv_cache_tensors: Iterable[KVCacheTensor],
    num_blocks: int,
    spec_for_layer: Callable[[str], KVCacheSpec],
) -> None:
    """Check block coverage for dense caches in scheduler-page layout."""
    for kv_cache_tensor in kv_cache_tensors:
        for layer_name in kv_cache_tensor.layers:
            spec = spec_for_layer(layer_name)
            if not isinstance(spec, AttentionSpec) or isinstance(
                spec, MLAAttentionSpec
            ):
                continue
            kv_cache = kv_caches.get(layer_name)
            if kv_cache is None:
                raise ValueError(f"Missing KV cache for attention layer {layer_name}")
            for buf in kv_cache if isinstance(kv_cache, tuple) else (kv_cache,):
                if buf.shape[0] < num_blocks:
                    raise ValueError(
                        f"KV cache for {layer_name} holds {buf.shape[0]} "
                        f"blocks, but the scheduler can issue block IDs through "
                        f"{num_blocks - 1} ({num_blocks} blocks; "
                        f"{len(kv_cache_tensor.layers)} layer(s) in this "
                        f"{kv_cache_tensor.size}-byte backing allocation). "
                        "TPU kernels do not bounds-check these "
                        "indices."
                    )


def _warn_if_kv_cache_is_padded(
    backend: type[_TpuKVCacheBackend],
    block_size: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
) -> None:
    """Warn when a page costs more than its shape and dtype imply.

    The baseline is one key and one value vector per head per token. Layouts
    exceed it by rounding the packing dimension up to a 32-bit word and
    head_size up to a 128-lane register; either wastes HBM.

    Read through `get_kv_cache_shape` so any backend works, but MLA has no
    per-head key and value and so is not described by this baseline.
    """
    page_shape = backend.get_kv_cache_shape(
        1, block_size, num_kv_heads, head_size, dtype
    )
    actual = math.prod(page_shape) * dtype.itemsize
    unpadded = block_size * 2 * num_kv_heads * head_size * dtype.itemsize
    if actual == unpadded:
        return
    logger.warning_once(
        "KV cache pages are %.2fx larger than num_kv_heads=%d at "
        "head_size=%d with dtype %s requires: the %s layout pads head_size to "
        "a whole 128-lane register and the K/V vectors to a whole 32-bit word, "
        "so HBM use exceeds a shape-and-dtype estimate. Where head_size is a "
        "multiple of 128, lowering tensor parallelism (more KV heads per rank) "
        "or enabling attention data parallelism avoids it.",
        actual / unpadded,
        num_kv_heads,
        head_size,
        dtype,
        backend.get_name(),
    )


def _resolve_layer_native_kv_cache_geometry(
    layer_name: str,
    spec: KVCacheSpec,
    num_blocks: int,
    *,
    static_forward_context: Mapping[str, Any],
    backend_cls: type[_TpuKVCacheBackend] | None,
    vllm_config: VllmConfig,
    attn_subpage_layout: Mapping[str, tuple[int, int]] = {},
    owned_block_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[
    list[tuple[tuple[int, ...], torch.dtype]] | None,
    tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec] | None,
]:
    """Return ``(geometry, sparse_specs)`` for one attention layer.

    ``geometry`` is the exact ``[(shape, dtype), ...]`` list of native TPU
    arrays allocated for ``layer_name`` at ``num_blocks`` (or ``None`` for
    non-attention / Mamba specs). Used uniformly for HMA budget sizing,
    dual-bank region bucketing, and device cache allocation so all three
    agree on every layer's native array geometry.
    """
    if isinstance(spec, MambaSpec) or not isinstance(spec, AttentionSpec):
        return None, None
    if layer_name not in static_forward_context:
        raise KeyError(
            f"Layer {layer_name!r} is missing from "
            "compilation_config.static_forward_context"
        )
    attn_module = static_forward_context[layer_name]
    if isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)):
        if getattr(attn_module, "use_sparse", False) is True:
            sparse_specs = PallasMLAttentionBackend.get_sparse_kv_cache_specs(
                num_blocks,
                spec.block_size,
                spec.head_size,
                spec.dtype,
            )
            return (
                [(tuple(s.shape), s.torch_dtype) for s in sparse_specs],
                sparse_specs,
            )
        if owned_block_shapes and layer_name in owned_block_shapes:
            one_block = owned_block_shapes[layer_name]
            return [((num_blocks, *one_block[1:]), spec.dtype)], None
        if isinstance(attn_module, TpuOwnedKVCache):
            owned_shape = attn_module.kv_cache_shape(num_blocks)
            if owned_shape is not None:
                if num_blocks != 1:
                    one_block = attn_module.kv_cache_shape(1)
                    block_shape = None if one_block is None else tuple(one_block)
                    if block_shape is None or tuple(owned_shape) != (
                        num_blocks,
                        *block_shape[1:],
                    ):
                        raise ValueError(
                            f"{layer_name}: kv_cache_shape({num_blocks})="
                            f"{tuple(owned_shape)}, expected leading dim "
                            f"{num_blocks} and block shape {block_shape}"
                        )
                return [(tuple(owned_shape), spec.dtype)], None
        mla_backend_cls = (
            VllmTPUDeepseekV32IndexerBackend
            if isinstance(attn_module, DeepseekV32IndexerCache)
            else PallasMLAttentionBackend
        )
        kv_cache_shape = mla_backend_cls.get_kv_cache_shape(
            num_blocks,
            spec.block_size,
            spec.num_kv_heads,
            spec.head_size,
            spec.dtype,
        )
        return [(tuple(kv_cache_shape), spec.dtype)], None

    attn_backend = (
        backend_cls
        if backend_cls is not None
        else cast("type[_TpuKVCacheBackend]", PallasAttentionBackend)
    )
    kbs, subpage_split = attn_subpage_layout.get(layer_name, (spec.block_size, 1))
    page_tokens = dcp_replicated_page_tokens(attn_module, kbs, vllm_config)
    kv_cache_shape = attn_backend.get_kv_cache_shape(
        num_blocks * subpage_split,
        page_tokens,
        spec.num_kv_heads,
        spec.head_size,
        spec.dtype,
    )
    return [(tuple(kv_cache_shape), spec.dtype)], None


def _layer_native_kv_cache_geometry(
    layer_name: str,
    spec: KVCacheSpec,
    num_blocks: int,
    *,
    static_forward_context: Mapping[str, Any],
    backend_cls: type[_TpuKVCacheBackend] | None,
    vllm_config: VllmConfig,
    attn_subpage_layout: Mapping[str, tuple[int, int]] = {},
    owned_block_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> list[tuple[tuple[int, ...], torch.dtype]] | None:
    """Return the native ``[(shape, dtype), ...]`` list for one layer."""
    geometry, _ = _resolve_layer_native_kv_cache_geometry(
        layer_name,
        spec,
        num_blocks,
        static_forward_context=static_forward_context,
        backend_cls=backend_cls,
        vllm_config=vllm_config,
        attn_subpage_layout=attn_subpage_layout,
        owned_block_shapes=owned_block_shapes,
    )
    return geometry


def _assign_non_colliding_regions(
    layers: Sequence[str],
    pool: Sequence[tuple[int, int]],
    current: Mapping[str, tuple[int, int]],
    forbidden: Mapping[str, set[tuple[int, int]]],
) -> dict[str, tuple[int, int]] | None:
    """Reassign colliding layers in ``layers`` to distinct non-forbidden regions."""
    region_owner: dict[tuple[int, int], str] = {}
    colliding: list[str] = []
    for layer in layers:
        if current[layer] in forbidden[layer]:
            colliding.append(layer)
        else:
            region_owner[current[layer]] = layer

    cur_used = {current[layer] for layer in layers}
    all_forbidden = {r for regs in forbidden.values() for r in regs}
    # Prefer unused regions never read as prefix sources, then other unused
    # regions, then vacated colliding regions, and kept peer regions last.
    candidates = (
        [r for r in pool if r not in cur_used and r not in all_forbidden]
        + [r for r in pool if r not in cur_used and r in all_forbidden]
        + [r for r in pool if r in cur_used and r not in region_owner]
        + [r for r in pool if r in region_owner]
    )

    def augment(layer: str, visited: set[tuple[int, int]]) -> bool:
        forb = forbidden[layer]
        for region in candidates:
            if region not in forb and region not in region_owner:
                region_owner[region] = layer
                return True
        for region in candidates:
            if region in forb or region in visited:
                continue
            visited.add(region)
            owner = region_owner.get(region)
            if owner is not None and augment(owner, visited):
                region_owner[region] = layer
                return True
        return False

    if not all(augment(layer, set()) for layer in colliding):
        return None
    return {layer: region for region, layer in region_owner.items()}


@runtime_checkable
class DcpShardedAttentionLayer(Protocol):
    """Attention layer that explicitly declares whether its KV cache is
    sharded across decode-context-parallel ranks.

    Conforming layers expose ``dcp_sharded: bool``; non-conforming MLA layers
    default to ``True`` (vLLM's standard MLA behavior).
    """

    @property
    def dcp_sharded(self) -> bool: ...


@runtime_checkable
class LoopSourceAttentionLayer(Protocol):
    """Attention layer that reads a separate source layer's KV cache while
    writing its own KV cache in the same step (dual-bank loop attention).

    ``loop_source_layer_name`` names the ``static_forward_context`` key of the
    source layer whose physical KV region must not alias this layer's region,
    or ``None`` when the layer has no external loop source.
    """

    @property
    def loop_source_layer_name(self) -> str | None: ...


def _resolve_attention_regions(
    kv_cache_tensors: Sequence[KVCacheTensor],
    static_forward_context: Mapping[str, Any],
    per_layer_spec: Callable[[str], KVCacheSpec],
    attn_subpage_layout: Mapping[str, tuple[int, int]],
    *,
    vllm_config: VllmConfig,
    kv_cache_groups: Sequence[KVCacheGroupSpec] = (),
    backend_cls: type[_TpuKVCacheBackend] | None = None,
) -> dict[str, tuple[int, int]]:
    """Map each layer in ``kv_cache_tensors`` to its ``(offset, block_stride)`` region.

    Starts from vLLM's default placement. When a dual-bank layer reads a
    separate source layer's KV cache (``loop_source_layer_name``) while writing
    its own KV cache in the same step, landing both on the same physical region
    aliases the live read with the in-place write and forces full-pool buffer
    copies. Reassign colliding groups within the existing regions of the same
    native cache geometry so HBM usage, block budget, and intra-group
    exclusivity (including sibling ``KVCacheTensor``s of the same
    ``KVCacheGroupSpec``) are unchanged.
    """
    default_region: dict[str, tuple[int, int]] = {}
    for tensor in kv_cache_tensors:
        for index, layer_name in enumerate(tensor.layers):
            default_region[layer_name] = (
                tensor.offset + index * tensor.layer_stride,
                tensor.block_stride,
            )

    source_by_layer: dict[str, str] = {}
    conflicts_by_layer: dict[str, list[str]] = {}
    for layer_name in default_region:
        module = static_forward_context.get(layer_name)
        if not isinstance(module, LoopSourceAttentionLayer):
            continue
        source_name = module.loop_source_layer_name
        if source_name is not None and source_name in default_region:
            source_by_layer[layer_name] = source_name
            conflicts_by_layer.setdefault(layer_name, []).append(source_name)
            conflicts_by_layer.setdefault(source_name, []).append(layer_name)

    if not any(
        default_region[layer] == default_region[src]
        for layer, src in source_by_layer.items()
    ):
        return default_region

    layer_bucket: dict[str, tuple[Any, ...]] = {}
    bucket_regions: dict[tuple[Any, ...], list[tuple[int, int]]] = {}
    bucket_region_sets: dict[tuple[Any, ...], set[tuple[int, int]]] = {}
    for tensor in kv_cache_tensors:
        for layer_name in tensor.layers:
            region = default_region[layer_name]
            geom = _layer_native_kv_cache_geometry(
                layer_name,
                per_layer_spec(layer_name),
                1,
                static_forward_context=static_forward_context,
                backend_cls=backend_cls,
                vllm_config=vllm_config,
                attn_subpage_layout=attn_subpage_layout,
            )
            if geom is not None:
                bucket: tuple[Any, ...] = (tensor.block_stride, tuple(geom))
                layer_bucket[layer_name] = bucket
                seen = bucket_region_sets.setdefault(bucket, set())
                if region not in seen:
                    seen.add(region)
                    bucket_regions.setdefault(bucket, []).append(region)

    group_siblings: dict[str, set[str]] = {}
    for group in kv_cache_groups:
        members = set(group.layer_names)
        for layer_name in group.layer_names:
            group_siblings.setdefault(layer_name, set()).update(members)

    assigned = dict(default_region)
    for regions in bucket_regions.values():
        regions.sort()

    for tensor in kv_cache_tensors:
        layers = list(tensor.layers)
        if not any(
            layer in source_by_layer
            and assigned[layer] == assigned[source_by_layer[layer]]
            for layer in layers
        ):
            continue
        buckets = {layer_bucket.get(layer) for layer in layers}
        if len(buckets) != 1 or None in buckets:
            logger.warning_once(
                "Skipping dual-bank KV cache region de-aliasing for %d layers "
                "spanning incompatible geometry buckets %s; keeping default "
                "placement.",
                len(layers),
                tuple(sorted(buckets, key=repr)),
            )
            continue
        tensor_bucket = next(iter(buckets))
        assert tensor_bucket is not None
        pool = bucket_regions[tensor_bucket]
        tensor_layer_set = set(layers)
        forbidden = {
            layer: (
                {assigned[other] for other in conflicts_by_layer.get(layer, ())}
                | {
                    assigned[sib]
                    for sib in group_siblings.get(layer, ())
                    if sib not in tensor_layer_set and sib in assigned
                }
            )
            for layer in layers
        }
        cur = _assign_non_colliding_regions(layers, pool, assigned, forbidden)
        if cur is None:
            logger.warning_once(
                "Unable to eliminate dual-bank KV cache region collision "
                "within %d existing regions for %d layers; keeping default "
                "placement.",
                len(pool),
                len(layers),
            )
            continue

        assert len(cur) == len(layers), (
            "Reassigned KV cache regions within a group must remain distinct"
        )
        assert set(cur.values()).issubset(bucket_region_sets[tensor_bucket]), (
            "Reassigned KV cache regions must stay within existing pool regions"
        )
        assigned.update(cur)

    return assigned


@dataclasses.dataclass(frozen=True)
class _CompactMambaSizing:
    """Inputs of the compact-mamba block count, kept from get_kv_cache_spec
    until the KV budget is known (see
    `KVCacheManager.size_compact_mamba_kv_cache`)."""

    attn_page_size_bytes: int
    unpadded_mamba_page_size_bytes: int
    num_attn_groups: int
    num_mamba_groups: int
    group_size: int
    mamba_num_blocks: int
    # Exact per-slot bytes summed across all Mamba layers on this worker.
    # Avoids over/under-counting HBM when Mamba layers have distinct page sizes
    # or when a bucket is padded up to `group_size`.
    mamba_slot_bytes: int | None = None
    # Real count of attention layers on this worker (defaults to
    # `group_size * num_attn_groups` for callers that do not pass it).
    num_attn_layers: int | None = None

    @property
    def is_attention_free(self) -> bool:
        """True for Mamba-only models with no attention KV groups."""
        return self.num_attn_groups == 0

    @property
    def effective_num_attn_layers(self) -> int:
        """Physical attention layer count used for HBM budgeting."""
        if self.num_attn_layers is not None:
            return self.num_attn_layers
        return self.group_size * self.num_attn_groups

    @property
    def mamba_per_tensor_bytes(self) -> int:
        """Mamba slot bytes in each of the `group_size` layer regions."""
        return (
            self.num_mamba_groups
            * self.mamba_num_blocks
            * self.unpadded_mamba_page_size_bytes
        )

    @property
    def mamba_total_bytes(self) -> int:
        """Total compact Mamba slot bytes across all Mamba layers."""
        if self.mamba_slot_bytes is not None:
            return self.mamba_num_blocks * self.mamba_slot_bytes
        return self.group_size * self.mamba_per_tensor_bytes

    def attn_blocks_that_fit(self, avail: int) -> int:
        """Attention blocks per layer that fit in `avail` next to the mamba
        slots; zero or negative when none do (or for attention-free models)."""
        attn_layers = self.effective_num_attn_layers
        if attn_layers == 0 or self.attn_page_size_bytes <= 0:
            return 0
        return (avail - self.mamba_total_bytes) // (
            attn_layers * self.attn_page_size_bytes
        )


def _is_kv_cache_attention_layer(mod: Any) -> bool:
    """True for decoder attention layers that own a KV cache spec."""
    if isinstance(mod, Attention):
        return (
            mod.kv_sharing_target_layer_name is None
            and mod.attn_type == AttentionType.DECODER
        )
    return isinstance(mod, MLAAttention)


_COMPACT_MAMBA_FIT_HINT = (
    "Raise `gpu_memory_utilization` or lower `max_num_seqs`; after the profile "
    "run, lowering `max_num_batched_tokens` also shrinks the activations it "
    "measured."
)


class KVCacheManager:
    """Owns the KV-cache spec/sizing half of `TPUModelRunner`."""

    def __init__(self, runner: TPUModelRunner) -> None:
        self.runner = runner
        # The runner's optional model adapter (set in load_model); when set it
        # owns the KV cache spec and allocation.
        self.model_adapter: ModelAdapter | None = None
        self.ds_v4 = DsV4KVCacheAllocator(runner)
        # Set when get_kv_cache_spec selects the compact-mamba layout.
        self._compact_mamba_sizing: _CompactMambaSizing | None = None
        # Saved during initialize_kv_cache so TPUWorker can register KV caches
        # with the active connector after compilation and heap release.
        self._pending_kv_caches: dict[str, LayerKVCache] | None = None

    @functools.cached_property
    def ds_v41(self) -> DsV41KVCacheAllocator:
        # Lazy-import so non-DSv4.1 models do not eagerly load DSv4.1 Pallas kernels.
        from vllm_torchtpu.models.deepseek_v41.kv_cache import DsV41KVCacheAllocator

        return DsV41KVCacheAllocator(self.runner)

    def get_kv_cache_spec(self) -> dict[str, KVCacheLayerEntry]:
        """
        Generates the KVCacheSpec by parsing the kv cache format from each
        Attention module in the static forward context.
        Returns:
            A dictionary mapping layer names to their KV cache format.
            Layers that do not need KV cache are not included.
        """
        if self.model_adapter is not None:
            return self.model_adapter.get_kv_cache_spec()
        layers = get_layers_from_vllm_config(
            self.runner.vllm_config,
            (AttentionLayerBase, MambaBase),  # type: ignore[type-abstract]
        )
        backend_cls = TpuPlatform._find_dense_attention_backend(self.runner.vllm_config)
        block_size = self.runner.vllm_config.cache_config.block_size
        cache_dtype_str = self.runner.vllm_config.cache_config.cache_dtype

        # Model-owned caches are attention pages too: an owned-only model with
        # groups of different shapes needs its native regions padded below.
        has_attention = any(
            isinstance(m, (Attention, MLAAttention, TpuOwnedKVCache))
            for m in layers.values()
        )
        has_mamba = any(isinstance(m, MambaBase) for m in layers.values())
        if (
            self.runner._unified_kv_layout
            and any(isinstance(m, MLAAttention) for m in layers.values())
            and any(isinstance(m, Attention) for m in layers.values())
        ):
            # The unified pool takes one geometry from the first attention
            # group and binds a pool of that shape to every attention layer.
            # The per-layer layout serves this mix only without Mamba layers
            # (`_update_mamba_page_size_padded` rejects it with them).
            hint = (
                " The combination is not supported with Mamba layers."
                if has_mamba
                else " Use the per-layer KV cache layout "
                "(TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=0)."
            )
            raise NotImplementedError(
                "The unified KV block pool does not support MLA and plain "
                "Attention layers in one model (e.g. an MLA target with a "
                "plain-attention drafter)." + hint
            )
        hma_enabled = not self.runner.scheduler_config.disable_hybrid_kv_cache_manager
        self.runner._subpage_kernel_block_size = (
            resolve_subpage_packing_block_size(
                layers,
                self.runner.vllm_config,
                self.runner.kv_cache_dtype,
                cast("type[PallasAttentionBackend]", backend_cls),
                block_size,
            )
            if hma_enabled
            and has_attention
            and not has_mamba
            and not any(
                is_cache_for_ds_v4(m) or is_cache_for_ds_v41(m) for m in layers.values()
            )
            and not self.runner._unified_kv_layout
            and backend_cls is not None
            else None
        )
        subpage_packing = self.runner._subpage_kernel_block_size is not None
        attn_block_size = self.runner._subpage_kernel_block_size or block_size
        if subpage_packing:
            self.runner._hybrid_uniform_page_size_bytes = None
        elif has_attention and not self.runner._unified_kv_layout:
            self._update_attention_page_size_padded(layers, block_size)
            if has_mamba:
                self._update_mamba_page_size_padded(layers, block_size)
        elif (
            has_mamba
            and self.runner.model_config.is_attention_free
            and not self.runner._unified_kv_layout
        ):
            self._select_attention_free_compact_mamba_layout(layers)

        # Compact-mamba sizing (above) gave GDN, KDA, and Mamba-2/Mamba-3 layers
        # their own slot arrays, indexed by the runner's per-request slot ids:
        # their scheduler blocks are never read.
        runner_owns_mamba_slots = (
            not self.runner._unified_kv_layout
            and not self.runner._uniform_mamba_layout
            and self.runner._mamba_num_blocks is not None
        )

        kv_cache_spec: dict[str, KVCacheLayerEntry] = {}
        # DSv4 layers whose specs must reach vLLM verbatim; see
        # `is_cache_for_ds_v4`.
        ds_v4_layers: set[str] = set()
        ds_v41_layers: set[str] = set()
        # Sparse MLA layers sized from their allocated (nope, rope) specs,
        # which the normalizer's dense MLA page formula does not model.
        sparse_mla_layers: set[str] = set()
        # Per-block shapes of model-owned caches that allocate their own exact
        # shape (`TpuOwnedKVCache.kv_cache_shape`); their specs are exact as
        # given and are budgeted from these shapes.
        owned_block_shapes: dict[str, tuple[int, ...]] = {}
        # Attention layers kept whole on every DCP rank, with exact specs
        # (`dcp_replicated_page_tokens`).
        dcp_replicated_layers: set[str] = set()
        for layer_name, attn_module in layers.items():
            # Linear Attention path
            if isinstance(attn_module, MambaBase):
                spec = attn_module.get_kv_cache_spec(self.runner.vllm_config)
                if spec is not None:
                    kv_cache_spec[layer_name] = maybe_retained_checkpoint_mamba_spec(
                        maybe_runner_slot_mamba_spec(
                            spec,
                            self.runner.vllm_config,
                            runner_owns_slots=runner_owns_mamba_slots,
                        )
                    )
            elif is_cache_for_ds_v41(attn_module):
                ds_v41_layers.add(layer_name)
                spec = attn_module.get_kv_cache_spec(self.runner.vllm_config)
                if spec is not None:
                    kv_cache_spec[layer_name] = spec
            # DSv4's attention, SWA, compressor and indexer caches all build
            # their own specs, as the reference does.
            elif is_cache_for_ds_v4(attn_module):
                ds_v4_layers.add(layer_name)
                spec = attn_module.get_kv_cache_spec(self.runner.vllm_config)
                if spec is not None:
                    kv_cache_spec[layer_name] = spec
            # Classic Attention path
            elif isinstance(attn_module, Attention):
                if (
                    attn_module.attn_type == AttentionType.DECODER
                    and attn_module.head_size == 64
                    and self.runner.cache_config.get_resolved_kv_cache_layout()
                    is VllmKVCacheLayout.LBHNC
                ):
                    raise NotImplementedError(
                        f"Layer {layer_name} has head_dim==64, which the "
                        "SEQ_ALONG_LANE (VLLM_KV_CACHE_LAYOUT=HND) RPA kernel "
                        "does not implement. Use VLLM_KV_CACHE_LAYOUT=NHD."
                    )
                if (
                    kv_tgt_layer := attn_module.kv_sharing_target_layer_name
                ) is not None:
                    if kv_tgt_layer not in layers:
                        raise ValueError(
                            f"Layer {layer_name} reuses KV cache from missing "
                            f"target layer {kv_tgt_layer}."
                        )
                    target_module = layers[kv_tgt_layer]
                    if not isinstance(target_module, Attention):
                        raise ValueError(
                            f"Layer {layer_name} reuses KV cache from "
                            f"non-attention target layer {kv_tgt_layer}."
                        )
                    if target_module.kv_sharing_target_layer_name is not None:
                        raise ValueError(
                            f"Layer {layer_name} reuses KV cache from "
                            f"{kv_tgt_layer}, which is itself a shared KV "
                            "layer."
                        )
                    self._validate_shared_kv_cache_layout(
                        layer_name,
                        attn_module,
                        kv_tgt_layer,
                        target_module,
                        hma_enabled,
                    )
                    # The layer doesn't need its own KV cache and will use that of
                    # the target layer. We skip creating a KVCacheSpec for it, so
                    # that KV cache management logic will act as this layer does
                    # not exist, and doesn't allocate KV cache for the layer. This
                    # enables the memory saving of cross-layer kv sharing, allowing
                    # a given amount of memory to accommodate longer context lengths
                    # or enable more requests to be processed simultaneously.
                    self.runner.shared_kv_cache_layers[layer_name] = kv_tgt_layer
                    continue

                if attn_module.attn_type == AttentionType.DECODER:
                    if isinstance(attn_module, ChunkedLocalAttention):
                        logger.warning_once(
                            "Using irope in Pallas is not supported yet, it "
                            "will fall back to global attention for long context."
                        )
                    # The layout can pad a page past what its shape and dtype
                    # imply, with no other signal that it did. Take the backend
                    # off this layer so it always matches the dimensions below.
                    assert backend_cls is not None
                    _warn_if_kv_cache_is_padded(
                        cast("type[_TpuKVCacheBackend]", backend_cls),
                        attn_block_size,
                        attn_module.num_kv_heads,
                        attn_module.head_size,
                        self.runner.kv_cache_dtype,
                    )
                    impl = attn_module.impl
                    if (
                        isinstance(impl, PallasAttentionBackendImpl)
                        and impl.sharded_draft_dcp is not None
                    ):
                        _reject_dcp_draft_layout(
                            layer_name,
                            hma_enabled=hma_enabled,
                            has_mamba=has_mamba,
                            unified_kv_layout=self.runner._unified_kv_layout,
                        )
                        # A drafter's KV sharded over DCP like the target's
                        # (`enable_sharded_draft_dcp`): block_size-token pages
                        # holding every KV head of the DCP group, sized by
                        # `normalize_kv_cache_specs_for_tpu` like any other
                        # layer. Full attention, as vLLM's sliding-window
                        # manager rejects DCP (the window is applied on read).
                        kv_cache_spec[layer_name] = make_full_attention_entry(
                            block_size=block_size,
                            num_kv_heads=impl.sharded_draft_dcp_kv_heads,
                            head_size=attn_module.head_size,
                            dtype=self.runner.kv_cache_dtype,
                            sliding_window=attn_module.sliding_window,
                        )
                        continue
                    page_tokens = dcp_replicated_page_tokens(
                        attn_module, block_size, self.runner.vllm_config
                    )
                    if page_tokens != block_size:
                        _reject_dcp_draft_layout(
                            layer_name,
                            hma_enabled=hma_enabled,
                            has_mamba=has_mamba,
                            unified_kv_layout=self.runner._unified_kv_layout,
                        )
                        if self.runner._hybrid_uniform_page_size_bytes is not None:
                            raise NotImplementedError(
                                f"Layer {layer_name} keeps its KV whole under DCP; "
                                "that needs no hybrid uniform page layout (the "
                                "attention layers' page sizes differ)."
                            )
                        # Exact page bytes of a block_size * dcp-token page; a
                        # full-attention spec (the sliding window, if any, is
                        # applied by the kernel), as vLLM's sliding-window
                        # manager rejects DCP. Normalization would size the
                        # page for block_size tokens, so it skips the layer.
                        kv_cache_spec[layer_name] = make_full_attention_entry(
                            block_size=block_size,
                            num_kv_heads=attn_module.num_kv_heads,
                            head_size=attn_module.head_size,
                            dtype=self.runner.kv_cache_dtype,
                            page_size_padded=cast(
                                "type[_TpuKVCacheBackend]", backend_cls
                            ).get_kv_cache_page_size_bytes(
                                page_tokens,
                                attn_module.num_kv_heads,
                                attn_module.head_size,
                                self.runner.kv_cache_dtype,
                            ),
                            sliding_window=attn_module.sliding_window,
                        )
                        dcp_replicated_layers.add(layer_name)
                        continue
                    page_size_padded: int | None
                    if subpage_packing:
                        # vLLM unifies the pages by rescaling `block_size`.
                        page_size_padded = None
                    elif self.runner._hybrid_uniform_page_size_bytes is not None:
                        page_size_padded = self.runner._hybrid_uniform_page_size_bytes
                    else:
                        page_size_padded = cast(
                            "type[_TpuKVCacheBackend]", backend_cls
                        ).get_kv_cache_page_size_bytes(
                            attn_block_size,
                            attn_module.num_kv_heads,
                            attn_module.head_size,
                            self.runner.kv_cache_dtype,
                        )
                    if attn_module.sliding_window is not None:
                        kv_cache_spec[layer_name] = make_sliding_window_entry(
                            block_size=attn_block_size,
                            num_kv_heads=attn_module.num_kv_heads,
                            head_size=attn_module.head_size,
                            dtype=self.runner.kv_cache_dtype,
                            page_size_padded=page_size_padded,
                            sliding_window=attn_module.sliding_window,
                        )
                    else:
                        kv_cache_spec[layer_name] = make_full_attention_entry(
                            block_size=attn_block_size,
                            num_kv_heads=attn_module.num_kv_heads,
                            head_size=attn_module.head_size,
                            dtype=self.runner.kv_cache_dtype,
                            page_size_padded=page_size_padded,
                        )
                elif attn_module.attn_type in (
                    AttentionType.ENCODER,
                    AttentionType.ENCODER_ONLY,
                ):
                    # encoder-only attention does not need KV cache.
                    continue
                elif attn_module.attn_type == AttentionType.ENCODER_DECODER:
                    raise NotImplementedError
                else:
                    raise ValueError(f"Unknown attention type: {attn_module.attn_type}")
            # MLAAttention path
            elif isinstance(attn_module, MLAAttention):
                if layer_name in kv_cache_spec:
                    continue
                mla_sliding_window = attn_module.sliding_window
                # nn.Module.__getattr__ makes pyrefly's overlap check fire
                # against MLAAttention; the protocol only tests for dcp_sharded.
                mla_dcp_sharded = (
                    attn_module.dcp_sharded
                    # pyrefly: ignore[unsafe-overlap]
                    if isinstance(attn_module, DcpShardedAttentionLayer)
                    else True
                )
                sparse_page_size = (
                    None
                    if self.runner._hybrid_uniform_page_size_bytes is not None
                    else sparse_mla_page_size_bytes(
                        attn_module, block_size, self.runner.kv_cache_dtype
                    )
                )
                if sparse_page_size is not None:
                    # Published as `customize_spec` would, but from the
                    # (nope, rope) arrays actually allocated.
                    if mla_sliding_window is not None:
                        kv_cache_spec[layer_name] = SlidingWindowMLASpec(
                            block_size=block_size,
                            num_kv_heads=1,
                            head_size=attn_module.head_size,
                            dtype=self.runner.kv_cache_dtype,
                            cache_dtype_str=cache_dtype_str,
                            sliding_window=mla_sliding_window,
                            dcp_sharded=mla_dcp_sharded,
                            page_size_padded=sparse_page_size,
                            num_head_slots=1,
                            state_content_bytes=sparse_page_size // block_size,
                        )
                    else:
                        kv_cache_spec[layer_name] = make_mla_entry(
                            block_size=block_size,
                            num_kv_heads=1,
                            head_size=attn_module.head_size,
                            dtype=self.runner.kv_cache_dtype,
                            cache_dtype_str=cache_dtype_str,
                            dcp_sharded=mla_dcp_sharded,
                            page_size_padded=sparse_page_size,
                            num_head_slots=1,
                            state_content_bytes=sparse_page_size // block_size,
                        )
                    sparse_mla_layers.add(layer_name)
                    continue
                page_size_padded = (
                    self.runner._hybrid_uniform_page_size_bytes
                    if self.runner._hybrid_uniform_page_size_bytes is not None
                    else PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
                        block_size,
                        1,
                        attn_module.head_size,
                        self.runner.kv_cache_dtype,
                    )
                )
                if mla_sliding_window is not None:
                    kv_cache_spec[layer_name] = SlidingWindowMLASpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=attn_module.head_size,
                        dtype=self.runner.kv_cache_dtype,
                        cache_dtype_str=cache_dtype_str,
                        sliding_window=mla_sliding_window,
                        dcp_sharded=mla_dcp_sharded,
                        page_size_padded=page_size_padded,
                    )
                else:
                    kv_cache_spec[layer_name] = make_mla_entry(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=attn_module.head_size,
                        dtype=self.runner.kv_cache_dtype,
                        cache_dtype_str=cache_dtype_str,
                        dcp_sharded=mla_dcp_sharded,
                        page_size_padded=page_size_padded,
                    )
            elif isinstance(attn_module, DeepseekV32IndexerCache):
                # DSA indexer K cache: the module declares its own uint8 spec
                # (head_dim fp8 bytes + 1 e8m0 scale byte per token).
                entry = attn_module.get_kv_cache_spec(self.runner.vllm_config)
                if entry is not None:
                    kv_cache_spec[layer_name] = entry
            elif isinstance(attn_module, TpuOwnedKVCache):
                if has_mamba:
                    # Mamba page padding and the attention budget check count
                    # only vLLM attention pages, and the unified pool would
                    # give this cache the first attention group's geometry.
                    raise NotImplementedError(
                        f"{layer_name}: a TpuOwnedKVCache is not supported in a "
                        "model with Mamba layers"
                    )
                entry = attn_module.get_kv_cache_spec(self.runner.vllm_config)
                if entry is not None:
                    spec = unwrap_layer_spec(entry)
                    kv_cache_spec[layer_name] = entry
                    owned_block_shape = attn_module.kv_cache_shape(1)
                    if owned_block_shape is not None:
                        owned_block_shapes[layer_name] = self._checked_owned_shape(
                            layer_name, spec, tuple(owned_block_shape)
                        )
                    elif _is_deepseek_v32_indexer_spec(spec):
                        # The normalizer would budget this page with the DSA
                        # indexer backend, the allocator with the MLA one.
                        # TODO(#3936): remove this guard once
                        # VllmTPUIndexerCache is a TpuOwnedKVCache that gives
                        # its shape through kv_cache_shape(), so one path
                        # shapes every model-owned cache.
                        raise ValueError(
                            f"{layer_name}: an integer MLAAttentionSpec on a "
                            "TpuOwnedKVCache needs kv_cache_shape(), so its "
                            "budget and its allocation agree"
                        )
            else:
                continue

        for layer_name, attn_module in layers.items():
            if (
                layer_name in kv_cache_spec
                and getattr(attn_module, "is_draft_layer", False) is True
            ):
                kv_cache_spec[layer_name] = mark_entry_as_draft(
                    kv_cache_spec[layer_name]
                )

        # Note: that each shared layer's target actually owns a KV cache (and
        # that the shared layer was not itself allocated one) is enforced later
        # against the concrete KVCacheConfig in
        # `_maybe_add_kv_sharing_layers_to_kv_cache_groups`.

        # Cross-model KV sharing (Gemma-4-style MTP) rides the same path as
        # within-model sharing. The drafter is loaded before `get_kv_cache_spec`
        # runs, so its `Attention` modules are already in the static forward
        # context with `kv_sharing_target_layer_name` set and the loop above has
        # registered them. Verify that rather than re-registering: a draft layer
        # reaching this point unregistered would be allocated its own KV cache
        # and would silently write there instead of into the target's.
        drafter = getattr(self.runner, "drafter", None)
        if (
            self.runner._is_async_drafter
            and getattr(drafter, "draft_model", None) is not None
        ):
            for draft_idx, layer in enumerate(drafter.draft_model.model.layers):
                attn = getattr(getattr(layer, "self_attn", None), "attn", None)
                if attn is None or attn.kv_sharing_target_layer_name is None:
                    continue
                name = f"draft_model.layers.{draft_idx}.self_attn.attn"
                target = attn.kv_sharing_target_layer_name
                if self.runner.shared_kv_cache_layers.get(name) != target:
                    raise RuntimeError(
                        f"Draft layer {name} declares KV sharing with {target} "
                        "but was not registered as a shared layer. It would be "
                        "given its own KV cache and write there instead of the "
                        "target's."
                    )
                if name in kv_cache_spec:
                    raise RuntimeError(
                        f"Draft layer {name} shares KV with {target} but still "
                        "has its own KVCacheSpec."
                    )

        kv_cache_spec = normalize_kv_cache_specs_for_tpu(
            kv_cache_spec,
            self.runner.kv_cache_dtype,
            enable_unified_kv_layout=self.runner._unified_kv_layout,
            exempt_layers=(
                ds_v4_layers
                | ds_v41_layers
                | sparse_mla_layers
                | set(owned_block_shapes)
                | dcp_replicated_layers
            ),
            attention_backend=cast("type[PallasAttentionBackend] | None", backend_cls),
            pin_page_size=not subpage_packing,
        )
        # After normalization: vLLM groups layers by their normalized specs.
        # When HMA is on under layer-outer layouts, MLA + SlidingWindowMLA
        # coexisting with smaller-page DSA indexer K-caches cannot keep mixed
        # page sizes in separate groups, so pad non-DSv4 MLA-family specs up
        # front. When HMA is off, vLLM promotes window specs into one uniform-
        # type group with per-layer pages, so indexer layers keep their native
        # page size. Under block-outermost layouts (e.g. BLNHC), mixed MLA +
        # Indexer pages pack natively without upfront padding.
        non_dsv4_specs = {
            name: unwrap_layer_spec(entry)
            for name, entry in kv_cache_spec.items()
            if name not in ds_v4_layers and name not in ds_v41_layers
        }
        if (
            hma_enabled
            and any(
                isinstance(spec, SlidingWindowMLASpec)
                for spec in non_dsv4_specs.values()
            )
            and not self._is_block_outermost_kv_layout()
        ):
            max_page_bytes = max(
                spec.page_size_bytes for spec in non_dsv4_specs.values()
            )
            kv_cache_spec = {
                name: (
                    replace_layer_spec(
                        entry,
                        dataclasses.replace(spec, page_size_padded=max_page_bytes),
                    )
                    if name not in ds_v4_layers
                    and name not in ds_v41_layers
                    and isinstance(
                        spec := unwrap_layer_spec(entry),
                        (MLAAttentionSpec, SlidingWindowMLASpec),
                    )
                    and spec.page_size_bytes < max_page_bytes
                    else entry
                )
                for name, entry in kv_cache_spec.items()
            }
        self._check_owned_groups(kv_cache_spec, owned_block_shapes)
        if ds_v41_layers:
            kv_cache_spec = self.ds_v41.prepare_kv_cache_specs(
                kv_cache_spec, block_size
            )
        if (
            hma_enabled
            and has_attention
            and not has_mamba
            and not ds_v4_layers
            and not ds_v41_layers
            and not self.runner._unified_kv_layout
            and not subpage_packing
        ):
            assert backend_cls is not None
            kv_cache_spec = self._pad_native_attention_regions(
                kv_cache_spec,
                cast("type[_TpuKVCacheBackend]", backend_cls),
                owned_block_shapes,
                layers=layers,
            )
        return kv_cache_spec

    def _checked_owned_shape(
        self, layer_name: str, spec: KVCacheSpec, shape: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Validate a `TpuOwnedKVCache.kv_cache_shape` against its spec.

        Only MLA-family specs honor an owned shape at allocation, the unified
        pool does not honor it, the leading dimension is the block axis (so
        `kv_cache_shape(1)` starts with 1), and the spec's page must hold
        exactly one block of the shape (vLLM budgets HBM from the page size).
        """
        if len(shape) < 2 or shape[0] != 1:
            raise ValueError(
                f"{layer_name}: kv_cache_shape(1) must be (1, ...) with the "
                f"block axis first, got {shape}"
            )
        if not isinstance(spec, MLAAttentionSpec):
            raise ValueError(
                f"{layer_name}: kv_cache_shape() is supported only with an "
                f"MLAAttentionSpec, got {type(spec).__name__}"
            )
        if self.runner._unified_kv_layout:
            raise ValueError(
                f"{layer_name}: kv_cache_shape() is not supported with the "
                "unified KV block pool"
            )
        shape_bytes = math.prod(shape) * spec.dtype.itemsize
        if shape_bytes != spec.page_size_bytes:
            raise ValueError(
                f"{layer_name}: kv_cache_shape(1) {shape} holds {shape_bytes} "
                f"bytes but its spec's page holds {spec.page_size_bytes}"
            )
        return shape

    @staticmethod
    def _check_owned_groups(
        kv_cache_spec: Mapping[str, KVCacheLayerEntry],
        owned_block_shapes: dict[str, tuple[int, ...]],
    ) -> None:
        """Layers with equal specs share a KV cache group, so any layer whose
        spec equals an owned layer's spec must own the same shape (on every
        path, not only where native regions are padded)."""
        for owner, shape in owned_block_shapes.items():
            for name, spec in kv_cache_spec.items():
                if spec == kv_cache_spec[owner] and (
                    owned_block_shapes.get(name) != shape
                ):
                    raise ValueError(
                        f"{name} has the same KV cache spec as the model-owned "
                        f"cache {owner} (shape {shape}) but owns "
                        f"{owned_block_shapes.get(name)}; layers sharing a group "
                        "must own the same shape"
                    )

    def _is_block_outermost_kv_layout(self) -> bool:
        """Whether the resolved KV cache layout is block-outermost (e.g. BLNHC)."""
        return (
            self.runner.cache_config.get_resolved_kv_cache_layout().is_block_outermost
        )

    def _pad_native_attention_regions(
        self,
        kv_cache_specs: dict[str, KVCacheLayerEntry],
        backend_cls: type[_TpuKVCacheBackend],
        owned_block_shapes: dict[str, tuple[int, ...]] | None = None,
        *,
        layers: Mapping[str, Any] | None = None,
    ) -> dict[str, KVCacheLayerEntry]:
        """`owned_block_shapes`: per-block shapes of model-owned caches
        (`TpuOwnedKVCache.kv_cache_shape`), budgeted as allocated rather than
        through the backend's shape for their spec."""
        owned_block_shapes = owned_block_shapes or {}
        if can_share_attention_cache(
            [unwrap_layer_spec(s) for s in kv_cache_specs.values()], backend_cls
        ):
            return kv_cache_specs
        # Layouts that cannot share a packed pool need separate native arrays;
        # identical geometries can still share an array across
        # groups because each block ID belongs to only one group at a time.
        config = self.runner.vllm_config
        groups = get_kv_cache_groups(config, kv_cache_specs.copy())
        if len(groups) <= 1:
            return kv_cache_specs
        static_forward_context = (
            layers
            if layers is not None
            else config.compilation_config.static_forward_context
        )
        if self._is_block_outermost_kv_layout() and all(
            isinstance(
                unwrap_layer_spec(spec), (MLAAttentionSpec, SlidingWindowMLASpec)
            )
            for spec in kv_cache_specs.values()
        ):
            # Under block-outermost layouts, MLA-family specs can pack mixed
            # page sizes side-by-side without padding only when every distinct
            # native (region_offset, geometry) array across groups fits within
            # the scheduler's per-block row budget (`bytes_per_block`).
            distinct_region_bytes: dict[
                tuple[int, tuple[tuple[tuple[int, ...], torch.dtype], ...]], int
            ] = {}
            max_group_bytes = 0
            block_alignment = 1
            for group in groups:
                named = group_named_specs(group)
                layers_by_spec: dict[KVCacheSpec, list[str]] = {}
                for layer_name in group.layer_names:
                    spec = named[layer_name]
                    layers_by_spec.setdefault(spec, []).append(layer_name)
                byte_offset = 0
                for spec, layer_names in layers_by_spec.items():
                    block_alignment = math.lcm(
                        block_alignment, spec.get_block_stride_alignment()
                    )
                    for index, layer_name in enumerate(layer_names):
                        geom = _layer_native_kv_cache_geometry(
                            layer_name,
                            spec,
                            1,
                            static_forward_context=static_forward_context,
                            backend_cls=backend_cls,
                            vllm_config=config,
                            owned_block_shapes=owned_block_shapes,
                        )
                        assert geom is not None
                        distinct_region_bytes[
                            (byte_offset + index * spec.page_size_bytes, tuple(geom))
                        ] = sum(
                            math.prod(shape) * dtype.itemsize for shape, dtype in geom
                        )
                    byte_offset += len(layer_names) * spec.page_size_bytes
                max_group_bytes = max(max_group_bytes, byte_offset)
            bytes_per_block = (
                (max_group_bytes + block_alignment - 1) // block_alignment
            ) * block_alignment
            if sum(distinct_region_bytes.values()) <= bytes_per_block:
                return kv_cache_specs
        native_pages: dict[tuple[tuple[tuple[int, ...], torch.dtype], ...], int] = {}
        for group in groups:
            leaves = group_leaf_specs(group)
            assert leaves and all(isinstance(leaf, AttentionSpec) for leaf in leaves), (
                "Pure-attention HMA groups must contain only attention specs",
                leaves,
            )
            owned = {
                owned_block_shapes[n]
                for n in group.layer_names
                if n in owned_block_shapes
            }
            if owned and (
                len(owned) > 1
                or any(n not in owned_block_shapes for n in group.layer_names)
            ):
                raise ValueError(
                    "every layer of a KV cache group with a model-owned cache "
                    f"must own the same shape; group {group.layer_names} has "
                    f"owned shapes {sorted(owned)}"
                )
            named = group_named_specs(group)
            for layer_name in group.layer_names:
                leaf = named[layer_name]
                assert isinstance(leaf, AttentionSpec)
                geom = _layer_native_kv_cache_geometry(
                    layer_name,
                    leaf,
                    1,
                    static_forward_context=static_forward_context,
                    backend_cls=backend_cls,
                    vllm_config=config,
                    owned_block_shapes=owned_block_shapes,
                )
                assert geom is not None
                native_pages[tuple(geom)] = sum(
                    math.prod(shape) * dtype.itemsize for shape, dtype in geom
                )
        if len(native_pages) <= 1:
            return kv_cache_specs
        # Each layer position can contain at most one array of each native
        # geometry. Repeated groups with the same geometry add no HBM cost.
        page_bytes = max(
            sum(native_pages.values()),
            max(
                unwrap_layer_spec(spec).page_size_bytes
                for spec in kv_cache_specs.values()
            ),
        )
        logger.info(
            "Pure-attention HMA: budgeting %d native cache geometries per "
            "layer region, %d bytes per block",
            len(native_pages),
            page_bytes,
        )
        return {
            name: replace_layer_spec(
                spec,
                dataclasses.replace(
                    cast(AttentionSpec, unwrap_layer_spec(spec)),
                    page_size_padded=page_bytes,
                ),
            )
            for name, spec in kv_cache_specs.items()
        }

    @staticmethod
    def _validate_shared_kv_cache_layout(
        layer_name: str,
        attn_module: Attention,
        target_layer_name: str,
        target_module: Attention,
        hma_enabled: bool,
    ) -> None:
        # When the hybrid KV cache manager is disabled, all specs are unified to
        # full attention: we store the full KV cache and apply each layer's own
        # window mask on read, so sliding_window doesn't affect storage and need
        # not match between the shared layer and its target. When the hybrid
        # manager is enabled (e.g. a mamba + sliding window + full attn model),
        # sliding-window layers get a smaller, window-sized cache, so a window
        # mismatch would mean the layers genuinely disagree on storage and the
        # share is unsafe -- enforce sliding_window in that case.
        fields = ["attn_type", "num_kv_heads", "head_size"]
        if hma_enabled:
            fields.append("sliding_window")
        mismatches = []
        for field_name in fields:
            if getattr(attn_module, field_name, None) != getattr(
                target_module, field_name, None
            ):
                mismatches.append(field_name)
        if mismatches:
            raise ValueError(
                f"Layer {layer_name} cannot reuse KV cache from "
                f"{target_layer_name}: incompatible "
                f"{', '.join(mismatches)}."
            )

        # With fp8 KV cache the shared layer reads the target's cached K/V and
        # dequantizes with its OWN scales, so mismatched scales/dtype would
        # silently corrupt attention. TPU attention layers use the Pallas impl.
        attn_quant = cast(
            "PallasAttentionBackendImpl", attn_module.impl
        ).kv_cache_quantized_dtype
        target_quant = cast(
            "PallasAttentionBackendImpl", target_module.impl
        ).kv_cache_quantized_dtype
        # Trigger the check if EITHER side is fp8: the asymmetric case (only one
        # side quantized) is just as unsafe -- e.g. the shared layer reads the
        # target's packed fp8 bytes as bf16 -- and must error rather than
        # silently corrupt, so None != "fp8_e4m3" correctly fails below.
        if attn_quant or target_quant:
            attn_kv_layout = (
                attn_module._k_scale_float,
                attn_module._v_scale_float,
                attn_quant,
            )
            target_kv_layout = (
                target_module._k_scale_float,
                target_module._v_scale_float,
                target_quant,
            )
            if attn_kv_layout != target_kv_layout:
                raise ValueError(
                    f"Layer {layer_name} reuses the KV cache of "
                    f"{target_layer_name} but their kv cache dtype or k/v "
                    f"scales differ (shared={attn_kv_layout}, "
                    f"target={target_kv_layout}); the shared layer would "
                    "read/dequantize the target's cached K/V incorrectly. "
                    "Cross-layer KV sharing requires a matching kv cache dtype "
                    "and matching k/v scales."
                )

    def _maybe_add_kv_sharing_layers_to_kv_cache_groups(
        self, kv_cache_config: KVCacheConfig
    ) -> None:
        if not self.runner.shared_kv_cache_layers:
            return
        group_layer_names = {
            layer_name
            for group in kv_cache_config.kv_cache_groups
            for layer_name in group.layer_names
        }
        allocated_layer_names = {
            layer_name
            for kv_cache_tensor in kv_cache_config.kv_cache_tensors
            for layer_name in kv_cache_tensor.layers
        }
        for layer_name, target_layer_name in self.runner.shared_kv_cache_layers.items():
            if target_layer_name not in group_layer_names:
                raise ValueError(
                    f"Layer {layer_name} reuses KV cache from "
                    f"{target_layer_name}, but the target layer is missing "
                    "from KV cache groups."
                )
            if layer_name in group_layer_names or layer_name in allocated_layer_names:
                raise ValueError(
                    f"Shared KV layer {layer_name} must not have an "
                    "independent KV cache allocation."
                )
        runner_only_attn_layers = self.runner.runner_only_attn_layers
        add_kv_sharing_layers_to_kv_cache_groups(
            self.runner.shared_kv_cache_layers,
            kv_cache_config.kv_cache_groups,
            runner_only_attn_layers,
        )

    def _add_shared_kv_cache_aliases(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not self.runner.shared_kv_cache_layers:
            return
        for layer_name in self.runner.shared_kv_cache_layers:
            if layer_name in kv_caches:
                raise ValueError(
                    f"Shared KV layer {layer_name} was allocated its own KV cache."
                )
        # `get_kv_cache_spec` already rejects a target that is itself a shared
        # layer, so the mapping is a flat shared -> owner relation (no chains or
        # cycles) and can be aliased directly.
        for layer_name, target_layer_name in self.runner.shared_kv_cache_layers.items():
            if target_layer_name not in kv_caches:
                raise ValueError(
                    f"Layer {layer_name} reuses KV cache from "
                    f"{target_layer_name}, but the target cache was not "
                    "allocated."
                )
            kv_caches[layer_name] = kv_caches[target_layer_name]

    def _attention_page_sizes(
        self, layers: dict[str, AttentionLayerBase], block_size: int
    ) -> list[int]:
        """Natural TPU page of each attention layer, in layer order.

        A plain `Attention` page takes the dense backend
        (`TpuPlatform._find_dense_attention_backend`); an MLA page takes
        `PallasMLAttentionBackend`, or the sparse MLA arrays it allocates.
        """
        pages: list[int] = []
        backend_cls = cast(
            "type[_TpuKVCacheBackend] | None",
            TpuPlatform._find_dense_attention_backend(self.runner.vllm_config),
        )
        for m in layers.values():
            if isinstance(m, Attention):
                assert backend_cls is not None
                pages.append(
                    backend_cls.get_kv_cache_page_size_bytes(
                        block_size,
                        m.num_kv_heads,
                        m.head_size,
                        self.runner.kv_cache_dtype,
                    )
                )
            elif isinstance(m, MLAAttention):
                pages.append(
                    sparse_mla_page_size_bytes(
                        m, block_size, self.runner.kv_cache_dtype
                    )
                    or PallasMLAttentionBackend.get_kv_cache_page_size_bytes(
                        block_size,
                        1,
                        m.head_size,
                        self.runner.kv_cache_dtype,
                    )
                )
        return pages

    def _update_attention_page_size_padded(
        self, layers: dict[str, AttentionLayerBase], block_size: int
    ) -> None:
        """Pad attention page sizes so vLLM's num_blocks matches what
        the TPU allocates per layer.

        If every attention layer already has the same natural TPU page
        size, there's nothing to compensate for: leave
        `mamba_page_size_padded` as a no-op default.

        If they differ, vLLM's own `unify_kv_cache_spec_page_size` will
        rescale the smaller layer's `block_size` to match but leaves
        its `page_size_padded` at the old, now-too-small
        value, which trips `AttentionSpec.page_size_bytes`'s own
        `page_size_padded >= real_page_size_bytes` assertion. Instead,
        pin every layer's `page_size_padded` to the max natural size
        up front (mirroring the Mamba-hybrid case below), so all
        layers already report equal `page_size_bytes` and
        `unify_kv_cache_spec_page_size` is a no-op.

        MLA layers with full-attention `Attention` layers (an MLA target with
        a plain drafter) are not padded: vLLM puts them in one
        `UniformTypeKVCacheSpecs` group, which takes per-layer pages and is
        not passed to `unify_kv_cache_spec_page_size`.

        NOTE: When sub-page packing is off (i.e. whenever this helper is
        called), specs cannot leave `page_size_padded=None` without
        `customize_spec`, because vLLM's generic `real_page_size_bytes`
        formula has no notion of TPU's packing/alignment rules (e.g. fp8 packs
        4 elements per 32-bit lane, so `num_kv_heads * 2` rounds up to a
        multiple of 4 in `get_kv_cache_shape`). Pinning `page_size_padded` to
        the max packing-aware TPU page keeps all groups on one uniform page
        when `resolve_subpage_packing_block_size` does not apply.
        """
        attn_page_sizes = set(self._attention_page_sizes(layers, block_size))

        if not attn_page_sizes:
            return
        elif len(attn_page_sizes) > 1 and _mla_with_full_attention_only(layers):
            # vLLM puts these specs (one block size) in one
            # `UniformTypeKVCacheSpecs` group whose page is the sum of the
            # layer pages, as for a DSA indexer beside its MLA cache. Each
            # layer keeps its native page; padding them would only waste HBM.
            self.runner._hybrid_uniform_page_size_bytes = None
        elif len(attn_page_sizes) > 1:
            uniform_page_size_bytes = max(attn_page_sizes)
            self.runner._hybrid_uniform_page_size_bytes = uniform_page_size_bytes
            self.runner.cache_config.mamba_page_size_padded = uniform_page_size_bytes
            logger.info(
                "Pure-attention hybrid KV cache: padding every layer "
                "spec to %d bytes (max of native sizes %s). Avoids "
                "vLLM's unify_kv_cache_spec_page_size leaving a stale "
                "page_size_padded behind when layer head_dims differ. "
                "Note: A model mixing sparse and dense MLA layers pads "
                "to the dense size, neutralizing sparse MLA RoPE savings.",
                uniform_page_size_bytes,
                sorted(attn_page_sizes),
            )
        else:
            self.runner.cache_config.mamba_page_size_padded = attn_page_sizes.pop()

    def _update_mamba_page_size_padded(
        self,
        layers: dict[str, AttentionLayerBase],
        block_size: int | None = None,
    ) -> None:
        """Pad attention and mamba page sizes so vLLM's num_blocks matches
        what the TPU allocates per layer.

        vLLM overlays cache groups in the same backing allocation: one
        layer position from every group shares each region's block IDs.
        TPU's non-unified path keeps separate typed arrays for those layers.
        Report a uniform page equal to the sum of their physical pages per
        region (`num_attn_groups * attn_page + sum_b ceil(|b| / group_size) *
        mamba_unpadded_b` across Mamba buckets), so the scheduler's block
        count fits every array within the HBM budget. Attention bytes include
        TPU dtype packing and head/lane padding.

        Args:
            layers: A dictionary mapping layer names to their corresponding
                attention module instances (e.g., `MambaBase`, `Attention`).
            block_size: Finalized attention block size. Defaults to
                `self.runner.vllm_config.cache_config.block_size`.
        """
        attn_modules = [m for m in layers.values() if _is_kv_cache_attention_layer(m)]
        if not attn_modules:
            return

        if block_size is None:
            block_size = self.runner.vllm_config.cache_config.block_size
        assert block_size is not None
        active_attn_layers = {
            name: mod
            for name, mod in layers.items()
            if _is_kv_cache_attention_layer(mod)
        }
        attn_pages = self._attention_page_sizes(active_attn_layers, block_size)
        attn_page_size_bytes = attn_pages[0]

        mamba_modules = [m for m in layers.values() if isinstance(m, MambaBase)]
        if not mamba_modules:
            # Not hybrid; set `mamba_page_size_padded` to the attention
            # page size as a no-op default (vLLM's platform interface sets
            # this too when it detects hybrid). No layer duplication will
            # happen without mamba layers, so no block-ID mismatch to fix.
            self.runner.cache_config.mamba_page_size_padded = attn_page_size_bytes
            return

        # The budget below charges one page per attention group, and counts
        # the groups as one attention family. vLLM keeps MLA and plain specs
        # in separate groups, and the TPU allocates each layer its own page.
        if any(isinstance(m, MLAAttention) for m in attn_modules) and any(
            isinstance(m, Attention) for m in attn_modules
        ):
            raise NotImplementedError(
                "Hybrid (Mamba) KV cache sizing does not support MLA and plain "
                "Attention layers in one model (e.g. an MLA target with a "
                "plain-attention drafter)."
            )
        if len(set(attn_pages)) > 1:
            raise NotImplementedError(
                "Hybrid (Mamba) KV cache sizing needs one attention page size; "
                f"the attention layers have pages {sorted(set(attn_pages))} "
                f"bytes at block size {block_size}."
            )

        # Compute the unpadded mamba page size from an actual mamba module's
        # spec (shapes × dtype-size), ignoring any existing padding.
        first_mamba_entry = mamba_modules[0].get_kv_cache_spec(self.runner.vllm_config)
        assert first_mamba_entry is not None
        first_mamba_spec = unwrap_layer_spec(first_mamba_entry)
        assert isinstance(first_mamba_spec, MambaSpec)
        unpadded_mamba_page_size = first_mamba_spec.real_page_size_bytes

        # Derive vLLM's kv-cache group layout. vLLM splits each type into
        # equal-sized groups of `group_size` layers. Their native placements
        # overlay the same `group_size` regions, so each region backs one
        # layer from every group.
        #
        # Choosing `group_size` trades off padding vs. number of groups:
        #   * group_size = max_count → fewer groups (often 1 per type),
        #     but the smaller side pads its group up to max_count layers
        #     (wastes space if max ≫ min).
        #   * group_size = min_count → no padding, but the larger side
        #     splits into `ceil(max/min)` groups.
        # vLLM's rule: pick max_count only when counts are close enough
        # that the padding is minor (max < 1.5 × min), else min_count.
        #   e.g. 12 sliding-window + 13 full-attn → max (1 group each)
        #   e.g. 10 full-attn      + 30 mamba     → min (1 attn + 3 mamba)
        #
        # This duplicates the heuristic from
        # `vllm/v1/core/kv_cache_planning.py::_get_kv_cache_groups_uniform_page_size`.
        # We can't call it directly because vLLM's grouping needs a fully
        # populated spec dict, while we need the group layout *before* we
        # can finish creating the specs (padding depends on grouping,
        # spec creation depends on padding). Keep in sync if that
        # heuristic ever changes — it has been stable since the hybrid
        # allocator landed.
        num_attn = len(attn_modules)
        num_mamba = len(mamba_modules)
        # Share both the group-sizing rule and layer bucketing with
        # TpuKVCacheConfigBuilder so uniform page padding and compact-mamba
        # sizing match vLLM's planner groups.
        rule = model_features.current().kv_cache_group_size_rule
        bucket_specs: dict[str, KVCacheSpec] = {}
        all_real_specs = True
        for name, mod in layers.items():
            if not (_is_kv_cache_attention_layer(mod) or isinstance(mod, MambaBase)):
                continue
            spec = mod.get_kv_cache_spec(self.runner.vllm_config)
            if not isinstance(spec, KVCacheSpec):
                all_real_specs = False
                break
            if isinstance(spec, MambaSpec):
                spec = dataclasses.replace(spec, page_size_padded=None)
            bucket_specs[name] = spec
        if all_real_specs and bucket_specs:
            buckets = kv_cache_layer_buckets(bucket_specs)
            group_size = kv_cache_group_size([len(b) for b in buckets], rule)
            num_attn_groups = sum(
                (len(b) + group_size - 1) // group_size
                for b in buckets
                if not isinstance(bucket_specs[b[0]], MambaSpec)
            )
            mamba_buckets = [
                b for b in buckets if isinstance(bucket_specs[b[0]], MambaSpec)
            ]
            num_mamba_groups = sum(
                (len(b) + group_size - 1) // group_size for b in mamba_buckets
            )
            mamba_uniform_bytes = sum(
                ((len(b) + group_size - 1) // group_size)
                * cast("MambaSpec", bucket_specs[b[0]]).real_page_size_bytes
                for b in mamba_buckets
            )
            mamba_slot_bytes = sum(
                len(b) * cast("MambaSpec", bucket_specs[b[0]]).real_page_size_bytes
                for b in mamba_buckets
            )
        else:
            group_size = kv_cache_group_size([num_attn, num_mamba], rule)
            num_attn_groups = (num_attn + group_size - 1) // group_size
            num_mamba_groups = (num_mamba + group_size - 1) // group_size
            mamba_uniform_bytes = num_mamba_groups * unpadded_mamba_page_size
            mamba_slot_bytes = num_mamba * unpadded_mamba_page_size

        uniform_page_size_bytes = (
            num_attn_groups * attn_page_size_bytes + mamba_uniform_bytes
        )

        logger.info(
            "Hybrid KV cache: padding every layer spec to %d bytes "
            "(num_attn_groups=%d × attn_page=%d + "
            "num_mamba_groups=%d, mamba_uniform_bytes=%d). This makes vLLM's "
            "num_blocks match per-layer TPU allocation when mamba layers "
            "cannot be truly shared.",
            uniform_page_size_bytes,
            num_attn_groups,
            attn_page_size_bytes,
            num_mamba_groups,
            mamba_uniform_bytes,
        )

        self.runner._hybrid_uniform_page_size_bytes = int(uniform_page_size_bytes)
        self.runner.cache_config.mamba_page_size_padded = int(uniform_page_size_bytes)

        # Prefer the compact-mamba layout: cap each mamba layer at
        # `max_num_reqs + 1` recurrent slots and give the freed HBM to the
        # attention pool. Mamba state is recurrent — one slot per active
        # request — so the uniform layout wastes `num_blocks - max_num_reqs`
        # mamba slots forever. On success this sets `_mamba_num_blocks`; the
        # (larger) attention block count is set after the profile run, by
        # `size_compact_mamba_kv_cache`.
        self._maybe_select_compact_mamba_layout(
            attn_page_size_bytes,
            int(unpadded_mamba_page_size),
            num_attn_groups,
            num_mamba_groups,
            group_size,
            mamba_slot_bytes=int(mamba_slot_bytes),
            num_attn_layers=num_attn,
        )

        # Fallback (compact layout not selected, e.g. a KV connector or
        # CPU-only tests): pin vLLM's num_blocks via the two-step
        # flooring that keeps peak HBM within `gpu_memory_utilization ×
        # total_hbm` at high utilization. See `_maybe_set_num_blocks_override`
        # for the formula and rationale; the short version is that vLLM's
        # single-step `floor(avail / (uniform × group_size))` can land one
        # block higher than the two-step value, and that extra block ×
        # group_size × uniform bytes is enough to push past the budget against
        # imprecision in vLLM's `avail` estimate.
        if self.runner._mamba_num_blocks is None:
            self._maybe_set_num_blocks_override(
                attn_page_size_bytes, int(uniform_page_size_bytes), group_size
            )

    def _select_attention_free_compact_mamba_layout(
        self,
        layers: dict[str, AttentionLayerBase],
    ) -> None:
        """Cap attention-free Mamba layers at `max_num_reqs * stride + 1` slots.

        Without this, vLLM sizes `num_blocks` across all available HBM,
        allocating millions of idle Mamba state tensors even though prefix
        caching is off and each active request needs only one recurrent slot.
        """
        mamba_entries: dict[str, KVCacheLayerEntry] = {}
        unpadded_page_sizes: list[int] = []
        for layer_name, module in layers.items():
            if isinstance(module, MambaBase):
                entry = module.get_kv_cache_spec(self.runner.vllm_config)
                if entry is not None:
                    spec = unwrap_layer_spec(entry)
                    if isinstance(spec, MambaSpec):
                        mamba_entries[layer_name] = entry
                        unpadded_page_sizes.append(int(spec.real_page_size_bytes))
        if not mamba_entries:
            return
        # Pass a copy: `get_kv_cache_groups` mutates the input dict in-place
        # when `disable_hybrid_kv_cache_manager=True`. Route through the
        # platform builder so custom rules (e.g. "gcd") match EngineCore.
        num_mamba_groups = len(
            get_kv_cache_config_builder(self.runner.vllm_config).get_kv_cache_groups(
                self.runner.vllm_config,
                dict(mamba_entries),
            )
        )
        self._maybe_select_compact_mamba_layout(
            attn_page_size_bytes=0,
            unpadded_mamba_page_size_bytes=max(unpadded_page_sizes),
            num_attn_groups=0,
            num_mamba_groups=num_mamba_groups,
            group_size=len(mamba_entries),
            mamba_slot_bytes=sum(unpadded_page_sizes),
        )

    def _available_kv_cache_hbm(self) -> int:
        """KV-cache HBM budget for the block-count override paths.

        Matches `TPUWorker.determine_available_memory()`: the
        `utils.compute_hbm_budget` result (which reserves the
        `gpu_memory_utilization` cap minus
        `TPUModelRunner.post_profile_hbm_reserves` (HBM allocated after
        profile_run, such as the offload H2D staging pool). Sizing overrides
        against this budget keeps them from filling these reserves back up
        with KV blocks and defeating the worker-side subtraction.
        """
        if kv_cache_memory_bytes := self.runner.cache_config.kv_cache_memory_bytes:
            return kv_cache_memory_bytes
        budget = utils.compute_hbm_budget(
            [self.runner.device],
            self.runner.cache_config.resolved_gpu_memory_utilization,
        )
        return utils.min_across_ep_dp(
            self.runner.vllm_config.parallel_config,
            budget.available - sum(self.runner.post_profile_hbm_reserves()),
        )

    def _maybe_select_compact_mamba_layout(
        self,
        attn_page_size_bytes: int,
        unpadded_mamba_page_size_bytes: int,
        num_attn_groups: int,
        num_mamba_groups: int,
        group_size: int,
        *,
        mamba_slot_bytes: int | None = None,
        num_attn_layers: int | None = None,
    ) -> None:
        """Cap mamba layers at `max_num_reqs + 1` recurrent slots so the freed
        HBM grows the attention pool.

        Tradeoff vs. the uniform num_blocks layout
        ------------------------------------------
        Mamba state is recurrent: one slot per *active* request, regardless of
        context length. The uniform layout (set by
        `_maybe_set_num_blocks_override`) gives every layer the same
        `num_blocks`, leaving `num_blocks - max_num_reqs` mamba slots idle
        forever. The compact layout caps mamba at `max_num_reqs + 1` (the `+1`
        is the null/sentinel slot), which is strictly better for any model
        where `num_blocks > max_num_reqs` — i.e. all production hybrid configs
        we run. Cost: the recurrent op (GDN, KDA, Mamba-2, Mamba-3) must index mamba
        state by per-request slot id (`AttentionMetadata.mamba_state_indices`)
        rather than by `block_tables[:, 0]`, since the mamba leading dim is now
        smaller than the attention pool.

        When the attention pool is sized
        --------------------------------
        This runs before the worker's profile run, so the HBM free here still
        includes the profile run's activations, and a count pinned here would
        make the worker skip the profile run. So this only selects the layout
        (failing early if the mamba slots cannot fit: the post-profile budget
        is no larger); `size_compact_mamba_kv_cache` sets the block count after
        the profile run.

        A `num_gpu_blocks_override` already set (`--num-gpu-blocks-override`)
        pins the attention pool to that count on hybrid models: the mamba slots
        stay compact (sized by `--max-num-seqs`), and HBM the pin leaves unused
        stays free, so a deployment can allocate only the KV its traffic needs.
        On attention-free models `--max-num-seqs` sets the compact slot count,
        so `--num-gpu-blocks-override` does not change the allocated Mamba
        slots and still fails early if those slots do not fit in HBM. The
        uniform layout would instead pad every attention block to the mamba
        page.

        Sizing math
        -----------
        Total KV HBM `avail` is shared across the model's physical attention
        layers and Mamba layers. With `N_mamba = max_num_reqs * stride + 1`
        compact slots per Mamba layer, Mamba takes
        `mamba_total = N_mamba * mamba_slot_bytes` (or
        `group_size * num_mamba_groups * N_mamba * unpadded_mamba_page_size_bytes`
        when `mamba_slot_bytes` is omitted), and the remaining HBM buys
            N_attn = floor((avail - mamba_total) / (num_attn_layers × attn_page)).

        We do NOT round to a sharding divisor: our single-process
        TP layout does not shard the mamba/attention block (leading) dim — TP
        sharding is on the head dims via the model — so any positive block
        count is valid.

        Args:
            attn_page_size_bytes: TPU-actual bytes per block per attention
                layer (accounts for dtype packing like fp8).
            unpadded_mamba_page_size_bytes: Fallback bytes per slot per mamba
                layer (`prod(shape) × dtype_size`, no padding) when
                `mamba_slot_bytes` is not provided.
            num_attn_groups: # planner attention groups (used only as fallback
                `group_size * num_attn_groups` when `num_attn_layers` is None).
            num_mamba_groups: # planner mamba groups (used for attention-free
                `num_gpu_blocks_override` and fallback sizing when
                `mamba_slot_bytes` is None).
            group_size: # layers per kv-cache group; the same value passed to
                `_maybe_set_num_blocks_override`.
            mamba_slot_bytes: Exact per-slot bytes summed across all Mamba
                layers on this worker (accounts for per-bucket page sizes).
            num_attn_layers: Real physical attention layer count on this worker.

        On success: sets `_mamba_num_blocks` and, unless the count is pinned,
        keeps the inputs for `size_compact_mamba_kv_cache`. Raises when the KV
        budget cannot hold the mamba slots (for attention-free models, even
        when the count is pinned); the remaining precondition-fail paths leave
        both unset so the caller falls back to uniform sizing.
        """
        if self.runner._uniform_mamba_layout:
            logger.info("Compact mamba sizing skipped.")
            return
        # Only the user's --num-gpu-blocks-override can be set this early:
        # every caller of get_kv_cache_spec (the engine, the drafter's
        # load_model) runs before determine_available_memory, where
        # size_compact_mamba_kv_cache sets it. A later call would read that
        # count as a pin and check it against a budget the KV cache already
        # fills.
        pinned_blocks = self.runner.cache_config.num_gpu_blocks_override
        if group_size <= 0:
            return

        avail = self._available_kv_cache_hbm()
        if avail <= 0 and pinned_blocks is None:
            return

        # +1 reserves slot 0 as the null/sentinel block (never handed to a
        # request); padded tail positions in `mamba_state_indices` also point
        # here, so their writes can never corrupt an active request's state.
        # With speculative decoding each request owns a *group* of
        # `num_spec + 1` consecutive slots so the GDN kernel can checkpoint
        # the state after every speculative window position (see
        # `_init_mamba_slot_pool` for the rollback scheme).
        sizing = _CompactMambaSizing(
            attn_page_size_bytes=attn_page_size_bytes,
            unpadded_mamba_page_size_bytes=unpadded_mamba_page_size_bytes,
            num_attn_groups=num_attn_groups,
            num_mamba_groups=num_mamba_groups,
            group_size=group_size,
            mamba_num_blocks=(
                self.runner.max_num_reqs * self.runner._mamba_slot_stride + 1
            ),
            mamba_slot_bytes=mamba_slot_bytes,
            num_attn_layers=num_attn_layers,
        )
        if pinned_blocks is not None:
            # The worker skips its profile run for a pinned count, and there
            # is nothing to size after it.
            if sizing.is_attention_free:
                self._validate_attention_free_compact_mamba_fit(sizing, avail)
            else:
                budget_blocks = max(sizing.attn_blocks_that_fit(avail), 0)
                if pinned_blocks > budget_blocks:
                    logger.warning(
                        "[kv-sizing] num_gpu_blocks_override=%d attention blocks "
                        "exceed the %d the measured KV budget holds next to %d "
                        "compact mamba slots; the allocation may not fit in HBM.",
                        pinned_blocks,
                        budget_blocks,
                        sizing.mamba_num_blocks,
                    )
            self.runner._mamba_num_blocks = sizing.mamba_num_blocks
            self._log_compact_mamba_split(
                int(pinned_blocks), sizing, avail, pinned=True
            )
            return
        # Raises now, before the profile run, if the mamba slots cannot fit.
        if sizing.is_attention_free:
            self._validate_attention_free_compact_mamba_fit(sizing, avail)
        else:
            self._compact_mamba_attn_num_blocks(sizing, avail)
        self.runner._mamba_num_blocks = sizing.mamba_num_blocks
        self._compact_mamba_sizing = sizing

    def size_compact_mamba_kv_cache(self, avail: int) -> None:
        """Set `cache_config.num_gpu_blocks_override` to the compact-mamba
        block count that fits in `avail`.

        `TPUWorker.determine_available_memory` calls this with the KV budget
        it hands vLLM: measured after its profile run, or
        `kv_cache_memory_bytes`, which skips the profile run. The executors
        then copy the count to the engine. A no-op unless get_kv_cache_spec
        selected the compact layout.
        """
        sizing = self._compact_mamba_sizing
        if sizing is None:
            return
        if sizing.is_attention_free:
            self._validate_attention_free_compact_mamba_fit(sizing, avail)
            # Each request needs `stride` blocks per Mamba KV cache group when
            # vLLM's stock MambaManager allocates them, plus 1 null/sentinel block.
            num_blocks = sizing.num_mamba_groups * (sizing.mamba_num_blocks - 1) + 1
        else:
            num_blocks = self._compact_mamba_attn_num_blocks(sizing, avail)
        self.runner.cache_config.num_gpu_blocks_override = num_blocks
        self._log_compact_mamba_split(num_blocks, sizing, avail)

    @staticmethod
    def _validate_attention_free_compact_mamba_fit(
        sizing: _CompactMambaSizing, avail: int
    ) -> None:
        """Verify compact Mamba slots for an attention-free model fit in `avail`."""
        mamba_total = sizing.mamba_total_bytes
        per_slot_bytes = (
            sizing.mamba_slot_bytes
            if sizing.mamba_slot_bytes is not None
            else sizing.group_size
            * sizing.num_mamba_groups
            * sizing.unpadded_mamba_page_size_bytes
        )
        if avail < mamba_total:
            raise ValueError(
                f"Compact-mamba KV sizing does not fit: mamba slots need "
                f"{mamba_total} B across {sizing.group_size} layers "
                f"(mamba_num_blocks={sizing.mamba_num_blocks} x "
                f"per_slot_total={per_slot_bytes} B), "
                f"but the KV budget is {avail} B. {_COMPACT_MAMBA_FIT_HINT}"
            )

    @staticmethod
    def _log_compact_mamba_split(
        attn_num_blocks: int,
        sizing: _CompactMambaSizing,
        avail: int,
        pinned: bool = False,
    ) -> None:
        # Physical attention and Mamba HBM totals on this worker.
        attn_bytes = (
            sizing.effective_num_attn_layers
            * attn_num_blocks
            * sizing.attn_page_size_bytes
        )
        mamba_bytes = sizing.mamba_total_bytes
        if sizing.is_attention_free:
            logger.info(
                "Compact-mamba KV cache (attention-free): "
                "num_gpu_blocks_override=%d, _mamba_num_blocks=%d. "
                "HBM: mamba=%.2f GiB / avail=%.2f GiB.%s",
                attn_num_blocks,
                sizing.mamba_num_blocks,
                mamba_bytes / (2**30),
                avail / (2**30),
                " Blocks pinned by num_gpu_blocks_override." if pinned else "",
            )
            return
        logger.info(
            "Compact-mamba KV cache: num_gpu_blocks_override=%d (attn), "
            "_mamba_num_blocks=%d. HBM split: attn=%.2f GiB; "
            "mamba=%.2f GiB; total=%.2f GiB / avail=%.2f GiB.%s",
            attn_num_blocks,
            sizing.mamba_num_blocks,
            attn_bytes / (2**30),
            mamba_bytes / (2**30),
            (attn_bytes + mamba_bytes) / (2**30),
            avail / (2**30),
            " Attention blocks pinned by num_gpu_blocks_override." if pinned else "",
        )

    @staticmethod
    def _compact_mamba_attn_num_blocks(sizing: _CompactMambaSizing, avail: int) -> int:
        """Attention blocks per layer that fit in `avail` next to the compact
        mamba slots. Raises when none do."""
        mamba_total = sizing.mamba_total_bytes
        # Falling back to the uniform layout here would pad every block to the
        # mamba page and silently shrink the pool by ~50x, which surfaces as a
        # throughput collapse rather than a misconfiguration. Fail loudly.
        if avail <= mamba_total:
            raise ValueError(
                f"Compact-mamba KV sizing does not fit: mamba slots alone need "
                f"{mamba_total} B (mamba_num_blocks={sizing.mamba_num_blocks}), "
                f"but the KV budget is {avail} B. {_COMPACT_MAMBA_FIT_HINT}"
            )

        attn_num_blocks = sizing.attn_blocks_that_fit(avail)
        if attn_num_blocks <= 0:
            raise ValueError(
                f"Compact-mamba KV sizing does not fit: no attention blocks "
                f"remain (avail={avail} B, mamba_total={mamba_total} B). "
                f"{_COMPACT_MAMBA_FIT_HINT}"
            )
        return int(attn_num_blocks)

    def _maybe_set_num_blocks_override(
        self, attn_page_size_bytes: int, uniform_page_size_bytes: int, group_size: int
    ) -> None:
        """Pin `cache_config.num_gpu_blocks_override` to the two-step
        flooring value that keeps peak HBM within the user-set
        `gpu_memory_utilization` budget at high utilization.

        Formula:
          `num_blocks_attn = floor(avail / (attn_page × group_size))`
          `num_blocks_tpu  = floor(attn_page × num_blocks_attn / uniform)`

        The two-step flooring can land 1 block lower than vLLM's
        single-step `floor(avail / (uniform × group_size))`. Since
        `uniform > attn_page`, that 1-block gap costs `group_size × uniform`
        bytes of HBM, which — against the imprecision in vLLM's `avail`
        estimate — is enough to tip high-utilization configurations into
        OOM. Pinning to `num_blocks_tpu` preserves the headroom the
        single-step formula silently removes.

        `avail` comes from `_available_kv_cache_hbm`, so the block count
        pinned here matches the KV-cache budget
        `TPUWorker.determine_available_memory()` hands vLLM.

        Skipped only if the user has explicitly set `num_gpu_blocks_override`.

        Args:
            attn_page_size_bytes: TPU-actual bytes per block for one
                attention layer, from `get_attention_page_size_bytes`
                (accounts for dtype packing like fp8).
            uniform_page_size_bytes: bytes per block for one overlaid layer region
                shared across `num_attn_groups + num_mamba_groups` layers
                (the `_hybrid_uniform_page_size_bytes` value set above).
            group_size: number of layers per vLLM kv-cache group, used by
                vLLM to compute `num_blocks` from the attention tensor size.

        Returns:
            None. Side effect: sets `cache_config.num_gpu_blocks_override`
            if all preconditions hold; otherwise leaves it unset.
        """
        cache_config = self.runner.cache_config
        if cache_config.num_gpu_blocks_override is not None:
            return

        avail = self._available_kv_cache_hbm()
        if avail <= 0:
            return

        naive_vllm_num_blocks = avail // (attn_page_size_bytes * group_size)
        if naive_vllm_num_blocks <= 0:
            return
        naive_tensor_size = attn_page_size_bytes * naive_vllm_num_blocks
        num_blocks_tpu = naive_tensor_size // uniform_page_size_bytes
        if num_blocks_tpu <= 0:
            return

        cache_config.num_gpu_blocks_override = int(num_blocks_tpu)
        logger.info(
            "Hybrid KV cache: setting num_gpu_blocks_override=%d to align "
            "the scheduler's block pool with per-layer TPU allocation "
            "(avail=%d, naive_vllm_num_blocks=%d).",
            num_blocks_tpu,
            avail,
            naive_vllm_num_blocks,
        )

    def get_kv_prewarm_shapes(self) -> list[int]:
        if not has_kv_transfer_group():
            return []
        kv_connector = get_kv_transfer_group()
        cw = getattr(kv_connector, "connector_worker", None)
        if (
            cw is None
            or not hasattr(cw, "spec")
            or not hasattr(cw.spec, "prewarm_shapes")
        ):
            return []
        return cw.spec.prewarm_shapes

    def prewarm_kv_offload_shape(self, p: int) -> None:
        if not has_kv_transfer_group():
            return
        kv_connector = get_kv_transfer_group()
        cw = getattr(kv_connector, "connector_worker", None)
        if cw is not None and hasattr(cw, "spec") and hasattr(cw.spec, "prewarm_shape"):
            cw.spec.prewarm_shape(p)

    def _initialize_unified_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self.runner.attn_groups = []
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            layer_names = list(group.layer_names)
            builder_spec = group_spec_for_builder(group)
            backend = self.runner._resolve_tpu_group_backend(layer_names, builder_spec)
            if isinstance(builder_spec, AttentionSpec) and self.runner.use_spmd:
                num_kv_heads = builder_spec.num_kv_heads
                parallel_config = self.runner.parallel_config
                tp_size = parallel_config.tensor_parallel_size
                assert num_kv_heads % tp_size == 0, (
                    f"num_kv_heads {num_kv_heads} must be divisible by "
                    f"tp_size {tp_size} under SPMD mode"
                )
            self.runner.attn_groups.append(
                [
                    AttentionGroup(
                        backend=backend,
                        layer_names=layer_names,
                        kv_cache_spec=builder_spec,
                        kv_cache_group_id=gid,
                        metadata_builders=[],
                    )
                ]
            )

        # The HND batched-RPA backend distinguishes its generic 128-token page
        # from the wider page sizes supported by PCP streaming via the active
        # vLLM config. Cache initialization normally runs outside that context.
        with set_current_vllm_config(self.runner.vllm_config):
            kernel_block_sizes = prepare_kernel_block_sizes(
                kv_cache_config, self.runner.attn_groups
            )
        kernel_block_size_by_gid = build_kernel_block_size_by_group_id(
            kv_cache_config=kv_cache_config,
            kernel_block_sizes=kernel_block_sizes,
        )
        self.runner.may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)

        for group_list in self.runner.attn_groups:
            for group in group_list:
                kv_cache_spec = group.kv_cache_spec
                kernel_block_size = kernel_block_size_by_gid.get(
                    group.kv_cache_group_id
                )
                if (
                    isinstance(kv_cache_spec, AttentionSpec)
                    and kernel_block_size is not None
                ):
                    kv_cache_spec = kv_cache_spec.copy_with_new_block_size(
                        kernel_block_size
                    )
                    kv_cache_group = kv_cache_config.kv_cache_groups[
                        group.kv_cache_group_id
                    ]
                    if is_full_attention_entry(
                        group_representative_entry(kv_cache_group)
                    ):
                        # The schedule check sizes the batched kernel's
                        # table from this group's page size and block
                        # table width.
                        self.runner._attention_kernel_block_size = kernel_block_size
                        self.runner._attention_kv_cache_group_id = (
                            group.kv_cache_group_id
                        )
                builder = AttentionMetadataBuilder(
                    kv_cache_spec,
                    group.layer_names,
                    self.runner.vllm_config,
                    self.runner.device,
                    runner=self.runner,
                    kv_cache_group_id=group.kv_cache_group_id,
                )
                group.metadata_builders.append(builder)

        for group_id in range(len(kv_cache_config.kv_cache_groups)):
            assert (
                self.runner.block_table_cpu.dtype
                == self.runner.input_batch.block_table[group_id].get_cpu_tensor().dtype
            )

        block_major = unified_block_major_enabled(self.runner.vllm_config)
        if block_major:
            self._check_block_major_pool_supported()
        materialized = materialize_kv_cache_tensors(
            kv_cache_config=kv_cache_config,
            attn_groups=self.runner.attn_groups,
            kernel_block_sizes=kernel_block_sizes,
            device=self.runner.device,
            cache_dtype=self.runner.kv_cache_dtype,
            block_major=block_major,
        )
        kv_caches = materialized.kv_caches
        self.runner.kv_cache_raw_tensors = materialized.raw_tensors
        self.runner.bm_pool_layout = materialized.bm_pool_layout
        if materialized.bm_pool_layout is not None:
            logger.info(
                "Block-major unified pool: %d regions x %d kernel blocks per "
                "scheduler block, pool %s %s",
                materialized.bm_pool_layout.num_pools,
                materialized.bm_pool_layout.split,
                tuple(materialized.raw_tensors[0].shape),
                materialized.raw_tensors[0].dtype,
            )
        if self.runner._unified_kv_layout:
            self.runner._build_mamba_copy_plan(
                kv_cache_config, materialized.layer_to_raw, materialized.bm_pool_layout
            )

        for layer_name, target_layer_name in self.runner.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        if self.runner._unified_kv_layout:
            # Flush the pool zero-fill before any compiled execution. PJRT
            # only donates quiescent buffers: a pending write at enqueue time
            # makes every donated pool parameter fall back to a fresh
            # pool-sized output copy (a 2x-pool transient that OOMs at high
            # gpu_memory_utilization).
            if self.runner.kv_cache_raw_tensors:
                synchronize_tensors(self.runner.kv_cache_raw_tensors)
            # Same rule for the seed-copy program: compile it while the pools
            # are quiescent, before any dummy forward leaves writes pending.
            self.runner._precompile_mamba_state_seed_copies()

        logger.info(
            "%s",
            format_kv_cache_layout_summary(
                kv_cache_config=kv_cache_config,
                kv_caches=kv_caches,
                raw_tensors=self.runner.kv_cache_raw_tensors,
                attn_groups=self.runner.attn_groups,
            ),
        )

        self.runner.kv_caches = []
        utils.tpu_bind_kv_cache(
            kv_caches,
            self.runner.vllm_config.compilation_config.static_forward_context,
            self.runner.kv_caches,
        )
        if materialized.bm_pool_layout is not None:
            self._bind_block_major_pool_layers(materialized.bm_pool_layout)
        if model_features.current().batched_rpa_kv_page_runs:
            bind_kv_page_runs(
                self.runner, kv_cache_config, kernel_block_size_by_gid, materialized
            )

        self._stash_pending_kv_caches(cast("dict[str, LayerKVCache]", kv_caches))

        # For hybrid models with spec decoding on the unified pool, keep a
        # per-block device buffer of mamba read offsets (num_accepted - 1
        # from each request's last verify step), indexed by manager block
        # id. The GDN kernel reads a request's initial state from checkpoint
        # `offset` of its state block, which is how rejected draft tokens
        # are rolled back (by selecting the checkpoint of the last accepted
        # token, never by copying state). The offsets follow the state
        # block through the align-mode seed copies (see
        # `_collect_mamba_state_seed_copies`).
        if (
            self.runner._unified_kv_layout
            and kv_cache_config.has_mamba_layers
            and self.runner.speculative_config is not None
        ):
            self.runner.mamba_slot_read_offsets = torch.zeros(
                kv_cache_config.num_blocks, dtype=torch.int32
            ).to(self.runner.device)

        if not self.runner.enforce_eager:
            self.runner._precompile_substitute_placeholder_token()

    def _check_block_major_pool_supported(self) -> None:
        """Refuses execution features the block-major unified pool cannot index.

        Runs before buffer allocation.
        """
        runner = self.runner
        unsupported = None
        if runner.speculative_config is not None:
            # Pooled GDN speculative verification indexes `slot_read_offsets`
            # directly by region-local state ID rather than remapped row IDs.
            unsupported = "speculative decoding"
        elif runner.parallel_config.decode_context_parallel_size > 1:
            unsupported = "decode context parallelism"
        elif runner.parallel_config.pipeline_parallel_size > 1:
            unsupported = "pipeline parallelism"
        elif runner.use_spmd:
            unsupported = "SPMD"
        if unsupported is not None:
            raise NotImplementedError(
                f"VLLM_TPU_BLOCK_MAJOR_KV=1: {unsupported} is not supported "
                "on the block-major unified pool"
            )

    def _bind_block_major_pool_layers(self, layout: BlockMajorPoolLayout) -> None:
        """Binds each unified-pool layer to its region index within the merged pool.

        Full-attention layers (through their Pallas impl) and GDN layers
        (`GatedDeltaNetAttention`) that subclass `BlockMajorPoolBindable` (the
        shared GDN op, and copies of the GDN op that live in a model
        directory) remap their block IDs before
        invoking the underlying kernels; any other layer type lacks
        region-offset remapping and is rejected to prevent cross-region
        aliasing.
        """
        from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

        pool_index = dict(layout.pool_index_by_layer)
        for name, target in self.runner.shared_kv_cache_layers.items():
            pool_index[name] = pool_index[target]
        layers = get_layers_from_vllm_config(
            self.runner.vllm_config, AttentionLayerBase
        )
        for name, index in pool_index.items():
            layer = layers[name]
            # A GDN layer that remaps its own block IDs (the shared GDN op, or
            # a model directory's copy of it) opts in by subclassing
            # BlockMajorPoolBindable and binds itself. It must still be a
            # GatedDeltaNetAttention, so the non-unified and export paths that
            # key on the GDN type keep working.
            if isinstance(layer, BlockMajorPoolBindable):
                if not isinstance(layer, GatedDeltaNetAttention):
                    raise TypeError(
                        f"{type(layer).__name__} ({name}) subclasses "
                        "BlockMajorPoolBindable but is not a GatedDeltaNetAttention"
                    )
                layer.set_block_major_pool(index, layout)
            # A Mamba layer has no `impl`: only BlockMajorPoolBindable binds it.
            elif not isinstance(layer, MambaBase) and isinstance(
                layer.impl, PallasAttentionBackendImpl
            ):
                layer.impl.set_block_major_pool(index, layout)
            else:
                raise NotImplementedError(
                    "VLLM_TPU_BLOCK_MAJOR_KV=1: layer "
                    f"{name} ({type(layer).__name__}) cannot address "
                    "the block-major unified pool"
                )

    def _check_adapter_runner_state(self) -> None:
        """Fail at init if a model adapter skipped runner state the step reads.

        The adapter may store its own (e.g. deep-copied) config, so this only
        checks that one is set, not that it is the scheduler's object.
        """
        runner = self.runner
        missing = [
            name
            for name, ok in (
                ("kv_cache_config", runner.kv_cache_config is not None),
                ("attn_groups", bool(runner.attn_groups)),
                ("kv_caches", bool(runner.kv_caches)),
            )
            if not ok
        ]
        if missing:
            raise RuntimeError(
                f"model adapter initialize_kv_cache did not set runner.{missing}"
            )

    def _stash_pending_kv_caches(
        self, kv_caches: dict[str, LayerKVCache] | None
    ) -> None:
        """Stash live caches so TPUWorker can register them after warmup."""
        if not has_kv_transfer_group():
            self._pending_kv_caches = None
            return
        if kv_caches is None:
            raise NotImplementedError(
                "The model cache must expose its live named buffers for KV transfer"
            )
        self._pending_kv_caches = kv_caches

    def _register_kv_connector(self, kv_caches: dict[str, LayerKVCache]) -> bool:
        """Register the live caches with the KV connector, if there is one.

        TPUConnector reads runner.kv_caches lazily and doesn't need
        set_host_xfer_buffer_ops; only connectors that expose it get it.
        Returns True if connector registration ran, False otherwise.
        """
        if not has_kv_transfer_group():
            return False
        kv_connector = get_kv_transfer_group()
        kv_connector.register_kv_caches(kv_caches)
        # TPURaidenConnector takes the named caches from register_kv_caches
        # and admits its Raiden pools in register_runner; it has no
        # set_host_xfer_buffer_ops, so only call that on connectors that
        # expose it.
        if hasattr(kv_connector, "set_host_xfer_buffer_ops"):
            kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)
        if hasattr(kv_connector, "register_runner"):
            kv_connector.register_runner(self.runner)
        return True

    def _set_empty_slot_mappings(self, kv_cache_config: KVCacheConfig) -> None:
        """Dummy slot mapping, not used anywhere in the TPU code flow. But
        needed for upstream `_build_attention_metadata` call."""
        self.runner.empty_slot_mappings = {
            gid: torch.empty(0, device=self.runner.device)
            for gid in range(len(kv_cache_config.kv_cache_groups))
        }

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on `kv_cache_config`.
        Args:
            kv_cache_config: Configuration for the KV cache, including the KV
            cache size of each layer
        """
        if (
            model_features.current().batched_rpa_kv_page_runs
            and self.model_adapter is not None
        ):
            raise NotImplementedError(
                "batched_rpa_kv_page_runs needs the unified KV pool of the "
                "KV cache manager, which expands each manager block into "
                "consecutive kernel pages; this model's adapter owns its KV cache"
            )
        if self.model_adapter is not None:
            # The manager keeps the bookkeeping that needs only the config and
            # the runner paddings; the adapter owns the cache itself.
            self._set_empty_slot_mappings(kv_cache_config)
            caches = self.model_adapter.initialize_kv_cache(kv_cache_config)
            self._check_adapter_runner_state()
            self._stash_pending_kv_caches(caches)
            if not self.runner.enforce_eager:
                self.runner._precompile_substitute_placeholder_token()
            return
        assert kv_cache_config.num_blocks is not None, (
            "KVCacheConfig.num_blocks must be resolved by the scheduler"
        )
        kv_cache_config = copy.deepcopy(kv_cache_config)
        # Mirror GPUModelRunner.initialize_kv_cache: needed by inherited
        # _update_states -> _may_reorder_batch which reads kv_cache_config.
        self.runner.kv_cache_config = kv_cache_config
        self._maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)

        self._set_empty_slot_mappings(kv_cache_config)
        if self.runner._unified_kv_layout:
            # The unified pool stores GDN/KDA state in the scheduler's blocks.
            check_runner_slot_groups(kv_cache_config, runner_owns_slots=False)
            self._initialize_unified_kv_cache(kv_cache_config)
            return
        backend_cls = cast(
            "type[_TpuKVCacheBackend] | None",
            TpuPlatform._find_dense_attention_backend(self.runner.vllm_config),
        )

        for group in kv_cache_config.kv_cache_groups:
            spec = group_representative_spec(group)
            if isinstance(spec, MambaSpec):
                # We can safely ignore block size for Mamba layers since they only use a
                # single cache state per sequence.
                continue
            if (
                not isinstance(spec, AttentionSpec)
                and len(kv_cache_config.kv_cache_groups) > 1
            ):
                raise NotImplementedError(
                    "Only AttentionSpec and MambaSpec are supported in "
                    "KV cache groups > 1."
                )

        group_block_sizes = [
            group_block_size(group) for group in kv_cache_config.kv_cache_groups
        ]
        subpage_kbs = self.runner._subpage_kernel_block_size
        subpage_packed = subpage_kbs is not None and len(set(group_block_sizes)) > 1
        if subpage_packed:
            assert subpage_kbs is not None
            assert subpage_kbs == min(group_block_sizes)
            kernel_block_sizes = [subpage_kbs] * len(group_block_sizes)
        else:
            kernel_block_sizes = group_block_sizes

        attn_subpage_layout: dict[str, tuple[int, int]] = {}
        for group, kbs in zip(kv_cache_config.kv_cache_groups, kernel_block_sizes):
            if isinstance(group_representative_spec(group), AttentionSpec):
                split = group_block_size(group) // kbs
                for layer_name in group.layer_names:
                    if layer_name not in self.runner.shared_kv_cache_layers:
                        attn_subpage_layout[layer_name] = (kbs, split)
        for layer_name, target_name in self.runner.shared_kv_cache_layers.items():
            if target_name in attn_subpage_layout:
                attn_subpage_layout[layer_name] = attn_subpage_layout[target_name]

        self.runner.may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)

        # Populate self.attn_groups directly with a single shared TPU builder
        # per group; bypasses parent's initialize_attn_backend (per-backend
        # get_builder_cls dispatch, cudagraph-mode resolution, cp compat
        # checks) — all GPU-relevant and unused on TPU.
        self.runner.attn_groups = []
        if subpage_packed:
            # The widest attention block table is the one the kernel reads.
            widest_gid = max(
                (
                    gid
                    for gid, group in enumerate(kv_cache_config.kv_cache_groups)
                    if isinstance(group_representative_spec(group), AttentionSpec)
                ),
                key=lambda gid: (
                    self.runner.input_batch.block_table[gid].max_num_blocks_per_req
                ),
            )
            self.runner._attention_kernel_block_size = kernel_block_sizes[widest_gid]
            self.runner._attention_kv_cache_group_id = widest_gid
        for gid, group in enumerate(kv_cache_config.kv_cache_groups):
            builder_spec = group_spec_for_builder(group)
            builder = AttentionMetadataBuilder(
                builder_spec,
                group.layer_names,
                self.runner.vllm_config,
                self.runner.device,
                runner=self.runner,
                kv_cache_group_id=gid,
            )
            self.runner.attn_groups.append(
                [
                    AttentionGroup(
                        backend=None,
                        layer_names=list(group.layer_names),
                        kv_cache_spec=builder_spec,
                        kv_cache_group_id=gid,
                        metadata_builders=[builder],
                    )
                ]
            )

        # Verify dtype compatibility between block_table_cpu and every
        # per-group block table that downstream code may index.
        for group_id in range(len(kv_cache_config.kv_cache_groups)):
            assert (
                self.runner.block_table_cpu.dtype
                == self.runner.input_batch.block_table[group_id].get_cpu_tensor().dtype
            )

        layer_name_to_spec: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.kv_cache_groups:
            named_specs = group_named_specs(group)
            for layer_name in group.layer_names:
                if layer_name in self.runner.shared_kv_cache_layers:
                    continue
                layer_name_to_spec[layer_name] = named_specs[layer_name]

        kv_caches: dict[str, torch.Tensor] = {}
        # Actual leading-dim block count used for mamba state arrays, captured
        # at allocation time so the slot pool below is sized to exactly what
        # was allocated (compact `_mamba_num_blocks`, or uniform `num_blocks`).
        allocated_mamba_num_blocks: int | None = None

        forward_context = (
            self.runner.vllm_config.compilation_config.static_forward_context
        )
        _is_ds_v41 = any(
            is_cache_for_ds_v41(module) for module in forward_context.values()
        )
        # DSv4's packed layout and cache overlays are handled entirely in
        # `_initialize_ds_v4_kv_cache`, so the loop below stays DSv4-free.
        # TODO: replace per-model flags (`_unified_kv_layout`,
        # `_is_ds_v4`) with per-layout allocation dispatch around a shared tail.
        _is_ds_v4 = not _is_ds_v41 and any(
            is_cache_for_ds_v4(module) for module in forward_context.values()
        )
        if hasattr(self.runner, "_kv_block_zeroer"):
            del self.runner._kv_block_zeroer

        # ---- Block-major KV Cache Initialization (VLLM_TPU_BLOCK_MAJOR_KV) ----
        # Bundles all attention layer fragments into a single contiguous array in HBM:
        #   [num_blocks, num_layers, page_size, K2/p, p, head_dim]
        #
        # Because num_blocks is the outermost dimension, all layer fragments for a
        # logical block are contiguous in memory. This collapses save, load, and
        # transfer operations from F independent DMAs into a single hardware DMA.
        #
        # During forward execution, attention layers route through the bundled RPA
        # kernel via VllmModelWrapperContext. Bound per-layer strided views share
        # storage with the bundle, enabling deduplication during connector registration.
        #
        # Fail closed on unsupported model topologies to prevent
        # cross-layout cache corruption.
        self.runner._kv_cache_bundle = None
        self.runner._kv_cache_bundle_layer_index = {}
        bundle_view_by_name: dict[str, torch.Tensor] = {}
        use_block_major = bool(envs.VLLM_TPU_BLOCK_MAJOR_KV)
        if use_block_major:
            unsupported = None
            if self.runner.use_spmd:
                unsupported = "SPMD"
            elif kv_cache_config.has_mamba_layers:
                unsupported = "hybrid attention+mamba models"
            elif _is_ds_v41:
                unsupported = "the DSv4.1 word-pool KV layout"
            elif _is_ds_v4:
                unsupported = "the DSv4 packed KV layout"
            elif self.runner.parallel_config.prefill_context_parallel_size > 1:
                unsupported = "prefill context parallelism"
            elif self.runner.parallel_config.pipeline_parallel_size > 1:
                # Per-stage bundles require per-stage offload namespace isolation.
                unsupported = "pipeline parallelism"
            elif self.runner.speculative_config is not None:
                # Speculative decode propose paths execute outside the
                # bundle wrapper context.
                unsupported = "speculative decoding"
            elif self.runner.model_config.get_head_size() == 64:
                # Bundled RPA kernel is not supported for head_size=64 architectures.
                unsupported = "head_size=64 models (no bundled hd64 kernel)"
            if unsupported is not None:
                raise NotImplementedError(
                    f"VLLM_TPU_BLOCK_MAJOR_KV=1: {unsupported} is not "
                    "supported by the block-major KV bundle"
                )
            attn_specs = [
                s for s in layer_name_to_spec.values() if isinstance(s, AttentionSpec)
            ]
            attn_keys = {
                (s.block_size, s.num_kv_heads, s.head_size, s.dtype) for s in attn_specs
            }
            if len(attn_keys) != 1:
                raise NotImplementedError(
                    "VLLM_TPU_BLOCK_MAJOR_KV=1: heterogeneous attention "
                    f"specs {attn_keys} cannot share one bundle"
                )
            for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
                layer_names = kv_cache_tensor.layers
                if not all(
                    isinstance(layer_name_to_spec[n], AttentionSpec)
                    for n in layer_names
                ):
                    raise NotImplementedError(
                        "VLLM_TPU_BLOCK_MAJOR_KV=1: kv_cache_tensor "
                        f"containing non-attention layers {layer_names}"
                    )

            if len(kv_cache_config.kv_cache_groups) != 1:
                raise NotImplementedError(
                    "VLLM_TPU_BLOCK_MAJOR_KV=1 requires a single uniform "
                    "attention group"
                )
            from vllm_torchtpu.offload.block_major_layout import (
                block_major_layer_indices,
            )

            sample_spec = attn_specs[0]
            page_shape = PallasAttentionBackend.get_kv_cache_shape(
                1,
                sample_spec.block_size,
                sample_spec.num_kv_heads,
                sample_spec.head_size,
                self.runner.kv_cache_dtype,
            )[1:]
            page_bytes = math.prod(page_shape) * sample_spec.dtype.itemsize
            indices = block_major_layer_indices(kv_cache_config, page_bytes)
            bundle = torch.zeros(
                (kv_cache_config.num_blocks, len(set(indices.values())), *page_shape),
                dtype=sample_spec.dtype,
                device=self.runner.device,
            )
            # Kernels donate the full bundle; views serve metadata and DMA
            # registration, retaining the native descriptor's byte offsets.
            self.runner._kv_cache_bundle = bundle
            synchronize_tensors(bundle, wait=True)
            for name, index in indices.items():
                self.runner._kv_cache_bundle_layer_index[name] = index
                bundle_view_by_name[name] = bundle[:, index]
            logger.info(
                "Block-major KV cache: allocated native bundle %s %s",
                tuple(bundle.shape),
                bundle.dtype,
            )

        if _is_ds_v41:
            self.ds_v41.initialize_kv_cache(
                kv_cache_config, layer_name_to_spec.__getitem__, kv_caches
            )
        elif _is_ds_v4:
            self.ds_v4._initialize_ds_v4_kv_cache(
                kv_cache_config,
                layer_name_to_spec.__getitem__,
                kv_caches,
                kv_cache_config.num_blocks,
            )

        # Pure-attention HMA groups overlay native placement regions. The
        # non-unified Mamba path instead budgets separate typed arrays in
        # _update_mamba_page_size_padded and must keep those allocations.
        share_attention_regions = not kv_cache_config.has_mamba_layers
        attention_regions: dict[
            tuple[int, int],
            dict[
                tuple[tuple[tuple[int, ...], torch.dtype], ...],
                tuple[torch.Tensor, ...],
            ],
        ] = {}
        # Caches allocated on the device below (shared attention regions, then
        # per-layer attention and mamba caches), flushed after the loop.
        device_caches: list[torch.Tensor] = []
        # Under block-outermost layouts (e.g. BLNHC), regions at different
        # sub-block offsets share one backing allocation of size `t.size`, so
        # per-region checks alone cannot catch aggregate overruns (such as
        # `I + 2*M > I + M`). Under layer-outermost layouts, each region owns a
        # disjoint `num_blocks * block_stride` slice already checked per region,
        # and synthetic configs may set `t.size` per tensor rather than globally.
        total_budget = (
            max(t.size for t in kv_cache_config.kv_cache_tensors)
            if kv_cache_config.kv_cache_tensors and self._is_block_outermost_kv_layout()
            else None
        )

        def allocate_attention_region(
            region: tuple[int, int],
            geometry: list[tuple[tuple[int, ...], torch.dtype]],
        ) -> tuple[torch.Tensor, ...]:
            native_caches = None
            key = tuple(geometry)
            if share_attention_regions:
                native_caches = attention_regions.setdefault(region, {})
                if key in native_caches:
                    return native_caches[key]
                allocated_bytes = sum(
                    cache.nbytes
                    for caches in native_caches.values()
                    for cache in caches
                )
                required_bytes = sum(
                    math.prod(shape) * dtype.itemsize for shape, dtype in geometry
                )
                budget = kv_cache_config.num_blocks * region[1]
                assert allocated_bytes + required_bytes <= budget, (
                    "Native TPU attention arrays exceed the padded region "
                    f"budget: region={region}, allocated={allocated_bytes}, "
                    f"required={required_bytes}, budget={budget}"
                )
                if total_budget is not None and not use_block_major:
                    total_allocated_bytes = sum(cache.nbytes for cache in device_caches)
                    assert total_allocated_bytes + required_bytes <= total_budget, (
                        "Native TPU attention arrays exceed the total KV cache "
                        f"budget: region={region}, "
                        f"total_allocated={total_allocated_bytes}, "
                        f"required={required_bytes}, total_budget={total_budget}"
                    )
            # Allocate on the device: a host tensor staged through `.to()` costs
            # about twice the cache size in host RAM per worker.
            caches = tuple(
                torch.zeros(shape, dtype=dtype, device=self.runner.device)
                for shape, dtype in geometry
            )
            device_caches.extend(caches)
            if native_caches is not None:
                native_caches[key] = caches
            return caches

        layer_regions: dict[str, tuple[int, int]] | None = None
        shared_attention_caches: dict[tuple[int, int], torch.Tensor] = {}
        if (
            share_attention_regions
            and not use_block_major
            and not _is_ds_v4
            and not _is_ds_v41
        ):
            forward_context = (
                self.runner.vllm_config.compilation_config.static_forward_context
            )
            layer_regions = _resolve_attention_regions(
                kv_cache_config.kv_cache_tensors,
                forward_context,
                layer_name_to_spec.__getitem__,
                attn_subpage_layout,
                kv_cache_groups=kv_cache_config.kv_cache_groups,
                backend_cls=backend_cls,
                vllm_config=self.runner.vllm_config,
            )
            region_specs: dict[tuple[int, int], list[tuple[str, KVCacheSpec]]] = {}
            for tensor in kv_cache_config.kv_cache_tensors:
                for name in tensor.layers:
                    region = layer_regions[name]
                    region_specs.setdefault(region, []).append(
                        (name, layer_name_to_spec[name])
                    )
            for region, layer_specs in region_specs.items():
                attention_specs = [
                    (name, spec)
                    for name, spec in layer_specs
                    if isinstance(spec, AttentionSpec)
                    and not isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
                ]
                replicated = any(
                    dcp_replicated_page_tokens(
                        forward_context.get(name),
                        spec.block_size,
                        self.runner.vllm_config,
                    )
                    != spec.block_size
                    for name, spec in attention_specs
                )
                if (
                    replicated
                    or len(attention_specs) <= 1
                    or len(attention_specs) != len(layer_specs)
                    or attention_specs[0][1].page_size_bytes != region[1]
                ):
                    continue
                # Every layer of a packed model shares the kernel block size
                # `initialize_kv_cache` selected, whichever groups this region holds.
                kernel_block_size = attn_subpage_layout.get(
                    attention_specs[0][0], (attention_specs[0][1].block_size, 1)
                )[0]
                if not can_share_attention_cache(
                    [spec for _, spec in attention_specs],
                    backend_cls,
                    kernel_block_size,
                ):
                    continue
                shared_attention_caches[region] = materialize_shared_attention_cache(
                    layer_specs=attention_specs,
                    tensor_size=kv_cache_config.num_blocks * region[1],
                    num_blocks=kv_cache_config.num_blocks,
                    kernel_block_size=kernel_block_size,
                    attn_backend=backend_cls,
                    device=self.runner.device,
                )
            device_caches.extend(shared_attention_caches.values())
            if total_budget is not None:
                total_shared_bytes = sum(cache.nbytes for cache in device_caches)
                assert total_shared_bytes <= total_budget, (
                    "Shared TPU attention arrays exceed the total KV cache "
                    f"budget: allocated={total_shared_bytes}, "
                    f"total_budget={total_budget}"
                )

        for kv_cache_tensor in (
            [] if (_is_ds_v4 or _is_ds_v41) else kv_cache_config.kv_cache_tensors
        ):
            # Each descriptor names layers within the whole backing allocation;
            # its size is not a per-layer budget. TPU's separate typed caches
            # use the scheduler's block count and the normalized page geometry.
            num_blocks = kv_cache_config.num_blocks
            for layer_index, layer_name in enumerate(kv_cache_tensor.layers):
                kv_cache_spec = layer_name_to_spec[layer_name]
                region = (
                    layer_regions[layer_name]
                    if layer_regions is not None
                    else (
                        kv_cache_tensor.offset
                        + layer_index * kv_cache_tensor.layer_stride,
                        kv_cache_tensor.block_stride,
                    )
                )

                if isinstance(kv_cache_spec, MambaSpec):
                    # Compact-mamba: allocate only `_mamba_num_blocks`
                    # recurrent slots (= max_num_reqs + 1) when the override
                    # succeeded; otherwise fall back to the uniform
                    # `num_blocks`. Attention layers always keep `num_blocks`.
                    mamba_num_blocks = (
                        self.runner._mamba_num_blocks
                        if self.runner._mamba_num_blocks is not None
                        else num_blocks
                    )
                    allocated_mamba_num_blocks = mamba_num_blocks
                    mamba_states = []
                    for _, (shape, dtype) in enumerate(
                        zip(kv_cache_spec.shapes, kv_cache_spec.dtypes)
                    ):
                        cache_shape = (mamba_num_blocks, *shape)
                        mamba_states.append(
                            torch.zeros(
                                cache_shape, dtype=dtype, device=self.runner.device
                            )
                        )
                    device_caches.extend(mamba_states)
                    kv_caches[layer_name] = tuple(mamba_states)
                elif isinstance(
                    kv_cache_spec, (MLAAttentionSpec, SlidingWindowMLASpec)
                ):
                    # SPMD Cache Invariance Details for
                    # Multi-Head Latent Attention (MLA):
                    # Because MLA maps all attention heads onto a single joint
                    # compressed latent key-value representation (`num_kv_heads=1`), the
                    # physical KV cache dimension never splits across tensor parallel
                    # ranks (`tp_size`) during SPMD graph execution (`self.use_spmd`).
                    # Each device partition consistently retains a complete, unsliced
                    # replication of the compressed latent cache structure across
                    # multi-chip execution loops.
                    geometry, sparse_specs = _resolve_layer_native_kv_cache_geometry(
                        layer_name,
                        kv_cache_spec,
                        num_blocks,
                        static_forward_context=forward_context,
                        backend_cls=backend_cls,
                        attn_subpage_layout=attn_subpage_layout,
                        vllm_config=self.runner.vllm_config,
                    )
                    assert geometry is not None
                    if sparse_specs is not None:
                        attn_module = forward_context.get(layer_name)
                        assert attn_module is not None
                        mla_dispatch.admit_layer(
                            self.runner,
                            attn_module,
                            sparse_specs,
                            kv_cache_spec.block_size,
                        )
                        attn_module.mla_kv_spec = sparse_specs
                        kv_caches[layer_name] = allocate_attention_region(
                            region, geometry
                        )
                        continue
                    kv_caches[layer_name] = allocate_attention_region(region, geometry)[
                        0
                    ]
                elif isinstance(kv_cache_spec, AttentionSpec):
                    if self.runner.use_spmd:
                        num_kv_heads = kv_cache_spec.num_kv_heads
                        parallel_config = self.runner.parallel_config
                        tp_size = parallel_config.tensor_parallel_size
                        # TODO: Handle kv cache duplication under SPMD mode.
                        assert num_kv_heads % tp_size == 0, (
                            f"num_kv_heads {num_kv_heads} must be divisible by "
                            f"tp_size {tp_size} under SPMD mode"
                        )
                    if region in shared_attention_caches:
                        kv_caches[layer_name] = shared_attention_caches[region]
                    elif use_block_major and layer_name in bundle_view_by_name:
                        # Bind the strided per-layer view sharing storage
                        # with self._kv_cache_bundle.
                        kv_caches[layer_name] = bundle_view_by_name[layer_name]
                    else:
                        assert backend_cls is not None
                        geometry, _ = _resolve_layer_native_kv_cache_geometry(
                            layer_name,
                            kv_cache_spec,
                            num_blocks,
                            static_forward_context=forward_context,
                            backend_cls=backend_cls,
                            attn_subpage_layout=attn_subpage_layout,
                            vllm_config=self.runner.vllm_config,
                        )
                        assert geometry is not None
                        kv_caches[layer_name] = allocate_attention_region(
                            region, geometry
                        )[0]
                else:
                    raise NotImplementedError

        # torch_tpu defers a device zero-fill until first use. Flush these caches
        # so the precompile below sees them in HBM, as the unified path flushes
        # its pool (where PJRT donates only buffers with no pending write).
        if device_caches:
            synchronize_tensors(device_caches)

        self._add_shared_kv_cache_aliases(kv_caches)

        # Mark KV cache buffers as donation candidates outside torch.compile
        # regions to avoid Dynamo tracing through pybind calls.
        # TODO: re-enable once TorchTPU supports set_buffer_donor_.
        # for kv_cache in kv_caches.values():
        #     pallas.set_buffer_donor_(kv_cache, True)

        # Reset kv_caches list (tpu_bind_kv_cache expects empty list)
        self.runner.kv_caches = []

        if not use_block_major and not _is_ds_v4:
            check_kv_caches_cover_block_ids(
                kv_caches,
                kv_cache_config.kv_cache_tensors,
                kv_cache_config.num_blocks,
                layer_name_to_spec.__getitem__,
            )

        # Use tpu_bind_kv_cache to bind KV caches to attention layers using layer names
        # This is the native vLLM pattern and avoids the 'layer_id' attribute error
        utils.tpu_bind_kv_cache(
            kv_caches,
            forward_context,
            self.runner.kv_caches,
        )
        if _is_ds_v41:
            self.ds_v41.bind_paged_caches(forward_context)

        # Pre-build and cache bundled RPA kernels across all attention layers before
        # torch.compile tracing.
        if self.runner._kv_cache_bundle is not None:
            layers = get_layers_from_vllm_config(self.runner.vllm_config, Attention)
            # Only enter wrapper context when eligible attention layers are present.
            eligible = [
                (name, attn_layer, impl)
                for name, attn_layer in layers.items()
                if name in self.runner._kv_cache_bundle_layer_index
                and isinstance(impl := attn_layer.impl, PallasAttentionBackendImpl)
            ]
            if eligible:
                with set_vllm_model_wrapper_context(
                    mesh=self.runner.mesh,
                    kv_cache_bundle=self.runner._kv_cache_bundle,
                ):
                    for name, attn_layer, impl in eligible:
                        impl.setup_bundled(
                            self.runner._kv_cache_bundle_layer_index[name],
                            self.runner._kv_cache_bundle.device,
                            cast(AttentionLayer, attn_layer),
                        )

        # No-op unless DCP fine-grained prefix hits can emit CoW copies on
        # these per-layer caches (same gate as the runtime path); compile
        # before any forward runs.
        self.runner._precompile_dense_kv_cache_block_copies()

        if self.runner.use_spmd:
            # Shard KV Cache
            for cache in self.runner.kv_caches:
                continue
                # xs.mark_sharding(cache, self.mesh, (None, "x", None, None))

        # TPURaidenOffloadingConnector deduplicates strided views by underlying
        # storage, registering only the single canonical bundle.
        self._stash_pending_kv_caches(cast("dict[str, LayerKVCache]", kv_caches))

        # Initialize the compact-mamba slot allocator now that the true mamba
        # block count is known. When compact sizing was skipped, mamba shares
        # the attention `num_blocks`, so the pool spans that range instead.
        owns_mamba_slots = False
        if (
            allocated_mamba_num_blocks is not None
            and not self.runner._uniform_mamba_layout
        ):
            self.runner._init_mamba_slot_pool(allocated_mamba_num_blocks)
            owns_mamba_slots = True
        check_runner_slot_groups(kv_cache_config, runner_owns_slots=owns_mamba_slots)

        # Compact pool counterpart of the read-offset buffer allocated in
        # `initialize_kv_cache`, indexed over the mamba slot pool rather
        # than the unified pool's blocks: here checkpoint `offset` of a
        # request is the slot `base_slot + offset`.
        if (
            allocated_mamba_num_blocks is not None
            and self.runner.speculative_config is not None
        ):
            if self.runner._uniform_mamba_layout:
                raise NotImplementedError(
                    "Speculative decoding with mamba layers requires the "
                    "compact mamba slot layout (unsupported with "
                    "kv_transfer_config / uniform mamba layout)."
                )
            self.runner.mamba_slot_read_offsets = torch.zeros(
                allocated_mamba_num_blocks, dtype=torch.int32
            ).to(self.runner.device)

        static_ctx = self.runner.vllm_config.compilation_config.static_forward_context
        for layer_name, (_, split) in attn_subpage_layout.items():
            attn_mod = static_ctx.get(layer_name)
            if isinstance(attn_mod, Attention) and isinstance(
                attn_mod.impl, PallasAttentionBackendImpl
            ):
                attn_mod.impl.set_subpage_split(split)

        # Precompile after KV cache allocation so XLA's buffer assignment sees
        # the same HBM pressure as runtime.
        # Rebuild custom attention ops here too: only now are block sizes final.
        self.runner._initialize_attention_kernels(force=True)

        if not self.runner.enforce_eager:
            self.runner._precompile_substitute_placeholder_token()

    @property
    def has_pending_kv_connector_caches(self) -> bool:
        """Whether KV caches are stashed awaiting connector registration."""
        return self._pending_kv_caches is not None

    def register_kv_connector_caches(self) -> bool:
        """Register pending KV caches with the active KV transfer connector.

        Returns True if connector registration ran, False otherwise.
        """
        kv_caches = self._pending_kv_caches
        self._pending_kv_caches = None
        if kv_caches is None:
            return False
        return self._register_kv_connector(kv_caches)
