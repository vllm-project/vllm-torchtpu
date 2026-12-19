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
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import torch
import vllm.v1.worker.utils as vllm_worker_utils
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import AttentionGroup

from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout

if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionBackend

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

type LayerKVCache = torch.Tensor | list[torch.Tensor]


@dataclass(frozen=True)
class DenseBlockMajorGeometry:
    """Resolved per-block geometry and layer layout of a dense block-major bundle."""

    kernel_block_size: int
    device_block_size: int
    page_shape: tuple[int, ...]
    kv_dtype: torch.dtype
    fragment_row_bytes: int
    layer_index_by_name: Mapping[str, int]
    fragment_count: int


@dataclass(frozen=True)
class DenseBlockMajorBundle:
    """Contiguous block-major KV allocation for a uniform all-attention model."""

    bundle: torch.Tensor
    layer_index_by_name: Mapping[str, int]
    layer_views: Mapping[str, torch.Tensor]

    def to_pool_layout(self) -> BlockMajorPoolLayout:
        return BlockMajorPoolLayout(
            num_blocks=self.bundle.shape[0],
            num_pools=self.bundle.shape[1],
            split=1,
            pool_index_by_layer=dict(self.layer_index_by_name),
        )


@dataclass(frozen=True)
class MaterializedKVCache:
    kv_caches: dict[str, LayerKVCache]
    raw_tensors: list[torch.Tensor]
    # Maps each unified-pool layer to its backing raw pool tensor; empty when
    # layers use dedicated per-layer caches.
    layer_to_raw: dict[str, torch.Tensor] = field(default_factory=dict)
    # Populated when unified pools are merged into a single block-major pool
    # (see `vllm_torchtpu.block_major_pool`), in which case `raw_tensors`
    # contains only that merged pool.
    bm_pool_layout: BlockMajorPoolLayout | None = None
    # Populated when an all-attention config is materialized as a dense
    # block-major bundle; `raw_tensors` stays empty so hybrid Mamba hooks stay
    # no-ops.
    dense_bundle: DenseBlockMajorBundle | None = None


def _storage_ptr(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage().data_ptr()


def _raw_tensor_index(
    tensor: torch.Tensor,
    raw_tensors: Sequence[torch.Tensor],
) -> int | None:
    storage_ptr = _storage_ptr(tensor)
    for idx, raw in enumerate(raw_tensors):
        if _storage_ptr(raw) == storage_ptr:
            return idx
    return None


def _tensor_layout_summary(
    tensor: torch.Tensor,
    raw_tensors: Sequence[torch.Tensor],
) -> str:
    raw_idx = _raw_tensor_index(tensor, raw_tensors)
    storage_offset_bytes = tensor.storage_offset() * tensor.element_size()
    return (
        f"shape={tuple(tensor.shape)} stride={tuple(tensor.stride())} "
        f"dtype={tensor.dtype} contiguous={tensor.is_contiguous()} "
        f"storage_offset={tensor.storage_offset()} "
        f"storage_offset_bytes={storage_offset_bytes} "
        f"numel={tensor.numel()} nbytes={tensor.nbytes} raw_idx={raw_idx}"
    )


def format_kv_cache_layout_summary(
    *,
    kv_cache_config: KVCacheConfig,
    kv_caches: dict[str, LayerKVCache],
    raw_tensors: Sequence[torch.Tensor],
    attn_groups: Sequence[Sequence[AttentionGroup]] | None = None,
) -> str:
    """Format stable KV/mamba cache layout diagnostics for TPU validation."""
    group_backend_names: dict[int, str] = {}
    if attn_groups is not None:
        for group_list in attn_groups:
            for group in group_list:
                group_backend_names[group.kv_cache_group_id] = group.backend.__name__

    lines = [
        "TPU KV cache layout summary:",
        f"  num_blocks={kv_cache_config.num_blocks} "
        f"num_groups={len(kv_cache_config.kv_cache_groups)} "
        f"num_raw_tensors={len(raw_tensors)}",
    ]
    for idx, raw in enumerate(raw_tensors):
        lines.append(
            f"  raw[{idx}]: shape={tuple(raw.shape)} dtype={raw.dtype} "
            f"numel={raw.numel()} nbytes={raw.nbytes}"
        )

    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        spec_name = type(spec).__name__
        backend_name = group_backend_names.get(gid, "<none>")
        lines.append(
            f"  group[{gid}]: spec={spec_name} "
            f"backend={backend_name} "
            f"block_size={spec.block_size} "
            f"page_size_bytes={spec.page_size_bytes} "
            f"layers={list(group.layer_names)}"
        )
        for layer_name in group.layer_names:
            cache = kv_caches.get(layer_name)
            if cache is None:
                lines.append(f"    {layer_name}: <missing>")
                continue
            if isinstance(cache, torch.Tensor):
                lines.append(
                    f"    {layer_name}: attention "
                    f"{_tensor_layout_summary(cache, raw_tensors)}"
                )
            else:
                lines.append(f"    {layer_name}: mamba states={len(cache)}")
                for state_idx, state in enumerate(cache):
                    lines.append(
                        f"      state[{state_idx}]: "
                        f"{_tensor_layout_summary(state, raw_tensors)}"
                    )
    return "\n".join(lines)


def compresses_rows(spec: KVCacheSpec) -> bool:
    """Whether ``spec``'s page stores ``block_size // tokens_per_state`` rows.

    True for a non-MLA full-attention spec with an int ``tokens_per_state``
    above 1, whatever packs several tokens into one stored row (a KV split
    over rank pairs, or a compressed cache). MLA specs are left out: their
    page geometry comes from the MLA backend.
    """
    return (
        isinstance(spec, FullAttentionSpec)
        and not isinstance(spec, MLAAttentionSpec)
        and isinstance(spec.tokens_per_state, int)
        and spec.tokens_per_state > 1
    )


def stored_rows(spec: AttentionSpec) -> int:
    """Rows a page of ``spec`` stores: ``block_size``, or vLLM's
    ``spec.num_states`` (``block_size // tokens_per_state``) when
    :func:`compresses_rows`."""
    if not compresses_rows(spec):
        return spec.block_size
    tokens_per_state = cast(int, spec.tokens_per_state)
    if spec.block_size % tokens_per_state:
        raise ValueError(
            f"block_size {spec.block_size} is not a multiple of "
            f"tokens_per_state {tokens_per_state}"
        )
    return spec.num_states


def _pool_attention_geometry(
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[Sequence[AttentionGroup]],
    kernel_block_size_by_gid: dict[int, int],
) -> tuple[AttentionSpec, Any, int] | None:
    """(attention spec, backend, kernel block size) of the unified pool,
    or None when the config has no hybrid attention+mamba sharing."""
    has_mamba = any(
        isinstance(group.kv_cache_spec, MambaSpec)
        for group in kv_cache_config.kv_cache_groups
    )
    if not has_mamba:
        return None
    candidates = [
        group
        for group_list in attn_groups
        for group in group_list
        if isinstance(group.kv_cache_spec, AttentionSpec)
        and not isinstance(group.kv_cache_spec, EncoderOnlyAttentionSpec)
    ]
    if not candidates:
        return None

    geometry_group = candidates[0]
    spec = cast(AttentionSpec, geometry_group.kv_cache_spec)
    kernel_block_size = kernel_block_size_by_gid.get(
        geometry_group.kv_cache_group_id, spec.block_size
    )
    if compresses_rows(spec):
        # Describe the page by a one-row-per-token full-attention group if
        # there is one (for example an unsplit draft group), else by the
        # spec's stored rows.
        unsplit = next(
            (
                g
                for g in candidates
                if isinstance(g.kv_cache_spec, FullAttentionSpec)
                and not isinstance(g.kv_cache_spec, MLAAttentionSpec)
                and g.kv_cache_spec.tokens_per_state == 1
            ),
            None,
        )
        if unsplit is not None:
            geometry_group = unsplit
            spec = cast(AttentionSpec, unsplit.kv_cache_spec)
            kernel_block_size = kernel_block_size_by_gid.get(
                unsplit.kv_cache_group_id, spec.block_size
            )
        else:
            # The runner's kernel block size counts tokens; the page stores
            # one row per `tokens_per_state` tokens of a block.
            tokens_per_state = cast(int, spec.tokens_per_state)
            assert kernel_block_size % tokens_per_state == 0, (
                kernel_block_size,
                tokens_per_state,
            )
            kernel_block_size = spec.get_num_kernel_states(kernel_block_size)
            spec = replace(spec, block_size=stored_rows(spec), tokens_per_state=1)
    return spec, geometry_group.backend, kernel_block_size


def _scan_block_outermost_regions(
    kv_cache_config: KVCacheConfig,
    row_bytes: int,
    fragment_row_bytes: int,
) -> dict[str, int]:
    """Read block-outermost layer region indices from `kv_cache_tensors`."""
    result: dict[str, int] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        if tensor.block_stride != row_bytes:
            raise ValueError("VLLM_TPU_BLOCK_MAJOR_KV=1: placement is not block-major")
        for index, name in enumerate(tensor.layers):
            offset = tensor.offset + index * tensor.layer_stride
            if offset % fragment_row_bytes or not 0 <= offset < row_bytes:
                raise ValueError(
                    "VLLM_TPU_BLOCK_MAJOR_KV=1: fragment page offset "
                    f"does not match kernel-row bytes: {name}={offset}"
                )
            result[name] = offset // fragment_row_bytes
    return result


def block_major_layer_indices(
    kv_cache_config: KVCacheConfig,
    fragment_row_bytes: int,
) -> dict[str, int]:
    """Read layer positions from vLLM's native block-outermost placement."""
    tensors = kv_cache_config.kv_cache_tensors
    sizes = {tensor.size for tensor in tensors}
    if len(sizes) != 1:
        raise ValueError("VLLM_TPU_BLOCK_MAJOR_KV=1: backing sizes are not uniform")
    size = sizes.pop()
    row_bytes, remainder = divmod(size, kv_cache_config.num_blocks)
    if remainder or row_bytes % fragment_row_bytes:
        raise ValueError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: backing allocation does not "
            "tile whole scheduler blocks and fragment pages"
        )
    result = _scan_block_outermost_regions(
        kv_cache_config, row_bytes, fragment_row_bytes
    )
    if set(result.values()) != set(range(row_bytes // fragment_row_bytes)):
        raise ValueError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: placement does not tile kernel-row bytes "
            "(empty fragments)"
        )
    return result


def layer_to_pool_index(kv_cache_config: KVCacheConfig) -> dict[str, int]:
    """Maps native vLLM layer placements to disjoint TPU pool region indices.

    vLLM's descriptors all describe one backing allocation. The TPU runtime
    owns one native attention tensor per disjoint layer region instead; equal
    byte ranges across cache groups must remain the exact same pool object.

    Supports both placement orders emitted by vLLM and resolves them to the
    same region index:
    - Layer-outermost (`block_stride == page_bytes`): each region is a
      contiguous `num_blocks * page_bytes` span.
    - Block-outermost (`block_stride == num_regions * page_bytes`): each
      region occupies a `page_bytes` slot within every scheduler block row.
    """
    page_bytes = max(
        group.kv_cache_spec.page_size_bytes for group in kv_cache_config.kv_cache_groups
    )
    pool_bytes = kv_cache_config.num_blocks * page_bytes
    sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
    assert len(sizes) == 1, "KV placements must share one backing allocation"
    backing_bytes = sizes.pop()
    assert backing_bytes % pool_bytes == 0, (backing_bytes, pool_bytes)
    num_regions = backing_bytes // pool_bytes
    row_bytes = num_regions * page_bytes
    if num_regions > 1 and all(
        tensor.block_stride == row_bytes for tensor in kv_cache_config.kv_cache_tensors
    ):
        return _scan_block_outermost_regions(kv_cache_config, row_bytes, page_bytes)
    result = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        if tensor.block_stride == page_bytes:
            region_stride = pool_bytes
        else:
            assert tensor.block_stride == row_bytes, (
                "Unified TPU pools require layer-compact or block-compact pages",
                tensor,
                page_bytes,
                num_regions,
            )
            region_stride = page_bytes
        for index, name in enumerate(tensor.layers):
            offset = tensor.offset + index * tensor.layer_stride
            assert offset % region_stride == 0, (name, offset, region_stride)
            region = offset // region_stride
            assert 0 <= region < num_regions, (name, tensor, num_regions)
            result[name] = region
    return result


def resolve_block_major_pool_layout(
    kv_cache_config: KVCacheConfig, kernel_block_size: int
) -> BlockMajorPoolLayout:
    """Derives the merged block-major pool geometry from `KVCacheConfig` alone.

    Shared by buffer materialization, the KV offload contract, and Raiden
    pool registration so that the scheduler process (which never allocates
    device memory) and worker processes agree on exact pool geometry.
    """
    attention_specs = [
        group.kv_cache_spec
        for group in kv_cache_config.kv_cache_groups
        if isinstance(group.kv_cache_spec, AttentionSpec)
    ]
    # This layout is derived from the first attention spec's block size, while
    # a pool with a row-compressing spec is allocated from its stored rows
    # (_pool_attention_geometry); the two would disagree on `split`.
    if any(compresses_rows(s) for s in attention_specs):
        raise NotImplementedError(
            "the block-major pool does not support attention specs whose page "
            "stores block_size // tokens_per_state rows"
        )
    spec = attention_specs[0]
    assert spec.block_size % kernel_block_size == 0, (
        spec.block_size,
        kernel_block_size,
    )
    pool_indices = layer_to_pool_index(kv_cache_config)
    num_pools = len(set(pool_indices.values()))
    assert set(pool_indices.values()) == set(range(num_pools)), pool_indices
    return BlockMajorPoolLayout(
        num_blocks=kv_cache_config.num_blocks,
        num_pools=num_pools,
        split=spec.block_size // kernel_block_size,
        pool_index_by_layer=pool_indices,
    )


def _require_single_active_group[T](active_groups: Sequence[T]) -> T:
    if len(active_groups) != 1:
        raise NotImplementedError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1 requires a single uniform attention group"
        )
    return active_groups[0]


def attention_backend_page_geometry(
    attn_backend: type["AttentionBackend"],
    spec: AttentionSpec,
    *,
    kernel_block_size: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Return `(kernel_block_size, page_shape)` for `spec` on `attn_backend`.

    Callers outside an active vLLM config context must enter
    `set_current_vllm_config` first so the backend resolves the KV cache layout.
    """
    block_size = (
        vllm_worker_utils.select_common_block_size(
            spec.block_size, [attn_backend], [spec]
        )
        if kernel_block_size is None
        else kernel_block_size
    )
    full_shape = cast(Any, attn_backend).get_kv_cache_shape(
        num_blocks=1,
        block_size=block_size,
        num_kv_heads=spec.num_kv_heads,
        head_size=spec.head_size,
        cache_dtype_str=spec.dtype,
    )
    return block_size, tuple(full_shape)[1:]


def resolve_dense_block_major_geometry(
    kv_cache_config: KVCacheConfig,
    *,
    device_block_size: int,
    kernel_block_size: int,
    page_shape: tuple[int, ...],
    kv_dtype: torch.dtype,
    requested_kernel_block_size: int | None = None,
) -> DenseBlockMajorGeometry:
    """Validate dense block-major bundle geometry and resolve layer indices.

    Shared by worker bundle allocation (`materialize_dense_block_major_bundle`)
    and the config-only offload contract (`resolve_block_major_contract`) so
    scheduler and worker agree on identical block-size checks, row bytes, and
    fragment ordering.
    """
    effective_kernel_block_size = (
        kernel_block_size
        if requested_kernel_block_size is None
        else requested_kernel_block_size
    )
    if (
        device_block_size != kernel_block_size
        or device_block_size != effective_kernel_block_size
    ):
        mismatched = (
            kernel_block_size
            if device_block_size != kernel_block_size
            else effective_kernel_block_size
        )
        factor_suffix = (
            f" (factor {device_block_size // mismatched})"
            if mismatched > 0 and device_block_size % mismatched == 0
            else ""
        )
        raise ValueError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: device_block_size "
            f"{device_block_size} != kernel_block_size {mismatched}"
            f"{factor_suffix}; the dense block-major bundle requires them to "
            "match"
        )
    fragment_row_bytes = math.prod(page_shape) * kv_dtype.itemsize
    indices = block_major_layer_indices(kv_cache_config, fragment_row_bytes)
    fragment_count = len(set(indices.values()))
    return DenseBlockMajorGeometry(
        kernel_block_size=kernel_block_size,
        device_block_size=device_block_size,
        page_shape=page_shape,
        kv_dtype=kv_dtype,
        fragment_row_bytes=fragment_row_bytes,
        layer_index_by_name=indices,
        fragment_count=fragment_count,
    )


def materialize_dense_block_major_bundle(
    *,
    kv_cache_config: KVCacheConfig,
    attn_backend: type["AttentionBackend"],
    kernel_block_size: int | None = None,
    device: torch.device,
) -> DenseBlockMajorBundle:
    """Allocate a contiguous `(num_blocks, num_layers, *page_shape)` bundle and
    per-layer views for a uniform non-MLA all-attention config."""
    active_group = _require_single_active_group(
        [
            group
            for group in kv_cache_config.kv_cache_groups
            if not isinstance(
                _select_representative_kv_cache_spec(group.kv_cache_spec),
                EncoderOnlyAttentionSpec,
            )
        ]
    )
    group_spec = active_group.kv_cache_spec
    if isinstance(group_spec, UniformTypeKVCacheSpecs):
        leaf_specs = list(group_spec.kv_cache_specs.values())
    else:
        leaf_specs = [group_spec]
    if any(isinstance(s, MLAAttentionSpec) for s in leaf_specs):
        raise NotImplementedError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: MLA attention is not supported "
            "by the dense block-major KV bundle"
        )
    if not all(isinstance(s, AttentionSpec) for s in leaf_specs):
        raise NotImplementedError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: non-attention layers are not supported "
            "by the dense block-major KV bundle"
        )
    attn_specs = [cast(AttentionSpec, s) for s in leaf_specs]
    if any(compresses_rows(s) for s in attn_specs):
        raise NotImplementedError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: row-compressing attention specs "
            "(tokens_per_state > 1) are not supported by the dense "
            "block-major KV bundle"
        )
    attn_keys = {
        (s.block_size, s.num_kv_heads, s.head_size, s.dtype) for s in attn_specs
    }
    if len(attn_keys) != 1:
        raise NotImplementedError(
            "VLLM_TPU_BLOCK_MAJOR_KV=1: heterogeneous attention "
            f"specs {attn_keys} cannot share one bundle"
        )
    spec = attn_specs[0]
    # vLLM never splits block-outermost placement, so a caller's kernel block
    # can be one the backend cannot run. Check the backend's own kernel page
    # on both init paths, as well as any explicit caller kernel_block_size.
    backend_block_size, page_shape = attention_backend_page_geometry(attn_backend, spec)
    geometry = resolve_dense_block_major_geometry(
        kv_cache_config,
        device_block_size=spec.block_size,
        kernel_block_size=backend_block_size,
        page_shape=page_shape,
        kv_dtype=spec.dtype,
        requested_kernel_block_size=kernel_block_size,
    )
    # Zero-fill unconditionally (including FP8): batched RPA HEAD_ALONG_SUBLANE
    # (BLNHC) defaults mask_invalid_v=False, so unwritten slots in a request's
    # last page must be finite zeros rather than uninitialized memory.
    bundle = torch.zeros(
        (
            kv_cache_config.num_blocks,
            geometry.fragment_count,
            *geometry.page_shape,
        ),
        dtype=geometry.kv_dtype,
        device=device,
    )
    layer_views = {
        name: bundle[:, idx] for name, idx in geometry.layer_index_by_name.items()
    }
    return DenseBlockMajorBundle(
        bundle=bundle,
        layer_index_by_name=geometry.layer_index_by_name,
        layer_views=layer_views,
    )


def allocate_raw_kv_cache_tensors(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    pool_geometry: tuple[AttentionSpec, Any, int],
    cache_dtype: str | torch.dtype = "auto",
    block_major: bool = False,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor], BlockMajorPoolLayout | None]:
    layer_to_raw: dict[str, torch.Tensor] = {}
    raw_tensors: list[torch.Tensor] = []
    pool_page_bytes = max(
        group.kv_cache_spec.page_size_bytes for group in kv_cache_config.kv_cache_groups
    )
    pool_indices = layer_to_pool_index(kv_cache_config)
    pool_bytes = kv_cache_config.num_blocks * pool_page_bytes
    num_pools = kv_cache_config.kv_cache_tensors[0].size // pool_bytes
    # The unified pool is born as the stock attention-shaped KV cache.
    # Attention consumes it natively; Mamba adapters address their byte
    # regions inside each manager page without creating typed aliases.
    spec, attn_backend, kernel_block_size = pool_geometry
    assert spec.block_size % kernel_block_size == 0, (
        spec.block_size,
        kernel_block_size,
    )
    split = spec.block_size // kernel_block_size
    num_blocks = kv_cache_config.num_blocks
    region_shape = tuple(
        attn_backend.get_kv_cache_shape(
            num_blocks * split,
            kernel_block_size,
            spec.num_kv_heads,
            spec.head_size,
            cache_dtype_str=cache_dtype,
        )
    )
    page_shape = region_shape[1:]
    fa_page_bytes = math.prod(page_shape) * spec.dtype.itemsize
    if fa_page_bytes * split != pool_page_bytes:
        group_pages = [
            (
                type(g.kv_cache_spec).__name__,
                g.kv_cache_spec.block_size,
                g.kv_cache_spec.page_size_bytes,
            )
            for g in kv_cache_config.kv_cache_groups
        ]
        raise AssertionError(
            f"pool page mismatch: fa_page_bytes={fa_page_bytes} "
            f"split={split} pool_page_bytes={pool_page_bytes} "
            f"kernel_block_size={kernel_block_size} "
            f"region_shape={region_shape} group_pages={group_pages}"
        )
    layout = None
    if block_major:
        layout = resolve_block_major_pool_layout(kv_cache_config, kernel_block_size)
        assert layout.num_pools == num_pools, (layout, num_pools)
        # Merge all `P` region pools into a single `(num_blocks, P * split, *page)`
        # allocation where row `b` stores scheduler block `b` across all regions
        # contiguously (see `vllm_torchtpu.block_major_pool`).
        shapes = [(num_blocks, num_pools * split) + page_shape]
    else:
        shapes = [region_shape] * num_pools
    for shape in shapes:
        if spec.dtype in _FP8_DTYPES:
            raw = torch.empty(shape, dtype=spec.dtype, device=device)
        else:
            raw = torch.zeros(shape, dtype=spec.dtype, device=device)
        raw_tensors.append(raw)
    for layer_name, pool_index in pool_indices.items():
        layer_to_raw[layer_name] = raw_tensors[0 if block_major else pool_index]
    return layer_to_raw, raw_tensors, layout


def make_attention_cache_tensor(
    *,
    spec: AttentionSpec,
    attn_backend: Any,
    num_blocks: int,
    kernel_block_size: int,
    cache_dtype: str | torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    num_blocks_per_kv_block = spec.block_size // kernel_block_size
    kernel_num_blocks = num_blocks * num_blocks_per_kv_block
    shape = attn_backend.get_kv_cache_shape(
        kernel_num_blocks,
        kernel_block_size,
        spec.num_kv_heads,
        spec.head_size,
        cache_dtype_str=cache_dtype,
    )
    return torch.zeros(shape, dtype=spec.dtype, device=device)


def can_share_attention_cache(
    specs: Sequence[KVCacheSpec],
    attn_backend: Any,
    kernel_block_size: int | None = None,
) -> bool:
    """Return whether `AttentionSpec`s can share one 4D region tensor.

    `kernel_block_size` is the page size the pool is built with; `None` uses
    the smallest `block_size` in `specs`. Specs may differ in `block_size`
    when each one is a multiple of `kernel_block_size` and `split` native
    kernel pages divide `page_size_bytes`.
    """
    if not specs:
        return False
    first = specs[0]
    if not isinstance(first, AttentionSpec):
        return False
    attn_specs: list[AttentionSpec] = []
    for spec in specs:
        if (
            not isinstance(spec, AttentionSpec)
            or isinstance(spec, MLAAttentionSpec)
            or spec.dtype != first.dtype
            or spec.page_size_bytes != first.page_size_bytes
        ):
            return False
        attn_specs.append(spec)
    if kernel_block_size is None:
        kernel_block_size = min(s.block_size for s in attn_specs)
    for spec in attn_specs:
        if spec.block_size % kernel_block_size != 0:
            return False
        split = spec.block_size // kernel_block_size
        shape = attn_backend.get_kv_cache_shape(
            1, kernel_block_size, spec.num_kv_heads, spec.head_size, spec.dtype
        )
        if spec.page_size_bytes % (split * math.prod(shape) * spec.dtype.itemsize):
            return False
    return True


def materialize_shared_attention_cache(
    *,
    layer_specs: Sequence[tuple[str, AttentionSpec]],
    tensor_size: int,
    num_blocks: int,
    kernel_block_size: int,
    attn_backend: Any,
    device: torch.device,
) -> torch.Tensor:
    """Allocate one tensor for attention groups sharing scheduler pages.

    Axis 1 (or the last axis under `SEQ_ALONG_LANE`) is `kernel_block_size`,
    the page size the block tables index.
    """
    if not layer_specs:
        raise ValueError("layer_specs must contain an attention layer")
    spec = layer_specs[0][1]
    page_elements = tensor_size // (num_blocks * spec.dtype.itemsize)
    shapes = []
    for name, layer_spec in layer_specs:
        if (
            layer_spec.dtype != spec.dtype
            or layer_spec.block_size % kernel_block_size != 0
            or layer_spec.page_size_bytes * num_blocks != tensor_size
        ):
            raise ValueError(f"Incompatible shared KV cache spec for {name}")
        split = layer_spec.block_size // kernel_block_size
        shape = tuple(
            attn_backend.get_kv_cache_shape(
                num_blocks * split,
                kernel_block_size,
                layer_spec.num_kv_heads,
                layer_spec.head_size,
                spec.dtype,
            )
        )
        if page_elements % (split * math.prod(shape[1:])):
            raise ValueError(
                f"Shared pool page must contain whole native pages for {name}"
            )
        shapes.append(shape)
    pool_shape = shapes[0]
    if (
        any(shape != pool_shape for shape in shapes)
        or math.prod(pool_shape) != num_blocks * page_elements
    ):
        # Keep the packed dtype axis separate when reinterpreting head shapes.
        packing = 4 // spec.dtype.itemsize
        words_per_token = page_elements // (kernel_block_size * packing)
        pool_shape = attn_backend.get_shared_pool_shape(
            num_blocks,
            kernel_block_size,
            packing,
            words_per_token,
            [layer_spec.head_size for _, layer_spec in layer_specs],
        )
    return torch.zeros(pool_shape, dtype=spec.dtype, device=device)


def _can_allocate_attention_cache_directly(
    kv_cache_config: KVCacheConfig,
) -> bool:
    return all(
        isinstance(group.kv_cache_spec, AttentionSpec)
        for group in kv_cache_config.kv_cache_groups
    )


def _select_representative_kv_cache_spec(kv_cache_spec: KVCacheSpec) -> KVCacheSpec:
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        try:
            return next(iter(kv_cache_spec.kv_cache_specs.values()))
        except StopIteration as exc:
            raise ValueError(
                "UniformTypeKVCacheSpecs must contain at least one KV cache spec"
            ) from exc
    return kv_cache_spec


def build_kernel_block_size_by_group_id(
    *,
    kv_cache_config: KVCacheConfig,
    kernel_block_sizes: Sequence[int],
) -> dict[int, int]:
    kernel_block_size_by_gid: dict[int, int] = {}
    next_kernel_block_size_index = 0
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = _select_representative_kv_cache_spec(group.kv_cache_spec)
        if isinstance(spec, EncoderOnlyAttentionSpec):
            continue
        if not isinstance(spec, (AttentionSpec, MambaSpec)):
            raise NotImplementedError(
                f"Unsupported KV cache spec: {type(group.kv_cache_spec)!r}"
            )
        if next_kernel_block_size_index >= len(kernel_block_sizes):
            raise ValueError(
                f"kernel_block_sizes is missing an entry for KV cache group {gid}"
            )
        kernel_block_size = int(kernel_block_sizes[next_kernel_block_size_index])
        if kernel_block_size <= 0:
            raise ValueError(
                "kernel_block_sizes must contain positive "
                f"values, got {kernel_block_size}"
            )
        kernel_block_size_by_gid[gid] = kernel_block_size
        next_kernel_block_size_index += 1
    if next_kernel_block_size_index != len(kernel_block_sizes):
        raise ValueError(
            "kernel_block_sizes contains unused entries: "
            f"used={next_kernel_block_size_index} "
            f"total={len(kernel_block_sizes)}"
        )
    return kernel_block_size_by_gid


def materialize_kv_cache_tensors(
    *,
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[Sequence[AttentionGroup]],
    kernel_block_sizes: Sequence[int],
    device: torch.device,
    cache_dtype: str | torch.dtype,
    block_major: bool = False,
) -> MaterializedKVCache:
    kernel_block_size_by_gid = build_kernel_block_size_by_group_id(
        kv_cache_config=kv_cache_config,
        kernel_block_sizes=kernel_block_sizes,
    )
    all_attention = all(
        isinstance(
            _select_representative_kv_cache_spec(group.kv_cache_spec),
            AttentionSpec,
        )
        for group in kv_cache_config.kv_cache_groups
    )
    if block_major and all_attention:
        active_group = _require_single_active_group(
            [
                group
                for group_list in attn_groups
                for group in group_list
                if kernel_block_size_by_gid.get(group.kv_cache_group_id) is not None
            ]
        )
        dense_bundle = materialize_dense_block_major_bundle(
            kv_cache_config=kv_cache_config,
            attn_backend=active_group.backend,
            kernel_block_size=kernel_block_size_by_gid[active_group.kv_cache_group_id],
            device=device,
        )
        return MaterializedKVCache(
            kv_caches=dict(dense_bundle.layer_views),
            raw_tensors=[],
            dense_bundle=dense_bundle,
        )
    if _can_allocate_attention_cache_directly(kv_cache_config):
        placements = {
            name: (tensor.offset + index * tensor.layer_stride, tensor.block_stride)
            for tensor in kv_cache_config.kv_cache_tensors
            for index, name in enumerate(tensor.layers)
        }
        region_caches: dict[tuple[int, int], torch.Tensor] = {}
        kv_caches: dict[str, LayerKVCache] = {}
        for group_list in attn_groups:
            for group in group_list:
                gid = group.kv_cache_group_id
                spec = group.kv_cache_spec
                kernel_block_size = kernel_block_size_by_gid.get(gid)
                if kernel_block_size is None:
                    continue
                assert isinstance(spec, AttentionSpec)
                for layer_name in group.layer_names:
                    num_blocks = kv_cache_config.num_blocks
                    region = placements[layer_name]
                    assert region[1] == spec.page_size_bytes, (
                        "Direct TPU attention caches require compact pages",
                        layer_name,
                        region,
                    )
                    if region in region_caches:
                        cache = region_caches[region]
                        expected_shape = cast(Any, group.backend).get_kv_cache_shape(
                            num_blocks * spec.block_size // kernel_block_size,
                            kernel_block_size,
                            spec.num_kv_heads,
                            spec.head_size,
                            cache_dtype_str=cache_dtype,
                        )
                        if (
                            tuple(cache.shape) != tuple(expected_shape)
                            or cache.dtype != spec.dtype
                        ):
                            raise NotImplementedError(
                                "Aliased TPU attention layers require identical "
                                f"native cache geometry: {layer_name} expects "
                                f"{expected_shape} {spec.dtype}, existing region "
                                f"has {tuple(cache.shape)} {cache.dtype}"
                            )
                    else:
                        region_caches[region] = make_attention_cache_tensor(
                            spec=spec,
                            attn_backend=group.backend,
                            num_blocks=num_blocks,
                            kernel_block_size=kernel_block_size,
                            cache_dtype=cache_dtype,
                            device=device,
                        )
                    kv_caches[layer_name] = region_caches[region]
        return MaterializedKVCache(kv_caches=kv_caches, raw_tensors=[])

    pool_geometry = _pool_attention_geometry(
        kv_cache_config, attn_groups, kernel_block_size_by_gid
    )
    if pool_geometry is None:
        raise ValueError("unified hybrid KV layout requires an attention pool")
    layer_to_raw, raw_tensors, layout = allocate_raw_kv_cache_tensors(
        kv_cache_config,
        device,
        pool_geometry=pool_geometry,
        cache_dtype=cache_dtype,
        block_major=block_major,
    )
    kv_caches: dict[str, LayerKVCache] = {}

    # Every layer sharing a hybrid buffer holds the exact same pool object.
    # This preserves the native attention layout and gives torch.compile one
    # persistent graph input instead of per-layer typed aliases or clones.
    for group_list in attn_groups:
        for group in group_list:
            gid = group.kv_cache_group_id
            if kernel_block_size_by_gid.get(gid) is None:
                continue
            spec = group.kv_cache_spec
            for layer_name in group.layer_names:
                raw = layer_to_raw[layer_name]
                if isinstance(spec, MambaSpec):
                    kv_caches[layer_name] = [raw]
                elif isinstance(spec, AttentionSpec):
                    kv_caches[layer_name] = raw
                else:
                    raise NotImplementedError(
                        f"Unsupported KV cache spec: {type(spec)!r}"
                    )

    return MaterializedKVCache(
        kv_caches=kv_caches,
        raw_tensors=raw_tensors,
        layer_to_raw=layer_to_raw,
        bm_pool_layout=layout,
    )
