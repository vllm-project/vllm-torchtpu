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
"""Raiden pool manifests for hybrid KV caches.

Raiden's admission surface is model-agnostic (storages / pools / regions, see
``tpu_sync.api.torch.pool_layout``). Everything model- and kernel-specific
about the model's hybrid layout is derived HERE, on the vLLM side, from the
**live materialization** (the typed KV cache tensors bound into the forward
context plus their kv-cache-group specs) — never from pinned constants.

Binding resolution follows the storage-pointer rule used by the working ZMQ
transfer path (``_register_named_region``):

- every logical cache shares storage with a raw unified tensor →
  ``aliased_raw``: pools reference the raw storages with interior offsets;
- no typed cache shares storage with a raw tensor → ``private_typed``: one
  pool per typed tensor (legacy materializations only);
- a mix is a materialization bug and is rejected.

Current unified-pool materializations expose a GDN layer as ``[pool]`` rather
than persistent ``(conv, ssm)`` tensors.  For manifest construction we derive
two metadata-only logical views from the Mamba spec.  This does not execute a
torch operation or add tensors to the model graph.

Registering storages the kernels never touch (e.g. the raw unified pages while
the typed caches are private) hard-fails before any raiden manager is
constructed.

Under the block-major unified pool (``vllm_torchtpu.block_major_pool``), a
single raw tensor packs scheduler block ``b`` across all layer regions into
row ``b``. Its manifest exposes the same logical pools backed by that single
storage: region ``p`` starts at ``base_offset_bytes = p * region_bytes`` with
``block_stride_bytes`` equal to the full multi-region row, while preserving
the exact intra-page region descriptors of the layer-major layout.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.gdn_pool_layout import (
    derive_pooled_gdn_state_layout,
    pooled_gdn_conv_state_bytes,
    pooled_gdn_ssm_state_bytes,
    pooled_gdn_state_dtypes,
    pooled_gdn_state_itemsize,
)

from .tags import (
    MM3_TAG_PREFIX as MM3_TAG_PREFIX,
)
from .tags import (
    TAG_DSA_IDX,
    TAG_DSV4_CSA_NOPE,
    TAG_DSV4_CSA_ROPE,
    TAG_DSV4_HCA,
    TAG_DSV4_IDX,
    TAG_DSV4_STATE_CSA,
    TAG_DSV4_STATE_HCA,
    TAG_DSV4_STATE_IDX,
    TAG_DSV4_SWA,
    TAG_FA,
    TAG_GDN_CONV,
    TAG_GDN_SSM,
    TAG_MLA_NOPE,
    TAG_MLA_ROPE,
    TAG_MM3_DRAFT,
    TAG_MM3_IDX,
    TAG_MM3_KV,
    TAG_MM3_SCALE,
    class_tag,
    dsv4_group_tag,
    layer_tag,
    owner_draft_tag,
)
from .tags import (
    TAG_MM3_DRAFT_PACKED as TAG_MM3_DRAFT_PACKED,
)
from .tags import (
    TAG_MM3_PACKED as TAG_MM3_PACKED,
)
from .tags import (
    TAG_MM3_PACKED_DRAFT as TAG_MM3_PACKED_DRAFT,
)

if TYPE_CHECKING:
    from vllm_torchtpu.block_major_pool import BlockMajorPoolLayout

BINDING_PRIVATE_TYPED = "private_typed"
BINDING_ALIASED_RAW = "aliased_raw"


class DeadStorageError(RuntimeError):
    """Pools reference storage the model kernels never read or write."""


class ManifestError(ValueError):
    """The live materialization cannot be described as a pool manifest."""


@dataclasses.dataclass(frozen=True)
class RegionSpec:
    """Mirror of raiden's RegionSpec (kept local so deviceless tests do not
    need the raiden extension)."""

    name: str
    offset_bytes: int
    stride_bytes: int
    unit_bytes: int
    num_units: int
    units_per_stride: int = 1

    @property
    def live_bytes(self) -> int:
        return self.unit_bytes * self.num_units * self.units_per_stride

    @property
    def extent_end_bytes(self) -> int:
        """Exclusive end of the last live byte relative to the pool base."""
        if self.num_units <= 0:
            return self.offset_bytes
        return (
            self.offset_bytes
            + (self.num_units - 1) * self.stride_bytes
            + self.unit_bytes * self.units_per_stride
        )

    def to_dict(self) -> dict[str, int | str]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class PoolEntry:
    tag: str
    layer_name: str
    storage_index: int
    base_offset_bytes: int
    block_stride_bytes: int
    num_blocks: int
    regions: tuple[RegionSpec, ...]
    dtype_tag: str

    @property
    def live_bytes_per_block(self) -> int:
        return sum(region.live_bytes for region in self.regions)

    def to_pool_dict(self) -> dict[str, Any]:
        """Shape consumed by raiden's ``register_pools`` (coerce_pool_spec)."""
        return {
            "tag": self.tag,
            "storage_index": self.storage_index,
            "base_offset_bytes": self.base_offset_bytes,
            "block_stride_bytes": self.block_stride_bytes,
            "num_blocks": self.num_blocks,
            "regions": [region.to_dict() for region in self.regions],
            "dtype_tag": self.dtype_tag,
        }


@dataclasses.dataclass
class PoolManifest:
    binding: str
    storages: list[Any]
    pools: list[PoolEntry]

    def tag_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for pool in self.pools:
            counts[pool.tag] = counts.get(pool.tag, 0) + 1
        return counts

    def geometry_by_tag(self) -> dict[str, dict[str, int]]:
        """Uniform (num_blocks, stride, live) per class tag; raises on
        divergence. Per-layer tags fold into their class tag."""
        result: dict[str, dict[str, int]] = {}
        for pool in self.pools:
            geometry = {
                "num_blocks": pool.num_blocks,
                "block_stride_bytes": pool.block_stride_bytes,
                "live_bytes_per_block": pool.live_bytes_per_block,
            }
            tag = class_tag(pool.tag)
            existing = result.get(tag)
            if existing is None:
                result[tag] = geometry
            elif existing != geometry:
                raise ManifestError(
                    f"pool geometry diverges within tag {tag}: "
                    f"{existing} vs {geometry} ({pool.layer_name})"
                )
        return result

    def pools_of_class(self, tag: str) -> list[PoolEntry]:
        """Pools whose class tag is ``tag``, in manifest order."""
        return [pool for pool in self.pools if class_tag(pool.tag) == tag]

    def pool_dicts(self) -> list[dict[str, Any]]:
        return [pool.to_pool_dict() for pool in self.pools]

    def dtype_tags(self) -> list[str]:
        return [pool.dtype_tag for pool in self.pools]


# ---------------------------------------------------------------------------
# Duck-typed tensor accessors (work for torch tensors and test fakes).
# ---------------------------------------------------------------------------


def _nbytes(tensor: Any) -> int:
    nbytes = getattr(tensor, "nbytes", None)
    if nbytes is not None:
        return int(nbytes)
    return int(tensor.numel()) * int(tensor.element_size())


def _element_size(tensor: Any) -> int:
    if hasattr(tensor, "element_size"):
        return int(tensor.element_size())
    itemsize = getattr(getattr(tensor, "dtype", None), "itemsize", None)
    if itemsize is None:
        raise ManifestError(f"cannot determine element size of {tensor!r}")
    return int(itemsize)


def _storage_ptr(tensor: Any) -> int | None:
    try:
        return int(tensor.untyped_storage().data_ptr())
    except Exception:
        return None


def _storage_offset_bytes(tensor: Any) -> int:
    if hasattr(tensor, "storage_offset"):
        return int(tensor.storage_offset()) * _element_size(tensor)
    return 0


def _dtype_tag(tensor: Any) -> str:
    dtype = getattr(tensor, "dtype", None)
    text = str(dtype)
    return text.removeprefix("torch.")


@dataclasses.dataclass(frozen=True)
class _PooledView:
    """Tensor-like metadata for one logical cache inside a unified pool.

    The descriptor deliberately implements only the accessors used below.  In
    particular, constructing it never calls ``view``/``as_strided`` on an XLA
    tensor, so Raiden manifest admission cannot grow the device graph.
    """

    pool: Any
    shape: tuple[int, ...]
    dtype: Any
    itemsize: int
    storage_offset_elems: int
    nbytes: int

    def element_size(self) -> int:
        return self.itemsize

    def untyped_storage(self) -> Any:
        return self.pool.untyped_storage()

    def storage_offset(self) -> int:
        return self.storage_offset_elems


def _raw_index_for(tensor: Any, raw_tensors: Sequence[Any]) -> int | None:
    tensor_ptr = _storage_ptr(tensor)
    for idx, raw in enumerate(raw_tensors):
        if raw is tensor:
            return idx
        raw_ptr = _storage_ptr(raw)
        if tensor_ptr is not None and raw_ptr is not None and tensor_ptr == raw_ptr:
            return idx
    return None


@dataclasses.dataclass(frozen=True)
class _RegionPlacement:
    """Byte placement of a single layer region within the merged block-major pool.

    All layers alias the single raw pool of ``num_blocks`` rows, with region
    ``p`` starting at byte offset ``p * region_bytes`` within each row.
    """

    num_blocks: int
    region_bytes: int
    region_offset_bytes: int


def _region_placement(
    block_major: BlockMajorPoolLayout, raw: Any, layer_name: str
) -> _RegionPlacement:
    num_blocks = int(block_major.num_blocks)
    num_pools = int(block_major.num_pools)
    raw_nbytes = _nbytes(raw)
    if num_blocks <= 0 or num_pools <= 0 or raw_nbytes % (num_blocks * num_pools) != 0:
        raise ManifestError(
            f"block-major pool bytes {raw_nbytes} are not {num_blocks} rows "
            f"of {num_pools} regions"
        )
    pool_index = block_major.pool_index_by_layer.get(layer_name)
    if pool_index is None:
        raise ManifestError(f"layer {layer_name} has no region in the block-major pool")
    region_bytes = raw_nbytes // (num_blocks * num_pools)
    return _RegionPlacement(
        num_blocks=num_blocks,
        region_bytes=region_bytes,
        region_offset_bytes=int(pool_index) * region_bytes,
    )


def layer_index_from_name(layer_name: str) -> int | None:
    parts = str(layer_name).split(".")
    for idx, part in enumerate(parts[:-1]):
        if part == "layers":
            try:
                return int(parts[idx + 1])
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------------------
# Region derivation (the Qwen3.5 / TPU-kernel model logic, kept on the model
# side of the model-agnostic Raiden admission surface).
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GdnHeadGeometry:
    """Per-rank linear-attention geometry (already TP/PCP-divided)."""

    local_key_heads: int
    local_value_heads: int
    key_head_dim: int
    value_head_dim: int
    # Model's linear_conv_kernel_dim; the pooled conv region holds
    # kernel_size - 1 taps (no spec-decode widening, see gdn_pool_layout).
    conv_kernel_size: int = 4

    @property
    def conv_dim(self) -> int:
        return (
            2 * self.local_key_heads * self.key_head_dim
            + self.local_value_heads * self.value_head_dim
        )


def _fa_regions(
    *,
    block_size_tokens: int,
    token_stride_bytes: int,
    num_kv_heads: int,
    head_size: int,
    itemsize: int,
) -> tuple[RegionSpec, ...]:
    unit_bytes = 2 * head_size * itemsize  # one K+V head pair per token
    live_per_token = unit_bytes * num_kv_heads
    if live_per_token > token_stride_bytes:
        raise ManifestError(
            "full-attention live bytes per token exceed the physical token "
            f"stride: live={live_per_token} stride={token_stride_bytes}"
        )
    return (
        RegionSpec(
            name="fa_payload",
            offset_bytes=0,
            stride_bytes=token_stride_bytes,
            unit_bytes=unit_bytes,
            num_units=block_size_tokens,
            units_per_stride=num_kv_heads,
        ),
    )


def _gdn_conv_regions(
    *, conv_shape: Sequence[int], itemsize: int, geometry: GdnHeadGeometry
) -> tuple[RegionSpec, ...]:
    # Since the mamba state relayout removal the conv cache is declared
    # (blocks, taps, 1, dim); the singleton is layout-neutral, so normalize
    # it away rather than duplicating the derivation below.
    if len(conv_shape) == 4 and conv_shape[2] == 1:
        conv_shape = (conv_shape[0], conv_shape[1], conv_shape[3])
    elif len(conv_shape) == 4 and conv_shape[1] == 1:
        conv_shape = (conv_shape[0], conv_shape[2], conv_shape[3])
    if len(conv_shape) != 3:
        raise ManifestError(
            "GDN conv state must be (blocks, taps, dim) or "
            f"(blocks, taps, 1, dim): got {conv_shape}"
        )
    taps = int(conv_shape[1])
    local_dim = int(conv_shape[2])
    expected_dim = geometry.conv_dim
    if local_dim != expected_dim:
        raise ManifestError(
            "GDN conv state dim does not match the local head geometry: "
            f"tensor dim={local_dim} derived={expected_dim} ({geometry})"
        )
    row_stride = local_dim * itemsize
    key_bytes = geometry.key_head_dim * itemsize
    value_bytes = geometry.value_head_dim * itemsize
    if tpu_envs.TPU_GDN_CONV_QK_PAIR_LAYOUT:
        # The pooled GDN kernel reads conv rows in [Q | K | V] order with
        # no row permutation, so a pair-blocked transfer would mix up Q and
        # K channels. With fp32 conv, each rank's Q and K slices are whole
        # 1,024-B tiles up to an 8-way head split.
        raise ManifestError(
            "TPU_GDN_CONV_QK_PAIR_LAYOUT is not readable by the pooled GDN "
            "kernel; unset it to use the per-segment conv layout"
        )
    q_offset = 0
    k_offset = geometry.local_key_heads * key_bytes
    v_offset = 2 * geometry.local_key_heads * key_bytes
    return (
        RegionSpec(
            name="gdn_conv_q",
            offset_bytes=q_offset,
            stride_bytes=row_stride,
            unit_bytes=key_bytes,
            num_units=taps,
            units_per_stride=geometry.local_key_heads,
        ),
        RegionSpec(
            name="gdn_conv_k",
            offset_bytes=k_offset,
            stride_bytes=row_stride,
            unit_bytes=key_bytes,
            num_units=taps,
            units_per_stride=geometry.local_key_heads,
        ),
        RegionSpec(
            name="gdn_conv_v",
            offset_bytes=v_offset,
            stride_bytes=row_stride,
            unit_bytes=value_bytes,
            num_units=taps,
            units_per_stride=geometry.local_value_heads,
        ),
    )


def _gdn_ssm_regions(
    *, ssm_shape: Sequence[int], itemsize: int
) -> tuple[RegionSpec, ...]:
    if len(ssm_shape) != 4:
        raise ManifestError(
            f"GDN ssm state must be (blocks, heads, d, d): got {ssm_shape}"
        )
    heads = int(ssm_shape[1])
    head_bytes = int(ssm_shape[2]) * int(ssm_shape[3]) * itemsize
    return (
        RegionSpec(
            name="gdn_ssm",
            offset_bytes=0,
            stride_bytes=head_bytes,
            unit_bytes=head_bytes,
            num_units=heads,
            units_per_stride=1,
        ),
    )


def gdn_state_unit_bytes(manifest: PoolManifest) -> dict[str, int]:
    """Per-head byte width of each GDN state region, keyed by region name.

    A region's unit is one head's slice (per tap for the conv regions), so
    the widths follow the state dtypes and head dims but not how the heads
    are sharded: a producer and its differently sharded consumers agree,
    while peers on different conv or SSM state dtypes do not. Empty when the
    manifest holds no GDN state.
    """
    widths: dict[str, int] = {}
    for pool in manifest.pools:
        if not pool.tag.startswith((TAG_GDN_CONV, TAG_GDN_SSM)):
            continue
        for region in pool.regions:
            width = int(region.unit_bytes)
            if widths.setdefault(region.name, width) != width:
                raise ManifestError(
                    f"GDN pools disagree on the {region.name} unit width: "
                    f"{widths[region.name]} vs {width}"
                )
    return dict(sorted(widths.items()))


# ---------------------------------------------------------------------------
# Manifest builder.
# ---------------------------------------------------------------------------


def _group_spec_for_layer(kv_cache_groups: Sequence[Any], layer_name: str) -> Any:
    for group in kv_cache_groups:
        if layer_name in group.layer_names:
            return group.kv_cache_spec
    raise ManifestError(f"layer {layer_name} is in no kv cache group")


def _pooled_gdn_state_views(
    *,
    pool: Any,
    spec: Any,
    raw_tensors: Sequence[Any],
    layer_name: str,
    gdn_geometry: GdnHeadGeometry,
    placement: _RegionPlacement | None = None,
) -> tuple[Any, Any]:
    """Derive logical ``(conv, ssm)`` descriptors from a unified raw pool.

    The state geometry is tied to the pooled GDN kernel's byte model
    (``gdn_pool_layout`` — the same helpers the pooled slot sizing
    uses), NOT to the layer's declared MambaSpec shapes or Conv dtype.  The
    pooled kernel never reads those declarations, so only the kernel model
    describes the geometry and Conv bytes that actually move; a declaration
    that drifts from it (e.g. a Conv-dtype/shape override made for the typed
    materialization path) must not leak into transfer spans.  The spec
    contributes the SSM dtype and manager page pitch, plus the identity check
    that this is a two-state GDN layer.

    When ``placement`` is provided, offsets and strides are anchored to the
    layer's region within the merged block-major row; when ``None``, the pool
    is layer-major with one region per manager page.
    """
    raw_index = _raw_index_for(pool, raw_tensors)
    if raw_index is None:
        raise ManifestError(
            f"pooled GDN cache {layer_name} must share raw pool storage"
        )
    raw = raw_tensors[raw_index]
    pool_nbytes = _nbytes(pool)
    raw_nbytes = _nbytes(raw)
    pool_offset_bytes = _storage_offset_bytes(pool)
    if pool_nbytes != raw_nbytes or pool_offset_bytes != _storage_offset_bytes(raw):
        raise ManifestError(
            f"pooled GDN cache {layer_name} must cover the complete raw pool"
        )

    shapes = tuple(getattr(spec, "shapes", ()))
    dtypes = tuple(getattr(spec, "dtypes", ()))
    if len(shapes) != 2 or len(dtypes) != 2:
        raise ManifestError(
            f"pooled GDN cache {layer_name} requires conv and SSM specs"
        )

    taps = gdn_geometry.conv_kernel_size - 1
    if taps <= 0:
        raise ManifestError(
            f"pooled GDN cache {layer_name} has no conv taps: "
            f"conv_kernel_size={gdn_geometry.conv_kernel_size}"
        )
    conv_shape = (taps, gdn_geometry.conv_dim)
    conv_dtype, ssm_dtype = pooled_gdn_state_dtypes(dtypes)
    try:
        conv_itemsize = pooled_gdn_state_itemsize(conv_dtype)
        ssm_itemsize = pooled_gdn_state_itemsize(ssm_dtype)
    except ValueError as exc:
        raise ManifestError(str(exc)) from exc
    conv_bytes = pooled_gdn_conv_state_bytes(
        kernel_size=gdn_geometry.conv_kernel_size, conv_dim=gdn_geometry.conv_dim
    )
    ssm_shape = (
        gdn_geometry.local_value_heads,
        gdn_geometry.value_head_dim,
        gdn_geometry.key_head_dim,
    )
    ssm_bytes = pooled_gdn_ssm_state_bytes(
        num_v_heads=gdn_geometry.local_value_heads,
        head_k_dim=gdn_geometry.key_head_dim,
        head_v_dim=gdn_geometry.value_head_dim,
        dtype=ssm_dtype,
    )

    try:
        manager_page_bytes = int(spec.page_size_bytes)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ManifestError(
            f"pooled GDN cache {layer_name} has no manager page size"
        ) from exc
    if manager_page_bytes <= 0 or raw_nbytes % manager_page_bytes != 0:
        raise ManifestError(
            f"raw pool bytes {raw_nbytes} for {layer_name} must be divisible "
            f"by manager page bytes {manager_page_bytes}"
        )
    if conv_bytes + ssm_bytes > manager_page_bytes:
        raise ManifestError(
            f"GDN states for {layer_name} exceed one manager page: "
            f"states={conv_bytes + ssm_bytes} page={manager_page_bytes}"
        )
    if placement is None:
        num_blocks = raw_nbytes // manager_page_bytes
        region_offset_bytes = 0
    else:
        if placement.region_bytes != manager_page_bytes:
            raise ManifestError(
                f"block-major region of {placement.region_bytes} bytes does "
                f"not match the manager page of {manager_page_bytes} bytes "
                f"for {layer_name}"
            )
        num_blocks = placement.num_blocks
        region_offset_bytes = placement.region_offset_bytes

    states: list[_PooledView] = []
    # The PR #106 pooled ABI places SSM first and conv immediately after it,
    # while the public/canonical manifest order remains conv then SSM.
    for shape, dtype, itemsize, state_bytes, offset_bytes in (
        (conv_shape, conv_dtype, conv_itemsize, conv_bytes, ssm_bytes),
        (ssm_shape, ssm_dtype, ssm_itemsize, ssm_bytes, 0),
    ):
        absolute_offset_bytes = pool_offset_bytes + region_offset_bytes + offset_bytes
        if manager_page_bytes % itemsize != 0 or absolute_offset_bytes % itemsize != 0:
            raise ManifestError(
                f"pooled GDN state for {layer_name} is not aligned to "
                f"dtype {dtype}: page={manager_page_bytes} "
                f"offset={absolute_offset_bytes}"
            )
        states.append(
            _PooledView(
                pool=pool,
                shape=(num_blocks, *shape),
                dtype=dtype,
                itemsize=itemsize,
                storage_offset_elems=absolute_offset_bytes // itemsize,
                nbytes=num_blocks * state_bytes,
            )
        )
    return states[0], states[1]


def _pooled_kda_regions(
    *,
    spec: Any,
    row_bytes: int,
    page_bytes: int,
) -> dict[str, tuple[int, tuple[RegionSpec, ...]]]:
    """Expose KDA's live state through Qwen's two state pool tags.

    Both logical pools reference the same unified page. Their pool bases make
    each live region start at byte zero, exactly like Qwen's ``gdn.ssm`` and
    ``gdn.conv`` pools; the only KDA-specific fact is that both regions are
    padded to complete packed rows. SSM padding can be omitted; convolution
    retains aligned, padded source-head shards in rank order. The KDA pool
    adapter restores logical tap/QKV/head order on load and reverses it on
    store, so each source shard transfers as one contiguous byte range.
    """
    shapes = tuple(getattr(spec, "shapes", ()))
    dtypes = tuple(getattr(spec, "dtypes", ()))
    if len(shapes) != 2 or len(dtypes) != 2:
        raise ManifestError("pooled KDA cache requires conv and SSM specs")
    conv_dtype, ssm_dtype = pooled_gdn_state_dtypes(dtypes)
    try:
        conv_bytes = math.prod(shapes[0]) * pooled_gdn_state_itemsize(conv_dtype)
        ssm_bytes = math.prod(shapes[1]) * pooled_gdn_state_itemsize(ssm_dtype)
        layout = derive_pooled_gdn_state_layout(
            ssm_bytes=ssm_bytes,
            conv_bytes=conv_bytes,
            token_bytes=row_bytes,
        )
    except ValueError as exc:
        raise ManifestError(str(exc)) from exc
    if layout.required_bytes > page_bytes:
        raise ManifestError(
            "KDA state exceeds its pooled page: "
            f"state={layout.required_bytes}, "
            f"page={page_bytes}"
        )
    if str(ssm_dtype) != "torch.float32" or row_bytes % 4:
        raise ManifestError("KDA transfer requires f32 SSM and word-aligned pool rows")
    return {
        TAG_GDN_SSM: (
            0,
            (RegionSpec("gdn_ssm", 0, ssm_bytes, ssm_bytes, 1),),
        ),
        TAG_GDN_CONV: (
            layout.ssm_tokens * row_bytes,
            (
                RegionSpec(
                    "kda_conv_rank_blocks", 0, row_bytes, row_bytes, layout.conv_tokens
                ),
            ),
        ),
    }


def _block_major_fa_view(
    *, pool: Any, spec: Any, layer_name: str, placement: _RegionPlacement
) -> _PooledView:
    """Describes one FA region of the merged block-major pool as a paged cache."""
    block_size = int(spec.block_size)
    itemsize = _element_size(pool)
    absolute_offset_bytes = _storage_offset_bytes(pool) + placement.region_offset_bytes
    if block_size <= 0 or placement.region_bytes % block_size != 0:
        raise ManifestError(
            f"block-major region of {placement.region_bytes} bytes for "
            f"{layer_name} is not {block_size} whole tokens"
        )
    if absolute_offset_bytes % itemsize != 0:
        raise ManifestError(
            f"block-major region of {layer_name} is not aligned to its "
            f"dtype: offset={absolute_offset_bytes} itemsize={itemsize}"
        )
    return _PooledView(
        pool=pool,
        shape=(placement.num_blocks, block_size),
        dtype=pool.dtype,
        itemsize=itemsize,
        storage_offset_elems=absolute_offset_bytes // itemsize,
        nbytes=placement.num_blocks * placement.region_bytes,
    )


class _StorageTable:
    """Ordered, pointer-deduplicated storage list."""

    def __init__(self) -> None:
        self.storages: list[Any] = []
        self._index_by_ptr: dict[int, int] = {}

    def index_for(self, tensor: Any) -> int:
        ptr = _storage_ptr(tensor)
        if ptr is None:
            ptr = id(tensor)
        index = self._index_by_ptr.get(ptr)
        if index is None:
            index = len(self.storages)
            self.storages.append(tensor)
            self._index_by_ptr[ptr] = index
        return index


def _binding_for(
    typed_tensors: Sequence[tuple[str, Any]], raw_tensors: Sequence[Any]
) -> tuple[str, dict[int, int]]:
    """Returns (binding, {typed position -> raw index}) after consistency
    checks."""
    raw_index_by_pos: dict[int, int] = {}
    for pos, (_, tensor) in enumerate(typed_tensors):
        raw_index = _raw_index_for(tensor, raw_tensors)
        if raw_index is not None:
            raw_index_by_pos[pos] = raw_index
    if not raw_index_by_pos:
        return BINDING_PRIVATE_TYPED, {}
    if len(raw_index_by_pos) == len(typed_tensors):
        return BINDING_ALIASED_RAW, raw_index_by_pos
    aliased = [typed_tensors[pos][0] for pos in sorted(raw_index_by_pos)]
    private = [
        name
        for pos, (name, _) in enumerate(typed_tensors)
        if pos not in raw_index_by_pos
    ]
    raise ManifestError(
        "mixed KV cache binding: some typed caches alias raw storage "
        f"({aliased[:3]}…) while others are private ({private[:3]}…)"
    )


class FaLayoutHook:
    """How the FA cache tensor's shape maps to tokens and live regions.

    The default (token-major ``[pages, page_tokens, groups, packing,
    head_dim]``) is implemented inline by ``build_qwen35_pool_manifest``;
    other resident layouts (``raiden/seq_on_lane.py``) pass an object with
    these two methods. Kept deliberately tiny: the manifest builder stays
    layout-neutral everywhere else.
    """

    name = "head-along-sublane"

    def total_tokens(self, shape: Sequence[int]) -> int:
        raise NotImplementedError

    def regions(
        self,
        *,
        block_size_tokens: int,
        shape: Sequence[int],
        nbytes: int,
        num_kv_heads: int,
        head_size: int,
        itemsize: int,
    ) -> tuple[RegionSpec, ...]:
        raise NotImplementedError


def build_qwen35_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_groups: Sequence[Any],
    raw_tensors: Sequence[Any],
    gdn_geometry: GdnHeadGeometry,
    mamba_group_ordinal_by_layer: Mapping[str, int] | None = None,
    per_layer_tags: bool = False,
    fa_layout: FaLayoutHook | None = None,
    block_major: BlockMajorPoolLayout | None = None,
    layer_index_by_name: Mapping[str, int] | None = None,
) -> PoolManifest:
    """Builds the canonical pool manifest from the live materialization.

    Canonical pool order (must match on both transfer peers because pool
    indices travel on the wire): model layer order; within a GDN layer, conv
    before ssm.

    ``per_layer_tags`` suffixes every tag with the layer index
    (``fa.l3``, ``gdn.conv.g0.l0`` ...) so pools pair up by layer: a
    pipeline-parallel producer registers only its own layers, and the
    controller matches each of them to the same layer on the destination.

    ``layer_index_by_name`` overrides the layer index parsed from a cache's
    name. An MTP draft layer (``mtp.layers.0``) is given an index after the
    target's layers, so it orders and tags after them instead of colliding
    with the target's layer of the same local index.

    ``mamba_group_ordinal_by_layer`` (opt-in, state-reshard deployments):
    suffixes GDN pool tags with the layer's mamba kv-cache-group ordinal
    (``gdn.conv.g0`` ...). Each group has its own block table, so state
    transfers must address slots per group; the suffix is pure vLLM policy —
    raiden keeps treating tags as opaque. Both peers must configure it
    identically (enforced by the manifest identity check at plan time).


    ``block_major`` specifies the merged pool geometry when block-major
    unified allocation is active; all layer caches must alias the single raw
    pool, and each layer's manifest entry is anchored to its region offset
    within the block row.
    """
    if block_major is not None and len(raw_tensors) != 1:
        raise ManifestError(
            "the block-major pool manifest describes exactly one raw pool: "
            f"got {len(raw_tensors)}"
        )

    # Flatten to (pool key, typed/logical tensor) in canonical order.
    flat: list[tuple[str, str, Any]] = []  # (tag, layer_name, tensor)
    for layer_name in _ordered_layers(named_kv_caches, layer_index_by_name):
        cache = named_kv_caches[layer_name]
        placement = None
        if block_major is not None:
            placement = _region_placement(block_major, raw_tensors[0], layer_name)
        if isinstance(cache, (list, tuple)):
            if len(cache) == 1:
                spec = _group_spec_for_layer(kv_cache_groups, layer_name)
                states = _pooled_gdn_state_views(
                    pool=cache[0],
                    spec=spec,
                    raw_tensors=raw_tensors,
                    layer_name=layer_name,
                    gdn_geometry=gdn_geometry,
                    placement=placement,
                )
            elif len(cache) == 2:
                if placement is not None:
                    raise ManifestError(
                        f"GDN layer {layer_name} must expose the block-major "
                        "pool, not private (conv, ssm) states"
                    )
                states = cache
            else:
                raise ManifestError(
                    f"GDN layer {layer_name} must have a unified pool or "
                    f"(conv, ssm) states: "
                    f"got {len(cache)}"
                )
            suffix = _state_tag_suffix(layer_name, mamba_group_ordinal_by_layer)
            flat.append((TAG_GDN_CONV + suffix, layer_name, states[0]))
            flat.append((TAG_GDN_SSM + suffix, layer_name, states[1]))
        elif placement is not None:
            if _raw_index_for(cache, raw_tensors) != 0:
                raise ManifestError(
                    f"full-attention cache {layer_name} must alias the block-major pool"
                )
            spec = _group_spec_for_layer(kv_cache_groups, layer_name)
            flat.append(
                (
                    TAG_FA,
                    layer_name,
                    _block_major_fa_view(
                        pool=cache,
                        spec=spec,
                        layer_name=layer_name,
                        placement=placement,
                    ),
                )
            )
        else:
            flat.append((TAG_FA, layer_name, cache))
    if per_layer_tags:
        tagged = []
        for tag, layer_name, tensor in flat:
            layer_index = _pool_layer_index(layer_name, layer_index_by_name)
            if layer_index is None:
                raise ManifestError(
                    f"per-layer pool tags need a layer index in {layer_name}"
                )
            tagged.append((layer_tag(tag, layer_index), layer_name, tensor))
        flat = tagged

    entries: list[tuple[Any, PoolEntry]] = []
    for tag, layer_name, tensor in flat:
        nbytes = _nbytes(tensor)
        shape = tuple(int(dim) for dim in getattr(tensor, "shape", ()))
        itemsize = _element_size(tensor)
        dtype_tag = _dtype_tag(tensor)
        if class_tag(tag) == TAG_FA:
            spec = _group_spec_for_layer(kv_cache_groups, layer_name)
            block_size = int(spec.block_size)
            num_kv_heads = int(spec.num_kv_heads)
            head_size = int(spec.head_size)
            if len(shape) < 2:
                raise ManifestError(
                    f"full-attention cache {layer_name} needs a paged shape: "
                    f"got {shape}"
                )
            if fa_layout is not None:
                total_tokens = int(fa_layout.total_tokens(shape))
            else:
                total_tokens = shape[0] * shape[1]
            if total_tokens % block_size != 0:
                raise ManifestError(
                    f"full-attention cache {layer_name} token capacity "
                    f"{total_tokens} is not divisible by the logical block "
                    f"size {block_size}"
                )
            num_blocks = total_tokens // block_size
            if nbytes % total_tokens != 0:
                raise ManifestError(
                    f"full-attention cache {layer_name} nbytes {nbytes} is "
                    f"not divisible by token capacity {total_tokens}"
                )
            token_stride = nbytes // total_tokens
            live_stride = nbytes // num_blocks
            if fa_layout is not None:
                regions = tuple(
                    fa_layout.regions(
                        block_size_tokens=block_size,
                        shape=shape,
                        nbytes=nbytes,
                        num_kv_heads=num_kv_heads,
                        head_size=head_size,
                        itemsize=itemsize,
                    )
                )
            else:
                regions = _fa_regions(
                    block_size_tokens=block_size,
                    token_stride_bytes=token_stride,
                    num_kv_heads=num_kv_heads,
                    head_size=head_size,
                    itemsize=itemsize,
                )
        else:
            if not shape:
                raise ManifestError(f"GDN state {layer_name} has no shape")
            num_blocks = shape[0]
            if num_blocks <= 0 or nbytes % num_blocks != 0:
                raise ManifestError(
                    f"GDN state {layer_name} nbytes {nbytes} is not "
                    f"divisible by num_blocks {num_blocks}"
                )
            live_stride = nbytes // num_blocks
            if class_tag(tag).startswith(TAG_GDN_CONV):
                regions = _gdn_conv_regions(
                    conv_shape=shape, itemsize=itemsize, geometry=gdn_geometry
                )
            else:
                regions = _gdn_ssm_regions(ssm_shape=shape, itemsize=itemsize)

        entries.append(
            (
                tensor,
                PoolEntry(
                    tag=tag,
                    layer_name=layer_name,
                    storage_index=-1,
                    base_offset_bytes=0,
                    block_stride_bytes=live_stride,
                    num_blocks=num_blocks,
                    regions=regions,
                    dtype_tag=dtype_tag,
                ),
            )
        )
    return _bind_pool_manifest(entries, raw_tensors)


# KV dtypes the Kimi pool is admitted with. The KDA state regions keep their
# own dtypes inside the pool (gdn_pool_layout), whichever of these it has.
_KIMI_POOL_DTYPE_TAGS = frozenset({"bfloat16", "float8_e4m3fn"})


def build_kimi_k3_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_groups: Sequence[Any],
    raw_tensors: Sequence[Any],
    mamba_group_ordinal_by_layer: Mapping[str, int] | None = None,
) -> PoolManifest:
    """Describe K3's packed MLA/KDA rows using the shared hybrid pool tags.

    Only the layout differs from Qwen: storage binding, pool admission and
    Stage-3 transfers all use the same model-independent machinery.
    """
    entries: list[tuple[Any, PoolEntry]] = []
    for layer_name in _ordered_layers(named_kv_caches):
        cache = named_kv_caches[layer_name]
        is_state = isinstance(cache, (list, tuple))
        if is_state and len(cache) != 1:
            raise ManifestError(
                f"Kimi state layer {layer_name} must expose one unified pool, "
                f"got {len(cache)} tensors"
            )
        tensor = cache[0] if is_state else cache
        shape = tuple(int(dim) for dim in tensor.shape)
        spec = _group_spec_for_layer(kv_cache_groups, layer_name)
        page_bytes = int(spec.page_size_bytes)
        dtype_tag = _dtype_tag(tensor)
        if len(shape) != 4 or dtype_tag not in _KIMI_POOL_DTYPE_TAGS:
            raise ManifestError(
                f"Kimi cache {layer_name} must be bf16 or fp8 "
                f"[blocks, rows, packing, width], got {dtype_tag} {shape}"
            )
        num_blocks, rows, packing, width = shape
        # The packing axis fills one 32-bit word, so a packed row is
        # 4 * width bytes for either dtype and only its token count differs.
        if min(shape) <= 0 or packing * _element_size(tensor) != 4:
            raise ManifestError(
                f"Kimi cache {layer_name} has invalid packed-row geometry"
            )
        declared_block_size = getattr(spec, "block_size", None)
        # Attention blocks count stored tokens. A Mamba block describes a
        # logical sequence interval, not the row capacity of its state page.
        # Validate state capacity through page bytes and _pooled_kda_regions.
        if (
            not is_state
            and declared_block_size is not None
            and int(declared_block_size) != rows * packing
        ):
            raise ManifestError(
                f"Kimi cache {layer_name} block size does not match its rows"
            )
        row_bytes = packing * width * _element_size(tensor)
        if page_bytes != rows * row_bytes or _nbytes(tensor) != num_blocks * page_bytes:
            raise ManifestError(
                f"Kimi cache {layer_name} page bytes {page_bytes} do not "
                "match its packed-row stride"
            )
        if is_state:
            layouts = _pooled_kda_regions(
                spec=spec, row_bytes=row_bytes, page_bytes=page_bytes
            )
            suffix = _state_tag_suffix(layer_name, mamba_group_ordinal_by_layer)
            tags = (TAG_GDN_CONV, TAG_GDN_SSM)
        else:
            layouts = {
                TAG_FA: (0, (RegionSpec("fa_rows", 0, row_bytes, row_bytes, rows),))
            }
            suffix = ""
            tags = (TAG_FA,)
        for tag in tags:
            offset, regions = layouts[tag]
            entries.append(
                (
                    tensor,
                    PoolEntry(
                        tag=tag + suffix,
                        layer_name=layer_name,
                        storage_index=-1,
                        base_offset_bytes=offset,
                        block_stride_bytes=page_bytes,
                        num_blocks=num_blocks,
                        regions=regions,
                        dtype_tag=_dtype_tag(tensor),
                    ),
                )
            )
    return _bind_pool_manifest(entries, raw_tensors)


def _pool_layer_index(
    layer_name: str, layer_index_by_name: Mapping[str, int] | None
) -> int | None:
    if layer_index_by_name and layer_name in layer_index_by_name:
        return int(layer_index_by_name[layer_name])
    return layer_index_from_name(layer_name)


def _ordered_layers(
    named_kv_caches: Mapping[str, Any],
    layer_index_by_name: Mapping[str, int] | None = None,
) -> list[str]:
    if not named_kv_caches:
        raise ManifestError("named_kv_caches is empty")
    return sorted(
        named_kv_caches,
        key=lambda name: (
            _pool_layer_index(name, layer_index_by_name) is None,
            _pool_layer_index(name, layer_index_by_name) or 0,
            str(name),
        ),
    )


def _state_tag_suffix(layer_name: str, group_ordinals: Mapping[str, int] | None) -> str:
    if group_ordinals is None:
        return ""
    ordinal = group_ordinals.get(layer_name)
    if ordinal is None:
        raise ManifestError(f"GDN layer {layer_name} has no mamba group ordinal")
    return f".g{int(ordinal)}"


def _bind_pool_manifest(
    entries: Sequence[tuple[Any, PoolEntry]], raw_tensors: Sequence[Any]
) -> PoolManifest:
    """Resolve logical pool layouts to live storages and validate page bounds."""
    binding, raw_index_by_pos = _binding_for(
        [(entry.layer_name, tensor) for tensor, entry in entries], raw_tensors
    )
    storages = _StorageTable()
    pools = []
    for pos, (tensor, entry) in enumerate(entries):
        layer_name = entry.layer_name
        num_blocks = entry.num_blocks
        if binding == BINDING_PRIVATE_TYPED:
            storage_index = storages.index_for(tensor)
            base_offset = 0
            stride = entry.block_stride_bytes
        else:
            raw = raw_tensors[raw_index_by_pos[pos]]
            storage_index = storages.index_for(raw)
            raw_nbytes = _nbytes(raw)
            if raw_nbytes % num_blocks != 0:
                raise ManifestError(
                    f"raw storage bytes {raw_nbytes} are not divisible by "
                    f"num_blocks {num_blocks} for {layer_name}"
                )
            stride = raw_nbytes // num_blocks
            base_offset = _storage_offset_bytes(tensor) - _storage_offset_bytes(raw)
            if base_offset < 0 or base_offset >= stride:
                raise ManifestError(
                    f"typed cache {layer_name} offset {base_offset} is "
                    f"outside one raw page of {stride} bytes"
                )

        base_offset += entry.base_offset_bytes

        last_live_byte = base_offset + max(
            region.extent_end_bytes for region in entry.regions
        )
        if last_live_byte > stride:
            raise ManifestError(
                f"logical cache {layer_name} extends through byte "
                f"{last_live_byte}, beyond its physical page of {stride} "
                "bytes"
            )

        pools.append(
            dataclasses.replace(
                entry,
                storage_index=storage_index,
                base_offset_bytes=base_offset,
                block_stride_bytes=stride,
            )
        )

    manifest = PoolManifest(binding=binding, storages=storages.storages, pools=pools)
    # All pools must agree on the block count: the vLLM BlockPool hands out
    # one global block-id space across groups.
    block_counts = {pool.num_blocks for pool in manifest.pools}
    if len(block_counts) != 1:
        raise ManifestError(f"pools disagree on num_blocks: {sorted(block_counts)}")
    manifest.geometry_by_tag()
    return manifest


def materialize_storages(manifest: PoolManifest) -> None:
    """Forces device-buffer materialization of every manifest storage.

    torch_tpu tensors created with ``torch.empty`` can carry no materialized
    device buffer until first use;
    wrapping such a tensor in a raiden manager hangs its constructor
    (AwaitBuffer never resolves). A one-block read materializes the buffer
    without touching cache contents.

    Note the flip side: the raiden manager pins the storages' *current*
    device buffers. Torch-level ops that swap a tensor's buffer (e.g. eager
    ``copy_``) after admission leave the manager reading stale storage. The
    model's cache-update kernels write in place, so admission at
    register_runner time is safe; do not rebind typed caches afterwards.
    """
    for storage in manifest.storages:
        if hasattr(storage, "cpu"):
            try:  # noqa: SIM105 (non-torch test fakes)
                storage[:1].cpu()
            except Exception:  # pragma: no cover - non-torch fakes  # noqa: S110
                pass


def verify_storage_binding(
    manifest: PoolManifest,
    named_kv_caches: Mapping[str, Any],
    raw_tensors: Sequence[Any],
) -> int:
    """The dead-storage check (hard fail).

    The storages referenced by the manifest must exactly cover the typed KV
    caches bound into the forward context — for ``private_typed`` they must BE
    those tensors (and never the raw unified pages); for ``aliased_raw`` every
    typed cache must resolve into a referenced raw storage.

    Returns the number of verified pool storages for logging.
    """
    typed_ptrs: set[int] = set()
    for cache in named_kv_caches.values():
        tensors = cache if isinstance(cache, (list, tuple)) else (cache,)
        for tensor in tensors:
            ptr = _storage_ptr(tensor)
            if ptr is not None:
                typed_ptrs.add(ptr)
    raw_ptrs = {
        ptr for ptr in (_storage_ptr(raw) for raw in raw_tensors) if ptr is not None
    }
    storage_ptrs = {
        ptr
        for ptr in (_storage_ptr(storage) for storage in manifest.storages)
        if ptr is not None
    }

    if manifest.binding == BINDING_PRIVATE_TYPED:
        dead = storage_ptrs & raw_ptrs
        if dead:
            raise DeadStorageError(
                "pool storages reference raw unified pages while the typed "
                "KV caches are private tensors — the kernels never touch "
                f"those bytes ({len(dead)} storages)."
            )
        if storage_ptrs != typed_ptrs:
            missing = len(typed_ptrs - storage_ptrs)
            extra = len(storage_ptrs - typed_ptrs)
            raise DeadStorageError(
                "pool storages do not match the typed KV cache storages: "
                f"{missing} typed storages unreferenced, {extra} pool "
                "storages unknown"
            )
    else:
        if not storage_ptrs <= raw_ptrs:
            raise DeadStorageError(
                "aliased_raw pool storages must be raw unified tensors"
            )
        if not typed_ptrs <= raw_ptrs:
            raise DeadStorageError(
                "aliased_raw binding requires every typed KV cache to share "
                "raw unified storage"
            )
    return len(manifest.storages)


_GLM_REGION_NAMES = {
    TAG_MLA_NOPE: "mla_nope_rows",
    TAG_MLA_ROPE: "mla_rope_rows",
    TAG_DSA_IDX: "dsa_rows",
}


def _glm_row_region(
    tag: str, *, row_bytes: int, num_rows: int
) -> tuple[RegionSpec, ...]:
    """One dense region of whole packed rows covering the full page."""
    return (
        RegionSpec(
            name=_GLM_REGION_NAMES[tag],
            offset_bytes=0,
            stride_bytes=row_bytes,
            unit_bytes=row_bytes,
            num_units=num_rows,
            units_per_stride=1,
        ),
    )


def build_glm_mla_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    raw_tensors: Sequence[Any],
    block_size_tokens: int,
    per_layer_tags: bool = False,
) -> PoolManifest:
    """Builds the Pool Manifest for GLM MLA models.

    Per-layer TP-replicated cache classes: the split sparse MLA latent
    (nope, rope) tensor pair plus the DSA indexer K cache  (TAG_DSA_IDX).
    The packed [blocks, rows, packing, width] layout is declared as
    row-granular regions; a nope cache carries one row per token,
    every other class packs `packing` tokens per row.

    ``per_layer_tags`` appends the layer index to every tag (``mla.nope.l3``)
    so a pipeline stage, which holds only some layers, sends each layer's
    cache to the same layer on the destination.
    """
    if block_size_tokens <= 0:
        raise ManifestError("block_size_tokens must be positive")
    flat: list[tuple[str, str, str, Any]] = []
    for layer_name in sorted(named_kv_caches):
        cache = named_kv_caches[layer_name]
        if isinstance(cache, (list, tuple)):
            if len(cache) != 2:
                raise ManifestError(
                    f"GLM MLA admission expects (nope, rope) cache pairs; "
                    f"layer {layer_name} has a {len(cache)}-tuple"
                )
            nope, rope = cache
            flat.append((TAG_MLA_NOPE, layer_name, _dtype_tag(nope), nope))
            flat.append((TAG_MLA_ROPE, layer_name, _dtype_tag(rope), rope))
            continue
        dtype_tag = _dtype_tag(cache)
        flat.append((TAG_DSA_IDX, layer_name, dtype_tag, cache))
    if not any(tag == TAG_MLA_NOPE for tag, _, _, _ in flat):
        raise ManifestError("GLM MLA admission found no latent (mla.nope) caches")
    if per_layer_tags:
        tagged = []
        for tag, layer_name, dtype_tag, tensor in flat:
            layer_index = layer_index_from_name(layer_name)
            if layer_index is None:
                raise ManifestError(
                    f"per-layer pool tags need a layer index in {layer_name}"
                )
            tagged.append((layer_tag(tag, layer_index), layer_name, dtype_tag, tensor))
        flat = tagged

    binding, _ = _binding_for(
        [(layer_name, tensor) for _, layer_name, _, tensor in flat], raw_tensors
    )
    if binding != BINDING_PRIVATE_TYPED:
        raise ManifestError(
            "GLM MLA admission requires private typed cache tensors; got "
            f"binding {binding!r}"
        )

    storages = _StorageTable()
    pools: list[PoolEntry] = []
    for tag, layer_name, dtype_tag, tensor in flat:
        nbytes = _nbytes(tensor)
        shape = tuple(int(dim) for dim in getattr(tensor, "shape", ()))
        itemsize = _element_size(tensor)
        if len(shape) == 4:
            num_blocks, rows, packing, width = shape
            tokens_per_row = packing
        elif (
            len(shape) == 3
            and itemsize == 4
            and class_tag(tag) in (TAG_MLA_NOPE, TAG_MLA_ROPE)
        ):
            num_blocks, rows, width = shape
            packing = 1
            tokens_per_row = block_size_tokens // rows if rows > 0 else 0
        else:
            raise ManifestError(
                f"cache {layer_name} must be [blocks, rows, packing, width] "
                "(or a SparseCore uint32 [blocks, rows, words] MLA cache): "
                f"got shape {shape}"
            )
        if num_blocks <= 0 or nbytes % num_blocks != 0:
            raise ManifestError(
                f"cache {layer_name} nbytes {nbytes} is not divisible by "
                f"num_blocks {num_blocks}"
            )
        live_stride = nbytes // num_blocks
        if class_tag(tag) == TAG_MLA_NOPE:
            # One packed row per token in the nope layout.
            if rows != block_size_tokens:
                raise ManifestError(
                    f"cache {layer_name} nope rows {rows} do not match the "
                    f"KV block size {block_size_tokens}"
                )
        elif rows * tokens_per_row != block_size_tokens:
            raise ManifestError(
                f"cache {layer_name} rows*packing {rows}*{tokens_per_row} does not "
                f"match the KV block size {block_size_tokens}"
            )
        # The packing axis must fill one 32-bit word (see the layout
        # fingerprint's tile assertion).
        if packing * itemsize != 4:
            raise ManifestError(
                f"cache {layer_name} packing {packing} does not fill one "
                f"32-bit word at itemsize {itemsize}"
            )
        if width % 128:
            raise ManifestError(f"cache {layer_name} width {width} is not lane-aligned")
        row_bytes = packing * width * itemsize
        if live_stride != rows * row_bytes:
            raise ManifestError(
                f"cache {layer_name} block stride {live_stride} does not "
                f"match {rows} rows of {row_bytes} bytes"
            )
        pools.append(
            PoolEntry(
                tag=tag,
                layer_name=layer_name,
                storage_index=storages.index_for(tensor),
                base_offset_bytes=0,
                block_stride_bytes=live_stride,
                num_blocks=num_blocks,
                regions=_glm_row_region(
                    class_tag(tag), row_bytes=row_bytes, num_rows=rows
                ),
                dtype_tag=dtype_tag,
            )
        )

    manifest = PoolManifest(binding=binding, storages=storages.storages, pools=pools)
    block_counts = {pool.num_blocks for pool in manifest.pools}
    if len(block_counts) != 1:
        raise ManifestError(f"pools disagree on num_blocks: {sorted(block_counts)}")
    manifest.geometry_by_tag()  # raises on per-tag geometry divergence
    return manifest


# ---------------------------------------------------------------------------
# DeepSeek-V4.
# ---------------------------------------------------------------------------

# Layer-name conventions, mirroring TPUModelRunner's DSv4 constants. They are
# duplicated rather than imported because this module must stay deviceless.
DSV4_STATE_CACHE_SUFFIX = ".compressor.state_cache"
DSV4_INDEXER_CACHE_SUFFIX = ".indexer.k_cache"
DSV4_CSA_COMPRESS_RATIO = 4
DSV4_IDX_SAL_ROWS = 33

_DSV4_STATE_TAG_BY_KV_TAG = {
    TAG_DSV4_CSA_NOPE: TAG_DSV4_STATE_CSA,
    TAG_DSV4_IDX: TAG_DSV4_STATE_IDX,
    TAG_DSV4_HCA: TAG_DSV4_STATE_HCA,
}


def dsv4_compressed_kv_layer_name(state_cache_name: str) -> str:
    """`<...>.attn.compressor.state_cache` -> `<...>.attn`, and the indexer's
    -> `<...>.indexer.k_cache`. Mirrors `DeepseekCompressor.k_cache_prefix`."""
    if not state_cache_name.endswith(DSV4_STATE_CACHE_SUFFIX):
        raise ManifestError(
            f"DSv4 compressor state cache {state_cache_name!r} does not end "
            f"with {DSV4_STATE_CACHE_SUFFIX!r}, so its compressed-KV layer "
            "cannot be derived"
        )
    base = state_cache_name[: -len(DSV4_STATE_CACHE_SUFFIX)]
    return base + ".k_cache" if base.endswith(".indexer") else base


def _dsv4_row_region(*, row_bytes: int, num_rows: int) -> tuple[RegionSpec, ...]:
    """One dense region of whole packed rows covering the full page."""
    return (
        RegionSpec(
            name="dsv4_rows",
            offset_bytes=0,
            stride_bytes=row_bytes,
            unit_bytes=row_bytes,
            num_units=num_rows,
            units_per_stride=1,
        ),
    )


def _dsv4_layer_spec(group_spec: Any, layer_name: str) -> Any:
    """The per-layer spec behind a DSv4 cache group.

    The group's spec is a `UniformTypeKVCacheSpecs` wrapper whose `block_size`
    is the uncompressed page and which has no `tokens_per_state`, so reading
    role geometry off it reports every layer as an uncompressed HCA page.
    `TPUModelRunner._per_layer_spec` unwraps the same way before allocating.
    """
    specs = getattr(group_spec, "kv_cache_specs", None)
    if specs is None:
        return group_spec
    try:
        return specs[layer_name]
    except KeyError:
        raise ManifestError(
            f"DSv4 layer {layer_name} is not in its own cache group's "
            f"spec map (has {sorted(specs)})"
        ) from None


def _dsv4_spec_field(spec: Any, field: str, layer_name: str) -> int:
    """One geometry field off a per-layer spec, or a hard failure.

    Never default these. vLLM renames KV cache spec fields, and a default
    turns a rename into a plausible wrong number instead of an error.
    """
    value = getattr(spec, field, None)
    if value is None:
        raise ManifestError(
            f"DSv4 layer {layer_name} spec {type(spec).__name__} has no "
            f"`{field}`; vLLM renamed it and pool_manifest needs updating"
        )
    return int(value)


def _dsv4_num_states(spec: Any, layer_name: str) -> int:
    """Compressed states per page (`T` in the runner's allocation table).

    The same field `_initialize_ds_v4_kv_cache` sizes the arrays from.
    """
    return _dsv4_spec_field(spec, "num_states", layer_name)


def _dsv4_kv_tag(layer_name: str, spec: Any) -> str:
    """The compressed-KV role of an MLA layer (CSA reports its NoPE tag)."""
    if layer_name.endswith(DSV4_INDEXER_CACHE_SUFFIX):
        return TAG_DSV4_IDX
    if (
        _dsv4_spec_field(spec, "tokens_per_state", layer_name)
        == DSV4_CSA_COMPRESS_RATIO
    ):
        return TAG_DSV4_CSA_NOPE
    return TAG_DSV4_HCA


class Dsv4LayerEntry(NamedTuple):
    """One layer's claim on one array, which is what a pool is built from.

    Layers and arrays are not one-to-one. A CSA layer binds a `(nope, rope)`
    pair and yields two entries; an overlaid SWA or compressor-state layer owns
    no memory of its own and yields one entry naming the array it sits on.
    `group_index` says whose block table addresses those pages, so two entries
    on one array with different indices are the aliasing case.
    """

    # Role tag without the `.g{index}` suffix, e.g. `dsv4.csa.nope`.
    tag_base: str
    layer_name: str
    group_index: int
    array: Any


def _dsv4_classify(
    kv_cache_groups: Sequence[Any],
    named_kv_caches: Mapping[str, Any],
) -> list[Dsv4LayerEntry]:
    """Split DSv4's layers into one `Dsv4LayerEntry` per (layer, array).

    Mirrors `TPUModelRunner._classify_ds_v4_layers` and the overlay plan it
    feeds. Iteration is in cache-group order, then declared layer order, so
    both transfer peers build the same pool list.
    """
    kv_tag_by_layer: dict[str, str] = {}
    for group in kv_cache_groups:
        for layer_name in group.layer_names:
            if layer_name.endswith(DSV4_STATE_CACHE_SUFFIX):
                continue
            if "swa_cache" in layer_name:
                continue
            kv_tag_by_layer[layer_name] = _dsv4_kv_tag(
                layer_name, _dsv4_layer_spec(group.kv_cache_spec, layer_name)
            )

    entries: list[Dsv4LayerEntry] = []
    for group_index, group in enumerate(kv_cache_groups):
        for layer_name in group.layer_names:
            cache = named_kv_caches.get(layer_name)
            if cache is None:
                raise ManifestError(
                    f"DSv4 layer {layer_name} has no allocated KV cache"
                )
            arrays = tuple(cache) if isinstance(cache, tuple) else (cache,)
            if layer_name.endswith(DSV4_STATE_CACHE_SUFFIX):
                kv_layer = dsv4_compressed_kv_layer_name(layer_name)
                kv_tag = kv_tag_by_layer.get(kv_layer)
                if kv_tag is None:
                    raise ManifestError(
                        f"DSv4 state cache {layer_name} names a compressed-KV "
                        f"layer {kv_layer} that is not an MLA cache"
                    )
                # CSA states are overlaid on the `(nope, rope)` pair, but in
                # overlap mode the compressor writes state rows through NoPE
                # only. The RoPE array holds no state, so do not send one.
                entries.append(
                    Dsv4LayerEntry(
                        _DSV4_STATE_TAG_BY_KV_TAG[kv_tag],
                        layer_name,
                        group_index,
                        arrays[0],
                    )
                )
            elif "swa_cache" in layer_name:
                entries.append(
                    Dsv4LayerEntry(TAG_DSV4_SWA, layer_name, group_index, arrays[0])
                )
            else:
                kv_tag = kv_tag_by_layer[layer_name]
                if kv_tag == TAG_DSV4_CSA_NOPE:
                    if len(arrays) != 2:
                        raise ManifestError(
                            f"DSv4 CSA layer {layer_name} must bind a "
                            f"(nope, rope) pair; got {len(arrays)} array(s)"
                        )
                    entries.append(
                        Dsv4LayerEntry(
                            TAG_DSV4_CSA_NOPE, layer_name, group_index, arrays[0]
                        )
                    )
                    entries.append(
                        Dsv4LayerEntry(
                            TAG_DSV4_CSA_ROPE, layer_name, group_index, arrays[1]
                        )
                    )
                else:
                    if len(arrays) != 1:
                        raise ManifestError(
                            f"DSv4 layer {layer_name} ({kv_tag}) must bind a "
                            f"single array; got {len(arrays)}"
                        )
                    entries.append(
                        Dsv4LayerEntry(kv_tag, layer_name, group_index, arrays[0])
                    )
                _dsv4_check_role_rows(
                    kv_tag,
                    layer_name,
                    _dsv4_layer_spec(group.kv_cache_spec, layer_name),
                    arrays,
                )
    return entries


def _dsv4_check_role_rows(
    kv_tag: str, layer_name: str, spec: Any, arrays: Sequence[Any]
) -> None:
    """Row counts must match the runner's per-role allocation table."""
    tokens = _dsv4_num_states(spec, layer_name)
    if kv_tag == TAG_DSV4_CSA_NOPE:
        expected = {"nope": tokens, "rope": tokens // DSV4_CSA_COMPRESS_RATIO}
    elif kv_tag == TAG_DSV4_IDX:
        expected = {"k_cache": DSV4_IDX_SAL_ROWS}
    else:
        expected = {"latents": tokens * 2}
    for (role, rows), array in zip(expected.items(), arrays):
        shape = tuple(int(dim) for dim in getattr(array, "shape", ()))
        if len(shape) in (3, 4) and shape[1] != rows:
            raise ManifestError(
                f"DSv4 {kv_tag} layer {layer_name} array {role} has "
                f"{shape[1]} rows; the {tokens}-token page needs {rows}"
            )


def build_dsv4_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_groups: Sequence[Any],
    raw_tensors: Sequence[Any],
) -> PoolManifest:
    """Builds the Pool Manifest for DeepSeek-V4, one pool per (layer, array).

    DSv4's caches alias: an SWA cache sits on a CSA NoPE array, a compressor
    state on its own compressed-KV array, both at byte offset 0. Only the
    allocator never giving one block ID to two cache groups keeps them apart,
    and Raiden cannot see that. So a tag names its group, and a byte-span
    registration always addresses the pages of one block table.

    DESIGN_DSV4_PD.md defines layer, array, cache group, pool and tag.
    """
    if not named_kv_caches:
        raise ManifestError("named_kv_caches is empty")
    if not kv_cache_groups:
        raise ManifestError("DSv4 admission needs at least one KV cache group")

    entries = _dsv4_classify(kv_cache_groups, named_kv_caches)

    binding, _ = _binding_for(
        [(entry.layer_name, entry.array) for entry in entries], raw_tensors
    )
    if binding != BINDING_PRIVATE_TYPED:
        raise ManifestError(
            "DSv4 admission requires private typed cache tensors; got "
            f"binding {binding!r}"
        )

    storages = _StorageTable()
    pools: list[PoolEntry] = []
    # storage index -> (group index, layer name) of the pool that claimed it.
    claimed_by_group: dict[tuple[int, int], str] = {}
    for tag_base, layer_name, group_index, array in entries:
        dtype_tag = _dtype_tag(array)
        shape = tuple(int(dim) for dim in getattr(array, "shape", ()))
        if dtype_tag == "int32" and len(shape) == 3:
            # CSA NoPE/RoPE and their overlays are int32 word rows (see
            # `csa_cache_layout`): a packing-1 row of the same 512 bytes.
            shape = (shape[0], shape[1], 1, shape[2])
        elif dtype_tag != "uint8":
            raise ManifestError(
                f"DSv4 cache {layer_name} ({tag_base}) must be uint8; got {dtype_tag}"
            )
        if len(shape) != 4:
            raise ManifestError(
                f"DSv4 cache {layer_name} ({tag_base}) must be "
                f"[blocks, rows, packing, width]: got shape {shape}"
            )
        num_blocks, rows, packing, width = shape
        itemsize = _element_size(array)
        nbytes = _nbytes(array)
        if num_blocks <= 0 or nbytes % num_blocks != 0:
            raise ManifestError(
                f"DSv4 cache {layer_name} nbytes {nbytes} is not divisible by "
                f"num_blocks {num_blocks}"
            )
        block_stride = nbytes // num_blocks
        # The packing axis must fill one 32-bit word (see the layout
        # fingerprint's tile assertion).
        if packing * itemsize != 4:
            raise ManifestError(
                f"DSv4 cache {layer_name} packing {packing} does not fill one "
                f"32-bit word at itemsize {itemsize}"
            )
        if width % 128:
            raise ManifestError(
                f"DSv4 cache {layer_name} width {width} is not lane-aligned"
            )
        row_bytes = packing * width * itemsize
        if block_stride != rows * row_bytes:
            raise ManifestError(
                f"DSv4 cache {layer_name} block stride {block_stride} does "
                f"not match {rows} rows of {row_bytes} bytes"
            )

        storage_index = storages.index_for(array)
        claim = (group_index, storage_index)
        if claim in claimed_by_group:
            raise ManifestError(
                f"DSv4 layers {claimed_by_group[claim]} and {layer_name} "
                f"share an array inside kv cache group {group_index}; layers of "
                "one group share a block table, so they would overwrite each "
                "other's pages"
            )
        claimed_by_group[claim] = layer_name

        pools.append(
            PoolEntry(
                tag=dsv4_group_tag(tag_base, group_index),
                layer_name=layer_name,
                storage_index=storage_index,
                base_offset_bytes=0,
                block_stride_bytes=block_stride,
                num_blocks=num_blocks,
                regions=_dsv4_row_region(row_bytes=row_bytes, num_rows=rows),
                dtype_tag=dtype_tag,
            )
        )

    manifest = PoolManifest(binding=binding, storages=storages.storages, pools=pools)
    block_counts = {pool.num_blocks for pool in manifest.pools}
    if len(block_counts) != 1:
        raise ManifestError(f"pools disagree on num_blocks: {sorted(block_counts)}")
    manifest.geometry_by_tag()  # raises on per-tag geometry divergence
    return manifest


# ---------------------------------------------------------------------------
# MiniMax M3 and generic 1-storage packed staging.
# ---------------------------------------------------------------------------

_MM3_TAG_ORDER = {
    TAG_MM3_KV: 0,
    TAG_MM3_IDX: 1,
    TAG_MM3_SCALE: 2,
    TAG_MM3_DRAFT: 3,
}


def request_owned_draft_slabs(
    manifest: PoolManifest,
    parts: int,
    *,
    consumer: bool,
    slab_bases: Mapping[str, Any] | None = None,
    flat: bool = False,
    landing: Mapping[str, Any] | None = None,
) -> tuple[PoolManifest, list[Any]]:
    """MiniMax M3 DSpark draft pools of a request-owned transfer
    (kv_rank_partitions = ``parts``) as one pool per owner rank.

    The decode keeps the draft tensor parallel over every engine block (each
    rank its head / token slice of every request), so a draft cache holds
    ``parts`` times the target's per-rank blocks ``bpr``; engine block ``b``
    is local page ``j = b % bpr`` of owner ``o = b // bpr``. The native
    engine wraps a storage only as a full view of its buffer, at one major
    dimension over every wrapped storage (``bpr``), so the decode allocates
    each draft cache as a base ``[bpr, parts, *page]`` whose row ``j`` holds
    page ``j`` of every owner (`KVCacheManager._allocate_draft_slab`,
    ``slab_bases``: layer name -> base) and the model addresses it through a
    ``[parts * bpr, *page]`` view with remapped block ids
    (`attention.owner_slab_rows`). This wraps the bases unchanged and
    registers ``parts`` pools per draft pool, owner ``o``'s at byte
    ``o * page`` with the base's row as its block stride and ``bpr`` blocks,
    tagged ``owner_draft_tag(tag, o)``: owner-local block ``j`` is base
    ``[j, o]``. A load of a request owned by ``o`` pulls only that tag, at the
    owner-local block ids of its target pages, so the producer's spans need
    no owner. The producer aliases each draft pool under the same ``parts``
    tags (same storage, base and blocks): the spans it registers per tag are
    identical.

    ``flat`` (decode only): every owner's pool instead spans the whole base
    at its page stride from offset 0 (``parts * bpr`` blocks, block ``r`` =
    view row ``r``), so a load addresses its pages by view row
    (`attention.owner_slab_rows`) and no pool carries a base offset. Owner
    0's addresses are unchanged. The owner-offset pools landed only owner 0's
    bytes on a staged (host mirror) decode.

    ``landing`` (decode only; layer name -> ``[bpr, *page]`` buffer): the
    native engine wraps each draft layer's landing buffer instead of its
    slab base, and every owner's pool spans it from offset 0 at its page
    stride (``bpr`` blocks, block ``k`` = landing row ``k``). The engine moves
    whole major-dimension slices only, so a pool block that is one of the
    ``parts`` pages of a slab base row cannot be its unit; a landing row is
    exactly one slice. The connector lands a load's draft pages in landing
    rows and copies them to the slab view rows on device.

    Returns the new manifest (same storages) and the storage list to wrap in
    the native engine (the decode's draft storages replaced by their bases,
    or by their landing buffers)."""
    if parts <= 1:
        raise ManifestError(f"request-owned draft slabs need parts > 1, got {parts}")
    draft = manifest.pools_of_class(TAG_MM3_DRAFT)
    storages = list(manifest.storages)
    if not draft:
        return manifest, storages
    bpr = 0
    if consumer:
        target = {
            int(pool.num_blocks)
            for pool in manifest.pools
            if class_tag(pool.tag) != TAG_MM3_DRAFT
        }
        if len(target) != 1:
            raise ManifestError(
                f"request-owned decode target pools disagree on num_blocks: {target}"
            )
        bpr = target.pop()
        draft_storages = {pool.storage_index for pool in draft}
        for pool in manifest.pools:
            if pool.storage_index in draft_storages and (
                class_tag(pool.tag) != TAG_MM3_DRAFT
            ):
                raise ManifestError(
                    f"draft storage {pool.storage_index} also holds {pool.tag}"
                )
        bases = dict(slab_bases or {})
        for pool in draft:
            index = pool.storage_index
            tensor = storages[index]
            if int(tensor.shape[0]) != bpr * parts:
                raise ManifestError(
                    f"draft storage {index} holds {int(tensor.shape[0])} blocks, "
                    f"not {parts} x {bpr} (one slab per kv_rank_partitions owner)"
                )
            base = bases.get(pool.layer_name)
            if base is None:
                raise ManifestError(
                    f"draft layer {pool.layer_name} has no owner slab base "
                    "(runner.kv_rank_draft_slabs)"
                )
            if tuple(int(d) for d in base.shape[:2]) != (bpr, parts) or (
                tuple(int(d) for d in base.shape[2:])
                != tuple(int(d) for d in tensor.shape[1:])
            ):
                raise ManifestError(
                    f"draft layer {pool.layer_name} base {tuple(base.shape)} is "
                    f"not [{bpr}, {parts}, *page] of {tuple(tensor.shape)}"
                )
            if _storage_ptr(base) != _storage_ptr(tensor) or (
                _storage_offset_bytes(base) != _storage_offset_bytes(tensor)
            ):
                raise ManifestError(
                    f"draft layer {pool.layer_name} cache is not a view of its base"
                )
            if hasattr(base, "is_contiguous") and not base.is_contiguous():
                raise ManifestError(f"draft layer {pool.layer_name} base is not contiguous")
            storages[index] = base
            if landing is not None:
                buf = landing.get(pool.layer_name)
                if buf is None:
                    raise ManifestError(
                        f"draft layer {pool.layer_name} has no landing buffer"
                    )
                if tuple(int(d) for d in buf.shape) != (
                    bpr,
                    *(int(d) for d in tensor.shape[1:]),
                ):
                    raise ManifestError(
                        f"draft layer {pool.layer_name} landing {tuple(buf.shape)} "
                        f"is not [{bpr}, *page] of {tuple(tensor.shape)}"
                    )
                storages[index] = buf
    pools: list[PoolEntry] = []
    for pool in manifest.pools:
        if class_tag(pool.tag) != TAG_MM3_DRAFT:
            pools.append(pool)
            continue
        if consumer and int(pool.num_blocks) != bpr * parts:
            raise ManifestError(
                f"draft pool {pool.layer_name} holds {pool.num_blocks} blocks, "
                f"not {parts} x {bpr}"
            )
        page = int(pool.block_stride_bytes)
        for owner in range(parts):
            if not consumer:
                pools.append(
                    dataclasses.replace(pool, tag=owner_draft_tag(pool.tag, owner))
                )
            elif landing is not None:
                pools.append(
                    dataclasses.replace(
                        pool,
                        tag=owner_draft_tag(pool.tag, owner),
                        base_offset_bytes=0,
                        block_stride_bytes=page,
                        num_blocks=bpr,
                    )
                )
            elif flat:
                pools.append(
                    dataclasses.replace(
                        pool,
                        tag=owner_draft_tag(pool.tag, owner),
                        block_stride_bytes=page,
                        num_blocks=bpr * parts,
                    )
                )
            else:
                pools.append(
                    dataclasses.replace(
                        pool,
                        tag=owner_draft_tag(pool.tag, owner),
                        base_offset_bytes=pool.base_offset_bytes + owner * page,
                        block_stride_bytes=parts * page,
                        num_blocks=bpr,
                    )
                )
    return PoolManifest(binding=manifest.binding, storages=manifest.storages, pools=pools), storages


def without_minimax_m3_draft(named_kv_caches: Mapping[str, Any]) -> dict[str, Any]:
    """``named_kv_caches`` minus the DSpark draft caches (5-D, see
    `_classify_minimax_m3_layer`)."""
    return {
        name: cache
        for name, cache in named_kv_caches.items()
        if isinstance(cache, (list, tuple))
        or _classify_minimax_m3_layer(name, cache) != TAG_MM3_DRAFT
    }


def _classify_minimax_m3_layer(layer_name: str, tensor: Any) -> str:
    shape = tuple(int(dim) for dim in tensor.shape)
    if layer_name.endswith(".index_cache"):
        return TAG_MM3_IDX
    if layer_name.endswith(".scale_cache"):
        return TAG_MM3_SCALE
    if len(shape) == 5:
        return TAG_MM3_DRAFT
    if len(shape) == 4:
        return TAG_MM3_KV
    raise ManifestError(
        f"MiniMax M3 cache {layer_name!r} has unsupported shape {shape}"
    )


def _validate_minimax_m3_cache_shape(
    tag: str, layer_name: str, shape: tuple[int, ...], itemsize: int
) -> tuple[int, int]:
    """Validate logical shape alignment and return ``(num_blocks, expected_stride)``."""
    if not shape or shape[0] <= 0:
        raise ManifestError(
            f"MiniMax M3 cache {layer_name!r} ({tag}) has invalid shape {shape}"
        )
    num_blocks = shape[0]
    if tag in (TAG_MM3_KV, TAG_MM3_IDX):
        if len(shape) != 4:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} must be rank-4 "
                f"[blocks, rows, packing, width]; got {shape}"
            )
        _, rows, packing, width = shape
        if packing * itemsize != 4:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} packing {packing} does "
                f"not fill one 32-bit word at itemsize {itemsize}"
            )
        if width % 128 != 0:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} width {width} is not "
                "128-lane aligned"
            )
        stride = rows * packing * width * itemsize
    elif tag == TAG_MM3_SCALE:
        if len(shape) != 3 or itemsize != 4:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} must be rank-3 f32 "
                f"[blocks, rows, width]; got shape={shape}, itemsize={itemsize}"
            )
        _, rows, width = shape
        if width % 128 != 0 or rows <= 0:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} has invalid scale page "
                f"shape {shape}"
            )
        stride = rows * width * itemsize
    elif tag == TAG_MM3_DRAFT:
        if len(shape) != 5:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} must be rank-5 "
                f"[blocks, page_tokens, heads_packed, packing, head_dim]; got {shape}"
            )
        _, page_tokens, heads_packed, packing, width = shape
        if page_tokens <= 0 or heads_packed <= 0:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} has non-positive dims {shape}"
            )
        if packing * itemsize != 4:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} packing {packing} does "
                f"not fill one 32-bit word at itemsize {itemsize}"
            )
        if width % 128 != 0:
            raise ManifestError(
                f"MiniMax M3 {tag} cache {layer_name!r} head_dim {width} is not "
                "128-lane aligned"
            )
        stride = math.prod(shape[1:]) * itemsize
    else:
        raise ManifestError(f"Unknown MiniMax M3 cache tag {tag!r}")
    return num_blocks, stride


@dataclasses.dataclass(frozen=True)
class PackedRowEntry:
    """One MiniMax M3 cache array's page in a packed Stage-3 staging row."""

    tag: str
    layer_name: str
    page_bytes: int
    offset_bytes: int


def minimax_m3_layer_stage(
    layer_idx: int | None, layer_partition: Sequence[int] | None
) -> int:
    """The pipeline stage holding layer ``layer_idx`` under
    ``layer_partition`` (layers per stage, VLLM_PP_LAYER_PARTITION order):
    0 without a partition; a layer past the last target layer (the DSpark
    draft) or without an index belongs to the last stage."""
    if not layer_partition:
        return 0
    if layer_idx is not None and layer_idx >= 0:
        end = 0
        for stage, count in enumerate(layer_partition):
            end += int(count)
            if layer_idx < end:
                return stage
    return len(layer_partition) - 1


def minimax_m3_packed_row(
    pools: Sequence[tuple[str, str, int]],
    *,
    layer_partition: Sequence[int] | None = None,
) -> tuple[tuple[PackedRowEntry, ...], int, int]:
    """The packed staging row of a MiniMax M3 engine holding ``pools``
    (``(class tag, layer name, page bytes)``, any order): pages back to back
    in manifest order (`build_minimax_m3_pool_manifest`), the row padded to
    whole staging tiles (`raiden_staging.StagingLayout`).

    A pipeline stage gathers every stage's pools to place its own pages in
    the row of a destination holding every layer. ``layer_partition``
    (stage-major row): pages are grouped by pipeline stage first, so each
    stage's pages form one run of the row. Returns ``(entries,
    payload_bytes, row_bytes)``.
    """
    from vllm_torchtpu.offload.raiden_staging import padded_row_bytes

    if not pools:
        raise ManifestError("a packed MiniMax M3 row needs at least one pool")
    keyed = []
    for tag, layer_name, page_bytes in pools:
        if tag not in _MM3_TAG_ORDER:
            raise ManifestError(f"Unsupported MiniMax M3 pool tag {tag!r}")
        if int(page_bytes) <= 0:
            raise ManifestError(f"{layer_name!r} has page_bytes={page_bytes}")
        layer_idx = layer_index_from_name(layer_name)
        keyed.append(
            (
                (
                    minimax_m3_layer_stage(layer_idx, layer_partition),
                    _MM3_TAG_ORDER[tag],
                    -1 if layer_idx is None else layer_idx,
                    layer_name,
                ),
                tag,
                str(layer_name),
                int(page_bytes),
            )
        )
    keyed.sort(key=lambda item: item[0])
    names = [item[2] for item in keyed]
    if len(set(names)) != len(names):
        raise ManifestError("packed MiniMax M3 row lists a layer twice")
    entries, offset = [], 0
    for _, tag, layer_name, page_bytes in keyed:
        entries.append(PackedRowEntry(tag, layer_name, page_bytes, offset))
        offset += page_bytes
    return tuple(entries), offset, padded_row_bytes(offset)


def build_minimax_m3_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    raw_tensors: Sequence[Any],
    block_size_tokens: int,
    per_layer_tags: bool = False,
    layer_partition: Sequence[int] | None = None,
    slot_layers: Collection[str] = (),
) -> PoolManifest:
    """Build a Stage-3 ``PoolManifest`` covering every MiniMax M3 KV array.

    ``slot_layers``: pp_draft_kv_window side caches (`core.draft_window`),
    which hold side slots, not ``num_blocks`` blocks; they ship only through
    packed staging rows.

    Pools are ordered deterministically by ``(tag_order, layer_index, name)``
    so producer and consumer register identical tag sequences and intra-tag
    layer ordering. Shared backing storages (such as shared 4-bit scale caches
    aliased across layers) are deduplicated and registered once.

    ``per_layer_tags`` suffixes every tag with the layer index
    (``mm3.kv.l12``): a pipeline stage registers its own layers' pools, and
    the peer pairs them by tag. Storage shared across layers cannot be
    tagged per layer and is refused.

    ``layer_partition`` orders the pools by pipeline stage first
    (`minimax_m3_packed_row`): a destination's packed row is then
    stage-major, one run per stage of its pipeline producer.
    """
    if block_size_tokens <= 0:
        raise ManifestError("block_size_tokens must be positive")
    if not named_kv_caches:
        raise ManifestError("named_kv_caches is empty")

    classified: list[tuple[int, int, str, str, Any]] = []
    for layer_name, cache in named_kv_caches.items():
        if isinstance(cache, (list, tuple)):
            if len(cache) != 1:
                raise ManifestError(
                    f"MiniMax M3 cache {layer_name!r} expected a single tensor; "
                    f"got a {len(cache)}-sequence"
                )
            tensor = cache[0]
        else:
            tensor = cache
        tag = _classify_minimax_m3_layer(layer_name, tensor)
        layer_idx = layer_index_from_name(layer_name)
        classified.append(
            (
                _MM3_TAG_ORDER[tag],
                -1 if layer_idx is None else layer_idx,
                layer_name,
                tag,
                tensor,
            )
        )
    classified.sort(
        key=lambda item: (
            minimax_m3_layer_stage(
                None if item[1] < 0 else item[1], layer_partition
            ),
            item[0],
            item[1],
            item[2],
        )
    )

    if not any(tag == TAG_MM3_KV for _, _, _, tag, _ in classified):
        raise ManifestError("MiniMax M3 admission found no MSA kv_cache tensors")
    if not any(tag == TAG_MM3_IDX for _, _, _, tag, _ in classified):
        raise ManifestError("MiniMax M3 admission found no MSA index_cache tensors")

    binding, _ = _binding_for(
        [(layer_name, tensor) for _, _, layer_name, _, tensor in classified],
        raw_tensors,
    )
    if binding != BINDING_PRIVATE_TYPED:
        raise ManifestError(
            "MiniMax M3 admission requires private typed cache tensors; got "
            f"binding {binding!r}"
        )

    storages = _StorageTable()
    pools: list[PoolEntry] = []
    seen_storage: dict[int, tuple[str, int, str]] = {}
    for _, _, layer_name, tag, tensor in classified:
        shape = tuple(int(dim) for dim in tensor.shape)
        itemsize = _element_size(tensor)
        nbytes = _nbytes(tensor)
        dtype_tag = _dtype_tag(tensor)
        num_blocks, expected_stride = _validate_minimax_m3_cache_shape(
            tag, layer_name, shape, itemsize
        )
        if nbytes % num_blocks != 0:
            raise ManifestError(
                f"MiniMax M3 cache {layer_name!r} nbytes {nbytes} is not "
                f"divisible by num_blocks {num_blocks}"
            )
        block_stride = nbytes // num_blocks
        if block_stride != expected_stride:
            raise ManifestError(
                f"MiniMax M3 cache {layer_name!r} block stride {block_stride} "
                f"differs from shape stride {expected_stride} (shape={shape})"
            )

        storage_index = storages.index_for(tensor)
        prior = seen_storage.get(storage_index)
        if prior is not None:
            prior_tag, prior_stride, prior_layer = prior
            if per_layer_tags:
                raise ManifestError(
                    f"MiniMax M3 layers {prior_layer!r} and {layer_name!r} share "
                    "one storage, which per-layer pool tags cannot express "
                    "(turn kv4_shared_scales off)"
                )
            if prior_tag != tag or prior_stride != block_stride:
                raise ManifestError(
                    f"MiniMax M3 layers {prior_layer!r} ({prior_tag}, "
                    f"{prior_stride}B) and {layer_name!r} ({tag}, "
                    f"{block_stride}B) alias the same storage incompatibly"
                )
            continue
        seen_storage[storage_index] = (tag, block_stride, layer_name)
        pool_tag = tag
        if per_layer_tags:
            layer_idx = layer_index_from_name(layer_name)
            if layer_idx is None:
                raise ManifestError(
                    f"MiniMax M3 cache {layer_name!r} has no layer index for a "
                    "per-layer pool tag"
                )
            pool_tag = layer_tag(tag, layer_idx)

        pools.append(
            PoolEntry(
                tag=pool_tag,
                layer_name=layer_name,
                storage_index=storage_index,
                base_offset_bytes=0,
                block_stride_bytes=block_stride,
                num_blocks=num_blocks,
                regions=(
                    RegionSpec(
                        name="page",
                        offset_bytes=0,
                        stride_bytes=block_stride,
                        unit_bytes=block_stride,
                        num_units=1,
                        units_per_stride=1,
                    ),
                ),
                dtype_tag=dtype_tag,
            )
        )

    manifest = PoolManifest(binding=binding, storages=storages.storages, pools=pools)
    # Target pools (kv/idx/scale) share one block-id space. Under decode DP
    # attention (kv_rank_partitions = P) they hold num_blocks // P owner-local
    # pages while the DSpark draft pool keeps every engine block id, so a
    # draft pool may hold a whole multiple of the target count.
    # pp_draft_kv_window side caches (`slot_layers`) hold side slots and
    # are left out of both counts.
    block_counts = {
        pool.num_blocks
        for pool in manifest.pools
        if not pool.tag.startswith(TAG_MM3_DRAFT) and pool.layer_name not in slot_layers
    }
    draft_counts = {
        pool.num_blocks
        for pool in manifest.pools
        if pool.tag.startswith(TAG_MM3_DRAFT) and pool.layer_name not in slot_layers
    }
    if len(block_counts) > 1 or (not block_counts and len(draft_counts) != 1):
        raise ManifestError(
            f"MiniMax M3 pools disagree on num_blocks: "
            f"{sorted(block_counts | draft_counts)}"
        )
    if block_counts:
        (target,) = block_counts
        bad = sorted(n for n in draft_counts if n % target != 0)
        if bad:
            raise ManifestError(
                f"MiniMax M3 draft pools num_blocks {bad} are not a multiple "
                f"of the target pools' {target}"
            )
    manifest.geometry_by_tag()
    return manifest


def build_packed_pool_manifest(
    *,
    tag: str,
    layer_name: str,
    staging_tensor: Any,
    staging_rows: int,
    row_bytes: int,
    layer_pools: Sequence[tuple[str, Sequence[tuple[int, int]]]] = (),
    extra_slots: Sequence[
        tuple[Any | None, Sequence[tuple[str, Sequence[tuple[int, int]]]]]
    ] = (),
) -> PoolManifest:
    """Build a 1-storage, 1-pool Stage-3 ``PoolManifest`` for packed staging.

    Each row of ``staging_tensor`` holds every cache array's page for one
    logical block back-to-back in ``int8`` block-major layout, so Raiden moves
    one contiguous DMA per page instead of one per layer array.

    ``layer_pools`` (``(tag, ((offset, size), ...))`` per layer) replaces
    the single whole-row pool by one pool per layer over the same storage,
    whose live regions are that layer's pages in the row
    (`tags.packed_layer_tag`).

    ``extra_slots`` (``(tensor, layer_pools)`` per further staging slot,
    `tags.packed_slot_tag`) adds that slot's pools: over its own storage, a
    tensor shaped like ``staging_tensor``, or with ``None`` as aliases of
    storage 0 (a destination receiving every slot into one buffer).
    """
    from vllm_torchtpu.offload.raiden_staging import (
        STAGING_LANES,
        STAGING_ROW_ALIGN_BYTES,
    )

    if not tag:
        raise ManifestError("packed pool tag must not be empty")
    if staging_rows <= 0:
        raise ManifestError(f"staging_rows must be positive, got {staging_rows}")
    if row_bytes <= 0 or row_bytes % STAGING_ROW_ALIGN_BYTES != 0:
        raise ManifestError(
            "packed row_bytes must be a positive multiple of "
            f"{STAGING_ROW_ALIGN_BYTES}, got {row_bytes}"
        )
    expected_shape = (staging_rows, row_bytes // STAGING_LANES, STAGING_LANES)
    shape = tuple(int(dim) for dim in staging_tensor.shape)
    if shape != expected_shape:
        raise ManifestError(
            f"Packed staging tensor shape {shape} != expected {expected_shape}"
        )
    itemsize = _element_size(staging_tensor)
    if itemsize != 1:
        raise ManifestError(
            f"Packed staging tensor must be 1-byte int8, got itemsize={itemsize}"
        )
    nbytes = _nbytes(staging_tensor)
    if nbytes != staging_rows * row_bytes:
        raise ManifestError(
            f"Packed staging nbytes {nbytes} != "
            f"staging_rows * row_bytes ({staging_rows * row_bytes})"
        )
    whole_row = ((0, row_bytes),)
    storages = [staging_tensor]
    specs: list[tuple[str, Any, int, int]] = [
        (spec_tag, spans, 0, staging_rows)
        for spec_tag, spans in (list(layer_pools) if layer_pools else [(tag, whole_row)])
    ]
    for slot_tensor, slot_pools in extra_slots:
        storage_index, slot_rows = 0, staging_rows
        if slot_tensor is not None:
            slot_shape = tuple(int(dim) for dim in slot_tensor.shape)
            if (
                len(slot_shape) != 3
                or slot_shape[0] <= 0
                or slot_shape[1:] != expected_shape[1:]
                or _element_size(slot_tensor) != 1
            ):
                raise ManifestError(
                    f"Packed staging slot tensor shape {slot_shape} is not "
                    f"int8 (rows, {expected_shape[1]}, {expected_shape[2]})"
                )
            storage_index, slot_rows = len(storages), slot_shape[0]
            storages.append(slot_tensor)
        if not slot_pools:
            raise ManifestError("a packed staging slot needs its layer pools")
        specs.extend(
            (spec_tag, spans, storage_index, slot_rows)
            for spec_tag, spans in slot_pools
        )
    tags = [spec_tag for spec_tag, _, _, _ in specs]
    if len(set(tags)) != len(tags):
        raise ManifestError(f"packed pool tags repeat: {tags}")
    pools = []
    for pool_tag, spans, storage_index, pool_rows in specs:
        ordered = sorted((int(off), int(size)) for off, size in spans)
        if not ordered:
            raise ManifestError(f"packed pool {pool_tag!r} has no live region")
        end = 0
        for off, size in ordered:
            if size <= 0 or off < end or off + size > row_bytes:
                raise ManifestError(
                    f"packed pool {pool_tag!r} region ({off}, {size}) overlaps "
                    f"or leaves a {row_bytes}-byte row"
                )
            end = off + size
        pools.append(
            PoolEntry(
                tag=pool_tag,
                layer_name=layer_name,
                storage_index=storage_index,
                base_offset_bytes=0,
                block_stride_bytes=row_bytes,
                num_blocks=pool_rows,
                regions=tuple(
                    RegionSpec(
                        name="page" if len(ordered) == 1 else f"page{i}",
                        offset_bytes=off,
                        stride_bytes=row_bytes,
                        unit_bytes=size,
                        num_units=1,
                        units_per_stride=1,
                    )
                    for i, (off, size) in enumerate(ordered)
                ),
                dtype_tag=_dtype_tag(staging_tensor),
            )
        )
    return PoolManifest(
        binding=BINDING_PRIVATE_TYPED,
        storages=storages,
        pools=pools,
    )
