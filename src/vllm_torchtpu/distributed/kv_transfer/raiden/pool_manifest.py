# SPDX-License-Identifier: Apache-2.0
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
import re
from collections.abc import Mapping, Sequence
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
    class_tag,
    dsv4_group_tag,
    layer_tag,
    split_layer_tag,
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
    qk_bytes = 2 * geometry.local_key_heads * key_bytes
    if tpu_envs.TPU_GDN_CONV_QK_PAIR_LAYOUT:
        # QK pair-blocked layout: the rank-local Q and K rows share whole
        # pool tokens ([Q-pair, K-pair] per token), so the transferable
        # unit is the combined QK block followed by the V block — two
        # contiguous extents per tap.  Full-width states store the rank
        # blocks in rank order, which the pooled kernel's rows_perm maps
        # back to the logical [Q | K | V] row order.
        return (
            RegionSpec(
                name="gdn_conv_qk",
                offset_bytes=0,
                stride_bytes=row_stride,
                unit_bytes=qk_bytes,
                num_units=taps,
                units_per_stride=1,
            ),
            RegionSpec(
                name="gdn_conv_v",
                offset_bytes=qk_bytes,
                stride_bytes=row_stride,
                unit_bytes=value_bytes,
                num_units=taps,
                units_per_stride=geometry.local_value_heads,
            ),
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
    (``gdn_pool_layout`` — the same helpers ``_build_v3_pool_state_plan``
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
) -> PoolManifest:
    """Builds the canonical pool manifest from the live materialization.

    Canonical pool order (must match on both transfer peers because pool
    indices travel on the wire): model layer order; within a GDN layer, conv
    before ssm.

    ``per_layer_tags`` suffixes every tag with the layer index
    (``fa.l3``, ``gdn.conv.g0.l0`` ...) so pools pair up by layer: a
    pipeline-parallel producer registers only its own layers, and the
    controller matches each of them to the same layer on the destination.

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
    for layer_name in _ordered_layers(named_kv_caches):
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
            layer_index = layer_index_from_name(layer_name)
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
        if (
            declared_block_size is not None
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


def _ordered_layers(named_kv_caches: Mapping[str, Any]) -> list[str]:
    if not named_kv_caches:
        raise ManifestError("named_kv_caches is empty")
    return sorted(
        named_kv_caches,
        key=lambda name: (
            layer_index_from_name(name) is None,
            layer_index_from_name(name) or 0,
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
            except Exception:  # pragma: no cover - non-torch fakes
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
        if len(shape) != 4:
            raise ManifestError(
                f"cache {layer_name} must be [blocks, rows, packing, width]: "
                f"got shape {shape}"
            )
        num_blocks, rows, packing, width = shape
        itemsize = _element_size(tensor)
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
        elif rows * packing != block_size_tokens:
            raise ManifestError(
                f"cache {layer_name} rows*packing {rows}*{packing} does not "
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
DSV41_SWA_CACHE_SUFFIX = ".swa_cache"
# CSA2 SWA pages in the word pool, transferred in units of one token pair
# (see `_dsv41_swa_pair_pool`). The pool shares the group's block table
# exactly as `dsv4.csa.nope` and `dsv4.csa.rope.scale` do.
TAG_DSV41_SWA_PAIRS = "dsv4.swa.pair"
# `write_swa_word_pool` stores the BF16 rows of tokens 2p and 2p + 1 of a page
# interleaved in one unit of four 512-byte word rows.
DSV41_SWA_PAIR_BYTES = 4 * 512
# One DSv4.1 pool per (cache group, storage family, half block)
# (see `_dsv41_slab_pools`).
TAG_DSV41_SLAB = "dsv4.slab"
# `<slab>.k<chunk>x<pages per chunk>.g<group>`: one page-range chunk of a slab
# (see `_dsv41_chunk_slabs`).
_DSV41_SLAB_CHUNK = re.compile(r"\.k(\d+)x(\d+)\.g\d+$")
DSV4_CSA_COMPRESS_RATIO = 4
# Halfplane Index-K: records per int32[128] owner row (see
# vllm_torchtpu.kernels.deepseek_v41.index_key_layout.SLOTS).
DSV41_INDEX_RECORDS_PER_ROW = 2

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


# Packed FP8 Index-K record (128 FP8 channels + a 4-byte scale) and the
# 512-byte int32[128] owner rows its transposed pages are laid out in.
DSV41_PACKED_FP8_INDEX_RECORD_BYTES = 132
DSV41_OWNER_ROW_BYTES = 512


def _check_dsv4_group_block_counts(manifest: PoolManifest) -> None:
    """Pools read through one block table must agree on the block count.

    DSv4 pool tags carry their KV cache group (``.g<N>``) and every group's
    pages travel with that group's own block table. Most groups share the
    vLLM BlockPool's global block-id space, but a group may own a private
    pool (DeepSeek-V4.1 CSA2 SWA: window-sized, its block IDs are the owner's
    physical pages), so the count is required to be uniform per group.
    """
    counts: dict[str, set[int]] = {}
    for pool in manifest.pools:
        base, _ = split_layer_tag(pool.tag)
        group = base.rsplit(".g", 1)[1] if ".g" in base else ""
        counts.setdefault(group, set()).add(pool.num_blocks)
    for group, block_counts in counts.items():
        if len(block_counts) != 1:
            raise ManifestError(
                f"pools of group {group or '?'} disagree on num_blocks: "
                f"{sorted(block_counts)}"
            )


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
        expected = {"k_cache": tokens // DSV4_CSA_COMPRESS_RATIO}
    else:
        expected = {"latents": tokens * 2}
    for (role, rows), array in zip(expected.items(), arrays):
        shape = tuple(int(dim) for dim in getattr(array, "shape", ()))
        if len(shape) in (3, 4) and shape[1] != rows:
            raise ManifestError(
                f"DSv4 {kv_tag} layer {layer_name} array {role} has "
                f"{shape[1]} rows; the {tokens}-token page needs {rows}"
            )


def _dsv41_swa_pair_pool(
    *,
    layer_name: str,
    tag: str,
    storage_index: int,
    rows: int,
    row_bytes: int,
    offset_bytes: int,
    stride_bytes: int,
    num_blocks: int,
    dtype_tag: str,
) -> PoolEntry:
    """Pool entry of one CSA2 SWA cache in the shared int32 word pool.

    `write_swa_word_pool` (kernels/mla/paged_swa.py) stores a page of P BF16
    tokens of 512 values each as P / 2 units of four 512-byte word rows. Unit
    p holds tokens 2p and 2p + 1: row 4p + k holds values 128k .. 128k + 127
    of both tokens, the even token in the low 16 bits of each int32 word and
    the odd token in the high 16 bits. So one token is not a byte range of
    the page, but a token pair is: the transfer unit is one pair (2048 bytes),
    and a page of n live tokens ships its first ceil(n / 2) units.

    Example (P = 64): a request whose window ends 63 tokens into its last page
    ships bytes [0, 32 * 2048) of that page, which holds tokens 0..62 and the
    odd half of unit 31 (token 63, not computed yet). The receiver computes
    token 63 itself and writes only the high halves of unit 31. A row-prefix
    description with 512-byte rows would ship rows 0..62 and 64..126 instead,
    and leave row 63 (values 384..511 of tokens 30 and 31) and row 127 (values
    384..511 of token 62) as stale bytes on the receiver.

    Args:
        layer_name: The SWA cache layer, for error messages.
        tag: Pool tag, `dsv4.swa.pair.g<group>`.
        storage_index: Index of the word pool in the manifest storages.
        rows: Tokens per page (P).
        row_bytes: Bytes per token in the upstream view; must be 1024.
        offset_bytes: Byte offset of the layer's page 0 in the word pool.
        stride_bytes: Bytes between consecutive pages (the block stride).
        num_blocks: Pages in the pool.
        dtype_tag: Dtype tag of the word pool.

    Returns:
        The pool entry. Its region has P / 2 units of 2048 bytes, so
        `lower_dsv4_row_spans` with `page_tokens = P` ships ceil(n / 2) units
        of a page with n live tokens.

    Raises:
        ManifestError: If the page geometry cannot hold whole token pairs.
    """
    pair_bytes = DSV41_SWA_PAIR_BYTES
    if row_bytes != 1024 or rows % 2:
        raise ManifestError(
            f"DSv4.1 CSA2 SWA cache {layer_name} needs an even number of "
            f"1024-byte token rows; got rows={rows}, row_bytes={row_bytes}"
        )
    if (
        stride_bytes < rows * row_bytes
        or stride_bytes % pair_bytes
        or offset_bytes % pair_bytes
    ):
        raise ManifestError(
            f"DSv4.1 CSA2 SWA cache {layer_name} page stride {stride_bytes} "
            f"(offset {offset_bytes}) cannot hold {rows // 2} aligned "
            f"{pair_bytes}-byte token pairs"
        )
    return PoolEntry(
        tag=tag,
        layer_name=layer_name,
        storage_index=storage_index,
        base_offset_bytes=offset_bytes,
        block_stride_bytes=stride_bytes,
        num_blocks=num_blocks,
        regions=_dsv4_row_region(row_bytes=pair_bytes, num_rows=rows // 2),
        dtype_tag=dtype_tag,
    )


def _build_dsv41_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_groups: Sequence[Any],
    raw_tensors: Sequence[Any],
    materialized: Any,
    chunk_groups: Mapping[int, int] | None = None,
) -> PoolManifest:
    """Builds the Pool Manifest for DeepSeek-V4.1 shared word-row KV pools."""
    layer_pools, storages = _dsv41_layer_pools(
        named_kv_caches=named_kv_caches,
        kv_cache_groups=kv_cache_groups,
        raw_tensors=raw_tensors,
        materialized=materialized,
    )
    chunk_bytes = int(tpu_envs.TPU_RAIDEN_DSV41_SLAB_CHUNK_BYTES)
    if chunk_bytes and not tpu_envs.TPU_RAIDEN_DSV41_SLAB_POOLS:
        raise ManifestError(
            "TPU_RAIDEN_DSV41_SLAB_CHUNK_BYTES splits slab pools; it needs "
            "TPU_RAIDEN_DSV41_SLAB_POOLS=1"
        )
    if tpu_envs.TPU_RAIDEN_DSV41_SLAB_CHUNK_COMPANIONS and not chunk_bytes:
        raise ManifestError(
            "TPU_RAIDEN_DSV41_SLAB_CHUNK_COMPANIONS splits companions with "
            "the slab chunks; it needs TPU_RAIDEN_DSV41_SLAB_CHUNK_BYTES"
        )
    pools = layer_pools
    if tpu_envs.TPU_RAIDEN_DSV41_SLAB_POOLS:
        pools = _dsv41_slab_pools(
            layer_pools, _dsv41_storage_banks(materialized, storages)
        )
        if chunk_bytes:
            if chunk_groups is None:
                raise ManifestError(
                    "TPU_RAIDEN_DSV41_SLAB_CHUNK_BYTES needs the most pages a "
                    "request can hold in each paged cache group (chunk_groups)"
                )
            pools = _dsv41_chunk_slabs(
                pools,
                chunk_groups,
                chunk_bytes,
                companions=tpu_envs.TPU_RAIDEN_DSV41_SLAB_CHUNK_COMPANIONS,
            )
    manifest = PoolManifest(binding=BINDING_ALIASED_RAW, storages=storages, pools=pools)
    _check_dsv4_group_block_counts(manifest)
    manifest.geometry_by_tag()
    return manifest


def _dsv41_storage_banks(
    materialized: Any, storages: Sequence[Any]
) -> list[tuple[int, int, int]]:
    """(family, bank, num_banks) of every manifest storage, from the
    materialized cache's `raw_banks` (one entry per raw tensor, in the order
    the manifest indexes them)."""
    raw_banks = list(getattr(materialized, "raw_banks", None) or ())
    if len(raw_banks) != len(storages):
        raise ManifestError(
            "DSv4.1 slab pools need the bank placement of every storage: "
            f"{len(raw_banks)} placements for {len(storages)} storages"
        )
    return [tuple(int(v) for v in entry) for entry in raw_banks]


def _dsv41_slab_pools(
    layer_pools: Sequence[PoolEntry], storage_banks: Sequence[tuple[int, int, int]]
) -> list[PoolEntry]:
    """Folds the pools of each (cache group, family, half block) into one slab.

    Raiden issues one copy per (page, pool); a slab is one pool whose single
    unit spans the union of a group's pages inside one half of the block, so
    a page costs one copy per (storage family, half) instead of one per
    (layer, array).

    The slabs must be identical on producer and consumer, whose KV pools can
    differ in size: a pool past one SparseCore bank is split into two offset
    banks, bank b holding bytes [b * half, (b + 1) * half) of every block
    (`deepseek_v41.v2.cache._raiden_layer_banks`), and a smaller one is not.
    So every pool is placed in the unsplit block of its storage family
    (`storage_banks[storage] = (family, bank, num_banks)`) and every slab is
    cut at half that block, split or not. A slab then has the same members,
    the same unit and the same tag on both sides; only its storage, offset
    and stride are local, as for the per-layer pools.

    Writing the whole union on the receiver touches only its own block:
    cache groups overlay one block-outer buffer from byte 0 and the shared
    BlockPool gives a block id to one group at a time, so every byte of a
    block belongs to that block (vLLM `allocate_kv_cache`, layer_split.py).
    A byte of the union that no layer of the group declares is another
    group's layout of that same block, dead while this group owns it. A
    partial tail page ships whole, as packed FP8 Index-K and private SWA
    pages already do: past the live tokens the receiver's freshly allocated
    block holds stale bytes anyway, and its kernels write those rows before
    they read them.

    Args:
        layer_pools: Per-(layer, array) pools, tagged `<class>.g<group>`.
        storage_banks: (family, bank, num_banks) of each storage index.

    Returns:
        One pool per (group, family, half), tagged
        `dsv4.slab.f<family>.h<half>.g<group>`, in the order they first
        appear.

    Raises:
        ManifestError: If a storage has no bank placement or more than two
            banks, a page crosses the half block, the pools of a slab
            disagree on block stride, block count, dtype or storage, a page
            leaves its block, or one storage is paged by block tables of
            different sizes or strides, so that a slab could cover bytes of
            another group's block.
    """
    members: dict[tuple[int, int, int], list[PoolEntry]] = {}
    for pool in layer_pools:
        group = int(pool.tag.rsplit(".g", 1)[1])
        if not 0 <= pool.storage_index < len(storage_banks):
            raise ManifestError(
                f"DSv4.1 slab: storage {pool.storage_index} of {pool.layer_name} "
                "has no bank placement"
            )
        family, bank, num_banks = storage_banks[pool.storage_index]
        if num_banks not in (1, 2) or not 0 <= bank < num_banks:
            raise ManifestError(
                f"DSv4.1 slab: storage {pool.storage_index} is bank {bank} of "
                f"{num_banks}; slabs cut a block in at most two halves"
            )
        block = pool.block_stride_bytes * num_banks
        half, odd = divmod(block, 2)
        start = bank * pool.block_stride_bytes + pool.base_offset_bytes
        end = start + max(region.extent_end_bytes for region in pool.regions)
        part = start // half if half else 0
        if odd or end > (part + 1) * half:
            raise ManifestError(
                f"DSv4.1 slab: {pool.layer_name} page [{start}, {end}) crosses "
                f"half of its {block}-byte block"
            )
        members.setdefault((group, family, part), []).append(pool)
    slabs: list[PoolEntry] = []
    block_geometry: dict[int, set[tuple[int, int]]] = {}
    for (group, family, part), pools in members.items():
        names = ",".join(pool.layer_name for pool in pools)
        geometry = {
            (
                pool.storage_index,
                pool.block_stride_bytes,
                pool.num_blocks,
                pool.dtype_tag,
            )
            for pool in pools
        }
        if len(geometry) != 1:
            raise ManifestError(
                f"DSv4.1 pools of group {group}, family {family}, half {part} "
                f"disagree on (storage, stride, blocks, dtype): {sorted(geometry)} "
                f"({names})"
            )
        ((storage_index, stride, num_blocks, dtype_tag),) = geometry
        start = min(pool.base_offset_bytes for pool in pools)
        end = max(
            pool.base_offset_bytes + region.extent_end_bytes
            for pool in pools
            for region in pool.regions
        )
        if start < 0 or end > stride:
            raise ManifestError(
                f"DSv4.1 slab of group {group} on storage {storage_index} "
                f"[{start}, {end}) leaves its {stride}-byte block ({names})"
            )
        block_geometry.setdefault(storage_index, set()).add((num_blocks, stride))
        slabs.append(
            PoolEntry(
                tag=dsv4_group_tag(f"{TAG_DSV41_SLAB}.f{family}.h{part}", group),
                layer_name=names,
                storage_index=storage_index,
                base_offset_bytes=start,
                block_stride_bytes=stride,
                num_blocks=num_blocks,
                regions=_dsv4_row_region(row_bytes=end - start, num_rows=1),
                dtype_tag=dtype_tag,
            )
        )
    for storage_index, geometry in block_geometry.items():
        if len(geometry) != 1:
            raise ManifestError(
                f"DSv4.1 storage {storage_index} is paged by block tables of "
                f"(blocks, stride) {sorted(geometry)}; a slab could cover "
                "another group's block"
            )
    return slabs


def _dsv41_chunk_slabs(
    slabs: Sequence[PoolEntry],
    chunk_groups: Mapping[int, int],
    chunk_bytes: int,
    *,
    companions: bool = False,
) -> list[PoolEntry]:
    """Splits each slab of a paged group into page-range chunks.

    The receiver uploads a pool's pages in one burst as soon as they land, and
    a host<->device copy the decode step issues meanwhile waits behind the
    whole burst: one slab of a long request is hundreds of MB. A chunk is the
    same slab (same storage, offset, stride and unit) under its own tag,
    carrying request pages [k * pages, (k + 1) * pages) of the group, with
    `pages = chunk_bytes // unit`; the connector registers and requests each
    chunk's pages as their own tag, so no single upload exceeds ~chunk_bytes.

    A slab whose chunk would hold every page (a scale companion of a few KiB
    per page) stays whole, unless `companions`: then it is split at the page
    count of the split slab before it in its group, and chunk k of it follows
    that slab's chunk k. A whole companion is one burst of one copy per page
    of the request, landing after all of the split slab's chunks; split, each
    piece lands and uploads beside the pages it belongs to.

    Args:
        slabs: The slab pools of `_dsv41_slab_pools`.
        chunk_groups: For each paged cache group (no window, no ring state),
            the most pages one request can hold; slabs of other groups, and
            slabs whose chunk would hold every page, stay whole. Producer and
            consumer must derive it alike (max model length / page tokens):
            the chunk count is part of the tag set.
        chunk_bytes: Largest upload of one chunk.
        companions: Split the slabs that would stay whole by the split slab
            before them in their group, as above.

    Returns:
        The slabs in order, a split slab replaced by its chunks in page order
        (each followed by its companions' chunks of the same pages), tagged
        `<slab>.k<chunk>x<pages per chunk>.g<group>`.
    """

    def chunk(slab: PoolEntry, index: int, pages: int) -> PoolEntry:
        base, group = slab.tag.rsplit(".g", 1)
        return dataclasses.replace(
            slab, tag=dsv4_group_tag(f"{base}.k{index}x{pages}", int(group))
        )

    # A whole slab, or the rows of a split one: row k is its chunk k and the
    # companions' chunks k.
    entries: list[PoolEntry | list[list[PoolEntry]]] = []
    lead: dict[int, tuple[list[list[PoolEntry]], int]] = {}
    for slab in slabs:
        group = int(slab.tag.rsplit(".g", 1)[1])
        max_pages = chunk_groups.get(group)
        (region,) = slab.regions
        pages = max(1, chunk_bytes // int(region.unit_bytes))
        if max_pages is not None and pages < max_pages:
            rows = [[chunk(slab, k, pages)] for k in range(-(-max_pages // pages))]
            lead[group] = (rows, pages)
            entries.append(rows)
        elif companions and group in lead:
            rows, pages = lead[group]
            for k, row in enumerate(rows):
                row.append(chunk(slab, k, pages))
        else:
            entries.append(slab)
    pools: list[PoolEntry] = []
    for entry in entries:
        if isinstance(entry, PoolEntry):
            pools.append(entry)
        else:
            pools.extend(pool for row in entry for pool in row)
    return pools


def dsv41_slab_chunk(tag: str) -> tuple[str, int, int] | None:
    """(slab tag, chunk index, pages per chunk) of a `_dsv41_chunk_slabs` tag,
    else None."""
    match = _DSV41_SLAB_CHUNK.search(tag)
    if match is None:
        return None
    slab = tag[: match.start()] + tag[match.end(2) :]
    return slab, int(match.group(1)), int(match.group(2))


def _dsv41_layer_pools(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_groups: Sequence[Any],
    raw_tensors: Sequence[Any],
    materialized: Any,
) -> tuple[list[PoolEntry], list[Any]]:
    """Per-(layer, array) pools of DeepSeek-V4.1, and the storages they use.

    Each pool's region is the page extent its kernels write; the slabs of
    `_dsv41_slab_pools` are unions of these extents.
    """
    layouts = getattr(materialized, "native_cache_layouts", None) or {}
    raw_by_layer = getattr(materialized, "native_raw_cache", None) or {}
    rope_pools = getattr(materialized, "rope_pools", None) or {}
    scale_pools = getattr(materialized, "scale_pools", None) or {}
    csa2_layers = frozenset(getattr(materialized, "csa2_layers", None) or ())
    swa_word_layers = frozenset(getattr(materialized, "swa_word_layers", None) or ())
    if not layouts:
        raise ManifestError("DSv4.1 materialized KV cache has no native_cache_layouts")

    def _swa_word_pairs(layer_name: str) -> bool:
        """Whether this SWA cache is written in the CSA2 word-pool pair layout.

        `write_swa_word_pool` (kernels/mla/paged_swa.py) does not store the
        page in the token-major order of the upstream view shape
        ([blocks, P, 1024 B]): see `_dsv41_swa_pair_pool` for the layout. A
        row-prefix transfer against the view would ship the wrong bytes of a
        partly filled page.

        Which layers use the word pool is a per-layer kernel property: the
        materialized cache carries the exact per-layer `_tpu_swa_words` flag
        (every FP8-KV layer of DeepSeek-V4.1 sets it). The owner's membership
        in `csa2_layers` is the fallback (`<owner>.swa_cache`).
        """
        if layer_name in swa_word_layers:
            return True
        if swa_word_layers:
            return False
        if not csa2_layers:
            return False
        owner = layer_name.rsplit(DSV41_SWA_CACHE_SUFFIX, 1)[0]
        return owner in csa2_layers or any(
            owner.startswith(name + ".") for name in csa2_layers
        )

    storages = _StorageTable()
    for raw in raw_tensors:
        storages.index_for(raw)

    pools: list[PoolEntry] = []
    claimed_ranges: dict[tuple[int, int], list[tuple[int, int, str]]] = {}

    def _claim_range(
        group_idx: int,
        storage_idx: int,
        base_offset: int,
        live_bytes: int,
        stride: int,
        layer: str,
    ) -> None:
        page_offset = base_offset % stride if stride > 0 else base_offset
        end_offset = page_offset + live_bytes
        if stride > 0 and end_offset > stride:
            raise ManifestError(
                f"DSv4.1 layer {layer} live range [{page_offset}, {end_offset}) "
                f"exceeds block stride {stride}"
            )
        existing = claimed_ranges.setdefault((group_idx, storage_idx), [])
        for prev_start, prev_end, prev_layer in existing:
            if page_offset < prev_end and prev_start < end_offset:
                raise ManifestError(
                    f"DSv4.1 layers {prev_layer} and {layer} overlap in "
                    f"(group={group_idx}, storage={storage_idx}): "
                    f"[{prev_start}, {prev_end}) vs [{page_offset}, {end_offset})"
                )
        existing.append((page_offset, end_offset, layer))

    for group_index, group in enumerate(kv_cache_groups):
        for layer_name in group.layer_names:
            if layer_name not in layouts:
                if layer_name in named_kv_caches:
                    # KV-sharing consumer layer aliasing a source layer's cache.
                    continue
                raise ManifestError(
                    f"DSv4.1 layer {layer_name} has no native cache layout"
                )
            raw = raw_by_layer.get(layer_name)
            if raw is None or isinstance(raw, tuple):
                raise ManifestError(
                    f"DSv4.1 layer {layer_name} requires a single-bank raw pool"
                )
            shape, dtype, stride_bytes, offset_bytes = layouts[layer_name]
            num_blocks, rows = int(shape[0]), int(shape[1])
            itemsize = int(
                getattr(dtype, "itemsize", 0)
                or _element_size(named_kv_caches[layer_name])
            )
            row_bytes = math.prod(int(d) for d in shape[2:]) * itemsize
            stride_bytes = int(stride_bytes)
            offset_bytes = int(offset_bytes)
            spec = _dsv4_layer_spec(group.kv_cache_spec, layer_name)
            tokens_per_state = int(getattr(spec, "tokens_per_state", 1) or 1)

            rope = rope_pools.get(layer_name)
            scale = scale_pools.get(layer_name)
            if isinstance(rope, tuple) or isinstance(scale, tuple):
                raise ManifestError(
                    f"DSv4.1 layer {layer_name} companion pool must be single-bank"
                )

            if layer_name.endswith(DSV4_STATE_CACHE_SUFFIX):
                kv_layer = dsv4_compressed_kv_layer_name(layer_name)
                tag_base = (
                    TAG_DSV4_STATE_IDX
                    if kv_layer.endswith(DSV4_INDEXER_CACHE_SUFFIX)
                    else TAG_DSV4_STATE_CSA
                )
            elif "swa_cache" in layer_name:
                tag_base = TAG_DSV4_SWA
            elif layer_name.endswith(DSV4_INDEXER_CACHE_SUFFIX):
                tag_base = f"{TAG_DSV4_IDX}.r{tokens_per_state}"
            else:
                has_companion = (rope is not None) or (scale is not None)
                base = TAG_DSV4_CSA_NOPE if has_companion else TAG_DSV4_HCA
                tag_base = f"{base}.r{tokens_per_state}"

            storage_index = storages.index_for(raw)
            if tag_base == TAG_DSV4_SWA and _element_size(raw) != 4:
                # DeepSeek-V4.1 private CSA2 SWA pool: its own BF16 [pages,
                # rows, width] owner (not a view of the shared int32 word
                # pool, see `_dsv41_swa_pair_pool` for that layout) that XLA
                # tiles ((8, 128), (2, 1)), so neither a token row nor a
                # plane is a byte range of the page. Pages
                # travel whole: a raw page copy is exact whatever the tiling,
                # and the rows past a partial tail page are rewritten by the
                # receiver before its window reads them.
                page_bytes = rows * row_bytes
                if stride_bytes < page_bytes:
                    raise ManifestError(
                        f"DSv4.1 SWA cache {layer_name} page stride {stride_bytes} "
                        f"is smaller than its {page_bytes}-byte page"
                    )
                _claim_range(
                    group_index,
                    storage_index,
                    offset_bytes,
                    page_bytes,
                    stride_bytes,
                    layer_name,
                )
                pools.append(
                    PoolEntry(
                        tag=dsv4_group_tag(tag_base, group_index),
                        layer_name=layer_name,
                        storage_index=storage_index,
                        base_offset_bytes=offset_bytes,
                        block_stride_bytes=stride_bytes,
                        num_blocks=num_blocks,
                        regions=_dsv4_row_region(row_bytes=page_bytes, num_rows=1),
                        dtype_tag=_dtype_tag(raw),
                    )
                )
                continue
            if tag_base == TAG_DSV4_SWA and _swa_word_pairs(layer_name):
                pool = _dsv41_swa_pair_pool(
                    layer_name=layer_name,
                    tag=dsv4_group_tag(TAG_DSV41_SWA_PAIRS, group_index),
                    storage_index=storage_index,
                    rows=rows,
                    row_bytes=row_bytes,
                    offset_bytes=offset_bytes,
                    stride_bytes=stride_bytes,
                    num_blocks=num_blocks,
                    dtype_tag=_dtype_tag(raw),
                )
                _claim_range(
                    group_index,
                    storage_index,
                    offset_bytes,
                    rows * row_bytes,
                    stride_bytes,
                    layer_name,
                )
                pools.append(pool)
                continue
            packed_fp8_index = (
                layer_name.endswith(DSV4_INDEXER_CACHE_SUFFIX)
                and itemsize == 1
                and row_bytes == DSV41_PACKED_FP8_INDEX_RECORD_BYTES
            )
            if packed_fp8_index:
                # Packed FP8 Index-K (upstream indexer_cache.PackedFP8IndexCacheRows):
                # a page of `rows` 132-byte records is stored transposed in
                # ceil(rows * 132 / 512) whole 512-byte owner rows, so no row
                # prefix of the page is a prefix of its tokens. The page travels
                # whole as one unit; a partial tail page ships its unused record
                # slots too, which the receiver's freshly allocated page ignores.
                owner_row_bytes = DSV41_OWNER_ROW_BYTES
                page_bytes = -(-rows * row_bytes // owner_row_bytes) * owner_row_bytes
                if (
                    offset_bytes % owner_row_bytes
                    or stride_bytes % owner_row_bytes
                    or (stride_bytes < page_bytes)
                ):
                    raise ManifestError(
                        f"DSv4.1 packed FP8 Index-K cache {layer_name} pages must "
                        f"be whole {owner_row_bytes}-byte owner rows: rows={rows}, "
                        f"page_bytes={page_bytes}, offset={offset_bytes}, "
                        f"stride={stride_bytes}"
                    )
                live_bytes = page_bytes
            else:
                live_bytes = rows * row_bytes
            _claim_range(
                group_index,
                storage_index,
                offset_bytes,
                live_bytes,
                stride_bytes,
                layer_name,
            )
            unit_rows, unit_bytes = rows, row_bytes
            if packed_fp8_index:
                unit_rows, unit_bytes = 1, live_bytes
            elif layer_name.endswith(DSV4_INDEXER_CACHE_SUFFIX):
                # Halfplane Index-K packs two records into each int32[128]
                # owner row (low/high 16 bits of every word), so a record is
                # not a byte range of its own: half a row carries half the
                # channels of both records. A page still covers whole owner
                # rows (IndexCacheRows enforces even rows, offset and stride),
                # so it travels as owner rows and a partial tail rounds up to
                # a whole row; the extra record is an unused sibling slot.
                slots = DSV41_INDEX_RECORDS_PER_ROW
                if rows % slots or offset_bytes % (row_bytes * slots) or (
                    stride_bytes % (row_bytes * slots)
                ):
                    raise ManifestError(
                        f"DSv4.1 Index-K cache {layer_name} pages must cover whole "
                        f"{slots}-record owner rows: rows={rows}, "
                        f"offset={offset_bytes}, stride={stride_bytes}"
                    )
                unit_rows, unit_bytes = rows // slots, row_bytes * slots
            pools.append(
                PoolEntry(
                    tag=dsv4_group_tag(tag_base, group_index),
                    layer_name=layer_name,
                    storage_index=storage_index,
                    base_offset_bytes=offset_bytes,
                    block_stride_bytes=stride_bytes,
                    num_blocks=num_blocks,
                    regions=_dsv4_row_region(
                        row_bytes=unit_bytes, num_rows=unit_rows
                    ),
                    dtype_tag=_dtype_tag(raw),
                )
            )

            if rope is not None:
                rope_row_bytes = 128
                rope_offset = offset_bytes // 4
                rope_stride = stride_bytes // 4
                rope_storage_index = storages.index_for(rope)
                rope_tag_base = f"{TAG_DSV4_CSA_ROPE}.r{tokens_per_state}"
                _claim_range(
                    group_index,
                    rope_storage_index,
                    rope_offset,
                    rows * rope_row_bytes,
                    rope_stride,
                    f"{layer_name}.rope",
                )
                pools.append(
                    PoolEntry(
                        tag=dsv4_group_tag(rope_tag_base, group_index),
                        layer_name=layer_name,
                        storage_index=rope_storage_index,
                        base_offset_bytes=rope_offset,
                        block_stride_bytes=rope_stride,
                        num_blocks=num_blocks,
                        regions=_dsv4_row_region(
                            row_bytes=rope_row_bytes, num_rows=rows
                        ),
                        dtype_tag=_dtype_tag(rope),
                    )
                )
            elif scale is not None:
                scale_row_bytes = 4
                scale_offset = offset_bytes // 128
                scale_stride = stride_bytes // 128
                scale_storage_index = storages.index_for(scale)
                scale_tag_base = f"{TAG_DSV4_CSA_ROPE}.scale.r{tokens_per_state}"
                _claim_range(
                    group_index,
                    scale_storage_index,
                    scale_offset,
                    rows * scale_row_bytes,
                    scale_stride,
                    f"{layer_name}.scale",
                )
                pools.append(
                    PoolEntry(
                        tag=dsv4_group_tag(scale_tag_base, group_index),
                        layer_name=layer_name,
                        storage_index=scale_storage_index,
                        base_offset_bytes=scale_offset,
                        block_stride_bytes=scale_stride,
                        num_blocks=num_blocks,
                        regions=_dsv4_row_region(
                            row_bytes=scale_row_bytes, num_rows=rows
                        ),
                        dtype_tag=_dtype_tag(scale),
                    )
                )

    if not pools:
        raise ManifestError("DSv4.1 admission produced no pool entries")
    return pools, storages.storages


def build_dsv4_pool_manifest(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_groups: Sequence[Any],
    raw_tensors: Sequence[Any],
    dsv41_materialized_kv: Any | None = None,
    chunk_groups: Mapping[int, int] | None = None,
) -> PoolManifest:
    """Builds the Pool Manifest for DeepSeek-V4, one pool per (layer, array).

    DSv4's caches alias: an SWA cache sits on a CSA NoPE array, a compressor
    state on its own compressed-KV array, both at byte offset 0. Only the
    allocator never giving one block ID to two cache groups keeps them apart,
    and Raiden cannot see that. So a tag names its group, and a byte-span
    registration always addresses the pages of one block table. DeepSeek-V4.1
    (`dsv41_materialized_kv`) with TPU_RAIDEN_DSV41_SLAB_POOLS folds them into
    one pool per (cache group, storage family, half block) instead, see
    `_dsv41_slab_pools`, and TPU_RAIDEN_DSV41_SLAB_CHUNK_BYTES splits the
    slabs of the groups in `chunk_groups` by page range, see
    `_dsv41_chunk_slabs`.

    DESIGN_DSV4_PD.md defines layer, array, cache group, pool and tag.
    """
    if not named_kv_caches:
        raise ManifestError("named_kv_caches is empty")
    if not kv_cache_groups:
        raise ManifestError("DSv4 admission needs at least one KV cache group")
    if dsv41_materialized_kv is not None:
        return _build_dsv41_pool_manifest(
            named_kv_caches=named_kv_caches,
            kv_cache_groups=kv_cache_groups,
            raw_tensors=raw_tensors,
            materialized=dsv41_materialized_kv,
            chunk_groups=chunk_groups,
        )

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
    _check_dsv4_group_block_counts(manifest)
    manifest.geometry_by_tag()  # raises on per-tag geometry divergence
    return manifest
