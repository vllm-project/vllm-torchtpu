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
"""Whole-page transfer descriptors bound to live Qwen pool owners.

This describes logical byte extents. Admission must still measure the TPU
layout and compare peer fingerprints before registering these descriptors.
"""

import dataclasses
import importlib.metadata
import math
import os
from collections.abc import Callable
from typing import Any

import torch
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
    EXPECTED_FA_MINOR_TO_MAJOR,
    EXPECTED_FA_TILES,
    canonical_layout_fingerprint,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    BINDING_ALIASED_RAW,
    ManifestError,
    PoolEntry,
    PoolManifest,
    RegionSpec,
    verify_storage_binding,
)
from vllm_torchtpu.kv_cache_materializer import (
    MaterializedKVCache,
    layer_to_pool_index,
)

from .pd import build_transfer_groups


def compressed_live_bytes(layout) -> int | None:
    """Bytes of an unpacked compressed-key page that hold keys, or None.

    One layer's keys for a page's tokens fill its first block_size / 128
    kernel pages (409,600 of 3,276,800 bytes on a TP1 stage's 3200-token
    page); the rest is padding a transfer need not carry.
    """
    if layout is None or getattr(layout, "compressed_slots", 1) != 1:
        return None
    if getattr(layout, "merged_compressed", False):
        # Merged keys are whole blocks of their own pool (no padding to trim).
        return None
    live = (
        layout.block_size // layout.kernel_block_size
    ) * layout.compressed_kernel_bytes
    return live if 0 < live < layout.page_bytes else None


def pool_tag(group_index: int, name: str) -> str:
    """Raiden pool tag of a cache owner's pages."""
    return f"qwen4.g{group_index}.{name}"


def qwen_staging_hints(
    pools, block_tokens: int, max_model_len: int, compressed_slots: int = 1
) -> list[int]:
    """Bounded host staging hints for a Qwen PD producer's pools, in pool order.

    tpu_sync sizes each storage's host arena as ``leases x max(hint)`` slots of
    one storage page, and a transfer leases one slot per distinct source block
    id it touches on that storage. The i-th layer of every cache group shares
    carrier i, and each group has its own block table, so a max-length
    transfer touches, per storage, ceil(max_model_len / block_tokens) pages of
    each main-KV and compressed-key group there and one page of each ring,
    PLE and GDN group. (Compressed-key sub-pages, ``compressed_slots`` > 1,
    pack that many blocks per physical page.)

    Every pool then reports the manager's largest storage sum (uniform):
    tpu_sync grows every host layer to the largest arena anyway, so a smaller
    hint saves no host memory, while a storage holding only GDN layers would
    otherwise get an arena of N x 2 slots and admit only N transfers at once.
    A pool of unknown kind gives all zeros, which keeps the full mirror.
    """
    from .pd_staging import owner_kind

    pools = list(pools)
    if not pools:
        return []
    if block_tokens <= 0 or max_model_len <= 0 or compressed_slots <= 0:
        raise ValueError("staging hints need positive block, length and slots")
    pages = math.ceil(max_model_len / block_tokens)
    per_kind = {
        "main": pages,
        "compressed": math.ceil(pages / compressed_slots),
        "ring": 1,
        "ple": 1,
        "gdn": 1,
    }
    main_tags = {
        str(p.tag) for p in pools if str(p.layer_name).endswith(".self_attn")
    }
    # storage -> {group: pages}; a group's layers sit on distinct storages
    by_storage: dict[int, dict[str, int]] = {}
    for pool in pools:
        try:
            kind = owner_kind(str(pool.layer_name))
        except ValueError:
            return [0] * len(pools)
        group = (
            str(pool.tag).split(".", 2)[1]
            if str(pool.tag).startswith("qwen4.")
            else str(pool.tag)
        )
        if (
            kind == "compressed"
            and str(pool.tag).removesuffix(".compressed_k") in main_tags
            and pool.base_offset_bytes == 0
        ):
            # Merged keys in the key-page form ride the main-KV group's IDs but
            # lease key-region pages of their own.
            group = str(pool.tag)
        groups = by_storage.setdefault(int(pool.storage_index), {})
        groups[group] = max(groups.get(group, 0), per_kind[kind])
    hint = max(sum(groups.values()) for groups in by_storage.values())
    return [hint] * len(pools)


def page_regions(name: str, page_bytes: int, compressed_live: int | None):
    """A pool's live region: whole pages, or a compressed-key page's keys."""
    if compressed_live is not None and name.endswith(".compressed_k"):
        return (RegionSpec("keys", 0, page_bytes, compressed_live, 1),)
    return (RegionSpec("page", 0, page_bytes, page_bytes, 1),)


def _leading_page_region(pool) -> bool:
    """One region at the start of each page: the whole page, or (compressed
    keys) its leading live bytes."""
    if len(pool.regions) != 1:
        return False
    region = pool.regions[0]
    stride = pool.block_stride_bytes
    return (
        region.offset_bytes == 0
        and region.stride_bytes == stride
        and region.num_units == 1
        and region.units_per_stride == 1
        and 0 < region.unit_bytes <= stride
        and (region.name == "page") == (region.unit_bytes == stride)
    )


def _group_of(groups, name: str) -> int:
    for group in groups:
        if name in group.layer_names:
            return group.group_index
    raise ManifestError(f"Qwen PD owner {name} has no group")


def merged_key_owner(name: str, owners) -> str | None:
    """The main-KV owner whose carrier region holds merged keys ``name``."""
    if name.endswith(".compressed_k") and name not in owners:
        main = name.removesuffix(".compressed_k")
        if main in owners:
            return main
    return None


@dataclasses.dataclass(frozen=True)
class MergedKeyPages:
    """Where merged compressed keys sit for a key-page pool.

    With ``build_transfer_manifest(..., key_pages=True)``, main-KV block ``b``'s
    keys are bytes ``[offset, offset + key_bytes)`` of carrier page
    ``scheduler_pages + b // columns``.
    """

    scheduler_pages: int
    columns: int
    key_bytes: int

    def locate(self, block: int) -> tuple[int, int]:
        """Return ``(carrier page, byte offset)`` of ``block``'s keys."""
        return (
            self.scheduler_pages + block // self.columns,
            (block % self.columns) * self.key_bytes,
        )


def merged_key_pages(num_blocks: int, layout) -> MergedKeyPages:
    """Key-page geometry of a merged layout over ``num_blocks`` scheduler pages."""
    if layout.merged_key_span != 1:
        raise ManifestError("Qwen PD key pages need one page of keys a main-KV ID")
    columns = layout.compressed_columns_per_page
    return MergedKeyPages(num_blocks, columns, layout.page_bytes // columns)


def is_key_page_pool(pool, owners) -> bool:
    """Whether ``pool`` is a merged-key pool listing whole carrier pages (offset 0)."""
    return merged_key_owner(str(pool.layer_name), owners) is not None and (
        pool.base_offset_bytes == 0
    )


def build_transfer_manifest(
    config: KVCacheConfig,
    materialized: MaterializedKVCache,
    layout=None,
    *,
    key_pages: bool = False,
) -> PoolManifest:
    """Bind every scheduler group to full pages in the actual FP8 carrier.

    Distinct groups may share a carrier but use different block tables. Tags
    therefore identify the group and layer; transport must filter by group.
    Copying entire pages preserves all overlaid state bytes without a dtype
    conversion. This first path requires matching layer-major peer layouts.

    ``key_pages`` (merged compressed keys, routed TP1 producer): each layer's
    key pool lists whole pages of its carrier (the scheduler pages and the key
    region after them), and a transfer names the region page and byte offset
    of each block's keys (``MergedKeyPages``).
    """
    if materialized.bm_pool_layout is not None:
        raise NotImplementedError("Qwen PD initially requires layer-major pools")
    if config.num_blocks <= 0:
        raise ManifestError("Qwen PD needs a positive pool capacity")
    groups = build_transfer_groups(config.kv_cache_groups)
    owners = {name for group in groups for name in group.layer_names}
    if owners != set(materialized.kv_caches) or owners != set(
        materialized.layer_to_raw
    ):
        raise ManifestError("Qwen PD must bind every live cache owner exactly once")
    placements = layer_to_pool_index(config)
    storages = materialized.raw_tensors
    if len({id(raw) for raw in storages}) != len(storages):
        raise ManifestError("Qwen PD raw storage list repeats a carrier")
    pools = []
    referenced = set()
    compressed_live = compressed_live_bytes(layout)
    merged = bool(getattr(layout, "merged_compressed", False))
    region_pages = layout.compressed_region_pages(config.num_blocks) if merged else 0
    # Key pages: every pool of a carrier spans its N + R pages so tpu_sync can
    # stage the storage in bounded whole-page leases.
    pool_blocks = config.num_blocks + (region_pages if key_pages else 0)
    for group in groups:
        page_bytes = config.kv_cache_groups[
            group.group_index
        ].kv_cache_spec.page_size_bytes
        used = set()
        for name in group.layer_names:
            index = placements[name]
            if index < 0 or index >= len(storages):
                raise ManifestError(f"Qwen PD owner {name} has no raw carrier")
            raw = storages[index]
            cache = materialized.kv_caches[name]
            tensors = cache if isinstance(cache, list) else [cache]
            if (
                materialized.layer_to_raw[name] is not raw
                or len(tensors) != 1
                or tensors[0] is not raw
            ):
                raise ManifestError(f"Qwen PD owner {name} is not its live carrier")
            if index in used:
                raise ManifestError("Two owners in one group overlap the same carrier")
            used.add(index)
            referenced.add(index)
            if (
                raw.dtype != torch.float8_e4m3fn
                or raw.storage_offset() != 0
                or not raw.is_contiguous()
                or raw.numel() * raw.element_size()
                != (config.num_blocks + region_pages) * page_bytes
            ):
                raise ManifestError(f"Qwen PD owner {name} has incompatible FP8 pages")
            pools.append(
                PoolEntry(
                    tag=pool_tag(group.group_index, name),
                    layer_name=name,
                    storage_index=index,
                    base_offset_bytes=0,
                    block_stride_bytes=page_bytes,
                    num_blocks=pool_blocks,
                    regions=page_regions(name, page_bytes, compressed_live),
                    dtype_tag="qwen4-whole-fp8-page-v1",
                )
            )
    if merged:
        # QWEN4_EXP_MERGE_COMPRESSED_K: each QSA layer's compressed keys live
        # after the scheduler pages of its main-KV carrier; expose them as
        # their own pool indexed by the main-KV group's block IDs.
        span = layout.merged_key_span
        key_stride = span * layout.page_bytes // layout.compressed_columns_per_page
        if key_pages and span != 1:
            raise ManifestError("Qwen PD key pages serve a TP1 producer without PCP")
        main_pools = [p for p in pools if p.layer_name.endswith(".self_attn")]
        for main in main_pools:
            name = main.layer_name + ".compressed_k"
            tag = pool_tag(_group_of(groups, main.layer_name), name)
            if key_pages:
                pools.append(
                    PoolEntry(
                        tag=tag,
                        layer_name=name,
                        storage_index=main.storage_index,
                        base_offset_bytes=0,
                        block_stride_bytes=main.block_stride_bytes,
                        num_blocks=pool_blocks,
                        regions=main.regions,
                        dtype_tag="qwen4-whole-fp8-page-v1",
                    )
                )
                continue
            pools.append(
                PoolEntry(
                    tag=tag,
                    layer_name=name,
                    storage_index=main.storage_index,
                    base_offset_bytes=config.num_blocks * main.block_stride_bytes,
                    block_stride_bytes=key_stride,
                    num_blocks=config.num_blocks,
                    regions=(RegionSpec("page", 0, key_stride, key_stride, 1),),
                    dtype_tag="qwen4-whole-fp8-page-v1",
                )
            )
    if referenced != set(range(len(storages))):
        raise ManifestError("Qwen PD contains an unreferenced raw carrier")
    manifest = PoolManifest(BINDING_ALIASED_RAW, list(storages), pools)
    verify_storage_binding(manifest, materialized.kv_caches, storages)
    return manifest


def _device_layout(tensor: torch.Tensor) -> Any:
    from torch_tpu._internal.compile import tpu_torch_compile

    return tpu_torch_compile.get_device_layout_if_materialized(tensor)


def measure_transfer_layout(
    manifest: PoolManifest,
    *,
    layout_getter: Callable[[torch.Tensor], Any] = _device_layout,
    package_version: Callable[[str], str] = importlib.metadata.version,
) -> tuple[str, dict[str, Any]]:
    """Fail closed unless every live carrier has whole, unpadded native pages.

    Matching peers may have different capacities, but must have the same page
    encoding. Model/checkpoint, scales and rank ownership are separate admission
    checks. This observation does not fence future device writes or transfers.
    """
    if not manifest.storages or not manifest.pools:
        raise ManifestError("Qwen PD layout needs live pools")
    carriers = []
    for index, raw in enumerate(manifest.storages):
        layout = layout_getter(raw)
        if layout is None:
            raise ManifestError("Qwen PD carrier has no materialized TPU layout")
        order, tiles, bits = layout
        order = tuple(int(x) for x in order)
        tiles = tuple(tuple(int(x) for x in tile) for tile in tiles)
        shape = tuple(raw.shape)
        if (
            raw.dtype != torch.float8_e4m3fn
            or len(shape) != len(EXPECTED_FA_MINOR_TO_MAJOR)
            or order != EXPECTED_FA_MINOR_TO_MAJOR
            or tiles != EXPECTED_FA_TILES
            or bits not in (0, 8)
        ):
            raise ManifestError("Qwen PD carrier has an unsupported native layout")
        # The admitted nested tiling only tiles the two innermost axes. Both
        # must be full tiles so physical padding cannot alter page strides.
        if any(dim % tile for dim, tile in zip(shape[-2:], tiles[0])):
            raise ManifestError("Qwen PD carrier would have native tile padding")
        row_bytes = math.prod(shape[1:])
        token_row = row_bytes // shape[1]
        pools = [p for p in manifest.pools if p.storage_index == index]
        if not pools:
            raise ManifestError("Qwen PD layout has an unreferenced carrier")
        for pool in pools:
            # Whole pages from offset 0; merged compressed keys
            # (QWEN4_EXP_MERGE_COMPRESSED_K) add whole-row blocks in the region
            # after them. Either way a pool stays inside its carrier.
            whole = (
                pool.base_offset_bytes == 0 and pool.block_stride_bytes % row_bytes == 0
            )
            keys = (
                pool.layer_name.endswith(".compressed_k")
                and pool.block_stride_bytes % token_row == 0
                and pool.base_offset_bytes % row_bytes == 0
            )
            if (
                pool.block_stride_bytes <= 0
                or not (whole or keys)
                or pool.base_offset_bytes + pool.num_blocks * pool.block_stride_bytes
                > raw.nbytes
                or not _leading_page_region(pool)
            ):
                raise ManifestError("Qwen PD pages do not partition the native carrier")
        carriers.append(
            dict(
                shape_per_kernel_page=list(shape[1:]),
                minor_to_major=list(order),
                tiles=[list(t) for t in tiles],
                element_bits=8,
            )
        )
    if any(
        p.storage_index < 0 or p.storage_index >= len(carriers) for p in manifest.pools
    ):
        raise ManifestError("Qwen PD pool references an unknown carrier")
    # TPU_RAIDEN_FINGERPRINT_VERSION_OVERRIDE=torch_tpu=X,libtpu=Y states the
    # runtime versions a peer on another runtime build reports, for legs that
    # run different torch_tpu builds over the same page encoding (a PP x PCP
    # producer needs a torch_tpu with stage meshes; its decode may not).
    versions = {
        "torch_tpu": package_version("torch_tpu"),
        "libtpu": package_version("libtpu"),
    }
    override = os.environ.get(  # experimental-env-read: deployment config
        "TPU_RAIDEN_FINGERPRINT_VERSION_OVERRIDE", ""
    )  # experimental-env-read: cross-build fingerprint override
    for item in filter(None, (part.strip() for part in override.split(","))):
        name, _, value = item.partition("=")
        if name not in versions or not value:
            raise ManifestError(
                f"TPU_RAIDEN_FINGERPRINT_VERSION_OVERRIDE entry {item!r}: "
                "expected torch_tpu=<version> or libtpu=<version>"
            )
        versions[name] = value
    payload = dict(
        schema="qwen4-whole-fp8-page-layout-v1",
        torch_tpu=versions["torch_tpu"],
        libtpu=versions["libtpu"],
        carriers=carriers,
        pools=[
            dict(
                tag=p.tag,
                storage_index=p.storage_index,
                block_stride_bytes=p.block_stride_bytes,
                dtype_tag=p.dtype_tag,
            )
            for p in manifest.pools
        ],
    )
    return canonical_layout_fingerprint(payload), payload
