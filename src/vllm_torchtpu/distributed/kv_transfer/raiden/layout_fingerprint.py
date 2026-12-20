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
"""Physical-layout identity used by raw Raiden FA transfers.

The Stage-3 data path copies PjRt bytes without materializing a logical torch
tensor.  Admission therefore measures the physical layout of an already
materialized FA cache and registers a canonical fingerprint with the Raiden
controller.  The controller compares fingerprints before it emits a plan.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from collections.abc import Callable, Mapping
from typing import Any

from vllm_torchtpu import envs as tpu_envs

from .pool_manifest import (
    TAG_DSA_IDX,
    TAG_FA,
    TAG_GDN_CONV,
    TAG_GDN_SSM,
    TAG_MLA_NOPE,
    TAG_MLA_ROPE,
    TAG_MM3_DRAFT,
    TAG_MM3_IDX,
    TAG_MM3_KV,
    TAG_MM3_SCALE,
    PoolManifest,
    gdn_state_unit_bytes,
)
from .tags import class_tag, libtpu_key


def _row_major_minor_to_major(rank: int) -> tuple[int, ...]:
    """Row-major order for a rank-``rank`` tensor.

    XLA lists dimensions minor to major, so row-major counts down: (1, 0) for
    a matrix, (3, 2, 1, 0) for the rank-4 page caches. Nothing here is
    model-specific; the rank picks the value.
    """
    return tuple(range(rank - 1, -1, -1))


# FA storages are rank 5 (6 with a leading block-major region axis); packed-row
# page caches are rank >= 4 (plus rank-3 word rows), checked via
# `_row_major_minor_to_major(len(shape))`.
EXPECTED_FA_MINOR_TO_MAJOR = _row_major_minor_to_major(5)
EXPECTED_BLOCK_MAJOR_FA_MINOR_TO_MAJOR = _row_major_minor_to_major(6)
EXPECTED_FA_TILES = ((4, 128), (4, 1))
FA_LAYOUT_FINGERPRINT_SCHEMA = "qwen35-fa-raw-layout-fingerprint-v1"
GLM_MLA_LAYOUT_FINGERPRINT_SCHEMA = "glm-mla-raw-layout-fingerprint-v1"
KIMI_K3_LAYOUT_FINGERPRINT_SCHEMA = "kimi-k3-row-layout-fingerprint-v1"
DSV4_LAYOUT_FINGERPRINT_SCHEMA = "dsv4-raw-layout-fingerprint-v1"
MINIMAX_M3_LAYOUT_FINGERPRINT_SCHEMA = "minimax-m3-raw-layout-fingerprint-v1"
MINIMAX_M3_PACKED_LAYOUT_FINGERPRINT_SCHEMA = "minimax-m3-packed-layout-fingerprint-v1"
MINIMAX_M3_SPLIT_PACKED_LAYOUT_FINGERPRINT_SCHEMA = (
    "minimax-m3-split-packed-layout-fingerprint-v1"
)


def canonical_layout_fingerprint(value: str | Mapping[str, Any]) -> str:
    """Return a stable identity for a calibrated physical-layout payload."""
    if isinstance(value, str):
        result = value.strip()
        if not result:
            raise ValueError("layout fingerprint must not be empty")
        return result
    if not isinstance(value, Mapping):
        raise TypeError("layout fingerprint must be a string or mapping")
    encoded = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def fa_page_tokens(manifest: PoolManifest) -> int:
    """Derive and validate the common page geometry of every FA pool."""
    if not isinstance(manifest, PoolManifest):
        raise TypeError("manifest must be a PoolManifest")
    page_tokens: set[int] = set()
    for pool in manifest.pools:
        if class_tag(pool.tag) != TAG_FA:
            continue
        if len(pool.regions) != 1:
            raise ValueError(
                "FA page geometry requires exactly one live region per pool"
            )
        region = pool.regions[0]
        tokens = int(region.num_units)
        if tokens <= 0:
            raise ValueError("FA page geometry must be positive")
        page_tokens.add(tokens)
    if not page_tokens:
        raise ValueError("FA page geometry requires an admitted FA pool")
    if len(page_tokens) != 1:
        raise ValueError(
            f"FA page geometry differs across pools: {sorted(page_tokens)}"
        )
    return next(iter(page_tokens))


def expected_fa_minor_to_major(kv_layout: str | None) -> tuple[int, ...]:
    """Returns the expected FA minor-to-major dimension order for ``kv_layout``.

    The block-major pool adds a leading region dimension while preserving the
    two minor tiled dimensions, keeping the intra-page byte layout identical to
    the layer-major pool.
    """
    if kv_layout == "block-major":
        return EXPECTED_BLOCK_MAJOR_FA_MINOR_TO_MAJOR
    return EXPECTED_FA_MINOR_TO_MAJOR


def _default_layout_getter(tensor: Any) -> Any:
    from torch_tpu._internal.compile import tpu_torch_compile

    return tpu_torch_compile.get_device_layout_if_materialized(tensor)


def measured_fa_layout_fingerprint(
    manifest: PoolManifest,
    *,
    block_major: bool = False,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Measure the admitted FA storage layout and return its E0' identity.

    When ``block_major`` is True, the backing storage is the merged
    block-major pool (which shares the same intra-page tiling under an extra
    leading dimension). Recording ``kv_layout`` in the fingerprint payload
    ensures disaggregated peers with mismatched pool layouts fail closed at
    plan time.

    ``layout_getter`` and ``package_version`` are injectable so the canonical
    payload can be regression-tested on hosts without a TPU runtime.
    """
    if not isinstance(manifest, PoolManifest):
        raise TypeError("manifest must be a PoolManifest")
    fa_pools = [pool for pool in manifest.pools if class_tag(pool.tag) == TAG_FA]
    if not fa_pools:
        raise ValueError("layout fingerprint requires an admitted FA pool")
    fa_pool = fa_pools[0]
    try:
        tensor = manifest.storages[fa_pool.storage_index]
    except IndexError as exc:
        raise ValueError("FA pool storage index is outside the manifest") from exc

    getter = layout_getter or _default_layout_getter
    layout = getter(tensor)
    if layout is None:
        raise RuntimeError("admitted FA storage has no materialized TPU layout")
    raw_minor_to_major, raw_tiles, raw_element_bits = layout
    minor_to_major = tuple(int(dim) for dim in raw_minor_to_major)
    tiles = tuple(tuple(int(dim) for dim in tile) for tile in raw_tiles)
    element_bits = int(raw_element_bits or 8)
    kv_layout = "block-major" if block_major else "layer-major"
    expected_minor_to_major = expected_fa_minor_to_major(kv_layout)
    if minor_to_major != expected_minor_to_major:
        raise RuntimeError(
            "FA layout failed E0' minor-to-major gate: "
            f"measured={minor_to_major} "
            f"expected={expected_minor_to_major}"
        )
    if tiles != EXPECTED_FA_TILES:
        raise RuntimeError(
            "FA layout failed E0' tile gate: "
            f"measured={tiles} expected={EXPECTED_FA_TILES}"
        )
    if element_bits != 8:
        raise RuntimeError(
            "FA layout failed E0' element-size gate: "
            f"measured={element_bits} expected=8"
        )

    version = package_version or importlib.metadata.version
    payload: dict[str, Any] = {
        "schema": FA_LAYOUT_FINGERPRINT_SCHEMA,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "minor_to_major": list(minor_to_major),
        "tiles": [list(tile) for tile in tiles],
        "element_size_in_bits": element_bits,
        "kv_layout": kv_layout,
        # GDN conv state layout version.  Both sides of a disagg pair must
        # agree: the byte-span convention (segment-major Q/K, or the QK
        # pair-blocked spans an older build may still emit) is baked into
        # the transfer plan, and the geometries are size-identical, so a
        # mixed pair would not otherwise fail closed.  The controller
        # compares fingerprints before emitting a plan.
        "gdn_conv_layout": (
            "qk-pair-v1" if tpu_envs.TPU_GDN_CONV_QK_PAIR_LAYOUT else "legacy-split-qk"
        ),
    }
    # The conv and SSM state dtypes are not visible in the layout version or
    # the FA geometry, so a peer on another state dtype would otherwise pair.
    unit_bytes = gdn_state_unit_bytes(manifest)
    if unit_bytes:
        payload["gdn_state_unit_bytes"] = unit_bytes
    return canonical_layout_fingerprint(payload), payload


__all__ = [
    "DSV4_LAYOUT_FINGERPRINT_SCHEMA",
    "EXPECTED_BLOCK_MAJOR_FA_MINOR_TO_MAJOR",
    "EXPECTED_FA_MINOR_TO_MAJOR",
    "EXPECTED_FA_TILES",
    "FA_LAYOUT_FINGERPRINT_SCHEMA",
    "GLM_MLA_LAYOUT_FINGERPRINT_SCHEMA",
    "KIMI_K3_LAYOUT_FINGERPRINT_SCHEMA",
    "canonical_layout_fingerprint",
    "expected_fa_minor_to_major",
    "fa_page_tokens",
    "measured_dsv4_layout_fingerprint",
    "measured_fa_layout_fingerprint",
    "measured_glm_layout_fingerprint",
    "measured_kimi_k3_layout_fingerprint",
]


def measured_kimi_k3_layout_fingerprint(
    manifest: PoolManifest,
    *,
    page_tokens: int,
    state_fragment_heads: int,
    state_fragments: int,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Normalize the existing packed-row fingerprint across Kimi TP sizes."""
    if state_fragment_heads <= 0:
        raise ValueError("state_fragment_heads must be positive")
    if state_fragments <= 0:
        raise ValueError("state_fragments must be positive")
    if not any(pool.tag == TAG_FA for pool in manifest.pools):
        raise ValueError("Kimi layout fingerprint requires an FA pool")
    version = package_version or importlib.metadata.version
    payload: dict[str, Any] = {
        "schema": KIMI_K3_LAYOUT_FINGERPRINT_SCHEMA,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        # The planner splits at destination page boundaries, so Kimi compares
        # physical rows independent of the role's page size.
        "layouts": _measure_packed_row_layouts(
            manifest,
            page_tokens=page_tokens,
            layout_getter=layout_getter,
            include_page_shape=False,
        ),
    }

    state_layouts: dict[str, int] = {}
    for pool in manifest.pools:
        state_tag = next(
            (tag for tag in (TAG_GDN_CONV, TAG_GDN_SSM) if pool.tag.startswith(tag)),
            None,
        )
        if state_tag is None:
            continue
        live_bytes = pool.live_bytes_per_block
        if live_bytes % state_fragments:
            raise ValueError(
                "Kimi live state must divide into source-sized "
                f"fragments: tag={pool.tag}"
            )
        fragment_bytes = live_bytes // state_fragments
        known = state_layouts.setdefault(state_tag, fragment_bytes)
        if known != fragment_bytes:
            raise ValueError(f"Kimi {state_tag} pools disagree on live state")
    if set(state_layouts) != {TAG_GDN_CONV, TAG_GDN_SSM}:
        raise ValueError("Kimi layout requires gdn.conv and gdn.ssm pools")
    payload["gdn_state_layouts"] = state_layouts
    payload["gdn_conv_layout"] = "kda-rank-blocked-tap-qkv-head-dim-fp32-v1"
    payload["state_fragment_heads"] = int(state_fragment_heads)
    return canonical_layout_fingerprint(payload), payload


def measured_glm_layout_fingerprint(
    manifest: PoolManifest,
    *,
    page_tokens: int,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
    hash_indexer: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Fingerprint of the admitted GLM cache layout, compared across peers.

    Hash per-page geometry only: both peers must agree on it, but they size
    their pools independently.

    ``hash_indexer=False`` leaves the indexer class out of the hash (every
    pool is still validated): a pipeline stage whose layers reuse an earlier
    layer's top-k holds no indexer cache, yet must fingerprint identically to
    a destination holding every layer.
    """
    layouts = _measure_packed_row_layouts(
        manifest,
        page_tokens=page_tokens,
        layout_getter=layout_getter,
        include_page_shape=True,
    )
    if not hash_indexer:
        layouts.pop(TAG_DSA_IDX, None)
    version = package_version or importlib.metadata.version
    payload = {
        "schema": GLM_MLA_LAYOUT_FINGERPRINT_SCHEMA,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "page_tokens": int(page_tokens),
        "layouts": layouts,
    }
    return canonical_layout_fingerprint(payload), payload


def measured_dsv4_layout_fingerprint(
    manifest: PoolManifest,
    *,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Fingerprint of the admitted DeepSeek-V4 cache layout.

    No ``page_tokens``: each DSv4 role pages at its own size, so the page shape
    is recorded per tag rather than checked against one number.
    """
    layouts = _measure_packed_row_layouts(
        manifest, page_tokens=None, layout_getter=layout_getter, include_page_shape=True
    )
    version = package_version or importlib.metadata.version
    payload = {
        "schema": DSV4_LAYOUT_FINGERPRINT_SCHEMA,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "layouts": layouts,
    }
    return canonical_layout_fingerprint(payload), payload


def _measure_packed_row_layouts(
    manifest: PoolManifest,
    *,
    page_tokens: int | None,
    layout_getter: Callable[[Any], Any] | None,
    include_page_shape: bool,
) -> dict[str, Any]:
    """Validate live packed-row storage for the model-specific fingerprints.

    The transfer copies raw bytes, so a prefix of rows must also be a byte
    prefix of the page. That only holds for the natural row-major
    [blocks, rows, ..., packing, width] physical order (rank >= 4), so reject
    anything else -- for every pool, since one odd layer would corrupt just
    that layer.

    Pass ``page_tokens`` when every tag shares one page, which GLM and Kimi do
    and DSv4 does not. DSv4's CSA arrays are rank-3 int32 word rows instead,
    checked as packing-1 rows under one full-width tile level.
    """
    if not isinstance(manifest, PoolManifest):
        raise TypeError("manifest must be a PoolManifest")
    if page_tokens is not None and page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    getter = layout_getter or _default_layout_getter

    # Keyed by class tag: per-layer tags describe the same physical layout
    # per class, and a producer holding a layer subset must fingerprint
    # identically to the destination holding every layer.
    per_tag: dict[str, Any] = {}
    shape_by_tag: dict[str, tuple[int, ...]] = {}
    for pool in manifest.pools:
        tag = class_tag(pool.tag)
        tensor = manifest.storages[pool.storage_index]
        shape = tuple(int(dim) for dim in getattr(tensor, "shape", ()))
        word_rows = len(shape) == 3 and int(tensor.element_size()) == 4
        if len(shape) < 4 and not word_rows:
            raise RuntimeError(
                f"admitted {pool.tag} storage must be rank>=4: shape={shape}"
            )
        known = shape_by_tag.setdefault(tag, shape)
        if known != shape:
            raise RuntimeError(
                f"admitted {pool.tag} storages disagree on shape: {known} vs {shape}"
            )
        layout = getter(tensor)
        if layout is None:
            raise RuntimeError(
                f"admitted {pool.tag} storage has no materialized TPU layout"
            )
        raw_minor_to_major, raw_tiles, _ = layout
        minor_to_major = tuple(int(dim) for dim in raw_minor_to_major)
        tiles = tuple(tuple(int(dim) for dim in tile) for tile in raw_tiles)
        # The measured element bits are unreliable (0 for these tensors);
        # the dtype is authoritative.
        element_bits = 8 * int(tensor.element_size())
        rows, width = shape[1], shape[-1]
        packing = 1 if word_rows else shape[-2]
        if page_tokens is not None:
            if tag == TAG_MLA_NOPE:
                page_rows_tokens = rows
            elif word_rows and tag == TAG_MLA_ROPE:
                page_rows_tokens = rows * (page_tokens // rows) if rows else 0
            else:
                page_rows_tokens = rows * packing
            if page_rows_tokens != page_tokens:
                raise RuntimeError(
                    f"{pool.tag} page geometry {rows}x{packing} does not "
                    f"match page_tokens {page_tokens}"
                )
        expected_order = _row_major_minor_to_major(len(shape))
        if minor_to_major != expected_order:
            raise RuntimeError(
                "Packed-row transfers require the natural physical order: "
                f"tag={pool.tag}, layer={pool.layer_name}, "
                f"minor_to_major={minor_to_major}"
            )
        if word_rows:
            # A row prefix is a byte prefix only under one tile level that
            # spans the row and divides the page. XLA shrinks the (8, 128)
            # tile on pages under 8 rows rather than padding them.
            tiles_ok = _word_row_tiles_valid(tiles, rows, width)
        else:
            tiles_ok = _packed_row_tiles_valid(tiles, packing)
        if not tiles_ok:
            raise RuntimeError(
                "Packed-row transfers require the packed tile shape "
                f"(({packing},128),({packing},1)): tag={pool.tag}, "
                f"layer={pool.layer_name}, tiles={tiles}"
            )
        entry: dict[str, Any] = {
            "row_bytes": math.prod(shape[2:]) * element_bits // 8,
            "minor_to_major": list(minor_to_major),
            "tiles": [list(tile) for tile in tiles],
            "element_size_in_bits": element_bits,
        }
        if include_page_shape:
            entry["page_shape"] = (
                [rows, packing, width] if word_rows else list(shape[1:])
            )
        existing = per_tag.get(tag)
        if existing is None:
            per_tag[tag] = entry
        elif existing != entry:
            raise RuntimeError(
                f"admitted {pool.tag} ({pool.layer_name}) physical layout "
                f"diverges within tag: {existing} vs {entry}"
            )
    return per_tag


def _word_row_tiles_valid(
    tiles: tuple[tuple[int, ...], ...], rows: int, width: int
) -> bool:
    return (
        len(tiles) == 1
        and len(tiles[0]) == 2
        and tiles[0][0] > 0
        and tiles[0][1] == width
        and rows % tiles[0][0] == 0
    )


def _packed_row_tiles_valid(tiles: tuple[tuple[int, ...], ...], packing: int) -> bool:
    return tiles == ((packing, 128), (packing, 1))


def measured_minimax_m3_layout_fingerprint(
    manifest: PoolManifest,
    *,
    page_tokens: int,
    tp_size: int,
    dcp_size: int,
    interleave_size: int,
    draft_sliding_window: int | None = None,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Measure every MiniMax M3 pool's physical TPU layout and hash it.

    Fails closed if any pool has unexpected physical tiling, padding, or
    dimension order, or if producer and consumer differ in TP/DCP/interleave,
    cache dtype, shared-scale grouping, or DSpark presence.
    """
    if not isinstance(manifest, PoolManifest):
        raise TypeError("manifest must be a PoolManifest")
    if page_tokens <= 0 or tp_size <= 0 or dcp_size <= 0:
        raise ValueError(
            f"page_tokens={page_tokens}, tp_size={tp_size}, dcp_size={dcp_size} "
            "must be positive"
        )
    if dcp_size > 1 and interleave_size <= 0:
        raise ValueError(f"interleave_size must be positive when dcp_size={dcp_size}")

    expected_ranks = {
        TAG_MM3_SCALE: 3,
        TAG_MM3_KV: 4,
        TAG_MM3_IDX: 4,
        TAG_MM3_DRAFT: 5,
    }
    pool_counts: dict[str, int] = {}
    pool_meta: dict[str, tuple[int, str]] = {}
    for pool in manifest.pools:
        tag = class_tag(pool.tag)
        expected_rank = expected_ranks.get(tag)
        if expected_rank is None:
            raise RuntimeError(f"Unsupported MiniMax M3 pool tag {pool.tag!r}")
        tensor = manifest.storages[pool.storage_index]
        shape = tuple(int(dim) for dim in tensor.shape)
        if len(shape) != expected_rank or (
            tag == TAG_MM3_SCALE and int(tensor.element_size()) != 4
        ):
            raise RuntimeError(
                f"MiniMax M3 {pool.tag} ({pool.layer_name}) expected rank-"
                f"{expected_rank} storage, got shape={shape}, "
                f"element_size={int(tensor.element_size())}"
            )
        pool_counts[tag] = pool_counts.get(tag, 0) + 1
        meta = (pool.block_stride_bytes, pool.dtype_tag)
        known_meta = pool_meta.setdefault(tag, meta)
        if known_meta != meta:
            raise RuntimeError(
                f"MiniMax M3 {pool.tag} ({pool.layer_name}) metadata diverges "
                f"within tag: {known_meta} vs {meta}"
            )

    per_tag = _measure_packed_row_layouts(
        manifest,
        page_tokens=None,
        layout_getter=layout_getter,
        include_page_shape=True,
    )
    for tag, count in pool_counts.items():
        block_stride_bytes, dtype_tag = pool_meta[tag]
        per_tag[tag]["block_stride_bytes"] = block_stride_bytes
        per_tag[tag]["dtype_tag"] = dtype_tag
        per_tag[tag]["pool_count"] = count

    version = package_version or importlib.metadata.version
    payload: dict[str, Any] = {
        "schema": MINIMAX_M3_LAYOUT_FINGERPRINT_SCHEMA,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "page_tokens": page_tokens,
        "tp_size": tp_size,
        "dcp_size": dcp_size,
        "interleave_size": interleave_size if dcp_size > 1 else 0,
        "layouts": per_tag,
    }
    if draft_sliding_window is not None:
        payload["draft_kv_swa_window"] = int(draft_sliding_window)
    return canonical_layout_fingerprint(payload), payload


def measured_packed_staging_layout_fingerprint(
    *,
    schema: str,
    tag: str,
    raw_manifest: PoolManifest,
    packed_manifest: PoolManifest,
    staging_layout: Any,
    raw_fingerprint: str,
    raw_payload: dict[str, Any],
    page_tokens: int,
    tp_size: int,
    dcp_size: int,
    interleave_size: int,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
    staging_tensor: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    """Measure and hash a 1-storage packed staging buffer over a raw fingerprint.

    Independent of ``num_blocks`` and ``staging_rows`` so producer and consumer
    can size their KV pools and staging depths independently while failing
    closed on any mismatch in per-page byte order, offsets, padding, tiling,
    or underlying raw pool geometry.

    A DMA ``staging_layout`` (stage3_wire_dma) measures ``staging_tensor``,
    the ``[rows, units, 4, 512]`` int8 rows the manifest registers as a byte
    view, and records ``staging_order="dma"`` plus the page plan in the
    payload; the XLA layout records ``staging_order="bytes"``.
    """
    from vllm_torchtpu.offload.raiden_staging import STAGING_LANES

    if staging_layout.dma:
        return _measured_dma_packed_staging_fingerprint(
            schema=schema,
            tag=tag,
            raw_manifest=raw_manifest,
            packed_manifest=packed_manifest,
            staging_layout=staging_layout,
            staging_tensor=staging_tensor,
            raw_fingerprint=raw_fingerprint,
            raw_payload=raw_payload,
            page_tokens=page_tokens,
            tp_size=tp_size,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            layout_getter=layout_getter,
            package_version=package_version,
        )

    if not isinstance(packed_manifest, PoolManifest) or len(packed_manifest.pools) != 1:
        raise ValueError("packed_manifest must be a 1-pool PoolManifest")
    packed_pool = packed_manifest.pools[0]
    if packed_pool.tag != tag:
        raise ValueError(
            f"packed_manifest tag must be {tag!r}, got {packed_pool.tag!r}"
        )
    if len(raw_manifest.pools) != len(staging_layout.pools):
        raise ValueError(
            "raw_manifest pool count disagrees with staging_layout: "
            f"{len(raw_manifest.pools)} vs {len(staging_layout.pools)}"
        )

    getter = layout_getter or _default_layout_getter
    version = package_version or importlib.metadata.version
    staging_tensor = packed_manifest.storages[packed_pool.storage_index]
    shape = tuple(int(dim) for dim in staging_tensor.shape)
    element_bits = 8 * int(staging_tensor.element_size())
    row_bytes = int(staging_layout.row_bytes)
    expected_tail = (row_bytes // STAGING_LANES, STAGING_LANES)
    if len(shape) != 3 or element_bits != 8 or shape[1:] != expected_tail:
        raise RuntimeError(
            f"Packed staging storage shape={shape} bits={element_bits} "
            f"does not match expected (_, {expected_tail[0]}, {expected_tail[1]}) i8"
        )
    layout = getter(staging_tensor)
    if layout is None:
        raise RuntimeError(
            "Admitted packed staging storage has no materialized TPU layout"
        )
    raw_minor_to_major, raw_tiles, _ = layout
    minor_to_major = tuple(int(dim) for dim in raw_minor_to_major)
    tiles = tuple(tuple(int(dim) for dim in tile) for tile in raw_tiles)
    if minor_to_major != _row_major_minor_to_major(3):
        raise RuntimeError(
            "Packed staging failed physical order check: "
            f"measured={minor_to_major}, expected=(2, 1, 0)"
        )
    row_dim = shape[1]
    tiles_ok = (
        len(tiles) >= 1
        and len(tiles[0]) == 2
        and tiles[0][1] == STAGING_LANES
        and tiles[0][0] > 0
        and row_dim % tiles[0][0] == 0
        and all(
            len(sub) == 2 and sub[0] > 0 and sub[1] == 1 and tiles[0][0] % sub[0] == 0
            for sub in tiles[1:]
        )
    )
    if not tiles_ok:
        raise RuntimeError(
            f"Packed staging tiles {tiles} introduce inter-row padding on shape {shape}"
        )

    packed_entries = [
        {
            "tag": class_tag(pool.tag),
            "page_shape": list(geom.shape[1:]),
            "dtype": str(geom.dtype),
            "itemsize": int(geom.itemsize),
            "offset_bytes": int(off),
            "page_bytes": int(pbytes),
        }
        for pool, geom, off, pbytes in zip(
            raw_manifest.pools,
            staging_layout.pools,
            staging_layout.offsets,
            staging_layout.page_bytes,
            strict=True,
        )
    ]
    payload: dict[str, Any] = {
        "schema": schema,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "raw_fingerprint": raw_fingerprint,
        "raw_payload": raw_payload,
        "page_tokens": page_tokens,
        "tp_size": tp_size,
        "dcp_size": dcp_size,
        "interleave_size": interleave_size if dcp_size > 1 else 0,
        "payload_bytes": int(staging_layout.payload_bytes),
        "row_bytes": row_bytes,
        "staging_order": "bytes",
        "staging_page_shape": list(expected_tail),
        "staging_dtype_tag": packed_pool.dtype_tag,
        "staging_minor_to_major": list(minor_to_major),
        "staging_tiles": [list(tile) for tile in tiles],
        "packed_entries": packed_entries,
    }
    return canonical_layout_fingerprint(payload), payload


def _measured_dma_packed_staging_fingerprint(
    *,
    schema: str,
    tag: str,
    raw_manifest: PoolManifest,
    packed_manifest: PoolManifest,
    staging_layout: Any,
    staging_tensor: Any,
    raw_fingerprint: str,
    raw_payload: dict[str, Any],
    page_tokens: int,
    tp_size: int,
    dcp_size: int,
    interleave_size: int,
    layout_getter: Callable[[Any], Any] | None,
    package_version: Callable[[str], str] | None,
) -> tuple[str, dict[str, Any]]:
    """`measured_packed_staging_layout_fingerprint` of DMA-layout rows."""
    import dataclasses

    if staging_tensor is None:
        raise ValueError("a DMA packed staging layout needs its staging_tensor")
    if not isinstance(packed_manifest, PoolManifest) or len(packed_manifest.pools) != 1:
        raise ValueError("packed_manifest must be a 1-pool PoolManifest")
    packed_pool = packed_manifest.pools[0]
    if packed_pool.tag != tag:
        raise ValueError(
            f"packed_manifest tag must be {tag!r}, got {packed_pool.tag!r}"
        )
    if len(raw_manifest.pools) != len(staging_layout.pools):
        raise ValueError(
            "raw_manifest pool count disagrees with staging_layout: "
            f"{len(raw_manifest.pools)} vs {len(staging_layout.pools)}"
        )
    plan = staging_layout.dma_plan
    if plan is None:
        raise RuntimeError("DMA packed staging layout has no page plan")
    getter = layout_getter or _default_layout_getter
    version = package_version or importlib.metadata.version
    shape = tuple(int(dim) for dim in staging_tensor.shape)
    element_bits = 8 * int(staging_tensor.element_size())
    row_bytes = int(staging_layout.row_bytes)
    expected_tail = tuple(int(d) for d in staging_layout.staging_shape[1:])
    if len(shape) != 4 or element_bits != 8 or shape[1:] != expected_tail:
        raise RuntimeError(
            f"DMA packed staging storage shape={shape} bits={element_bits} "
            f"does not match expected (_, {expected_tail}) i8"
        )
    layout = getter(staging_tensor)
    if layout is None:
        raise RuntimeError(
            "Admitted DMA packed staging storage has no materialized TPU layout"
        )
    raw_minor_to_major, raw_tiles, _ = layout
    minor_to_major = tuple(int(dim) for dim in raw_minor_to_major)
    tiles = tuple(tuple(int(dim) for dim in tile) for tile in raw_tiles)
    if minor_to_major != _row_major_minor_to_major(4):
        raise RuntimeError(
            "DMA packed staging failed physical order check: "
            f"measured={minor_to_major}, expected=(3, 2, 1, 0)"
        )
    # A row is whole units of [4, 512]: a first tile dividing both minor
    # dims leaves no padding inside or between rows.
    sub, lanes = expected_tail[-2], expected_tail[-1]
    tiles_ok = (
        len(tiles) >= 1
        and len(tiles[0]) == 2
        and tiles[0][0] > 0
        and tiles[0][1] > 0
        and sub % tiles[0][0] == 0
        and lanes % tiles[0][1] == 0
    )
    if not tiles_ok:
        raise RuntimeError(
            f"DMA packed staging tiles {tiles} pad the rows of shape {shape}"
        )
    packed_entries = [
        {
            "tag": class_tag(pool.tag),
            "page_shape": list(geom.shape[1:]),
            "dtype": str(geom.dtype),
            "itemsize": int(geom.itemsize),
            "page_bytes": int(pbytes),
        }
        for pool, geom, pbytes in zip(
            raw_manifest.pools,
            staging_layout.pools,
            staging_layout.page_bytes,
            strict=True,
        )
    ]
    payload: dict[str, Any] = {
        "schema": schema,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "raw_fingerprint": raw_fingerprint,
        "raw_payload": raw_payload,
        "page_tokens": page_tokens,
        "tp_size": tp_size,
        "dcp_size": dcp_size,
        "interleave_size": interleave_size if dcp_size > 1 else 0,
        "payload_bytes": int(staging_layout.payload_bytes),
        "row_bytes": row_bytes,
        "staging_order": "dma",
        "staging_wide_pages": bool(staging_layout.wide_pages),
        "staging_page_shape": list(expected_tail),
        "staging_dtype_tag": packed_pool.dtype_tag,
        "staging_minor_to_major": list(minor_to_major),
        "staging_tiles": [list(tile) for tile in tiles],
        "packed_entries": packed_entries,
        "dma_plan": [dataclasses.asdict(copy) for copy in plan],
    }
    return canonical_layout_fingerprint(payload), payload


def _subset_manifest_for_pools(
    manifest: PoolManifest, pools: list[Any]
) -> PoolManifest:
    import dataclasses

    storages: list[Any] = []
    remap: dict[int, int] = {}
    new_pools = []
    for pool in pools:
        old_idx = pool.storage_index
        new_idx = remap.get(old_idx)
        if new_idx is None:
            new_idx = len(storages)
            remap[old_idx] = new_idx
            storages.append(manifest.storages[old_idx])
        new_pools.append(dataclasses.replace(pool, storage_index=new_idx))
    return PoolManifest(
        binding=manifest.binding,
        storages=storages,
        pools=new_pools,
    )


def measured_split_packed_staging_layout_fingerprint(
    *,
    schema: str,
    target_tag: str,
    draft_tag: str,
    raw_manifest: PoolManifest,
    packed_manifest: PoolManifest,
    target_staging_layout: Any,
    draft_staging_layout: Any,
    raw_fingerprint: str,
    raw_payload: dict[str, Any],
    page_tokens: int,
    tp_size: int,
    dcp_size: int,
    interleave_size: int,
    draft_sliding_window: int,
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
    target_staging_tensor: Any | None = None,
    draft_staging_tensor: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    """Measure and hash a 2-pool split packed staging layout (target + SWA draft).

    Verifies physical tiling and per-page offsets of BOTH packed pools and binds
    ``draft_sliding_window`` into the fingerprint so mismatched producer/consumer
    capping configurations fail closed at admission.
    """
    if not isinstance(packed_manifest, PoolManifest) or len(packed_manifest.pools) != 2:
        raise ValueError("split packed_manifest must be a 2-pool PoolManifest")
    by_tag = {pool.tag: pool for pool in packed_manifest.pools}
    if target_tag not in by_tag or draft_tag not in by_tag:
        raise ValueError(
            f"split packed_manifest tags must be {{{target_tag!r}, {draft_tag!r}}}, "
            f"got {sorted(by_tag)}"
        )
    target_raw_pools = [
        p for p in raw_manifest.pools if class_tag(p.tag) != TAG_MM3_DRAFT
    ]
    draft_raw_pools = [
        p for p in raw_manifest.pools if class_tag(p.tag) == TAG_MM3_DRAFT
    ]
    if not target_raw_pools or not draft_raw_pools:
        raise ValueError(
            "split packed staging requires both target and draft pools in raw_manifest"
        )
    target_sub_packed = _subset_manifest_for_pools(
        packed_manifest, [by_tag[target_tag]]
    )
    draft_sub_packed = _subset_manifest_for_pools(packed_manifest, [by_tag[draft_tag]])
    target_fp, target_payload = measured_packed_staging_layout_fingerprint(
        schema=f"{schema}:target",
        tag=target_tag,
        raw_manifest=_subset_manifest_for_pools(raw_manifest, target_raw_pools),
        packed_manifest=target_sub_packed,
        staging_layout=target_staging_layout,
        staging_tensor=target_staging_tensor,
        raw_fingerprint=raw_fingerprint,
        raw_payload=raw_payload,
        page_tokens=page_tokens,
        tp_size=tp_size,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        layout_getter=layout_getter,
        package_version=package_version,
    )
    draft_fp, draft_payload = measured_packed_staging_layout_fingerprint(
        schema=f"{schema}:draft",
        tag=draft_tag,
        raw_manifest=_subset_manifest_for_pools(raw_manifest, draft_raw_pools),
        packed_manifest=draft_sub_packed,
        staging_layout=draft_staging_layout,
        staging_tensor=draft_staging_tensor,
        raw_fingerprint=raw_fingerprint,
        raw_payload=raw_payload,
        page_tokens=page_tokens,
        tp_size=tp_size,
        dcp_size=dcp_size,
        interleave_size=interleave_size,
        layout_getter=layout_getter,
        package_version=package_version,
    )
    version = package_version or importlib.metadata.version
    payload: dict[str, Any] = {
        "schema": schema,
        "torch_tpu": version("torch_tpu"),
        "libtpu": libtpu_key(package_version),
        "raw_fingerprint": raw_fingerprint,
        "page_tokens": page_tokens,
        "tp_size": tp_size,
        "dcp_size": dcp_size,
        "interleave_size": interleave_size if dcp_size > 1 else 0,
        "draft_kv_swa_window": int(draft_sliding_window),
        "target_tag": target_tag,
        "draft_tag": draft_tag,
        "target_fingerprint": target_fp,
        "draft_fingerprint": draft_fp,
        "target_payload": target_payload,
        "draft_payload": draft_payload,
    }
    return canonical_layout_fingerprint(payload), payload
