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


# FA storages are rank 5, the packed-row page caches rank 4. Block-major pools
# prepend the per-block region axis, adding a 6th major dimension.
EXPECTED_FA_MINOR_TO_MAJOR = _row_major_minor_to_major(5)
EXPECTED_BLOCK_MAJOR_FA_MINOR_TO_MAJOR = _row_major_minor_to_major(6)
ROW_CACHE_MINOR_TO_MAJOR = _row_major_minor_to_major(4)
EXPECTED_FA_TILES = ((4, 128), (4, 1))
FA_LAYOUT_FINGERPRINT_SCHEMA = "qwen35-fa-raw-layout-fingerprint-v1"
GLM_MLA_LAYOUT_FINGERPRINT_SCHEMA = "glm-mla-raw-layout-fingerprint-v1"
KIMI_K3_LAYOUT_FINGERPRINT_SCHEMA = "kimi-k3-row-layout-fingerprint-v1"
DSV4_LAYOUT_FINGERPRINT_SCHEMA = "dsv4-raw-layout-fingerprint-v1"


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
    prefix of the page. That only holds for the natural
    [blocks, rows, packing, width] physical order, so reject anything else --
    for every pool, since one odd layer would corrupt just that layer.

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
        itemsize = int(tensor.element_size())
        # A rank-3/4 pool moving each page as one whole unit copies raw page
        # bytes; dim 0 must remain outermost and tiles must divide shape[1:]
        # without cross-page padding. A one-row page also has a single
        # page-sized unit, so it stays under the stricter row rules. Flat
        # 1D/2D shared pools are row arrays and require natural order plus
        # aligned tile padding.
        page_bytes = math.prod(shape[1:]) * itemsize if len(shape) >= 3 else 0
        whole_page = (
            len(pool.regions) == 1
            and int(pool.regions[0].num_units) == 1
            and page_bytes > 0
            and int(pool.regions[0].unit_bytes) == page_bytes
            and len(shape) in (3, 4)
            and shape[1] > 1
        )
        word_rows_1d = len(shape) == 1 and itemsize == 4 and len(pool.regions) == 1
        word_rows_2d = len(shape) == 2 and itemsize == 4 and len(pool.regions) == 1
        word_rows = (
            (len(shape) == 3 and (itemsize == 4 or whole_page))
            or word_rows_2d
            or word_rows_1d
        )
        if len(shape) != 4 and not word_rows:
            raise RuntimeError(
                f"admitted {pool.tag} storage must be rank-4: shape={shape} "
                f"element_size={itemsize}"
            )
        region = pool.regions[0] if (word_rows_2d or word_rows_1d) else None
        if region is not None and (
            int(region.unit_bytes) <= 0 or int(region.unit_bytes) % itemsize != 0
        ):
            raise RuntimeError(
                f"admitted {pool.tag} region unit_bytes={int(region.unit_bytes)} "
                f"must be a positive multiple of element_size={itemsize}"
            )
        shape_key = (
            (
                int(region.num_units),
                int(region.unit_bytes),
                1 if word_rows_1d else shape[-1],
            )
            if region is not None
            else shape
        )
        known = shape_by_tag.setdefault(tag, shape_key)
        if known != shape_key:
            raise RuntimeError(
                f"admitted {pool.tag} storages disagree on shape: "
                f"{known} vs {shape_key}"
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
        element_bits = 8 * itemsize
        if region is not None:
            rows = int(region.num_units)
            width = shape[-1]
            packing = 1
            row_bytes = int(region.unit_bytes)
            page_width = row_bytes // itemsize
        else:
            assert len(shape) >= 3
            rows, width = shape[1], shape[-1]
            if word_rows:
                packing = 1
            else:
                assert len(shape) == 4
                packing = shape[2]
            row_bytes = packing * width * element_bits // 8
            page_width = width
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
        expected_order = (
            _row_major_minor_to_major(len(shape))
            if word_rows
            else ROW_CACHE_MINOR_TO_MAJOR
        )
        if whole_page:
            if (
                len(minor_to_major) != len(shape)
                or minor_to_major[-1] != 0
                or set(minor_to_major) != set(range(len(shape)))
            ):
                raise RuntimeError(
                    "Whole-page transfers require dim 0 to be the outermost "
                    f"physical dim with a valid permutation: tag={pool.tag}, "
                    f"layer={pool.layer_name}, minor_to_major={minor_to_major}, "
                    f"shape={shape}"
                )
            if (
                pool.base_offset_bytes % page_bytes != 0
                or pool.block_stride_bytes % page_bytes != 0
            ):
                raise RuntimeError(
                    "Whole-page transfers require page-aligned offsets and strides: "
                    f"tag={pool.tag}, layer={pool.layer_name}, "
                    f"page_bytes={page_bytes}, base_offset={pool.base_offset_bytes}, "
                    f"block_stride={pool.block_stride_bytes}"
                )
        elif minor_to_major != expected_order:
            raise RuntimeError(
                "Packed-row transfers require the natural physical order: "
                f"tag={pool.tag}, layer={pool.layer_name}, "
                f"minor_to_major={minor_to_major}"
            )
        if whole_page:
            # Raw whole-page copies stay contiguous iff tiles do not span dim 0
            # and divide every tiled page dimension with no padding.
            if not tiles:
                tiles_ok = True
            else:
                outer = tiles[0]
                tiles_ok = (
                    0 < len(outer) < len(shape)
                    and all(
                        tile_len > 0 and shape[dim_idx] % tile_len == 0
                        for dim_idx, tile_len in zip(
                            reversed(minor_to_major[: len(outer)]), outer
                        )
                    )
                    and all(
                        0 < len(sub) <= len(parent)
                        and all(
                            sub_len > 0 and parent_len % sub_len == 0
                            for parent_len, sub_len in zip(parent[-len(sub) :], sub)
                        )
                        for parent, sub in zip(tiles, tiles[1:])
                    )
                )
            tile_expectation = f"unpadded tiles dividing page dims of shape {shape}"
        elif word_rows_1d:
            # 1D 32-bit companion pools pad to the XLA tile length (e.g. 1024
            # elements on TPU); fail closed here rather than in native
            # KVCacheManager when the leading dimension is unaligned.
            tiles_ok = not tiles or (
                len(tiles) == 1
                and len(tiles[0]) == 1
                and tiles[0][0] > 0
                and shape[0] % tiles[0][0] == 0
            )
            tile_expectation = f"1D tile dividing length {shape[0]}"
        elif word_rows_2d:
            tiles_ok = (
                len(tiles) == 1
                and len(tiles[0]) == 2
                and tiles[0][0] > 0
                and tiles[0][1] == width
                and shape[0] % tiles[0][0] == 0
            )
            tile_expectation = f"2D tile (t, {width}) dividing leading rows {shape[0]}"
        elif word_rows:
            # A row prefix is a byte prefix only under one tile level that
            # spans the row and divides the page. XLA shrinks the (8, 128)
            # tile on pages under 8 rows rather than padding them.
            tiles_ok = (
                len(tiles) == 1
                and len(tiles[0]) == 2
                and tiles[0][0] > 0
                and tiles[0][1] == width
                and rows % tiles[0][0] == 0
            )
            tile_expectation = f"2D tile (t, {width}) dividing page rows {rows}"
        else:
            tiles_ok = tiles == ((packing, 128), (packing, 1))
            tile_expectation = f"(({packing},128),({packing},1))"
        if not tiles_ok:
            raise RuntimeError(
                f"Layout admission requires tile shape {tile_expectation}: "
                f"tag={pool.tag}, layer={pool.layer_name}, shape={shape}, "
                f"element_size={itemsize}, tiles={tiles}"
            )
        candidate: dict[str, Any] = {
            "row_bytes": row_bytes,
            "minor_to_major": list(minor_to_major),
            "tiles": [list(tile) for tile in tiles],
            "element_size_in_bits": element_bits,
        }
        if include_page_shape:
            candidate["page_shape"] = [rows, packing, page_width]
        measured = per_tag.setdefault(tag, candidate)
        if measured != candidate:
            raise RuntimeError(
                f"admitted {pool.tag} storages disagree on layout: "
                f"{measured} vs {candidate}"
            )
    return per_tag
