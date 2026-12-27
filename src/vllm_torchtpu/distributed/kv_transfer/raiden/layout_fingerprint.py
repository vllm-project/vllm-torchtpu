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
    TAG_MM3_DRAFT_PACKED,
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
MINIMAX_M3_PIPELINE_PACKED_LAYOUT_FINGERPRINT_SCHEMA = (
    "minimax-m3-pipeline-packed-layout-fingerprint-v1"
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
    view_bases: Mapping[int, Any] | None = None,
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

    A storage with no materialized layout of its own that is a
    ``[a * b, *page]`` view of a materialized ``[a, b, *page]`` base (the
    request-owned DSpark draft slabs, `KVCacheManager._allocate_draft_slab`)
    is measured through the base: ``view_bases`` (storage index -> base, the
    storage the native engine wraps), else the view's ``_base``
    (`_merged_view_layout`).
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
            base = (view_bases or {}).get(pool.storage_index)
            if base is None:
                base = getattr(tensor, "_base", None)
            if base is None:
                raise RuntimeError(
                    f"admitted {pool.tag} storage has no materialized TPU layout"
                )
            layout = _merged_view_layout(pool.tag, tensor, base, getter)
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


def _merged_view_layout(
    tag: str, view: Any, base: Any, getter: Callable[[Any], Any]
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...], Any]:
    """Physical layout of ``view``, a full ``[a * b, *page]`` view of the
    materialized ``[a, b, *page]`` ``base``, derived from the base's layout.

    The view merges the base's two leading dims, so its layout is the base's
    with them merged: valid only when they are the two most-major physical
    dims (``b`` directly minor to ``a``) and no tile reaches them (tiles span
    page dims only, so neither is padded). Then the view's layout equals that
    of a plain ``[a * b, *page]`` storage of the same page. Raises otherwise.
    """
    view_shape = tuple(int(dim) for dim in view.shape)
    base_shape = tuple(int(dim) for dim in base.shape)
    if (
        len(base_shape) != len(view_shape) + 1
        or base_shape[2:] != view_shape[1:]
        or base_shape[0] * base_shape[1] != view_shape[0]
        or int(view.element_size()) != int(base.element_size())
    ):
        raise RuntimeError(
            f"admitted {tag} storage {view_shape} has no materialized TPU layout "
            f"and is not a [a * b, *page] view of its base {base_shape}"
        )
    for tensor in (view, base):
        if hasattr(tensor, "is_contiguous") and not tensor.is_contiguous():
            raise RuntimeError(f"admitted {tag} view or base is not contiguous")
    if (
        hasattr(view, "storage_offset")
        and hasattr(base, "storage_offset")
        and int(view.storage_offset()) != int(base.storage_offset())
    ):
        raise RuntimeError(f"admitted {tag} view does not start at its base")
    layout = getter(base)
    if layout is None:
        raise RuntimeError(
            f"admitted {tag} storage is a view whose base {base_shape} has no "
            "materialized TPU layout"
        )
    raw_minor_to_major, raw_tiles, element_bits = layout
    base_order = tuple(int(dim) for dim in raw_minor_to_major)
    tiles = tuple(tuple(int(dim) for dim in tile) for tile in raw_tiles)
    page_rank = len(base_shape) - 2
    if (
        sorted(base_order) != list(range(len(base_shape)))
        or base_order[-2:] != (1, 0)
        or any(len(tile) > page_rank for tile in tiles)
    ):
        raise RuntimeError(
            f"admitted {tag} view cannot take its base's layout: the base's "
            f"leading dims must be its two most-major untiled dims, got "
            f"minor_to_major={base_order}, tiles={tiles}, shape={base_shape}"
        )
    view_order = tuple(dim - 1 for dim in base_order[:-2]) + (0,)
    return view_order, tiles, element_bits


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
    layout_getter: Callable[[Any], Any] | None = None,
    package_version: Callable[[str], str] | None = None,
    request_owned: bool = False,
    draft_page_token_heads: int = 0,
    layer_subset: bool = False,
    view_bases: Mapping[int, Any] | None = None,
    draft_packed: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Measure every MiniMax M3 pool's physical TPU layout and hash it.

    Fails closed if any pool has unexpected physical tiling, padding, or
    dimension order, or if producer and consumer differ in TP/DCP/interleave,
    cache dtype, shared-scale grouping, or DSpark presence.

    ``request_owned`` (destination ``kv_rank_partitions``): a TP / DCP
    producer feeding a DCP 1 decode whose ranks each hold whole requests
    (MiniMax-M3 decode_dp_attention). Both hold every KV head per page, so
    each class's per-page layout must match while TP / DCP / interleave
    differ: the hash keeps the layouts (and pool counts: both hold every
    layer), leaves out the parallel geometry (validated by the admission
    topology) and marks the mode, so a peer outside it refuses to pair.
    The DSpark draft class differs in page shape (the producer's DCP page
    holds ``dcp // head_ranks`` 128-token blocks of a head, the decode's
    split page ``page_tokens // head_ranks`` token-heads), so its entry
    keeps the dtype, the pool count and the bytes per token-head, the page
    stride over ``draft_page_token_heads`` (token-heads per draft page).
    ``layer_subset`` (per-layer pool tags): a pipeline producer's stage holds
    a subset of the layers (the DSpark draft only on the last stage) at TP 1,
    yet must fingerprint identically to a TP / DCP destination holding every
    layer. The hash then keeps each class's per-page layout, stride and dtype
    and leaves out the parallel geometry (validated by the producer's
    admission topology instead), the per-class pool counts and the draft class
    (every pool is still validated).
    Both (a pipeline producer for a request-owned decode, per-layer tags on
    both peers): the ``request_owned`` target layouts without pool counts
    and without the draft class, marked with both modes.

    ``view_bases``: storage index -> the materialized base the native engine
    wraps for a storage that is a view of it (the decode's request-owned
    draft slabs, `pool_manifest.request_owned_draft_slabs`), measured in its
    place (`_measure_packed_row_layouts`).

    ``draft_packed`` (stage3_draft_packed, both peers): the payload gains
    ``draft_packed: true`` so a peer without it refuses to pair. The packed
    draft pool (`TAG_MM3_DRAFT_PACKED`, a rank-4 word-row array) is measured
    like every pool and left out of the hash, as the draft class is under
    ``layer_subset`` (one stage holds it).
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
        TAG_MM3_DRAFT_PACKED: 4,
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
        # A page's bytes: the block stride of every pool but the request-owned
        # draft slab pools, whose blocks stride over every owner's page
        # (`pool_manifest.request_owned_draft_slabs`).
        meta = (pool.live_bytes_per_block, pool.dtype_tag)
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
        view_bases=view_bases,
    )
    for tag, count in pool_counts.items():
        block_stride_bytes, dtype_tag = pool_meta[tag]
        per_tag[tag]["block_stride_bytes"] = block_stride_bytes
        per_tag[tag]["dtype_tag"] = dtype_tag
        per_tag[tag]["pool_count"] = count
    per_tag.pop(TAG_MM3_DRAFT_PACKED, None)

    version = package_version or importlib.metadata.version
    if request_owned and layer_subset:
        # A pipeline producer's stage (per-layer tags, a layer subset, the
        # draft only on the last stage) feeding a request-owned decode: the
        # target classes' per-page layouts as in ``request_owned``, without
        # pool counts, and no draft class (a stage without the draft must
        # pair too); the draft's page is still checked against its
        # token-heads where present.
        draft = per_tag.pop(TAG_MM3_DRAFT, None)
        if draft is not None:
            stride = int(draft["block_stride_bytes"])
            if draft_page_token_heads <= 0 or stride % draft_page_token_heads:
                raise ValueError(
                    f"draft page of {stride} bytes is not "
                    f"{draft_page_token_heads} token-heads"
                )
        for layout in per_tag.values():
            layout.pop("pool_count", None)
        owned_subset_payload: dict[str, Any] = {
            "schema": MINIMAX_M3_LAYOUT_FINGERPRINT_SCHEMA,
            "torch_tpu": version("torch_tpu"),
            "libtpu": libtpu_key(package_version),
            "page_tokens": page_tokens,
            "request_owned": True,
            "layer_subset": True,
            "layouts": per_tag,
        }
        if draft_packed:
            owned_subset_payload["draft_packed"] = True
        return canonical_layout_fingerprint(owned_subset_payload), owned_subset_payload
    if request_owned:
        draft = per_tag.get(TAG_MM3_DRAFT)
        if draft is not None:
            stride = int(draft["block_stride_bytes"])
            if draft_page_token_heads <= 0 or stride % draft_page_token_heads:
                raise ValueError(
                    f"draft page of {stride} bytes is not "
                    f"{draft_page_token_heads} token-heads"
                )
            per_tag[TAG_MM3_DRAFT] = {
                "dtype_tag": draft["dtype_tag"],
                "pool_count": draft["pool_count"],
                "token_head_bytes": stride // draft_page_token_heads,
            }
        owned_payload: dict[str, Any] = {
            "schema": MINIMAX_M3_LAYOUT_FINGERPRINT_SCHEMA,
            "torch_tpu": version("torch_tpu"),
            "libtpu": libtpu_key(package_version),
            "page_tokens": page_tokens,
            "request_owned": True,
            "layouts": per_tag,
        }
        if draft_packed:
            owned_payload["draft_packed"] = True
        return canonical_layout_fingerprint(owned_payload), owned_payload
    if layer_subset:
        per_tag.pop(TAG_MM3_DRAFT, None)
        for layout in per_tag.values():
            layout.pop("pool_count", None)
        subset_payload: dict[str, Any] = {
            "schema": MINIMAX_M3_LAYOUT_FINGERPRINT_SCHEMA,
            "torch_tpu": version("torch_tpu"),
            "libtpu": libtpu_key(package_version),
            "page_tokens": page_tokens,
            "layer_subset": True,
            "layouts": per_tag,
        }
        if draft_packed:
            subset_payload["draft_packed"] = True
        return canonical_layout_fingerprint(subset_payload), subset_payload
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
    if draft_packed:
        payload["draft_packed"] = True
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


def pipeline_packed_layout_fingerprint(
    *,
    local_payload: Mapping[str, Any],
    raw_subset_fingerprint: str,
    row_entries: Any,
    payload_bytes: int,
    row_bytes: int,
    page_tokens: int,
    draft_tag_split: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Fingerprint of the packed row a pipeline producer's stages fill and a
    destination holding every layer receives (per-layer pool tags).

    Both peers hash the full-model row (every array's tag, layer, page bytes
    and offset, from `pool_manifest.minimax_m3_packed_row`): the destination
    from its own pools, each stage from the pools gathered over its pipeline
    group. ``local_payload`` is this rank's own packed staging measurement
    (`measured_packed_staging_layout_fingerprint`), which already checked the
    staging buffer's physical layout; its row-size dependent tiling is left
    out, as is the parallel geometry (``raw_subset_fingerprint``: the
    ``layer_subset`` raw measurement, per-class page layouts).

    ``draft_tag_split`` (pp_packed_draft_tag, `packed_staging.
    pipeline_draft_tag_split`): the row splits into two pool tags there, so
    a peer without the knob, or with another split, fails the match. None
    leaves the payload as without the knob.
    """
    payload: dict[str, Any] = {
        "schema": MINIMAX_M3_PIPELINE_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
        "torch_tpu": local_payload["torch_tpu"],
        "libtpu": local_payload["libtpu"],
        "raw_subset_fingerprint": raw_subset_fingerprint,
        "page_tokens": int(page_tokens),
        "payload_bytes": int(payload_bytes),
        "row_bytes": int(row_bytes),
        "staging_page_lanes": int(local_payload["staging_page_shape"][-1]),
        "staging_dtype_tag": local_payload["staging_dtype_tag"],
        "staging_minor_to_major": list(local_payload["staging_minor_to_major"]),
        "row": [
            [
                entry.tag,
                entry.layer_name,
                int(entry.page_bytes),
                int(entry.offset_bytes),
            ]
            for entry in row_entries
        ],
    }
    if draft_tag_split is not None:
        payload["packed_draft_tag_split"] = int(draft_tag_split)
    return canonical_layout_fingerprint(payload), payload
