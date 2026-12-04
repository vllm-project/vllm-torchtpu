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
"""Deviceless unit tests for DeepSeek-V4.1 shared word-row pool admission."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden import tags as rtags

PAGE_BYTES = 32768
NUM_BLOCKS = 4
ROWS = NUM_BLOCKS * PAGE_BYTES // 512
ATTN = "model.layers.2.attn"
SWA = f"{ATTN}.swa_cache"
IDX = f"{ATTN}.indexer.k_cache"


def _spec(block_size: int, tokens_per_state: int | None = 1) -> types.SimpleNamespace:
    ns = types.SimpleNamespace(block_size=block_size)
    if tokens_per_state is not None:
        ns.tokens_per_state = tokens_per_state
    return ns


def _group(name: str, spec: object) -> types.SimpleNamespace:
    return types.SimpleNamespace(layer_names=[name], kv_cache_spec=spec)


def _materialized(
    layouts: dict[str, tuple[tuple[int, ...], torch.dtype, int, int]],
    raw_by_layer: dict[str, Any],
    *,
    scale_pools: dict[str, Any] | None = None,
    rope_pools: dict[str, Any] | None = None,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        native_cache_layouts=layouts,
        native_raw_cache=raw_by_layer,
        scale_pools=scale_pools or {},
        rope_pools=rope_pools or {},
    )


def test_dsv4_ratio_tag_validates_positive_ratio() -> None:
    assert rtags.dsv4_ratio_tag(rtags.TAG_DSV4_CSA_ROPE_SCALE, 4) == (
        "dsv4.csa.rope.scale.r4"
    )
    with pytest.raises(ValueError, match="must be positive"):
        rtags.dsv4_ratio_tag(rtags.TAG_DSV4_CSA_NOPE, 0)


def _row_region(unit_bytes: int, num_units: int) -> tuple[rpm.RegionSpec, ...]:
    return (
        rpm.RegionSpec(
            name="dsv4_rows",
            offset_bytes=0,
            stride_bytes=unit_bytes,
            unit_bytes=unit_bytes,
            num_units=num_units,
            units_per_stride=1,
        ),
    )


def _test_pkg_version(_name: str) -> str:
    return "test"


def test_swa_consolidates_into_single_whole_page_pool_covering_token_pairs() -> None:
    raw = torch.zeros((ROWS, 128), dtype=torch.int32)
    mat = _materialized(
        {SWA: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0)},
        {SWA: raw},
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={SWA: raw},
        kv_cache_groups=[_group(SWA, _spec(64, tokens_per_state=None))],
        raw_tensors=[raw],
        dsv41_materialized_kv=mat,
    )
    assert rpm.verify_storage_binding(manifest, {SWA: raw}, [raw]) == 1
    assert [p.tag for p in manifest.pools] == ["dsv4.swa.g0"]
    pool = manifest.pools[0]
    assert pool.regions == _row_region(PAGE_BYTES, 1)
    assert pool.block_stride_bytes == PAGE_BYTES


def test_swa_block_outer_multi_layer_layout_shares_one_tag() -> None:
    raw = torch.zeros((ROWS * 2, 128), dtype=torch.int32)
    l0 = "model.layers.0.attn.swa_cache"
    l1 = "model.layers.1.attn.swa_cache"
    stride = PAGE_BYTES * 2
    mat = _materialized(
        {
            l0: ((NUM_BLOCKS, 64, 128), torch.int32, stride, 0),
            l1: ((NUM_BLOCKS, 64, 128), torch.int32, stride, PAGE_BYTES),
        },
        {l0: raw, l1: raw},
    )
    group = types.SimpleNamespace(
        layer_names=[l0, l1],
        kv_cache_spec=_spec(64, tokens_per_state=None),
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={l0: raw, l1: raw},
        kv_cache_groups=[group],
        raw_tensors=[raw],
        dsv41_materialized_kv=mat,
    )
    assert [p.tag for p in manifest.pools] == ["dsv4.swa.g0", "dsv4.swa.g0"]
    assert [p.base_offset_bytes for p in manifest.pools] == [0, PAGE_BYTES]


def test_layer_slab_layout_in_same_group_is_not_flagged_as_overlap() -> None:
    raw = torch.zeros((ROWS * 2, 128), dtype=torch.int32)
    l0 = "model.layers.0.attn.swa_cache"
    l1 = "model.layers.1.attn.swa_cache"
    slab = NUM_BLOCKS * PAGE_BYTES
    mat = _materialized(
        {
            l0: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0),
            l1: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, slab),
        },
        {l0: raw, l1: raw},
    )
    group = types.SimpleNamespace(
        layer_names=[l0, l1],
        kv_cache_spec=_spec(64, tokens_per_state=None),
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={l0: raw, l1: raw},
        kv_cache_groups=[group],
        raw_tensors=[raw],
        dsv41_materialized_kv=mat,
    )
    assert len(manifest.pools) == 2


@pytest.mark.parametrize(
    "second_offset",
    [
        PAGE_BYTES // 2,
        # Wrap-around overlap: delta == 3/2 * PAGE_BYTES >= PAGE_BYTES, but
        # stride - delta == PAGE_BYTES // 2 < PAGE_BYTES overlaps next block.
        3 * PAGE_BYTES // 2,
    ],
)
def test_overlapping_block_outer_layers_are_rejected(second_offset: int) -> None:
    raw = torch.zeros((ROWS * 3, 128), dtype=torch.int32)
    l0 = "model.layers.0.attn.swa_cache"
    l1 = "model.layers.1.attn.swa_cache"
    stride = PAGE_BYTES * 2
    mat = _materialized(
        {
            l0: ((NUM_BLOCKS, 64, 128), torch.int32, stride, 0),
            l1: ((NUM_BLOCKS, 64, 128), torch.int32, stride, second_offset),
        },
        {l0: raw, l1: raw},
    )
    group = types.SimpleNamespace(
        layer_names=[l0, l1],
        kv_cache_spec=_spec(64, tokens_per_state=None),
    )
    with pytest.raises(rpm.ManifestError, match="overlap"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={l0: raw, l1: raw},
            kv_cache_groups=[group],
            raw_tensors=[raw],
            dsv41_materialized_kv=mat,
        )


def test_missing_layout_rejected_unless_declared_shared() -> None:
    raw = torch.zeros((ROWS, 128), dtype=torch.int32)
    l0 = "model.layers.0.attn.swa_cache"
    l1 = "model.layers.1.attn.swa_cache"
    mat = _materialized(
        {l0: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0)},
        {l0: raw},
    )
    group = types.SimpleNamespace(
        layer_names=[l0, l1],
        kv_cache_spec=_spec(64, tokens_per_state=None),
    )
    # Even when l1 is present in named_kv_caches, a missing layout must fail
    # closed unless l1 is explicitly listed in shared_kv_cache_layers.
    with pytest.raises(rpm.ManifestError, match="has no native cache layout"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={l0: raw, l1: raw},
            kv_cache_groups=[group],
            raw_tensors=[raw],
            dsv41_materialized_kv=mat,
        )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={l0: raw, l1: raw},
        kv_cache_groups=[group],
        raw_tensors=[raw],
        dsv41_materialized_kv=mat,
        shared_kv_cache_layers={l1: l0},
    )
    assert [p.layer_name for p in manifest.pools] == [l0]

    # A shared alias that also appears in layouts (pointing to its target's
    # byte range) must still be skipped so it never duplicates or overlaps.
    mat_dup = _materialized(
        {
            l0: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0),
            l1: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0),
        },
        {l0: raw, l1: raw},
    )
    manifest_dup = rpm.build_dsv4_pool_manifest(
        named_kv_caches={l0: raw, l1: raw},
        kv_cache_groups=[group],
        raw_tensors=[raw],
        dsv41_materialized_kv=mat_dup,
        shared_kv_cache_layers={l1: l0},
    )
    assert [p.layer_name for p in manifest_dup.pools] == [l0]


def _build_single_swa(
    *,
    shape: tuple[int, ...] = (NUM_BLOCKS, 64, 128),
    stride: int = PAGE_BYTES,
    offset: int = 0,
    raw: Any = None,
    scale: Any = None,
    layer: str = SWA,
) -> rpm.PoolManifest:
    """One int32 word-pool layer, with one field bent out of shape per test."""
    storage = torch.zeros((ROWS, 128), dtype=torch.int32)
    raw = storage if raw is None else raw
    mat = _materialized(
        {layer: (shape, torch.int32, stride, offset)},
        {layer: raw},
        scale_pools={} if scale is None else {layer: scale},
    )
    return rpm.build_dsv4_pool_manifest(
        named_kv_caches={layer: storage},
        kv_cache_groups=[_group(layer, _spec(64, tokens_per_state=None))],
        raw_tensors=[storage],
        dsv41_materialized_kv=mat,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"stride": 0}, "has invalid geometry"),
        ({"offset": -PAGE_BYTES}, "has invalid geometry"),
        ({"stride": PAGE_BYTES // 2}, "exceeds block stride"),
        ({"offset": PAGE_BYTES}, "exceeds storage size"),
        ({"shape": (NUM_BLOCKS,)}, "at least rank-2"),
        (
            {"raw": (torch.zeros(1), torch.zeros(1))},
            "requires a single-bank raw pool",
        ),
        (
            {"scale": (torch.zeros(1), torch.zeros(1))},
            "scale companion must be single-bank",
        ),
        (
            {"layer": f"{ATTN}.compressor.state_cache"},
            "references unknown KV layer",
        ),
    ],
)
def test_single_layer_geometry_and_shape_rejections(
    kwargs: dict[str, Any], match: str
) -> None:
    _build_single_swa()
    with pytest.raises(rpm.ManifestError, match=match):
        _build_single_swa(**kwargs)


def test_empty_layouts_all_shared_layers_and_group_block_counts_rejected() -> None:
    raw = torch.zeros((ROWS, 128), dtype=torch.int32)
    l0 = "model.layers.0.attn.swa_cache"
    l1 = "model.layers.1.attn.swa_cache"
    group = types.SimpleNamespace(
        layer_names=[l0, l1], kv_cache_spec=_spec(64, tokens_per_state=None)
    )

    def _build(layouts: dict[str, Any], **extra: Any) -> rpm.PoolManifest:
        return rpm.build_dsv4_pool_manifest(
            named_kv_caches={l0: raw, l1: raw},
            kv_cache_groups=[group],
            raw_tensors=[raw],
            dsv41_materialized_kv=_materialized(layouts, dict.fromkeys(layouts, raw)),
            **extra,
        )

    with pytest.raises(rpm.ManifestError, match="has no native_cache_layouts"):
        _build({})
    half = (NUM_BLOCKS // 2, 64, 128)
    full = (NUM_BLOCKS, 64, 128)
    with pytest.raises(rpm.ManifestError, match="produced no pool entries"):
        _build(
            {l0: (full, torch.int32, PAGE_BYTES, 0)},
            shared_kv_cache_layers={l0: l1, l1: l0},
        )
    # Two layers of one group read one block table, so they must agree on it.
    with pytest.raises(rpm.ManifestError, match="group 0 disagree on num_blocks"):
        _build(
            {
                l0: (half, torch.int32, PAGE_BYTES, 0),
                l1: (
                    half[:0] + (1,) + half[1:],
                    torch.int32,
                    PAGE_BYTES,
                    2 * PAGE_BYTES,
                ),
            }
        )


def test_private_bf16_swa_pool_allows_independent_group_block_count() -> None:
    raw_main = torch.zeros((ROWS, 128), dtype=torch.int32)
    raw_swa = torch.zeros((2, 64, 512), dtype=torch.bfloat16)
    swa_page_bytes = 64 * 512 * 2
    mat = _materialized(
        {
            ATTN: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0),
            SWA: ((2, 64, 512), torch.bfloat16, swa_page_bytes, 0),
        },
        {ATTN: raw_main, SWA: raw_swa},
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={ATTN: raw_main, SWA: raw_swa},
        kv_cache_groups=[
            _group(ATTN, _spec(64, tokens_per_state=1)),
            _group(SWA, _spec(64, tokens_per_state=None)),
        ],
        raw_tensors=[raw_main, raw_swa],
        dsv41_materialized_kv=mat,
    )
    by_tag = {p.tag: p for p in manifest.pools}
    assert by_tag["dsv4.hca.r1.g0"].num_blocks == NUM_BLOCKS
    assert by_tag["dsv4.swa.g1"].num_blocks == 2


def test_csa2_nonzero_scale_offset_and_packed_fp8_index_k_ceil_rows() -> None:
    # Non-zero main offset (PAGE_BYTES) exercises scale_offset = offset // 128
    # and scale_stride = stride // 128. Index-K rows=64 exercises ceiling
    # division: 64 * 132 = 8448 -> ceil(8448 / 512) * 512 = 17 * 512 = 8704.
    main_rows = ROWS * 4
    raw = torch.zeros((main_rows, 128), dtype=torch.int32)
    scale = torch.zeros((main_rows,), dtype=torch.float32)
    main_offset = PAGE_BYTES
    main_stride = PAGE_BYTES * 2
    idx_stride = 18 * 512
    idx_offset = main_offset + NUM_BLOCKS * main_stride
    mat = _materialized(
        {
            ATTN: ((NUM_BLOCKS, 64, 128), torch.int32, main_stride, main_offset),
            IDX: ((NUM_BLOCKS, 64, 132), torch.uint8, idx_stride, idx_offset),
        },
        {ATTN: raw, IDX: raw},
        scale_pools={ATTN: scale},
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={ATTN: raw, IDX: raw},
        kv_cache_groups=[
            _group(ATTN, _spec(256, tokens_per_state=4)),
            _group(IDX, _spec(128, tokens_per_state=2)),
        ],
        raw_tensors=[raw, scale],
        dsv41_materialized_kv=mat,
    )
    by_tag = {p.tag: p for p in manifest.pools}
    assert (
        rpm.verify_storage_binding(manifest, {ATTN: raw, IDX: raw}, [raw, scale]) == 2
    )
    scale_pool = by_tag["dsv4.csa.rope.scale.r4.g0"]
    assert scale_pool.base_offset_bytes == main_offset // 128
    assert scale_pool.block_stride_bytes == main_stride // 128
    assert scale_pool.regions == _row_region(4, 64)
    idx_pool = by_tag["dsv4.idx.r2.g1"]
    assert idx_pool.regions == _row_region(17 * 512, 1)


def test_state_cache_classification_and_scale_companion_guard() -> None:
    raw = torch.zeros((ROWS * 6, 128), dtype=torch.int32)
    scale = torch.zeros((ROWS * 6,), dtype=torch.float32)
    csa_layer = "model.layers.0.attn"
    csa_state = f"{csa_layer}.compressor.state_cache"
    hca_layer = "model.layers.1.attn"
    hca_state = f"{hca_layer}.compressor.state_cache"
    idx_layer = "model.layers.0.attn.indexer.k_cache"
    idx_state = "model.layers.0.attn.indexer.compressor.state_cache"
    mat = _materialized(
        {
            csa_layer: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0),
            hca_layer: (
                (NUM_BLOCKS, 64, 128),
                torch.int32,
                PAGE_BYTES,
                NUM_BLOCKS * PAGE_BYTES,
            ),
            idx_layer: (
                (NUM_BLOCKS, 64, 132),
                torch.uint8,
                18 * 512,
                2 * NUM_BLOCKS * PAGE_BYTES,
            ),
            csa_state: (
                (NUM_BLOCKS, 8, 128),
                torch.int32,
                8 * 512,
                3 * NUM_BLOCKS * PAGE_BYTES,
            ),
            hca_state: (
                (NUM_BLOCKS, 8, 128),
                torch.int32,
                8 * 512,
                4 * NUM_BLOCKS * PAGE_BYTES,
            ),
            idx_state: (
                (NUM_BLOCKS, 8, 128),
                torch.int32,
                8 * 512,
                5 * NUM_BLOCKS * PAGE_BYTES,
            ),
        },
        {
            csa_layer: raw,
            hca_layer: raw,
            idx_layer: raw,
            csa_state: raw,
            hca_state: raw,
            idx_state: raw,
        },
        scale_pools={csa_layer: scale},
    )
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches={
            csa_layer: raw,
            hca_layer: raw,
            idx_layer: raw,
            csa_state: raw,
            hca_state: raw,
            idx_state: raw,
        },
        kv_cache_groups=[
            _group(csa_layer, _spec(256, tokens_per_state=4)),
            _group(hca_layer, _spec(64, tokens_per_state=1)),
            _group(idx_layer, _spec(128, tokens_per_state=2)),
            types.SimpleNamespace(
                layer_names=[csa_state, hca_state, idx_state],
                kv_cache_spec=_spec(8, tokens_per_state=None),
            ),
        ],
        raw_tensors=[raw, scale],
        dsv41_materialized_kv=mat,
    )
    tags_by_layer = {p.layer_name: p.tag for p in manifest.pools if "state" in p.tag}
    assert tags_by_layer == {
        csa_state: "dsv4.state.csa.g3",
        hca_state: "dsv4.state.hca.g3",
        idx_state: "dsv4.state.idx.g3",
    }

    # Unexpected scale companion on an SWA or Index-K layer must fail closed.
    mat_bad_scale = _materialized(
        {SWA: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0)},
        {SWA: raw},
        scale_pools={SWA: scale},
    )
    with pytest.raises(rpm.ManifestError, match="cannot carry a RoPE scale"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={SWA: raw},
            kv_cache_groups=[_group(SWA, _spec(64, tokens_per_state=None))],
            raw_tensors=[raw, scale],
            dsv41_materialized_kv=mat_bad_scale,
        )

    # Misaligned offset on 2D int32 word pool for HCA must fail closed.
    mat_unaligned = _materialized(
        {hca_layer: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 256)},
        {hca_layer: raw},
    )
    with pytest.raises(rpm.ManifestError, match="512-byte owner rows"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={hca_layer: raw},
            kv_cache_groups=[_group(hca_layer, _spec(64, tokens_per_state=1))],
            raw_tensors=[raw],
            dsv41_materialized_kv=mat_unaligned,
        )


def test_scale_companion_rejects_wrong_row_bytes_or_scale_dtype() -> None:
    raw = torch.zeros((ROWS * 4, 128), dtype=torch.int32)
    scale_fp32 = torch.zeros((ROWS * 4,), dtype=torch.float32)
    scale_bf16 = torch.zeros((ROWS * 4,), dtype=torch.bfloat16)

    # row_bytes = 256 * 4 = 1024 != 512 must fail closed.
    mat_wide = _materialized(
        {ATTN: ((NUM_BLOCKS, 32, 256), torch.int32, PAGE_BYTES, 0)},
        {ATTN: raw},
        scale_pools={ATTN: scale_fp32},
    )
    with pytest.raises(rpm.ManifestError, match="512-byte main rows"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={ATTN: raw},
            kv_cache_groups=[_group(ATTN, _spec(128, tokens_per_state=4))],
            raw_tensors=[raw, scale_fp32],
            dsv41_materialized_kv=mat_wide,
        )

    # Non-4-byte scale tensor must fail closed.
    mat_bf16 = _materialized(
        {ATTN: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0)},
        {ATTN: raw},
        scale_pools={ATTN: scale_bf16},
    )
    with pytest.raises(rpm.ManifestError, match="4-byte elements"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={ATTN: raw},
            kv_cache_groups=[_group(ATTN, _spec(256, tokens_per_state=4))],
            raw_tensors=[raw, scale_bf16],
            dsv41_materialized_kv=mat_bf16,
        )


def test_missing_tokens_per_state_fails_closed() -> None:
    raw = torch.zeros((ROWS, 128), dtype=torch.int32)
    mat = _materialized(
        {ATTN: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0)},
        {ATTN: raw},
    )
    with pytest.raises(rpm.ManifestError, match="tokens_per_state"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={ATTN: raw},
            kv_cache_groups=[_group(ATTN, _spec(64, tokens_per_state=None))],
            raw_tensors=[raw],
            dsv41_materialized_kv=mat,
        )


def test_legacy_rope_pools_and_non_packed_index_k_rejected() -> None:
    raw = torch.zeros((ROWS, 128), dtype=torch.int32)
    mat_rope = _materialized(
        {ATTN: ((NUM_BLOCKS, 64, 128), torch.int32, PAGE_BYTES, 0)},
        {ATTN: raw},
        rope_pools={ATTN: raw},
    )
    with pytest.raises(rpm.ManifestError, match="legacy rope_pools"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={ATTN: raw},
            kv_cache_groups=[_group(ATTN, _spec(64, tokens_per_state=1))],
            raw_tensors=[raw],
            dsv41_materialized_kv=mat_rope,
        )

    mat_idx = _materialized(
        {IDX: ((NUM_BLOCKS, 64, 64), torch.bfloat16, PAGE_BYTES, 0)},
        {IDX: raw},
    )
    with pytest.raises(rpm.ManifestError, match="132-byte FP8 records"):
        rpm.build_dsv4_pool_manifest(
            named_kv_caches={IDX: raw},
            kv_cache_groups=[_group(IDX, _spec(128, tokens_per_state=2))],
            raw_tensors=[raw],
            dsv41_materialized_kv=mat_idx,
        )


def test_layout_fingerprint_1d_2d_and_whole_page_rules() -> None:
    raw_2d = torch.zeros((1024, 128), dtype=torch.int32)
    raw_1d_a = torch.zeros((1024,), dtype=torch.float32)
    raw_1d_b = torch.zeros((2048,), dtype=torch.float32)
    raw_bf16 = torch.zeros((4, 64, 512), dtype=torch.bfloat16)

    def _manifest(scale_t: torch.Tensor) -> rpm.PoolManifest:
        return rpm.PoolManifest(
            binding=rpm.BINDING_ALIASED_RAW,
            storages=[raw_2d, scale_t, raw_bf16],
            pools=[
                rpm.PoolEntry(
                    tag="dsv4.csa.nope.r4.g0",
                    layer_name=ATTN,
                    storage_index=0,
                    base_offset_bytes=0,
                    block_stride_bytes=PAGE_BYTES,
                    num_blocks=NUM_BLOCKS,
                    regions=_row_region(512, 64),
                    dtype_tag="int32",
                ),
                rpm.PoolEntry(
                    tag="dsv4.csa.rope.scale.r4.g0",
                    layer_name=ATTN,
                    storage_index=1,
                    base_offset_bytes=0,
                    block_stride_bytes=256,
                    num_blocks=NUM_BLOCKS,
                    regions=_row_region(4, 64),
                    dtype_tag="float32",
                ),
                rpm.PoolEntry(
                    tag="dsv4.swa.g1",
                    layer_name=SWA,
                    storage_index=2,
                    base_offset_bytes=0,
                    block_stride_bytes=64 * 512 * 2,
                    num_blocks=4,
                    regions=_row_region(64 * 512 * 2, 1),
                    dtype_tag="bfloat16",
                ),
            ],
        )

    def _layout_getter(
        t: Any,
    ) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int]:
        if len(t.shape) == 1:
            return (0,), ((1024,),), 32
        if len(t.shape) == 2:
            return (1, 0), ((8, 128),), 32
        return (2, 1, 0), ((8, 128), (2, 1)), 16

    fp_a, _ = rlf.measured_dsv4_layout_fingerprint(
        _manifest(raw_1d_a),
        layout_getter=_layout_getter,
        package_version=_test_pkg_version,
    )
    fp_b, _ = rlf.measured_dsv4_layout_fingerprint(
        _manifest(raw_1d_b),
        layout_getter=_layout_getter,
        package_version=_test_pkg_version,
    )
    # 1D scale companion fingerprint must be invariant across KV capacities.
    assert fp_a == fp_b

    # Unaligned 1D companion storage length must fail closed at admission.
    raw_1d_unaligned = torch.zeros((1025,), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="tile shape 1D tile dividing length 1025"):
        rlf.measured_dsv4_layout_fingerprint(
            _manifest(raw_1d_unaligned),
            layout_getter=_layout_getter,
            package_version=_test_pkg_version,
        )


@pytest.mark.parametrize(
    ("shape", "order", "tiles", "match"),
    [
        # Dim 0 not outermost: pages interleave.
        ((4, 64, 512), (0, 1, 2), ((8, 128), (2, 1)), "dim 0 to be the outermost"),
        # Duplicate dim / invalid permutation crashes without set check.
        ((4, 64, 512), (2, 2, 0), ((8, 128),), "valid permutation"),
        # Padded tile on page dim: 10 % 8 != 0 breaks logical block_stride_bytes.
        ((4, 10, 512), (2, 1, 0), ((8, 128), (2, 1)), "tile shape unpadded tiles"),
        # Tile spans dim 0 (3D tile on rank-3 storage).
        ((4, 64, 512), (2, 1, 0), ((2, 8, 128),), "tile shape unpadded tiles"),
        # Sub-tile does not divide immediate parent tile (4 % 3 != 0).
        (
            (4, 64, 512),
            (2, 1, 0),
            ((8, 128), (4, 1), (3, 1)),
            "tile shape unpadded tiles",
        ),
    ],
)
def test_whole_page_fingerprint_rejects_interleaved_or_padded_layouts(
    shape: tuple[int, ...],
    order: tuple[int, ...],
    tiles: tuple[tuple[int, ...], ...],
    match: str,
) -> None:
    raw = torch.zeros(shape, dtype=torch.bfloat16)
    page_bytes = shape[1] * shape[2] * 2
    manifest = rpm.PoolManifest(
        binding=rpm.BINDING_ALIASED_RAW,
        storages=[raw],
        pools=[
            rpm.PoolEntry(
                tag="dsv4.swa.g0",
                layer_name=SWA,
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=page_bytes,
                num_blocks=shape[0],
                regions=_row_region(page_bytes, 1),
                dtype_tag="bfloat16",
            ),
        ],
    )
    with pytest.raises(RuntimeError, match=match):
        rlf.measured_dsv4_layout_fingerprint(
            manifest,
            layout_getter=lambda _: (order, tiles, 16),
            package_version=_test_pkg_version,
        )


def test_layout_fingerprint_rejects_divergent_layouts_for_same_tag() -> None:
    s0 = torch.zeros((1024,), dtype=torch.float32)
    s1 = torch.zeros((2048,), dtype=torch.float32)
    manifest = rpm.PoolManifest(
        binding=rpm.BINDING_ALIASED_RAW,
        storages=[s0, s1],
        pools=[
            rpm.PoolEntry(
                tag="dsv4.csa.rope.scale.r4.g0",
                layer_name="l0",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=256,
                num_blocks=4,
                regions=_row_region(4, 64),
                dtype_tag="float32",
            ),
            rpm.PoolEntry(
                tag="dsv4.csa.rope.scale.r4.g0",
                layer_name="l1",
                storage_index=1,
                base_offset_bytes=0,
                block_stride_bytes=256,
                num_blocks=4,
                regions=_row_region(4, 64),
                dtype_tag="float32",
            ),
        ],
    )

    def _divergent(t: Any) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...], int]:
        return ((0,), ((1024,),), 32) if t is s0 else ((0,), (), 32)

    with pytest.raises(RuntimeError, match="disagree on layout"):
        rlf.measured_dsv4_layout_fingerprint(
            manifest,
            layout_getter=_divergent,
            package_version=_test_pkg_version,
        )


def test_whole_page_rejects_misaligned_offset_and_1row_rank4_stays_packed() -> None:
    raw = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
    page_bytes = 64 * 512 * 2
    bad_offset_manifest = rpm.PoolManifest(
        binding=rpm.BINDING_ALIASED_RAW,
        storages=[raw],
        pools=[
            rpm.PoolEntry(
                tag="dsv4.swa.g0",
                layer_name=SWA,
                storage_index=0,
                base_offset_bytes=512,
                block_stride_bytes=page_bytes,
                num_blocks=4,
                regions=_row_region(page_bytes, 1),
                dtype_tag="bfloat16",
            ),
        ],
    )
    with pytest.raises(RuntimeError, match="page-aligned offsets and strides"):
        rlf.measured_dsv4_layout_fingerprint(
            bad_offset_manifest,
            layout_getter=lambda _: ((2, 1, 0), ((8, 128),), 16),
            package_version=_test_pkg_version,
        )

    # A 1-row rank-4 packed-row cache has unit_bytes == page_bytes but must
    # stay under strict packed-row order/tile checks, never whole_page.
    raw_1row = torch.zeros((4, 1, 4, 128), dtype=torch.uint8)
    packed_manifest = rpm.PoolManifest(
        binding=rpm.BINDING_PRIVATE_TYPED,
        storages=[raw_1row],
        pools=[
            rpm.PoolEntry(
                tag="dsv4.hca.g0",
                layer_name=ATTN,
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=512,
                num_blocks=4,
                regions=_row_region(512, 1),
                dtype_tag="uint8",
            ),
        ],
    )
    with pytest.raises(RuntimeError, match="natural physical order"):
        rlf.measured_dsv4_layout_fingerprint(
            packed_manifest,
            layout_getter=lambda _: ((2, 3, 1, 0), ((4, 128), (4, 1)), 8),
            package_version=_test_pkg_version,
        )

    # The same holds for a 1-row rank-3 word-row cache: a permuted layout
    # that the whole-page rule would admit is still refused.
    raw_1row_words = torch.zeros((4, 1, 128), dtype=torch.int32)
    word_manifest = rpm.PoolManifest(
        binding=rpm.BINDING_PRIVATE_TYPED,
        storages=[raw_1row_words],
        pools=[
            rpm.PoolEntry(
                tag="dsv4.hca.g0",
                layer_name=ATTN,
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=512,
                num_blocks=4,
                regions=_row_region(512, 1),
                dtype_tag="int32",
            ),
        ],
    )
    with pytest.raises(RuntimeError, match="natural physical order"):
        rlf.measured_dsv4_layout_fingerprint(
            word_manifest,
            layout_getter=lambda _: ((1, 2, 0), (), 32),
            package_version=_test_pkg_version,
        )
    _, payload = rlf.measured_dsv4_layout_fingerprint(
        word_manifest,
        layout_getter=lambda _: ((2, 1, 0), ((1, 128),), 32),
        package_version=_test_pkg_version,
    )
    (layout,) = payload["layouts"].values()
    assert layout["page_shape"] == [1, 1, 128]
