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
"""Deviceless tests for the DeepSeek-V4.1 shared word-row pool manifest."""

import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

from .raiden_test_utils import FakeTensor, dsv41_materialization


def _pools(manifest):
    return [
        (
            pool.tag,
            pool.layer_name,
            pool.base_offset_bytes,
            pool.regions[0].num_units,
            pool.regions[0].unit_bytes,
        )
        for pool in manifest.pools
    ]


def test_dsv41_manifest_emits_a_pool_per_layer_and_a_scale_pool_per_fp8_layer():
    materialized, groups = dsv41_materialization()
    pool, scale = materialized.raw_tensors

    manifest = rpm.build_dsv41_pool_manifest(
        kv_cache_groups=groups, materialized=materialized
    )

    assert manifest.binding == rpm.BINDING_ALIASED_RAW
    assert manifest.storages == [pool, scale]
    attn = ["model.layers.0.attn", "model.layers.1.attn"]
    # FP8 compressed KV is 32 records of one pool row per page, and its scale
    # pool holds one 4-byte scale per record at 1/128 of the byte position.
    # An SWA page is one 64 KiB unit. An indexer page is 32 * 132 bytes
    # rounded up to nine pool rows. A state page is the 8-row ring.
    assert _pools(manifest) == [
        ("dsv4.csa.nope.r2.g0", attn[0], 0, 32, 512),
        ("dsv4.csa.scale.r2.g0", attn[0], 0, 32, 4),
        ("dsv4.csa.nope.r2.g0", attn[1], 16384, 32, 512),
        ("dsv4.csa.scale.r2.g0", attn[1], 128, 32, 4),
        ("dsv4.idx.r2.g1", f"{attn[0]}.indexer.k_cache", 0, 1, 4608),
        ("dsv4.idx.r2.g1", f"{attn[1]}.indexer.k_cache", 8192, 1, 4608),
        ("dsv4.swa.g2", f"{attn[0]}.swa_cache", 0, 1, 65536),
        ("dsv4.swa.g2", f"{attn[1]}.swa_cache", 65536, 1, 65536),
        ("dsv4.state.csa.g3", f"{attn[0]}.compressor.state_cache", 0, 8, 4096),
        ("dsv4.state.csa.g3", f"{attn[1]}.compressor.state_cache", 32768, 8, 4096),
        (
            "dsv4.state.idx.g4",
            f"{attn[0]}.indexer.compressor.state_cache",
            0,
            8,
            1024,
        ),
        (
            "dsv4.state.idx.g4",
            f"{attn[1]}.indexer.compressor.state_cache",
            8192,
            8,
            1024,
        ),
    ]
    assert {
        (pool.storage_index, pool.dtype_tag, pool.block_stride_bytes, pool.num_blocks)
        for pool in manifest.pools
    } == {(0, "int32", 131072, 16), (1, "float32", 1024, 16)}
    assert rpm.verify_storage_binding(
        manifest=manifest,
        named_kv_caches=materialized.kv_caches,
        raw_tensors=materialized.raw_tensors,
    ) == len(manifest.storages)


def test_dsv41_manifest_tags_a_layer_without_a_scale_pool_as_hca():
    materialized, groups = dsv41_materialization(fp8=False)

    manifest = rpm.build_dsv41_pool_manifest(
        kv_cache_groups=groups, materialized=materialized
    )

    # A page is 32 records of two pool rows, and there is no scale pool.
    assert _pools(manifest)[:2] == [
        ("dsv4.hca.r2.g0", "model.layers.0.attn", 0, 32, 1024),
        ("dsv4.hca.r2.g0", "model.layers.1.attn", 32768, 32, 1024),
    ]
    assert sorted(manifest.tag_counts()) == [
        "dsv4.hca.r2.g0",
        "dsv4.idx.r2.g1",
        "dsv4.state.hca.g3",
        "dsv4.state.idx.g4",
        "dsv4.swa.g2",
    ]


def test_dsv41_manifest_rejects_a_two_bank_pool():
    materialized, groups = dsv41_materialization(fp8=False)
    (pool,) = materialized.raw_tensors
    banks = (pool, FakeTensor(pool.shape, 4, dtype="torch.int32"))
    materialized.native_raw_cache = dict.fromkeys(materialized.native_raw_cache, banks)

    with pytest.raises(rpm.ManifestError, match="model.layers.0.attn .* two-bank"):
        rpm.build_dsv41_pool_manifest(kv_cache_groups=groups, materialized=materialized)
