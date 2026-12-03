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
"""Live carrier binding; CPU bytes do not prove the TPU physical layout."""

from dataclasses import replace

import pytest
import torch
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.worker.utils import AttentionGroup

from tests.models.qwen4_exp.experimental.runner.test_pool import pool_config
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import ManifestError
from vllm_torchtpu.kv_cache_materializer import materialize_kv_cache_tensors
from vllm_torchtpu.models.qwen4_exp.experimental.attention import (
    Qwen4ExpPooledQSABackend,
)
from vllm_torchtpu.models.qwen4_exp.experimental.pd_manifest import (
    build_transfer_manifest,
)
from vllm_torchtpu.models.qwen4_exp.experimental.pool_layout import pooled_cache_specs


def live_pool(tp=1, device="cpu", num_blocks=64, ssm="bfloat16"):
    cfg = pool_config(tp=tp, ssm=ssm)
    cfg.cache_config.enable_prefix_caching = False
    cfg.cache_config.mamba_cache_mode = "none"
    layout, specs = pooled_cache_specs(cfg)
    expected_ssm = torch.float32 if ssm == "float32" else torch.bfloat16
    assert all(
        spec.dtypes[1] == expected_ssm
        for name, spec in specs.items()
        if name.endswith(".linear_attn")
    )
    cfg.cache_config.block_size = layout.block_size
    cfg.cache_config.mamba_block_size = cfg.model_config.max_model_len
    groups = get_kv_cache_groups(cfg, specs)
    config = get_kv_cache_config_from_groups(
        cfg, groups, num_blocks * layout.page_bytes
    )
    config.kv_cache_layout = "BLHNC"
    materialized = materialize_kv_cache_tensors(
        kv_cache_config=config,
        attn_groups=[
            [
                AttentionGroup(
                    backend=Qwen4ExpPooledQSABackend,
                    layer_names=group.layer_names,
                    kv_cache_spec=group.kv_cache_spec,
                    kv_cache_group_id=index,
                    metadata_builders=[],
                )
            ]
            for index, group in enumerate(groups)
        ],
        kernel_block_sizes=[group.kv_cache_spec.block_size for group in groups],
        device=torch.device(device),
        cache_dtype="fp8_e4m3",
    )
    return config, materialized


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("ssm", ["bfloat16", "float32"])
def test_full_pages_keep_all_owners_and_group_specific_aliases(monkeypatch, tp, ssm):
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "0")
    config, materialized = live_pool(tp, ssm=ssm)
    manifest = build_transfer_manifest(config, materialized)
    assert len(manifest.pools) == len(materialized.kv_caches)
    assert len({p.tag for p in manifest.pools}) == len(manifest.pools)
    assert all(a is b for a, b in zip(manifest.storages, materialized.raw_tensors))
    by_name = {p.layer_name: p for p in manifest.pools}
    for p in manifest.pools:
        assert p.live_bytes_per_block == p.block_stride_bytes
        assert p.regions[0].extent_end_bytes == p.block_stride_bytes
        if p.layer_name.endswith(".self_attn"):
            compressed = by_name[p.layer_name + ".compressed_k"]
            ring = by_name[p.layer_name + ".raw_ring"]
            assert p.storage_index == compressed.storage_index == ring.storage_index
            assert len({p.tag, compressed.tag, ring.tag}) == 3


def test_reject_equal_shape_clone_instead_of_live_carrier():
    config, materialized = live_pool()
    name = next(iter(materialized.kv_caches))
    caches = dict(materialized.kv_caches)
    raw = materialized.layer_to_raw[name]
    clone = torch.empty_like(raw)
    caches[name] = [clone] if isinstance(caches[name], list) else clone
    with pytest.raises(ManifestError, match="not its live carrier"):
        build_transfer_manifest(config, replace(materialized, kv_caches=caches))


def test_reject_missing_owner_and_duplicate_storage():
    config, materialized = live_pool()
    caches = dict(materialized.kv_caches)
    caches.pop(next(iter(caches)))
    with pytest.raises(ManifestError, match="every live cache owner"):
        build_transfer_manifest(config, replace(materialized, kv_caches=caches))
    with pytest.raises(ManifestError, match="repeats a carrier"):
        build_transfer_manifest(
            config, replace(materialized, raw_tensors=materialized.raw_tensors * 2)
        )


def test_reject_replaced_raw_storage():
    config, materialized = live_pool()
    replacement = list(materialized.raw_tensors)
    replacement[0] = torch.empty_like(replacement[0])
    with pytest.raises(ManifestError, match="not its live carrier"):
        build_transfer_manifest(config, replace(materialized, raw_tensors=replacement))


def test_reject_wrong_page_capacity():
    config, materialized = live_pool()
    config.num_blocks += 1
    with pytest.raises((ManifestError, AssertionError)):
        build_transfer_manifest(config, materialized)


@pytest.mark.parametrize("tp", [1, 8])
def test_packed_compressed_keys_transfer_whole_owner_pages(monkeypatch, tp):
    """Packed members ride their owner group's whole pages; nothing is lost."""
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "1")
    config, materialized = live_pool(tp)
    manifest = build_transfer_manifest(config, materialized)
    names = {p.layer_name for p in manifest.pools}
    attention = sorted(n for n in names if n.endswith(".self_attn"))
    owners = sorted(n for n in names if n.endswith(".compressed_k"))
    assert 1 <= len(owners) < len(attention)
    assert names == set(materialized.kv_caches)
    for pool in manifest.pools:
        if pool.layer_name in owners:
            assert pool.regions[0].extent_end_bytes == pool.block_stride_bytes


def test_paired_main_kv_transfers_whole_owner_pages(monkeypatch):
    """Paired layers ride their owner group's whole pages; nothing is lost."""
    monkeypatch.setenv("QWEN4_EXP_PACK_COMPRESSED_K", "0")
    monkeypatch.setenv("QWEN4_EXP_PACK_MAIN_KV", "1")
    config, materialized = live_pool(8)
    manifest = build_transfer_manifest(config, materialized)
    names = {p.layer_name for p in manifest.pools}
    main = sorted(n for n in names if n.endswith(".self_attn"))
    compressed = sorted(n for n in names if n.endswith(".compressed_k"))
    assert len(main) * 2 == len(compressed)
    assert names == set(materialized.kv_caches)
    for pool in manifest.pools:
        assert pool.regions[0].extent_end_bytes == pool.block_stride_bytes
