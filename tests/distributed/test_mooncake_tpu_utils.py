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
"""Unit tests for shared TorchTPU <-> Mooncake TENT buffer bridge utilities."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import pytest
import torch

from vllm_torchtpu.distributed.kv_transfer import mooncake_tpu_utils as mc_utils


@dataclass(frozen=True)
class _FakeShard:
    fake_addr: int
    size: int
    device: int = 0


class _FakeMooncakeTpu:
    def __init__(self, shards_per_tensor: int = 1, mismatch_count: bool = False):
        self.shards_per_tensor = shards_per_tensor
        self.mismatch_count = mismatch_count
        self.prepared_tensors: list[torch.Tensor] = []
        self.unregistered: list[_FakeShard] = []
        self._next_addr = 0x1000_0000

    def prepare(self, tensors, *, provider):
        assert provider is not None
        self.prepared_tensors = list(tensors)
        count = len(tensors) - 1 if self.mismatch_count else len(tensors)
        out: list[list[_FakeShard]] = []
        for idx in range(count):
            t = tensors[idx]
            group: list[_FakeShard] = []
            for s_idx in range(self.shards_per_tensor):
                group.append(
                    _FakeShard(
                        fake_addr=self._next_addr,
                        size=t.numel() * t.element_size(),
                        device=s_idx,
                    )
                )
                self._next_addr += 0x1000_0000
            out.append(group)
        return out

    def unregister(self, shards):
        self.unregistered.extend(shards)


def test_canonicalize_deduplicates_ubp_and_aliases_storage():
    num_blocks = 4
    pool0 = torch.zeros(8, 16, dtype=torch.float32)  # 512 B -> 128 B/block
    pool1 = torch.zeros(16, 8, dtype=torch.float32)  # 512 B -> 128 B/block
    kv_caches = {
        "layers.0.attn": pool0.view(4, 2, 16),
        "layers.1.attn": pool0.view(8, 4, 4),
        "layers.2.mamba": [pool1[:, :4], pool1[:, 4:]],
    }

    pools = mc_utils.canonicalize_tpu_kv_pools(kv_caches, num_blocks)
    assert len(pools) == 2
    for pool, src in zip(pools, (pool0, pool1)):
        assert pool.page_size_bytes == 128
        assert pool.tensor.dtype == torch.int8
        assert pool.tensor.shape == (num_blocks, 128)
        assert pool.tensor.is_contiguous()
        assert pool.tensor.storage_offset() == 0
        assert (
            pool.tensor.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
        )

    pool1.view(torch.int8)[0, 3] = 77
    assert pools[1].tensor[0, 3].item() == 77


def test_canonicalize_rejects_unaligned_page_size():
    # 4 blocks x 48 bytes -> 48 % 32 != 0
    pool = torch.zeros(4, 48, dtype=torch.int8)
    with pytest.raises(ValueError, match="multiples of 32 bytes"):
        mc_utils.canonicalize_tpu_kv_pools({"attn": pool}, num_blocks=4)


def test_canonicalize_rejects_non_divisible_storage():
    pool = torch.zeros(96, dtype=torch.int8)
    with pytest.raises(ValueError, match="whole scheduler blocks"):
        mc_utils.canonicalize_tpu_kv_pools({"attn": pool}, num_blocks=5)


def test_coalesce_block_pairs():
    runs = mc_utils.coalesce_block_pairs(
        src_block_ids=[2, 3, 4, 9, 10, 11, 20],
        dst_block_ids=[5, 6, 7, 1, 2, 9, 10],
    )
    assert runs == [(2, 5, 3), (9, 1, 2), (11, 9, 1), (20, 10, 1)]
    assert mc_utils.coalesce_block_pairs([], []) == []

    with pytest.raises(ValueError, match="equal length"):
        mc_utils.coalesce_block_pairs([1, 2], [1])


def test_build_p2p_transfer_plan_coalesces_across_pools():
    local_ptrs, remote_ptrs, lengths = mc_utils.build_p2p_transfer_plan(
        local_pool_addrs=[0x1000, 0x9000],
        remote_pool_addrs=[0x2000, 0xA000],
        page_sizes=[64, 128],
        local_block_ids=[5, 6, 7, 1],
        remote_block_ids=[2, 3, 4, 9],
    )
    # 2 coalesced runs x 2 pools = 4 spans instead of 8 per-block spans.
    assert local_ptrs == [
        0x1000 + 5 * 64,
        0x1000 + 1 * 64,
        0x9000 + 5 * 128,
        0x9000 + 1 * 128,
    ]
    assert remote_ptrs == [
        0x2000 + 2 * 64,
        0x2000 + 9 * 64,
        0xA000 + 2 * 128,
        0xA000 + 9 * 128,
    ]
    assert lengths == [3 * 64, 64, 3 * 128, 128]


def test_build_store_block_buffers():
    ptrs, sizes = mc_utils.build_store_block_buffers(
        shard_addrs=[0x1000, 0x5000],
        page_sizes=[64, 128],
        block_ids=[1, 3],
    )
    assert ptrs == [
        [0x1000 + 64, 0x5000 + 128],
        [0x1000 + 3 * 64, 0x5000 + 3 * 128],
    ]
    assert sizes == [[64, 128], [64, 128]]


def test_tent_env_and_protocol_mapping(monkeypatch):
    monkeypatch.delenv("MC_TENT_CONF", raising=False)
    monkeypatch.delenv("MC_USE_TENT", raising=False)
    monkeypatch.delenv("MC_STORE_MEMCPY", raising=False)
    monkeypatch.setattr(mc_utils, "_AUTO_CONFIGURED_TENT_CONF", None)

    assert mc_utils.store_protocol_for_tent("hp_tcp") == "tcp"
    assert mc_utils.store_protocol_for_tent("tcp") == "tcp"
    assert mc_utils.store_protocol_for_tent("rdma") == "rdma"

    # Metadata-only scheduler disables TPU transport and conflicting transports.
    sched_conf = mc_utils.configure_tent_tpu_env(
        protocol="hp_tcp", connections=16, host_ip="10.0.0.5", tpu_enable=False
    )
    assert os.environ["MC_USE_TENT"] == "1"
    assert os.environ["MC_STORE_MEMCPY"] == "0"
    parsed_sched = json.loads(sched_conf)
    assert parsed_sched["rpc_server_hostname"] == "10.0.0.5"
    assert parsed_sched["transports"]["tpu"] == {"enable": False}
    assert parsed_sched["transports"]["tcp"] == {"enable": False}
    assert parsed_sched["transports"]["hp_tcp"] == {
        "enable": True,
        "connections_per_peer": 16,
    }
    assert parsed_sched["transports"]["rdma"] == {"enable": False}
    assert parsed_sched["transports"]["shm"] == {"enable": False}
    assert parsed_sched["transports"]["io_uring"] == {"enable": False}

    # In-process worker call upgrades auto-configured scheduler config to TPU=True.
    worker_conf = mc_utils.configure_tent_tpu_env(
        protocol="hp_tcp", connections=16, host_ip="10.0.0.5", tpu_enable=True
    )
    parsed_worker = json.loads(worker_conf)
    assert parsed_worker["transports"]["tpu"] == {"enable": True}
    assert parsed_worker["transports"]["tcp"] == {"enable": False}
    assert parsed_worker["transports"]["hp_tcp"] == {
        "enable": True,
        "connections_per_peer": 16,
    }

    # Plain TCP mode disables hp_tcp explicitly.
    tcp_cfg = mc_utils.build_tent_tpu_config(protocol="tcp", host_ip="10.0.0.6")
    assert tcp_cfg["rpc_server_hostname"] == "10.0.0.6"
    assert tcp_cfg["transports"]["tcp"] == {"enable": True}
    assert tcp_cfg["transports"]["hp_tcp"] == {"enable": False}

    # Operator-supplied MC_TENT_CONF is preserved unconditionally.
    monkeypatch.setenv("MC_TENT_CONF", '{"custom": true}')
    assert mc_utils.configure_tent_tpu_env(protocol="tcp") == '{"custom": true}'


def test_resolve_local_host_ip():
    assert mc_utils.resolve_local_host_ip(" 10.1.2.3 ") == "10.1.2.3"
    resolved = mc_utils.resolve_local_host_ip("")
    assert isinstance(resolved, str) and len(resolved) > 0


def test_export_and_unregister_tpu_kv_pools_and_error_cleanup():
    t0 = torch.zeros(4, 64, dtype=torch.int8)
    t1 = torch.zeros(4, 128, dtype=torch.int8)
    fake_tpu = _FakeMooncakeTpu(shards_per_tensor=1)

    shards = mc_utils.export_tpu_kv_pools(
        [t0, t1], provider=object(), mc_tpu_module=fake_tpu
    )
    assert len(shards) == 2
    assert [s.size for s in shards] == [256, 512]

    mc_utils.unregister_tpu_kv_pools(shards, mc_tpu_module=fake_tpu)
    assert fake_tpu.unregistered == shards

    # Multi-shard per pool tensor must clean up and raise.
    bad_tpu = _FakeMooncakeTpu(shards_per_tensor=2)
    with pytest.raises(RuntimeError, match="Expected 1 local TPU shard"):
        mc_utils.export_tpu_kv_pools([t0], provider=object(), mc_tpu_module=bad_tpu)
    assert len(bad_tpu.unregistered) == 2


def test_build_group_pool_indices_hybrid_ubp():
    p0 = torch.zeros(4, 64, dtype=torch.int8)
    p1 = torch.zeros(4, 64, dtype=torch.int8)
    p2 = torch.zeros(4, 64, dtype=torch.int8)
    kv_caches = {
        "attn.0": p0.view(4, 2, 32),
        "mamba.0": [p0.view(4, 64)],
        "mamba.1": [p1.view(4, 64)],
        "mamba.2": [p2.view(4, 64)],
    }
    pools = mc_utils.canonicalize_tpu_kv_pools(kv_caches, num_blocks=4)
    assert len(pools) == 3

    from types import SimpleNamespace

    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["attn.0"]),
            SimpleNamespace(layer_names=["mamba.0", "mamba.1", "mamba.2"]),
        ]
    )
    mapping = mc_utils.build_group_pool_indices(kv_caches, kv_cfg, pools)
    assert mapping == {0: [0], 1: [0, 1, 2]}


def test_acquire_and_release_shared_tpu_kv_pools_refcount():
    base = torch.zeros(4, 64, dtype=torch.int8)
    view_a = torch.empty(0, dtype=torch.int8).set_(base.untyped_storage()).view(4, 64)
    view_b = torch.empty(0, dtype=torch.int8).set_(base.untyped_storage()).view(4, 64)

    class _CountingMooncakeTpu(_FakeMooncakeTpu):
        def __init__(self):
            super().__init__(shards_per_tensor=1)
            self.prepare_calls = 0

        def prepare(self, tensors, *, provider):
            self.prepare_calls += 1
            return super().prepare(tensors, provider=provider)

    fake_tpu = _CountingMooncakeTpu()
    provider = object()

    shards_a = mc_utils.acquire_tpu_kv_pools(
        [view_a], provider=provider, mc_tpu_module=fake_tpu
    )
    shards_b = mc_utils.acquire_tpu_kv_pools(
        [view_b], provider=provider, mc_tpu_module=fake_tpu
    )
    assert fake_tpu.prepare_calls == 1
    assert shards_a == shards_b

    # First release decrements refcount without unregistering.
    mc_utils.release_tpu_kv_pools(shards_a, mc_tpu_module=fake_tpu)
    assert fake_tpu.unregistered == []

    # Final release unregisters the shared shards.
    mc_utils.release_tpu_kv_pools(shards_b, mc_tpu_module=fake_tpu)
    assert fake_tpu.unregistered == shards_a


def test_canonicalize_preserves_base_shape_when_physical_blocks_exceed_num_blocks():
    # Exact Qwen3.5 UBP geometry: 512 physical sub-blocks (4 per scheduler block),
    # num_blocks=128 -> page_size_bytes=524,288, total=64 MiB.
    base_ubp = torch.empty((512, 2, 64, 4, 256), dtype=torch.int8)
    reshaped_view = base_ubp.view(128, 524288)
    pools = mc_utils.canonicalize_tpu_kv_pools(
        {"layers.0.attn": base_ubp, "layers.1.mamba": reshaped_view},
        num_blocks=128,
    )
    assert len(pools) == 1
    assert pools[0].page_size_bytes == 524288
    assert pools[0].tensor.shape == (128, 524288)
    assert pools[0].export_tensor is base_ubp
    assert pools[0].export_tensor.shape == (512, 2, 64, 4, 256)

    # Even if kv_caches only holds a reshaped view, _base recovers the base shape.
    pools_from_view = mc_utils.canonicalize_tpu_kv_pools(
        {"layers.0.view": reshaped_view},
        num_blocks=128,
    )
    assert pools_from_view[0].export_tensor is base_ubp
    assert pools_from_view[0].export_tensor.shape == (512, 2, 64, 4, 256)

    # Fallback when storage has no full-storage contiguous tensor (partial slice only).
    raw_storage = torch.UntypedStorage(4 * 64)
    partial_a = torch.empty(0, dtype=torch.int8).set_(raw_storage, 0, (2, 64))
    partial_b = torch.empty(0, dtype=torch.int8).set_(raw_storage, 2 * 64, (2, 64))
    pools_fallback = mc_utils.canonicalize_tpu_kv_pools(
        {"layers.0.split": [partial_a, partial_b]},
        num_blocks=4,
    )
    assert pools_fallback[0].export_tensor.shape == (4, 64)
    assert pools_fallback[0].page_size_bytes == 64


def test_canonicalize_and_group_indices_glm52_mla_with_indexer():
    from types import SimpleNamespace

    num_blocks = 8
    # GLM-5.2 MLA: (nope, rope) tuple per attention layer + standalone indexer k_cache,
    # all in one UniformTypeKVCacheSpecs group with heterogeneous per-pool page sizes.
    nope0 = torch.zeros((num_blocks, 4, 128), dtype=torch.int32)  # 2048 B/block
    rope0 = torch.zeros((num_blocks, 1, 128), dtype=torch.int32)  # 512 B/block
    idx0 = torch.zeros((num_blocks, 2, 4, 32), dtype=torch.uint8)  # 256 B/block
    kv_caches = {
        "model.layers.0.self_attn.attn": (nope0, rope0),
        "model.layers.0.self_attn.indexer.k_cache": idx0,
    }

    pools = mc_utils.canonicalize_tpu_kv_pools(kv_caches, num_blocks=num_blocks)
    assert len(pools) == 3
    assert [p.page_size_bytes for p in pools] == [2048, 512, 256]
    assert pools[0].export_tensor is nope0
    assert pools[1].export_tensor is rope0
    assert pools[2].export_tensor is idx0

    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[
                    "model.layers.0.self_attn.attn",
                    "model.layers.0.self_attn.indexer.k_cache",
                ]
            )
        ]
    )
    assert mc_utils.build_group_pool_indices(kv_caches, kv_cfg, pools) == {0: [0, 1, 2]}


def test_canonicalize_and_group_indices_dsv4_six_group_overlaid():
    from types import SimpleNamespace

    num_blocks = 16
    # Mirror DsV4KVCacheAllocator: 5 physical storages overlaid across 6 groups.
    csa_nope = torch.zeros((num_blocks, 4, 128), dtype=torch.int32)  # pool 0 (2048 B)
    csa_rope = torch.zeros((num_blocks, 1, 128), dtype=torch.int32)  # pool 1 (512 B)
    idx_k = torch.zeros((num_blocks, 33, 4, 16), dtype=torch.uint8)  # pool 2 (2112 B)
    hca_kv = torch.zeros((num_blocks, 4, 4, 128), dtype=torch.uint8)  # pool 3 (2048 B)
    swa_overflow = torch.zeros((num_blocks, 4, 128), dtype=torch.int32)  # pool 4

    kv_caches = {
        # Group 0: full attention compressed KV (CSA pair + indexer + HCA).
        "layers.0.attn": (csa_nope, csa_rope),
        "layers.0.attn.indexer.k_cache": idx_k,
        "layers.1.attn": hca_kv,
        # Group 1: SWA overlaid on CSA NoPE + overflow array.
        "layers.0.swa_cache": csa_nope,
        "layers.1.swa_cache": swa_overflow,
        # Group 2: second SWA group overlaid on CSA NoPE.
        "layers.2.swa_cache": csa_nope,
        # Group 3: CSA + indexer compressor states (CSA state aliases (nope, rope)
        # tuple, but state rows live in nope [0] only).
        "layers.0.attn.compressor.state_cache": (csa_nope, csa_rope),
        "layers.0.attn.indexer.compressor.state_cache": idx_k,
        # Group 4: HCA compressor state overlaid on CSA NoPE.
        "layers.1.attn.compressor.state_cache": csa_nope,
        # Group 5: additional indexer state overlaid on idx_k.
        "layers.2.attn.indexer.compressor.state_cache": idx_k,
    }

    pools = mc_utils.canonicalize_tpu_kv_pools(kv_caches, num_blocks=num_blocks)
    assert len(pools) == 5
    assert [p.page_size_bytes for p in pools] == [2048, 512, 2112, 2048, 2048]

    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[
                    "layers.0.attn",
                    "layers.0.attn.indexer.k_cache",
                    "layers.1.attn",
                ]
            ),
            SimpleNamespace(layer_names=["layers.0.swa_cache", "layers.1.swa_cache"]),
            SimpleNamespace(layer_names=["layers.2.swa_cache"]),
            SimpleNamespace(
                layer_names=[
                    "layers.0.attn.compressor.state_cache",
                    "layers.0.attn.indexer.compressor.state_cache",
                ]
            ),
            SimpleNamespace(layer_names=["layers.1.attn.compressor.state_cache"]),
            SimpleNamespace(
                layer_names=["layers.2.attn.indexer.compressor.state_cache"]
            ),
        ]
    )
    mapping = mc_utils.build_group_pool_indices(kv_caches, kv_cfg, pools)
    assert mapping == {
        0: [0, 1, 2, 3],
        1: [0, 4],
        2: [0],
        # Group 3 excludes pool 1 (csa_rope) because compressor state writes NoPE only.
        3: [0, 2],
        4: [0],
        5: [2],
    }
