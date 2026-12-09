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
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

from vllm_torchtpu.distributed.kv_transfer import mooncake_tpu_utils as mc_utils


@dataclass(frozen=True)
class _FakeShard:
    fake_addr: int
    size: int
    device: int = 0


class _FakeMooncakeTpu:
    def __init__(self, shards_per_tensor: int = 1):
        self.shards_per_tensor = shards_per_tensor
        self.prepare_calls = 0
        self.unregistered: list[_FakeShard] = []
        self._next_addr = 0x1000_0000

    def prepare(self, tensors, *, provider):
        assert provider is not None
        self.prepare_calls += 1
        out: list[list[_FakeShard]] = []
        for t in tensors:
            group = []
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
        assert pool.tensor.is_contiguous() and pool.tensor.storage_offset() == 0
        assert (
            pool.tensor.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
        )

    pool1.view(torch.int8)[0, 3] = 77
    assert pools[1].tensor[0, 3].item() == 77


@pytest.mark.parametrize(
    ("shape", "num_blocks", "match"),
    [
        ((4, 48), 4, "multiples of 32 bytes"),
        ((96,), 5, "whole scheduler blocks"),
    ],
)
def test_canonicalize_rejects_invalid_pool_geometry(shape, num_blocks, match):
    pool = torch.zeros(shape, dtype=torch.int8)
    with pytest.raises(ValueError, match=match):
        mc_utils.canonicalize_tpu_kv_pools({"attn": pool}, num_blocks=num_blocks)


def test_canonicalize_preserves_base_shape_and_partial_slice_fallback():
    base_ubp = torch.empty((512, 2, 64, 4, 256), dtype=torch.int8)
    reshaped_view = base_ubp.view(128, 524288)

    pools = mc_utils.canonicalize_tpu_kv_pools(
        {"layers.0.attn": base_ubp, "layers.1.mamba": reshaped_view}, num_blocks=128
    )
    assert len(pools) == 1
    assert pools[0].page_size_bytes == 524288
    assert pools[0].tensor.shape == (128, 524288)
    assert pools[0].export_tensor is base_ubp

    # View-only registration still recovers the base shape via tensor._base.
    pools_view = mc_utils.canonicalize_tpu_kv_pools(
        {"layers.0.view": reshaped_view}, num_blocks=128
    )
    assert pools_view[0].export_tensor is base_ubp

    # Partial slices without a full-storage base fall back to (num_blocks, page_size).
    raw_storage = torch.UntypedStorage(4 * 64)
    part_a = torch.empty(0, dtype=torch.int8).set_(raw_storage, 0, (2, 64))
    part_b = torch.empty(0, dtype=torch.int8).set_(raw_storage, 2 * 64, (2, 64))
    pools_fb = mc_utils.canonicalize_tpu_kv_pools(
        {"layers.0.split": [part_a, part_b]}, num_blocks=4
    )
    assert pools_fb[0].export_tensor.shape == (4, 64)
    assert pools_fb[0].page_size_bytes == 64


def test_coalesce_and_transfer_plan_builders():
    assert mc_utils.coalesce_block_pairs(
        [2, 3, 4, 9, 10, 11, 20], [5, 6, 7, 1, 2, 9, 10]
    ) == [(2, 5, 3), (9, 1, 2), (11, 9, 1), (20, 10, 1)]
    assert mc_utils.coalesce_block_pairs([], []) == []
    with pytest.raises(ValueError, match="equal length"):
        mc_utils.coalesce_block_pairs([1, 2], [1])

    lptrs, rptrs, lengths = mc_utils.build_p2p_transfer_plan(
        [0x1000, 0x9000], [0x2000, 0xA000], [64, 128], [5, 6, 7, 1], [2, 3, 4, 9]
    )
    assert lptrs == [0x1000 + 320, 0x1000 + 64, 0x9000 + 640, 0x9000 + 128]
    assert rptrs == [0x2000 + 128, 0x2000 + 576, 0xA000 + 256, 0xA000 + 1152]
    assert lengths == [192, 64, 384, 128]

    ptrs, sizes = mc_utils.build_store_block_buffers(
        [0x1000, 0x5000], [64, 128], [1, 3]
    )
    assert ptrs == [[0x1040, 0x5080], [0x10C0, 0x5180]]
    assert sizes == [[64, 128], [64, 128]]


def test_tent_env_protocol_mapping_and_host_ip(monkeypatch):
    for var in ("MC_TENT_CONF", "MC_USE_TENT", "MC_STORE_MEMCPY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(mc_utils, "_AUTO_CONFIGURED_TENT_CONF", None)

    assert mc_utils.store_protocol_for_tent("hp_tcp") == "tcp"
    assert mc_utils.store_protocol_for_tent("tcp") == "tcp"
    assert mc_utils.store_protocol_for_tent("rdma") == "rdma"

    sched = json.loads(
        mc_utils.configure_tent_tpu_env(
            protocol="hp_tcp", connections=16, host_ip="10.0.0.5", tpu_enable=False
        )
    )
    assert os.environ["MC_USE_TENT"] == "1" and os.environ["MC_STORE_MEMCPY"] == "0"
    assert sched["rpc_server_hostname"] == "10.0.0.5"
    assert sched["transports"] == {
        "tpu": {"enable": False},
        "tcp": {"enable": False},
        "hp_tcp": {"enable": True, "connections_per_peer": 16},
        "rdma": {"enable": False},
        "shm": {"enable": False},
        "io_uring": {"enable": False},
    }

    # In-process worker upgrades auto-configured scheduler config to tpu=True.
    worker = json.loads(
        mc_utils.configure_tent_tpu_env(
            protocol="hp_tcp", connections=16, host_ip="10.0.0.5", tpu_enable=True
        )
    )
    assert worker["transports"]["tpu"] == {"enable": True}

    tcp_cfg = mc_utils.build_tent_tpu_config(protocol="tcp", host_ip="10.0.0.6")
    assert tcp_cfg["transports"]["tcp"] == {"enable": True}
    assert tcp_cfg["transports"]["hp_tcp"] == {"enable": False}

    monkeypatch.setenv("MC_TENT_CONF", '{"custom": true}')
    assert mc_utils.configure_tent_tpu_env(protocol="tcp") == '{"custom": true}'

    assert mc_utils.resolve_local_host_ip(" 10.1.2.3 ") == "10.1.2.3"
    assert len(mc_utils.resolve_local_host_ip("")) > 0


def test_export_unregister_error_cleanup_and_shared_refcount():
    t0 = torch.zeros(4, 64, dtype=torch.int8)
    t1 = torch.zeros(4, 128, dtype=torch.int8)
    fake_tpu = _FakeMooncakeTpu(shards_per_tensor=1)

    shards = mc_utils.export_tpu_kv_pools(
        [t0, t1], provider=object(), mc_tpu_module=fake_tpu
    )
    assert [s.size for s in shards] == [256, 512]
    mc_utils.unregister_tpu_kv_pools(shards, mc_tpu_module=fake_tpu)
    assert fake_tpu.unregistered == shards

    bad_tpu = _FakeMooncakeTpu(shards_per_tensor=2)
    with pytest.raises(RuntimeError, match="Expected 1 local TPU shard"):
        mc_utils.export_tpu_kv_pools([t0], provider=object(), mc_tpu_module=bad_tpu)
    assert len(bad_tpu.unregistered) == 2

    # Refcounted acquire/release deduplicates prepare() across views of one storage.
    shared_tpu = _FakeMooncakeTpu(shards_per_tensor=1)
    provider = object()
    view_a = torch.empty(0, dtype=torch.int8).set_(t0.untyped_storage()).view(4, 64)
    view_b = torch.empty(0, dtype=torch.int8).set_(t0.untyped_storage()).view(4, 64)
    sa = mc_utils.acquire_tpu_kv_pools(
        [view_a], provider=provider, mc_tpu_module=shared_tpu
    )
    sb = mc_utils.acquire_tpu_kv_pools(
        [view_b], provider=provider, mc_tpu_module=shared_tpu
    )
    assert shared_tpu.prepare_calls == 1 and sa == sb
    mc_utils.release_tpu_kv_pools(sa, mc_tpu_module=shared_tpu)
    assert shared_tpu.unregistered == []
    mc_utils.release_tpu_kv_pools(sb, mc_tpu_module=shared_tpu)
    assert shared_tpu.unregistered == sa


def test_build_group_pool_indices_hybrid_mla_and_dsv4_overlaid():
    # 1. Hybrid UBP (attention + Mamba layers sharing pools).
    p0, p1, p2 = (torch.zeros(4, 64, dtype=torch.int8) for _ in range(3))
    hyb_kv = {
        "attn.0": p0.view(4, 2, 32),
        "mamba.0": [p0.view(4, 64)],
        "mamba.1": [p1.view(4, 64)],
        "mamba.2": [p2.view(4, 64)],
    }
    hyb_pools = mc_utils.canonicalize_tpu_kv_pools(hyb_kv, num_blocks=4)
    hyb_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["attn.0"]),
            SimpleNamespace(layer_names=["mamba.0", "mamba.1", "mamba.2"]),
        ]
    )
    assert mc_utils.build_group_pool_indices(hyb_kv, hyb_cfg, hyb_pools) == {
        0: [0],
        1: [0, 1, 2],
    }

    # 2. GLM-5.2 MLA (nope, rope) + indexer in one UniformType group.
    nope = torch.zeros((8, 4, 128), dtype=torch.int32)
    rope = torch.zeros((8, 1, 128), dtype=torch.int32)
    idx = torch.zeros((8, 2, 4, 32), dtype=torch.uint8)
    mla_kv = {"layers.0.attn": (nope, rope), "layers.0.indexer": idx}
    mla_pools = mc_utils.canonicalize_tpu_kv_pools(mla_kv, num_blocks=8)
    assert [p.page_size_bytes for p in mla_pools] == [2048, 512, 256]
    assert [p.export_tensor for p in mla_pools] == [nope, rope, idx]
    mla_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["layers.0.attn", "layers.0.indexer"])
        ]
    )
    assert mc_utils.build_group_pool_indices(mla_kv, mla_cfg, mla_pools) == {
        0: [0, 1, 2]
    }

    # 3. DSv4 6-group overlaid storages (group 3 compressor state skips csa_rope).
    nb = 16
    csa_nope = torch.zeros((nb, 4, 128), dtype=torch.int32)
    csa_rope = torch.zeros((nb, 1, 128), dtype=torch.int32)
    idx_k = torch.zeros((nb, 33, 4, 16), dtype=torch.uint8)
    hca_kv = torch.zeros((nb, 4, 4, 128), dtype=torch.uint8)
    swa_ovf = torch.zeros((nb, 4, 128), dtype=torch.int32)
    dsv4_kv = {
        "layers.0.attn": (csa_nope, csa_rope),
        "layers.0.idx": idx_k,
        "layers.1.attn": hca_kv,
        "layers.0.swa": csa_nope,
        "layers.1.swa": swa_ovf,
        "layers.2.swa": csa_nope,
        "layers.0.attn.compressor.state_cache": (csa_nope, csa_rope),
        "layers.0.idx.compressor.state_cache": idx_k,
        "layers.1.attn.compressor.state_cache": csa_nope,
        "layers.2.idx.compressor.state_cache": idx_k,
    }
    dsv4_pools = mc_utils.canonicalize_tpu_kv_pools(dsv4_kv, num_blocks=nb)
    assert [p.page_size_bytes for p in dsv4_pools] == [2048, 512, 2112, 2048, 2048]
    dsv4_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["layers.0.attn", "layers.0.idx", "layers.1.attn"]
            ),
            SimpleNamespace(layer_names=["layers.0.swa", "layers.1.swa"]),
            SimpleNamespace(layer_names=["layers.2.swa"]),
            SimpleNamespace(
                layer_names=[
                    "layers.0.attn.compressor.state_cache",
                    "layers.0.idx.compressor.state_cache",
                ]
            ),
            SimpleNamespace(layer_names=["layers.1.attn.compressor.state_cache"]),
            SimpleNamespace(layer_names=["layers.2.idx.compressor.state_cache"]),
        ]
    )
    assert mc_utils.build_group_pool_indices(dsv4_kv, dsv4_cfg, dsv4_pools) == {
        0: [0, 1, 2, 3],
        1: [0, 4],
        2: [0],
        3: [0, 2],
        4: [0],
        5: [2],
    }


def test_resolve_dp_topology_and_common_tent_config(monkeypatch):
    assert mc_utils.resolve_dp_topology(None) == mc_utils.DpTopology()

    def _cfg(**kw):
        defaults = dict(
            data_parallel_size=1,
            data_parallel_size_local=1,
            data_parallel_rank=0,
            data_parallel_rank_local=0,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            nnodes_within_dp=1,
        )
        defaults.update(kw)
        return SimpleNamespace(parallel_config=SimpleNamespace(**defaults))

    # Single-host DP=8, TP=1.
    assert mc_utils.resolve_dp_topology(
        _cfg(
            data_parallel_size=8,
            data_parallel_size_local=8,
            data_parallel_rank=3,
            data_parallel_rank_local=3,
        )
    ) == mc_utils.DpTopology(
        dp_rank=3, dp_rank_local=3, dp_size=8, dp_size_local=8, local_workers_per_host=8
    )
    # Multi-host DP=16, DP_local=8 wraps dp_rank_local when None.
    assert mc_utils.resolve_dp_topology(
        _cfg(
            data_parallel_size=16,
            data_parallel_size_local=8,
            data_parallel_rank=10,
            data_parallel_rank_local=None,
            tensor_parallel_size=4,
            nnodes_within_dp=2,
        )
    ) == mc_utils.DpTopology(
        dp_rank=10,
        dp_rank_local=2,
        dp_size=16,
        dp_size_local=8,
        local_workers_per_host=16,
    )

    # parse_common_tent_config + configure_tent_tpu_env(tent_config=...) merge.
    monkeypatch.delenv("MC_TENT_CONF", raising=False)
    monkeypatch.setattr(mc_utils, "_AUTO_CONFIGURED_TENT_CONF", None)
    cfg = mc_utils.parse_common_tent_config(
        {
            "protocol": " HP_TCP ",
            "device_name": "eth0",
            "local_hostname": "10.0.0.9",
            "tent_connections": 8,
            "transfer_threads": 0,
            "tent_config": {"transports": {"hp_tcp": {"max_inflight": 64}}, "foo": 1},
        }
    )
    assert cfg.protocol == "hp_tcp"
    assert cfg.device_name == "eth0"
    assert cfg.host_ip == "10.0.0.9"
    assert cfg.tent_connections == 8
    assert cfg.transfer_threads == 1
    parsed = json.loads(
        mc_utils.configure_tent_tpu_env(tent_config=cfg, tpu_enable=True)
    )
    assert parsed["rpc_server_hostname"] == "10.0.0.9"
    assert parsed["foo"] == 1
    assert parsed["transports"]["hp_tcp"] == {
        "enable": True,
        "connections_per_peer": 8,
        "max_inflight": 64,
    }
    with pytest.raises(ValueError, match="tent_config.*mapping"):
        mc_utils.parse_common_tent_config({"tent_config": "bad"})


def test_unwrap_spec_imports_and_fence_helpers(monkeypatch):
    leaf_a = FullAttentionSpec(
        block_size=64, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    leaf_b = FullAttentionSpec(
        block_size=64, num_kv_heads=2, head_size=64, dtype=torch.float8_e4m3fn
    )
    wrapped = UniformTypeKVCacheSpecs(
        block_size=64, kv_cache_specs={"l0": leaf_a, "l1": leaf_b}
    )
    assert mc_utils.unwrap_representative_spec(wrapped) is leaf_a
    assert (
        mc_utils.unwrap_representative_spec(
            SimpleNamespace(kv_cache_specs={"l0": leaf_b})
        )
        is leaf_b
    )
    assert mc_utils.unwrap_representative_spec(leaf_a) is leaf_a
    assert mc_utils.unwrap_representative_spec(None) is None

    # import_mooncake_tpu and resolve_torch_mooncake_provider handle missing modules.
    fake_tpu = types.ModuleType("mooncake.tpu")
    fake_mc = types.ModuleType("mooncake")
    fake_mc.tpu = fake_tpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", fake_mc)
    monkeypatch.setitem(sys.modules, "mooncake.tpu", fake_tpu)
    assert mc_utils.import_mooncake_tpu() is fake_tpu

    monkeypatch.setitem(sys.modules, "mooncake", None)
    monkeypatch.setitem(sys.modules, "mooncake.tpu", None)
    with pytest.raises(ImportError, match="mooncake.tpu"):
        mc_utils.import_mooncake_tpu()

    monkeypatch.setitem(
        sys.modules, "tpu_sync.solutions.mooncake.torch.mooncake_provider", None
    )
    monkeypatch.setitem(sys.modules, "tpu_sync.solutions.mooncake.torch", None)
    with pytest.raises(ImportError, match="mooncake_provider"):
        mc_utils.resolve_torch_mooncake_provider()

    class _Event:
        def __init__(self, ready: bool):
            self.ready = ready
            self.synced = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.synced += 1

    pending = _Event(False)
    assert mc_utils.event_is_retired(pending) is False and pending.synced == 0
    mc_utils.synchronize_fence_event(pending)
    assert pending.synced == 1
    done = _Event(True)
    assert mc_utils.event_is_retired(done) is True and done.synced == 1
