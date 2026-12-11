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
"""Unit tests for TPUMooncakeOffloadingConnector, manager, and worker.

Runs on CPU tensors with in-memory FakeMooncakeStore and fake TPU fence events
(no TPU hardware or live mooncake_master required).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LookupResult,
    ReqContext,
    make_offload_key,
)

from vllm_torchtpu.distributed.kv_transfer import mooncake_tpu_utils as mc_utils
from vllm_torchtpu.offload.mooncake_connector import TPUMooncakeOffloadingConnector
from vllm_torchtpu.offload.mooncake_store import (
    MooncakeLoadStoreSpec,
    MooncakeOffloadConfig,
    MooncakeOffloadingManager,
    MooncakeStoreOffloadingWorker,
    TPUMooncakeStoreOffloadingSpec,
    build_mooncake_key_prefix,
    format_mooncake_block_key,
    parse_mooncake_offload_config,
)


@dataclass(frozen=True)
class _FakeShard:
    fake_addr: int
    size: int
    device: int = 0


class _FakeMooncakeTpu:
    def __init__(self):
        self.unregistered: list[_FakeShard] = []
        self._next_addr = 0x1000_0000

    def prepare(self, tensors, *, provider):
        del provider
        out = []
        for t in tensors:
            shard = _FakeShard(
                fake_addr=self._next_addr,
                size=t.numel() * t.element_size(),
                device=0,
            )
            self._next_addr += 0x1000_0000
            out.append([shard])
        return out

    def unregister(self, shards):
        self.unregistered.extend(shards)


class _FakeFenceEvent:
    def __init__(self, retired: bool = False):
        self.retired = retired
        self.synced = False

    def query(self) -> bool:
        return self.retired

    def synchronize(self) -> None:
        self.retired = True
        self.synced = True


class _FakeMooncakeStore:
    """In-memory stand-in for `mooncake.store.MooncakeDistributedStore`."""

    def __init__(self):
        self.setup_calls: list[tuple] = []
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []
        self.objects: dict[str, list[tuple[int, int]]] = {}
        self.put_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.get_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.exist_calls: list[list[str]] = []
        self.fail_put = False
        self.already_exists_put = False
        self.fail_get = False
        self.fail_exist = False
        self.closed = False

    def setup(self, *args) -> int:
        self.setup_calls.append(args)
        return 0

    def register_buffer(self, addr: int, size: int) -> int:
        self.registered[addr] = size
        return 0

    def unregister_buffer(self, addr: int) -> int:
        self.registered.pop(addr, None)
        self.unregistered.append(addr)
        return 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.exist_calls.append(list(keys))
        if self.fail_exist:
            raise RuntimeError("master unreachable")
        return [1 if k in self.objects else 0 for k in keys]

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        all_ptrs: list[list[int]],
        all_sizes: list[list[int]],
    ) -> list[int]:
        self.put_calls.append((list(keys), list(all_ptrs), list(all_sizes)))
        if self.fail_put:
            return [-1 for _ in keys]
        for k, ptrs, sizes in zip(keys, all_ptrs, all_sizes):
            self.objects[k] = list(zip(ptrs, sizes))
        if self.already_exists_put:
            return [-705 for _ in keys]
        return [0 for _ in keys]

    def batch_get_into_multi_buffers(
        self,
        keys: list[str],
        all_ptrs: list[list[int]],
        all_sizes: list[list[int]],
    ) -> list[int]:
        self.get_calls.append((list(keys), list(all_ptrs), list(all_sizes)))
        if self.fail_get:
            return [-1 for _ in keys]
        out = []
        for k, sizes in zip(keys, all_sizes):
            out.append(sum(sizes) if k in self.objects else -1)
        return out

    def remove_all(self) -> int:
        self.objects.clear()
        return 0

    def close(self) -> None:
        self.closed = True


def _sample_config() -> MooncakeOffloadConfig:
    return MooncakeOffloadConfig(
        master_server_address="127.0.0.1:50051",
        metadata_server="http://127.0.0.1:8080/metadata",
        protocol="hp_tcp",
        device_name="",
        global_segment_size=64 * 1024 * 1024,
        local_buffer_size=16 * 1024 * 1024,
        tent_connections=4,
        transfer_threads=2,
        namespace="unit",
        host_ip="127.0.0.1",
    )


def _wait_for_results(worker: MooncakeStoreOffloadingWorker, expected: int):
    deadline = time.monotonic() + 5.0
    results = []
    while len(results) < expected and time.monotonic() < deadline:
        results.extend(worker.get_finished())
        if len(results) < expected:
            time.sleep(0.01)
    assert len(results) == expected
    return results


def test_parse_offload_config_and_key_prefix(monkeypatch):
    monkeypatch.setenv("TPU_MOONCAKE_MASTER_SERVER_ADDRESS", "10.0.0.1:50051")
    monkeypatch.setenv("TPU_MOONCAKE_METADATA_SERVER", "http://10.0.0.1:8080/meta")
    cfg = parse_mooncake_offload_config(
        {"global_segment_size": "2GB", "local_buffer_size": "256MB"}
    )
    assert cfg.master_server_address == "10.0.0.1:50051"
    assert cfg.metadata_server == "http://10.0.0.1:8080/meta"
    assert cfg.global_segment_size == 2 * 1024**3
    assert cfg.local_buffer_size == 256 * 1024**2

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="llama-3", dtype="bfloat16"),
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=64),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    p1 = build_mooncake_key_prefix(vllm_cfg, namespace="a")
    p2 = build_mooncake_key_prefix(vllm_cfg, namespace="b")
    assert p1 != p2
    assert p1 == build_mooncake_key_prefix(vllm_cfg, namespace="a")

    # DCP > 1 isolates key prefixes by cp_kv_cache_interleave_size without
    # altering the dcp=1/pcp=1 fingerprint.
    vllm_dcp_il4 = SimpleNamespace(
        model_config=SimpleNamespace(model="nvidia/GLM-5.2-NVFP4", dtype="bfloat16"),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=256),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=4,
        ),
    )
    vllm_dcp_il8 = SimpleNamespace(
        model_config=vllm_dcp_il4.model_config,
        cache_config=vllm_dcp_il4.cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=8,
        ),
    )
    assert build_mooncake_key_prefix(vllm_dcp_il4) != build_mooncake_key_prefix(
        vllm_dcp_il8
    )


def test_manager_lookup_requires_all_ranks_and_dedups_stores():
    store = _FakeMooncakeStore()
    mgr = MooncakeOffloadingManager(
        config=_sample_config(),
        key_prefix="mc_test",
        num_workers=2,
        enable_kv_cache_events=True,
        store=store,
    )
    ctx = ReqContext(req_id="req-1")
    k0 = make_offload_key(b"blk0", 0)
    k1 = make_offload_key(b"blk1", 0)

    # Empty store -> MISS.
    assert mgr.lookup(k0, ctx) == LookupResult.MISS

    # Prepare store marks keys in-flight -> HIT_PENDING, and duplicate offers
    # return an empty PrepareStoreOutput (not None, which signals alloc failure).
    prep = mgr.prepare_store([k0, k1], ctx)
    assert prep is not None
    assert prep.keys_to_store == [k0, k1]
    assert mgr.lookup(k0, ctx) == LookupResult.HIT_PENDING
    inflight_prep = mgr.prepare_store([k0, k1], ctx)
    assert inflight_prep is not None
    assert inflight_prep.keys_to_store == []
    assert isinstance(inflight_prep.store_spec, MooncakeLoadStoreSpec)
    assert inflight_prep.store_spec.keys == []

    # Only rank 0 persisted -> still MISS and prepare_store MUST re-offer k0.
    store.objects[format_mooncake_block_key("mc_test", 0, k0)] = [(0, 64)]
    mgr.complete_store([k0, k1], ctx, success=True)
    assert mgr.lookup(k0, ctx) == LookupResult.MISS
    prep_partial = mgr.prepare_store([k0, k1], ctx)
    assert prep_partial is not None
    assert prep_partial.keys_to_store == [k0, k1]
    mgr.complete_store([k0, k1], ctx, success=True)

    # Both ranks present -> HIT; k0 skipped on next prepare_store, k1 offered.
    store.objects[format_mooncake_block_key("mc_test", 1, k0)] = [(0, 64)]
    assert mgr.lookup(k0, ctx) == LookupResult.HIT
    prep2 = mgr.prepare_store([k0, k1], ctx)
    assert prep2 is not None
    assert prep2.keys_to_store == [k1]

    # Prefetch lookup scope batches multi-block lookups into ONE batch_is_exist RPC.
    mgr.complete_store([k1], ctx, success=True)
    store.exist_calls.clear()
    with mgr.prefetch_lookup_scope([k0, k1]):
        assert mgr.lookup(k0, ctx) == LookupResult.HIT
        assert mgr.lookup(k1, ctx) == LookupResult.MISS
    assert len(store.exist_calls) == 1
    assert len(store.exist_calls[0]) == 4  # 2 keys x 2 ranks

    # KV cache events emitted on complete_store.
    events = list(mgr.take_events())
    assert len(events) == 3
    assert events[0].keys == [k0, k1]
    assert events[0].removed is False

    # All candidate keys already present on all ranks -> empty PrepareStoreOutput
    # (non-None so OffloadingConnectorScheduler advances stored idx cleanly
    # without recording false kv_offload_allocation_failure_total).
    store.objects[format_mooncake_block_key("mc_test", 0, k1)] = [(0, 64)]
    store.objects[format_mooncake_block_key("mc_test", 1, k1)] = [(0, 64)]
    prepared_before = mgr.get_lookup_stats()["store_prepared_keys"]
    prep_existing = mgr.prepare_store([k0, k1], ctx)
    assert prep_existing is not None
    assert prep_existing.keys_to_store == []
    assert isinstance(prep_existing.store_spec, MooncakeLoadStoreSpec)
    assert prep_existing.store_spec.keys == []
    assert prep_existing.evicted_keys == []
    assert mgr.get_lookup_stats()["store_prepared_keys"] == prepared_before
    assert list(mgr.take_events()) == []

    # Degrades safely to MISS if master is temporarily unreachable.
    store.fail_exist = True
    assert mgr.lookup(k0, ctx) == LookupResult.MISS
    store.fail_exist = False

    mgr.reset_cache()
    assert store.objects == {}
    mgr.shutdown()
    assert store.closed


def test_worker_save_fence_async_put_get_wait_and_shutdown(monkeypatch):
    store = _FakeMooncakeStore()
    fake_tpu = _FakeMooncakeTpu()
    events_created: list[_FakeFenceEvent] = []
    enqueued: list[int] = []

    monkeypatch.setattr(
        mc_utils, "enqueue_pool_writes", lambda tensors: enqueued.append(len(tensors))
    )
    monkeypatch.setattr(
        mc_utils,
        "record_fence_event",
        lambda: (
            events_created.append(_FakeFenceEvent(retired=False)) or events_created[-1]
        ),
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: ev.query())
    monkeypatch.setattr(
        mc_utils, "synchronize_fence_event", lambda ev: ev.synchronize()
    )

    pool0 = torch.zeros(4, 64, dtype=torch.int8)
    pool1 = torch.zeros(4, 128, dtype=torch.int8)
    canonical = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(tensor=pool0, page_size_bytes=64),
            CanonicalKVCacheTensor(tensor=pool1, page_size_bytes=128),
        ],
        group_data_refs=[
            [
                CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=64),
                CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=128),
            ]
        ],
    )

    worker = MooncakeStoreOffloadingWorker(
        canonical,
        config=_sample_config(),
        key_prefix="mc_test",
        rank=0,
        store=store,
        provider=object(),
        mc_tpu_module=fake_tpu,
    )
    assert len(store.registered) == 2

    k0 = make_offload_key(b"blk0", 0)
    k1 = make_offload_key(b"blk1", 0)
    gpu_spec = GPULoadStoreSpec([1, 3], group_sizes=[2], block_indices=[0])
    mc_spec = MooncakeLoadStoreSpec([k0, k1])

    # Submit store while fence is NOT yet retired: PUT must NOT launch yet.
    assert worker.submit_store(10, gpu_spec, mc_spec) is True
    assert enqueued == [2]
    assert worker.get_finished() == []
    assert store.put_calls == []

    # Retire the fence event -> next poll dispatches PUT and completes.
    events_created[0].retired = True
    results = _wait_for_results(worker, expected=1)
    assert results[0].job_id == 10
    assert results[0].success is True
    assert results[0].transfer_size == 2 * (64 + 128)
    assert len(store.put_calls) == 1

    # Load back into blocks [0, 2] -> succeeds immediately without fencing.
    load_dst = GPULoadStoreSpec([0, 2], group_sizes=[2], block_indices=[0])
    assert worker.submit_load(11, mc_spec, load_dst) is True
    load_results = _wait_for_results(worker, expected=1)
    assert load_results[0].job_id == 11
    assert load_results[0].success is True
    assert len(store.get_calls) == 1

    # jobs_to_flush wait() synchronizes an unretired fence and drains the PUT.
    k2 = make_offload_key(b"blk2", 0)
    assert (
        worker.submit_store(
            12,
            GPULoadStoreSpec([2], group_sizes=[1], block_indices=[0]),
            MooncakeLoadStoreSpec([k2]),
        )
        is True
    )
    assert not events_created[-1].retired
    worker.wait({12})
    assert events_created[-1].synced is True
    drained = worker.get_finished()
    assert len(drained) == 1 and drained[0].job_id == 12 and drained[0].success

    # Concurrent writer OBJECT_ALREADY_EXISTS (-705) counts as store success.
    store.already_exists_put = True
    k_dup = make_offload_key(b"blk_dup", 0)
    assert (
        worker.submit_store(
            13,
            GPULoadStoreSpec([1], group_sizes=[1], block_indices=[0]),
            MooncakeLoadStoreSpec([k_dup]),
        )
        is True
    )
    events_created[-1].retired = True
    dup_res = _wait_for_results(worker, expected=1)
    assert dup_res[0].job_id == 13
    assert dup_res[0].success is True
    store.already_exists_put = False

    stats = worker.get_transfer_stats()
    assert stats["stores_ok"] == 3
    assert stats["stores_fail"] == 0
    assert stats["store_already_exists_keys"] == 1
    assert stats["loads_ok"] == 1
    assert stats["load_blocks"] == 2
    assert stats["load_bytes"] == 2 * (64 + 128)

    # Shutdown unregisters buffers from store and shards from mooncake.tpu.
    worker.shutdown()
    assert len(store.unregistered) == 2
    assert store.closed is True
    assert len(fake_tpu.unregistered) == 2


def test_connector_register_kv_caches_and_failed_load_reporting(monkeypatch):
    store = _FakeMooncakeStore()
    fake_tpu = _FakeMooncakeTpu()
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    pool0 = torch.zeros(4, 64, dtype=torch.int8)
    canonical_captured: list[CanonicalKVCaches] = []

    def _init_worker(canonical: CanonicalKVCaches) -> None:
        canonical_captured.append(canonical)
        fake_conn_worker.worker = MooncakeStoreOffloadingWorker(
            canonical,
            config=_sample_config(),
            key_prefix="mc_test",
            rank=0,
            store=store,
            provider=object(),
            mc_tpu_module=fake_tpu,
        )

    fake_conn_worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[object()],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=(0,),
        ),
        worker=None,
        _load_jobs={},
        _unsubmitted_store_jobs=[],
        _connector_worker_meta=OffloadingWorkerMetadata(),
        _init_worker=_init_worker,
        prepare_store_kv=lambda meta: None,
    )
    conn = object.__new__(TPUMooncakeOffloadingConnector)
    conn.connector_worker = fake_conn_worker  # type: ignore[assignment]
    conn.connector_scheduler = None

    conn.register_kv_caches({"layer.0": pool0, "layer.1": pool0.view(4, 2, 32)})
    assert len(canonical_captured) == 1
    assert len(canonical_captured[0].tensors) == 1
    assert canonical_captured[0].tensors[0].page_size_bytes == 64

    # Simulate a load that fails because the key was evicted from Mooncake Store.
    store.fail_get = True
    k_missing = make_offload_key(b"gone", 0)
    dst_spec = GPULoadStoreSpec([0], group_sizes=[1], block_indices=[0])
    src_spec = MooncakeLoadStoreSpec([k_missing])
    fake_conn_worker._load_jobs[42] = "req-fail"
    assert fake_conn_worker.worker.submit_load(42, src_spec, dst_spec) is True

    meta = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    conn.bind_connector_metadata(meta)

    deadline = time.monotonic() + 5.0
    transfer_res = None
    while time.monotonic() < deadline:
        res = conn.get_transfer_results(set())
        if res.finished_recving:
            transfer_res = res
            break
        time.sleep(0.01)

    assert transfer_res is not None
    assert transfer_res.finished_recving == {"req-fail"}
    assert transfer_res.failed_recving == {"req-fail"}
    assert fake_conn_worker._connector_worker_meta.completed_jobs == {42: 1}

    fake_conn_worker.worker.shutdown()


def test_hybrid_group_scoped_offload_and_wait_for_save_noop(monkeypatch):
    store = _FakeMooncakeStore()
    fake_tpu = _FakeMooncakeTpu()
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    p0 = torch.zeros(4, 64, dtype=torch.int8)
    p1 = torch.zeros(4, 64, dtype=torch.int8)
    p2 = torch.zeros(4, 64, dtype=torch.int8)
    kv_caches = {
        "attn.0": p0.view(4, 2, 32),
        "mamba.0": [p0.view(4, 64)],
        "mamba.1": [p1.view(4, 64)],
        "mamba.2": [p2.view(4, 64)],
    }

    canonical_captured: list[CanonicalKVCaches] = []
    prepare_calls: list[OffloadingConnectorMetadata] = []

    def _init_worker(canonical: CanonicalKVCaches) -> None:
        canonical_captured.append(canonical)
        fake_conn_worker.worker = MooncakeStoreOffloadingWorker(
            canonical,
            config=_sample_config(),
            key_prefix="mc_hybrid",
            rank=0,
            group_ids=(0, 1),
            store=store,
            provider=object(),
            mc_tpu_module=fake_tpu,
        )

    fake_conn_worker = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[
                SimpleNamespace(layer_names=["attn.0"]),
                SimpleNamespace(layer_names=["mamba.0", "mamba.1", "mamba.2"]),
            ],
            hisparse_host_num_blocks=None,
            prefix_cacheable_group_ids=(0, 1),
        ),
        worker=None,
        _load_jobs={},
        _unsubmitted_store_jobs=[],
        _connector_worker_meta=OffloadingWorkerMetadata(),
        _init_worker=_init_worker,
        prepare_store_kv=lambda meta: prepare_calls.append(meta),
    )
    conn = object.__new__(TPUMooncakeOffloadingConnector)
    conn.connector_worker = fake_conn_worker  # type: ignore[assignment]
    conn.connector_scheduler = None

    conn.register_kv_caches(kv_caches)
    assert len(canonical_captured) == 1
    assert [r.tensor_idx for r in canonical_captured[0].group_data_refs[0]] == [0]
    assert [r.tensor_idx for r in canonical_captured[0].group_data_refs[1]] == [0, 1, 2]

    # Submit a mixed-group store: FA key (group 0) uses 1 pool (64B),
    # Mamba key (group 1) uses all 3 pools (192B).
    worker = fake_conn_worker.worker
    assert worker is not None
    k_fa = make_offload_key(b"fa_blk", 0)
    k_mamba = make_offload_key(b"mamba_blk", 1)
    assert (
        worker.submit_store(
            77,
            GPULoadStoreSpec([1, 2], group_sizes=[1, 1], block_indices=[0, 0]),
            MooncakeLoadStoreSpec([k_fa, k_mamba]),
        )
        is True
    )
    results = _wait_for_results(worker, expected=1)
    assert results[0].job_id == 77
    assert results[0].success is True
    assert results[0].transfer_size == 64 + 192
    assert len(store.put_calls) == 1
    keys_sent, ptrs_sent, sizes_sent = store.put_calls[0]
    assert len(keys_sent) == 2
    assert sizes_sent == [[64], [64, 64, 64]]
    assert len(ptrs_sent[0]) == 1
    assert len(ptrs_sent[1]) == 3

    # wait_for_save() must not duplicate prepare_store_kv() on the same step.
    meta = OffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    conn.bind_connector_metadata(meta)
    conn.wait_for_save()
    assert prepare_calls == []
    conn.get_transfer_results(set())
    assert len(prepare_calls) == 1

    worker.shutdown()


def test_dp8_tp1_cross_dp_cache_sharing_and_host_ram_sizing(monkeypatch, caplog):
    from vllm_torchtpu.offload import mooncake_store as mc_store_mod

    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)
    # Mock 256 GiB host RAM to exercise the >85% aggregate DRAM warning cleanly.
    monkeypatch.setattr(mc_store_mod, "_detect_host_ram_bytes", lambda: 256 * 1024**3)

    def _make_dp_vllm_cfg(dp_rank: int):
        return SimpleNamespace(
            model_config=SimpleNamespace(model="glm-5.2-nvfp4", dtype="bfloat16"),
            cache_config=SimpleNamespace(cache_dtype="auto", block_size=128),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_size=8,
                data_parallel_size_local=8,
                data_parallel_rank=dp_rank,
                data_parallel_rank_local=dp_rank,
                nnodes_within_dp=1,
            ),
        )

    cfg_dp0 = _make_dp_vllm_cfg(0)
    cfg_dp3 = _make_dp_vllm_cfg(3)

    # All DP replicas share the exact same key prefix (independent of dp_rank).
    prefix_dp0 = build_mooncake_key_prefix(cfg_dp0, namespace="shared")
    prefix_dp3 = build_mooncake_key_prefix(cfg_dp3, namespace="shared")
    assert prefix_dp0 == prefix_dp3

    # host_segment_size divides cleanly across 8 local DP workers on 1 TPU host.
    parsed_host = parse_mooncake_offload_config(
        {
            "master_server_address": "10.0.0.1:50051",
            "metadata_server": "P2PHANDSHAKE",
            "host_segment_size": "128GB",
            "local_buffer_size": "512MB",
        },
        vllm_config=cfg_dp0,
    )
    assert parsed_host.global_segment_size == 16 * 1024**3

    # Reject specifying both global_segment_size and host_segment_size together.
    with pytest.raises(ValueError, match="Specify only one"):
        parse_mooncake_offload_config(
            {
                "master_server_address": "10.0.0.1:50051",
                "metadata_server": "P2PHANDSHAKE",
                "global_segment_size": "8GB",
                "host_segment_size": "64GB",
            },
            vllm_config=cfg_dp0,
        )

    # TPUMooncakeStoreOffloadingSpec must probe pp*pcp*tp=1 rank (r0) even if
    # config.parallel.world_size accidentally carried dp_size=8, and warn when
    # per-worker global_segment_size x 8 local DP ranks exceeds 85% of host RAM.
    shared_store = _FakeMooncakeStore()
    offload_cfg = SimpleNamespace(
        extra_config={
            "master_server_address": "10.0.0.1:50051",
            "metadata_server": "P2PHANDSHAKE",
            "global_segment_size": "32GB",
            "local_buffer_size": "1GB",
            "namespace": "shared",
        },
        cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=128),
        groups=(SimpleNamespace(group_id=0, tokens_per_block=128),),
        parallel=SimpleNamespace(
            world_size=8,  # intentionally mismatched to test guard!
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
        ),
        enable_kv_cache_events=False,
    )
    kv_cfg = SimpleNamespace(num_blocks=4, kv_cache_groups=[object()])
    with caplog.at_level("WARNING"):
        spec_dp0 = TPUMooncakeStoreOffloadingSpec(
            offload_cfg,  # type: ignore[arg-type]
            cfg_dp0,  # type: ignore[arg-type]
            kv_cfg,  # type: ignore[arg-type]
            manager_store=shared_store,
        )
        spec_dp3 = TPUMooncakeStoreOffloadingSpec(
            offload_cfg,  # type: ignore[arg-type]
            cfg_dp3,  # type: ignore[arg-type]
            kv_cfg,  # type: ignore[arg-type]
            manager_store=shared_store,
        )
    assert spec_dp0.num_workers == 1
    assert spec_dp3.num_workers == 1
    assert "exceeds 85% of host RAM" in caplog.text

    # DP rank 0 stores block k0 under r0; DP rank 3 scheduler probes ONLY r0
    # and hits DP rank 0's cached block immediately.
    pool_dp0 = torch.zeros(4, 64, dtype=torch.int8)
    pool_dp3 = torch.zeros(4, 64, dtype=torch.int8)
    canonical_dp0 = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=pool_dp0, page_size_bytes=64)],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=64)]],
    )
    canonical_dp3 = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=pool_dp3, page_size_bytes=64)],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=64)]],
    )
    worker_dp0 = MooncakeStoreOffloadingWorker(
        canonical_dp0,
        config=_sample_config(),
        key_prefix=prefix_dp0,
        rank=0,
        dp_rank=0,
        dp_size=8,
        group_ids=(0,),
        store=shared_store,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(),
    )
    worker_dp3 = MooncakeStoreOffloadingWorker(
        canonical_dp3,
        config=_sample_config(),
        key_prefix=prefix_dp3,
        rank=0,
        dp_rank=3,
        dp_size=8,
        group_ids=(0,),
        store=shared_store,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(),
    )
    mgr_dp3 = spec_dp3.get_manager()
    try:
        k0 = make_offload_key(b"shared_prefix_blk0", 0)
        assert (
            worker_dp0.submit_store(
                1,
                GPULoadStoreSpec([2], group_sizes=[1], block_indices=[0]),
                MooncakeLoadStoreSpec([k0]),
            )
            is True
        )
        store_res = _wait_for_results(worker_dp0, expected=1)
        assert store_res[0].success is True

        shared_store.exist_calls.clear()
        assert mgr_dp3.lookup(k0, ReqContext(req_id="dp3-req")) == LookupResult.HIT
        # Only 1 key probed (r0), NOT 8 ranks!
        assert shared_store.exist_calls == [
            [format_mooncake_block_key(prefix_dp3, 0, k0)]
        ]

        assert (
            worker_dp3.submit_load(
                2,
                MooncakeLoadStoreSpec([k0]),
                GPULoadStoreSpec([1], group_sizes=[1], block_indices=[0]),
            )
            is True
        )
        load_res = _wait_for_results(worker_dp3, expected=1)
        assert load_res[0].success is True
        stats_line = worker_dp3._format_stats_line(worker_dp3.get_transfer_stats())
        assert "[TPUMooncakeOffloadingConnector] rank=0 stats:" in stats_line
        assert stats_line.endswith(" dp=3")
    finally:
        worker_dp0.shutdown()
        worker_dp3.shutdown()


def test_dsv4_overlaid_and_mla_offload_scopes_prefix_cacheable_groups(monkeypatch):
    store = _FakeMooncakeStore()
    fake_tpu = _FakeMooncakeTpu()
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    num_blocks = 8
    # DSv4 6-group overlaid physical storages: groups 0, 1, 2 are prefix-cacheable;
    # groups 3, 4, 5 are RunLocalStateSpec (excluded from get_offloading_group_ids).
    csa_nope = torch.zeros((num_blocks, 4, 32), dtype=torch.int32)  # 512 B/blk
    csa_rope = torch.zeros((num_blocks, 1, 32), dtype=torch.int32)  # 128 B/blk
    idx_k = torch.zeros((num_blocks, 4, 4, 16), dtype=torch.uint8)  # 256 B/blk
    hca_kv = torch.zeros((num_blocks, 4, 4, 32), dtype=torch.uint8)  # 512 B/blk
    swa_overflow = torch.zeros((num_blocks, 4, 32), dtype=torch.int32)  # 512 B/blk

    kv_caches = {
        "layers.0.attn": (csa_nope, csa_rope),
        "layers.0.attn.indexer.k_cache": idx_k,
        "layers.1.attn": hca_kv,
        "layers.0.swa_cache": csa_nope,
        "layers.1.swa_cache": swa_overflow,
        "layers.2.swa_cache": csa_nope,
        "layers.0.attn.compressor.state_cache": (csa_nope, csa_rope),
        "layers.1.attn.compressor.state_cache": csa_nope,
        "layers.0.attn.indexer.compressor.state_cache": idx_k,
    }
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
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
            SimpleNamespace(layer_names=["layers.0.attn.compressor.state_cache"]),
            SimpleNamespace(layer_names=["layers.1.attn.compressor.state_cache"]),
            SimpleNamespace(
                layer_names=["layers.0.attn.indexer.compressor.state_cache"]
            ),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2),
    )

    canonical_captured: list[CanonicalKVCaches] = []

    def _init_worker(canonical: CanonicalKVCaches) -> None:
        canonical_captured.append(canonical)
        fake_conn_worker.worker = MooncakeStoreOffloadingWorker(
            canonical,
            config=_sample_config(),
            key_prefix="mc_dsv4",
            rank=0,
            group_ids=(0, 1, 2),
            store=store,
            provider=object(),
            mc_tpu_module=fake_tpu,
        )

    fake_conn_worker = SimpleNamespace(
        kv_cache_config=kv_cfg,
        worker=None,
        _init_worker=_init_worker,
    )
    conn = object.__new__(TPUMooncakeOffloadingConnector)
    conn.connector_worker = fake_conn_worker  # type: ignore[assignment]
    conn.connector_scheduler = None
    conn.register_kv_caches(kv_caches)

    assert len(canonical_captured) == 1
    assert len(canonical_captured[0].tensors) == 5
    # Only prefix-cacheable groups (0, 1, 2) are registered for offloading.
    assert [r.tensor_idx for r in canonical_captured[0].group_data_refs[0]] == [
        0,
        1,
        2,
        3,
    ]
    assert [r.tensor_idx for r in canonical_captured[0].group_data_refs[1]] == [0, 4]
    assert [r.tensor_idx for r in canonical_captured[0].group_data_refs[2]] == [0]

    worker = fake_conn_worker.worker
    assert worker is not None
    try:
        # Mixed-group store across overlaid groups 0 (blk 1), 1 (blk 3), 2 (blk 5).
        k_g0 = make_offload_key(b"dsv4_g0", 0)
        k_g1 = make_offload_key(b"dsv4_g1", 1)
        k_g2 = make_offload_key(b"dsv4_g2", 2)
        assert (
            worker.submit_store(
                101,
                GPULoadStoreSpec(
                    [1, 3, 5], group_sizes=[1, 1, 1], block_indices=[0, 0, 0]
                ),
                MooncakeLoadStoreSpec([k_g0, k_g1, k_g2]),
            )
            is True
        )
        res = _wait_for_results(worker, expected=1)
        assert res[0].success is True
        # Group 0: 512+128+256+512=1408 B; Group 1: 512+512=1024 B; Group 2: 512 B.
        assert res[0].transfer_size == 1408 + 1024 + 512
        _, ptrs_sent, sizes_sent = store.put_calls[0]
        assert sizes_sent == [[512, 128, 256, 512], [512, 512], [512]]
        # Group 0 (blk 1) and Group 1 (blk 3) alias pool 0 at disjoint block offsets.
        assert ptrs_sent[1][0] - ptrs_sent[0][0] == (3 - 1) * 512

        # Non-offloaded RunLocalStateSpec group (group 3) must fail loudly if offered.
        k_bad = make_offload_key(b"dsv4_state_g3", 3)
        assert (
            worker.submit_store(
                102,
                GPULoadStoreSpec([2], group_sizes=[1], block_indices=[0]),
                MooncakeLoadStoreSpec([k_bad]),
            )
            is True
        )
        bad_res = _wait_for_results(worker, expected=1)
        assert bad_res[0].success is False
    finally:
        worker.shutdown()


def test_dsv4_heterogeneous_block_size_scheduler_worker_key_prefix_match(monkeypatch):
    """Regression test for multi-group hybrid models (e.g. DeepSeek-V4) where
    EngineCore overwrites `vllm_config.cache_config.block_size` to
    `min(prefix_cacheable group block sizes)` (128) while worker subprocesses
    retain the pre-mutation value (1024).

    Scheduler (`MooncakeOffloadingManager`) and worker
    (`MooncakeStoreOffloadingWorker`) MUST derive identical `key_prefix` values
    from the shared `OffloadingConfig.groups` so lookups hit and `prepare_store`
    deduplicates already-stored blocks.
    """
    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    def _make_dsv4_vllm_cfg(*, dp_rank: int, cache_block_size: int):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                model="deepseek-ai/DeepSeek-V4-Flash-0731", dtype="bfloat16"
            ),
            cache_config=SimpleNamespace(
                cache_dtype="fp8_e4m3",
                block_size=cache_block_size,
                mamba_cache_mode="none",
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_size=8,
                data_parallel_size_local=8,
                data_parallel_rank=dp_rank,
                data_parallel_rank_local=dp_rank,
                nnodes_within_dp=1,
            ),
        )

    # Exact DSv4 divergence observed in EngineCore._initialize_kv_caches:
    # workers keep block_size=1024 (from TpuPlatform), while EngineCore mutates
    # cache_config.block_size = min(128, 128, 1024) = 128.
    worker_vllm_cfg = _make_dsv4_vllm_cfg(dp_rank=0, cache_block_size=1024)
    scheduler_vllm_cfg = _make_dsv4_vllm_cfg(dp_rank=3, cache_block_size=128)

    dsv4_offload_cfg = SimpleNamespace(
        extra_config={
            "master_server_address": "10.0.0.1:50051",
            "metadata_server": "P2PHANDSHAKE",
            "host_segment_size": "16GB",
            "local_buffer_size": "512MB",
            "namespace": "dsv4",
        },
        cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=128),
        groups=(
            SimpleNamespace(group_id=0, tokens_per_block=128),
            SimpleNamespace(group_id=1, tokens_per_block=128),
            SimpleNamespace(group_id=2, tokens_per_block=1024),
        ),
        parallel=SimpleNamespace(
            world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
        ),
        enable_kv_cache_events=False,
    )
    kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=128, prefix_cacheable=True)
            ),
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=128, prefix_cacheable=True)
            ),
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=1024, prefix_cacheable=True)
            ),
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=16, prefix_cacheable=False)
            ),
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=32, prefix_cacheable=False)
            ),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2),
    )

    shared_store = _FakeMooncakeStore()
    worker_spec = TPUMooncakeStoreOffloadingSpec(
        dsv4_offload_cfg,  # type: ignore[arg-type]
        worker_vllm_cfg,  # type: ignore[arg-type]
        kv_cfg,  # type: ignore[arg-type]
        store_factory=lambda: shared_store,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(),
    )
    scheduler_spec = TPUMooncakeStoreOffloadingSpec(
        dsv4_offload_cfg,  # type: ignore[arg-type]
        scheduler_vllm_cfg,  # type: ignore[arg-type]
        kv_cfg,  # type: ignore[arg-type]
        manager_store=shared_store,
    )
    assert worker_spec.key_prefix == scheduler_spec.key_prefix

    # Different per-group block sizes with identical min(128) must stay isolated.
    alt_offload_cfg = SimpleNamespace(
        **{
            **dsv4_offload_cfg.__dict__,
            "groups": (
                SimpleNamespace(group_id=0, tokens_per_block=128),
                SimpleNamespace(group_id=1, tokens_per_block=128),
                SimpleNamespace(group_id=2, tokens_per_block=2048),
            ),
        }
    )
    assert (
        build_mooncake_key_prefix(
            scheduler_vllm_cfg,
            offloading_config=alt_offload_cfg,  # type: ignore[arg-type]
            namespace="dsv4",
        )
        != scheduler_spec.key_prefix
    )

    # Single-group models must remain compatible with standalone calls and
    # invariant to single-group cache_config.block_size drift too.
    single_offload_cfg = SimpleNamespace(
        groups=(SimpleNamespace(group_id=0, tokens_per_block=1152),)
    )
    single_worker_cfg = _make_dsv4_vllm_cfg(dp_rank=0, cache_block_size=1024)
    single_sched_cfg = _make_dsv4_vllm_cfg(dp_rank=0, cache_block_size=1152)
    assert build_mooncake_key_prefix(
        single_worker_cfg,
        offloading_config=single_offload_cfg,  # type: ignore[arg-type]
    ) == build_mooncake_key_prefix(
        single_sched_cfg,
        offloading_config=single_offload_cfg,  # type: ignore[arg-type]
    )
    assert build_mooncake_key_prefix(
        single_sched_cfg,
        offloading_config=single_offload_cfg,  # type: ignore[arg-type]
    ) == build_mooncake_key_prefix(single_sched_cfg)

    # Passing kv_cache_config without offloading_config derives the exact same
    # multi-group DSv4 prefix across scheduler/worker block_size divergence.
    assert (
        build_mooncake_key_prefix(
            worker_vllm_cfg,
            kv_cache_config=kv_cfg,  # type: ignore[arg-type]
            namespace="dsv4",
        )
        == build_mooncake_key_prefix(
            scheduler_vllm_cfg,
            kv_cache_config=kv_cfg,  # type: ignore[arg-type]
            namespace="dsv4",
        )
        == scheduler_spec.key_prefix
    )

    # Single-group DCP=8 logical block_size=2048 (phys=256) matches standalone call.
    dcp8_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="nvidia/GLM-5.2-NVFP4", dtype="bfloat16"),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=256),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=8,
        ),
    )
    dcp8_offload_cfg = SimpleNamespace(
        groups=(SimpleNamespace(group_id=0, tokens_per_block=2048),)
    )
    assert build_mooncake_key_prefix(
        dcp8_cfg,
        offloading_config=dcp8_offload_cfg,  # type: ignore[arg-type]
    ) == build_mooncake_key_prefix(dcp8_cfg)

    # End-to-end DP0 worker store -> DP3 scheduler lookup + prepare_store dedup -> load.
    pools = [torch.zeros(8, 128, dtype=torch.int8) for _ in range(3)]
    canonical = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=p, page_size_bytes=128) for p in pools],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=128)],
            [CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=128)],
            [CanonicalKVCacheRef(tensor_idx=2, page_size_bytes=128)],
        ],
    )
    worker = worker_spec.get_worker(canonical)
    manager = scheduler_spec.get_manager()
    try:
        k_g0 = make_offload_key(b"dsv4_swa0_blk23", 0)
        k_g1 = make_offload_key(b"dsv4_swa1_blk23", 1)
        k_g2 = make_offload_key(b"dsv4_mla_blk0", 2)
        all_keys = [k_g0, k_g1, k_g2]
        ctx = ReqContext(req_id="dsv4-repeat")

        # Before store: all 3 groups miss.
        for key in all_keys:
            assert manager.lookup(key, ctx) == LookupResult.MISS

        # Worker (with cache_config.block_size=1024) stores all 3 groups.
        assert (
            worker.submit_store(
                1,
                GPULoadStoreSpec(
                    [1, 2, 3], group_sizes=[1, 1, 1], block_indices=[0, 0, 0]
                ),
                MooncakeLoadStoreSpec(all_keys),
            )
            is True
        )
        res = _wait_for_results(worker, expected=1)
        assert res[0].success is True

        # Scheduler on another DP rank (with cache_config.block_size=128) MUST
        # hit every group and skip re-storing already-present keys.
        with manager.prefetch_lookup_scope(all_keys):
            for key in all_keys:
                assert manager.lookup(key, ctx) == LookupResult.HIT

        dedup_store = manager.prepare_store(all_keys, ctx)
        assert dedup_store is not None
        assert dedup_store.keys_to_store == []

        # Load into fresh blocks succeeds.
        load_spec = manager.prepare_load(all_keys, ctx)
        assert (
            worker.submit_load(
                2,
                load_spec,
                GPULoadStoreSpec(
                    [4, 5, 6], group_sizes=[1, 1, 1], block_indices=[0, 0, 0]
                ),
            )
            is True
        )
        load_res = _wait_for_results(worker, expected=1)
        assert load_res[0].success is True
        assert load_res[0].transfer_size == 3 * 128
    finally:
        worker.shutdown()
        manager.shutdown()


def test_dsv4_worker_cache_dtype_mutation_and_uniform_spec_key_prefix_match(
    monkeypatch, caplog
):
    """Regression test for DeepSeek-V4 where `DeepseekV4Attention.__init__`
    mutates `vllm_config.cache_config.cache_dtype` (`fp8_e4m3` -> `fp8_ds_mla`)
    in worker subprocesses only, while EngineCore keeps `fp8_e4m3`, mutates
    `cache_config.block_size` (`1024` -> `16`), and unwraps every
    `UniformTypeKVCacheSpecs` to its first leaf spec.

    Both sides MUST compute identical `key_prefix` and `key_fingerprint_src`
    from the shared `kv_cache_config.kv_cache_groups` specs and log
    `fingerprint_src=` at initialization.
    """
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        KVQuantMode,
        MambaSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
        UniformTypeKVCacheSpecs,
    )

    monkeypatch.setattr(mc_utils, "enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(
        mc_utils, "record_fence_event", lambda: _FakeFenceEvent(retired=True)
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: True)

    def _make_dsv4_vllm_cfg(*, dp_rank: int, cache_dtype: str, block_size: int):
        return SimpleNamespace(
            model_config=SimpleNamespace(model="/models/model", dtype="torch.bfloat16"),
            cache_config=SimpleNamespace(
                cache_dtype=cache_dtype,
                block_size=block_size,
                mamba_cache_mode="none",
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                data_parallel_size=8,
                data_parallel_size_local=8,
                data_parallel_rank=dp_rank,
                data_parallel_rank_local=dp_rank,
                nnodes_within_dp=1,
            ),
        )

    swa_spec = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        sliding_window=128,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    mla_spec = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=4,
        cache_dtype_str="fp8_ds_mla",
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        model_version="deepseek_v4",
    )
    indexer_spec = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    comp_spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        sliding_window=8,
    )

    # Worker holds UniformTypeKVCacheSpecs; EngineCore holds unwrapped first leaf
    # specs produced by `generate_scheduler_kv_cache_config`.
    worker_kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["layers.0.swa", "layers.1.swa"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=128,
                    kv_cache_specs={"layers.0.swa": swa_spec, "layers.1.swa": swa_spec},
                ),
            ),
            KVCacheGroupSpec(
                layer_names=["layers.2.swa"],
                kv_cache_spec=swa_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["layers.0.mla", "layers.0.indexer"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=1024,
                    kv_cache_specs={
                        "layers.0.mla": mla_spec,
                        "layers.0.indexer": indexer_spec,
                    },
                ),
            ),
            KVCacheGroupSpec(
                layer_names=["layers.0.comp"],
                kv_cache_spec=comp_spec,
            ),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2, 3),
    )
    scheduler_kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["layers.0.swa", "layers.1.swa"],
                kv_cache_spec=swa_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["layers.2.swa"],
                kv_cache_spec=swa_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["layers.0.mla", "layers.0.indexer"],
                kv_cache_spec=mla_spec,
            ),
            KVCacheGroupSpec(
                layer_names=["layers.0.comp"],
                kv_cache_spec=comp_spec,
            ),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2, 3),
    )

    dsv4_offload_cfg = SimpleNamespace(
        extra_config={
            "master_server_address": "10.0.0.1:50051",
            "metadata_server": "P2PHANDSHAKE",
            "host_segment_size": "16GB",
            "local_buffer_size": "512MB",
            "namespace": "",
        },
        cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=16),
        groups=(
            SimpleNamespace(group_id=0, tokens_per_block=128),
            SimpleNamespace(group_id=1, tokens_per_block=128),
            SimpleNamespace(group_id=2, tokens_per_block=1024),
            SimpleNamespace(group_id=3, tokens_per_block=16),
        ),
        parallel=SimpleNamespace(
            world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
        ),
        enable_kv_cache_events=False,
    )

    # Exact w2s2_dsv4_mc_v2 divergence: worker mutates cache_dtype='fp8_ds_mla'
    # and keeps block_size=1024; EngineCore keeps cache_dtype='fp8_e4m3' and
    # mutates block_size=16.
    worker_vllm_cfg = _make_dsv4_vllm_cfg(
        dp_rank=0, cache_dtype="fp8_ds_mla", block_size=1024
    )
    scheduler_vllm_cfg = _make_dsv4_vllm_cfg(
        dp_rank=4, cache_dtype="fp8_e4m3", block_size=16
    )

    shared_store = _FakeMooncakeStore()
    worker_spec = TPUMooncakeStoreOffloadingSpec(
        dsv4_offload_cfg,  # type: ignore[arg-type]
        worker_vllm_cfg,  # type: ignore[arg-type]
        worker_kv_cfg,  # type: ignore[arg-type]
        store_factory=lambda: shared_store,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(),
    )
    scheduler_spec = TPUMooncakeStoreOffloadingSpec(
        dsv4_offload_cfg,  # type: ignore[arg-type]
        scheduler_vllm_cfg,  # type: ignore[arg-type]
        scheduler_kv_cfg,  # type: ignore[arg-type]
        manager_store=shared_store,
    )

    assert worker_spec.key_prefix == scheduler_spec.key_prefix
    assert worker_spec.key_fingerprint_src == scheduler_spec.key_fingerprint_src
    assert (
        "|kv=0:fp8_ds_mla/torch.uint8,1:fp8_ds_mla/torch.uint8,"
        "2:fp8_ds_mla/torch.uint8/fp8_per_tensor,3:torch.bfloat16|"
        in worker_spec.key_fingerprint_src
    )
    assert "|bs=0:128,1:128,2:1024,3:16|" in worker_spec.key_fingerprint_src

    # Incompatible spec dtypes or quantization modes stay isolated even when
    # cache_config.cache_dtype is identical.
    bf16_kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["attn.0"],
                kv_cache_spec=FullAttentionSpec(
                    block_size=128, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
                ),
            )
        ],
        prefix_cacheable_group_ids=(0,),
    )
    fp8_kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["attn.0"],
                kv_cache_spec=FullAttentionSpec(
                    block_size=128,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.float8_e4m3fn,
                    kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
                ),
            )
        ],
        prefix_cacheable_group_ids=(0,),
    )
    mamba_kv_cfg = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["mamba.0"],
                kv_cache_spec=MambaSpec(
                    shapes=((3, 32), (2, 16, 16)),
                    dtypes=(torch.bfloat16, torch.float32),
                    block_size=128,
                ),
            )
        ],
        prefix_cacheable_group_ids=(0,),
    )
    p_bf16 = build_mooncake_key_prefix(
        scheduler_vllm_cfg,
        kv_cache_config=bf16_kv_cfg,  # type: ignore[arg-type]
    )
    p_fp8 = build_mooncake_key_prefix(
        scheduler_vllm_cfg,
        kv_cache_config=fp8_kv_cfg,  # type: ignore[arg-type]
    )
    p_mamba = build_mooncake_key_prefix(
        scheduler_vllm_cfg,
        kv_cache_config=mamba_kv_cfg,  # type: ignore[arg-type]
    )
    assert len({p_bf16, p_fp8, p_mamba}) == 3

    # Verify both manager and worker log fingerprint_src and share keys end-to-end.
    pools = [torch.zeros(8, 128, dtype=torch.int8) for _ in range(4)]
    canonical = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=p, page_size_bytes=128) for p in pools],
        group_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=128)] for i in range(4)
        ],
    )
    caplog.clear()
    with caplog.at_level("INFO"):
        worker = worker_spec.get_worker(canonical)
        manager = scheduler_spec.get_manager()
    try:
        assert (
            f"MooncakeStoreOffloadingWorker initialized: rank=0 dp=0/8 "
            f"key_prefix={worker_spec.key_prefix} pools=4 groups=[0, 1, 2, 3] "
            f"fingerprint_src={worker_spec.key_fingerprint_src}" in caplog.text
        )
        assert (
            f"MooncakeOffloadingManager initialized: "
            f"key_prefix={scheduler_spec.key_prefix} num_workers=1 "
            f"master=10.0.0.1:50051 "
            f"fingerprint_src={scheduler_spec.key_fingerprint_src}" in caplog.text
        )

        keys = [make_offload_key(f"dsv4_g{i}".encode(), i) for i in range(4)]
        ctx = ReqContext(req_id="dsv4-fp8-ds-mla")
        assert (
            worker.submit_store(
                1,
                GPULoadStoreSpec(
                    [1, 2, 3, 4],
                    group_sizes=[1, 1, 1, 1],
                    block_indices=[0, 0, 0, 0],
                ),
                MooncakeLoadStoreSpec(keys),
            )
            is True
        )
        assert _wait_for_results(worker, expected=1)[0].success is True

        with manager.prefetch_lookup_scope(keys):
            for key in keys:
                assert manager.lookup(key, ctx) == LookupResult.HIT

        dedup = manager.prepare_store(keys, ctx)
        assert dedup is not None
        assert dedup.keys_to_store == []

        load_spec = manager.prepare_load(keys, ctx)
        assert (
            worker.submit_load(
                2,
                load_spec,
                GPULoadStoreSpec(
                    [4, 5, 6, 7],
                    group_sizes=[1, 1, 1, 1],
                    block_indices=[0, 0, 0, 0],
                ),
            )
            is True
        )
        load_res = _wait_for_results(worker, expected=1)
        assert load_res[0].success is True
        assert load_res[0].transfer_size == 4 * 128
    finally:
        worker.shutdown()
        manager.shutdown()
