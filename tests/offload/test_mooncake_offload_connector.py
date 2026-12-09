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
"""Unit tests for TPUMooncakeOffloadingConnector, manager, and worker."""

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
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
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
from vllm_torchtpu.offload import mooncake_store as mc_store_mod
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
            out.append([_FakeShard(self._next_addr, t.numel() * t.element_size())])
            self._next_addr += 0x1000_0000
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
        self.retired = self.synced = True


class _FakeMooncakeStore:
    def __init__(self):
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []
        self.objects: dict[str, list[tuple[int, int]]] = {}
        self.put_calls: list[tuple] = []
        self.get_calls: list[tuple] = []
        self.exist_calls: list[list[str]] = []
        self.fail_put = self.already_exists_put = False
        self.fail_get = self.fail_exist = self.closed = False

    def setup(self, *args) -> int:
        del args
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

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes) -> list[int]:
        self.put_calls.append((list(keys), list(ptrs), list(sizes)))
        if self.fail_put:
            return [-1] * len(keys)
        for k, p, s in zip(keys, ptrs, sizes):
            self.objects[k] = list(zip(p, s))
        return [-705 if self.already_exists_put else 0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes) -> list[int]:
        self.get_calls.append((list(keys), list(ptrs), list(sizes)))
        if self.fail_get:
            return [-1] * len(keys)
        return [sum(s) if k in self.objects else -1 for k, s in zip(keys, sizes)]

    def remove_all(self) -> int:
        self.objects.clear()
        return 0

    def close(self) -> None:
        self.closed = True


def _mc_cfg() -> MooncakeOffloadConfig:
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


def _vllm_cfg(
    *,
    model="llama-3",
    dtype="bfloat16",
    cache_dtype="auto",
    bs=64,
    tp=1,
    dcp=1,
    cpi=1,
    dp=1,
    dp_rank=0,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(model=model, dtype=dtype),
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype, block_size=bs, mamba_cache_mode="none"
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=cpi,
            data_parallel_size=dp,
            data_parallel_size_local=dp,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank,
            nnodes_within_dp=1,
        ),
    )


def _offload_cfg(group_bs: tuple[int, ...], *, extra=None, world_size=1):
    default_extra = {
        "master_server_address": "10.0.0.1:50051",
        "metadata_server": "P2PHANDSHAKE",
        "host_segment_size": "16GB",
        "local_buffer_size": "512MB",
        "namespace": "dsv4",
    }
    return SimpleNamespace(
        extra_config=extra or default_extra,
        cache=SimpleNamespace(blocks_per_chunk=1, tokens_per_hash=min(group_bs)),
        groups=tuple(
            SimpleNamespace(group_id=i, tokens_per_block=b)
            for i, b in enumerate(group_bs)
        ),
        parallel=SimpleNamespace(
            world_size=world_size, tp_size=1, pp_size=1, pcp_size=1, dcp_size=1
        ),
        enable_kv_cache_events=False,
    )


def _patch_fences(monkeypatch, *, retired: bool = True):
    events: list[_FakeFenceEvent] = []
    enqueued: list[int] = []
    monkeypatch.setattr(
        mc_utils, "enqueue_pool_writes", lambda ts: enqueued.append(len(ts))
    )
    monkeypatch.setattr(
        mc_utils,
        "record_fence_event",
        lambda: (events.append(_FakeFenceEvent(retired)) or events[-1]),
    )
    monkeypatch.setattr(mc_utils, "event_is_retired", lambda ev: ev.query())
    monkeypatch.setattr(
        mc_utils, "synchronize_fence_event", lambda ev: ev.synchronize()
    )
    return events, enqueued


def _canonical(pools: list[torch.Tensor], page_sizes: list[int]) -> CanonicalKVCaches:
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(p, s) for p, s in zip(pools, page_sizes)],
        group_data_refs=[[CanonicalKVCacheRef(i, s)] for i, s in enumerate(page_sizes)],
    )


def _make_offload_connector(kv_cfg, store, fake_tpu, group_ids, key_prefix):
    captured: list[CanonicalKVCaches] = []
    prepare_calls: list[OffloadingConnectorMetadata] = []

    def _init_worker(canonical: CanonicalKVCaches) -> None:
        captured.append(canonical)
        cw.worker = MooncakeStoreOffloadingWorker(
            canonical,
            config=_mc_cfg(),
            key_prefix=key_prefix,
            rank=0,
            group_ids=group_ids,
            store=store,
            provider=object(),
            mc_tpu_module=fake_tpu,
        )

    cw = SimpleNamespace(
        kv_cache_config=kv_cfg,
        worker=None,
        _load_jobs={},
        _unsubmitted_store_jobs=[],
        _connector_worker_meta=OffloadingWorkerMetadata(),
        _init_worker=_init_worker,
        prepare_store_kv=prepare_calls.append,
    )
    conn = object.__new__(TPUMooncakeOffloadingConnector)
    conn.connector_worker = cw  # type: ignore[assignment]
    conn.connector_scheduler = None
    return conn, cw, captured, prepare_calls


def _wait_results(worker: MooncakeStoreOffloadingWorker, expected: int):
    deadline = time.monotonic() + 5.0
    out = []
    while len(out) < expected and time.monotonic() < deadline:
        out.extend(worker.get_finished())
        if len(out) < expected:
            time.sleep(0.01)
    assert len(out) == expected
    return out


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

    dp0, dp3 = _vllm_cfg(dp=8, dp_rank=0), _vllm_cfg(dp=8, dp_rank=3)
    host_cfg = parse_mooncake_offload_config(
        {"host_segment_size": "128GB", "local_buffer_size": "512MB"}, vllm_config=dp0
    )
    assert host_cfg.global_segment_size == 16 * 1024**3
    with pytest.raises(ValueError, match="Specify only one"):
        parse_mooncake_offload_config(
            {"global_segment_size": "8GB", "host_segment_size": "64GB"},
            vllm_config=dp0,
        )

    p_a = build_mooncake_key_prefix(dp0, namespace="a")
    assert p_a == build_mooncake_key_prefix(dp3, namespace="a")
    assert p_a != build_mooncake_key_prefix(dp0, namespace="b")

    il4 = _vllm_cfg(model="GLM-5.2", cache_dtype="fp8", bs=256, tp=8, dcp=8, cpi=4)
    il8 = _vllm_cfg(model="GLM-5.2", cache_dtype="fp8", bs=256, tp=8, dcp=8, cpi=8)
    assert build_mooncake_key_prefix(il4) != build_mooncake_key_prefix(il8)


def test_manager_lookup_requires_all_ranks_and_dedups_stores():
    store = _FakeMooncakeStore()
    mgr = MooncakeOffloadingManager(
        config=_mc_cfg(),
        key_prefix="mc_test",
        num_workers=2,
        enable_kv_cache_events=True,
        store=store,
    )
    ctx = ReqContext(req_id="req-1")
    k0, k1 = make_offload_key(b"blk0", 0), make_offload_key(b"blk1", 0)

    assert mgr.lookup(k0, ctx) == LookupResult.MISS
    prep = mgr.prepare_store([k0, k1], ctx)
    assert prep is not None and prep.keys_to_store == [k0, k1]
    assert mgr.lookup(k0, ctx) == LookupResult.HIT_PENDING

    # In-flight duplicates return empty PrepareStoreOutput (non-None).
    dup = mgr.prepare_store([k0, k1], ctx)
    assert dup is not None and dup.keys_to_store == []
    assert isinstance(dup.store_spec, MooncakeLoadStoreSpec)
    assert dup.store_spec.keys == []

    # Rank 0 only -> MISS and re-offered on prepare_store.
    store.objects[format_mooncake_block_key("mc_test", 0, k0)] = [(0, 64)]
    mgr.complete_store([k0, k1], ctx, success=True)
    assert mgr.lookup(k0, ctx) == LookupResult.MISS
    p_part = mgr.prepare_store([k0, k1], ctx)
    assert p_part is not None and p_part.keys_to_store == [k0, k1]
    mgr.complete_store([k0, k1], ctx, success=True)

    # Both ranks present -> HIT; prepare_store skips k0 and offers only k1.
    store.objects[format_mooncake_block_key("mc_test", 1, k0)] = [(0, 64)]
    assert mgr.lookup(k0, ctx) == LookupResult.HIT
    p2 = mgr.prepare_store([k0, k1], ctx)
    assert p2 is not None and p2.keys_to_store == [k1]
    mgr.complete_store([k1], ctx, success=True)

    store.exist_calls.clear()
    with mgr.prefetch_lookup_scope([k0, k1]):
        assert mgr.lookup(k0, ctx) == LookupResult.HIT
        assert mgr.lookup(k1, ctx) == LookupResult.MISS
    assert len(store.exist_calls) == 1 and len(store.exist_calls[0]) == 4

    events = list(mgr.take_events())
    assert len(events) == 3 and events[0].keys == [k0, k1] and not events[0].removed

    # All candidates already present -> empty PrepareStoreOutput, no stat bump/event.
    for r in (0, 1):
        store.objects[format_mooncake_block_key("mc_test", r, k1)] = [(0, 64)]
    before = mgr.get_lookup_stats()["store_prepared_keys"]
    existing = mgr.prepare_store([k0, k1], ctx)
    assert existing is not None and existing.keys_to_store == []
    assert mgr.get_lookup_stats()["store_prepared_keys"] == before
    assert list(mgr.take_events()) == []

    store.fail_exist = True
    assert mgr.lookup(k0, ctx) == LookupResult.MISS
    store.fail_exist = False
    mgr.reset_cache()
    assert store.objects == {}
    mgr.shutdown()
    assert store.closed


def test_worker_save_fence_async_put_get_wait_and_shutdown(monkeypatch):
    store, fake_tpu = _FakeMooncakeStore(), _FakeMooncakeTpu()
    events, enqueued = _patch_fences(monkeypatch, retired=False)
    p0 = torch.zeros(4, 64, dtype=torch.int8)
    p1 = torch.zeros(4, 128, dtype=torch.int8)
    canonical = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(p0, 64), CanonicalKVCacheTensor(p1, 128)],
        group_data_refs=[[CanonicalKVCacheRef(0, 64), CanonicalKVCacheRef(1, 128)]],
    )
    w = MooncakeStoreOffloadingWorker(
        canonical,
        config=_mc_cfg(),
        key_prefix="mc_test",
        rank=0,
        store=store,
        provider=object(),
        mc_tpu_module=fake_tpu,
    )
    assert len(store.registered) == 2

    k0, k1 = make_offload_key(b"blk0", 0), make_offload_key(b"blk1", 0)
    mc_spec = MooncakeLoadStoreSpec([k0, k1])
    assert w.submit_store(10, GPULoadStoreSpec([1, 3], [2], [0]), mc_spec)
    assert enqueued == [2] and w.get_finished() == [] and store.put_calls == []
    events[0].retired = True
    res = _wait_results(w, 1)[0]
    assert res.job_id == 10 and res.success and res.transfer_size == 384

    assert w.submit_load(11, mc_spec, GPULoadStoreSpec([0, 2], [2], [0]))
    lres = _wait_results(w, 1)[0]
    assert lres.job_id == 11 and lres.success and len(store.get_calls) == 1

    assert w.submit_store(
        12,
        GPULoadStoreSpec([2], [1], [0]),
        MooncakeLoadStoreSpec([make_offload_key(b"b2", 0)]),
    )
    w.wait({12})
    assert events[-1].synced
    drained = w.get_finished()
    assert len(drained) == 1 and drained[0].job_id == 12 and drained[0].success

    store.already_exists_put = True
    assert w.submit_store(
        13,
        GPULoadStoreSpec([1], [1], [0]),
        MooncakeLoadStoreSpec([make_offload_key(b"dup", 0)]),
    )
    events[-1].retired = True
    assert _wait_results(w, 1)[0].success
    store.already_exists_put = False

    st = w.get_transfer_stats()
    assert (st["stores_ok"], st["stores_fail"], st["loads_ok"]) == (3, 0, 1)
    assert st["store_already_exists_keys"] == 1
    assert st["load_blocks"] == 2 and st["load_bytes"] == 384

    w.shutdown()
    assert len(store.unregistered) == 2 and store.closed
    assert len(fake_tpu.unregistered) == 2


def test_connector_register_failed_load_and_hybrid_wait_noop(monkeypatch):
    store, fake_tpu = _FakeMooncakeStore(), _FakeMooncakeTpu()
    _patch_fences(monkeypatch, retired=True)
    p0, p1, p2 = (torch.zeros(4, 64, dtype=torch.int8) for _ in range(3))
    kv_cfg = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[
            SimpleNamespace(layer_names=["attn.0"]),
            SimpleNamespace(layer_names=["mamba.0", "mamba.1", "mamba.2"]),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1),
    )
    conn, cw, cap, prep_calls = _make_offload_connector(
        kv_cfg, store, fake_tpu, (0, 1), "mc_hyb"
    )
    conn.register_kv_caches(
        {
            "attn.0": p0.view(4, 2, 32),
            "mamba.0": [p0.view(4, 64)],
            "mamba.1": [p1.view(4, 64)],
            "mamba.2": [p2.view(4, 64)],
        }
    )
    assert [[r.tensor_idx for r in g] for g in cap[0].group_data_refs] == [
        [0],
        [0, 1, 2],
    ]

    w = cw.worker
    assert w is not None
    try:
        keys = [make_offload_key(b"fa", 0), make_offload_key(b"mb", 1)]
        assert w.submit_store(
            77, GPULoadStoreSpec([1, 2], [1, 1], [0, 0]), MooncakeLoadStoreSpec(keys)
        )
        assert _wait_results(w, 1)[0].transfer_size == 256
        assert store.put_calls[0][2] == [[64], [64, 64, 64]]

        store.fail_get = True
        cw._load_jobs[42] = "req-fail"
        assert w.submit_load(
            42,
            MooncakeLoadStoreSpec([make_offload_key(b"gone", 0)]),
            GPULoadStoreSpec([0], [1], [0]),
        )
        conn.bind_connector_metadata(OffloadingConnectorMetadata({}, {}))
        conn.wait_for_save()
        assert prep_calls == []

        deadline = time.monotonic() + 5.0
        res = None
        while time.monotonic() < deadline:
            r = conn.get_transfer_results(set())
            if r.finished_recving:
                res = r
                break
            time.sleep(0.01)
        assert res is not None
        assert res.finished_recving == res.failed_recving == {"req-fail"}
        assert cw._connector_worker_meta.completed_jobs == {42: 1}
        assert len(prep_calls) >= 1
    finally:
        w.shutdown()


def test_dp8_tp1_cross_dp_sharing_and_host_ram_warning(monkeypatch, caplog):
    _patch_fences(monkeypatch, retired=True)
    monkeypatch.setattr(mc_store_mod, "_detect_host_ram_bytes", lambda: 256 * 1024**3)
    cfg0 = _vllm_cfg(model="glm-5.2", bs=128, dp=8, dp_rank=0)
    cfg3 = _vllm_cfg(model="glm-5.2", bs=128, dp=8, dp_rank=3)
    store = _FakeMooncakeStore()
    ocfg = _offload_cfg(
        (128,),
        extra={
            "master_server_address": "10.0.0.1:50051",
            "metadata_server": "P2PHANDSHAKE",
            "global_segment_size": "32GB",
            "local_buffer_size": "1GB",
            "namespace": "shared",
        },
        world_size=8,
    )
    kv_cfg = SimpleNamespace(
        num_blocks=4, kv_cache_groups=[SimpleNamespace(kv_cache_spec=None)]
    )
    with caplog.at_level("WARNING"):
        s0 = TPUMooncakeStoreOffloadingSpec(
            ocfg,
            cfg0,
            kv_cfg,
            manager_store=store,  # type: ignore[arg-type]
        )
        s3 = TPUMooncakeStoreOffloadingSpec(
            ocfg,
            cfg3,
            kv_cfg,
            manager_store=store,  # type: ignore[arg-type]
        )
    assert s0.num_workers == s3.num_workers == 1
    assert "exceeds 85% of host RAM" in caplog.text

    def _mk_w(prefix, dp_rank):
        return MooncakeStoreOffloadingWorker(
            _canonical([torch.zeros(4, 64, dtype=torch.int8)], [64]),
            config=_mc_cfg(),
            key_prefix=prefix,
            rank=0,
            dp_rank=dp_rank,
            dp_size=8,
            group_ids=(0,),
            store=store,
            provider=object(),
            mc_tpu_module=_FakeMooncakeTpu(),
        )

    w0, w3, mgr3 = _mk_w(s0.key_prefix, 0), _mk_w(s3.key_prefix, 3), s3.get_manager()
    try:
        k0 = make_offload_key(b"shared_blk0", 0)
        assert w0.submit_store(
            1, GPULoadStoreSpec([2], [1], [0]), MooncakeLoadStoreSpec([k0])
        )
        assert _wait_results(w0, 1)[0].success
        store.exist_calls.clear()
        assert mgr3.lookup(k0, ReqContext(req_id="dp3")) == LookupResult.HIT
        assert store.exist_calls == [[format_mooncake_block_key(s3.key_prefix, 0, k0)]]
        assert w3.submit_load(
            2, MooncakeLoadStoreSpec([k0]), GPULoadStoreSpec([1], [1], [0])
        )
        assert _wait_results(w3, 1)[0].success
        line = w3._format_stats_line(w3.get_transfer_stats())
        assert "[TPUMooncakeOffloadingConnector] rank=0 stats:" in line
        assert line.endswith(" dp=3")
    finally:
        w0.shutdown()
        w3.shutdown()


def test_dsv4_overlaid_scopes_prefix_cacheable_groups(monkeypatch):
    store, fake_tpu = _FakeMooncakeStore(), _FakeMooncakeTpu()
    _patch_fences(monkeypatch, retired=True)
    nb = 8
    nope = torch.zeros((nb, 4, 32), dtype=torch.int32)  # 512 B
    rope = torch.zeros((nb, 1, 32), dtype=torch.int32)  # 128 B
    idx = torch.zeros((nb, 4, 4, 16), dtype=torch.uint8)  # 256 B
    hca = torch.zeros((nb, 4, 4, 32), dtype=torch.uint8)  # 512 B
    ovf = torch.zeros((nb, 4, 32), dtype=torch.int32)  # 512 B
    kv_cfg = SimpleNamespace(
        num_blocks=nb,
        kv_cache_groups=[
            SimpleNamespace(layer_names=["l0.attn", "l0.idx", "l1.attn"]),
            SimpleNamespace(layer_names=["l0.swa", "l1.swa"]),
            SimpleNamespace(layer_names=["l2.swa"]),
            SimpleNamespace(layer_names=["l0.attn.compressor.state_cache"]),
            SimpleNamespace(layer_names=["l1.attn.compressor.state_cache"]),
            SimpleNamespace(layer_names=["l0.idx.compressor.state_cache"]),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2),
    )
    conn, cw, cap, _ = _make_offload_connector(
        kv_cfg, store, fake_tpu, (0, 1, 2), "mc_dsv4"
    )
    conn.register_kv_caches(
        {
            "l0.attn": (nope, rope),
            "l0.idx": idx,
            "l1.attn": hca,
            "l0.swa": nope,
            "l1.swa": ovf,
            "l2.swa": nope,
            "l0.attn.compressor.state_cache": (nope, rope),
            "l1.attn.compressor.state_cache": nope,
            "l0.idx.compressor.state_cache": idx,
        }
    )
    assert len(cap[0].tensors) == 5
    assert [[r.tensor_idx for r in g] for g in cap[0].group_data_refs] == [
        [0, 1, 2, 3],
        [0, 4],
        [0],
    ]
    w = cw.worker
    assert w is not None
    try:
        keys = [make_offload_key(f"g{i}".encode(), i) for i in range(3)]
        assert w.submit_store(
            101,
            GPULoadStoreSpec([1, 3, 5], [1, 1, 1], [0, 0, 0]),
            MooncakeLoadStoreSpec(keys),
        )
        res = _wait_results(w, 1)[0]
        assert res.success and res.transfer_size == 1408 + 1024 + 512
        _, ptrs, sizes = store.put_calls[0]
        assert sizes == [[512, 128, 256, 512], [512, 512], [512]]
        assert ptrs[1][0] - ptrs[0][0] == 2 * 512

        assert w.submit_store(
            102,
            GPULoadStoreSpec([2], [1], [0]),
            MooncakeLoadStoreSpec([make_offload_key(b"bad", 3)]),
        )
        assert _wait_results(w, 1)[0].success is False
    finally:
        w.shutdown()


def test_key_prefix_parity_across_block_size_and_worker_dtype_mutations(
    monkeypatch, caplog
):
    """Worker `cache_dtype` and EngineCore `block_size` mutations must yield
    identical `key_prefix` and `fingerprint_src` from shared KV specs."""
    _patch_fences(monkeypatch, retired=True)
    swa = SlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        sliding_window=128,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    mla = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=4,
        cache_dtype_str="fp8_ds_mla",
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        model_version="deepseek_v4",
    )
    idx_s = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    comp = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        sliding_window=8,
    )

    w_kv = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["l0.swa", "l1.swa"],
                UniformTypeKVCacheSpecs(128, {"l0.swa": swa, "l1.swa": swa}),
            ),
            KVCacheGroupSpec(["l2.swa"], swa),
            KVCacheGroupSpec(
                ["l0.mla", "l0.idx"],
                UniformTypeKVCacheSpecs(1024, {"l0.mla": mla, "l0.idx": idx_s}),
            ),
            KVCacheGroupSpec(["l0.comp"], comp),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2, 3),
    )
    s_kv = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroupSpec(["l0.swa", "l1.swa"], swa),
            KVCacheGroupSpec(["l2.swa"], swa),
            KVCacheGroupSpec(["l0.mla", "l0.idx"], mla),
            KVCacheGroupSpec(["l0.comp"], comp),
        ],
        hisparse_host_num_blocks=None,
        prefix_cacheable_group_ids=(0, 1, 2, 3),
    )

    ocfg = _offload_cfg((128, 128, 1024, 16))
    w_vcfg = _vllm_cfg(
        model="/m/dsv4", dtype="torch.bfloat16", cache_dtype="fp8_ds_mla", bs=1024, dp=8
    )
    s_vcfg = _vllm_cfg(
        model="/m/dsv4",
        dtype="torch.bfloat16",
        cache_dtype="fp8_e4m3",
        bs=16,
        dp=8,
        dp_rank=4,
    )

    store = _FakeMooncakeStore()
    w_spec = TPUMooncakeStoreOffloadingSpec(
        ocfg,  # type: ignore[arg-type]
        w_vcfg,  # type: ignore[arg-type]
        w_kv,  # type: ignore[arg-type]
        store_factory=lambda: store,
        provider=object(),
        mc_tpu_module=_FakeMooncakeTpu(),
    )
    s_spec = TPUMooncakeStoreOffloadingSpec(
        ocfg,
        s_vcfg,
        s_kv,
        manager_store=store,  # type: ignore[arg-type]
    )
    assert w_spec.key_prefix == s_spec.key_prefix
    assert w_spec.key_fingerprint_src == s_spec.key_fingerprint_src
    assert (
        "|kv=0:fp8_ds_mla/torch.uint8,1:fp8_ds_mla/torch.uint8,"
        "2:fp8_ds_mla/torch.uint8/fp8_per_tensor,3:torch.bfloat16|"
        in w_spec.key_fingerprint_src
    )
    assert "|bs=0:128,1:128,2:1024,3:16|" in w_spec.key_fingerprint_src

    assert (
        build_mooncake_key_prefix(w_vcfg, kv_cache_config=w_kv, namespace="dsv4")  # type: ignore[arg-type]
        == build_mooncake_key_prefix(s_vcfg, kv_cache_config=s_kv, namespace="dsv4")  # type: ignore[arg-type]
        == s_spec.key_prefix
    )
    assert (
        build_mooncake_key_prefix(
            s_vcfg,
            offloading_config=_offload_cfg((128, 128, 2048, 16)),  # type: ignore[arg-type]
            kv_cache_config=s_kv,  # type: ignore[arg-type]
            namespace="dsv4",
        )
        != s_spec.key_prefix
    )
    dcp8 = _vllm_cfg(model="GLM-5.2", cache_dtype="fp8", bs=256, tp=8, dcp=8, cpi=8)
    assert build_mooncake_key_prefix(
        dcp8,
        offloading_config=_offload_cfg((2048,)),  # type: ignore[arg-type]
    ) == build_mooncake_key_prefix(dcp8)

    variants = [
        FullAttentionSpec(
            block_size=128, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
        ),
        FullAttentionSpec(
            block_size=128,
            num_kv_heads=2,
            head_size=64,
            dtype=torch.float8_e4m3fn,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        ),
        MambaSpec(
            shapes=((3, 32), (2, 16, 16)),
            dtypes=(torch.bfloat16, torch.float32),
            block_size=128,
        ),
    ]
    prefixes = {
        build_mooncake_key_prefix(
            s_vcfg,
            kv_cache_config=SimpleNamespace(  # type: ignore[arg-type]
                num_blocks=8,
                kv_cache_groups=[KVCacheGroupSpec(["l0"], sp)],
                prefix_cacheable_group_ids=(0,),
            ),
        )
        for sp in variants
    }
    assert len(prefixes) == 3

    pools = [torch.zeros(8, 128, dtype=torch.int8) for _ in range(4)]
    caplog.clear()
    with caplog.at_level("INFO"):
        worker = w_spec.get_worker(_canonical(pools, [128] * 4))
        manager = s_spec.get_manager()
    try:
        assert f"fingerprint_src={w_spec.key_fingerprint_src}" in caplog.text
        assert (
            f"MooncakeOffloadingManager initialized: key_prefix={s_spec.key_prefix} "
            f"num_workers=1 master=10.0.0.1:50051 "
            f"fingerprint_src={s_spec.key_fingerprint_src}" in caplog.text
        )
        keys = [make_offload_key(f"g{i}".encode(), i) for i in range(4)]
        ctx = ReqContext(req_id="dsv4-e2e")
        assert worker.submit_store(
            1,
            GPULoadStoreSpec([1, 2, 3, 4], [1, 1, 1, 1], [0, 0, 0, 0]),
            MooncakeLoadStoreSpec(keys),
        )
        assert _wait_results(worker, 1)[0].success
        with manager.prefetch_lookup_scope(keys):
            assert all(manager.lookup(k, ctx) == LookupResult.HIT for k in keys)
        dedup = manager.prepare_store(keys, ctx)
        assert dedup is not None and dedup.keys_to_store == []
        assert worker.submit_load(
            2,
            manager.prepare_load(keys, ctx),
            GPULoadStoreSpec([4, 5, 6, 7], [1, 1, 1, 1], [0, 0, 0, 0]),
        )
        lres = _wait_results(worker, 1)[0]
        assert lres.success and lres.transfer_size == 512
    finally:
        worker.shutdown()
        manager.shutdown()
