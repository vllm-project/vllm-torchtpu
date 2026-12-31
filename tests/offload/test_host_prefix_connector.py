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
"""TPUHostPrefixConnector on a real vLLM scheduler, with a simulated worker.

The KV cache configuration has DeepSeek-V4.1's group kinds at a smaller scale:
two sliding-window MLA groups (4-token pages, 8-token window), one group of
compressed main-KV layers wrapped in `UniformTypeKVCacheSpecs` (16-token
pages), and one compressor-state ring group (`CircularBufferSpec`, not prefix
cacheable). The simulated worker keeps one "content" value per device block
and per host block. A forward writes into every block it computes the value
that names the block's group and the exact token prefix it covers; stores and
loads copy values between device and host blocks. A test then checks that a
request served from a host hit finds, in every block of its block table that
the hit covers, the value a fresh computation would have written.
"""

import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.offload.host_prefix_connector import (
    HostStorage,
    TPUHostPrefixScheduler,
    coalesce_runs,
    dsv41_block_spans,
    num_host_blocks,
    resolve_block_outer_storages,
)

MODEL = "facebook/opt-125m"
BLOCK = 16  # main-KV page and scheduler block, in tokens
SWA_BLOCK = 4
WINDOW = 8
PAGE_BYTES = 4096
NUM_GPU_BLOCKS = 96
HOST_BLOCKS = 400


def _kv_cache_config(num_blocks: int = NUM_GPU_BLOCKS) -> KVCacheConfig:
    swa = SlidingWindowMLASpec(
        block_size=SWA_BLOCK,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        sliding_window=WINDOW,
    )
    main = UniformTypeKVCacheSpecs(
        block_size=BLOCK,
        kv_cache_specs={
            "l0.attn": MLAAttentionSpec(
                block_size=BLOCK, num_kv_heads=1, head_size=512, dtype=torch.uint8
            ),
            "l0.attn.indexer.k_cache": MLAAttentionSpec(
                block_size=BLOCK, num_kv_heads=1, head_size=132, dtype=torch.uint8
            ),
        },
    )
    ring = CircularBufferSpec(
        block_size=8, num_kv_heads=1, head_size=512, head_size_v=0, dtype=torch.float32
    )
    groups = [
        KVCacheGroupSpec(["l0.swa_cache"], swa),
        KVCacheGroupSpec(["l1.swa_cache"], swa),
        KVCacheGroupSpec(["l0.attn", "l0.attn.indexer.k_cache"], main),
        KVCacheGroupSpec(["l0.attn.compressor.state_cache"], ring),
    ]
    layers = [name for g in groups for name in g.layer_names]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=PAGE_BYTES * num_blocks,
                layers=layers,
                layer_stride=PAGE_BYTES * num_blocks,
                block_stride=PAGE_BYTES,
            )
        ],
        kv_cache_groups=groups,
    )


def _vllm_config(
    cpu_bytes: int, lazy: bool = False, host_block_bytes: int = 0
) -> VllmConfig:
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=False,
        ),
        model_config=ModelConfig(
            model=MODEL, dtype="float16", seed=42, max_model_len=2048
        ),
        cache_config=CacheConfig(
            block_size=BLOCK,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="TPUHostPrefixConnector",
            kv_connector_module_path="vllm_torchtpu.offload.host_prefix_connector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": cpu_bytes,
                "lazy_offload": lazy,
                "host_block_bytes": host_block_bytes,
            },
        ),
    )
    config.cache_config.num_gpu_blocks = NUM_GPU_BLOCKS
    return config


class _Harness:
    """A real scheduler and a worker that moves block content values."""

    def __init__(
        self,
        lazy: bool = False,
        host_block_bytes: int = 0,
        num_blocks: int = NUM_GPU_BLOCKS,
    ):
        # The engine core hands the scheduler the worker configuration with
        # every `UniformTypeKVCacheSpecs` replaced by one of its leaves.
        kv_cache_config = generate_scheduler_kv_cache_config(
            [_kv_cache_config(num_blocks)]
        )
        cpu_bytes = HOST_BLOCKS * PAGE_BYTES
        config = _vllm_config(cpu_bytes, lazy, host_block_bytes)
        config.cache_config.num_gpu_blocks = num_blocks
        register_all_kvcache_specs(config)
        # The engine core of a served instance runs with these patches; one of
        # them wraps vLLM's coordinator factory, which the host pool also uses.
        from vllm_torchtpu import patch_registry

        patch_registry.apply("engine_core")
        # In a served engine core the host-pool manager module is imported
        # after the patches, so its name binds the wrapped factory.
        from vllm.v1.core import kv_cache_coordinator
        from vllm.v1.simple_kv_offload import manager as simple_manager

        simple_manager.get_kv_cache_coordinator = (
            kv_cache_coordinator.get_kv_cache_coordinator
        )
        self.kv_cache_config = kv_cache_config
        self.scheduler = Scheduler(
            vllm_config=config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(config),
            block_size=BLOCK,
            hash_block_size=SWA_BLOCK,
        )
        init_none_hash(sha256)
        self.hasher = get_request_block_hasher(SWA_BLOCK, sha256)
        self.device: dict[int, object] = {}
        self.host: dict[int, object] = {}
        self.loads: list[tuple[list[int], list[int]]] = []
        self.stores: list[tuple[list[int], list[int]]] = []
        self.group_block_sizes = [
            g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups
        ]

    def request(self, rid: str, prompt: list[int], max_tokens: int = 1) -> Request:
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        params.update_from_generation_config({}, 2)
        req = Request(rid, prompt, params, None, block_hasher=self.hasher)
        self.scheduler.add_request(req)
        return req

    def _write_computed(self, so) -> None:
        manager = self.scheduler.kv_cache_manager
        for rid, n in so.num_scheduled_tokens.items():
            req = self.scheduler.requests[rid]
            end = req.num_computed_tokens  # advanced at schedule time
            start = end - n
            ids = manager.get_block_ids(rid)
            for g, size in enumerate(self.group_block_sizes):
                for i in range(start // size, (end - 1) // size + 1):
                    if i >= len(ids[g]) or ids[g][i] == 0:
                        continue
                    upto = min((i + 1) * size, end)
                    self.device[ids[g][i]] = (g, tuple(req.all_token_ids[:upto]))

    def step(self) -> None:
        so = self.scheduler.schedule()
        meta = so.kv_connector_metadata
        if isinstance(meta, MultiKVConnectorMetadata):
            meta = meta.metadata[0]
        finished_recving: set[str] = set()
        worker_meta = None
        if meta is not None:
            # Loads land before the forward that follows them.
            if meta.load_event >= 0:
                for cpu, gpu in zip(meta.load_cpu_blocks, meta.load_gpu_blocks):
                    self.device[gpu] = self.host.get(cpu)
                self.loads.append((list(meta.load_gpu_blocks), list(meta.load_cpu_blocks)))
                finished_recving.update(meta.load_event_to_reqs.get(meta.load_event, ()))
        self._write_computed(so)
        if meta is not None and meta.store_event >= 0:
            # The worker issues a store only after a fence that covers this
            # step's forward: the scheduler may name a block that this step
            # has just been allocated and is about to fill.
            for gpu, cpu in zip(meta.store_gpu_blocks, meta.store_cpu_blocks):
                self.host[cpu] = self.device.get(gpu)
            self.stores.append(
                (list(meta.store_gpu_blocks), list(meta.store_cpu_blocks))
            )
            worker_meta = SimpleCPUOffloadWorkerMetadata(
                completed_store_events={meta.store_event: 1}
            )
        req_ids = list(so.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            req = self.scheduler.requests[rid]
            sampled.append([] if req.num_computed_tokens < req.num_tokens else [7])
        out = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
        )
        out.kv_connector_output = KVConnectorOutput(
            finished_recving=finished_recving or None,
            kv_connector_worker_meta=worker_meta,
        )
        self.scheduler.update_from_output(so, out)

    def run_until_finished(self, *reqs: Request, limit: int = 200) -> None:
        for _ in range(limit):
            if all(r.is_finished() for r in reqs):
                # Flush the stores the finish queued.
                for _ in range(3):
                    self.step()
                return
            self.step()
        raise AssertionError("requests did not finish")


@pytest.fixture
def harness():
    return _Harness()


def test_full_attention_probe_accepts_a_wrapped_group():
    from vllm_torchtpu.offload.host_prefix_connector import _FullAttentionOrUniform

    groups = _kv_cache_config().kv_cache_groups
    assert [isinstance(g.kv_cache_spec, _FullAttentionOrUniform) for g in groups] == [
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize(
    "host_block_bytes, num_cpu_blocks",
    [
        (0, HOST_BLOCKS),
        (PAGE_BYTES, HOST_BLOCKS),
        (1000, HOST_BLOCKS * PAGE_BYTES // 1000),
    ],
)
def test_scheduler_finds_the_full_attention_group(host_block_bytes, num_cpu_blocks):
    harness = _Harness(host_block_bytes=host_block_bytes)
    manager = harness.scheduler.connector.scheduler_manager
    assert isinstance(manager, TPUHostPrefixScheduler)
    assert manager.fa_gidx == 2
    assert list(manager.prefix_cacheable_group_ids) == [0, 1, 2]
    assert manager.num_cpu_blocks == num_cpu_blocks
    assert manager.cpu_block_pool.num_gpu_blocks == num_cpu_blocks


def test_host_hit_restores_every_covered_block(harness):
    prompt_a = list(range(1000, 1200))  # 200 tokens
    req_a = harness.request("a", prompt_a)
    harness.run_until_finished(req_a)
    assert harness.stores, "nothing was stored"
    stored_groups = {
        harness.host[c][0] for _, cpus in harness.stores for c in cpus if c in harness.host
    }
    assert stored_groups == {0, 1, 2}  # never the ring group 3

    # Evict the device prefix cache only; the host tier keeps its blocks.
    assert harness.scheduler.kv_cache_manager.reset_prefix_cache()

    prompt_b = prompt_a + list(range(5000, 5050))
    req_b = harness.request("b", prompt_b)
    harness.step()
    # The hit ends on the replay boundary of A: (200 - 1) // 16 * 16 = 192.
    assert req_b.status in (RequestStatus.WAITING_FOR_REMOTE_KVS, RequestStatus.RUNNING)
    for _ in range(5):
        if req_b.num_computed_tokens >= 192:
            break
        harness.step()
    assert harness.loads, "no host load was issued"
    assert req_b.num_computed_tokens >= 192
    ids = harness.scheduler.kv_cache_manager.get_block_ids("b")
    checked = 0
    for g in (0, 1, 2):
        size = harness.group_block_sizes[g]
        for i in range(192 // size):
            if i >= len(ids[g]) or ids[g][i] == 0:
                continue
            want = (g, tuple(prompt_b[: (i + 1) * size]))
            assert harness.device[ids[g][i]] == want, (g, i)
            checked += 1
    # 12 main-KV blocks plus the window tail (2 blocks) of each SWA group.
    assert checked >= 12 + 2 + 2
    harness.run_until_finished(req_b)


@pytest.mark.parametrize("walk_steps, window_scale, num_blocks, churn", [(1, 1, NUM_GPU_BLOCKS, 6), (8, 4, 600, 12)])
def test_lazy_tier_keeps_a_prefix_the_device_evicted(
    monkeypatch, walk_steps, window_scale, num_blocks, churn
):
    # Lazy (exclusive) mode stores a block only when it is next in line for
    # eviction. Every group draws from the one device pool, so the store
    # window must cover all groups' evictions, not only the cacheable ones.
    # A walk spread over 8 steps, as prefill runs it, needs a window several times
    # the ~230 blocks those steps evict, and a host pool that keeps them all.
    monkeypatch.setitem(globals(), "HOST_BLOCKS", 4000)
    monkeypatch.setenv("VLLM_TPU_HOST_KV_WINDOW_SCALE", str(window_scale))
    monkeypatch.setenv("VLLM_TPU_HOST_KV_WALK_STEPS", str(walk_steps))
    harness = _Harness(lazy=True, num_blocks=num_blocks)
    prompt_a = list(range(1000, 1200))
    harness.run_until_finished(harness.request("a", prompt_a))
    for i in range(churn):  # x 200 distinct tokens: well past the device pool
        harness.run_until_finished(
            harness.request(f"churn{i}", list(range(10_000 * (i + 1), 10_000 * (i + 1) + 200)))
        )
    assert not harness.loads
    req_b = harness.request("b", prompt_a + list(range(5000, 5050)))
    for _ in range(6):  # the load lands before B computes anything itself
        harness.step()
        if req_b.num_computed_tokens >= 192:
            break
    assert harness.loads, "the evicted prefix was not in the host tier"
    assert req_b.num_computed_tokens >= 192  # A's replay boundary, as above
    harness.run_until_finished(req_b)


def test_without_a_host_hit_nothing_is_loaded(harness):
    req = harness.request("c", list(range(3000, 3100)))
    harness.run_until_finished(req)
    assert not harness.loads


@pytest.mark.parametrize(
    "num_blocks, device_bytes, cpu_bytes, host_block_bytes, want",
    [
        (8636, 4_563_124_224, 40 * 2**30, 0, 81_284),
        # DeepSeek-V4.1 P: 300 GiB per host over 8 engines, 524,288-byte word
        # pool stride; packed group-6 span 422,400 + 2,560 scale bytes.
        (29_716, 29_716 * 524_288, 300 * 2**30 // 8, 0, 76_800),
        (29_716, 29_716 * 524_288, 300 * 2**30 // 8, 424_960, 94_750),
    ],
)
def test_num_host_blocks(num_blocks, device_bytes, cpu_bytes, host_block_bytes, want):
    config = _kv_cache_config(num_blocks=num_blocks)
    config.kv_cache_tensors[0].size = device_bytes
    assert num_host_blocks(config, cpu_bytes, host_block_bytes) == want


def test_coalesce_runs():
    assert coalesce_runs([4, 5, 6, 9], [10, 11, 12, 20]) == ([4, 9], [10, 20], [3, 1])
    assert coalesce_runs([4, 5], [10, 12]) == ([4, 5], [10, 12], [1, 1])
    assert coalesce_runs([], []) == ([], [], [])


def test_block_outer_storage_geometry():
    word = torch.zeros((8 * 1024, 128), dtype=torch.int32)
    scale = torch.zeros((8 * 1024,), dtype=torch.float32)
    spans = {0: (512 * 1024, 1024, 4096), 1: (4096, 8, 40)}
    whole = resolve_block_outer_storages([word, scale], spans, 8)
    assert [
        (s.unit_bytes, s.units_per_block, s.offset_units, s.host_units_per_block)
        for s in whole
    ] == [(512, 1024, 0, 1024), (4, 1024, 0, 1024)]
    packed = resolve_block_outer_storages([word, scale], spans, 8, 3072 + 32)
    assert [(s.offset_units, s.host_units_per_block) for s in packed] == [
        (2, 6),
        (2, 8),
    ]
    # A buffer without cacheable pages takes no part in a packed tier.
    (only,) = resolve_block_outer_storages(
        [word, scale], {0: spans[0], 1: (4096, 0, 0)}, 8, 3072
    )
    assert only.tensor is word
    with pytest.raises(ValueError, match="span of a block is 3104"):
        resolve_block_outer_storages([word, scale], spans, 8, 3072)
    with pytest.raises(ValueError, match="units"):
        resolve_block_outer_storages([word], {0: (512 * 1024, 100, 612)}, 8, 512)
    with pytest.raises(ValueError, match="units"):
        resolve_block_outer_storages([word], {0: (1000, 0, 1000)}, 8)
    with pytest.raises(ValueError, match="exceed"):
        resolve_block_outer_storages([word], {0: (512 * 1024, 0, 0)}, 9)


class _FakeFuture:
    def __init__(self, done):
        self.done = done

    def is_ready(self):
        return self.done

    def wait(self):
        assert self.done


class _FakeManager:
    """Records d2h/h2d calls; futures complete at once or when the test says so."""

    def __init__(self, landed=False):
        self.landed = landed
        self.calls = []
        self.futures = []

    def _call(self, kind, *args):
        self.calls.append((kind, *args))
        future = _FakeFuture(self.landed)
        self.futures.append(future)
        return future

    def d2h(self, src, dst, sizes):
        return self._call("d2h", src, dst, sizes)

    def h2d(self, src, dst, sizes):
        return self._call("h2d", src, dst, sizes)


class _FakeEvent:
    def __init__(self, retired):
        self.retired = retired

    def query(self):
        return self.retired[0]

    def synchronize(self):
        self.retired[0] = True


def _worker(monkeypatch, retired, storages=None, managers=None):
    from vllm_torchtpu.offload import host_prefix_connector as hp
    from vllm_torchtpu.offload import raiden_connector as rc

    monkeypatch.setattr(rc, "_enqueue_pool_writes", lambda tensors: None)
    monkeypatch.setattr(rc, "_record_fence_event", lambda: _FakeEvent(retired))
    worker = hp.TPUHostPrefixWorker.__new__(hp.TPUHostPrefixWorker)
    worker._storages = storages or [
        HostStorage(torch.zeros(8 * 1024, 128, dtype=torch.int32), 512, 1024, 0, 1024),
        HostStorage(torch.zeros(8 * 1024), 4, 1024, 0, 1024),
    ]
    worker._managers = managers or [_FakeManager(), _FakeManager()]
    worker._metadata = None
    worker._pending = []
    worker._copier = ThreadPoolExecutor(1)
    worker._completed_store_events = {}
    worker._finished_load_events = []
    worker._load_event_to_reqs = {}
    worker._stats = hp._Stats()
    worker._digests = {}
    worker._checksum_index = {}
    return worker


def _until(condition):
    """Polls for the copy thread."""
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_worker_fences_stores_and_reports_completions(monkeypatch):
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    retired = [False]
    worker = _worker(monkeypatch, retired)
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            store_event=3, store_gpu_blocks=[4, 5, 7], store_cpu_blocks=[10, 11, 20]
        )
    )
    worker.wait_for_save()
    # The fence has not retired: no DMA yet.
    assert all(not m.calls for m in worker._managers)
    retired[0] = True
    worker.get_finished(set())
    word, scale = worker._managers
    _until(lambda: scale.calls)
    # Runs are coalesced and scaled to leading-dimension units.
    assert word.calls == [("d2h", [4096, 7168], [10240, 20480], [2048, 1024])]
    assert scale.calls == [("d2h", [4096, 7168], [10240, 20480], [2048, 1024])]
    assert worker.build_connector_worker_meta() is None
    for m in worker._managers:
        for f in m.futures:
            f.done = True
    _until(lambda: worker.get_finished(set()) and not worker._pending)
    meta = worker.build_connector_worker_meta()
    assert meta.completed_store_events == {3: 1}


def test_worker_loads_and_reports_the_request(monkeypatch):
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    retired = [True]
    worker = _worker(monkeypatch, retired)
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_gpu_blocks=[2],
            load_cpu_blocks=[9],
            load_event_to_reqs={0: ["r1"]},
        )
    )
    worker.start_load_kv()
    _until(lambda: worker._managers[1].calls)
    assert worker._managers[0].calls == [("h2d", [9216], [2048], [1024])]
    assert worker.get_finished(set()) == (None, None)
    for m in worker._managers:
        for f in m.futures:
            f.done = True
    _until(lambda: worker.get_finished(set()) == (None, {"r1"}))


def test_a_long_load_keeps_two_slices_queued(monkeypatch):
    """An input copy queues behind two slices, never behind the whole load."""
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    from vllm_torchtpu.offload import host_prefix_connector as hp

    monkeypatch.setattr(hp, "_SLICE_BLOCKS", 2)
    worker = _worker(monkeypatch, [True])
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_gpu_blocks=[1, 2, 3, 4, 5, 6, 7],
            load_cpu_blocks=[1, 2, 3, 4, 5, 6, 7],
            load_event_to_reqs={0: ["r1"]},
        )
    )
    worker.start_load_kv()
    word, scale = worker._managers
    for landed in range(4):
        queued = min(landed + 2, 4)
        _until(lambda n=queued: len(scale.calls) == n)
        assert worker.get_finished(set()) == (None, None)
        # No further slice while two are queued, and no step has to run for the next.
        time.sleep(0.01)
        assert len(word.calls) == len(scale.calls) == queued
        word.futures[landed].done = scale.futures[landed].done = True
    _until(lambda: worker.get_finished(set()) == (None, {"r1"}))
    assert [c[1] for c in word.calls] == [[1024], [3072], [5120], [7168]]


def test_worker_drains_on_preemption(monkeypatch):
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    retired = [False]
    managers = [_FakeManager(landed=True), _FakeManager(landed=True)]
    worker = _worker(monkeypatch, retired, managers=managers)
    meta = SimpleCPUOffloadMetadata(
        store_event=1, store_gpu_blocks=[1], store_cpu_blocks=[1], need_flush=True
    )
    worker.bind_connector_metadata(meta)
    worker.handle_preemptions(meta)
    assert not worker._pending
    assert worker.build_connector_worker_meta().completed_store_events == {1: 1}


# A DeepSeek-V4.1-like block: a non-cacheable SWA group (0) fills the whole
# word-pool stride; the cacheable main group (1) is two FP8 CSA pages with
# FP32 scale companions and a halfplane indexer page, starting 2 pages in.
SPAN_PAGE = 32768
SPAN_STRIDE = 6 * SPAN_PAGE
SPAN_BLOCKS = 4


def _span_fixture():
    word = torch.zeros((SPAN_BLOCKS * SPAN_STRIDE // 512, 128), dtype=torch.int32)
    scale = torch.zeros((word.shape[0],), dtype=torch.float32)
    swa = "model.layers.0.swa_cache"
    attn = ["model.layers.4.attn", "model.layers.5.attn"]
    idx = "model.layers.4.attn.indexer.k_cache"
    layouts = {
        swa: ((SPAN_BLOCKS, 6 * 32, 512), torch.bfloat16, SPAN_STRIDE, 0),
        attn[0]: ((SPAN_BLOCKS, 64, 512), torch.uint8, SPAN_STRIDE, 2 * SPAN_PAGE),
        attn[1]: ((SPAN_BLOCKS, 64, 512), torch.uint8, SPAN_STRIDE, 3 * SPAN_PAGE),
        idx: ((SPAN_BLOCKS, 128, 256), torch.uint8, SPAN_STRIDE, 4 * SPAN_PAGE),
    }
    materialized = types.SimpleNamespace(
        native_cache_layouts=layouts,
        native_raw_cache=dict.fromkeys(layouts, word),
        rope_pools={},
        scale_pools=dict.fromkeys(attn, scale),
        csa2_layers=frozenset(attn),
        swa_word_layers=frozenset(),
    )
    spec = types.SimpleNamespace(block_size=256, tokens_per_state=1)
    groups = [
        types.SimpleNamespace(layer_names=[swa], kv_cache_spec=spec),
        types.SimpleNamespace(layer_names=[*attn, idx], kv_cache_spec=spec),
    ]
    config = types.SimpleNamespace(
        kv_cache_groups=groups, num_blocks=SPAN_BLOCKS, prefix_cacheable_group_ids=(1,)
    )
    named = {name: torch.empty(0) for name in layouts}
    return named, config, [word, scale], materialized


def test_dsv41_span_is_the_cacheable_groups_pages():
    named, config, raw, materialized = _span_fixture()
    spans = dsv41_block_spans(
        named_kv_caches=named,
        kv_cache_config=config,
        raw_tensors=raw,
        materialized=materialized,
    )
    # Word pool: pages 2..4 (indexer: 128 records in 64 owner rows = 1 page).
    # Scale: one FP32 per 512-byte row of the two CSA pages.
    assert spans == {
        0: (SPAN_STRIDE, 2 * SPAN_PAGE, 5 * SPAN_PAGE),
        1: (SPAN_STRIDE // 128, 2 * SPAN_PAGE // 128, 4 * SPAN_PAGE // 128),
    }


class _ByteManager:
    """tpu_sync's KVCacheManager over one CPU buffer: copies unit ranges."""

    def __init__(self, tensor, host_units):
        flat = tensor.view(-1).view(torch.uint8)
        self.device = flat.view(tensor.shape[0], -1)
        self.host = torch.zeros((host_units, self.device.shape[1]), dtype=torch.uint8)

    @staticmethod
    def _copy(to, src, frm, dst, sizes):
        for s, d, n in zip(src, dst, sizes, strict=True):
            to[d : d + n] = frm[s : s + n]
        return _FakeFuture(True)

    def d2h(self, src, dst, sizes):
        return self._copy(self.host, src, self.device, dst, sizes)

    def h2d(self, src, dst, sizes):
        return self._copy(self.device, src, self.host, dst, sizes)

    def read_block_bytes(self, index, unit):
        assert index == 0
        return self.host[unit].numpy().tobytes()


@pytest.mark.parametrize("packed", [False, True])
def test_host_block_round_trip_moves_exactly_the_span(monkeypatch, packed):
    from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata

    named, config, raw, materialized = _span_fixture()
    spans = dsv41_block_spans(
        named_kv_caches=named,
        kv_cache_config=config,
        raw_tensors=raw,
        materialized=materialized,
    )
    span_bytes = sum(hi - lo for _, lo, hi in spans.values())
    assert span_bytes == 3 * SPAN_PAGE + 2 * SPAN_PAGE // 128
    host_block_bytes = span_bytes if packed else 0
    storages = resolve_block_outer_storages(raw, spans, SPAN_BLOCKS, host_block_bytes)
    num_cpu_blocks = 3
    managers = [
        _ByteManager(s.tensor, num_cpu_blocks * s.host_units_per_block)
        for s in storages
    ]
    # Host buffers: whole strides, or 1 - 3/6 of the word pool and 1/3 of the scales.
    host_bytes = sum(m.host.numel() for m in managers)
    whole = SPAN_STRIDE * 129 // 128
    assert host_bytes == num_cpu_blocks * (span_bytes if packed else whole)
    gen = torch.Generator().manual_seed(0)
    for tensor in raw:
        flat = tensor.view(-1).view(torch.uint8)
        flat.copy_(torch.randint(0, 256, flat.shape, generator=gen, dtype=torch.uint8))
    before = [t.clone() for t in raw]
    worker = _worker(monkeypatch, [True], storages, managers)

    # Blocks consecutive on both sides: one range only when strides are whole.
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            store_event=0, store_gpu_blocks=[1, 2], store_cpu_blocks=[0, 1]
        )
    )
    worker.wait_for_save()
    _until(lambda: worker.get_finished(set()) and not worker._pending)
    assert worker.build_connector_worker_meta().completed_store_events == {0: 1}
    assert worker._host_digest(1) == worker._device_digest(2)
    worker.bind_connector_metadata(
        SimpleCPUOffloadMetadata(
            load_event=0,
            load_gpu_blocks=[2, 3],
            load_cpu_blocks=[0, 1],
            load_event_to_reqs={0: ["r"]},
        )
    )
    worker.start_load_kv()
    _until(lambda: worker.get_finished(set()) == (None, {"r"}))

    for (stride, lo, hi), tensor, old in zip(spans.values(), raw, before, strict=True):
        if not packed:
            lo, hi = 0, stride
        now, old = tensor.view(-1).view(torch.uint8), old.view(-1).view(torch.uint8)
        # Blocks 2 and 3 hold blocks 1 and 2's spans; nothing else moved.
        want = old.clone()
        want[2 * stride + lo : 2 * stride + hi] = old[stride + lo : stride + hi]
        want[3 * stride + lo : 3 * stride + hi] = old[2 * stride + lo : 2 * stride + hi]
        assert torch.equal(now, want)
