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
"""Host-DRAM prefix cache tier for TPU KV caches with block-outer pools.

`TPUHostPrefixConnector` keeps evicted-from-HBM prefix blocks in host memory
and loads them back on a later prefix hit. It is vLLM's
`SimpleCPUOffloadConnector` with a TPU worker:

- Scheduler side (upstream logic, with a victim store policy in lazy mode, see
  `TPUHostPrefixScheduler`): a CPU `BlockPool` and a KV cache
  coordinator mirror the device KV cache configuration with more blocks. Every
  KV cache group that takes part in device prefix caching takes part in the
  host tier in the same way, so a host hit restores exactly the blocks a
  device prefix hit would have kept: all full-attention blocks, and only the
  sliding-window blocks that device prefix caching hashes (the window before
  each replay boundary, see `prefix_cache_retention_interval`). Groups that do
  not take part in prefix caching (DeepSeek-V4.1 compressor state rings) are
  neither stored nor loaded. A host hit is counted as computed tokens, and the
  request waits in `WAITING_FOR_REMOTE_KVS` until its blocks have landed.
- Worker side (this module): each KV block is a fixed byte range of every
  physical KV buffer ("block-outer" layout: block `b` occupies bytes
  `[b * stride, (b + 1) * stride)` of a buffer, whichever cache group owns the
  block). The worker copies whole blocks between HBM and a host pool with
  tpu_sync's `KVCacheManager` DMA (`d2h` / `h2d`), so the restored bytes are
  the stored bytes, whatever packing the kernels use inside a page.

Enable it on the prefill instance of a P/D deployment as the second child of
`TPUMultiConnector`:

    {"kv_connector": "TPUMultiConnector",
     "kv_connector_module_path":
        "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
     "kv_role": "kv_producer",
     "kv_connector_extra_config": {"connectors": [
        {"kv_connector": "TPURaidenConnector", ...},
        {"kv_connector": "TPUHostPrefixConnector",
         "kv_connector_module_path": "vllm_torchtpu.offload.host_prefix_connector",
         "kv_role": "kv_both",
         "kv_connector_extra_config": {"cpu_bytes_to_use": 42949672960}}]}}

`cpu_bytes_to_use` is the host pool of one engine (one DP rank), in bytes.

Ordering rules the worker follows:

- A store reads blocks whose KV was computed in an earlier step. The worker
  records a TPU event after the current step's work and issues the DMA only
  when the event has retired, so no queued program can still write the block.
  The scheduler keeps a reference on the source blocks until the store is
  reported complete, so they are not reallocated meanwhile.
- A load writes freshly allocated blocks of a request that is not scheduled
  until the load is reported complete, so no program reads them early.
- On preemption (`need_flush`), every in-flight transfer is awaited before the
  step runs, because a preempted request's blocks can be reused at once.

Set `VLLM_TPU_HOST_KV_CHECKSUM=1` (or `VLLM_TPU_HOST_KV_CHECKSUM_FILE` to a path
whose existence switches the mode on) to verify every transfer end to end: the
worker records the SHA-256 of each source block read through torch when its
store completes, checks the host copy against it, and checks every loaded
block against the digest of the host block it came from (log lines
`HOSTKV checksum`). This costs one device read per block and is meant for
tests only.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    DEFAULT_CPU_CAPACITY_BYTES,
    SimpleCPUOffloadConnector,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.simple_kv_offload import manager as _simple_manager
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_CHECKSUM = os.environ.get("VLLM_TPU_HOST_KV_CHECKSUM", "0") == "1"
# When set, checksum mode is on only while this file exists, so a test can
# switch it off before a timed phase without restarting the server.
_CHECKSUM_FILE = os.environ.get("VLLM_TPU_HOST_KV_CHECKSUM_FILE", "")


def _checksum_on() -> bool:
    if _CHECKSUM_FILE:
        return os.path.exists(_CHECKSUM_FILE)
    return _CHECKSUM


# Seconds between `HOSTKV stats` log lines of one worker.
_STATS_EVERY_S = float(os.environ.get("VLLM_TPU_HOST_KV_STATS_S", "60"))


# ---------------------------------------------------------------------------
# Scheduler side
# ---------------------------------------------------------------------------


class _FullAttentionProbe(type):
    """`isinstance` that also accepts a uniform wrapper of full-attention specs.

    `SimpleCPUOffloadScheduler.__init__` looks for the first group whose spec
    is a `FullAttentionSpec`. DeepSeek-V4.1 wraps its compressed-KV layers,
    which have different head sizes, in `UniformTypeKVCacheSpecs`, whose leaves
    are `MLAAttentionSpec` (a `FullAttentionSpec`). The probe answers for the
    wrapper by its leaves.
    """

    def __instancecheck__(cls, spec: object) -> bool:
        if isinstance(spec, UniformTypeKVCacheSpecs):
            leaves = list(spec.kv_cache_specs.values())
            return bool(leaves) and all(
                isinstance(leaf, FullAttentionSpec) for leaf in leaves
            )
        return isinstance(spec, FullAttentionSpec)


class _FullAttentionOrUniform(metaclass=_FullAttentionProbe):
    pass


@contextlib.contextmanager
def _accept_uniform_full_attention():
    """Let the upstream constructor find a wrapped full-attention group."""
    original = _simple_manager.FullAttentionSpec
    _simple_manager.FullAttentionSpec = _FullAttentionOrUniform
    try:
        yield
    finally:
        _simple_manager.FullAttentionSpec = original


def victim_window_blocks(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig
) -> int:
    """Blocks at the head of the device free queue the host tier keeps stored.

    Every group draws its blocks from the one device pool, prefix-cacheable or
    not: DeepSeek-V4.1's bounded-replay sliding-window groups take about
    mnbt / 64 blocks each per step. Upstream's lazy target counts
    prefix-cacheable groups only (32 blocks for DeepSeek-V4.1 against ~540 per
    step), so the device allocator evicts blocks the host was never offered.
    4x a step rather than upstream's 2x: a host load or a long prompt's first
    chunk takes more than one step's blocks at once.
    """
    sched = vllm_config.scheduler_config
    per_step = 0
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, CircularBufferSpec):
            per_step += sched.max_num_seqs
            continue
        per_step += cdiv(sched.max_num_batched_tokens, spec.block_size)
        per_step += sched.max_num_seqs
        if isinstance(spec, SlidingWindowSpec):
            per_step += cdiv(spec.sliding_window, spec.block_size)
    return 4 * per_step


class TPUHostPrefixScheduler(SimpleCPUOffloadScheduler):
    """Upstream scheduler-side manager, accepting wrapped full-attention groups.

    In lazy mode the host is a victim tier: each step stores the cached blocks
    among the next `victim_window_blocks` the device allocator will reuse (the
    head of its free queue) and puts them back at the head once stored, so the
    host holds what HBM evicts. Upstream's lazy walk instead advances a cursor
    toward the tail and frees stored blocks to the tail, which stores every
    cached block about one HBM residency before HBM evicts it; with a host pool
    smaller than HBM, the host copy is gone by then and is never loaded.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        with _accept_uniform_full_attention():
            super().__init__(*args, **kwargs)
        if self._lazy_mode:
            self._target_free = victim_window_blocks(
                self.kv_cache_config, self.vllm_config
            )

    def _prepare_lazy_store_specs(self):
        gpu_pool = self._gpu_block_pool
        if gpu_pool is None or self._target_free <= 0:
            return [], [], [], None
        cpu_pool = self.cpu_block_pool
        host_held = cpu_pool.cached_block_hash_to_block.get_one_block
        num_cpu_free = cpu_pool.get_num_free_blocks()
        gpu_ids: list[int] = []
        for covered, block in enumerate(
            gpu_pool.free_block_queue.iter_blocks_after(None)
        ):
            if covered >= self._target_free or len(gpu_ids) >= num_cpu_free:
                break
            if (
                block.block_hash is not None
                and not block.is_null
                and host_held(block.block_hash) is None
            ):
                gpu_ids.append(block.block_id)
        if not gpu_ids:
            return [], [], [], None
        cpu_ids = [block.block_id for block in cpu_pool.get_new_blocks(len(gpu_ids))]
        # Held until the store completes, so the allocator cannot reuse them.
        gpu_pool.touch([gpu_pool.blocks[block_id] for block_id in gpu_ids])
        return gpu_ids, cpu_ids, [], None

    def _process_store_completion(self, gpu_block_ids, cpu_block_ids, block_meta=None):
        """Register finished stores as hittable at once.

        The vllm-torchtpu `BlockPool` patch "no prefix-cache hits on blocks the
        current step has not written" marks every block whose hash is inserted
        as unwritten until `KVCacheManager.new_step_starts` clears the device
        pool's set. Nothing clears the host pool's set, so without this every
        host block would stay a miss forever. A host block is registered only
        after its store has completed, so its bytes are written.
        """
        super()._process_store_completion(gpu_block_ids, cpu_block_ids, block_meta)
        unwritten = self.cpu_block_pool.__dict__.get("_tpu_unwritten_block_ids")
        if unwritten:
            unwritten.difference_update(cpu_block_ids)
        if self._lazy_mode:
            # The base class freed them to the tail; back to the head, in the
            # order they were taken from it.
            pool = self._gpu_block_pool
            queue = pool.free_block_queue
            stored = [pool.blocks[block_id] for block_id in gpu_block_ids]
            stored = [b for b in stored if b.ref_cnt == 0 and b.block_hash is not None]
            for block in stored:
                queue.remove(block)
            queue.prepend_n(stored)


def num_host_blocks(kv_cache_config: KVCacheConfig, cpu_capacity_bytes: int) -> int:
    """Host pool size in KV blocks, the same on the scheduler and the worker.

    Mirrors `SimpleCPUOffloadScheduler._derive_cpu_config`: device blocks
    scaled by the ratio of host bytes to device KV bytes. Example: 8,636 device
    blocks in 4,563,124,224 bytes (528,384 bytes per block) and 40 GiB of host
    memory give 81,284 host blocks.
    """
    gpu_total_bytes = kv_cache_config.kv_cache_tensors[0].size
    return max(1, kv_cache_config.num_blocks * cpu_capacity_bytes // gpu_total_bytes)


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


@dataclass
class HostStorage:
    """One physical KV buffer and how a KV block maps onto its leading dim.

    Attributes:
        tensor: The device buffer as the model allocated it (for DeepSeek-V4.1
            the int32 [rows, 128] word pool or the FP32 scale companion).
        unit_bytes: Bytes of one index along the leading dimension (512 for a
            [rows, 128] int32 pool, 4 for a 1-D FP32 pool). tpu_sync addresses
            transfers in these units.
        units_per_block: Leading-dimension units per KV block, so block `b`
            is units `[b * units_per_block, (b + 1) * units_per_block)`.
    """

    tensor: torch.Tensor
    unit_bytes: int
    units_per_block: int

    @property
    def block_bytes(self) -> int:
        return self.unit_bytes * self.units_per_block


def resolve_block_outer_storages(
    raw_tensors: Sequence[Any],
    block_strides: Mapping[int, int],
    num_blocks: int,
) -> list[HostStorage]:
    """Describe each physical buffer's KV block geometry, or refuse.

    Args:
        raw_tensors: The physical KV buffers, in a fixed order.
        block_strides: Storage index -> bytes between consecutive KV blocks in
            that buffer.
        num_blocks: KV blocks in the device pool.

    Returns:
        One `HostStorage` per buffer that holds KV blocks.

    Raises:
        ValueError: If a buffer's block stride is not a whole number of
            leading-dimension units, or the buffer is too small.
    """
    storages: list[HostStorage] = []
    for index, tensor in enumerate(raw_tensors):
        if index not in block_strides:
            raise ValueError(f"KV buffer {index} has no block stride")
        stride = int(block_strides[index])
        shape = tuple(int(d) for d in tensor.shape)
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if not shape or nbytes % shape[0]:
            raise ValueError(f"KV buffer {index} shape {shape} has no byte unit")
        unit = nbytes // shape[0]
        if stride % unit:
            raise ValueError(
                f"KV buffer {index}: block stride {stride} is not a multiple of "
                f"its {unit}-byte leading unit"
            )
        units = stride // unit
        if units * num_blocks > shape[0]:
            raise ValueError(
                f"KV buffer {index}: {num_blocks} blocks of {units} units exceed "
                f"its {shape[0]} units"
            )
        storages.append(HostStorage(tensor, unit, units))
    return storages


def dsv41_block_strides(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_config: KVCacheConfig,
    raw_tensors: Sequence[Any],
    materialized: Any,
    max_model_len: int,
) -> dict[int, int]:
    """Block stride per physical buffer of the DeepSeek-V4.1 native KV pools.

    Reads the P/D transfer manifest (`pool_manifest._build_dsv41_pool_manifest`),
    which describes every layer's page in every buffer. A buffer is block-outer
    when all its pools share one block stride and the device block count, and
    every page starts inside its block.

    Raises:
        ValueError: If a buffer is not block-outer, for example a private CSA2
            SWA pool with its own block count.
    """
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _stage3_dsv4_chunk_groups,
    )

    groups = tuple(kv_cache_config.kv_cache_groups)
    # Chunked slab tags (TPU_RAIDEN_DSV41_SLAB_CHUNK_BYTES) need the page
    # counts the P/D connector derives; chunks keep their slab's stride.
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named_kv_caches,
        kv_cache_groups=groups,
        raw_tensors=tuple(raw_tensors),
        dsv41_materialized_kv=materialized,
        chunk_groups=_stage3_dsv4_chunk_groups(groups, max_model_len),
    )
    strides: dict[int, set[int]] = {}
    for pool in manifest.pools:
        if pool.num_blocks != kv_cache_config.num_blocks:
            raise ValueError(
                f"pool {pool.tag} ({pool.layer_name}) has {pool.num_blocks} "
                f"blocks, the device pool {kv_cache_config.num_blocks}: a "
                "private pool is not block-outer"
            )
        if pool.base_offset_bytes >= pool.block_stride_bytes:
            raise ValueError(
                f"pool {pool.tag} ({pool.layer_name}) starts at byte "
                f"{pool.base_offset_bytes}, past its block stride "
                f"{pool.block_stride_bytes}"
            )
        strides.setdefault(pool.storage_index, set()).add(pool.block_stride_bytes)
    result: dict[int, int] = {}
    for index, values in strides.items():
        if len(values) != 1:
            raise ValueError(f"KV buffer {index} has several block strides {values}")
        result[index] = values.pop()
    # The manifest numbers storages in raw-tensor order.
    if [id(t) for t in manifest.storages] != [id(t) for t in raw_tensors]:
        raise ValueError("pool manifest storages are not the runner's raw tensors")
    return result


def coalesce_runs(
    src: Sequence[int], dst: Sequence[int]
) -> tuple[list[int], list[int], list[int]]:
    """Merge block pairs that are consecutive on both sides into runs.

    Example: src [4, 5, 6, 9], dst [10, 11, 12, 20] -> ([4, 9], [10, 20], [3, 1]).
    """
    starts_src: list[int] = []
    starts_dst: list[int] = []
    sizes: list[int] = []
    for s, d in zip(src, dst):
        if (
            sizes
            and s == starts_src[-1] + sizes[-1]
            and d == starts_dst[-1] + sizes[-1]
        ):
            sizes[-1] += 1
        else:
            starts_src.append(s)
            starts_dst.append(d)
            sizes.append(1)
    return starts_src, starts_dst, sizes


def _future_ready(future: Any) -> bool:
    for name in ("is_ready", "done", "ready"):
        fn = getattr(future, name, None)
        if fn is not None:
            return bool(fn())
    from tpu_sync.api.torch import raw_transfer

    return bool(raw_transfer.is_ready(future))


def _future_wait(future: Any) -> None:
    for name in ("wait", "result", "block_until_ready"):
        fn = getattr(future, name, None)
        if fn is not None:
            fn()
            return
    from tpu_sync.api.torch import raw_transfer

    raw_transfer.await_all(future)


@dataclass
class _Transfer:
    """One store or load event of the scheduler, as the worker runs it."""

    event_idx: int
    is_store: bool
    gpu_blocks: list[int]
    cpu_blocks: list[int]
    created: float = field(default_factory=time.monotonic)
    # Retires when every program queued before the event has finished.
    fence: Any = None
    futures: list[Any] = field(default_factory=list)
    issued: float = 0.0


class TPUHostPrefixWorker:
    """Copies whole KV blocks between HBM and a host pool with tpu_sync DMA."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        cpu_capacity_bytes: int,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.num_cpu_blocks = num_host_blocks(kv_cache_config, cpu_capacity_bytes)
        self._kv_caches: Mapping[str, Any] = {}
        self._storages: list[HostStorage] = []
        self._managers: list[Any] = []
        self._metadata: SimpleCPUOffloadMetadata | None = None
        self._pending: list[_Transfer] = []
        self._completed_store_events: dict[int, int] = {}
        self._finished_load_events: list[int] = []
        self._load_event_to_reqs: dict[int, list[str]] = {}
        self._stats = _Stats()
        # Checksum mode: host block -> SHA-256 of the block's bytes.
        self._digests: dict[int, str] = {}
        self._checksum_index: dict[int, torch.Tensor] = {}

    # -- registration ----------------------------------------------------

    def register_kv_caches(self, kv_caches: Mapping[str, Any]) -> None:
        self._kv_caches = kv_caches

    def register_runner(self, runner: Any) -> None:
        raw_tensors = list(getattr(runner, "kv_cache_raw_tensors", None) or ())
        materialized = getattr(runner, "dsv41_materialized_kv", None)
        if not raw_tensors or materialized is None:
            raise ValueError(
                "TPUHostPrefixConnector supports the DeepSeek-V4.1 native KV "
                "pools only (runner.dsv41_materialized_kv is not set)"
            )
        strides = dsv41_block_strides(
            named_kv_caches=self._kv_caches,
            kv_cache_config=self.kv_cache_config,
            raw_tensors=raw_tensors,
            materialized=materialized,
            max_model_len=self.vllm_config.model_config.max_model_len,
        )
        self._storages = resolve_block_outer_storages(
            raw_tensors, strides, self.kv_cache_config.num_blocks
        )
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors([s.tensor for s in self._storages])
        started = time.monotonic()
        # One manager per buffer: tpu_sync addresses every registered buffer
        # with the same unit offsets, and buffers differ in unit size.
        for index, storage in enumerate(self._storages):
            self._managers.append(
                KVCacheManager(
                    kv_caches=[[storage.tensor]],
                    local_control_port=0,
                    host_blocks_to_allocate=self.num_cpu_blocks
                    * storage.units_per_block,
                    raiden_worker_port=0,
                    raiden_controller_address=None,
                    worker_id=f"host-prefix-{os.getpid()}-{index}",
                    node_id=0,
                )
            )
        block_bytes = sum(s.block_bytes for s in self._storages)
        logger.info(
            "HOSTKV registered: %d host blocks x %d bytes = %.1f GiB in %.1f s; "
            "buffers %s",
            self.num_cpu_blocks,
            block_bytes,
            self.num_cpu_blocks * block_bytes / 2**30,
            time.monotonic() - started,
            [
                (tuple(s.tensor.shape), str(s.tensor.dtype), s.units_per_block)
                for s in self._storages
            ],
        )

    # -- per-step hooks --------------------------------------------------

    def bind_connector_metadata(self, metadata: SimpleCPUOffloadMetadata) -> None:
        self._metadata = metadata
        for event_idx, req_ids in metadata.load_event_to_reqs.items():
            self._load_event_to_reqs[event_idx] = list(req_ids)
        if metadata.load_event >= 0 and metadata.load_cpu_blocks:
            self._pending.append(
                _Transfer(
                    metadata.load_event,
                    False,
                    list(metadata.load_gpu_blocks),
                    list(metadata.load_cpu_blocks),
                )
            )
        elif metadata.load_event >= 0:
            self._finished_load_events.append(metadata.load_event)
        if metadata.store_event >= 0:
            if metadata.store_gpu_blocks:
                self._pending.append(
                    _Transfer(
                        metadata.store_event,
                        True,
                        list(metadata.store_gpu_blocks),
                        list(metadata.store_cpu_blocks),
                    )
                )
            else:
                self._completed_store_events[metadata.store_event] = 1

    def clear_connector_metadata(self) -> None:
        self._metadata = None

    def handle_preemptions(self, metadata: SimpleCPUOffloadMetadata) -> None:
        if metadata.need_flush:
            self._drain()

    def start_load_kv(self) -> None:
        self._advance()

    def wait_for_save(self) -> None:
        self._advance()

    def get_finished(self, finished_req_ids: set[str]) -> tuple[None, set[str] | None]:
        del finished_req_ids
        self._advance()
        finished_recving: set[str] = set()
        for event_idx in self._finished_load_events:
            finished_recving.update(self._load_event_to_reqs.pop(event_idx, ()))
        self._finished_load_events = []
        self._stats.maybe_log()
        return None, finished_recving or None

    def build_connector_worker_meta(self) -> SimpleCPUOffloadWorkerMetadata | None:
        if not self._completed_store_events:
            return None
        meta = SimpleCPUOffloadWorkerMetadata(
            completed_store_events=self._completed_store_events
        )
        self._completed_store_events = {}
        return meta

    # -- transfer state machine -----------------------------------------

    def _advance(self) -> None:
        """Fence, issue and retire transfers without blocking the host."""
        from vllm_torchtpu.offload.raiden_connector import (
            _enqueue_pool_writes,
            _event_is_retired,
            _record_fence_event,
        )

        need_fence = [t for t in self._pending if t.fence is None and not t.futures]
        if need_fence:
            _enqueue_pool_writes([s.tensor for s in self._storages])
            event = _record_fence_event()
            for transfer in need_fence:
                transfer.fence = event
        still: list[_Transfer] = []
        for transfer in self._pending:
            if not transfer.futures:
                if not _event_is_retired(transfer.fence):
                    still.append(transfer)
                    continue
                self._issue(transfer)
            if all(_future_ready(f) for f in transfer.futures):
                self._complete(transfer)
            else:
                still.append(transfer)
        self._pending = still

    def _drain(self) -> None:
        for transfer in self._pending:
            if not transfer.futures:
                if transfer.fence is None:
                    from vllm_torchtpu.offload.raiden_connector import (
                        _enqueue_pool_writes,
                        _record_fence_event,
                    )

                    _enqueue_pool_writes([s.tensor for s in self._storages])
                    transfer.fence = _record_fence_event()
                transfer.fence.synchronize()
                self._issue(transfer)
            for future in transfer.futures:
                _future_wait(future)
            self._complete(transfer)
        self._pending = []

    def _issue(self, transfer: _Transfer) -> None:
        if transfer.is_store:
            src, dst = transfer.gpu_blocks, transfer.cpu_blocks
        else:
            src, dst = transfer.cpu_blocks, transfer.gpu_blocks
        starts_src, starts_dst, sizes = coalesce_runs(src, dst)
        transfer.issued = time.monotonic()
        for storage, manager in zip(self._storages, self._managers):
            units = storage.units_per_block
            args = (
                [s * units for s in starts_src],
                [d * units for d in starts_dst],
                [n * units for n in sizes],
            )
            if transfer.is_store:
                transfer.futures.append(manager.d2h(*args))
            else:
                transfer.futures.append(manager.h2d(*args))

    def _complete(self, transfer: _Transfer) -> None:
        for future in transfer.futures:
            _future_wait(future)  # Surfaces a transfer error.
        done = time.monotonic()
        nbytes = len(transfer.gpu_blocks) * sum(s.block_bytes for s in self._storages)
        self._stats.add(
            transfer.is_store,
            len(transfer.gpu_blocks),
            nbytes,
            done - transfer.issued,
            done - transfer.created,
        )
        if _checksum_on():
            self._checksum(transfer)
        if transfer.is_store:
            self._completed_store_events[transfer.event_idx] = 1
        else:
            self._finished_load_events.append(transfer.event_idx)

    # -- checksum mode ---------------------------------------------------

    def _device_digest(self, block: int) -> str:
        """SHA-256 of one device block, read through torch (not tpu_sync)."""
        digest = hashlib.sha256()
        for index, storage in enumerate(self._storages):
            units = storage.units_per_block
            base = self._checksum_index.get(index)
            if base is None:
                base = torch.arange(units, dtype=torch.int32).to(storage.tensor.device)
                self._checksum_index[index] = base
            rows = storage.tensor.index_select(0, base + block * units)
            digest.update(rows.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def _host_digest(self, block: int) -> str:
        digest = hashlib.sha256()
        for storage, manager in zip(self._storages, self._managers):
            units = storage.units_per_block
            for unit in range(block * units, (block + 1) * units):
                digest.update(bytes(manager.read_block_bytes(0, unit)))
        return digest.hexdigest()

    def _checksum(self, transfer: _Transfer) -> None:
        good = bad = unknown = 0
        for gpu, cpu in zip(transfer.gpu_blocks, transfer.cpu_blocks):
            device = self._device_digest(gpu)
            if transfer.is_store:
                host = self._host_digest(cpu)
                self._digests[cpu] = device
                ok = host == device
            elif cpu not in self._digests:
                # Stored while checksum mode was off.
                unknown += 1
                continue
            else:
                ok = self._digests[cpu] == device
            good += ok
            bad += not ok
        logger.info(
            "HOSTKV checksum %s event=%d blocks=%d equal=%d different=%d unknown=%d",
            "store" if transfer.is_store else "load",
            transfer.event_idx,
            len(transfer.gpu_blocks),
            good,
            bad,
            unknown,
        )


class _Stats:
    """Transfer counters of one worker, logged every `_STATS_EVERY_S` seconds."""

    def __init__(self) -> None:
        self._last = time.monotonic()
        self._reset()

    def _reset(self) -> None:
        self.n = {True: 0, False: 0}
        self.blocks = {True: 0, False: 0}
        self.bytes = {True: 0, False: 0}
        self.dma_s = {True: 0.0, False: 0.0}
        self.max_dma_s = {True: 0.0, False: 0.0}
        self.max_total_s = {True: 0.0, False: 0.0}

    def add(
        self, is_store: bool, blocks: int, nbytes: int, dma_s: float, total_s: float
    ):
        self.n[is_store] += 1
        self.blocks[is_store] += blocks
        self.bytes[is_store] += nbytes
        self.dma_s[is_store] += dma_s
        self.max_dma_s[is_store] = max(self.max_dma_s[is_store], dma_s)
        self.max_total_s[is_store] = max(self.max_total_s[is_store], total_s)

    def maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last < _STATS_EVERY_S or not (self.n[True] or self.n[False]):
            return
        parts = []
        for is_store, name in ((True, "store"), (False, "load")):
            if self.n[is_store]:
                parts.append(
                    f"{name}: events={self.n[is_store]} blocks={self.blocks[is_store]} "
                    f"GB={self.bytes[is_store] / 1e9:.2f} "
                    f"GBps={self.bytes[is_store] / max(self.dma_s[is_store], 1e-9) / 1e9:.2f} "  # noqa: E501
                    f"max_dma_ms={self.max_dma_s[is_store] * 1e3:.1f} "
                    f"max_total_ms={self.max_total_s[is_store] * 1e3:.1f}"
                )
        logger.info(
            "HOSTKV stats over %.0f s | %s", now - self._last, " | ".join(parts)
        )
        self._last = now
        self._reset()


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------


class TPUHostPrefixConnector(SimpleCPUOffloadConnector):
    """Upstream SimpleCPUOffloadConnector with a TPU block-copy worker."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        # Skip SimpleCPUOffloadConnector.__init__: it builds the CUDA worker.
        super(SimpleCPUOffloadConnector, self).__init__(
            vllm_config, role, kv_cache_config
        )
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        cpu_capacity_bytes = int(
            extra.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES)
        )
        world_size = vllm_config.parallel_config.world_size
        cpu_capacity_per_rank = int(
            extra.get("cpu_bytes_to_use_per_rank", cpu_capacity_bytes // world_size)
        )
        self._cache_hit_source = None
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        self._cache_hit_source = CacheHitSource.HOST
        self.scheduler_manager = None
        self.worker_handler = None
        if not vllm_config.cache_config.enable_prefix_caching:
            logger.warning("TPUHostPrefixConnector needs prefix caching; disabled")
            return
        if world_size != 1:
            raise ValueError(
                "TPUHostPrefixConnector supports one worker per engine (TP1); "
                f"got world_size={world_size}"
            )
        if role == KVConnectorRole.SCHEDULER:
            from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

            scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
            self.scheduler_manager = TPUHostPrefixScheduler(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                scheduler_block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                lazy_offload=bool(extra.get("lazy_offload", False)),
            )
            logger.info(
                "HOSTKV scheduler: %d host blocks (%.1f GiB per engine), "
                "block %d tokens, hash block %d tokens, prefix-cacheable groups %s",
                self.scheduler_manager.num_cpu_blocks,
                cpu_capacity_per_rank / 2**30,
                scheduler_block_size,
                hash_block_size,
                list(self.scheduler_manager.prefix_cacheable_group_ids),
            )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = TPUHostPrefixWorker(
                vllm_config, kv_cache_config, cpu_capacity_per_rank
            )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        return None

    def register_runner(self, runner: Any) -> None:
        if self.worker_handler is not None:
            self.worker_handler.register_runner(runner)


def with_host_prefix_tier(kv_transfer_config: Any, bytes_per_rank: int) -> Any:
    """`kv_transfer_config` wrapped in TPUMultiConnector with this tier second.

    The first child is the configured connector unchanged (the P/D producer);
    the second is TPUHostPrefixConnector in lazy mode, which stores a cached
    block to host only as it nears eviction from HBM.
    """
    from vllm.config import KVTransferConfig

    first = {
        "kv_connector": kv_transfer_config.kv_connector,
        "kv_connector_module_path": kv_transfer_config.kv_connector_module_path,
        "kv_role": kv_transfer_config.kv_role,
        "kv_port": kv_transfer_config.kv_port,
        "kv_buffer_device": kv_transfer_config.kv_buffer_device,
        "kv_connector_extra_config": dict(
            kv_transfer_config.kv_connector_extra_config or {}
        ),
    }
    tier = {
        "kv_connector": "TPUHostPrefixConnector",
        "kv_connector_module_path": "vllm_torchtpu.offload.host_prefix_connector",
        "kv_role": "kv_both",
        "kv_buffer_device": kv_transfer_config.kv_buffer_device,
        "kv_connector_extra_config": {
            "cpu_bytes_to_use_per_rank": int(bytes_per_rank),
            "lazy_offload": True,
        },
    }
    return KVTransferConfig(
        kv_connector="TPUMultiConnector",
        kv_connector_module_path=(
            "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector"
        ),
        kv_role=kv_transfer_config.kv_role,
        kv_port=kv_transfer_config.kv_port,
        kv_buffer_device=kv_transfer_config.kv_buffer_device,
        engine_id=kv_transfer_config.engine_id,
        kv_connector_extra_config={"connectors": [first, tier]},
    )
