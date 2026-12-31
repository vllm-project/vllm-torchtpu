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

- Scheduler side (unchanged upstream logic): a CPU `BlockPool` and a KV cache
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
  block). The worker copies blocks between HBM and a host pool with
  tpu_sync's `KVCacheManager` DMA (`d2h` / `h2d`), so the restored bytes are
  the stored bytes, whatever packing the kernels use inside a page.
- Host block size: by default a host block holds the whole device stride. Only
  prefix-cacheable blocks reach the host tier, and in such a block only the
  span of the prefix-cacheable groups' pages is live: the rest of the stride
  is other groups' layouts of that block, dead while a cacheable group owns
  it. With `host_block_bytes` set, a host block holds just that span, packed
  (DeepSeek-V4.1: 424,960 of the 528,384 bytes a block spans in its two
  buffers; 37.5 GiB holds 94,750 packed blocks, where the default sizing
  gives 76,800 whole ones, 37.8 GiB). The scheduler sizes its pool from the
  key, as it cannot see the span: its KV cache config has lost the per-layer
  page geometry. The worker derives the span from the pool manifest and
  refuses to start unless the key matches it.

Enable it on the prefill instance of a P/D deployment as the second child of
`TPUMultiConnector`:

    {"kv_connector": "TPUMultiConnector",
     "kv_connector_module_path": "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
     "kv_role": "kv_producer",
     "kv_connector_extra_config": {"connectors": [
        {"kv_connector": "TPURaidenConnector", ...},
        {"kv_connector": "TPUHostPrefixConnector",
         "kv_connector_module_path": "vllm_torchtpu.offload.host_prefix_connector",
         "kv_role": "kv_both",
         "kv_connector_extra_config": {"cpu_bytes_to_use": 42949672960,
                                       "host_block_bytes": 424960}}]}}

`cpu_bytes_to_use` is the host pool of one engine (one DP rank), in bytes.
`host_block_bytes` (optional) is the packed host block; the worker's
`HOSTKV registered` line reports the value that matches the model.

Ordering rules the worker follows:

- A store reads blocks whose KV was computed in an earlier step. The worker
  records a TPU event after the current step's work and issues the DMA only
  when the event has retired, so no queued program can still write the block.
  The scheduler keeps a reference on the source blocks until the store is
  reported complete, so they are not reallocated meanwhile.
- A load writes freshly allocated blocks of a request that is not scheduled
  until the load is reported complete, so no program reads them early.
- A core runs its DMAs in order, and the step's input copy with them. One
  thread per worker copies a transfer in slices and keeps two of them queued:
  the queue never runs dry, and an input copy waits for at most two slices.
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
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    DEFAULT_CPU_CAPACITY_BYTES,
    SimpleCPUOffloadConnector,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs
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

# Blocks per slice: ~54 MB of DeepSeek-V4.1 KV, ~3 ms of DMA at 17 GB/s. Whole, a
# 6,012-block load held a step's input copy, and every lockstep rank, for 90 ms.
_SLICE_BLOCKS = 128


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


class TPUHostPrefixScheduler(SimpleCPUOffloadScheduler):
    """Upstream scheduler-side manager, accepting wrapped full-attention groups."""

    def __init__(self, *args: Any, host_block_bytes: int = 0, **kwargs: Any) -> None:
        self._host_block_bytes = host_block_bytes
        with _accept_uniform_full_attention():
            super().__init__(*args, **kwargs)
        if self._lazy_mode:
            # Probe knob (Probe BC): store window in multiples of one max-length request.
            scale = int(os.environ.get("VLLM_TPU_HOST_KV_WINDOW_SCALE", "1"))
            self._store_window = scale * lazy_window_blocks(self.vllm_config, self.kv_cache_config)
            # Steps over which one walk of the window is spread (_prepare_lazy_store_specs).
            self._walk_steps = max(1, int(os.environ.get("VLLM_TPU_HOST_KV_WALK_STEPS", "1")))
            self._walk_steps_left = 0

    def _derive_cpu_config(self, gpu_config, cpu_capacity_bytes):
        """Upstream's host pool config, sized in host blocks.

        Upstream scales the device block count by host bytes over device KV
        bytes. Handing it the device-byte budget of `num_host_blocks` blocks
        (rounded up, so its floor lands on exactly that count) keeps the rest
        of its derivation.
        """
        blocks = num_host_blocks(gpu_config, cpu_capacity_bytes, self._host_block_bytes)
        device_bytes = -(
            -blocks * gpu_config.kv_cache_tensors[0].size // gpu_config.num_blocks
        )
        return super()._derive_cpu_config(gpu_config, device_bytes)

    def _prepare_lazy_store_specs(self):
        """Store the cacheable blocks among the next `_store_window` to be evicted.

        Upstream walks `_target_free` free-queue nodes per step on from a
        cursor, and sizes that window from the prefix-cacheable groups only.
        Every KV cache group draws from the one device block pool, so the
        allocator evicts every group's blocks, and a step that admits a host
        hit allocates the whole prefix at once: on DeepSeek-V4.1 (one cacheable
        group of eight) most cacheable blocks left HBM unstored (Probe BC P at
        800 users: host hits 0.6% of queried tokens). Restarting at the head, a
        walk covers exactly the blocks next in line for eviction, so the tier
        stays exclusive.

        A block needs one visit between entering the window and reaching the
        head. Prefill walks ~30K blocks and evicts a few hundred per step, so a
        walk per step revisits each block ~100 times. `_walk_steps` spreads one
        walk over that many steps; the window must be several times what they
        evict.
        """
        if self._gpu_block_pool is not None and self._walk_steps_left == 0:
            free = self._gpu_block_pool.free_block_queue.num_free_blocks
            self._target_free = cdiv(min(self._store_window, free), self._walk_steps)
            self._walk_steps_left = self._walk_steps
            self._cursor = None
        self._walk_steps_left -= 1
        return super()._prepare_lazy_store_specs()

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


def lazy_window_blocks(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> int:
    """Device blocks one scheduler step can evict: those of one max-length request.

    A step allocates at most one prefill chunk plus the host-hit prefixes it
    admits, each at most `max_model_len` tokens; summed over every device
    group, as vLLM's max-concurrency figure counts a request's blocks.
    """
    return sum(
        cdiv(
            g.kv_cache_spec.max_memory_usage_bytes(vllm_config),
            g.kv_cache_spec.page_size_bytes,
        )
        for g in kv_cache_config.kv_cache_groups
        if not g.host_resident
    )


def num_host_blocks(
    kv_cache_config: KVCacheConfig, cpu_capacity_bytes: int, host_block_bytes: int = 0
) -> int:
    """Host pool size in KV blocks, the same on the scheduler and the worker.

    With `host_block_bytes`, the host bytes over that (37.5 GiB of 424,960-byte
    packed blocks: 94,750). Without, `SimpleCPUOffloadScheduler`'s formula:
    device blocks scaled by the ratio of host bytes to device KV bytes. Example:
    8,636 device blocks in 4,563,124,224 bytes (528,384 bytes per block) and
    40 GiB of host memory give 81,284 host blocks.
    """
    if host_block_bytes:
        return max(1, cpu_capacity_bytes // host_block_bytes)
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
        offset_units: First unit of the host span inside a device block.
        host_units_per_block: Units of the span, which is one host block:
            device units `b * units_per_block + offset_units` onward are host
            units `h * host_units_per_block` onward.
    """

    tensor: torch.Tensor
    unit_bytes: int
    units_per_block: int
    offset_units: int
    host_units_per_block: int

    @property
    def host_block_bytes(self) -> int:
        return self.unit_bytes * self.host_units_per_block

    def ranges(
        self, gpu_blocks: Sequence[int], cpu_blocks: Sequence[int]
    ) -> tuple[list[int], list[int], list[int]]:
        """(device starts, host starts, sizes) in units for block pairs.

        A whole-stride span merges blocks consecutive on both sides into one
        range; a packed span leaves gaps between device blocks, so it moves
        one range per block.
        """
        if self.host_units_per_block == self.units_per_block:
            gpu, cpu, sizes = coalesce_runs(gpu_blocks, cpu_blocks)
        else:
            gpu, cpu, sizes = list(gpu_blocks), list(cpu_blocks), [1] * len(gpu_blocks)
        span = self.host_units_per_block
        return (
            [b * self.units_per_block + self.offset_units for b in gpu],
            [h * span for h in cpu],
            [n * span for n in sizes],
        )


def resolve_block_outer_storages(
    raw_tensors: Sequence[Any],
    block_spans: Mapping[int, tuple[int, int, int]],
    num_blocks: int,
    host_block_bytes: int = 0,
) -> list[HostStorage]:
    """Describe each physical buffer's KV block geometry, or refuse.

    Args:
        raw_tensors: The physical KV buffers, in a fixed order.
        block_spans: Storage index -> (block stride, span start, span end) in
            bytes: the bytes between consecutive KV blocks in that buffer, and
            the byte range inside a block that host blocks hold.
        num_blocks: KV blocks in the device pool.
        host_block_bytes: 0 to hold whole strides (spans ignored); otherwise
            the packed host block, which must equal the spans' total. A buffer
            with an empty span then takes no part in the host tier.

    Returns:
        One `HostStorage` per buffer that holds host block bytes.

    Raises:
        ValueError: If a buffer's block stride or span is not a whole number
            of leading-dimension units, the buffer is too small, or the spans
            do not add up to `host_block_bytes`.
    """
    storages: list[HostStorage] = []
    for index, tensor in enumerate(raw_tensors):
        if index not in block_spans:
            raise ValueError(f"KV buffer {index} has no block stride")
        stride, lo, hi = (int(v) for v in block_spans[index])
        if not host_block_bytes:
            lo, hi = 0, stride
        shape = tuple(int(d) for d in tensor.shape)
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if not shape or nbytes % shape[0]:
            raise ValueError(f"KV buffer {index} shape {shape} has no byte unit")
        unit = nbytes // shape[0]
        if stride % unit or lo % unit or hi % unit or not 0 <= lo <= hi <= stride:
            raise ValueError(
                f"KV buffer {index}: block stride {stride} or span [{lo}, {hi}) is "
                f"not whole {unit}-byte leading units inside the stride"
            )
        units = stride // unit
        if units * num_blocks > shape[0]:
            raise ValueError(
                f"KV buffer {index}: {num_blocks} blocks of {units} units exceed "
                f"its {shape[0]} units"
            )
        if hi > lo:
            storages.append(
                HostStorage(tensor, unit, units, lo // unit, (hi - lo) // unit)
            )
    packed = sum(s.host_block_bytes for s in storages)
    if host_block_bytes and packed != host_block_bytes:
        raise ValueError(
            f"host_block_bytes={host_block_bytes}, but the prefix-cacheable "
            f"span of a block is {packed} bytes"
        )
    return storages


def dsv41_block_spans(
    *,
    named_kv_caches: Mapping[str, Any],
    kv_cache_config: KVCacheConfig,
    raw_tensors: Sequence[Any],
    materialized: Any,
) -> dict[int, tuple[int, int, int]]:
    """Block stride and prefix-cacheable span per physical buffer of DeepSeek-V4.1.

    Reads the P/D transfer manifest (`pool_manifest._build_dsv41_pool_manifest`),
    which describes every cache group's pages in every buffer as one slab per
    (group, buffer). A buffer is block-outer when all its pools share one
    block stride and the device block count, and every page starts inside its
    block. The span is the union of the slabs of the prefix-cacheable groups
    (`kv_cache_config.prefix_cacheable_group_ids`, as the scheduler selects
    the blocks it stores), empty on a buffer that holds none of them.

    Returns:
        Storage index -> (block stride, span start, span end) in bytes.

    Raises:
        ValueError: If a buffer is not block-outer, for example a private CSA2
            SWA pool with its own block count.
    """
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named_kv_caches,
        kv_cache_groups=tuple(kv_cache_config.kv_cache_groups),
        raw_tensors=tuple(raw_tensors),
        dsv41_materialized_kv=materialized,
    )
    cacheable = set(kv_cache_config.prefix_cacheable_group_ids)
    strides: dict[int, set[int]] = {}
    spans: dict[int, tuple[int, int]] = {}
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
        if int(pool.tag.rsplit(".g", 1)[1]) in cacheable:
            lo = pool.base_offset_bytes
            hi = lo + max(region.extent_end_bytes for region in pool.regions)
            if pool.storage_index in spans:
                prev_lo, prev_hi = spans[pool.storage_index]
                lo, hi = min(lo, prev_lo), max(hi, prev_hi)
            spans[pool.storage_index] = (lo, hi)
    result: dict[int, tuple[int, int, int]] = {}
    for index, values in strides.items():
        if len(values) != 1:
            raise ValueError(f"KV buffer {index} has several block strides {values}")
        stride = values.pop()
        result[index] = (stride, *spans.get(index, (0, 0)))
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
        if sizes and s == starts_src[-1] + sizes[-1] and d == starts_dst[-1] + sizes[-1]:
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


def _wait_all(futures: Sequence[Any]) -> None:
    """Waits without holding the GIL, then surfaces a transfer error."""
    while not all(_future_ready(f) for f in futures):
        time.sleep(0.0005)
    for future in futures:
        _future_wait(future)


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
    # The copy, once it has been handed to the copy thread.
    copy: Future[None] | None = None
    issued: float = 0.0
    done: float = 0.0
    # DMA ranges issued, over all buffers.
    ranges: int = 0


class TPUHostPrefixWorker:
    """Copies KV blocks between HBM and a host pool with tpu_sync DMA."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        cpu_capacity_bytes: int,
        host_block_bytes: int = 0,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.host_block_bytes = host_block_bytes
        self.num_cpu_blocks = num_host_blocks(
            kv_cache_config, cpu_capacity_bytes, host_block_bytes
        )
        self._kv_caches: Mapping[str, Any] = {}
        self._storages: list[HostStorage] = []
        self._managers: list[Any] = []
        self._metadata: SimpleCPUOffloadMetadata | None = None
        self._pending: list[_Transfer] = []
        self._copier = ThreadPoolExecutor(1, thread_name_prefix="host-kv-copy")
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
        spans = dsv41_block_spans(
            named_kv_caches=self._kv_caches,
            kv_cache_config=self.kv_cache_config,
            raw_tensors=raw_tensors,
            materialized=materialized,
        )
        self._storages = resolve_block_outer_storages(
            raw_tensors, spans, self.kv_cache_config.num_blocks, self.host_block_bytes
        )
        self._prefix_cacheable_bytes = sum(hi - lo for _, lo, hi in spans.values())
        # Nothing transfers before serving, and compilation needs the memory:
        # with the pool pinned first, both peaks add up (3,072-token prefill
        # steps went over a 900Gi pod with a 420 GiB pool).
        runner.after_warmup.append(self._pin_host_pool)

    def _pin_host_pool(self) -> None:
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
                    * storage.host_units_per_block,
                    raiden_worker_port=0,
                    raiden_controller_address=None,
                    worker_id=f"host-prefix-{os.getpid()}-{index}",
                    node_id=0,
                )
            )
        block_bytes = sum(s.host_block_bytes for s in self._storages)
        logger.info(
            "HOSTKV registered: %d host blocks x %d bytes = %.1f GiB in %.1f s; "
            "prefix-cacheable span %d bytes; buffers (shape, dtype, units per "
            "block, span offset, span units) %s",
            self.num_cpu_blocks,
            block_bytes,
            self.num_cpu_blocks * block_bytes / 2**30,
            time.monotonic() - started,
            self._prefix_cacheable_bytes,
            [
                (
                    tuple(s.tensor.shape),
                    str(s.tensor.dtype),
                    s.units_per_block,
                    s.offset_units,
                    s.host_units_per_block,
                )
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

        need_fence = [t for t in self._pending if t.fence is None]
        if need_fence:
            _enqueue_pool_writes([s.tensor for s in self._storages])
            event = _record_fence_event()
            for transfer in need_fence:
                transfer.fence = event
        still: list[_Transfer] = []
        for transfer in self._pending:
            if transfer.copy is None and _event_is_retired(transfer.fence):
                transfer.copy = self._copier.submit(self._copy, transfer)
            if transfer.copy is not None and transfer.copy.done():
                self._complete(transfer)
            else:
                still.append(transfer)
        self._pending = still

    def _drain(self) -> None:
        for transfer in self._pending:
            if transfer.copy is None:
                if transfer.fence is None:
                    from vllm_torchtpu.offload.raiden_connector import (
                        _enqueue_pool_writes,
                        _record_fence_event,
                    )

                    _enqueue_pool_writes([s.tensor for s in self._storages])
                    transfer.fence = _record_fence_event()
                transfer.fence.synchronize()
                transfer.copy = self._copier.submit(self._copy, transfer)
            self._complete(transfer)
        self._pending = []

    def _copy(self, transfer: _Transfer) -> None:
        """Runs a transfer's DMA, on the copy thread."""
        transfer.issued = time.monotonic()
        queued: deque[list[Any]] = deque()
        for first in range(0, len(transfer.gpu_blocks), _SLICE_BLOCKS):
            if len(queued) == 2:
                _wait_all(queued.popleft())
            queued.append(self._issue(transfer, slice(first, first + _SLICE_BLOCKS)))
        for futures in queued:
            _wait_all(futures)
        transfer.done = time.monotonic()

    def _issue(self, transfer: _Transfer, part: slice) -> list[Any]:
        futures = []
        for storage, manager in zip(self._storages, self._managers, strict=True):
            device, host, sizes = storage.ranges(
                transfer.gpu_blocks[part], transfer.cpu_blocks[part]
            )
            transfer.ranges += len(sizes)
            if transfer.is_store:
                futures.append(manager.d2h(device, host, sizes))
            else:
                futures.append(manager.h2d(host, device, sizes))
        return futures

    def _complete(self, transfer: _Transfer) -> None:
        transfer.copy.result()  # Waits, and surfaces a transfer error.
        block_bytes = sum(s.host_block_bytes for s in self._storages)
        nbytes = len(transfer.gpu_blocks) * block_bytes
        self._stats.add(
            transfer.is_store,
            len(transfer.gpu_blocks),
            transfer.ranges,
            nbytes,
            transfer.done - transfer.issued,
            transfer.done - transfer.created,
        )
        if _checksum_on():
            self._checksum(transfer)
        if transfer.is_store:
            self._completed_store_events[transfer.event_idx] = 1
        else:
            self._finished_load_events.append(transfer.event_idx)

    # -- checksum mode ---------------------------------------------------

    def _device_digest(self, block: int) -> str:
        """SHA-256 of a device block's host span, read through torch (not tpu_sync)."""
        digest = hashlib.sha256()
        for index, storage in enumerate(self._storages):
            base = self._checksum_index.get(index)
            if base is None:
                base = torch.arange(
                    storage.offset_units,
                    storage.offset_units + storage.host_units_per_block,
                    dtype=torch.int32,
                ).to(storage.tensor.device)
                self._checksum_index[index] = base
            first = block * storage.units_per_block
            rows = storage.tensor.index_select(0, base + first)
            digest.update(rows.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def _host_digest(self, block: int) -> str:
        digest = hashlib.sha256()
        for storage, manager in zip(self._storages, self._managers):
            span = storage.host_units_per_block
            for unit in range(block * span, (block + 1) * span):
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
        self.ranges = {True: 0, False: 0}
        self.bytes = {True: 0, False: 0}
        self.dma_s = {True: 0.0, False: 0.0}
        self.max_dma_s = {True: 0.0, False: 0.0}
        self.max_total_s = {True: 0.0, False: 0.0}

    def add(
        self,
        is_store: bool,
        blocks: int,
        ranges: int,
        nbytes: int,
        dma_s: float,
        total_s: float,
    ):
        self.n[is_store] += 1
        self.blocks[is_store] += blocks
        self.ranges[is_store] += ranges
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
                    f"dmas={self.ranges[is_store]} "
                    f"GB={self.bytes[is_store] / 1e9:.2f} "
                    f"GBps={self.bytes[is_store] / max(self.dma_s[is_store], 1e-9) / 1e9:.2f} "
                    f"max_dma_ms={self.max_dma_s[is_store] * 1e3:.1f} "
                    f"max_total_ms={self.max_total_s[is_store] * 1e3:.1f}"
                )
        logger.info("HOSTKV stats over %.0f s | %s", now - self._last, " | ".join(parts))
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
        cpu_capacity_bytes = int(extra.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES))
        world_size = vllm_config.parallel_config.world_size
        cpu_capacity_per_rank = int(
            extra.get("cpu_bytes_to_use_per_rank", cpu_capacity_bytes // world_size)
        )
        host_block_bytes = int(extra.get("host_block_bytes", 0))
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
                host_block_bytes=host_block_bytes,
            )
            logger.info(
                "HOSTKV scheduler: %d host blocks (%.1f GiB per engine, host block "
                "%s bytes), block %d tokens, hash block %d tokens, prefix-cacheable "
                "groups %s",
                self.scheduler_manager.num_cpu_blocks,
                cpu_capacity_per_rank / 2**30,
                host_block_bytes or "device",
                scheduler_block_size,
                hash_block_size,
                list(self.scheduler_manager.prefix_cacheable_group_ids),
            )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = TPUHostPrefixWorker(
                vllm_config, kv_cache_config, cpu_capacity_per_rank, host_block_bytes
            )

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        return None

    def register_runner(self, runner: Any) -> None:
        if self.worker_handler is not None:
            self.worker_handler.register_runner(runner)
