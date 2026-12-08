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
"""Connector wiring for the store-backed Raiden KV offload path.

`TPURaidenOffloadingConnector` subclasses vLLM's `OffloadingConnector` and
orchestrates controller-driven KV offloading via Raiden's C++ `KVCacheStore`.
Enable it via:

    --kv-transfer-config '{
        "kv_connector": "TPURaidenOffloadingConnector",
        "kv_connector_module_path": "vllm_torchtpu.offload.raiden_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": ...}
    }'

Core mechanisms:

- Save fence: Guarantees background store jobs read HBM only after the forward
  pass writing those KV blocks completes, without inducing device idle bubbles.
  Store jobs ship as `fence_job_ids`. Each rank enqueues KV pool writes
  asynchronously, records a TPU event covering them, and polls for device
  retirement across engine steps before acknowledging via `fenced_jobs`.
  The scheduler launches `save()` only after all ranks have acknowledged.

- Completion echoes: Terminal jobs discovered by the scheduler manager ship
  down to workers, which echo them back as `completed_jobs` / `finished_recving`
  to unblock waiting requests and maintain reference counting. Failed loads
  are also reported by request as `failed_recving`, so the scheduler
  recomputes or fails them, per `kv_load_failure_policy`. Block ids would
  be ambiguous here: each KV cache group numbers its blocks independently,
  and vLLM rejects block-level failures on multi-group layouts.

- Memory reuse (jobs_to_flush): Handled entirely scheduler-side. Fence-pending
  stores are cancelled before launching, while active transfers are drained
  synchronously before shipping metadata, preventing torn reads upon block reuse.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
    config as offloading_config_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    OffloadKey,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.kernels.raiden_staging import padded_row_bytes
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import contiguous_alloc, victim
from vllm_torchtpu.offload.metrics import (
    RaidenOffloadingConnectorStats,
    TPURaidenOffloadingPromMetrics,
    compute_load_tokens_by_source,
    split_external_hit,
)
from vllm_torchtpu.offload.raiden_staging import (
    StagedStepOutput,
    StagedTransferScheduler,
    StagingBuffer,
    kv_cache_config_leaves,
    layout_from_tensors,
    staging_hbm_reserve_bytes,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    HostStoreTuning,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    check_kv_leaves_registered,
    draft_kv_layer_names,
)
from vllm_torchtpu.offload.raiden_write_back import (
    WriteBackPolicy,
    WriteBackScheduler,
)
from vllm_torchtpu.offload.tier_classes import TieredOffloadingManager

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.v1.request import Request

logger = init_logger(__name__)


def _enqueue_pool_writes(pool_tensors: list[torch.Tensor]) -> None:
    """Asynchronously dispatches graph execution for KV pool buffers without blocking.

    Triggers compilation and submission of any deferred operations targeting the
    pool buffers so that subsequent stream events order behind them. Performs a
    non-blocking device synchronization (`wait=False`), which dispatches no new
    work when the writes are already enqueued.
    """
    from torch_tpu._internal import sync

    sync.synchronize(pool_tensors, wait=False)


def _record_fence_event() -> torch.Event:
    """Records a TPU stream event to track completion of enqueued device operations.

    The event orders after work already submitted to the stream, so callers
    enqueue the writes they need fenced (via `_enqueue_pool_writes`) before
    recording.
    """
    event = torch.tpu.Event()
    event.record()
    return event


def _event_is_retired(event: torch.Event) -> bool:
    """Non-blockingly verifies fence event completion and surfaces deferred errors.

    `event.query()` polls device status without blocking the host thread. Once
    execution terminates, calling `event.synchronize()` returns immediately and
    raises any deferred asynchronous runtime errors before acknowledging the fence.
    """
    if not event.query():
        return False
    event.synchronize()
    return True


@dataclass
class RaidenOffloadingConnectorMetadata(OffloadingConnectorMetadata):
    """Scheduler -> worker metadata.

    Transfers are controller-driven (load_jobs and store_jobs are empty);
    extra fields carry fence requests and completion echoes.
    """

    # Store jobs awaiting device fence from all ranks before launching save.
    fence_job_ids: set[int] = field(default_factory=set)
    # Completed store jobs to echo back to the scheduler state machine.
    finished_store_job_ids: list[int] = field(default_factory=list)
    # Completed load jobs (job_id -> req_id) to echo back and unblock requests.
    finished_load_jobs: dict[int, str] = field(default_factory=dict)
    # Requests whose load failed, a subset of finished_load_jobs' values,
    # reported as failed_recving; the scheduler recomputes or fails them per
    # kv_load_failure_policy.
    failed_load_req_ids: set[str] = field(default_factory=set)
    # Staged offload (`raiden_staging`) only. Part id -> (device blocks,
    # staging rows) to pack before recording the save fence of that part
    # (its id is in fence_job_ids).
    staging_packs: dict[int, tuple[list[int], list[int]]] = field(default_factory=dict)
    # Part id -> (staging rows, device blocks) of landed loads to unpack;
    # acknowledged as `unpacked_jobs` once retired.
    staging_unpacks: dict[int, tuple[list[int], list[int]]] = field(
        default_factory=dict
    )
    # Part id -> (device blocks, staging rows) to pack in start_load_kv, before
    # this step's forward overwrites the blocks (write-back late_store); their
    # ids are in fence_job_ids too.
    staging_urgent_packs: dict[int, tuple[list[int], list[int]]] = field(
        default_factory=dict
    )
    # VLLM_TPU_OFFLOAD_FP4 (offload/fp4.py): (pool block, staging slot) to quantize and
    # (staging slot, pool block) to dequantize at start_load_kv, before the forward;
    # every worker acknowledges fp4_token once both have retired.
    fp4_quant: list[tuple[int, int]] = field(default_factory=list)
    fp4_dequant: list[tuple[int, int]] = field(default_factory=list)
    fp4_token: int = -1


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)
    # Staged offload: per-rank acks of retired unpacks, by part id.
    unpacked_jobs: dict[int, int] = field(default_factory=dict)
    # VLLM_TPU_OFFLOAD_FP4: fp4_token -> ranks whose transcode for it has retired.
    fp4_done: dict[int, int] = field(default_factory=dict)

    def aggregate(self, other):
        assert isinstance(other, RaidenOffloadingWorkerMetadata)
        merged_completed = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged_completed[job_id] = merged_completed.get(job_id, 0) + v
        merged_fenced = dict(self.fenced_jobs)
        for job_id, v in other.fenced_jobs.items():
            merged_fenced[job_id] = merged_fenced.get(job_id, 0) + v
        merged_unpacked = dict(self.unpacked_jobs)
        for job_id, v in other.unpacked_jobs.items():
            merged_unpacked[job_id] = merged_unpacked.get(job_id, 0) + v
        merged_fp4 = dict(self.fp4_done)
        for token, v in other.fp4_done.items():
            merged_fp4[token] = merged_fp4.get(token, 0) + v
        # completed_jobs and transfer_stats are inherited from vLLM base dataclass.
        return RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=merged_completed,
            # pyrefly: ignore[unexpected-keyword]
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
            fenced_jobs=merged_fenced,
            unpacked_jobs=merged_unpacked,
            fp4_done=merged_fp4,
        )


@dataclass
class _ParkedStore:
    """A store job parked until every worker rank acknowledges the device fence."""

    keys: list[OffloadKey]
    device_block_ids: list[int]
    acks: int = 0


def _planned_region_storages(
    kv_cache_config: KVCacheConfig,
    kv_caches: Mapping[str, torch.Tensor | list[torch.Tensor]],
) -> tuple[dict[int, tuple[torch.UntypedStorage, torch.device]], list[set[int]]]:
    """The pool storages keyed by the region the model's plan gives their
    layers (``layer_to_pool_index``), in region order, and each group's region
    set. Fails when a layer's tensors sit outside its planned region's storage
    or two regions share one."""
    from vllm_torchtpu.kv_cache_materializer import layer_to_pool_index

    index = layer_to_pool_index(kv_cache_config)
    by_region: dict[int, tuple[torch.UntypedStorage, torch.device]] = {}
    unplanned: list[tuple[str, torch.UntypedStorage]] = []
    for name, layer_kv_cache in kv_caches.items():
        state_tensors = (
            [layer_kv_cache]
            if isinstance(layer_kv_cache, torch.Tensor)
            else layer_kv_cache
        )
        for tensor in state_tensors:
            storage = tensor.untyped_storage()
            if name not in index:
                unplanned.append((name, storage))
                continue
            region = index[name]
            seen = by_region.setdefault(region, (storage, tensor.device))
            assert seen[0].data_ptr() == storage.data_ptr(), (
                f"host tier classes: layer {name} is planned in pool region "
                f"{region} but its tensor sits in another storage"
            )
    ptrs = [storage.data_ptr() for storage, _ in by_region.values()]
    assert len(set(ptrs)) == len(ptrs), (
        "host tier classes: two planned pool regions share one storage"
    )
    assert sorted(by_region) == list(range(len(by_region))), sorted(by_region)
    for name, storage in unplanned:
        # A layer that shares another's cache: it must sit in a region.
        assert storage.data_ptr() in ptrs, (
            f"host tier classes: layer {name} is outside every planned region"
        )
    group_regions = [
        {index[name] for name in group.layer_names}
        for group in kv_cache_config.kv_cache_groups
    ]
    return {r: by_region[r] for r in sorted(by_region)}, group_regions


def _region_tensor(kv_caches, storage) -> torch.Tensor:
    """The model's own typed tensor spanning the whole of ``storage`` (the raw region
    tensor the cache kernels write in place), not a view of another dtype."""
    for layer_kv_cache in kv_caches.values():
        tensors = (
            [layer_kv_cache]
            if isinstance(layer_kv_cache, torch.Tensor)
            else layer_kv_cache
        )
        for t in tensors:
            if (
                t.untyped_storage().data_ptr() == storage.data_ptr()
                and t.storage_offset() == 0
                and t.numel() * t.element_size() == storage.nbytes()
                and t.is_contiguous()
            ):
                return t
    raise ValueError(
        "VLLM_TPU_OFFLOAD_FP4: no layer tensor spans a whole main-KV region storage"
    )


def _build_fp4_transcoder(
    kv_cache_config,
    kv_caches,
    pool_storages,
    group_regions,
    num_blocks,
    kind="main",
    hooks=None,
):
    """VLLM_TPU_OFFLOAD_FP4: this worker's regions of the groups the plan calls
    ``kind`` (``main``; ``gdn`` with VLLM_TPU_OFFLOAD_FP4_GDN) as the model's typed
    region tensors, with one staging buffer each; registered for
    raiden_store._tier_worker."""
    from vllm_torchtpu.offload import fp4
    from vllm_torchtpu.offload.model_hooks import get_default_offload_hooks

    if hooks is None:
        hooks = get_default_offload_hooks()
    if hooks is None:
        raise ValueError("VLLM_TPU_OFFLOAD_FP4: no model offload hooks registered")
    tier_group_kind = hooks.tier_group_kind

    regions: set[int] = set()
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        names = list(group.layer_names)
        if not names:
            continue  # a group with no layers on this pipeline stage
        if tier_group_kind(group.kv_cache_spec, names) == kind:
            regions.update(group_regions[gid])
            if kind == "gdn":
                # The GDN transform reads every row as FP32 words
                # (fp4.quantize_gdn_pages).
                gdn_conv_dtype = hooks.gdn_conv_state_dtype

                dtypes = tuple(getattr(group.kv_cache_spec, "dtypes", ()))
                if (
                    gdn_conv_dtype != torch.float32
                    or len(dtypes) < 2
                    or dtypes[1] != torch.float32
                ):
                    raise ValueError(
                        "VLLM_TPU_OFFLOAD_FP4_GDN needs FP32 GDN state (conv "
                        f"{gdn_conv_dtype}, spec dtypes {dtypes})"
                    )
    pools: dict[int, torch.Tensor] = {}
    page = None
    for r in sorted(regions):
        storage, _ = pool_storages[r]
        page = storage.nbytes() // num_blocks
        fp4.page_rows(page)  # validates the page geometry
        pools[r] = _region_tensor(kv_caches, storage)
    if page is None:
        page = kv_cache_config.kv_cache_groups[0].kv_cache_spec.page_size_bytes
    first, slots = fp4.configured_slot_layout()[kind]
    t = fp4.Fp4Transcoder(pools, page, slots, kind=kind, offset=first)
    fp4.set_transcoder(t, kind)
    logger.info(
        "offload fp4 %s: regions %s, %d staging slots each (ids %d..%d, %.2f GB), FP4 "
        "page %d B of a %d B page, pools %s",
        kind,
        sorted(regions),
        t.slots,
        first,
        first + t.slots - 1,
        t.staging_bytes / 1e9,
        t.row_bytes,
        page,
        {r: f"{tuple(p.shape)} {p.dtype}" for r, p in pools.items()},
    )
    return t


def divergent_hits_restore_state(
    kv_cache_config: KVCacheConfig, offloaded_group_ids: Iterable[int]
) -> bool:
    """Whether every load from this host tier restores every prefix-cacheable
    recurrent-state (Mamba/GDN/PLE) group at its ending boundary
    (``VLLM_TPU_OFFLOAD_DIVERGENT_HITS``)."""
    state = {
        gid
        for gid, group in enumerate(kv_cache_config.kv_cache_groups)
        if group.kv_cache_spec.prefix_cacheable
        and isinstance(group.kv_cache_spec, MambaSpec)
    }
    return bool(state) and state <= set(offloaded_group_ids)


# -- Asynchronous victim evict-ahead (VLLM_TPU_OFFLOAD_VICTIM_ASYNC; 0 = off) --
#
# The victim policy stores a block when BlockPool.get_new_blocks evicts it and
# hands that block to its new owner in the same schedule pass, so the store must
# drain before the pass's metadata ships (_store_victims). With the knob set to
# N > 0, the scheduler also evicts ahead: after the pass's own victims drain, it
# takes up to N cached blocks from the head of each pool's free queue, removes
# them from the free queue and prefix cache, submits their store job without
# waiting, and parks them out of the free queue until the manager reports the
# job terminal. Parked blocks still count as free; an allocation needing more
# blocks than the free queue holds drains this pool's parked jobs oldest-first.

_VASYNC: _VictimAsync | None = None


def _patch_block_pool_victim_async() -> None:
    """Wrap ``BlockPool.get_new_blocks`` and ``BlockPool.get_num_free_blocks``
    at class level; inert unless a ``_VictimAsync`` is active. Installed after
    ``victim.patch_block_pool_victims`` so its allocation window and victim
    recording stay inside this wrapper. Idempotent."""
    from vllm.v1.core.block_pool import BlockPool

    victim.patch_block_pool_victims()
    if BlockPool.__dict__.get("_tpu_vasync_patch", False):
        return
    orig_get = BlockPool.get_new_blocks
    orig_free = BlockPool.get_num_free_blocks

    def get_new_blocks(self, num_blocks):
        vasync = _VASYNC
        if vasync is None:
            return orig_get(self, num_blocks)
        vasync.before_alloc(self, num_blocks)
        seen = len(vasync.tap.pending)
        out = orig_get(self, num_blocks)
        if len(vasync.tap.pending) > seen:
            # This pool evicts blocks the policy stores: evict ahead on it.
            vasync.pools.setdefault(id(self), self)
        return out

    def get_num_free_blocks(self):
        vasync = _VASYNC
        n = orig_free(self)
        return n if vasync is None else n + vasync.parked_blocks(self)

    BlockPool.get_new_blocks = get_new_blocks
    BlockPool.get_num_free_blocks = get_num_free_blocks
    BlockPool._tpu_vasync_patch = True


@dataclass
class _ParkedVictims:
    """Source blocks of one asynchronous victim store job, held out of the
    free queue and prefix cache until the job is terminal."""

    pool: Any
    blocks: list[Any]
    queued_at: float


class _VictimAsync:
    """``VLLM_TPU_OFFLOAD_VICTIM_ASYNC`` state of one scheduler connector
    (EngineCore process; scheduler thread is the sole caller)."""

    def __init__(self, sched: TPURaidenOffloadingScheduler, reserve: int):
        self.sched = sched
        self.reserve = reserve
        self.tap = sched._victim_tap
        self.fatal = bool(sched.__dict__.get("_fatal_drain", False))
        # Pools whose allocations evicted a block the policy stores.
        self.pools: dict[int, Any] = {}
        # job_id -> parked blocks, in submission order.
        self.parked: dict[int, _ParkedVictims] = {}
        self.count: dict[int, int] = {}
        # Records of other jobs a reclaim polled before build_connector_meta;
        # the next poll_finished_jobs returns them first.
        self.stash: list[Any] = []
        # Jobs a timed-out drain gave up (single store only): their late
        # records are dropped, never echoed.
        self.abandoned: set[int] = set()
        self.reclaimed_at: int | None = None
        manager = sched._raiden_manager
        self._poll = manager.poll_finished_jobs
        self._drain = manager.drain_jobs
        # Route every poll through _route so parked victim jobs release their
        # blocks and never reach workers (update_connector_output does not
        # track victim job IDs).
        manager.poll_finished_jobs = self.poll_finished_jobs

    def parked_blocks(self, pool: Any) -> int:
        return self.count.get(id(pool), 0)

    def _tel(self, name: str, n: int = 1) -> None:
        tel = self.sched.telemetry
        tel[name] = tel.get(name, 0) + n

    def _release(self, rec: _ParkedVictims, success: bool) -> None:
        pool = rec.pool
        self.count[id(pool)] -= len(rec.blocks)
        pool.free_block_queue.prepend_n(rec.blocks)
        self._tel("victim_async_done" if success else "victim_async_failed")
        self._tel("victim_async_released_blocks", len(rec.blocks))
        self._tel(
            "victim_async_park_us", int((time.perf_counter() - rec.queued_at) * 1e6)
        )

    def _route(self, finished: list[Any]) -> list[Any]:
        """Release blocks of every parked job in ``finished``; return the rest."""
        rest = []
        for f in finished:
            rec = self.parked.pop(f.job_id, None)
            if rec is not None:
                self._release(rec, f.success)
            elif f.job_id in self.abandoned:
                self.abandoned.discard(f.job_id)
            else:
                rest.append(f)
        return rest

    def poll_finished_jobs(self) -> list[Any]:
        out = self.stash + self._route(self._poll())
        self.stash = []
        return out

    def reclaim(self) -> None:
        """Non-blocking: release blocks of parked jobs already terminal."""
        if self.parked:
            self.stash.extend(self._route(self._poll()))

    def before_alloc(self, pool: Any, num_blocks: int) -> None:
        if self.parked and self.reclaimed_at != self.tap.step:
            # Once per pass, before its first allocation.
            self.reclaimed_at = self.tap.step
            self.reclaim()
        queue = pool.free_block_queue
        if num_blocks <= queue.num_free_blocks or not self.count.get(id(pool), 0):
            return
        # The free queue would run dry: synchronously drain this pool's parked
        # jobs, oldest first, until the queue covers the allocation.
        self.reclaim()
        t0 = time.perf_counter()
        for job_id in [j for j, r in self.parked.items() if r.pool is pool]:
            if num_blocks <= queue.num_free_blocks:
                break
            if job_id not in self.parked:
                continue
            done = self._drain({job_id})
            finished = [f for f in done if f.job_id == job_id]
            if not finished and self.fatal:
                # The blocks stay parked: the engine stops.
                raise RuntimeError(
                    "TPURaidenOffloadingConnector: parked victim store job "
                    f"{job_id} ({len(self.parked[job_id].blocks)} blocks) did not "
                    "finish within the drain timeout; its source blocks are about to "
                    "be reused under a live transfer, so the engine stops before they "
                    "return to the free queue (VLLM_TPU_OFFLOAD_VICTIM_ASYNC). Rerun."
                )
            rec = self.parked.pop(job_id)
            if not finished:
                # Without tier classes a timed-out drain poisons the job so it
                # finalizes as a failure and publishes nothing.
                self.abandoned.add(job_id)
            self._release(rec, bool(finished) and finished[0].success)
            self._tel("victim_async_fallback_jobs")
        self._tel("victim_async_fallbacks")
        self._tel("victim_async_fallback_us", int((time.perf_counter() - t0) * 1e6))

    def top_up(self, step: int) -> None:
        """Evict ahead: park eligible cached blocks from the head of each
        pool's free queue and store them asynchronously until ``reserve``
        leading/parked blocks need no store when allocated."""
        from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id

        t0 = time.perf_counter()
        sched = self.sched
        manager = sched._raiden_manager
        min_age, groups = sched._victim_min_age, sched._victim_groups
        freed_at = self.tap.freed_at
        tracker = sched.__dict__.get("_superseded_tracker")
        for pool in list(self.pools.values()):
            queue = pool.free_block_queue
            watched = getattr(pool, "_reuse_watchers", None) or {}
            have = self.count.get(id(pool), 0)
            take: list[Any] = []
            keys: list[OffloadKey] = []
            seen: set[OffloadKey] = set()
            tail = queue.fake_free_list_tail
            block = queue.fake_free_list_head.next_free_block
            # Every block walked needs no store when allocated: it stays (as it
            # needs none) or is parked and returns hashless.
            while block is not None and block is not tail and have < self.reserve:
                have += 1
                block_hash = block.block_hash
                if block_hash is None or block.is_null or block.block_id in watched:
                    # Hashless (nothing to store), or readable until reused
                    # (unpin_blocks): leave where it is.
                    block = block.next_free_block
                    continue
                group = get_group_id(block_hash)
                freed = freed_at.get(block.block_id)
                if group not in groups or freed is None or step - freed < min_age:
                    # Not stored when an allocation evicts it either
                    # (victim.select_victims): leave where it is.
                    block = block.next_free_block
                    continue
                key = make_offload_key(get_block_hash(block_hash), group)
                if key not in seen:
                    seen.add(key)
                    take.append(block)
                    keys.append(key)
                block = block.next_free_block
            if not take:
                continue
            for block in take:
                queue.remove(block)
                # Outside an allocation the victim hook records nothing.
                pool._maybe_evict_cached_block(block)
            self._tel("victim_async_seen", len(take))
            if tracker is not None:
                kept_pairs, ck_skipped = tracker.filter_victims(
                    [(k, b.block_id) for k, b in zip(keys, take)]
                )
                if ck_skipped:
                    self._tel("ck_skip_superseded", ck_skipped)
                kept_keys = {k for k, _ in kept_pairs}
                to_prepare = [k for k in keys if k in kept_keys]
            else:
                to_prepare = keys
            want = (
                set(manager.prepare_victim_store(to_prepare)) if to_prepare else set()
            )
            store = [(k, b) for k, b in zip(keys, take) if k in want]
            idle = [b for k, b in zip(keys, take) if k not in want]
            resident_count = len(to_prepare) - len(store)
            if idle:
                # Already on the host (or superseded-skipped): nothing to wait
                # for; return hashless blocks to the free-queue head.
                queue.prepend_n(idle)
            if resident_count:
                self._tel("victim_async_resident", resident_count)
            if store:
                job_id = sched._generate_job_id()
                manager.submit_store_job(
                    job_id, [k for k, _ in store], [b.block_id for _, b in store]
                )
                self.parked[job_id] = _ParkedVictims(
                    pool, [b for _, b in store], time.perf_counter()
                )
                self.count[id(pool)] = self.count.get(id(pool), 0) + len(store)
                self._tel("victim_async_stores")
                self._tel("victim_async_store_keys", len(store))
        self._tel("victim_async_topup_us", int((time.perf_counter() - t0) * 1e6))

    def telemetry(self) -> str:
        return (
            f"victim_async_parked={sum(self.count.values())} "
            f"victim_async_jobs={len(self.parked)} "
            f"victim_async_reserve={self.reserve}"
        )

    def deactivate(self) -> None:
        global _VASYNC
        if _VASYNC is self:
            _VASYNC = None


class TPURaidenOffloadingScheduler(OffloadingConnectorScheduler):
    """Scheduler for the store-backed offload path.

    Strips per-rank transfer jobs and orchestrates the store engine directly
    via RaidenOffloadingManager.
    """

    # Unstaged unless the connector config asks for staging, write-through
    # unless it asks for write-back (class defaults also cover instances built
    # without __init__).
    _staged: StagedTransferScheduler | None = None
    _write_back: WriteBackScheduler | None = None
    _host_store: HostStoreTuning = HostStoreTuning()
    # `HostStoreTuning.lru_refresh` == 2: refresh a finished request's chain.
    _lru_refresh_on_finish = False
    # `HostStoreTuning.staged_rescue` with staging rows: per-part flushes.
    _staged_rescue = False
    # late_store only: blocks the pool hands out between two connector metas.
    _fresh_block_ids: set[int] | None = None

    def __init__(
        self,
        spec: TPURaidenStoreOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(spec, vllm_config, kv_cache_config)
        if self.config.sync_load_budget_bytes:
            raise ValueError(
                "TPURaidenOffloadingConnector does not support "
                "sync_load_budget_bytes: its loads always complete asynchronously."
            )
        assert isinstance(
            self.manager, (RaidenOffloadingManager, TieredOffloadingManager)
        )
        self._raiden_manager: RaidenOffloadingManager | TieredOffloadingManager = (
            self.manager
        )
        self._fence_pending: dict[int, _ParkedStore] = {}
        # With the tier classes a drain that times out stops the engine: the
        # source blocks are about to be reused under a live DMA, and a save
        # that lands later would publish their new bytes under the old hash.
        self._fatal_drain = isinstance(self.manager, TieredOffloadingManager)
        # VLLM_TPU_OFFLOAD_DIVERGENT_HITS: every tier load restores the state
        # groups at its boundary (read by supports_divergent_local_hybrid_hits).
        self._restores_state = divergent_hits_restore_state(
            kv_cache_config, [g.group_idx for g in self.config.kv_group_configs]
        )
        policy = WriteBackPolicy.from_extra_config(spec.extra_config or {})
        if policy is not None:
            if self._sliding_window_groups:
                # Write-back hides num_scheduled_tokens from the base, so
                # next_stored_chunk_idx stays put while a request runs, and
                # the base _update_req_states would rescan every running and
                # held request's sliding-window blocks from it in each step
                # that allocates a block.
                raise NotImplementedError(
                    "TPURaidenOffloadingConnector: store_policy write_back does "
                    "not support offloaded sliding-window or Mamba KV cache "
                    "groups"
                )
            self._write_back = WriteBackScheduler(
                policy,
                self._req_status,
                self._raiden_manager,
                self.config.blocks_per_chunk,
                on_flush=self._touch_on_flush,
            )
        self._host_store = HostStoreTuning.from_extra_config(spec.extra_config or {})
        if victim.host_tier_policy() == "victim":
            if self._write_back is not None:
                raise ValueError(
                    "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_POLICY=victim "
                    "cannot be combined with store_policy='write_back'"
                )
            self._enable_victim_policy(spec, vllm_config)
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE:
            self._enable_exclusive_restore()
        if tpu_envs.VLLM_TPU_OFFLOAD_VICTIM_ASYNC:
            self._enable_victim_async(tpu_envs.VLLM_TPU_OFFLOAD_VICTIM_ASYNC)
        self._superseded_tracker: victim.SupersededCheckpointTracker | None = None
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED:
            self._superseded_tracker = victim.SupersededCheckpointTracker()
            logger.info(
                "TPURaidenOffloadingConnector: superseded turn checkpoint skip "
                "enabled (VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED=1, victim=%s)",
                bool(self.__dict__.get("_victim", False)),
            )
        # VLLM_TPU_OFFLOAD_FP4 (offload/fp4.py): per step a token; the step's victim
        # main-class stores (saved once every worker acknowledged their quantize) and
        # the slots its dequantizes free.
        self._fp4 = bool(tpu_envs.VLLM_TPU_OFFLOAD_FP4) and isinstance(
            self.manager, TieredOffloadingManager
        )
        self._fp4_token = 0
        self._fp4_pending: dict[int, dict] = {}
        self._fp4_victim_jobs: set[int] = set()
        self._fp4_step_quant: list[tuple[int, int]] = []
        self._fp4_step_victims: list[tuple[int, list[OffloadKey], list[int]]] = []
        # Pool blocks with a quantize not yet acknowledged by every worker. A load
        # into one of them waits (the load's DMA is not ordered with the stream and
        # would land before the quantize reads the victim's main KV; the classes
        # share pool regions).
        self._fp4_busy: Counter[int] = Counter()
        self._fp4_deferred_loads: list[tuple] = []
        self._lru_refresh_on_finish = self._host_store.lru_refresh >= 2
        if self._host_store.lru_refresh:
            logger.info(
                "TPURaidenOffloadingConnector: lru_refresh=%d (refresh resident "
                "keys on store: %s, on request finish: %s)",
                self._host_store.lru_refresh,
                self._host_store.lru_refresh >= 1,
                self._lru_refresh_on_finish,
            )
        # Staged multi-shape offload: the scheduler owns the staging rows.
        staging_blocks = spec.staging_blocks
        # Per-part flushes of staged stores; needs the pool's fresh blocks.
        self._staged_rescue = self._host_store.staged_rescue and bool(staging_blocks)
        if staging_blocks:
            # The scheduler's KV cache config is flattened (no per-array
            # pages), so the row size for the stats is the mean per-rank
            # payload the host pool was sized with.
            row_bytes = padded_row_bytes(
                spec.bytes_per_block_all_ranks // spec.world_size
            )
            self._staged = StagedTransferScheduler(
                self._raiden_manager,
                staging_blocks,
                self.config.num_workers,
                row_bytes=row_bytes,
                rescue_split=self._staged_rescue
                and self._host_store.staged_rescue_split,
            )
            logger.info(
                "TPURaidenOffloadingConnector: staged offload on (scheduler): "
                "%d staging rows of ~%d bytes per rank, parts of <= %d blocks; "
                "transfer stats every 60 s; staged rescue %s (split %s)",
                staging_blocks,
                row_bytes,
                self._staged.max_part_rows,
                self._staged_rescue,
                self._staged.rescue_split,
            )

    @property
    def restores_state_with_every_load(self) -> bool:
        """Every tier load restores each state group at its boundary."""
        return bool(self.__dict__.get("_restores_state", False))

    def host_resident_tokens(self, request: Request, num_local_tokens: int) -> int:
        """Prompt tokens past ``num_local_tokens`` that every offloaded group
        holds in the host pool, as a load lookup would find them.

        An estimate that changes nothing: no pins, no lookup events, no
        request state. A full-attention group counts its run of resident
        chunks from the chunk the local hit ends in. A group that keeps a
        window (sliding window, Mamba state) needs the window of chunks that
        ends at the boundary, and the boundary moves down until every such
        group has it. The trailing chunk of an EAGLE/MTP group does not count,
        and no partial tail is looked up.
        """
        manager = self._raiden_manager
        hashes = request.block_hashes
        groups = self.config.kv_group_configs
        # The last prompt token is always computed.
        end = request.num_tokens - 1
        if self._sliding_window_groups and self._mamba_align_size is not None:
            end -= end % self._mamba_align_size

        def keys(group, first: int, stop: int) -> list[OffloadKey]:
            step = group.hashes_per_chunk
            return [
                make_offload_key(hashes[(chunk + 1) * step - 1], group.group_idx)
                for chunk in range(first, stop)
            ]

        for group in groups:
            if group.sliding_window_size_in_chunks is not None:
                continue
            tpc = group.tokens_per_chunk
            first = num_local_tokens // tpc
            stop = min(end // tpc, len(hashes) // group.hashes_per_chunk)
            run = manager.host_resident_prefix(keys(group, first, stop))
            if group.is_eagle_group:
                run = max(run - 1, 0)
            end = min(end, (first + run) * tpc)
            if end <= num_local_tokens:
                return 0
        windowed = [g for g in groups if g.sliding_window_size_in_chunks is not None]
        moved = True
        while moved:
            moved = False
            for group in windowed:
                tpc = group.tokens_per_chunk
                window = group.sliding_window_size_in_chunks
                stop = end // tpc
                while stop * tpc > num_local_tokens:
                    want = keys(group, max(stop - window, 0), stop)
                    if manager.host_resident_prefix(want) == len(want):
                        break
                    stop -= 1
                if stop * tpc < end:
                    end = stop * tpc
                    moved = True
                if end <= num_local_tokens:
                    return 0
        return end - num_local_tokens

    @property
    def telemetry(self) -> dict[str, int]:
        return self.__dict__.setdefault("_telemetry", {})

    def telemetry_line(self) -> str:
        counters = " ".join(f"{k}={v}" for k, v in self.telemetry.items())
        line = (
            f"offload-tier telemetry: {counters} "
            f"fence_pending={len(self._fence_pending)}"
        )
        manager = self.__dict__.get("_raiden_manager")
        if isinstance(manager, TieredOffloadingManager):
            line += " " + manager.telemetry_line()
            if manager.fp4_class is not None:
                counts = " ".join(f"{k}={v}" for k, v in manager.fp4_counts.items())
                free = " ".join(
                    f"free_slots{'' if k == 'main' else '_' + k}={v}"
                    for k, v in manager.fp4_free_by_kind().items()
                )
                line += (
                    f" fp4[{counts} {free} "
                    f"pending_tokens={len(self.__dict__.get('_fp4_pending', {}))}]"
                )
        if self.__dict__.get("_excl", False) and manager is not None:
            stats = manager.excl_stats()
            if isinstance(stats, dict):
                stats = [stats]
            totals = {
                k: sum(s[k] for s in stats)
                for k in ("calls", "asked", "evicted", "abandoned", "discarded")
            }
            line += " excl_restore=" + ",".join(f"{k}:{v}" for k, v in totals.items())
        vasync = self.__dict__.get("_vasync")
        if vasync is not None:
            line += " " + vasync.telemetry()
        return line

    # -- victim policy (VLLM_TPU_OFFLOAD_TIER_POLICY=victim; offload/victim.py) --

    def _enable_victim_policy(self, spec, vllm_config) -> None:
        if int(getattr(spec, "blocks_per_chunk", 1)) != 1:
            raise ValueError(
                f"{victim.POLICY_ENV}=victim stores evicted blocks one key per "
                f"block; blocks_per_chunk={spec.blocks_per_chunk} is not supported"
            )
        pp = int(getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) or 1)
        # Young-block guard: the scheduler keeps at most PP batches in flight
        # (plus one under async scheduling), so a block freed this many steps
        # ago has no write pending on any stage.
        self._victim_min_age = pp + 2
        self._victim_groups = {g.group_idx for g in self.config.kv_group_configs}
        self._victim_tap = victim.VictimTap()
        victim.activate(self._victim_tap)
        self._raiden_manager.set_victim_mode(True)
        self._victim = True
        logger.info(
            "TPURaidenOffloadingConnector: host-tier policy victim (store on HBM "
            "eviction, keep on load); groups %s, young-block guard %d steps",
            sorted(self._victim_groups),
            self._victim_min_age,
        )

    def _enable_exclusive_restore(self) -> None:
        """``VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE``: a landed load's host copy is
        evicted. Only with the victim policy, which stores the block again
        when HBM evicts it; write-through would never store it back."""
        if not self.__dict__.get("_victim", False):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE "
                f"needs {victim.POLICY_ENV}=victim (the host tier stores a block "
                "again only when HBM evicts it)"
            )
        manager = self._raiden_manager
        manager.set_exclusive_restore(True)
        self._excl = True
        logger.info(
            "TPURaidenOffloadingConnector: host-tier exclusive restore on (a "
            "landed load's host copy is evicted with KVCacheStore.evict; HBM "
            "eviction stores it again); %s",
            "classes " + ",".join(c.name for c in manager.classes)
            if isinstance(manager, TieredOffloadingManager)
            else "single store",
        )

    def _enable_victim_async(self, reserve: int) -> None:
        """``VLLM_TPU_OFFLOAD_VICTIM_ASYNC=N``: evict ahead up to ``N`` blocks
        per pool and store them asynchronously (see ``_VictimAsync``)."""
        global _VASYNC
        if not self.__dict__.get("_victim", False):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_VICTIM_ASYNC needs "
                f"{victim.POLICY_ENV}=victim (it stores the blocks HBM evicts)"
            )
        if _VASYNC is not None and _VASYNC.sched is not self:
            raise RuntimeError(
                "a VLLM_TPU_OFFLOAD_VICTIM_ASYNC scheduler is already active"
            )
        _patch_block_pool_victim_async()
        self._vasync = _VictimAsync(self, reserve)
        _VASYNC = self._vasync
        logger.info(
            "TPURaidenOffloadingConnector: victim stores asynchronous (evict ahead "
            "up to %d blocks per pool, parked out of the free queue until each "
            "store job is terminal; an allocation the free queue cannot hold drains "
            "them first); %s",
            reserve,
            "drain timeout fatal" if self._vasync.fatal else "drain timeout poisons",
        )

    def _store_victims(self) -> None:
        """Store this step's evicted blocks and drain them before the step's
        metadata ships, so the new owners' forward passes cannot overwrite a
        block before its bytes reach the host."""
        tap = self._victim_tap
        keep, counts = victim.select_victims(
            tap.take(), tap.step, self._victim_min_age, self._victim_groups
        )
        tel = self.telemetry
        for name, n in counts.items():
            tel[name] = tel.get(name, 0) + n
        if keep:
            tracker = self.__dict__.get("_superseded_tracker")
            if tracker is not None:
                keep, ck_skipped = tracker.filter_victims(keep)
                if ck_skipped:
                    tel["ck_skip_superseded"] = (
                        tel.get("ck_skip_superseded", 0) + ck_skipped
                    )
        if keep:
            manager = self._raiden_manager
            source = dict(keep)
            keys = manager.prepare_victim_store([k for k, _ in keep])
            tel["victim_resident"] = (
                tel.get("victim_resident", 0) + len(keep) - len(keys)
            )
            if keys and self.__dict__.get("_fp4", False):
                # The FP4 classes go through staging: quantized by the workers at
                # this step's start_load_kv (before the new owners' forward), saved
                # from the slots once acknowledged; no drain for them. One job a
                # kind (main; gdn with VLLM_TPU_OFFLOAD_FP4_GDN), each with its own
                # slot pool.
                assert isinstance(manager, TieredOffloadingManager)
                by_kind: dict[str, list[OffloadKey]] = {}
                rest = []
                for k in keys:
                    kind = manager.fp4_kind_of(k)
                    if kind is None:
                        rest.append(k)
                    else:
                        by_kind.setdefault(kind, []).append(k)
                keys = rest
                for kind, ks4 in by_kind.items():
                    sfx = "" if kind == "main" else f"_{kind}"
                    job4 = self._generate_job_id()
                    blocks4 = [source[k] for k in ks4]
                    slots = manager.fp4_bind_store(job4, ks4)
                    if slots is None:
                        manager.on_store_job_cancelled(ks4)
                        name = "fp4_victim_no_slot" + sfx
                        tel[name] = tel.get(name, 0) + len(ks4)
                    else:
                        self._fp4_step_quant.extend(zip(blocks4, slots))
                        self._fp4_step_victims.append((job4, ks4, blocks4))
                        name = "fp4_victim_keys" + sfx
                        tel[name] = tel.get(name, 0) + len(ks4)
            if keys:
                job_id = self._generate_job_id()
                t0 = time.perf_counter()
                manager.submit_store_job(job_id, keys, [source[k] for k in keys])
                done = manager.drain_jobs({job_id})
                if self.__dict__.get("_fatal_drain", False) and not any(
                    f.job_id == job_id for f in done
                ):
                    raise RuntimeError(
                        f"TPURaidenOffloadingConnector: victim store job {job_id} "
                        f"({len(keys)} keys) did not finish within the drain timeout; "
                        "its source blocks are about to be reused under a live "
                        "transfer, so the engine stops before this step's metadata "
                        "ships (VLLM_TPU_OFFLOAD_TIER_CLASSES). Rerun."
                    )
                tel["victim_drain_us"] = tel.get("victim_drain_us", 0) + int(
                    (time.perf_counter() - t0) * 1e6
                )
                ok = any(f.job_id == job_id and f.success for f in done)
                tel["victim_stores" if ok else "victim_store_failed"] = (
                    tel.get("victim_stores" if ok else "victim_store_failed", 0) + 1
                )
                if ok:
                    tel["victim_store_keys"] = tel.get("victim_store_keys", 0) + len(
                        keys
                    )
                    # Per KV cache group, so the telemetry line shows which
                    # groups (attention blocks or recurrent checkpoints) fill
                    # the tier.
                    for group, n in sorted(
                        Counter(get_offload_group_idx(k) for k in keys).items()
                    ):
                        name = f"victim_store_keys_g{group}"
                        tel[name] = tel.get(name, 0) + n
        vasync = self.__dict__.get("_vasync")
        if vasync is not None:
            # After this pass's own victims drained, before its metadata ships.
            vasync.top_up(tap.step)
        tap.advance()

    def _state_checkpoint_keys_at(
        self, req_id: str, boundary_tokens: int
    ) -> list[OffloadKey]:
        """State-group offload keys anchored at ``boundary_tokens`` for ``req_id``."""
        if boundary_tokens <= 0:
            return []
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return []
        keys: list[OffloadKey] = []
        for g, gs in zip(self.config.kv_group_configs, req_status.group_states):
            if not isinstance(g.kv_cache_spec, MambaSpec):
                continue
            tpc = g.tokens_per_chunk
            if tpc <= 0 or boundary_tokens % tpc != 0:
                continue
            idx = boundary_tokens // tpc - 1
            if 0 <= idx < len(gs.offload_keys):
                keys.append(gs.offload_keys[idx])
        return keys

    def _state_checkpoint_tpc(self) -> int:
        tpcs = [
            g.tokens_per_chunk
            for g in self.config.kv_group_configs
            if isinstance(g.kv_cache_spec, MambaSpec) and g.tokens_per_chunk > 0
        ]
        return max(tpcs) if tpcs else 0

    def get_num_new_matched_tokens(self, request, num_computed_tokens, *args, **kwargs):
        out = super().get_num_new_matched_tokens(
            request, num_computed_tokens, *args, **kwargs
        )
        tracker = self.__dict__.get("_superseded_tracker")
        if tracker is not None and out[0] is not None:
            total_hit = int(num_computed_tokens) + int(out[0])
            if total_hit > 0:
                state_keys = self._state_checkpoint_keys_at(
                    request.request_id, total_hit
                )
                tracker.record_resume(request.request_id, total_hit, state_keys)
            else:
                tracker.record_resume(request.request_id, 0, ())
        return out

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        """The scheduler's block pool (vLLM binds it on every connector):
        its free queue tells write-back which finished requests near
        eviction. With ``late_store`` the pool's fresh blocks are watched, so
        a held chunk reallocated before the window reached it is stored in
        that step (``flush_real_reuse`` and ``staged_rescue`` watch them
        too). With
        ``contiguous_alloc_scan_factor`` > 1 its fresh blocks come out as
        consecutive runs (`contiguous_alloc`)."""
        policy = self._write_back.policy if self._write_back is not None else None
        # No deeper than the write-back window looks for requests to flush, so
        # a held request's blocks are reused no earlier than write-back can see
        # them coming (one it has not flushed yet is dropped, as before).
        contiguous_alloc.install(
            gpu_block_pool,
            scan_factor=self._host_store.contiguous_alloc_scan_factor,
            max_scan=(
                policy.window_blocks if policy else WriteBackPolicy.window_blocks
            ),
        )
        if self._write_back is not None:
            self._write_back.bind_block_pool(gpu_block_pool)
        late_store = policy is not None and policy.late_store
        if not (late_store or self._host_store.flush_real_reuse or self._staged_rescue):
            return
        from vllm_torchtpu.offload.block_pool_watch import watch_new_blocks

        fresh: set[int] = set()
        watch_new_blocks(
            gpu_block_pool, lambda blocks: fresh.update(b.block_id for b in blocks)
        )
        self._fresh_block_ids = fresh

    def _update_req_states(self, scheduler_output: SchedulerOutput) -> None:
        """`flush_real_reuse`: the blocks whose pending stores must be flushed
        this step are the blocks the pool handed out fresh (their contents
        are about to be overwritten), not every block a scheduled request
        lists: a new request's prefix-hit blocks keep their contents, and
        flushing on them cancels a parked store of the very chain that is
        being reused, or drains a launched one synchronously."""
        super()._update_req_states(scheduler_output)
        fresh = self._fresh_block_ids
        if fresh is None:
            return
        if self._host_store.flush_real_reuse:
            # Every fresh block, including any the scheduler output does not
            # list.
            self._current_batch_allocated_block_ids = set(fresh)
        # The fresh blocks of this step were consumed by write-back.
        fresh.clear()

    def _load_spec(self, req_id: str) -> RaidenLoadStoreSpec:
        """The source spec of the load job this step created for `req_id`."""
        (job_id,) = self._req_status[req_id].transfer_jobs
        src_spec = self._current_batch_load_jobs[job_id].src_spec
        assert isinstance(src_spec, RaidenLoadStoreSpec)
        return src_spec

    def get_external_cache_hit_sources(
        self, request: Request, num_external_tokens: int
    ) -> dict[CacheHitSource, int]:
        """Split the request's external prefix-cache hit by source tier.

        vLLM's scheduler records the result in
        `vllm:prompt_tokens_cached_by_source` when it admits a non-preempted
        request, right after `update_state_after_alloc` populates the load spec
        from `prepare_load`. For example, a 1536-token hit with 768 tokens in
        host DRAM and 768 on disk returns `{HOST: 768, DISK: 768}`.
        """
        if num_external_tokens == 0:
            return {}
        src_spec = self._load_spec(request.request_id)
        if not src_spec.pinned:
            # Evicted before `prepare_load` acquired pins: the load fails, and
            # the scheduler recomputes or fails the request per
            # `kv_load_failure_policy`. The scheduler has already counted the
            # tokens as hits, so report them as unspecified.
            return split_external_hit({}, num_external_tokens)
        req_status = self._req_status[request.request_id]
        start_token = req_status.num_locally_computed_tokens
        group_configs = self.config.kv_group_configs
        tokens_by_source = compute_load_tokens_by_source(
            start_token=start_token,
            end_token=start_token + num_external_tokens,
            load_key_ranges=req_status.load_key_ranges,
            key_sources=src_spec.key_sources,
            tokens_per_chunk_by_group={
                group.group_idx: group.tokens_per_chunk for group in group_configs
            },
            mamba_group_ids={
                group.group_idx
                for group in group_configs
                if isinstance(group.kv_cache_spec, MambaSpec)
            },
        )
        return split_external_hit(tokens_by_source, num_external_tokens)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # This step's fresh blocks, before the base's _update_req_states
        # clears the watch (`staged_rescue`).
        reallocated = (
            set(self._fresh_block_ids)
            if self._staged_rescue and self._fresh_block_ids is not None
            else None
        )
        write_back = self._write_back
        urgent_reqs: Set[str] = frozenset()
        if write_back is None:
            meta = super().build_connector_meta(scheduler_output)
        else:
            scheduler_output = write_back.scheduler_output(
                scheduler_output,
                self._current_batch_allocated_block_ids,
                self._fresh_block_ids or frozenset(),
            )
            meta = write_back.build(scheduler_output, super().build_connector_meta)
            urgent_reqs = write_back.take_urgent()
        assert isinstance(meta, OffloadingConnectorMetadata)
        fp4 = self.__dict__.get("_fp4", False)
        if fp4:
            self._fp4_step_quant = []
            self._fp4_step_victims = []
        if self.__dict__.get("_victim", False):
            # Before anything else ships: this step's allocations may reuse
            # the victims' blocks.
            self._store_victims()
        if self._staged is not None:
            return self._build_staged_meta(
                meta, self._staged, urgent_reqs, reallocated=reallocated
            )

        manager = self._raiden_manager

        # Park new store jobs: wait for all ranks to complete device fence.
        new_fence_ids: set[int] = set()
        late_ids: set[int] = set()
        for job_id, job in meta.store_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert isinstance(dst_spec, RaidenLoadStoreSpec)
            device_block_ids = src_spec.block_ids.tolist()
            assert len(device_block_ids) == len(dst_spec.keys), (
                len(device_block_ids),
                len(dst_spec.keys),
            )
            if job.req_id in urgent_reqs:
                # late_store: the source blocks are reallocated this step;
                # submit now (no fence needed for old contents) and drain the
                # save below, before a load or the forward overwrites them.
                manager.submit_store_job(
                    job_id, dst_spec.keys, device_block_ids, paced=False
                )
                late_ids.add(job_id)
                assert self._write_back is not None
                self._write_back.counters["late_store_jobs"] += 1
                continue
            self._fence_pending[job_id] = _ParkedStore(
                keys=dst_spec.keys, device_block_ids=device_block_ids
            )
            new_fence_ids.add(job_id)

        # A load below may land in a block a late store still reads: drain
        # the late stores first.
        late_launched = {j for j in late_ids if manager.is_job_launched(j)}
        late_drained = manager.drain_jobs(late_launched) if late_launched else []
        finished_store_ids: list[int] = []
        finished_loads: dict[int, str] = {}
        failed_load_req_ids: set[str] = set()
        drained: list = []

        step_quant_blocks = {b for b, _ in self._fp4_step_quant} if fp4 else set()

        def submit_loads() -> None:
            # Submit load jobs immediately: destination HBM blocks are freshly
            # allocated and safe to write into.
            for job_id, job in meta.load_jobs.items():
                src_spec, dst_spec = job.src_spec, job.dst_spec
                assert isinstance(src_spec, RaidenLoadStoreSpec)
                assert isinstance(dst_spec, GPULoadStoreSpec)
                device_block_ids = dst_spec.block_ids.tolist()
                assert len(device_block_ids) == len(src_spec.keys), (
                    len(device_block_ids),
                    len(src_spec.keys),
                )
                if fp4 and (
                    any(
                        b in self._fp4_busy or b in step_quant_blocks
                        for b in device_block_ids
                    )
                    # Earlier waiters go first (FIFO), so a big load is not starved.
                    or self._fp4_deferred_loads
                    or not self._fp4_slots_fit(src_spec.keys)
                ):
                    self._fp4_deferred_loads.append(
                        (
                            job_id,
                            src_spec.keys,
                            device_block_ids,
                            job.req_id,
                            src_spec.pinned,
                        )
                    )
                    self.telemetry["fp4_loads_deferred"] = (
                        self.telemetry.get("fp4_loads_deferred", 0) + 1
                    )
                    continue
                manager.submit_load_job(
                    job_id,
                    src_spec.keys,
                    device_block_ids,
                    job.req_id,
                    pinned=src_spec.pinned,
                    host_block_ids=src_spec.host_block_ids,
                )
        def flush() -> None:
            nonlocal drained
            # Handle jobs_to_flush (source blocks are about to be recycled):
            # - Cancel fence-pending stores before they start.
            # - Synchronously drain launched stores so DMA finishes before blocks
            #   are overwritten.
            flush_ids = meta.jobs_to_flush or set()
            launched_flush_ids: set[int] = set()
            for job_id in flush_ids:
                parked = self._fence_pending.pop(job_id, None)
                if parked is not None:
                    manager.on_store_job_cancelled(parked.keys)
                    finished_store_ids.append(job_id)
                    # Avoid useless TPU sync if created and cancelled in the
                    # same step.
                    new_fence_ids.discard(job_id)
                    logger.debug(
                        "TPURaidenOffloadingConnector: cancelled fence-pending "
                        "store job %d (source blocks reused)",
                        job_id,
                    )
                elif job_id not in late_launched and manager.is_job_launched(job_id):
                    launched_flush_ids.add(job_id)
            if launched_flush_ids:
                drained = manager.drain_jobs(launched_flush_ids)
            if self.__dict__.get("_fatal_drain", False):
                stuck = launched_flush_ids - {f.job_id for f in drained}
                if stuck:
                    raise RuntimeError(
                        "TPURaidenOffloadingConnector: store jobs "
                        f"{sorted(stuck)} did not finish within the drain timeout; "
                        "their source blocks are about to be reused under a live "
                        "transfer, so the engine stops before this step's metadata "
                        "ships (VLLM_TPU_OFFLOAD_TIER_CLASSES). Rerun."
                    )

        if fp4:
            # Loads parked for staging slots: slots freed since the last step (store
            # saves that finished) take them before this step's new loads.
            self._submit_fp4_deferred_loads()
        if self.__dict__.get("_fatal_drain", False):
            # Tier classes: a launched store whose source block this step
            # reallocates finishes before any load is submitted, so a load
            # into that block cannot land under the save's read.
            flush()
            submit_loads()
        else:
            submit_loads()
            flush()

        # Collect completed/drained jobs for the worker echo channel.
        for finished_job in [*late_drained, *drained, *manager.poll_finished_jobs()]:
            if finished_job.op == AdmissionOp.STORE and (
                finished_job.job_id in self.__dict__.get("_fp4_victim_jobs", ())
            ):
                # An FP4 victim save: the scheduler's base knows no such job.
                self._fp4_victim_jobs.discard(finished_job.job_id)
                name = (
                    "fp4_victim_saved"
                    if finished_job.success
                    else "fp4_victim_save_failed"
                )
                self.telemetry[name] = self.telemetry.get(name, 0) + 1
                continue
            if finished_job.op == AdmissionOp.STORE:
                finished_store_ids.append(finished_job.job_id)
            else:
                assert finished_job.req_id is not None
                finished_loads[finished_job.job_id] = finished_job.req_id
                if not finished_job.success:
                    failed_load_req_ids.add(finished_job.req_id)

        fp4_quant: list[tuple[int, int]] = []
        fp4_dequant: list[tuple[int, int]] = []
        fp4_token = -1
        if fp4:
            assert isinstance(manager, TieredOffloadingManager)
            fp4_dequant, release = manager.take_fp4_dequant()
            fp4_quant = self._fp4_step_quant
            if fp4_quant or fp4_dequant:
                fp4_token = self._fp4_token
                self._fp4_token += 1
                self._fp4_pending[fp4_token] = {
                    "victims": self._fp4_step_victims,
                    "release": release,
                    "blocks": [b for b, _ in fp4_quant],
                    "acks": 0,
                }
                self._fp4_busy.update(b for b, _ in fp4_quant)
            self._fp4_step_quant, self._fp4_step_victims = [], []

        # Return empty load_jobs/store_jobs: workers act as passive DMA endpoints.
        return RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            # pyrefly: ignore[unexpected-keyword]
            jobs_to_flush=meta.jobs_to_flush,
            fence_job_ids=new_fence_ids,
            finished_store_job_ids=finished_store_ids,
            finished_load_jobs=finished_loads,
            failed_load_req_ids=failed_load_req_ids,
            fp4_quant=fp4_quant,
            fp4_dequant=fp4_dequant,
            fp4_token=fp4_token,
        )

    def _fp4_slots_fit(self, keys) -> bool:
        """Whether a load's FP4 keys find staging slots now, in every FP4 kind's pool
        (main, gdn). Limitation: a load needing more slots of a kind than its pool
        holds is let through (and fails its load) rather than waiting forever; raise
        VLLM_TPU_OFFLOAD_FP4_SLOTS / VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS for longer hits."""
        manager = self._raiden_manager
        assert isinstance(manager, TieredOffloadingManager)
        kinds = manager.fp4_kinds
        if not kinds:
            return True
        need: dict[str, int] = {}
        for k in keys:
            kind = kinds.get(manager.class_of(k))
            if kind is not None:
                need[kind] = need.get(kind, 0) + 1
        if not need:
            return True
        free = manager.fp4_free_by_kind()
        totals = manager.fp4_total_by_kind()
        for kind, n in need.items():
            total = totals.get(kind)
            if total is not None and n > total:
                logger.warning_once(
                    "VLLM_TPU_OFFLOAD_FP4: load needs %d %s staging slots, "
                    "exceeding pool capacity %d; load will fail (increase "
                    "VLLM_TPU_OFFLOAD_FP4_SLOTS / VLLM_TPU_OFFLOAD_FP4_GDN_SLOTS)",
                    n,
                    kind,
                    total,
                )
                continue
            if n > free.get(kind, 0):
                return False
        return True

    def _submit_fp4_deferred_loads(self) -> None:
        """Submits, in arrival order, the loads that waited for a quantize of one of
        their blocks or for staging slots. Stops at the first load whose slots do not
        fit yet (FIFO), so a big load is not starved by later small ones."""
        deferred = self.__dict__.get("_fp4_deferred_loads")
        if not deferred:
            return
        keep = []
        blocked = False
        for job_id, keys, block_ids, req_id, pinned in deferred:
            if blocked or any(b in self._fp4_busy for b in block_ids):
                keep.append((job_id, keys, block_ids, req_id, pinned))
                continue
            if not self._fp4_slots_fit(keys):
                blocked = True
                keep.append((job_id, keys, block_ids, req_id, pinned))
                self.telemetry["fp4_loads_slot_wait"] = (
                    self.telemetry.get("fp4_loads_slot_wait", 0) + 1
                )
                continue
            self._raiden_manager.submit_load_job(
                job_id, keys, block_ids, req_id, pinned=pinned
            )
        self._fp4_deferred_loads = keep

    def request_finished(self, request: Request, *args, **kwargs):
        tracker = self.__dict__.get("_superseded_tracker")
        if tracker is not None:
            prompt = int(
                getattr(
                    request,
                    "num_prompt_tokens",
                    getattr(request, "num_tokens", 0),
                )
                or 0
            )
            computed = int(getattr(request, "num_computed_tokens", 0) or 0)
            completed_prompt = prompt > 0 and computed >= prompt
            tpc = self._state_checkpoint_tpc()
            new_boundary = (max(prompt - 1, 0) // tpc) * tpc if tpc > 0 else 0
            newly = tracker.on_request_finished(
                request.request_id,
                new_boundary,
                completed_prompt=completed_prompt,
            )
            if newly:
                demote_fn = getattr(self._raiden_manager, "demote_keys", None)
                if callable(demote_fn):
                    demoted = int(demote_fn(newly))
                    if demoted:
                        self.telemetry["ck_demote_superseded"] = (
                            self.telemetry.get("ck_demote_superseded", 0) + demoted
                        )
        if self._lru_refresh_on_finish:
            self._refresh_chain(request.request_id)
        elif self._host_store.touch_on_finish and self._write_back is None:
            # Write-back refreshes at the flush instead (`_touch_on_flush`):
            # a held chain is device-resident, and refreshing it now would put
            # host duplicates of live chains ahead of idle conversations'.
            self._refresh_chain(request.request_id)
        return super().request_finished(request, *args, **kwargs)

    def _touch_on_flush(self, req_id: str) -> None:
        """`touch_on_finish` in write-back mode: refresh a held request's
        resident chain as its store is flushed, so its head is not left older
        on the host than the tail chunks this flush stores. (With
        `lru_refresh: 2` the finish already refreshed it.)"""
        if self._host_store.touch_on_finish and not self._lru_refresh_on_finish:
            self._refresh_chain(req_id)

    def _refresh_chain(self, req_id: str) -> None:
        """Refresh the request's host-resident leading chain, head last
        (`RaidenOffloadingManager.touch`), eagle groups skipped."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            if group_config.is_eagle_group or not group_state.offload_keys:
                continue
            self._raiden_manager.touch(group_state.offload_keys)

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens:
            self._align_load_blocks_to_host_order(request, blocks)

    def _align_load_blocks_to_host_order(
        self, request: Request, blocks: KVCacheBlocks
    ) -> None:
        """Give the load's fresh blocks to its keys in host-block order
        (`HostStoreTuning.host_order_dma`; a no-op without host blocks).

        A load moves fastest into device blocks that ascend with the host
        blocks it reads (`raiden_store._dma_order`). The blocks the scheduler
        just allocated for the load hold nothing yet, so which key lands in
        which of them is free: sort them, and hand the lowest one to the key
        with the lowest host block. The request's block list is permuted in
        place, so its block table and later prefix caching follow: `blocks`
        must wrap the KV cache manager's own lists, as the scheduler's
        `get_blocks()` does on the async-load path this connector takes.
        Only a layout with one offloaded KV cache group is aligned; with more
        (attention plus Mamba, say) the blocks keep allocation order.
        """
        req_status = self._req_status.get(request.request_id)
        if req_status is None or len(req_status.transfer_jobs) != 1:
            return
        job = self._current_batch_load_jobs.get(next(iter(req_status.transfer_jobs)))
        if job is None:
            return
        if len(self.config.kv_group_configs) != 1:
            if self._host_store.host_order_dma:
                logger.info_once(
                    "TPURaidenOffloadingConnector: host_order_dma keeps load "
                    "blocks in allocation order with %d offloaded KV cache "
                    "groups (it aligns them only with one group)",
                    len(self.config.kv_group_configs),
                )
            return
        src_spec, dst_spec = job.src_spec, job.dst_spec
        assert isinstance(src_spec, RaidenLoadStoreSpec)
        # pyrefly: ignore[missing-attribute]
        num_blocks = len(dst_spec.block_ids)
        host_ids = src_spec.host_block_ids
        if not src_spec.pinned or not host_ids or num_blocks < 2:
            return
        if len(src_spec.keys) != num_blocks or len(host_ids) % num_blocks:
            return
        if min(host_ids) < 0:
            return  # some bytes come from a peer or the storage tier
        # Every key expands to the same number of sub-hashes, which travel
        # together: order keys by their first one. Any assignment of the fresh
        # blocks is correct; the order only decides how well the copy coalesces.
        key_host_ids = host_ids[:: len(host_ids) // num_blocks]
        # pyrefly: ignore[missing-attribute]
        start = dst_spec.block_indices[0]
        group_blocks = blocks.blocks[self.config.kv_group_configs[0].group_idx]
        fresh = group_blocks[start : start + num_blocks]
        # pyrefly: ignore[missing-attribute]
        if [b.block_id for b in fresh] != dst_spec.block_ids.tolist() or any(
            b.block_hash is not None or b.ref_cnt != 1 for b in fresh
        ):
            return
        by_host = sorted(range(num_blocks), key=key_host_ids.__getitem__)
        block_at = dict(zip(by_host, sorted(fresh, key=lambda b: b.block_id)))
        aligned = [block_at[pos] for pos in range(num_blocks)]
        # pyrefly: ignore[unsupported-operation]
        group_blocks[start : start + num_blocks] = aligned
        # pyrefly: ignore[missing-attribute]
        dst_spec.block_ids = np.array(
            [b.block_id for b in aligned], dtype=dst_spec.block_ids.dtype
        )

    def _build_staged_meta(
        self,
        meta: OffloadingConnectorMetadata,
        staged: StagedTransferScheduler,
        urgent_reqs: Set[str] = frozenset(),
        reallocated: set[int] | None = None,
    ) -> RaidenOffloadingConnectorMetadata:
        """`build_connector_meta` with staging rows between HBM and Raiden.

        Store jobs wait for rows, then ship a pack and a fence; their saves
        launch from the rows once every rank acknowledges. Load jobs launch
        into rows as soon as rows are free, and ship an unpack in the step
        that echoes them finished. A flushed store needs no drain: once
        launched it reads its own rows, never the reused blocks.

        A write-back late store (`urgent_reqs`: its blocks are reallocated this
        step) takes rows at once and packs in the workers' start_load_kv,
        before the forward; without free rows it queues and the flush cancels
        it, as any store of reused blocks.

        `reallocated` (`staged_rescue`): this step's fresh blocks; the flush
        then cancels only parts that lose data (`StagedTransferScheduler.flush`),
        so a late store that does not fit the free rows as a whole still packs
        the parts that do.
        """
        out = StagedStepOutput()
        for job_id, job in meta.store_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert isinstance(dst_spec, RaidenLoadStoreSpec)
            blocks = src_spec.block_ids.tolist()
            if job.req_id in urgent_reqs and staged.add_urgent_store_job(
                job_id, dst_spec.keys, blocks, out
            ):
                assert self._write_back is not None
                self._write_back.counters["late_store_jobs"] += 1
                continue
            staged.add_store_job(job_id, dst_spec.keys, blocks)
        for job_id, job in meta.load_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, RaidenLoadStoreSpec)
            assert isinstance(dst_spec, GPULoadStoreSpec)
            staged.add_load_job(
                job_id,
                src_spec.keys,
                dst_spec.block_ids.tolist(),
                job.req_id,
                pinned=src_spec.pinned,
            )
        staged.flush(set(meta.jobs_to_flush or ()), out, reallocated=reallocated)
        staged.step(out)
        return RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            # pyrefly: ignore[unexpected-keyword]
            jobs_to_flush=meta.jobs_to_flush,
            fence_job_ids=set(out.packs) | set(out.urgent_packs),
            finished_store_job_ids=out.finished_store_job_ids,
            finished_load_jobs=out.finished_load_jobs,
            failed_load_req_ids=out.failed_load_req_ids,
            staging_packs=out.packs,
            staging_unpacks=out.unpacks,
            staging_urgent_packs=out.urgent_packs,
        )

    def has_pending_push_work(self) -> bool:
        """Also True while staged parts hold staging rows or FP4 work is in flight.

        A load's rows wait for every rank's unpack ack after vLLM's job has
        finished, and a cancelled store's rows for every rank's pack ack. FP4
        tokens similarly need every worker's ack before victim saves submit and
        load slots are released. The acks arrive only in later steps, so the
        engine keeps stepping until they do, also when no request is left.
        """
        if self._staged is not None and self._staged.has_pending_work():
            return True
        if self.__dict__.get("_fp4", False) and (
            self._fp4_pending or self._fp4_victim_jobs or self._fp4_deferred_loads
        ):
            return True
        return super().has_pending_push_work()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.fp4_done:
            assert isinstance(self._raiden_manager, TieredOffloadingManager)
            for token, count in meta.fp4_done.items():
                pending = self._fp4_pending.get(token)
                if pending is None:
                    continue
                pending["acks"] += count
                assert pending["acks"] <= self.config.num_workers
                if pending["acks"] == self.config.num_workers:
                    del self._fp4_pending[token]
                    for job4, keys4, blocks4 in pending["victims"]:
                        self._fp4_victim_jobs.add(job4)
                        self._raiden_manager.submit_store_job(job4, keys4, blocks4)
                    self._raiden_manager.fp4_give(pending["release"])
                    self._fp4_busy.subtract(pending["blocks"])
                    self._fp4_busy += Counter()  # drops the zero counts
            self._submit_fp4_deferred_loads()
        if self._staged is not None and isinstance(
            meta, RaidenOffloadingWorkerMetadata
        ):
            self._staged.on_unpacked(meta.unpacked_jobs)
            self._staged.on_fenced(meta.fenced_jobs)
        elif isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.fenced_jobs:
            for job_id, count in meta.fenced_jobs.items():
                parked = self._fence_pending.get(job_id)
                if parked is None:
                    # Cancelled while the acks were in flight.
                    continue
                parked.acks += count
                assert parked.acks <= self.config.num_workers
                if parked.acks == self.config.num_workers:
                    del self._fence_pending[job_id]
                    self._raiden_manager.submit_store_job(
                        job_id, parked.keys, parked.device_block_ids
                    )
        super().update_connector_output(connector_output)

    def shutdown(self) -> None:
        vasync = self.__dict__.get("_vasync")
        if vasync is not None:
            vasync.deactivate()
        tap = self.__dict__.get("_victim_tap")
        if tap is not None:
            victim.deactivate(tap)
        super().shutdown()


class TPURaidenOffloadingConnector(OffloadingConnector):
    """Top-level facade connector for the store-backed (V2) raiden KV offload path."""

    # kv_connector_extra_config staging_blocks, and the worker's retired-unpack
    # acks / unpack events (empty unless staged; set per worker in __init__).
    _staging_blocks: int = 0
    _unpacked_jobs: Mapping[int, int] = MappingProxyType({})
    _pending_unpacks: Sequence[tuple[set[int], torch.Event]] = ()
    _staging_host_indices: Sequence[tuple[list[torch.Tensor], torch.Event]] = ()

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """No layout preference, unlike the `OffloadingConnector` this extends.

        Upstream asks for "LBHNC" ("BLHNC" with HiSparse), a layout the TPU
        KV cache does not use; these pages are opaque bytes to this connector.
        """
        return None

    @classmethod
    def estimate_hbm_reserve_bytes(cls, vllm_config: VllmConfig) -> int:
        if not tpu_envs.VLLM_TPU_OFFLOAD_FP4:
            return 0
        from vllm_torchtpu.offload import fp4

        return fp4.estimate_staging_hbm_bytes(vllm_config)

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        # Opt in to uniform cross-layer KV cache allocation when block-major layout is
        # enabled. Satisfies `KVConnectorModelRunnerMixin.use_uniform_kv_cache()`
        # preconditions to enable bundled tensor allocation in the TPU model runner.
        return bool(tpu_envs.VLLM_TPU_BLOCK_MAJOR_KV)

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """Complete a deeper full-attention local hit when enabled.

        Enabled when either:
        - ``VLLM_TPU_OFFLOAD_DIVERGENT_HITS=1`` and the host tier offloads every
          prefix-cacheable state group, or
        - The Stage-3 prefix-aware load flag is enabled (for decode composing
          this connector with TPURaidenConnector in TPUMultiConnector).
        """
        if tpu_envs.VLLM_TPU_OFFLOAD_DIVERGENT_HITS:
            scheduler = self.__dict__.get("connector_scheduler")
            if scheduler is not None and scheduler.restores_state_with_every_load:
                return True
        # Deferred: tpu_connector is heavy and only this property needs it.
        from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
            _prefix_aware_load_enabled,
        )

        return _prefix_aware_load_enabled()

    # Whether this connector drains the process-wide Raiden C++ sample buffer
    # in `get_kv_connector_stats`. Every drain resets the buffer, so exactly one
    # connector per process may drain it; `TPUMultiConnector` clears the flag on
    # the other children.
    owns_raiden_telemetry_drain: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        # Skip OffloadingConnector.__init__: default factory cannot carry
        # vllm_config / kv_cache_config directly into the spec.
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)

        # The raiden singleton worker cannot coexist with this connector: the
        # disagg stack runs its own control plane in the same process and the
        # two collide on ports.
        if not tpu_envs.RAIDEN_DISABLE_SINGLETON_WORKER:
            raise ValueError(
                "TPURaidenOffloadingConnector requires the raiden singleton "
                "worker to be disabled (it collides with the in-process "
                "control plane's ports), but RAIDEN_DISABLE_SINGLETON_WORKER "
                "was explicitly set to off. Unset it or set it to '1'."
            )
        os.environ["RAIDEN_DISABLE_SINGLETON_WORKER"] = "1"
        self._raiden_telemetry_backends = dist_utils.get_raiden_telemetry_backends(
            vllm_config
        )
        dist_utils.configure_raiden_telemetry(backends=self._raiden_telemetry_backends)
        self._worker_rank: int | None = (
            dist_utils.get_raiden_worker_telemetry_rank(vllm_config)
            if role == KVConnectorRole.WORKER
            else None
        )

        # Call through module to preserve PCP-aware patch on build_offloading_config.
        offloading_config = offloading_config_module.build_offloading_config(
            vllm_config, kv_cache_config
        )
        spec = TPURaidenStoreOffloadingSpec(
            offloading_config, vllm_config, kv_cache_config
        )
        self._staging_blocks = spec.staging_blocks

        # pyrefly: ignore[bad-override-mutable-attribute]
        self.connector_scheduler: TPURaidenOffloadingScheduler | None = None
        self.connector_worker: OffloadingConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = TPURaidenOffloadingScheduler(
                spec, vllm_config, kv_cache_config
            )
        elif role == KVConnectorRole.WORKER:
            # Worker wrapper is only used for KV buffer registration; job dicts
            # remain empty.
            self.connector_worker = OffloadingConnectorWorker(
                spec, vllm_config, kv_cache_config
            )
            # Track per-step fence acknowledgments and completion echoes for
            # worker metadata.
            self._fenced_jobs: dict[int, int] = {}
            self._completed_jobs: dict[int, int] = {}
            # Registered KV pool byte views whose deferred writes are dispatched before
            # recording fence events.
            self._pool_sync_tensors: list[torch.Tensor] = []
            # In-flight fence events awaiting device retirement before acknowledging
            # store jobs, recorded as pairs of (fence_job_ids, event).
            self._pending_fences: list[tuple[set[int], torch.Event]] = []
            # Staged offload: the staging rows, retired-unpack acks for the
            # scheduler, and unpack events awaiting retirement.
            self._staging: StagingBuffer | None = None
            self._unpacked_jobs: dict[int, int] = {}
            self._pending_unpacks: list[tuple[set[int], torch.Event]] = []
            # CPU index tensors of enqueued packs / unpacks, alive until the
            # event recorded after them retires.
            self._staging_host_indices: list[
                tuple[list[torch.Tensor], torch.Event]
            ] = []

    # -- scheduler-side hooks ----------------------------------------------
    def host_tier_hit_tokens(self, request: Request, num_local_tokens: int) -> int:
        """Prompt tokens past ``num_local_tokens`` a load from the host pool
        would give ``request`` now, estimated without touching connector or
        store state (``TPURaidenOffloadingScheduler.host_resident_tokens``)
        and held to the bound of the groups this connector does not offload.
        """
        scheduler = self.connector_scheduler
        assert scheduler is not None
        if request.skip_reading_external_kv:
            return 0
        hit = scheduler.host_resident_tokens(request, num_local_tokens)
        if hit == 0:
            return 0
        bound = self._max_loadable_tokens(request, num_local_tokens)
        return hit if bound is None else min(hit, bound)

    def reset_cache(self) -> bool | None:
        # External cache reset is unsupported by the Raiden store. Report
        # failure through the endpoint's documented channel instead of raising an
        # exception here
        logger.warning(
            "TPURaidenOffloadingConnector: external cache reset is not "
            "supported by the Raiden offload store; reporting failure."
        )
        return False

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self.connector_scheduler is not None:
            return self.connector_scheduler.take_events()
        return []

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        """Hand vLLM's scheduler block pool to the scheduler side (write-back
        reads its free queue)."""
        if self.connector_scheduler is not None:
            self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)

    # -- worker-side hooks -------------------------------------------------
    def register_kv_caches(
        self, kv_caches: Mapping[str, torch.Tensor | list[torch.Tensor]]
    ):
        """Register the TPU UBP as zero-copy canonical offload tensors.

        vLLM's generic per-layer registration does not support the TPU
        unified block pool layout or Mamba tensor lists, so this
        implementation deduplicates the UBP backing storages and exposes
        each as an `int8` byte view.
        """
        assert self.connector_worker is not None
        kv_cache_config = self.connector_worker.kv_cache_config
        num_blocks = kv_cache_config.num_blocks

        # Each single-tensor layer's own array page, to check K/V layers by name.
        layer_page_bytes = {
            name: layer_kv_cache.untyped_storage().nbytes() // num_blocks
            for name, layer_kv_cache in kv_caches.items()
            if isinstance(layer_kv_cache, torch.Tensor)
        }
        # skip_draft_kv: the drafter's arrays stay out of the host store (the
        # spec already sized the host pool without them).
        spec = cast(TPURaidenStoreOffloadingSpec, self.connector_worker.spec)
        skipped_layers = (
            draft_kv_layer_names(kv_cache_config) if spec.skip_draft_kv else set()
        )
        missing = sorted(
            name
            for name in skipped_layers
            if (entry := kv_caches.get(name)) is None
            or (entry.numel() == 0 if isinstance(entry, torch.Tensor) else not entry)
        )
        if missing:
            raise ValueError(
                "TPURaidenOffloadingConnector: skip_draft_kv found drafter "
                f"layers {missing} in the KV config but not in kv_caches"
            )
        check_kv_leaves_registered(self._vllm_config, kv_cache_config, layer_page_bytes)

        pool_storages: dict[int, tuple[torch.UntypedStorage, torch.device]] = {}
        # The first tensor seen on each storage, in its native shape and dtype
        # (what the staging programs take).
        pool_natives: dict[int, torch.Tensor] = {}
        skipped_storages: set[int] = set()
        # Offloaded layers per storage, to name them if a drafter shares one.
        storage_layers: dict[int, list[str]] = {}
        for layer_name, layer_kv_cache in kv_caches.items():
            state_tensors = (
                [layer_kv_cache]
                if isinstance(layer_kv_cache, torch.Tensor)
                else layer_kv_cache
            )
            for tensor in state_tensors:
                storage = tensor.untyped_storage()
                if layer_name in skipped_layers:
                    skipped_storages.add(storage.data_ptr())
                    continue
                pool_storages.setdefault(storage.data_ptr(), (storage, tensor.device))
                storage_layers.setdefault(storage.data_ptr(), []).append(layer_name)
                pool_natives.setdefault(storage.data_ptr(), tensor)
        shared = skipped_storages & pool_storages.keys()
        if shared:
            sharing = sorted({n for ptr in shared for n in storage_layers[ptr]})
            raise ValueError(
                "TPURaidenOffloadingConnector: skip_draft_kv needs the drafter's "
                f"K/V in arrays of their own; drafter layers {sorted(skipped_layers)} "
                f"share storage with offloaded layers {sharing}"
            )

        from vllm_torchtpu.offload.model_hooks import get_offload_hooks

        group_regions = None
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_CLASSES:
            # Host tier classes: each group refers to the regions its own
            # layers occupy, by the model's plan, and the tensors are in
            # region order (TPURaidenStoreOffloadingSpec._tier_worker).
            pool_storages, group_regions = _planned_region_storages(
                kv_cache_config, kv_caches
            )

        hooks = get_offload_hooks(getattr(self, "_vllm_config", None))
        if hooks is not None:
            # A worker's unified pool is several raw regions under the gcd
            # group rule (2 per PP8 stage); every one must be registered.
            expected = hooks.pool_regions(kv_cache_config)
            assert len(pool_storages) == expected, (
                "Host offload registers every pool region: found "
                f"{len(pool_storages)} distinct storages, the KV cache config "
                f"plans {expected}"
            )

        # Merged compressed keys: each carrier also holds the key region after
        # the scheduler's pages, so a storage is longer than num_blocks pages. The
        # page is the plan's, and the view covers the whole storage (block b is
        # still row b; the merged-key mirror class addresses the region).
        merged_page = None
        if hooks is not None and hooks.merge_compressed_k_enabled():
            merged_page = max(
                g.kv_cache_spec.page_size_bytes for g in kv_cache_config.kv_cache_groups
            )

        pool_tensors: list[CanonicalKVCacheTensor] = []
        for storage, device in pool_storages.values():
            storage_bytes = storage.nbytes()
            if merged_page is not None:
                page_size_bytes = merged_page
                assert (
                    storage_bytes % page_size_bytes == 0
                    and storage_bytes >= num_blocks * page_size_bytes
                ), (
                    "KV pool storage must hold whole pages, at least the scheduler's: "
                    f"storage_bytes={storage_bytes}, page={page_size_bytes}, "
                    f"num_blocks={num_blocks}"
                )
                rows = storage_bytes // page_size_bytes
            else:
                assert storage_bytes % num_blocks == 0, (
                    "KV pool storage must hold whole scheduler blocks: "
                    f"storage_bytes={storage_bytes}, num_blocks={num_blocks}"
                )
                page_size_bytes = storage_bytes // num_blocks
                rows = num_blocks
            int8_view = (
                torch.empty(0, dtype=torch.int8, device=device)
                .set_(storage)
                .view(rows, page_size_bytes)
            )
            pool_tensors.append(
                CanonicalKVCacheTensor(
                    tensor=int8_view, page_size_bytes=page_size_bytes
                )
            )

        # Retain pool tensor references to dispatch their writes during save fences.
        self._pool_sync_tensors = [pool_tensor.tensor for pool_tensor in pool_tensors]

        if self._staging_blocks:
            # Raiden sees only the staging rows: one array, one DMA per block.
            pool_tensors = [self._init_staging(list(pool_natives.values()), num_blocks)]

        # One ref list per offloaded group, as vLLM's own registration builds:
        # groups that are not prefix-cacheable are not offloaded.
        group_data_refs = [
            [
                CanonicalKVCacheRef(
                    tensor_idx=idx, page_size_bytes=pool_tensor.page_size_bytes
                )
                for idx, pool_tensor in enumerate(pool_tensors)
                if group_regions is None or idx in group_regions[group_id]
            ]
            for group_id in offloading_config_module.get_offloading_group_ids(
                kv_cache_config
            )
        ]

        fp4_ts = []
        if tpu_envs.VLLM_TPU_OFFLOAD_FP4:
            # Before the class workers register: the FP4 classes register the
            # transcoders' staging buffers (raiden_store._tier_worker).
            assert group_regions is not None, (
                "VLLM_TPU_OFFLOAD_FP4 needs the tier classes"
            )
            kinds = ["main"] + (["gdn"] if tpu_envs.VLLM_TPU_OFFLOAD_FP4_GDN else [])
            fp4_ts = [
                _build_fp4_transcoder(
                    kv_cache_config,
                    kv_caches,
                    pool_storages,
                    group_regions,
                    num_blocks,
                    kind=kind,
                    hooks=hooks,
                )
                for kind in kinds
            ]
            reserved = self.estimate_hbm_reserve_bytes(
                getattr(self, "_vllm_config", None)
            )
            allocated = sum(t.staging_bytes for t in fp4_ts)
            if reserved > 0 and allocated > reserved:
                raise RuntimeError(
                    "TPURaidenOffloadingConnector: FP4 staging takes "
                    f"{allocated} bytes of HBM but the KV cache budget reserved "
                    f"{reserved}; the buffers would be uncounted"
                )
        self.connector_worker._init_worker(
            CanonicalKVCaches(tensors=pool_tensors, group_data_refs=group_data_refs)
        )
        for fp4_t in fp4_ts:
            fp4_t.warmup_and_selftest()

    def _init_staging(
        self, pools: list[torch.Tensor], num_blocks: int
    ) -> CanonicalKVCacheTensor:
        """Allocates the staging rows, compiles their programs, and returns
        them as the one canonical tensor Raiden registers."""
        for pool in pools:
            storage_bytes = pool.untyped_storage().nbytes()
            assert (
                pool.is_contiguous()
                and pool.storage_offset() == 0
                and pool.numel() * pool.element_size() == storage_bytes
            ), (
                "TPURaidenOffloadingConnector: staging needs each KV array to "
                f"own its storage; got shape {tuple(pool.shape)} over "
                f"{storage_bytes} bytes"
            )
        # The KV cache budget reserved these rows before the pool was sized
        # (`TPUModelRunner.post_profile_hbm_reserves`); rows bigger than the
        # reserve would be uncounted HBM, so refuse them before allocating.
        layout = layout_from_tensors(pools, num_blocks, self._staging_blocks)
        assert self.connector_worker is not None
        leaves = kv_cache_config_leaves(self.connector_worker.kv_cache_config)
        reserved = staging_hbm_reserve_bytes(self._vllm_config, leaves)
        allocated = layout.rows * layout.row_bytes
        if allocated > reserved:
            raise RuntimeError(
                "TPURaidenOffloadingConnector: staging rows take "
                f"{allocated} bytes of HBM but the KV cache budget reserved "
                f"{reserved}; the rows would be uncounted"
            )
        staging = StagingBuffer(
            pools,
            num_blocks=num_blocks,
            rows=self._staging_blocks,
            device=pools[0].device,
        )

        from vllm_torchtpu.utils import synchronize_tensors

        # Materialize the rows' deferred zero fill first: PJRT does not
        # donate a buffer with a pending write, so the first pack would
        # allocate a second, uncounted staging buffer.
        synchronize_tensors([staging.tensor])
        with torch.no_grad():
            staging.precompile()
        synchronize_tensors([staging.tensor, *pools])
        staging.take_host_indices()  # the precompile's uploads have landed
        self._staging = staging
        logger.info(
            "TPURaidenOffloadingConnector: staged offload on: %d staging rows "
            "x %d bytes (%d payload), %.1f MiB HBM of %.1f MiB reserved in the "
            "KV cache budget; %d KV arrays coalesced per block (1 DMA instead "
            "of %d); layout %s",
            layout.rows,
            layout.row_bytes,
            layout.payload_bytes,
            allocated / (1 << 20),
            reserved / (1 << 20),
            len(pools),
            len(pools),
            layout.signature(),
        )
        return CanonicalKVCacheTensor(
            tensor=staging.tensor.view(layout.rows, layout.row_bytes),
            page_size_bytes=layout.row_bytes,
        )

    def _run_staging(self, meta: RaidenOffloadingConnectorMetadata) -> None:
        """Unpacks the staging rows of landed loads into their blocks.

        Enqueued after this step's forward and before this step echoes the
        loads finished, so each request's first forward, in a later step,
        runs behind its unpack. The rows go back to the scheduler only once
        the unpack's event retires on every rank.
        """
        if not meta.staging_unpacks:
            return
        assert self._staging is not None
        rows: list[int] = []
        blocks: list[int] = []
        for part_rows, part_blocks in meta.staging_unpacks.values():
            rows.extend(part_rows)
            blocks.extend(part_blocks)
        self._staging.unpack(rows, blocks)
        _enqueue_pool_writes(self._staging.pools)
        event = _record_fence_event()
        # pyrefly: ignore[missing-attribute]  # a list once staging is on
        self._pending_unpacks.append((set(meta.staging_unpacks), event))
        # pyrefly: ignore[missing-attribute]  # a list once staging is on
        self._staging_host_indices.append((self._staging.take_host_indices(), event))

    def start_load_kv(self, forward_context, **kwargs) -> None:
        super().start_load_kv(forward_context, **kwargs)
        meta = self._connector_metadata
        if (
            isinstance(meta, RaidenOffloadingConnectorMetadata)
            and meta.staging_urgent_packs
        ):
            # Late stores: pack the reallocated blocks into their rows before
            # this step's forward is enqueued (in-order device queue), so the
            # rows hold the old contents. The save fence is recorded with the
            # other packs in get_transfer_results.
            assert self._staging is not None
            blocks: list[int] = []
            rows: list[int] = []
            for part_blocks, part_rows in meta.staging_urgent_packs.values():
                blocks.extend(part_blocks)
                rows.extend(part_rows)
            self._staging.pack(blocks, rows)
            _enqueue_pool_writes([self._staging.tensor])
        self._run_fp4()

    def _run_fp4(self) -> None:
        """VLLM_TPU_OFFLOAD_FP4: this step's quantizes (victim blocks -> staging slots)
        then dequantizes (finished loads' slots -> their pool blocks), ahead of the
        forward on the same stream, then an event for the acknowledgement. Quantizing
        first keeps a victim's bytes even when a load of this step reuses its block."""
        meta = self._get_connector_metadata()
        if (
            not isinstance(meta, RaidenOffloadingConnectorMetadata)
            or meta.fp4_token < 0
        ):
            return
        from vllm_torchtpu.offload.fp4 import dequantize_all, quantize_all, transcoders

        # Pairs carry global slot ids: each kind's transcoder takes its own.
        quantize_all(meta.fp4_quant)
        dequantize_all(meta.fp4_dequant)
        # Dispatch deferred writes before recording the fence event: staging buffers
        # are never read by the forward pass, so an undispatched quantize write would
        # let fp4_done acknowledge before the staging DMA source is populated.
        to_sync: list[torch.Tensor] = []
        for t in transcoders():
            if any(t.owns(slot) for _, slot in meta.fp4_quant):
                to_sync.extend(t.staging.values())
            if any(t.owns(slot) for slot, _ in meta.fp4_dequant):
                to_sync.extend(t.pools.values())
        if to_sync:
            _enqueue_pool_writes(to_sync)
        self.__dict__.setdefault("_fp4_pending", []).append(
            (meta.fp4_token, _record_fence_event())
        )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        # Load failures only travel in get_transfer_results().failed_recving.
        # Returning a failed request here would pass its load as a good one,
        # so refuse loudly; callers must use get_transfer_results().
        results = self.get_transfer_results(finished_req_ids)
        if results.failed_recving:
            raise RuntimeError(
                "TPURaidenOffloadingConnector.get_finished() cannot report the "
                f"failed loads of requests {sorted(results.failed_recving)}; "
                "call get_transfer_results() instead"
            )
        return results.finished_sending, results.finished_recving

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        meta = self._get_connector_metadata()
        assert isinstance(meta, RaidenOffloadingConnectorMetadata)

        self._run_staging(meta)

        if meta.fence_job_ids:
            # Establish an asynchronous device fence before acknowledging store jobs:
            # 1. Dispatch any deferred pool writes so they precede the fence event.
            # 2. Record a stream event to track completion without host-side blocking.
            assert self._pool_sync_tensors, (
                "KV pool tensors must be registered before the save fence"
            )
            _enqueue_pool_writes(self._pool_sync_tensors)
            if meta.staging_packs:
                # Staged stores: copy the blocks into their rows; the saves
                # read the rows once the fence below retires.
                assert self._staging is not None
                blocks: list[int] = []
                rows: list[int] = []
                for part_blocks, part_rows in meta.staging_packs.values():
                    blocks.extend(part_blocks)
                    rows.extend(part_rows)
                self._staging.pack(blocks, rows)
                _enqueue_pool_writes([self._staging.tensor])
            event = _record_fence_event()
            self._pending_fences.append((set(meta.fence_job_ids), event))
            if meta.staging_packs or meta.staging_urgent_packs:
                # The packs' index uploads (start_load_kv's urgent packs too)
                # are freed once the fence retires.
                assert self._staging is not None
                # pyrefly: ignore[missing-attribute]  # a list once staging is on
                self._staging_host_indices.append(
                    (self._staging.take_host_indices(), event)
                )

        if self._staging_host_indices:
            self._staging_host_indices = [
                (sources, event)
                for sources, event in self._staging_host_indices
                if not _event_is_retired(event)
            ]

        if self._pending_unpacks:
            still_unpacking: list[tuple[set[int], torch.Event]] = []
            for part_ids, event in self._pending_unpacks:
                if _event_is_retired(event):
                    for part_id in part_ids:
                        # pyrefly: ignore[unsupported-operation]  # a dict here
                        self._unpacked_jobs[part_id] = 1
                else:
                    still_unpacking.append((part_ids, event))
            self._pending_unpacks = still_unpacking

        if self._pending_fences:
            # Non-blockingly drain retired events and acknowledge completed fences.
            still_pending: list[tuple[set[int], torch.Event]] = []
            for job_ids, event in self._pending_fences:
                if _event_is_retired(event):
                    for job_id in job_ids:
                        self._fenced_jobs[job_id] = 1
                else:
                    still_pending.append((job_ids, event))
            self._pending_fences = still_pending

        fp4_pending = self.__dict__.get("_fp4_pending")
        if fp4_pending:
            keep = []
            done = self.__dict__.setdefault("_fp4_done", {})
            for token, event in fp4_pending:
                if _event_is_retired(event):
                    done[token] = 1
                else:
                    keep.append((token, event))
            self._fp4_pending = keep

        finished_recving: set[str] = set()
        for job_id in meta.finished_store_job_ids:
            self._completed_jobs[job_id] = 1
        for job_id, req_id in meta.finished_load_jobs.items():
            self._completed_jobs[job_id] = 1
            finished_recving.add(req_id)

        # A failed request also stays in finished_recving: that is what
        # releases it from WAITING_FOR_REMOTE_KVS.
        return KVConnectorTransferResults(
            finished_recving=finished_recving,
            failed_recving=set(meta.failed_load_req_ids),
        )

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        unpacked_jobs = self._unpacked_jobs
        fp4_done = self.__dict__.get("_fp4_done") or {}
        if not (self._fenced_jobs or self._completed_jobs or unpacked_jobs or fp4_done):
            return None
        self.__dict__["_fp4_done"] = {}
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            fenced_jobs=self._fenced_jobs,
            # pyrefly: ignore[bad-argument-type]  # a dict once staging is on
            unpacked_jobs=unpacked_jobs,
            fp4_done=fp4_done,
        )
        self._completed_jobs = {}
        self._fenced_jobs = {}
        self._unpacked_jobs = {}
        return meta

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        backends = getattr(self, "_raiden_telemetry_backends", None)
        worker_rank = (
            getattr(self, "_worker_rank", None)
            if self.connector_worker is not None
            else None
        )
        samples = (
            dist_utils.drain_raiden_metric_samples(
                backends=backends,
                worker_rank=worker_rank,
            )
            if self.owns_raiden_telemetry_drain
            else {}
        )
        if self.connector_scheduler is not None:
            base_stats = self.connector_scheduler.get_stats()
            return RaidenOffloadingConnectorStats.from_base_stats(base_stats, samples)
        if self.connector_worker is not None:
            return RaidenOffloadingConnectorStats.from_base_stats(None, samples)
        return None

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        # `data` is inherited from vLLM's KVConnectorStats dataclass, which a
        # static checker cannot see through vllm's editable install.
        if data is not None:
            return RaidenOffloadingConnectorStats(
                # pyrefly: ignore[unexpected-keyword]
                data=data,
            )
        return RaidenOffloadingConnectorStats()

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return TPURaidenOffloadingPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )
