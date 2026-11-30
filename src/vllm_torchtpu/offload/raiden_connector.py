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
  report their destination blocks for automatic recomputation.

- Memory reuse (jobs_to_flush): Handled entirely scheduler-side. Fence-pending
  stores are cancelled before launching, while active transfers are drained
  synchronously before shipping metadata, preventing torn reads upon block reuse.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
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
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    OffloadKey,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.outputs import KVConnectorOutput

# A hybrid pool's block IDs are only unique within a group, so vLLM >= 0.31.0
# rejects invalid_block_ids for multi-KV-group models; failed loads go back as
# request-level failures via KVConnectorTransferResults.failed_recving.
_REQUEST_LEVEL_LOAD_FAILURES = "failed_recving" in getattr(
    KVConnectorOutput, "__dataclass_fields__", {}
)

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import lookup_log, victim
from vllm_torchtpu.offload.raiden_staging import (
    StagedStepOutput,
    StagedTransferScheduler,
    StagingBuffer,
    kv_cache_config_leaves,
    layout_from_tensors,
    padded_row_bytes,
    parse_staging_blocks,
    staging_extra_config,
    staging_hbm_reserve_bytes,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    get_offload_block_hash,
)
from vllm_torchtpu.offload.supersede import COUNTERS as SUPERSEDE_COUNTERS
from vllm_torchtpu.offload.supersede import MAP_CAP as SUPERSEDE_MAP_CAP
from vllm_torchtpu.offload.supersede import SupersedeTracker
from vllm_torchtpu.offload.tier_check import CHECK_FIELDS, TierCheck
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
    # Destination device blocks of failed loads, reported for scheduler recompute.
    failed_load_device_block_ids: list[int] = field(default_factory=list)
    # Requests with failed load jobs (used by request-level failure reporting on
    # vLLM >= 0.31.0 multi-KV-group schedulers where invalid_block_ids is rejected).
    failed_load_req_ids: set[str] = field(default_factory=set)
    # Tier check mode (offload/tier_check.py): (class, key, block) of entries
    # saved and of keys restored, for every worker to hash before the forward.
    tier_check_stores: list[tuple[str, bytes, int]] = field(default_factory=list)
    tier_check_loads: list[tuple[str, bytes, int]] = field(default_factory=list)
    # VLLM_TPU_OFFLOAD_FP4 (offload/fp4.py): (pool block, staging slot) to quantize and
    # (staging slot, pool block) to dequantize at start_load_kv, before the forward;
    # every worker acknowledges fp4_token once both have retired.
    fp4_quant: list[tuple[int, int]] = field(default_factory=list)
    fp4_dequant: list[tuple[int, int]] = field(default_factory=list)
    fp4_token: int = -1
    # Staged offload (`raiden_staging`) only.
    staging_packs: dict[int, tuple[list[int], list[int]]] = field(default_factory=dict)
    staging_urgent_packs: dict[int, tuple[list[int], list[int]]] = field(
        default_factory=dict
    )
    staging_unpacks: dict[int, tuple[list[int], list[int]]] = field(
        default_factory=dict
    )


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)
    # Tier check mode: per class, counts in tier_check.CHECK_FIELDS order.
    tier_check: dict[str, list[int]] = field(default_factory=dict)
    # VLLM_TPU_OFFLOAD_FP4: fp4_token -> ranks whose transcode for it has retired.
    fp4_done: dict[int, int] = field(default_factory=dict)
    # Staged offload: per-rank acks of retired unpacks, by part id.
    unpacked_jobs: dict[int, int] = field(default_factory=dict)

    def aggregate(self, other):
        assert isinstance(other, RaidenOffloadingWorkerMetadata)
        merged_completed = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged_completed[job_id] = merged_completed.get(job_id, 0) + v
        merged_fenced = dict(self.fenced_jobs)
        for job_id, v in other.fenced_jobs.items():
            merged_fenced[job_id] = merged_fenced.get(job_id, 0) + v
        merged_check = {name: list(v) for name, v in self.tier_check.items()}
        for name, v in other.tier_check.items():
            mine = merged_check.setdefault(name, [0] * len(v))
            merged_check[name] = [a + b for a, b in zip(mine, v)]
        merged_fp4 = dict(self.fp4_done)
        for token, v in other.fp4_done.items():
            merged_fp4[token] = merged_fp4.get(token, 0) + v
        merged_unpacked = dict(self.unpacked_jobs)
        for job_id, v in other.unpacked_jobs.items():
            merged_unpacked[job_id] = merged_unpacked.get(job_id, 0) + v
        # completed_jobs and transfer_stats are inherited from vLLM base dataclass.
        return RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=merged_completed,
            # pyrefly: ignore[unexpected-keyword]
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
            fenced_jobs=merged_fenced,
            tier_check=merged_check,
            fp4_done=merged_fp4,
            unpacked_jobs=merged_unpacked,
        )


_V1_UNLIMITED = 1 << 62   # cgroup v1 reports "no limit" as a page-rounded 2**63 - 1


def _own_cgroup_paths(proc_cgroup: str) -> tuple[str | None, str | None]:
    """This process's cgroup path for v2 (``0::<path>``) and for the v1 memory controller (``N:...memory...:<path>``)."""
    v2 = v1 = None
    try:
        with open(proc_cgroup) as f:
            for line in f:
                parts = line.rstrip("\n").split(":", 2)
                if len(parts) != 3:
                    continue
                hier, controllers, path = parts
                if hier == "0" and controllers == "":
                    v2 = path
                elif "memory" in controllers.split(","):
                    v1 = path
    except OSError:
        pass
    return v2, v1


def _cgroup_memory(
    root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup"
) -> dict[str, int | str | None]:
    """The container's memory: current, peak and limit bytes, and the files they came from (``source``).

    Tried in order, first readable usage wins:
      v2 at this process's own cgroup (``<root><path>/memory.{current,peak,max}``; a container that sees the host
      hierarchy, as CP3's serving container appears to, has no ``memory.*`` files at the root), then v2 at the root
      (a namespaced container), then v1 at the own path and at the root
      (``<root>/memory[<path>]/memory.{usage_in_bytes,max_usage_in_bytes,limit_in_bytes}``).
    "No limit" (v2 ``max``, v1 >= 2**62) reads as None. Nothing readable: all None, ``source`` = "none".
    """

    def read(path: str) -> int | None:
        try:
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None

    v2, v1 = _own_cgroup_paths(proc_cgroup)
    cands: list[tuple[str, str, tuple[str, str, str]]] = []
    v2_files = ("memory.current", "memory.peak", "memory.max")
    v1_files = ("memory.usage_in_bytes", "memory.max_usage_in_bytes", "memory.limit_in_bytes")
    if v2 and v2 != "/":
        cands.append(("v2:own", root + v2, v2_files))
    cands.append(("v2:root", root, v2_files))
    if v1 and v1 != "/":
        cands.append(("v1:own", f"{root}/memory{v1}", v1_files))
    cands.append(("v1:root", f"{root}/memory", v1_files))
    for source, base, (cur_f, peak_f, max_f) in cands:
        current = read(f"{base}/{cur_f}")
        if current is None:
            continue
        limit = read(f"{base}/{max_f}")
        if limit is not None and source.startswith("v1") and limit >= _V1_UNLIMITED:
            limit = None
        return {"current": current, "peak": read(f"{base}/{peak_f}"), "max": limit, "source": source}
    return {"current": None, "peak": None, "max": None, "source": "none"}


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
        tensors = [layer_kv_cache] if isinstance(layer_kv_cache, torch.Tensor) else layer_kv_cache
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
    kv_cache_config, kv_caches, pool_storages, group_regions, num_blocks, kind="main"
):
    """VLLM_TPU_OFFLOAD_FP4: this worker's regions of the groups the plan calls
    ``kind`` (``main``; ``gdn`` with VLLM_TPU_OFFLOAD_FP4_GDN) as the model's typed
    region tensors, with one staging buffer each; registered for
    raiden_store._tier_worker."""
    from vllm_torchtpu.models.vllm.qwen4_exp.offload import tier_group_kind
    from vllm_torchtpu.offload import fp4

    regions: set[int] = set()
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        names = list(group.layer_names)
        if not names:
            continue  # a group with no layers on this pipeline stage
        if tier_group_kind(group.kv_cache_spec, names) == kind:
            regions.update(group_regions[gid])
            if kind == "gdn":
                # The GDN transform reads every row as FP32 words (fp4.quantize_gdn_pages).
                from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import (
                    POOLED_GDN_CONV_STATE_DTYPE,
                )

                dtypes = tuple(getattr(group.kv_cache_spec, "dtypes", ()))
                if (
                    POOLED_GDN_CONV_STATE_DTYPE != torch.float32
                    or len(dtypes) < 2
                    or dtypes[1] != torch.float32
                ):
                    raise ValueError(
                        "VLLM_TPU_OFFLOAD_FP4_GDN needs FP32 GDN state (conv "
                        f"{POOLED_GDN_CONV_STATE_DTYPE}, spec dtypes {dtypes})"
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


def _build_tier_check(connector_worker, kv_caches, group_regions) -> TierCheck:
    """The worker's check: per class, the raw region tensors it registers here (the
    tensors the model allocated, ``[num_blocks, *page]``, not reinterpreted views)."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.kv_cache_materializer import layer_to_pool_index

    kv_cache_config = connector_worker.kv_cache_config
    plan = connector_worker.spec.tier_plan
    assert plan is not None
    index = layer_to_pool_index(kv_cache_config)
    raw: dict[int, torch.Tensor] = {}
    for name, layer_kv_cache in kv_caches.items():
        if name not in index:
            continue
        for tensor in (
            [layer_kv_cache]
            if isinstance(layer_kv_cache, torch.Tensor)
            else layer_kv_cache
        ):
            storage = tensor.untyped_storage()
            if (
                tensor.storage_offset() == 0
                and tensor.is_contiguous()
                and tensor.shape[0] == kv_cache_config.num_blocks
                and tensor.numel() * tensor.element_size() == storage.nbytes()
            ):
                raw.setdefault(index[name], tensor)
    regions: dict[str, list[torch.Tensor]] = {}
    live: dict[str, int] = {}
    rank = parallel_state.get_world_group().rank_in_group
    for tier_class in plan.classes:
        if tier_class.shard_of is not None and not tier_class.worker_regions[rank]:
            # TIER-X2: another shard of the class moves this rank's rows.
            regions[tier_class.name] = []
            live[tier_class.name] = tier_class.row_bytes
            continue
        own = sorted({r for g in tier_class.groups for r in group_regions[g]})
        missing = [r for r in own if r not in raw]
        if missing:
            raise ValueError(
                "VLLM_TPU_OFFLOAD_TIER_CHECK: no tensor spans pool regions "
                f"{missing} whole, so the {tier_class.name} rows cannot be read"
            )
        regions[tier_class.name] = [raw[r] for r in own]
        live[tier_class.name] = tier_class.row_bytes
    logger.info(
        "TPURaidenOffloadingConnector: tier check mode on, rank %d hashes classes %s",
        rank,
        {name: len(r) for name, r in regions.items() if r},
    )
    return TierCheck(regions, live, rank)


def divergent_hits_restore_state(
    kv_cache_config: KVCacheConfig, offloaded_group_ids: Iterable[int]
) -> bool:
    """Whether every load from this host tier restores every prefix-cacheable
    recurrent-state (Mamba/GDN/PLE) group at its ending boundary
    (``VLLM_TPU_OFFLOAD_DIVERGENT_HITS``)."""
    from vllm.v1.kv_cache_interface import MambaSpec

    state = {
        gid
        for gid, group in enumerate(kv_cache_config.kv_cache_groups)
        if group.kv_cache_spec.prefix_cacheable
        and isinstance(group.kv_cache_spec, MambaSpec)
    }
    return bool(state) and state <= set(offloaded_group_ids)


@dataclass
class _ParkedStore:
    """A store job parked until every worker rank acknowledges the device fence."""

    keys: list[OffloadKey]
    device_block_ids: list[int]
    acks: int = 0


# -- q38 PSTEP-VASYNC (VLLM_TPU_OFFLOAD_VICTIM_ASYNC; default 0 = off) ----------
#
# The victim policy stores a block when BlockPool.get_new_blocks evicts it, and
# get_new_blocks hands that block to its new owner in the same schedule pass, so
# the store must drain before the pass's metadata ships (_store_victims). With
# the key set to N > 0 the scheduler also evicts ahead: after the pass's own
# victims drained, it takes up to N cached blocks from the head of each pool's
# free queue (the blocks the next allocations would evict), removes them from
# the free queue and from the prefix cache, submits their store job and does not
# wait. The blocks are held out of the free queue ("parked") until the manager
# reports the job terminal (a FinishedJob record, read by a non-blocking poll at
# the next pass's first allocation and at build_connector_meta); only then do
# they go back to the head of the free queue, hashless, so the next allocations
# take them without evicting (and without a synchronous store). The pool still
# counts parked blocks as free; an allocation that needs more blocks than the
# free queue holds drains this pool's parked jobs first, oldest first, with
# today's synchronous drain. Device programs are unchanged.

_VASYNC: _VictimAsync | None = None


def _patch_block_pool_victim_async() -> None:
    """Wraps ``BlockPool.get_new_blocks`` and ``BlockPool.get_num_free_blocks``
    at class level; inert unless a ``_VictimAsync`` is active. Installed after
    ``victim.patch_block_pool_victims`` (its allocation window and victim record
    stay inside this wrapper). Idempotent."""
    from vllm.v1.core.block_pool import BlockPool

    if BlockPool.__dict__.get("_q38_vasync_patch", False):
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
    BlockPool._q38_vasync_patch = True


@dataclass
class _ParkedVictims:
    """The source blocks of one asynchronous victim store job, held out of the
    free queue and out of the prefix cache until the job is terminal."""

    pool: object
    blocks: list
    queued_at: float


class _VictimAsync:
    """VLLM_TPU_OFFLOAD_VICTIM_ASYNC state of one scheduler connector (the
    EngineCore process; the scheduler thread is the only caller)."""

    def __init__(self, sched: TPURaidenOffloadingScheduler, reserve: int):
        self.sched = sched
        self.reserve = reserve
        self.tap = sched._victim_tap
        self.fatal = bool(sched.__dict__.get("_fatal_drain", False))
        # Pools whose allocations evicted a block the policy stores.
        self.pools: dict[int, object] = {}
        # job_id -> parked blocks, in submission order.
        self.parked: dict[int, _ParkedVictims] = {}
        self.count: dict[int, int] = {}
        # Records of other jobs a reclaim polled before build_connector_meta;
        # the next poll_finished_jobs returns them first.
        self.stash: list = []
        # Jobs a timed-out drain gave up (single store only): their late
        # records are dropped, never echoed.
        self.abandoned: set[int] = set()
        self.reclaimed_at: int | None = None
        manager = sched._raiden_manager
        # The manager's own chain (lookup_log's wrappers, then the class).
        self._poll = manager.poll_finished_jobs
        self._drain = manager.drain_jobs
        # Every poll of the manager's jobs goes through _route: a parked job's
        # record releases its blocks and never reaches the workers' echo (vLLM's
        # update_connector_output knows no victim job ids).
        manager.poll_finished_jobs = self.poll_finished_jobs

    def parked_blocks(self, pool) -> int:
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
        self._tel("victim_async_park_us", int((time.perf_counter() - rec.queued_at) * 1e6))

    def _route(self, finished: list) -> list:
        """Releases the blocks of every parked job whose terminal record is in
        ``finished`` (each job only its own blocks); returns the other records."""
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

    def poll_finished_jobs(self) -> list:
        out = self.stash + self._route(self._poll())
        self.stash = []
        return out

    def reclaim(self) -> None:
        """Non-blocking: frees the blocks of parked jobs the manager reports terminal."""
        if self.parked:
            self.stash.extend(self._route(self._poll()))

    def before_alloc(self, pool, num_blocks: int) -> None:
        if self.parked and self.reclaimed_at != self.tap.step:
            # Once per pass, before its first allocation.
            self.reclaimed_at = self.tap.step
            self.reclaim()
        queue = pool.free_block_queue
        if num_blocks <= queue.num_free_blocks or not self.count.get(id(pool), 0):
            return
        # The free queue would run dry: today's synchronous drain, on this
        # pool's parked jobs, oldest first, until the queue holds the request.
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
                    f"{job_id} ({len(self.parked[job_id].blocks)} blocks) did not finish within the "
                    "drain timeout; its source blocks are about to be reused under a "
                    "live transfer, so the engine stops before they return to the "
                    "free queue (VLLM_TPU_OFFLOAD_VICTIM_ASYNC). Rerun."
                )
            rec = self.parked.pop(job_id)
            if not finished:
                # Without the tier classes a timed-out drain poisons the job
                # (it finalizes as a failure and publishes nothing), as today.
                self.abandoned.add(job_id)
            self._release(rec, bool(finished) and finished[0].success)
            self._tel("victim_async_fallback_jobs")
        self._tel("victim_async_fallbacks")
        self._tel("victim_async_fallback_us", int((time.perf_counter() - t0) * 1e6))

    def top_up(self, step: int) -> None:
        """Evicts ahead: parks eligible cached blocks from the head of each pool's
        free queue and stores them without waiting, until N blocks at the head
        (or parked) need no store when allocated."""
        from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id

        t0 = time.perf_counter()
        sched = self.sched
        manager = sched._raiden_manager
        min_age, groups = sched._victim_min_age, sched._victim_groups
        freed_at = self.tap.freed_at
        tracker = sched.__dict__.get("_superseded_tracker")
        sup = sched.__dict__.get("_supersede")
        for pool in list(self.pools.values()):
            queue = pool.free_block_queue
            watched = getattr(pool, "_reuse_watchers", None) or {}
            have = self.count.get(id(pool), 0)
            take: list = []
            keys: list[OffloadKey] = []
            seen: set[OffloadKey] = set()
            tail = queue.fake_free_list_tail
            block = queue.fake_free_list_head.next_free_block
            fp4_active = bool(sched.__dict__.get("_fp4", False))
            fp4_kind_of = getattr(manager, "fp4_kind_of", None) if fp4_active else None
            scan_cap = max(self.reserve * 4, 256) if fp4_active else self.reserve
            scanned = 0
            # Every block walked needs no store when allocated: it stays (as
            # it needs none) or it is parked and comes back hashless. With
            # VLLM_TPU_OFFLOAD_FP4_ASYNC_KEYS, FP4 blocks are skipped so main KV
            # stays on its slot-quantize path while non-FP4 keys/gdn/ple store async.
            while (
                block is not None
                and block is not tail
                and have < self.reserve
                and scanned < scan_cap
            ):
                scanned += 1
                block_hash = block.block_hash
                if block_hash is None or block.is_null or block.block_id in watched:
                    have += 1
                    block = block.next_free_block
                    continue
                group = get_group_id(block_hash)
                freed = freed_at.get(block.block_id)
                if group not in groups or freed is None or step - freed < min_age:
                    have += 1
                    block = block.next_free_block
                    continue
                key = make_offload_key(get_block_hash(block_hash), group)
                if callable(fp4_kind_of) and fp4_kind_of(key) is not None:
                    # Leave FP4-kind blocks for reactive slot quantization.
                    block = block.next_free_block
                    continue
                have += 1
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
                    kept_set = {k for k, _ in kept_pairs}
                    skipped_blocks = [b for k, b in zip(keys, take) if k not in kept_set]
                    if skipped_blocks:
                        queue.prepend_n(skipped_blocks)
                    take = [b for k, b in zip(keys, take) if k in kept_set]
                    keys = [k for k in keys if k in kept_set]
                    if not take:
                        continue
            if sup is not None:
                if sup.pool is None:
                    sup.pool = pool
                kept_pairs, sup_skipped = sup.filter_victims(
                    [(k, b.block_id) for k, b in zip(keys, take)],
                    get_offload_group_idx,
                )
                if sup_skipped:
                    self._tel("ck_skip_superseded", sup_skipped)
                    kept_set = {k for k, _ in kept_pairs}
                    skipped_blocks = [b for k, b in zip(keys, take) if k not in kept_set]
                    if skipped_blocks:
                        queue.prepend_n(skipped_blocks)
                    take = [b for k, b in zip(keys, take) if k in kept_set]
                    keys = [k for k in keys if k in kept_set]
                    if not take:
                        continue
            want = set(manager.prepare_victim_store(keys))
            store = [(k, b) for k, b in zip(keys, take) if k in want]
            idle = [b for k, b in zip(keys, take) if k not in want]
            if idle:
                # Already on the host (or being stored): nothing to wait for.
                queue.prepend_n(idle)
                self._tel("victim_async_resident", len(idle))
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
            f"victim_async_jobs={len(self.parked)} victim_async_reserve={self.reserve}"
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

    _staged_rescue = False
    _fresh_block_ids: set[int] | None = None
    _staged: StagedTransferScheduler | None = None

    def __init__(
        self,
        spec: TPURaidenStoreOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(spec, vllm_config, kv_cache_config)
        assert isinstance(
            self.manager, (RaidenOffloadingManager, TieredOffloadingManager)
        )
        self._raiden_manager: RaidenOffloadingManager | TieredOffloadingManager = (
            self.manager
        )
        self._fence_pending: dict[int, _ParkedStore] = {}
        # VLLM_TPU_OFFLOAD_DIVERGENT_HITS: every tier load restores the state
        # groups at its boundary (read by supports_divergent_local_hybrid_hits).
        self._restores_state = divergent_hits_restore_state(
            kv_cache_config, [g.group_idx for g in self.config.kv_group_configs]
        )
        # With the tier classes a drain that times out stops the engine: the
        # source blocks are about to be reused under a live DMA, and a save
        # that lands later would publish their new bytes under the old hash.
        self._fatal_drain = isinstance(self.manager, TieredOffloadingManager)
        lookup_log.install_restore_log(
            self._raiden_manager,
            self.manager.bytes_of_keys
            if isinstance(self.manager, TieredOffloadingManager)
            else spec.bytes_per_block_all_ranks,
        )
        if victim.host_tier_policy() == "victim":
            self._enable_victim_policy(spec, vllm_config)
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
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE:
            self._enable_exclusive_restore()
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED:
            self._enable_supersede()
        if tpu_envs.VLLM_TPU_OFFLOAD_VICTIM_ASYNC:
            self._enable_victim_async(tpu_envs.VLLM_TPU_OFFLOAD_VICTIM_ASYNC)
        extra_cfg = getattr(spec, "extra_config", None) or {}
        staging_blocks = getattr(spec, "staging_blocks", 0) or parse_staging_blocks(
            extra_cfg
        )
        self._staged_rescue = bool(tpu_envs.TPU_RAIDEN_STAGED_RESCUE) and bool(
            staging_blocks
        )
        if staging_blocks:
            from vllm_torchtpu.offload.raiden_store import is_multi_shapes_geometry

            per_block = getattr(spec, "per_block_shape", None)
            if per_block is not None and not is_multi_shapes_geometry(per_block):
                raise ValueError(
                    "TPURaidenOffloadingConnector: staging_blocks is for multi-shape KV caches"
                )
            world_size = max(1, int(getattr(spec, "world_size", 1) or 1))
            bpb = int(getattr(spec, "bytes_per_block_all_ranks", 0) or 0)
            row_bytes = padded_row_bytes(bpb // world_size) if bpb > 0 else 0
            self._staged = StagedTransferScheduler(
                self._raiden_manager,
                staging_blocks,
                self.config.num_workers,
                row_bytes=row_bytes,
                store_reserve=tpu_envs.TPU_RAIDEN_STAGING_STORE_RESERVE,
            )
            logger.info(
                "TPURaidenOffloadingConnector: staged offload on (scheduler): "
                "%d staging rows of ~%d bytes per rank, parts of <= %d blocks; "
                "%d rows reserved for stores, staged rescue %s",
                staging_blocks,
                row_bytes,
                self._staged.max_part_rows,
                self._staged.store_reserve,
                self._staged_rescue,
            )

    def attach_block_pool(self, block_pool) -> None:
        """Track fresh block allocations for TPU_RAIDEN_STAGED_RESCUE."""
        if not self._staged_rescue:
            return
        if not getattr(block_pool, "_tpu_raiden_fresh_watch", False):
            fresh: set[int] = set()
            orig_get_new = block_pool.get_new_blocks

            def watched_get_new_blocks(num_blocks: int):
                blocks = orig_get_new(num_blocks)
                fresh.update(b.block_id for b in blocks)
                return blocks

            block_pool.get_new_blocks = watched_get_new_blocks
            block_pool._tpu_raiden_fresh_watch = True
            self._fresh_block_ids = fresh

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

    def touch_load_keys(self, request: Request, start: int, end: int) -> int:
        """Refresh host-tier entries [start, end) on arrival (VLLM_TPU_ARRIVAL_TOUCH)."""
        hashes = request.block_hashes
        keys: list[OffloadKey] = []
        for group in self.config.kv_group_configs:
            tpc, step = group.tokens_per_chunk, group.hashes_per_chunk
            stop = min(end // tpc, len(hashes) // step)
            window = group.sliding_window_size_in_chunks
            first = start // tpc if window is None else max(stop - window, 0)
            keys.extend(
                make_offload_key(hashes[(chunk + 1) * step - 1], group.group_idx)
                for chunk in range(first, stop)
            )
        if keys:
            self._raiden_manager.touch_run(keys)
        return len(keys)

    # -- victim policy (QWEN4_EXP_HOST_TIER_POLICY=victim; offload/victim.py) --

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
        victim.patch_block_pool_victims()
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
        """VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE: a landed load's host copy is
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
            "landed load's host copy is evicted with KVCacheStore.evict once "
            "its request is scheduled; HBM eviction stores it again); %s",
            "classes " + ",".join(c.name for c in manager.classes)
            if isinstance(manager, TieredOffloadingManager)
            else "single store",
        )

    def _enable_supersede(self) -> None:
        """VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED (offload/supersede.py): victim
        stores skip a checkpoint whose chain has a later boundary resident, and a
        finished request demotes its chain's older boundaries in the state classes.
        Only with the victim policy and local DRAM tier classes (no TIER-X2)."""
        manager = self._raiden_manager
        if not self.__dict__.get("_victim", False) or not isinstance(
            manager, TieredOffloadingManager
        ):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED "
                f"needs {victim.POLICY_ENV}=victim and VLLM_TPU_OFFLOAD_TIER_CLASSES=1"
            )
        if any(c.shard_of is not None for c in manager.classes):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED "
                "serves the local DRAM classes only, not TIER-X2 shards"
            )
        state = {g for c in manager.classes if c.per_checkpoint for g in c.groups}
        configs = [g for g in self.config.kv_group_configs if g.group_idx in state]
        steps = {g.hashes_per_chunk for g in configs}
        probe = b"\x01" * 8
        if (
            not configs
            or len(steps) != 1
            or bytes(make_offload_key(probe, 3))[:-4] != probe
            or get_offload_group_idx(make_offload_key(probe, 3)) != 3
        ):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED "
                f"needs offloaded state groups of one chunk geometry (got {sorted(state)}, "
                f"hashes per chunk {sorted(steps)}) and keys of block hash + group"
            )
        manager.set_demote(True)
        tracker = SupersedeTracker(
            sorted(g.group_idx for g in configs),
            steps.pop(),
            make_offload_key,
            manager.holds,
            manager.demote,
        )
        tap = self._victim_tap
        base_on_evict = tap.on_evict

        def on_evict(pool, block, _base=base_on_evict, _tracker=tracker):
            _tracker.pool = pool
            _base(pool, block)

        tap.on_evict = on_evict
        self._supersede = tracker
        tel = self.telemetry
        for name in SUPERSEDE_COUNTERS:
            tel.setdefault(name, 0)
        logger.info(
            "TPURaidenOffloadingConnector: superseded state demotion on (victim stores "
            "skip a checkpoint whose chain holds a later boundary; a finished request "
            "demotes its older boundaries in the state classes, evicted first); state "
            "groups %s, classes %s, map cap %d",
            sorted(g.group_idx for g in configs),
            ",".join(c.name for c in manager.classes if c.per_checkpoint),
            SUPERSEDE_MAP_CAP,
        )

    def _enable_victim_async(self, reserve: int) -> None:
        """VLLM_TPU_OFFLOAD_VICTIM_ASYNC=N: evict ahead up to N blocks a pool and
        store them without waiting (see _VictimAsync). Only with the victim
        policy, whose evictions it moves ahead of the allocations."""
        global _VASYNC
        if not self.__dict__.get("_victim", False):
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_VICTIM_ASYNC needs "
                f"{victim.POLICY_ENV}=victim (it stores the blocks HBM evicts)"
            )
        if self.__dict__.get("_fp4", False) and not tpu_envs.VLLM_TPU_OFFLOAD_FP4_ASYNC_KEYS:
            raise ValueError(
                "TPURaidenOffloadingConnector: VLLM_TPU_OFFLOAD_VICTIM_ASYNC cannot "
                "be combined with VLLM_TPU_OFFLOAD_FP4 without "
                "VLLM_TPU_OFFLOAD_FP4_ASYNC_KEYS=1 (FP4 victim stores stage "
                "through device quantization)"
            )
        if _VASYNC is not None and _VASYNC.sched is not self:
            raise RuntimeError("a VLLM_TPU_OFFLOAD_VICTIM_ASYNC scheduler is already active")
        _patch_block_pool_victim_async()
        self._vasync = _VictimAsync(self, reserve)
        _VASYNC = self._vasync
        logger.info(
            "TPURaidenOffloadingConnector: victim stores asynchronous (evict ahead up "
            "to %d blocks a pool, held out of the free queue until each store job is "
            "terminal; an allocation the free queue cannot hold drains them first); %s",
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
        if keep and (sup := self.__dict__.get("_supersede")) is not None:
            keep, skipped = sup.filter_victims(keep, get_offload_group_idx)
            tel["ck_skip_superseded"] = tel.get("ck_skip_superseded", 0) + skipped
        if keep:
            manager = self._raiden_manager
            source = dict(keep)
            keys = manager.prepare_victim_store([k for k, _ in keep])
            tel["victim_resident"] = tel.get("victim_resident", 0) + len(keep) - len(keys)
            if keys and self.__dict__.get("_fp4", False):
                # The FP4 classes go through staging: quantized by the workers at
                # this step's start_load_kv (before the new owners' forward), saved
                # from the slots once acknowledged; no drain for them. One job a
                # kind (main; gdn with VLLM_TPU_OFFLOAD_FP4_GDN), each with its own
                # slot pool.
                by_kind: dict[str, list[OffloadKey]] = {}
                rest = []
                for k in keys:
                    kind = manager.fp4_kind_of(k)
                    if kind is None:
                        rest.append(k)
                    else:
                        by_kind.setdefault(kind, []).append(k)
                keys = rest
                dropped_hashes_by_kind: dict[str, set[bytes]] = {}
                for kind, ks4 in by_kind.items():
                    sfx = "" if kind == "main" else f"_{kind}"
                    if len(ks4) > manager.fp4_free_by_kind().get(kind, 0):
                        t_d = time.perf_counter()
                        freed = manager.fp4_drain_store_slots(kind, len(ks4))
                        if freed:
                            dslots = "fp4_victim_drain_slots" + sfx
                            dus = "fp4_victim_drain_us" + sfx
                            tel[dslots] = tel.get(dslots, 0) + freed
                            tel[dus] = tel.get(dus, 0) + int(
                                (time.perf_counter() - t_d) * 1e6
                            )
                    job4 = self._generate_job_id()
                    kept4, slots, dropped4 = manager.fp4_bind_store_partial(job4, ks4)
                    if kept4:
                        blocks4 = [source[k] for k in kept4]
                        self._fp4_step_quant.extend(zip(blocks4, slots))
                        self._fp4_step_victims.append((job4, kept4, blocks4))
                        name = "fp4_victim_keys" + sfx
                        tel[name] = tel.get(name, 0) + len(kept4)
                    if dropped4:
                        manager.on_store_job_cancelled(dropped4)
                        name = "fp4_victim_no_slot" + sfx
                        tel[name] = tel.get(name, 0) + len(dropped4)
                        if kept4:
                            pname = "fp4_victim_partial" + sfx
                            tel[pname] = tel.get(pname, 0) + 1
                        dropped_hashes_by_kind.setdefault(kind, set()).update(
                            get_offload_block_hash(k) for k in dropped4
                        )
                if keys and dropped_hashes_by_kind:
                    # Keep paired non-FP4 classes synchronized (keys with main; ple
                    # with gdn) so dropped FP4 victims never store orphan twins that
                    # evict live paired entries and strand live main blocks.
                    drop_keys_hashes = dropped_hashes_by_kind.get("main", ())
                    drop_ple_hashes = dropped_hashes_by_kind.get("gdn", ())
                    synced_drop: list[OffloadKey] = []
                    kept_rest: list[OffloadKey] = []
                    for k in keys:
                        c_kind = manager.classes[manager.class_of(k)].kind
                        if (
                            c_kind == "keys"
                            and drop_keys_hashes
                            and get_offload_block_hash(k) in drop_keys_hashes
                        ) or (
                            c_kind == "ple"
                            and drop_ple_hashes
                            and get_offload_block_hash(k) in drop_ple_hashes
                        ):
                            synced_drop.append(k)
                        else:
                            kept_rest.append(k)
                    if synced_drop:
                        manager.on_store_job_cancelled(synced_drop)
                        tel["fp4_victim_synced_drop"] = (
                            tel.get("fp4_victim_synced_drop", 0) + len(synced_drop)
                        )
                    keys = kept_rest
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
                    tel["victim_store_keys"] = tel.get("victim_store_keys", 0) + len(keys)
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

    # Cumulative host-tier counters, logged every VLLM_TPU_OFFLOAD_TELEMETRY_S
    # seconds (60 by default; <= 0 turns the line off) with the container's
    # memory, so a serving log shows the tier working and its host footprint.
    # Created lazily: tests build this scheduler without __init__.
    _TELEMETRY_KEYS = (
        "loads", "load_keys", "loads_done", "failed_load_blocks",
        "stores", "store_keys", "stores_done", "stores_cancelled",
    )

    @property
    def telemetry(self) -> dict[str, int]:
        return self.__dict__.setdefault(
            "_telemetry", dict.fromkeys(self._TELEMETRY_KEYS, 0)
        )

    def telemetry_line(self) -> str:
        mem = _cgroup_memory()
        def gib(v) -> str:
            return "n/a" if v is None else f"{v / 1024**3:.1f}GiB"
        counters = " ".join(f"{k}={v}" for k, v in self.telemetry.items())
        line = (
            f"offload-tier telemetry: {counters} fence_pending={len(self._fence_pending)} "
            f"mem_current={gib(mem['current'])} mem_peak={gib(mem['peak'])} "
            f"mem_max={gib(mem['max'])} mem_src={mem['source']}"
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
        if self.__dict__.get("_excl", False):
            stats = manager.excl_stats()
            if isinstance(stats, dict):
                stats = [stats]
            totals = {
                k: sum(s.get(k, 0) for s in stats)
                for k in (
                    "calls",
                    "asked",
                    "evicted",
                    "abandoned",
                    "deferred",
                    "dropped",
                    "discarded",
                )
            }
            erased_cnt = getattr(manager, "erased_keys_count", None)
            if callable(erased_cnt):
                totals["awaiting"] = int(erased_cnt())
            line += " excl_restore=" + ",".join(f"{k}:{v}" for k, v in totals.items())
        unhashed = self.__dict__.get("_tier_check_unhashed", {})
        for name, counts in sorted(self.__dict__.get("_tier_check_totals", {}).items()):
            fields = " ".join(f"{k}={v}" for k, v in zip(CHECK_FIELDS, counts))
            line += f" tier_check[{name}] {fields} unhashed={unhashed.get(name, 0)}"
        if isinstance(manager, TieredOffloadingManager):
            x2 = manager.x2_stats()
            if x2 is not None:
                line += " tier_x2=" + ",".join(f"{k}:{v}" for k, v in x2.items())
        if (sup := self.__dict__.get("_supersede")) is not None:
            stats = manager.demote_stats()
            line += f" {sup.telemetry()} tier_demote=" + ",".join(
                f"{k}:{v}" for k, v in stats.items()
            )
        vasync = self.__dict__.get("_vasync")
        if vasync is not None:
            line += " " + vasync.telemetry()
        return line

    def _maybe_log_telemetry(self) -> None:
        period = float(os.environ.get("VLLM_TPU_OFFLOAD_TELEMETRY_S", "60"))
        if period <= 0:
            return
        now = time.monotonic()
        next_at = self.__dict__.setdefault("_telemetry_next", now + period)
        if now >= next_at:
            self.__dict__["_telemetry_next"] = now + period
            logger.info("%s", self.telemetry_line())

    def _state_checkpoint_keys_at(
        self, req_id: str, boundary_tokens: int
    ) -> list[OffloadKey]:
        """State-group offload keys anchored at ``boundary_tokens`` for ``req_id``."""
        if boundary_tokens <= 0:
            return []
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return []
        from vllm.v1.kv_cache_interface import MambaSpec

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
        from vllm.v1.kv_cache_interface import MambaSpec

        tpcs = [
            g.tokens_per_chunk
            for g in self.config.kv_group_configs
            if isinstance(g.kv_cache_spec, MambaSpec) and g.tokens_per_chunk > 0
        ]
        return max(tpcs) if tpcs else 0

    def get_num_new_matched_tokens(self, request, num_computed_tokens, *args, **kwargs):
        out = super().get_num_new_matched_tokens(request, num_computed_tokens, *args, **kwargs)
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
        if self.__dict__.get("_excl", False) and out[0] is not None:
            self._count_recent_erase_miss(request, num_computed_tokens, out[0])
        if lookup_log.enabled():
            try:
                lookup_log.log_lookup(self, request, num_computed_tokens, out[0])
            except Exception:  # a diagnostic must never fail a schedule pass
                logger.exception("prefix-lookup: line failed for %s", request.request_id)
        return out

    # A miss on a key erased less than this long ago is counted as a miss in
    # the exclusive tier's erase window (offload-tier telemetry).
    _RECENT_ERASE_S = 2.0
    _erase_miss_req_ids: set[str] | None = None

    def _count_recent_erase_miss(
        self, request: Request, num_computed_tokens: int, num_hit_tokens: int
    ) -> None:
        """Telemetry only, exclusive tier: once per request, count a lookup
        whose first missing chunk key was erased less than `_RECENT_ERASE_S`
        ago."""
        manager = self._raiden_manager
        erased_cnt = getattr(manager, "erased_keys_count", None)
        if not callable(erased_cnt) or erased_cnt() == 0:
            return
        seen = self.__dict__.get("_erase_miss_req_ids")
        if seen is None:
            seen = self._erase_miss_req_ids = set()
        req_id = request.request_id
        if req_id in seen:
            return
        prompt = int(
            getattr(request, "num_prompt_tokens", getattr(request, "num_tokens", 0))
            or 0
        )
        stop = int(num_computed_tokens) + int(num_hit_tokens)
        missing = prompt - stop
        if missing <= 0:
            return
        hashes = getattr(request, "block_hashes", None)
        if not hashes:
            return
        for group in self.config.kv_group_configs:
            tpc, step = group.tokens_per_chunk, group.hashes_per_chunk
            if tpc <= 0 or step <= 0:
                continue
            chunk_idx = stop // tpc
            h_idx = (chunk_idx + 1) * step - 1
            if h_idx >= len(hashes):
                continue
            key = make_offload_key(hashes[h_idx], group.group_idx)
            age = manager.erased_age(key)
            if 0.0 <= age < self._RECENT_ERASE_S:
                if len(seen) > 1 << 16:
                    seen.clear()
                seen.add(req_id)
                self.telemetry["miss_erased_2s"] = (
                    self.telemetry.get("miss_erased_2s", 0) + 1
                )
                self.telemetry["miss_erased_2s_tokens"] = (
                    self.telemetry.get("miss_erased_2s_tokens", 0) + missing
                )
                return

    def _release_scheduled_erases(self, scheduler_output: SchedulerOutput) -> None:
        """Exclusive tier: evict the host copy of the landed loads of the
        requests this step schedules. Their loaded blocks were cached when
        they left WAITING_FOR_REMOTE_KVS and are hittable from the next
        `schedule()` on, so the prefix stays in at least one tier. A request
        preempted in this step is skipped (and keeps its host copy)."""
        manager = self._raiden_manager
        has_pending = getattr(manager, "has_pending_erase", None)
        if callable(has_pending):
            if not has_pending():
                return
        elif not getattr(manager, "_pending_erase", None):
            return
        preempted = set(getattr(scheduler_output, "preempted_req_ids", None) or ())
        for req_id in preempted:
            manager.drop_pending_erase(req_id)
        scheduled = [r.req_id for r in scheduler_output.scheduled_new_reqs]
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        resumed = getattr(cached, "resumed_req_ids", None)
        if resumed:
            scheduled.extend(resumed)
        to_release = [r for r in scheduled if r not in preempted]
        if to_release:
            manager.release_pending_erase(to_release)

    def request_finished(self, request: Request, *args, **kwargs):
        if self.__dict__.get("_excl", False):
            # Finished (aborted) before it was scheduled: keep the host copy.
            self._raiden_manager.drop_pending_erase(request.request_id)
            seen = self.__dict__.get("_erase_miss_req_ids")
            if seen:
                seen.discard(request.request_id)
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
        out = super().request_finished(request, *args, **kwargs)
        sup = self.__dict__.get("_supersede")
        if sup is not None:
            tel = self.telemetry
            try:
                _, demoted = sup.on_finished(request.block_hashes)
            except Exception:  # placement bookkeeping must never fail a finish
                tel["ck_sup_errors"] = tel.get("ck_sup_errors", 0) + 1
                logger.exception(
                    "supersede: finish bookkeeping failed for %s", request.request_id
                )
            else:
                tel["ck_sup_finished"] = tel.get("ck_sup_finished", 0) + 1
                tel["ck_demote_superseded"] = tel.get("ck_demote_superseded", 0) + demoted
        return out

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        reallocated: set[int] | None = None
        if self._staged_rescue and self._fresh_block_ids is not None:
            reallocated = set(self._fresh_block_ids)
            self._fresh_block_ids.clear()
        if self.__dict__.get("_excl", False):
            self._release_scheduled_erases(scheduler_output)
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        if self._staged is not None:
            urgent_reqs = getattr(self, "_wb_urgent", None) or set()
            self._wb_urgent = set()
            return self._build_staged_meta(
                meta, self._staged, urgent_reqs, reallocated=reallocated
            )
        fp4 = self.__dict__.get("_fp4", False)
        pre_finished: list = []
        if fp4:
            self._fp4_step_quant = []
            self._fp4_step_victims = []
            # Reap completed Raiden jobs (especially finished FP4 victim stores)
            # before _store_victims() and _submit_fp4_deferred_loads() so their
            # staging slots are reusable immediately this step.
            pre_finished = self._raiden_manager.poll_finished_jobs()
        if self.__dict__.get("_victim", False):
            # Before anything else ships: this step's allocations may reuse
            # the victims' blocks.
            self._store_victims()

        manager = self._raiden_manager

        # Park new store jobs: wait for all ranks to complete device fence.
        new_fence_ids: set[int] = set()
        for job_id, job in meta.store_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert isinstance(dst_spec, RaidenLoadStoreSpec)
            device_block_ids = src_spec.block_ids.tolist()
            assert len(device_block_ids) == len(dst_spec.keys), (
                len(device_block_ids),
                len(dst_spec.keys),
            )
            self._fence_pending[job_id] = _ParkedStore(
                keys=dst_spec.keys, device_block_ids=device_block_ids
            )
            new_fence_ids.add(job_id)

        load_destinations: set[int] = set()
        finished_store_ids: list[int] = []
        finished_loads: dict[int, str] = {}
        failed_load_block_ids: list[int] = []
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
                load_destinations.update(device_block_ids)
                assert len(device_block_ids) == len(src_spec.keys), (
                    len(device_block_ids),
                    len(src_spec.keys),
                )
                busy_conflict = fp4 and any(
                    b in self._fp4_busy or b in step_quant_blocks for b in device_block_ids
                )
                # Under VLLM_TPU_OFFLOAD_FP4_BYPASS_BUSY_LOAD, deferred loads
                # that are only waiting on a busy victim-quantize block do not
                # head-of-line block fresh loads on disjoint blocks; slot-waiting
                # deferred loads still preserve FIFO so big loads never starve.
                if fp4 and self._fp4_deferred_loads:
                    if tpu_envs.VLLM_TPU_OFFLOAD_FP4_BYPASS_BUSY_LOAD:
                        queue_blocks = any(
                            not any(
                                b in self._fp4_busy or b in step_quant_blocks
                                for b in q_bids
                            )
                            for _, _, q_bids, _, _ in self._fp4_deferred_loads
                        )
                    else:
                        queue_blocks = True
                else:
                    queue_blocks = False
                if fp4 and (
                    busy_conflict
                    or queue_blocks
                    or not self._fp4_slots_fit(src_spec.keys)
                ):
                    self._fp4_deferred_loads.append(
                        (job_id, src_spec.keys, device_block_ids, job.req_id, src_spec.pinned)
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
                )
                self.telemetry["loads"] += 1
                self.telemetry["load_keys"] += len(src_spec.keys)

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
                    self.telemetry["stores_cancelled"] += 1
                    finished_store_ids.append(job_id)
                    # Avoid useless TPU sync if created and cancelled in the
                    # same step.
                    new_fence_ids.discard(job_id)
                    logger.debug(
                        "TPURaidenOffloadingConnector: cancelled fence-pending "
                        "store job %d (source blocks reused)",
                        job_id,
                    )
                elif manager.is_job_launched(job_id):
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
        for finished_job in pre_finished + list(drained) + manager.poll_finished_jobs():
            if finished_job.op == AdmissionOp.STORE and (
                finished_job.job_id in self.__dict__.get("_fp4_victim_jobs", ())
            ):
                # An FP4 victim save: the scheduler's base knows no such job.
                self._fp4_victim_jobs.discard(finished_job.job_id)
                name = "fp4_victim_saved" if finished_job.success else "fp4_victim_save_failed"
                self.telemetry[name] = self.telemetry.get(name, 0) + 1
                continue
            if finished_job.op == AdmissionOp.STORE:
                finished_store_ids.append(finished_job.job_id)
                self.telemetry["stores_done"] += 1
            else:
                assert finished_job.req_id is not None
                finished_loads[finished_job.job_id] = finished_job.req_id
                failed_load_block_ids.extend(finished_job.failed_device_block_ids)
                if not finished_job.success or finished_job.failed_device_block_ids:
                    failed_load_req_ids.add(finished_job.req_id)
                self.telemetry["loads_done"] += 1
                self.telemetry["failed_load_blocks"] += len(
                    finished_job.failed_device_block_ids
                )
        check_stores, check_loads = (
            manager.take_check_requests()
            if isinstance(manager, TieredOffloadingManager)
            else ([], [])
        )
        if check_stores and load_destinations:
            check_stores = self._unhashable_as_forget(check_stores, load_destinations)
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
        self._maybe_log_telemetry()

        # Return empty load_jobs/store_jobs: workers act as passive DMA endpoints.
        return RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            # pyrefly: ignore[unexpected-keyword]
            jobs_to_flush=meta.jobs_to_flush,
            fence_job_ids=new_fence_ids,
            finished_store_job_ids=finished_store_ids,
            finished_load_jobs=finished_loads,
            failed_load_device_block_ids=failed_load_block_ids,
            failed_load_req_ids=failed_load_req_ids,
            tier_check_stores=check_stores,
            tier_check_loads=check_loads,
            fp4_quant=fp4_quant,
            fp4_dequant=fp4_dequant,
            fp4_token=fp4_token,
        )

    def _fp4_load_slots_in_use(self) -> dict[str, int]:
        """Staging slots held by loads across Raiden H2D, awaiting-dequant, and
        worker-pending dequant acknowledgements, per FP4 kind."""
        manager = self._raiden_manager
        by_kind_fn = getattr(manager, "fp4_load_slots_by_kind", None)
        in_use = dict(by_kind_fn()) if callable(by_kind_fn) else {}
        pools = getattr(manager, "_fp4_pools", {})
        firsts = getattr(manager, "_fp4_first", {})
        for pending in self.__dict__.get("_fp4_pending", {}).values():
            for slot in pending.get("release", ()):
                for kind, pool in pools.items():
                    first = firsts.get(kind, 0)
                    if first <= slot < first + pool.total:
                        in_use[kind] = in_use.get(kind, 0) + 1
                        break
        return in_use

    def _fp4_slots_fit(self, keys) -> bool:
        """Whether a load's FP4 keys find staging slots now, in every FP4 kind's pool
        (main, gdn). A load needing more slots of a kind than its pool holds is let
        through (it fails, as before) rather than waiting forever.

        For production pools (total >= 64), reserves min(total // 3, 256) slots from
        concurrent load footprint so deferrable loads (held across PP worker dequant
        acks) cannot starve non-deferrable victim stores. A single load larger than
        (total - reserve) is still admitted once prior loads release (FIFO, no deadlock).
        """
        manager = self._raiden_manager
        kinds = getattr(manager, "fp4_kinds", None)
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
        pools = getattr(manager, "_fp4_pools", {})
        load_in_use = self._fp4_load_slots_in_use()
        for kind, n in need.items():
            total = getattr(pools.get(kind), "total", None)
            if total is not None and n > total:
                continue
            if n > free.get(kind, 0):
                return False
            if total is not None and total >= 64:
                reserve_cfg = int(tpu_envs.VLLM_TPU_OFFLOAD_FP4_STORE_RESERVE)
                if reserve_cfg > 0:
                    reserve = min(reserve_cfg, max(total - 1, 0))
                else:
                    reserve = min(total // 3, 256)
                load_cap = max(n, total - reserve)
                if load_in_use.get(kind, 0) + n > load_cap:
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
            self._raiden_manager.submit_load_job(job_id, keys, block_ids, req_id, pinned=pinned)
            self.telemetry["loads"] += 1
            self.telemetry["load_keys"] += len(keys)
        self._fp4_deferred_loads = keep

    def _unhashable_as_forget(
        self, stores: list[tuple[str, bytes, int]], load_destinations: set[int]
    ) -> list[tuple[str, bytes, int]]:
        """Check mode: a saved entry whose source block a load of this same step
        writes cannot be hashed at the workers, which read it before the step's
        forward but after that load may have landed (the save itself drained
        before the load was submitted). Those entries go out as block -1: the
        workers forget the key's digest, and a later load of it counts as
        missing instead of comparing against bytes that were never saved."""
        skipped = self.__dict__.setdefault("_tier_check_unhashed", {})
        out = []
        for name, key, block in stores:
            if block in load_destinations:
                skipped[name] = skipped.get(name, 0) + 1
                block = -1
            out.append((name, key, block))
        return out

    def _build_staged_meta(
        self,
        meta: OffloadingConnectorMetadata,
        staged: StagedTransferScheduler,
        urgent_reqs: set[str] | frozenset[str] = frozenset(),
        reallocated: set[int] | None = None,
    ) -> RaidenOffloadingConnectorMetadata:
        """`build_connector_meta` with staging rows between HBM and Raiden."""
        out = StagedStepOutput()
        for job_id, job in meta.store_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert isinstance(dst_spec, RaidenLoadStoreSpec)
            blocks = src_spec.block_ids.tolist()
            if job.req_id in urgent_reqs and staged.add_urgent_store_job(
                job_id, dst_spec.keys, blocks, out
            ):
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
        fence_ids = set(out.packs)
        fence_ids.update(out.urgent_packs)
        return RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            # pyrefly: ignore[unexpected-keyword]
            jobs_to_flush=meta.jobs_to_flush,
            fence_job_ids=fence_ids,
            finished_store_job_ids=out.finished_store_job_ids,
            finished_load_jobs=out.finished_load_jobs,
            failed_load_req_ids=out.failed_load_req_ids,
            staging_packs=out.packs,
            staging_urgent_packs=out.urgent_packs,
            staging_unpacks=out.unpacks,
        )

    def update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.tier_check:
            totals = self.__dict__.setdefault("_tier_check_totals", {})
            for name, counts in meta.tier_check.items():
                mine = totals.setdefault(name, [0] * len(counts))
                totals[name] = [a + b for a, b in zip(mine, counts)]
        if isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.fp4_done:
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
                        self.telemetry["stores"] += 1
                        self.telemetry["store_keys"] += len(keys4)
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
                    self.telemetry["stores"] += 1
                    self.telemetry["store_keys"] += len(parked.keys)
        super().update_connector_output(connector_output)

    def shutdown(self) -> None:
        vasync = self.__dict__.get("_vasync")
        if vasync is not None:
            vasync.deactivate()
        tap = self.__dict__.get("_victim_tap")
        if tap is not None:
            victim.deactivate(tap)
        super().shutdown()


FP4_HBM_HEADROOM_BYTES = 512 * 1024 * 1024


def _contiguous_pp_range(num_layers: int, rank: int, size: int) -> range:
    """Contiguous PP stage layer slice matching vLLM get_pp_indices default."""
    try:
        from vllm.distributed.utils import get_pp_indices

        start, end = get_pp_indices(num_layers, rank, size)
        return range(start, end)
    except Exception:
        per = num_layers // size
        rem = num_layers % size
        start = rank * per + min(rank, rem)
        end = start + per + (1 if rank < rem else 0)
        return range(start, end)


def _estimate_fp4_stage_geometry(
    vllm_config: VllmConfig,
) -> tuple[int, int, int]:
    """Return ``(page_bytes, main_regions, gdn_regions)`` for FP4 staging reserve."""
    from vllm_torchtpu.models.vllm.qwen4_exp.offload import is_qwen4_exp
    from vllm_torchtpu.models.vllm.qwen4_exp.pp import owns_cache, pipeline_size

    pp_size = max(1, pipeline_size(vllm_config))
    model_cfg = getattr(vllm_config, "model_config", None)
    hf = getattr(model_cfg, "hf_text_config", None) or getattr(model_cfg, "hf_config", None)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    explicit_rank = getattr(parallel_cfg, "pipeline_rank", None)

    if is_qwen4_exp(vllm_config):
        try:
            from vllm_torchtpu.models.vllm.qwen4_exp.config import native_cache_specs
            from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import (
                pack_main_kv_enabled,
            )

            specs = native_cache_specs(vllm_config)
            pack_main = pack_main_kv_enabled()
            num_layers = int(getattr(hf, "num_hidden_layers", 0) or 0)

            def _stage_counts(layers: range, last_stage: bool) -> tuple[int, int, int]:
                main_specs = [
                    spec
                    for name, spec in specs.items()
                    if owns_cache(name, layers, last_stage)
                    and name.endswith(".self_attn")
                ]
                gdn_specs = [
                    spec
                    for name, spec in specs.items()
                    if owns_cache(name, layers, last_stage)
                    and name.endswith(".linear_attn")
                ]
                main_n = (len(main_specs) + 1) // 2 if pack_main else len(main_specs)
                gdn_n = len(gdn_specs)
                pbytes = (
                    max((int(s.page_size_bytes) for s in main_specs), default=0)
                    or max((int(s.page_size_bytes) for s in gdn_specs), default=0)
                )
                return pbytes, main_n, gdn_n

            if pp_size == 1:
                return _stage_counts(range(num_layers), True)
            if isinstance(explicit_rank, int):
                layers = _contiguous_pp_range(num_layers, explicit_rank, pp_size)
                return _stage_counts(layers, explicit_rank == pp_size - 1)
            try:
                from vllm_torchtpu.models.vllm.qwen4_exp.pp import (
                    is_last_stage,
                    stage_layers,
                )

                return _stage_counts(
                    stage_layers(vllm_config), is_last_stage(vllm_config)
                )
            except Exception:
                best = (0, 0, 0)
                for rank in range(pp_size):
                    cand = _stage_counts(
                        _contiguous_pp_range(num_layers, rank, pp_size),
                        rank == pp_size - 1,
                    )
                    if (cand[1], cand[2]) > (best[1], best[2]):
                        best = cand
                return best
        except Exception:
            pass

    layer_types = getattr(hf, "layer_types", None) if hf is not None else None
    if not layer_types:
        return 0, 0, 0
    num_layers = len(layer_types)
    page_bytes = int(getattr(hf, "qsa_page_size_bytes", 3200 * 1024))
    ranks = (
        [explicit_rank]
        if isinstance(explicit_rank, int)
        else (range(pp_size) if pp_size > 1 else [0])
    )
    best_main, best_gdn = 0, 0
    for rank in ranks:
        layers = (
            range(num_layers)
            if pp_size == 1
            else _contiguous_pp_range(num_layers, rank, pp_size)
        )
        main_n = sum(1 for i in layers if layer_types[i] != "linear_attention")
        gdn_n = sum(1 for i in layers if layer_types[i] == "linear_attention")
        if (main_n, gdn_n) > (best_main, best_gdn):
            best_main, best_gdn = main_n, gdn_n
    return page_bytes, best_main, best_gdn


class TPURaidenOffloadingConnector(OffloadingConnector):
    """Top-level facade connector for the store-backed (V2) raiden KV offload path."""

    @classmethod
    def estimate_hbm_reserve_bytes(cls, vllm_config: VllmConfig) -> int:
        """Reserve FP4 and/or multi-shape staging buffers plus headroom."""
        staging_extra = staging_extra_config(vllm_config) or {}
        staging_blocks = parse_staging_blocks(staging_extra)
        staging_bytes = 0
        if staging_blocks > 0:
            try:
                from vllm_torchtpu.models.vllm.qwen4_exp.config import (
                    native_cache_specs,
                )

                specs = native_cache_specs(vllm_config)
                staging_bytes = staging_hbm_reserve_bytes(vllm_config, specs)
            except Exception:
                staging_bytes = 0
        if not tpu_envs.VLLM_TPU_OFFLOAD_FP4:
            return staging_bytes
        from vllm_torchtpu.offload import fp4

        page_bytes, main_regions, gdn_regions = _estimate_fp4_stage_geometry(
            vllm_config
        )
        if page_bytes <= 0 or (main_regions <= 0 and gdn_regions <= 0):
            return staging_bytes
        slot_layout = fp4.configured_slot_layout()
        main_slots = int(slot_layout["main"][1])
        gdn_slots = int(slot_layout.get("gdn", (0, 0))[1])
        main_bytes = (
            main_regions * main_slots * fp4.fp4_page_bytes(page_bytes)
            if main_regions > 0 and main_slots > 0
            else 0
        )
        gdn_bytes = (
            gdn_regions * gdn_slots * fp4.fp4_gdn_page_bytes(page_bytes)
            if gdn_regions > 0 and gdn_slots > 0
            else 0
        )
        total_staging = main_bytes + gdn_bytes
        fp4_reserve = (
            int(total_staging + FP4_HBM_HEADROOM_BYTES) if total_staging > 0 else 0
        )
        return fp4_reserve + staging_bytes

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """No layout preference, unlike the `OffloadingConnector` this extends.

        Upstream hardcodes "HND" for NIXL on CUDA. On TPU "HND" names
        SEQ_ALONG_LANE, so inheriting it would select a layout nobody asked
        for; these pages are opaque bytes to this connector.
        """
        return None

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """Enable divergent local hybrid hits when ``VLLM_TPU_OFFLOAD_DIVERGENT_HITS=1``
        and the host tier offloads every prefix-cacheable state group."""
        if not tpu_envs.VLLM_TPU_OFFLOAD_DIVERGENT_HITS:
            return False
        scheduler = self.__dict__.get("connector_scheduler")
        return bool(
            scheduler is not None and scheduler.restores_state_with_every_load
        )

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        # Opt in to uniform cross-layer KV cache allocation when block-major layout is
        # enabled. Satisfies `KVConnectorModelRunnerMixin.use_uniform_kv_cache()`
        # preconditions to enable bundled tensor allocation in the TPU model runner.
        return bool(tpu_envs.VLLM_TPU_BLOCK_MAJOR_KV)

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

        # Call through module to preserve PCP-aware patch on build_offloading_config.
        offloading_config = offloading_config_module.build_offloading_config(
            vllm_config, kv_cache_config
        )
        spec = TPURaidenStoreOffloadingSpec(
            offloading_config, vllm_config, kv_cache_config
        )
        self._staging_blocks = getattr(
            spec, "staging_blocks", 0
        ) or parse_staging_blocks(getattr(spec, "extra_config", None) or {})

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
            self._load_error_block_ids: set[int] = set()
            self._last_failed_recving: set[str] = set()
            self._use_request_level_load_failures: bool = (
                _REQUEST_LEVEL_LOAD_FAILURES
                and kv_cache_config is not None
                and len(getattr(kv_cache_config, "kv_cache_groups", ())) > 1
            )
            # Registered KV pool byte views whose deferred writes are dispatched before
            # recording fence events.
            self._pool_sync_tensors: list[torch.Tensor] = []
            # In-flight fence events awaiting device retirement before acknowledging
            # store jobs, recorded as pairs of (fence_job_ids, event).
            self._pending_fences: list[tuple[set[int], torch.Event]] = []
            # Staged offload (`raiden_staging`) state.
            self._staging: StagingBuffer | None = None
            self._unpacked_jobs: dict[int, int] = {}
            self._pending_unpacks: list[tuple[set[int], torch.Event]] = []

    # -- scheduler-side hooks ----------------------------------------------
    def host_tier_hit_tokens(self, request: Request, num_local_tokens: int) -> int:
        """Prompt tokens past ``num_local_tokens`` a load from the host pool
        would give ``request`` now, estimated without touching connector or
        store state (``TPURaidenOffloadingScheduler.host_resident_tokens``)
        and held to the bound of the groups this connector does not offload.
        """
        scheduler = self.connector_scheduler
        assert scheduler is not None
        if request.skip_reading_prefix_cache:
            return 0
        hit = scheduler.host_resident_tokens(request, num_local_tokens)
        if hit == 0:
            return 0
        bound = self._max_loadable_tokens(request, num_local_tokens)
        return hit if bound is None else min(hit, bound)

    def arrival_touch(self, request: Request, num_local_tokens: int) -> int:
        """VLLM_TPU_ARRIVAL_TOUCH: refresh host-tier entries past local hit."""
        hit = self.host_tier_hit_tokens(request, num_local_tokens)
        if hit <= 0:
            return 0
        scheduler = self.connector_scheduler
        assert scheduler is not None
        return scheduler.touch_load_keys(request, num_local_tokens, num_local_tokens + hit)

    def take_erased_block_hashes(self) -> set[bytes] | None:
        """Block hashes whose host copy the exclusive tier erased since the
        last call, so cached warmth estimates covering them are dropped;
        None means drop every estimate."""
        scheduler = self.__dict__.get("connector_scheduler")
        if scheduler is None:
            return set()
        return scheduler._raiden_manager.take_erased_block_hashes()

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
        num_blocks = self.connector_worker.kv_cache_config.num_blocks

        pool_storages: dict[int, tuple[torch.UntypedStorage, torch.device]] = {}
        pool_natives: dict[int, torch.Tensor] = {}
        for layer_kv_cache in kv_caches.values():
            state_tensors = (
                [layer_kv_cache]
                if isinstance(layer_kv_cache, torch.Tensor)
                else layer_kv_cache
            )
            for tensor in state_tensors:
                storage = tensor.untyped_storage()
                pool_storages.setdefault(storage.data_ptr(), (storage, tensor.device))
                pool_natives.setdefault(storage.data_ptr(), tensor)

        from vllm_torchtpu.models.vllm.qwen4_exp.offload import (
            is_qwen4_exp,
            pool_regions,
        )

        group_regions = None
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_CLASSES:
            # Host tier classes: each group refers to the regions its own
            # layers occupy, by the model's plan, and the tensors are in
            # region order (TPURaidenStoreOffloadingSpec._tier_worker).
            pool_storages, group_regions = _planned_region_storages(
                self.connector_worker.kv_cache_config, kv_caches
            )

        if is_qwen4_exp(getattr(self, "_vllm_config", None)):
            # A worker's unified pool is several raw regions under the gcd
            # group rule (2 per PP8 stage); every one must be registered.
            expected = pool_regions(self.connector_worker.kv_cache_config)
            assert len(pool_storages) == expected, (
                "Qwen4Exp offload registers every pool region: found "
                f"{len(pool_storages)} distinct storages, the KV cache config "
                f"plans {expected}"
            )

        # QWEN4_EXP_MERGE_COMPRESSED_K: each carrier also holds the key region after
        # the scheduler's pages, so a storage is longer than num_blocks pages. The
        # page is the plan's, and the view covers the whole storage (block b is
        # still row b; the merged-key mirror class addresses the region).
        merged_page = None
        if is_qwen4_exp(getattr(self, "_vllm_config", None)):
            from vllm_torchtpu.models.vllm.qwen4_exp.pool_layout import (
                merge_compressed_k_enabled,
            )

            if merge_compressed_k_enabled():
                merged_page = max(
                    g.kv_cache_spec.page_size_bytes
                    for g in self.connector_worker.kv_cache_config.kv_cache_groups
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
                if os.environ.get("QWEN4_EXP_DEBUG_OFFLOAD_SCHED_ROWS", "0") == "1":
                    # Debug only: view the scheduler's pages only (not the key region).
                    rows = num_blocks
            else:
                assert storage_bytes % num_blocks == 0, (
                    "KV pool storage must hold whole scheduler blocks: "
                    f"storage_bytes={storage_bytes}, num_blocks={num_blocks}"
                )
                page_size_bytes = storage_bytes // num_blocks
                rows = num_blocks
            if rows * page_size_bytes == storage_bytes:
                int8_view = (
                    torch.empty(0, dtype=torch.int8, device=device)
                    .set_(storage)
                    .view(rows, page_size_bytes)
                )
            else:
                # A leading part of the storage (debug: scheduler pages only).
                int8_view = torch.empty(0, dtype=torch.int8, device=device).set_(
                    storage, 0, (rows, page_size_bytes), (page_size_bytes, 1)
                )
            pool_tensors.append(
                CanonicalKVCacheTensor(
                    tensor=int8_view, page_size_bytes=page_size_bytes
                )
            )

        # Retain pool tensor references to dispatch their writes during save fences.
        self._pool_sync_tensors = [pool_tensor.tensor for pool_tensor in pool_tensors]

        if getattr(self, "_staging_blocks", 0):
            # Raiden sees only the staging rows: one array, one DMA per block.
            pool_tensors = [self._init_staging(list(pool_natives.values()), num_blocks)]

        group_data_refs = [
            [
                CanonicalKVCacheRef(
                    tensor_idx=idx, page_size_bytes=pool_tensor.page_size_bytes
                )
                for idx, pool_tensor in enumerate(pool_tensors)
                if group_regions is None or idx in group_regions[group_id]
            ]
            for group_id in range(
                len(self.connector_worker.kv_cache_config.kv_cache_groups)
            )
        ]

        fp4_ts = []
        if tpu_envs.VLLM_TPU_OFFLOAD_FP4:
            # Before the class workers register: the FP4 classes register the
            # transcoders' staging buffers (raiden_store._tier_worker).
            assert group_regions is not None, "VLLM_TPU_OFFLOAD_FP4 needs the tier classes"
            kinds = ["main"] + (["gdn"] if tpu_envs.VLLM_TPU_OFFLOAD_FP4_GDN else [])
            fp4_ts = [
                _build_fp4_transcoder(
                    self.connector_worker.kv_cache_config,
                    kv_caches,
                    pool_storages,
                    group_regions,
                    num_blocks,
                    kind=kind,
                )
                for kind in kinds
            ]
        self.connector_worker._init_worker(
            CanonicalKVCaches(tensors=pool_tensors, group_data_refs=group_data_refs)
        )
        for fp4_t in fp4_ts:
            fp4_t.warmup_and_selftest()
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_CHECK:
            assert group_regions is not None
            self._tier_check = _build_tier_check(
                self.connector_worker, kv_caches, group_regions
            )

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
        layout = layout_from_tensors(pools, num_blocks, self._staging_blocks)
        assert self.connector_worker is not None
        leaves = kv_cache_config_leaves(self.connector_worker.kv_cache_config)
        reserved = staging_hbm_reserve_bytes(self._vllm_config, leaves)
        allocated = layout.rows * layout.row_bytes
        if reserved and allocated > reserved:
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

        with torch.no_grad():
            staging.precompile()
        synchronize_tensors([staging.tensor, *pools])
        self._staging = staging
        logger.info(
            "TPURaidenOffloadingConnector: staged offload on: %d staging rows "
            "x %d bytes (%d payload), %.1f MiB HBM of %.1f MiB reserved; %d KV "
            "arrays coalesced per block; layout %s",
            layout.rows,
            layout.row_bytes,
            layout.payload_bytes,
            allocated / (1 << 20),
            reserved / (1 << 20),
            len(pools),
            layout.signature(),
        )
        return CanonicalKVCacheTensor(
            tensor=staging.tensor.view(layout.rows, layout.row_bytes),
            page_size_bytes=layout.row_bytes,
        )

    def _run_staging(self, meta: RaidenOffloadingConnectorMetadata) -> None:
        """Unpacks the staging rows of landed loads into their blocks."""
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
        self._pending_unpacks.append((set(meta.staging_unpacks), _record_fence_event()))

    def start_load_kv(self, forward_context, **kwargs) -> None:
        super().start_load_kv(forward_context, **kwargs)
        meta = self._get_connector_metadata()
        if (
            isinstance(meta, RaidenOffloadingConnectorMetadata)
            and meta.staging_urgent_packs
        ):
            assert self._staging is not None
            blocks: list[int] = []
            rows: list[int] = []
            for part_blocks, part_rows in meta.staging_urgent_packs.values():
                blocks.extend(part_blocks)
                rows.extend(part_rows)
            self._staging.pack(blocks, rows)
            _enqueue_pool_writes([self._staging.tensor])
        self._run_fp4()
        self._run_tier_check()

    def _run_fp4(self) -> None:
        """VLLM_TPU_OFFLOAD_FP4: this step's quantizes (victim blocks -> staging slots)
        then dequantizes (finished loads' slots -> their pool blocks), ahead of the
        forward on the same stream, then an event for the acknowledgement. Quantizing
        first keeps a victim's bytes even when a load of this step reuses its block."""
        meta = self._get_connector_metadata()
        if not isinstance(meta, RaidenOffloadingConnectorMetadata) or meta.fp4_token < 0:
            return
        from vllm_torchtpu.offload.fp4 import dequantize_all, quantize_all

        # Pairs carry global slot ids: each kind's transcoder takes its own.
        quantize_all(meta.fp4_quant)
        dequantize_all(meta.fp4_dequant)
        self.__dict__.setdefault("_fp4_pending", []).append(
            (meta.fp4_token, _record_fence_event())
        )

    def _run_tier_check(self) -> None:
        """Check mode: hashes this step's saved and restored entries. Runs before
        the step's forward, which may write a saved block's new owner into it
        (tier_check.py, timing)."""
        check = self.__dict__.get("_tier_check")
        if check is not None:
            meta = self._get_connector_metadata()
            assert isinstance(meta, RaidenOffloadingConnectorMetadata)
            check.run(meta.tier_check_stores, meta.tier_check_loads)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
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
                assert self._staging is not None
                blocks: list[int] = []
                rows: list[int] = []
                for part_blocks, part_rows in meta.staging_packs.values():
                    blocks.extend(part_blocks)
                    rows.extend(part_rows)
                self._staging.pack(blocks, rows)
                _enqueue_pool_writes([self._staging.tensor])
            self._pending_fences.append(
                (set(meta.fence_job_ids), _record_fence_event())
            )

        if getattr(self, "_pending_unpacks", None):
            still_unpacking: list[tuple[set[int], torch.Event]] = []
            for part_ids, event in self._pending_unpacks:
                if _event_is_retired(event):
                    for part_id in part_ids:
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
        if getattr(self, "_use_request_level_load_failures", False):
            failed_reqs = set(getattr(meta, "failed_load_req_ids", ()))
            if (
                not failed_reqs
                and meta.failed_load_device_block_ids
                and meta.finished_load_jobs
            ):
                failed_reqs.update(meta.finished_load_jobs.values())
            finished_recving.update(failed_reqs)
            self._last_failed_recving = failed_reqs
        else:
            self._load_error_block_ids.update(meta.failed_load_device_block_ids)
            self._last_failed_recving = set()

        return set(), finished_recving

    if _REQUEST_LEVEL_LOAD_FAILURES:

        def get_transfer_results(self, finished_req_ids: set[str]):
            from vllm.distributed.kv_transfer.kv_connector.v1.base import (
                KVConnectorTransferResults,
            )

            sending, recving = self.get_finished(finished_req_ids)
            failed = set(getattr(self, "_last_failed_recving", ()))
            self._last_failed_recving = set()
            return KVConnectorTransferResults(
                finished_sending=set(sending or ()),
                finished_recving=set(recving or ()),
                failed_recving=failed,
            )

    def get_block_ids_with_load_errors(self) -> set[int]:
        block_ids = self._load_error_block_ids
        self._load_error_block_ids = set()
        if getattr(self, "_use_request_level_load_failures", False):
            return set()
        return block_ids

    def get_block_ids_with_load_errors_group_index(self) -> int | None:
        """Returns None: offload load errors are not scoped to one KV group.

        The runner reads this whenever ``get_block_ids_with_load_errors``
        returns a non-empty set. Failed device block ids come from the
        scheduler-side block table and resolve against every cache group,
        so there is no single group index to report.
        """
        return None

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        check = self.__dict__.get("_tier_check")
        check_counts = check.take_counts() if check is not None else {}
        fp4_done = self.__dict__.get("_fp4_done") or {}
        unpacked_jobs = getattr(self, "_unpacked_jobs", {})
        if not (
            self._fenced_jobs
            or self._completed_jobs
            or check_counts
            or fp4_done
            or unpacked_jobs
        ):
            return None
        self.__dict__["_fp4_done"] = {}
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            fenced_jobs=self._fenced_jobs,
            tier_check=check_counts,
            fp4_done=fp4_done,
            unpacked_jobs=unpacked_jobs,
        )
        self._completed_jobs = {}
        self._fenced_jobs = {}
        self._unpacked_jobs = {}
        return meta
