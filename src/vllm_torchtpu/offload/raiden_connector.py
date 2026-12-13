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

- Load fence (VLLM_TPU_OFFLOAD_LOAD_FENCE=on, default off): a load into a
  block that a request scheduled in a pass still in flight held ships its job
  ID in `fence_job_ids` like a store and is submitted once all ranks have
  acknowledged (offload/load_fence.py); every other load is submitted at once.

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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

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
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import load_fence, lookup_log, prompt_tail, victim
from vllm_torchtpu.offload.metrics import (
    RaidenOffloadingConnectorStats,
    TPURaidenOffloadingPromMetrics,
    compute_load_tokens_by_source,
    split_external_hit,
)
from vllm_torchtpu.offload.probation import FirstTurnProbation
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    check_kv_leaves_registered,
)
from vllm_torchtpu.offload.supersede import COUNTERS as SUPERSEDE_COUNTERS
from vllm_torchtpu.offload.supersede import MAP_CAP as SUPERSEDE_MAP_CAP
from vllm_torchtpu.offload.supersede import SupersedeTracker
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
    # Mooncake L3 pool ops (offload/mooncake_pool.py wire format).
    mc_ops: list = field(default_factory=list)


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)
    # Mooncake pool op acks: (class, op_id) -> [ok, fail, bytes], summed.
    mc_acks: dict = field(default_factory=dict)

    def aggregate(self, other):
        assert isinstance(other, RaidenOffloadingWorkerMetadata)
        merged_completed = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged_completed[job_id] = merged_completed.get(job_id, 0) + v
        merged_fenced = dict(self.fenced_jobs)
        for job_id, v in other.fenced_jobs.items():
            merged_fenced[job_id] = merged_fenced.get(job_id, 0) + v
        # completed_jobs and transfer_stats are inherited from vLLM base dataclass.
        from vllm_torchtpu.offload.mooncake_pool import merge_acks

        merged_mc = merge_acks(merge_acks({}, self.mc_acks), other.mc_acks)
        return RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=merged_completed,
            # pyrefly: ignore[unexpected-keyword]
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
            fenced_jobs=merged_fenced,
            mc_acks=merged_mc,
        )


_V1_UNLIMITED = 1 << 62  # cgroup v1 reports "no limit" as a page-rounded 2**63 - 1


def _own_cgroup_paths(proc_cgroup: str) -> tuple[str | None, str | None]:
    """This process's cgroup path for v2 (``0::<path>``) and v1 memory controller
    (``N:...memory...:<path>``)."""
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
    """The container's memory: current, peak and limit bytes, and the files they came
    from (``source``).

    Tried in order, first readable usage wins:
      v2 at this process's own cgroup (``<root><path>/memory.{current,peak,max}``; a
      container that sees the host hierarchy has no ``memory.*`` files at the
      root), then v2 at the root
      (a namespaced container), then v1 at the own path and at the root
      (``<root>/memory[<path>]/memory.{usage_in_bytes,max_usage_in_bytes,limit_in_bytes}``).
    "No limit" (v2 ``max``, v1 >= 2**62) reads as None. Nothing readable: all None,
    ``source`` = "none".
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
    v1_files = (
        "memory.usage_in_bytes",
        "memory.max_usage_in_bytes",
        "memory.limit_in_bytes",
    )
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
        return {
            "current": current,
            "peak": read(f"{base}/{peak_f}"),
            "max": limit,
            "source": source,
        }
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
        with load_fence.requeue():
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
        superseded = sched.__dict__.get("_victim_skip_peek")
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
                if (
                    group not in groups
                    or freed is None
                    or step - freed < min_age
                    or (superseded is not None and superseded(block_hash))
                ):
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
            want = set(manager.prepare_victim_store(keys))
            store = [(k, b) for k, b in zip(keys, take) if k in want]
            idle = [b for k, b in zip(keys, take) if k not in want]
            if idle:
                # Already on the host (or being stored): nothing to wait for.
                with load_fence.requeue():
                    queue.prepend_n(idle)
                self._tel("victim_async_resident", len(idle))
            if store:
                job_id = sched._generate_job_id()
                manager.submit_store_job(
                    job_id, [k for k, _ in store], [b.block_id for _, b in store]
                )
                prob = sched.__dict__.get("_probation")
                if prob is not None:
                    prob.on_stored(k for k, _ in store)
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


@dataclass
class _ParkedStore:
    """A store job parked until every worker rank acknowledges the device fence."""

    keys: list[OffloadKey]
    device_block_ids: list[int]
    acks: int = 0


@dataclass
class _ParkedLoad:
    """A load job whose destinations are young (offload/load_fence.py), parked
    until every worker rank acknowledges the device fence."""

    keys: list[OffloadKey]
    device_block_ids: list[int]
    req_id: str
    pinned: bool
    parked_at: float
    acks: int = 0


# Load-fence counters, on the telemetry line only while the fence is on or
# counting (VLLM_TPU_OFFLOAD_LOAD_FENCE).
_LOAD_FENCE_TELEMETRY_KEYS = (
    "loads_waited",
    "loads_violating",
    "load_wait_us",
    "load_wait_max_us",
    "loads_wide_only",
)


class TPURaidenOffloadingScheduler(OffloadingConnectorScheduler):
    """Scheduler for the store-backed offload path.

    Strips per-rank transfer jobs and orchestrates the store engine directly
    via RaidenOffloadingManager.
    """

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
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_EXCLUSIVE:
            self._enable_exclusive_restore()
        if tpu_envs.VLLM_TPU_OFFLOAD_VICTIM_ASYNC:
            self._enable_victim_async(tpu_envs.VLLM_TPU_OFFLOAD_VICTIM_ASYNC)
        if tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE != "off":
            self._enable_load_fence(tpu_envs.VLLM_TPU_OFFLOAD_LOAD_FENCE)
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED:
            self._enable_supersede()
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION:
            self._enable_probation()
        tail_unit = prompt_tail.unit()
        if tail_unit is not None:
            self._enable_prompt_tail(tail_unit)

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

        # Draft-KV prefix caching: cached draft groups never shrink the target
        # estimate (empty unless QWEN4_EXP_PD_DRAFT_CACHE=1).
        draft = self.__dict__.get("_q38_draft_tier_cfg", ())
        for index, group in enumerate(groups):
            if group.sliding_window_size_in_chunks is not None or index in draft:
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
        # VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED: the sync store path consumes
        # the mark (the hash leaves HBM with the block); async top-up peeks so
        # superseded blocks remain cached in HBM until allocation reuses them.
        self._victim_skip = self._victim_skip_peek = None
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED:
            from vllm_torchtpu.core import mamba_checkpoint_retention as retention

            self._victim_skip = retention.take_superseded
            self._victim_skip_peek = retention.is_superseded
            if not tpu_envs.VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT:
                logger.warning(
                    "TPURaidenOffloadingConnector: "
                    "VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED=1 requires "
                    "VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT=1 to mark resumed "
                    "checkpoints; no checkpoints will be skipped."
                )
        victim.activate(self._victim_tap)
        self._raiden_manager.set_victim_mode(True)
        self._victim = True
        logger.info(
            "TPURaidenOffloadingConnector: host-tier policy victim (store on HBM "
            "eviction, keep on load); groups %s, young-block guard %d steps",
            sorted(self._victim_groups),
            self._victim_min_age,
        )
        if tpu_envs.VLLM_TPU_OFFLOAD_YOUNG_GUARD == "written":
            self._enable_written_guard()

    def _enable_written_guard(self) -> None:
        """VLLM_TPU_OFFLOAD_YOUNG_GUARD=written: keeps a freed block young until
        the engine has taken the model output of every pass that may have
        written it (offload/victim.py). A block freed while pass N is built, or
        after pass N-1, is old once pass N's output is taken. Passes built and
        not yet answered, empty ones included, age nothing, so the guard holds
        at any number of passes in flight."""
        self._victim_written = True
        self._victim_min_age = 1
        victim.patch_scheduler_outputs()
        logger.info(
            "TPURaidenOffloadingConnector: young-block guard written (a freed block "
            "is stored only after the engine has taken the output of the pass that "
            "freed it, VLLM_TPU_OFFLOAD_YOUNG_GUARD=written)"
        )

    def _victim_ref(self) -> int:
        """The pass count a free stamp ages against: passes built (passes
        guard) or passes whose output the engine has taken (written guard)."""
        tap = self._victim_tap
        return tap.done if self.__dict__.get("_victim_written", False) else tap.step

    def _enable_load_fence(self, mode: str) -> None:
        """VLLM_TPU_OFFLOAD_LOAD_FENCE (offload/load_fence.py): a tier load into a
        block that a request scheduled in a pass still in flight held parks
        behind the store fence (``on``), or is only counted (``count``)."""
        fence = load_fence.LoadFence(mode)
        load_fence.patch_engine_core()
        load_fence.activate(fence)
        self._load_fence = fence
        self._parked_loads: dict[int, _ParkedLoad] = {}
        tel = self.telemetry
        for name in _LOAD_FENCE_TELEMETRY_KEYS:
            tel.setdefault(name, 0)
        logger.info(
            "TPURaidenOffloadingConnector: load fence %s (a tier load into a block "
            "a request scheduled in a pass still in flight held %s, "
            "VLLM_TPU_OFFLOAD_LOAD_FENCE)",
            mode,
            "waits for the store fence" if fence.parks else "is counted, not held",
        )

    def _load_fence_out(self) -> int:
        """Passes built whose output the engine has not taken (about 11 on a
        loaded PP8 ring prefill). Growing without bound means the output hook
        never fires: every block a scheduled request released then stays young,
        and every load into one waits and is counted as violating."""
        fence = self._load_fence
        return fence.built - fence.done

    def _park_load(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool,
    ) -> None:
        """Holds a load with a young destination until every worker has
        acknowledged the fence its id ships with (``fence_job_ids``)."""
        self._parked_loads[job_id] = _ParkedLoad(
            keys, device_block_ids, req_id, pinned, time.perf_counter()
        )
        self.telemetry["loads_waited"] += 1

    def _ack_parked_load(self, job_id: int, count: int) -> None:
        load = self._parked_loads[job_id]
        load.acks += count
        assert load.acks <= self.config.num_workers
        if load.acks < self.config.num_workers:
            return
        del self._parked_loads[job_id]
        tel = self.telemetry
        waited = int((time.perf_counter() - load.parked_at) * 1e6)
        tel["load_wait_us"] += waited
        tel["load_wait_max_us"] = max(tel["load_wait_max_us"], waited)
        self._submit_load(
            job_id, load.keys, load.device_block_ids, load.req_id, load.pinned
        )

    def _submit_load(
        self,
        job_id: int,
        keys: list[OffloadKey],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool,
    ) -> None:
        """Submits a load job's DMA. Precondition, checked here when the load
        fence is on or counting: no destination is young, i.e. the last pass that
        scheduled a request holding each destination has finished on every stage
        (offload/load_fence.py). A load submitted against it counts in
        ``loads_violating``, which stays 0 with VLLM_TPU_OFFLOAD_LOAD_FENCE=on. A
        load submitted that the wider rule (any pass out at the free) would have
        held counts in ``loads_wide_only``."""
        fence = self.__dict__.get("_load_fence")
        if fence is not None:
            young = fence.young(device_block_ids)
            if not young and fence.wide_young(device_block_ids):
                self.telemetry["loads_wide_only"] += 1
            if young:
                self.telemetry["loads_violating"] += 1
                if fence.parks:
                    logger.warning(
                        "TPURaidenOffloadingConnector: load job %d (req %s) submitted "
                        "with %d of %d destinations held by a request scheduled in a "
                        "pass not yet taken (passes built %d, taken below %d)",
                        job_id,
                        req_id,
                        young,
                        len(device_block_ids),
                        fence.built,
                        fence.done,
                    )
        self._raiden_manager.submit_load_job(
            job_id, keys, device_block_ids, req_id, pinned=pinned
        )
        self.telemetry["loads"] += 1
        self.telemetry["load_keys"] += len(keys)

    def _store_victims(self) -> None:
        """Store this step's evicted blocks and drain them before the step's
        metadata ships, so the new owners' forward passes cannot overwrite a
        block before its bytes reach the host."""
        tap = self._victim_tap
        keep, counts = victim.select_victims(
            tap.take(),
            self._victim_ref(),
            self._victim_min_age,
            self._victim_groups,
            skip=self.__dict__.get("_victim_skip"),
        )
        tel = self.telemetry
        for name, n in counts.items():
            tel[name] = tel.get(name, 0) + n
        if self.__dict__.get("_victim_written", False):
            # Passes built whose output the engine has not taken: the steps in
            # flight before this one (11 on a loaded PP8 ring prefill). Growing
            # without bound means the output hook never fires and nothing is
            # stored.
            tel["victim_passes_unanswered"] = tap.step - tap.done
        if keep:
            sup = self.__dict__.get("_supersede")
            if sup is not None:
                keep, ck_skipped = sup.filter_victims(keep, get_offload_group_idx)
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
            if keys:
                job_id = self._generate_job_id()
                t0 = time.perf_counter()
                manager.submit_store_job(job_id, keys, [source[k] for k in keys])
                prob = self.__dict__.get("_probation")
                if prob is not None:
                    prob.on_stored(keys)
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
            vasync.top_up(self._victim_ref())
        prob = self.__dict__.get("_probation")
        if prob is not None:
            prob.flush()
        tap.advance()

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

    def _enable_supersede(self) -> None:
        """``VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED`` (offload/supersede.py):
        victim stores skip a checkpoint whose chain has a later boundary
        resident, and a finished request demotes its chain's older boundaries
        in the state classes. Only with the synchronous victim policy over the
        tier classes, and without the other eviction-order levers."""
        manager = self._raiden_manager
        name = "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED"
        if not self.__dict__.get("_victim", False) or not isinstance(
            manager, TieredOffloadingManager
        ):
            raise ValueError(
                f"TPURaidenOffloadingConnector: {name} needs "
                f"{victim.POLICY_ENV}=victim and VLLM_TPU_OFFLOAD_TIER_CLASSES=1"
            )
        clashes = [
            other
            for other, on in (
                (
                    "VLLM_TPU_OFFLOAD_TIER_SKIP_SUPERSEDED",
                    self.__dict__.get("_victim_skip") is not None,
                ),
                (
                    "VLLM_TPU_OFFLOAD_VICTIM_ASYNC",
                    self.__dict__.get("_vasync") is not None,
                ),
                (
                    "VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY",
                    any(m.__dict__.get("_slru") is not None for m in manager.managers),
                ),
            )
            if on
        ]
        if clashes:
            raise ValueError(
                f"TPURaidenOffloadingConnector: {name} reorders host-tier "
                f"eviction on its own; unset {', '.join(clashes)}"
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
                f"TPURaidenOffloadingConnector: {name} needs offloaded state "
                f"groups of one chunk geometry (got {sorted(state)}, hashes per "
                f"chunk {sorted(steps)}) and keys of block hash + group"
            )
        manager.set_demote(True)
        groups = sorted(g.group_idx for g in configs)
        tracker = SupersedeTracker(
            groups, steps.pop(), make_offload_key, manager.holds, manager.demote
        )
        # The engine's block pool (HBM residency) arrives with the first
        # eviction the victim tap sees; nothing is skipped or recorded before.
        tap = self._victim_tap
        base_on_evict = tap.on_evict

        def on_evict(pool, block, _base=base_on_evict, _tracker=tracker):
            _tracker.pool = pool
            _base(pool, block)

        tap.on_evict = on_evict
        self._supersede = tracker
        tel = self.telemetry
        for counter in SUPERSEDE_COUNTERS:
            tel.setdefault(counter, 0)
        logger.info(
            "TPURaidenOffloadingConnector: superseded state demotion on (victim "
            "stores skip a checkpoint whose chain holds a later boundary; a "
            "finished request demotes its older boundaries in the state "
            "classes, evicted first); state groups %s, classes %s, map cap %d",
            groups,
            ",".join(c.name for c in manager.classes if c.per_checkpoint),
            SUPERSEDE_MAP_CAP,
        )

    def _enable_probation(self) -> None:
        """``VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION`` (offload/probation.py):
        the tier demotes the blocks of first-turn requests once they land.
        Uses the demotion queue of VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED."""
        if self.__dict__.get("_supersede") is None:
            raise ValueError(
                "TPURaidenOffloadingConnector: "
                "VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION needs "
                "VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED=1 (its demotion queue)"
            )
        manager = self._raiden_manager
        self._probation = FirstTurnProbation(manager.holds, manager.demote)
        logger.info(
            "TPURaidenOffloadingConnector: first-turn probation on (the tier "
            "demotes the blocks of requests that extend no finished chain)"
        )

    def _enable_prompt_tail(self, u: int) -> None:
        """Compact prompt-end tail records in the host tier."""
        manager = self._raiden_manager
        configs = self.config.kv_group_configs
        probe = b"\x02" * 32
        problems = []
        if not self.__dict__.get("_victim", False):
            problems.append(f"{victim.POLICY_ENV}=victim is not set")
        if self._mamba_align_size is None:
            problems.append("no offloaded Mamba group in align cache mode")
        if not self.__dict__.get("_restores_state", False):
            problems.append("the tier does not hold every recurrent-state group")
        if (
            self.config.blocks_per_chunk != 1
            or len({g.tokens_per_chunk for g in configs}) != 1
        ):
            problems.append("the groups do not share one chunk of one block")
        if any(g.is_eagle_group for g in configs) or any(
            g.sliding_window_size_in_chunks is not None
            and not isinstance(g.kv_cache_spec, MambaSpec)
            for g in configs
        ):
            problems.append("an EAGLE or windowed attention group is offloaded")
        if self.config.supports_partial_tail:
            problems.append("vLLM's native partial tail (--prefix-match-unit) is on")
        if isinstance(manager, TieredOffloadingManager) and any(
            getattr(c, "shard_of", None) is not None for c in manager.classes
        ):
            problems.append("remote host-tier store shards hold the classes")
        if (
            bytes(make_offload_key(probe, 3))[:-4] != probe
            or get_offload_group_idx(make_offload_key(probe, 3)) != 3
        ):
            problems.append("offload keys are not block hash + group")
        if problems:
            raise ValueError(f"{prompt_tail.ENV}={u} refused: " + "; ".join(problems))
        block = configs[0].tokens_per_chunk
        state = [
            i for i, g in enumerate(configs) if isinstance(g.kv_cache_spec, MambaSpec)
        ]
        salt = prompt_tail.layout_salt(
            u,
            block,
            [(g.group_idx, type(g.kv_cache_spec).__name__) for g in configs],
        )
        tail = prompt_tail.PromptTail(
            u,
            block,
            configs,
            state,
            (),
            make_offload_key,
            salt,
            self._victim_min_age,
            step=configs[0].hashes_per_chunk,
        )
        self._tail = tail
        inner_lookup = self._lookup
        inner_key = self._make_boundary_key

        def _lookup(req_status, max_num_new_tokens=None):
            out = inner_lookup(req_status, max_num_new_tokens)
            ext = tail.extend(self, req_status, out, max_num_new_tokens)
            if ext != out and tail.draft_idx:
                from vllm_torchtpu.core import producer_draft_cache as pdc

                window = getattr(req_status.req, pdc.TIER_ATTR, None)
                if window is not None:
                    start, dx = int(window[0]), int(window[1])
                    setattr(
                        req_status.req,
                        pdc.TIER_ATTR,
                        (start, tail.draft_end(self, req_status, start, dx)),
                    )
            return ext

        def _make_boundary_key(request, group_idx, boundary_tokens, req_context):
            key = tail.boundary_key(request.request_id, group_idx, boundary_tokens)
            if key is None:
                return inner_key(request, group_idx, boundary_tokens, req_context)
            req_context.set_offload_key_position(key, boundary_tokens)
            return key

        self.__dict__["_lookup"] = _lookup
        self.__dict__["_make_boundary_key"] = _make_boundary_key
        logger.info(
            "TPURaidenOffloadingConnector: prompt-tail records on "
            "(unit %d, block %d, state groups %s, groups %s)",
            u,
            block,
            [configs[i].group_idx for i in state],
            [g.group_idx for g in configs],
        )

    def _tail_store(self, keys: list, device_block_ids: list[int]) -> bool:
        """Store one tail record synchronously and drain before returning."""
        manager = self._raiden_manager
        source = dict(zip(keys, device_block_ids))
        todo = manager.prepare_victim_store(list(keys))
        missing = [k for k in keys if k not in todo and not manager.holds(k)]
        if missing:
            if todo:
                manager.on_store_job_cancelled(todo)
            return False
        if not todo:
            return True
        job_id = self._generate_job_id()
        manager.submit_store_job(job_id, todo, [source[k] for k in todo])
        done = manager.drain_jobs({job_id})
        if self.__dict__.get("_fatal_drain", False) and not any(
            f.job_id == job_id for f in done
        ):
            raise RuntimeError(
                f"TPURaidenOffloadingConnector: prompt-tail store job {job_id} "
                f"({len(todo)} keys) did not finish within the drain timeout; "
                "its source blocks are about to be reused under a live "
                "transfer, so the engine stops before this step's metadata "
                "ships (VLLM_TPU_OFFLOAD_TIER_CLASSES). Rerun."
            )
        return any(f.job_id == job_id and f.success for f in done)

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
            "TPURaidenOffloadingConnector: async victim evict-ahead on "
            "(VLLM_TPU_OFFLOAD_VICTIM_ASYNC=%d blocks/pool; %s)",
            reserve,
            "drain timeout fatal" if self._vasync.fatal else "drain timeout poisons",
        )

    # Cumulative host-tier counters, logged every VLLM_TPU_OFFLOAD_TELEMETRY_S
    # seconds (60 by default; <= 0 turns the line off) with the container's
    # memory, so a serving log shows the tier working and its host footprint.
    # Created lazily: tests build this scheduler without __init__.
    _TELEMETRY_KEYS = (
        "loads",
        "load_keys",
        "loads_done",
        "failed_load_blocks",
        "stores",
        "store_keys",
        "stores_done",
        "stores_cancelled",
    )

    @property
    def telemetry(self) -> dict[str, int]:
        return self.__dict__.setdefault(
            "_telemetry", dict.fromkeys(self._TELEMETRY_KEYS, 0)
        )

    def telemetry_line(self) -> str:
        mem = _cgroup_memory()

        def gib(v):
            return "n/a" if v is None else f"{v / 1024**3:.1f}GiB"

        counters = " ".join(f"{k}={v}" for k, v in self.telemetry.items())
        fence = self.__dict__.get("_load_fence")
        fence_part = (
            ""
            if fence is None
            else f"loads_parked={len(self._parked_loads)} load_fence={fence.mode} "
            f"load_fence_out={self._load_fence_out()} "
        )
        line = (
            f"offload-tier telemetry: {counters} "
            f"fence_pending={len(self._fence_pending)} {fence_part}"
            f"mem_current={gib(mem['current'])} mem_peak={gib(mem['peak'])} "
            f"mem_max={gib(mem['max'])} mem_src={mem['source']}"
        )
        manager = self.__dict__.get("_raiden_manager")
        if isinstance(manager, TieredOffloadingManager):
            line += " " + manager.telemetry_line()
        # Draft-KV prefix caching: draft tier lookup counters on this scheduler.
        e_tel = self.__dict__.get("_q38_draft_tier_tel")
        if e_tel:
            line += " e_draft_tier=" + ",".join(f"{k}:{v}" for k, v in e_tel.items())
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
        sup = self.__dict__.get("_supersede")
        if sup is not None and manager is not None:
            stats = manager.demote_stats()
            line += f" {sup.telemetry()} tier_demote=" + ",".join(
                f"{k}:{v}" for k, v in stats.items()
            )
        prob = self.__dict__.get("_probation")
        if prob is not None:
            line += " " + prob.telemetry()
        tail = self.__dict__.get("_tail")
        if tail is not None:
            line += " " + tail.telemetry()
        return line

    def _maybe_log_telemetry(self) -> None:
        period = float(tpu_envs.VLLM_TPU_OFFLOAD_TELEMETRY_S)
        if period <= 0:
            return
        now = time.monotonic()
        next_at = self.__dict__.setdefault("_telemetry_next", now + period)
        if now >= next_at:
            self.__dict__["_telemetry_next"] = now + period
            logger.info("%s", self.telemetry_line())

    def get_num_new_matched_tokens(self, request, num_computed_tokens, *args, **kwargs):
        out = super().get_num_new_matched_tokens(
            request, num_computed_tokens, *args, **kwargs
        )
        if lookup_log.enabled():
            try:
                lookup_log.log_lookup(self, request, num_computed_tokens, out[0])
            except Exception:  # a diagnostic must never fail a schedule pass
                logger.exception(
                    "prefix-lookup: line failed for %s", request.request_id
                )
        return out

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        tail = self.__dict__.get("_tail")
        if tail is not None:
            tail.pool = gpu_block_pool

    def request_finished(self, request: Request, *args, **kwargs):
        draft_jobs = self.__dict__.get("_q38_draft_jobs")
        if draft_jobs:
            stale = [
                jid
                for jid, (req, _, _) in draft_jobs.items()
                if req.request_id == request.request_id
            ]
            for jid in stale:
                draft_jobs.pop(jid, None)
        out = super().request_finished(request, *args, **kwargs)
        sup = self.__dict__.get("_supersede")
        if sup is not None:
            # Before the scheduler frees the request's blocks, so HBM still
            # holds the chain's checkpoints.
            _, demoted = sup.on_finished(request.block_hashes)
            tel = self.telemetry
            tel["ck_sup_finished"] = tel.get("ck_sup_finished", 0) + 1
            tel["ck_demote_superseded"] = tel.get("ck_demote_superseded", 0) + demoted
        prob = self.__dict__.get("_probation")
        if prob is not None:
            # The prompt's full blocks only: the next turn's prompt need not
            # repeat this turn's output token for token.
            group = self.config.kv_group_configs[0]
            hash_tokens = group.tokens_per_chunk // group.hashes_per_chunk
            prompt = int(getattr(request, "num_prompt_tokens", 0) or 0)
            prob.on_finished(request.block_hashes[: prompt // hash_tokens])
        tail = self.__dict__.get("_tail")
        if tail is not None:
            tail.on_finished(self, request)
        return out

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
        fence = self.__dict__.get("_load_fence")
        if fence is not None:
            fence.tag(scheduler_output)
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        tail = self.__dict__.get("_tail")
        if tail is not None:
            # Before the victim store: a fresh block it takes may evict a cached one.
            tail.plan_capture(self, scheduler_output)
        if self.__dict__.get("_victim", False):
            if self.__dict__.get("_victim_written", False):
                # The pass this output belongs to, before _store_victims ends it.
                self._victim_tap.tag(scheduler_output)
            # Before anything else ships: this step's allocations may reuse
            # the victims' blocks.
            self._store_victims()

        manager = self._raiden_manager
        mc_on = getattr(manager, "mc_on", False)
        if mc_on:
            manager.mc_step()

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

        finished_store_ids: list[int] = []
        finished_loads: dict[int, str] = {}
        failed_load_req_ids: set[str] = set()
        drained: list = []

        def submit_loads() -> None:
            # Submit load jobs immediately: destination HBM blocks are freshly
            # allocated. Under VLLM_TPU_OFFLOAD_LOAD_FENCE=on, a load into a block
            # that a request scheduled in a pass still in flight held parks
            # behind the store fence instead; _submit_load checks the rule.
            for job_id, job in meta.load_jobs.items():
                src_spec, dst_spec = job.src_spec, job.dst_spec
                assert isinstance(src_spec, RaidenLoadStoreSpec)
                assert isinstance(dst_spec, GPULoadStoreSpec)
                device_block_ids = dst_spec.block_ids.tolist()
                assert len(device_block_ids) == len(src_spec.keys), (
                    len(device_block_ids),
                    len(src_spec.keys),
                )
                if fence is not None and fence.parks and fence.young(device_block_ids):
                    self._park_load(
                        job_id,
                        src_spec.keys,
                        device_block_ids,
                        job.req_id,
                        src_spec.pinned,
                    )
                    new_fence_ids.add(job_id)
                    continue
                self._submit_load(
                    job_id,
                    src_spec.keys,
                    device_block_ids,
                    job.req_id,
                    src_spec.pinned,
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
        for finished_job in list(drained) + manager.poll_finished_jobs():
            if finished_job.op == AdmissionOp.STORE:
                finished_store_ids.append(finished_job.job_id)
                self.telemetry["stores_done"] += 1
            else:
                assert finished_job.req_id is not None
                finished_loads[finished_job.job_id] = finished_job.req_id
                if self._q38_is_failed_load(finished_job):
                    failed_load_req_ids.add(finished_job.req_id)
                self.telemetry["loads_done"] += 1
                self.telemetry["failed_load_blocks"] += len(
                    finished_job.failed_device_block_ids
                )
        self._maybe_log_telemetry()
        if fence is not None:
            fence.end_pass()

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
            mc_ops=manager.mc_take_wire_ops() if mc_on else [],
        )

    # Log the first 20 failed host-tier loads, then every 100th, with cumulative counts.
    _Q38_FAIL_LOG_FIRST = 20
    _Q38_FAIL_LOG_EVERY = 100

    def _q38_is_failed_load(self, finished_job) -> bool:
        """Return True if ``finished_job`` should be reported as a failed load
        on its request (``failed_recving``).

        Runs the draft-failure hook (``_q38_draft_failure_hook``) on every
        finished load and drains ``take_failed_load_groups``; a failure confined
        to the draft window is diverted so the target load still succeeds.
        """
        hook = self.__dict__.get("_q38_draft_failure_hook")
        diverted = bool(hook(self, finished_job)) if hook is not None else False
        manager = self.__dict__.get("_raiden_manager")
        if isinstance(manager, TieredOffloadingManager):
            manager.take_failed_load_groups(finished_job.job_id)
        if finished_job.success:
            return False
        tel = self.__dict__.setdefault("_q38_fixh_tel", {"failed_load_jobs": 0})
        if diverted:
            tel["draft_only_failures"] = tel.get("draft_only_failures", 0) + 1
            return False
        tel["failed_load_jobs"] += 1
        n = tel["failed_load_jobs"]
        if n <= self._Q38_FAIL_LOG_FIRST or n % self._Q38_FAIL_LOG_EVERY == 0:
            logger.warning(
                "Offload-tier load job %d (req %s) failed: %d device "
                "blocks, reported per request (failed_recving) | cumulative %s",
                finished_job.job_id,
                finished_job.req_id,
                len(getattr(finished_job, "failed_device_block_ids", ())),
                tel,
            )
        return True

    def update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.mc_acks:
            mc_acks = getattr(self._raiden_manager, "mc_on_acks", None)
            if mc_acks is not None:
                mc_acks(meta.mc_acks)
        if isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.fenced_jobs:
            parked_loads = self.__dict__.get("_parked_loads", ())
            for job_id, count in meta.fenced_jobs.items():
                if job_id in parked_loads:
                    self._ack_parked_load(job_id, count)
                    continue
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
        fence = self.__dict__.get("_load_fence")
        if fence is not None:
            load_fence.deactivate(fence)
        super().shutdown()


class TPURaidenOffloadingConnector(OffloadingConnector):
    """Top-level facade connector for the store-backed (V2) raiden KV offload path."""

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """No layout preference, unlike the `OffloadingConnector` this extends.

        Upstream asks for "LBHNC" ("BLHNC" with HiSparse), a layout the TPU
        KV cache does not use; these pages are opaque bytes to this connector.
        """
        return None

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
            # Mooncake L3 pool worker agent (created on the first op).
            self._mc_agent = None
            self._mc_acks: dict = {}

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
        """Forward vLLM's scheduler block pool to the scheduler side."""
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
        check_kv_leaves_registered(self._vllm_config, kv_cache_config, layer_page_bytes)

        pool_storages: dict[int, tuple[torch.UntypedStorage, torch.device]] = {}
        for layer_kv_cache in kv_caches.values():
            state_tensors = (
                [layer_kv_cache]
                if isinstance(layer_kv_cache, torch.Tensor)
                else layer_kv_cache
            )
            for tensor in state_tensors:
                storage = tensor.untyped_storage()
                pool_storages.setdefault(storage.data_ptr(), (storage, tensor.device))

        from vllm_torchtpu.offload.model_hooks import get_offload_hooks

        group_regions = None
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_CLASSES:
            # Host tier classes: each group refers to the regions its own
            # layers occupy, by the model's plan, and the tensors are in
            # region order (TPURaidenStoreOffloadingSpec._tier_worker).
            pool_storages, group_regions = _planned_region_storages(
                self.connector_worker.kv_cache_config, kv_caches
            )

        hooks = get_offload_hooks(getattr(self, "_vllm_config", None))
        if hooks is not None:
            # A worker's unified pool is several raw regions under the gcd
            # group rule (2 per PP8 stage); every one must be registered.
            expected = hooks.pool_regions(self.connector_worker.kv_cache_config)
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

        self.connector_worker._init_worker(
            CanonicalKVCaches(tensors=pool_tensors, group_data_refs=group_data_refs)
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

        if meta.fence_job_ids:
            # Establish an asynchronous device fence before acknowledging store jobs:
            # 1. Dispatch any deferred pool writes so they precede the fence event.
            # 2. Record a stream event to track completion without host-side blocking.
            assert self._pool_sync_tensors, (
                "KV pool tensors must be registered before the save fence"
            )
            _enqueue_pool_writes(self._pool_sync_tensors)
            self._pending_fences.append(
                (set(meta.fence_job_ids), _record_fence_event())
            )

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

        mc_ops = getattr(meta, "mc_ops", None)
        if mc_ops or self.__dict__.get("_mc_agent") is not None:
            self._mc_service(mc_ops or [])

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

    def _mc_service(self, ops: list) -> None:
        """Hand new Mooncake pool ops to the agent; collect its acks."""
        from vllm_torchtpu.offload.mooncake_pool import (
            MooncakeConfig,
            MooncakeWorkerAgent,
            merge_acks,
        )

        agent = self.__dict__.get("_mc_agent")
        if agent is None:
            assert self.connector_worker is not None
            tiered = self.connector_worker.worker
            by_class: dict[str, list] = {}
            for label, worker in getattr(tiered, "workers", {}).items():
                by_class.setdefault(label.split("#", 1)[0], []).append(
                    (label, worker)
                )
            agent = MooncakeWorkerAgent(MooncakeConfig.from_env(), by_class)
            self._mc_agent = agent
        if ops:
            agent.submit(ops)
        acks = agent.poll()
        if acks:
            merge_acks(self._mc_acks, acks)

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        mc_acks = self.__dict__.get("_mc_acks") or {}
        if not (self._fenced_jobs or self._completed_jobs or mc_acks):
            return None
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            fenced_jobs=self._fenced_jobs,
            mc_acks=mc_acks,
        )
        self._completed_jobs = {}
        self._fenced_jobs = {}
        self._mc_acks = {}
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
