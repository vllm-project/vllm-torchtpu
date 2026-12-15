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
  report their destination blocks for automatic recomputation. With
  `TPU_RAIDEN_SCHEDULER_COMPLETION` successful jobs complete on the scheduler
  instead (`core/raiden_scheduler_completion.py`); failed loads keep the echo.

- Memory reuse (jobs_to_flush): Handled entirely scheduler-side. Fence-pending
  stores are cancelled before launching, while active transfers are drained
  synchronously before shipping metadata, preventing torn reads upon block reuse.
  The flush runs before the step's loads are submitted, so a load into a reused
  block cannot race its old store's copy. With
  `TPU_ENGINE_STEP_TIMING_LOG_INTERVAL` > 0 (seconds) the scheduler logs, once
  per interval, how many steps flushed a store and then submitted loads, and
  how long the drains held them (`_FlushTiming`).

- Lazy offload (`"lazy_offload": true` in kv_connector_extra_config): blocks
  are stored only on their way out of HBM instead of as they are computed.
  Each step the scheduler scans the first `lazy_window_blocks` free HBM blocks
  (the ones the allocator hands out next, evicting what they cache) and stores
  every whole cached block the tier does not hold yet. The tier then holds
  what HBM dropped rather than a copy of what HBM still has, so it adds its
  capacity to HBM's even when smaller. A scanned block stays where it is in
  the free queue (no pin): if the allocator takes it before its store
  finishes, the memory-reuse flush above cancels or drains the store. Blocks
  are stored as the HBM prefix cache holds them, so a tier hit serves what an
  HBM hit on the same block would. A lookup refreshes only the tier's copies
  past the request's HBM hit, so the tier's LRU order follows what HBM
  dropped. A block the tier already holds is skipped by the scan, so its copy
  keeps the age of its first store; with
  `TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE=1` the scan moves that copy to the
  Most Recently Used end instead, as HBM is about to drop its own.

- Partial blocks (`VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS=1`, lazy offload
  only): a finished request frees its blocks last block first, so its partly
  filled last block is the first to leave HBM. The lazy scan also stores such
  a block, under the hash of its valid tokens, which is the key vLLM's
  partial-tail lookup probes. A lookup past its last whole-block hit then
  probes those keys at each hash boundary of the next block, and a hit is
  loaded into a fresh block with only its valid tokens counted as computed;
  the request computes the rest of the block. It needs
  `TPU_OFFLOAD_KEEP_EAGLE_TAIL=1` and no annotated drafter group, because a
  lookup that drops its last hit chunk would drop the partial entry too.
"""

from __future__ import annotations

import gc
import os
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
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
    RequestOffloadState,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    OffloadKey,
    PrepareStoreOutput,
    make_offload_key,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import contiguous_alloc
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    FinishedJob,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    all_ranks_kv_bytes_per_block,
    per_rank_kv_bytes_per_block,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        SchedulerOffloadConfig,
    )
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Lazy offload scans this many free HBM blocks by default: 64 DCP16 blocks
# (4096 tokens each) cover a ~256K-token tier load, the largest allocation a
# single prefill step makes in practice. A block the allocator takes before
# its store completes is not offloaded, so the window must run ahead of a
# step's allocations.
_DEFAULT_LAZY_WINDOW_BLOCKS = 64
# Lazy store jobs belong to no request; this stands in for the owner.
_LAZY_JOB_OWNER = "raiden-lazy-offload"
_LAZY_STATS_INTERVAL_S = 30.0
# TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN: smoothing of the blocks allocated per step
# (exponential, this weight on the newest step), and the largest re-probe
# period in steps, which binds only while almost nothing is allocated.
_INCREMENTAL_ALLOC_WEIGHT = 0.1
_INCREMENTAL_MAX_PERIOD = 64


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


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


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)

    def aggregate(self, other):
        assert isinstance(other, RaidenOffloadingWorkerMetadata)
        merged_completed = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged_completed[job_id] = merged_completed.get(job_id, 0) + v
        merged_fenced = dict(self.fenced_jobs)
        for job_id, v in other.fenced_jobs.items():
            merged_fenced[job_id] = merged_fenced.get(job_id, 0) + v
        # completed_jobs and transfer_stats are inherited from vLLM base dataclass.
        return RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=merged_completed,
            # pyrefly: ignore[unexpected-keyword]
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
            fenced_jobs=merged_fenced,
        )


@dataclass
class _ParkedStore:
    """A store job parked until every worker rank acknowledges the device fence."""

    keys: list[OffloadKey]
    device_block_ids: list[int]
    acks: int = 0


@dataclass
class _LazyOffload:
    """Lazy-offload state: HBM blocks are stored only as they near eviction."""

    window_blocks: int
    # Tokens per offload chunk (one HBM block) by KV cache group id.
    chunk_tokens: dict[int, int]
    # Also store partly filled blocks, keyed by the hash of their valid tokens.
    partial_blocks: bool = False
    gpu_block_pool: BlockPool | None = None
    # In-flight lazy store jobs; they belong to no request.
    jobs: set[int] = field(default_factory=set)
    # Keys whose store failed, not offered again while their block waits in
    # the window (a retry would most likely fail the same way).
    failed_keys: set[OffloadKey] = field(default_factory=set)
    # TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE: a scanned block whose key the
    # tier already holds has its tier copy moved to the Most Recently Used end.
    refresh_resident: bool = False
    # Block id -> key of every block the previous scan saw, so a block that
    # waits in the window across steps is refreshed once, not every step.
    refreshed: dict[int, OffloadKey] = field(default_factory=dict)
    # Bounded cache of block_hash -> (chunk_tokens, OffloadKey) across steps.
    key_cache: dict[object, tuple[int | None, OffloadKey | None]] = field(
        default_factory=dict
    )
    # stored: jobs created; cancelled: flushed before launch (the block was
    # reused first); drained: flushed in flight (waited for); failed;
    # refreshed: tier-resident keys moved to the Most Recently Used end.
    stats: Counter = field(default_factory=Counter)
    logged_stats: Counter = field(default_factory=Counter)
    last_log: float = 0.0
    # Candidate blocks the scan has seen over all steps; read by the
    # TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S counters.
    scanned: int = 0
    # TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN state; None runs the full scan.
    incremental: _IncrementalScan | None = None


@dataclass
class _IncrementalScan:
    """TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN: which window keys the tier held at
    their last probe, so the lazy scan need not ask again every step.

    The full scan probes every window candidate every step, so a key the tier
    loses while its block waits in the window is offered again at the next
    step. This scan skips a key whose last probe found its whole chain in the
    host pool until the store's eviction callback reports the key lost
    (`RaidenOffloadingManager.take_lost_keys`) or a rolling re-probe reaches
    it: each step re-probes the longest-unprobed cached keys, at least
    ceil(cached / period) of them and every one last probed `period` or more
    steps ago, so every window key is asked again at least every `period`
    steps. The period is a quarter of the window's runway, runway =
    min(window, free blocks) / blocks allocated per step: a key lost without a
    callback is still offered with about three quarters of its runway left.
    Every other decision (candidates, admission, refresh) is the full scan's.
    """

    period: int = 1
    alloc_per_step: float | None = None
    window_len: int = 0
    runway: float = 0.0
    step: int = 0
    # Cached key -> step of its last probe, oldest probe first.
    probed_at: dict[OffloadKey, int] = field(default_factory=dict)
    # Since the last log line.
    steps: int = 0
    probes: int = 0
    skipped: int = 0
    reprobes: int = 0
    reprobe_max: int = 0
    lost: int = 0

    def note_allocations(self, num_blocks: int) -> None:
        a = self.alloc_per_step
        self.alloc_per_step = (
            float(num_blocks)
            if a is None
            else a + _INCREMENTAL_ALLOC_WEIGHT * (num_blocks - a)
        )

    def set_period(self, window_len: int) -> None:
        """period = floor(runway / 4), runway = window_len / blocks allocated
        per step; at least 1, at most _INCREMENTAL_MAX_PERIOD."""
        a = self.alloc_per_step or 0.0
        self.window_len = window_len
        runway = window_len / a if a > 0 else float("inf")
        if runway >= 4 * _INCREMENTAL_MAX_PERIOD:
            # Nothing allocated lately: no block is leaving the window. The
            # average only decays toward 0 (x0.9 per idle call), so after a
            # long lull window_len / a overflows to inf, and inf // 4 is nan.
            self.runway = runway
            self.period = _INCREMENTAL_MAX_PERIOD
            return
        self.runway = runway
        self.period = max(1, int(runway // 4))

    def forget(self, lost: set[OffloadKey]) -> None:
        cached = self.probed_at
        for key in lost:
            if cached.pop(key, None) is not None:
                self.lost += 1

    def select(self, keys: list[OffloadKey]) -> list[OffloadKey]:
        """The window keys to probe this step, in window order."""
        self.step += 1
        cached = self.probed_at
        window = set(keys)
        for key in [k for k in cached if k not in window]:
            del cached[key]
        due = self.step - self.period
        quota = -(-len(cached) // self.period)
        reprobe: set[OffloadKey] = set()
        for key, probed in cached.items():
            if len(reprobe) >= quota and probed > due:
                break
            reprobe.add(key)
        probe = [key for key in keys if key not in cached or key in reprobe]
        self.steps += 1
        self.probes += len(probe)
        self.skipped += len(keys) - len(probe)
        self.reprobes += len(reprobe)
        self.reprobe_max = max(self.reprobe_max, len(reprobe))
        return probe

    def update(self, probed: list[OffloadKey], host_resident: set[OffloadKey]) -> None:
        """Remember the probed keys the host pool holds whole; forget the
        rest (offered for a store, in flight, or held only on a peer)."""
        cached = self.probed_at
        step = self.step
        for key in probed:
            cached.pop(key, None)
            if key in host_resident:
                cached[key] = step


@dataclass
class _FlushTiming:
    """Per-interval counts of the memory-reuse flush that build_connector_meta
    runs before it submits the step's loads, kept only when
    TPU_ENGINE_STEP_TIMING_LOG_INTERVAL > 0 and logged once per interval.

    A drain before load is a call that cancelled or drained at least one store
    and then submitted at least one load: those loads waited for the drain. Its
    wait is the drain's (0 when the call only cancelled). Every drain's wait is
    also counted, whether or not a load followed."""

    interval_s: float
    start: float
    before_load: int = 0
    before_load_wait_s: float = 0.0
    before_load_wait_max_s: float = 0.0
    drains: int = 0
    drain_wait_s: float = 0.0
    drain_wait_max_s: float = 0.0

    @classmethod
    def from_env(cls) -> _FlushTiming | None:
        interval_s = tpu_envs.TPU_ENGINE_STEP_TIMING_LOG_INTERVAL
        if interval_s <= 0:
            return None
        return cls(interval_s=interval_s, start=time.perf_counter())

    def note(self, flushed: bool, drain_wait_s: float | None, loaded: bool) -> None:
        """Counts one build_connector_meta call; drain_wait_s is None when it
        drained nothing. Logs and restarts the counts once the interval is up."""
        wait_s = 0.0
        if drain_wait_s is not None:
            wait_s = drain_wait_s
            self.drains += 1
            self.drain_wait_s += wait_s
            self.drain_wait_max_s = max(self.drain_wait_max_s, wait_s)
        if flushed and loaded:
            self.before_load += 1
            self.before_load_wait_s += wait_s
            self.before_load_wait_max_s = max(self.before_load_wait_max_s, wait_s)
        now = time.perf_counter()
        if now - self.start >= self.interval_s:
            self._log(now)

    def _log(self, now: float) -> None:
        logger.info(
            "TPURaidenOffloadingConnector: drain before load | wall=%.3fs | "
            "drains_before_load=%d before_load_wait_sum=%.3fms "
            "before_load_wait_max=%.3fms | drains=%d drain_wait_sum=%.3fms "
            "drain_wait_max=%.3fms",
            now - self.start,
            self.before_load,
            self.before_load_wait_s * 1e3,
            self.before_load_wait_max_s * 1e3,
            self.drains,
            self.drain_wait_s * 1e3,
            self.drain_wait_max_s * 1e3,
        )
        self.before_load = self.drains = 0
        self.before_load_wait_s = self.before_load_wait_max_s = 0.0
        self.drain_wait_s = self.drain_wait_max_s = 0.0
        self.start = now


# First lookups remembered per request id, oldest dropped past this count.
_TIER_COUNTERS_MAX_SEEN = 65536
# A build_connector_meta call at least this long logs one spike line.
_GC_PROBE_SPIKE_S = 0.2


class _GcProbe:
    """Log-only CPython collection timing, kept with the tier counters.

    A `gc.callbacks` hook times every collection by generation, and the part
    that lands inside build_connector_meta, so the counters can tell whether
    the engine thread's build_meta spikes are collections. It takes no lock,
    adds no sync and changes nothing collected or scheduled: the callback
    only reads perf_counter and adds floats (a racing thread can at worst
    misattribute one collection in the log).
    """

    def __init__(self) -> None:
        self.n = [0, 0, 0]
        self.s = [0.0, 0.0, 0.0]
        self.max_s = [0.0, 0.0, 0.0]
        self.in_bcm = False
        self.bcm_n = [0, 0, 0]
        self.bcm_s = 0.0
        # Collection time inside the current build_connector_meta call.
        self.call_s = 0.0
        self.call_gen = -1
        self._t0 = 0.0
        gc.callbacks.append(self._callback)

    def _callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t0 = time.perf_counter()
            return
        dt = time.perf_counter() - self._t0
        gen = min(int(info.get("generation", 0)), 2)
        self.n[gen] += 1
        self.s[gen] += dt
        if dt > self.max_s[gen]:
            self.max_s[gen] = dt
        if self.in_bcm:
            self.bcm_n[gen] += 1
            self.bcm_s += dt
            self.call_s += dt
            self.call_gen = max(self.call_gen, gen)

    def begin_call(self) -> None:
        self.call_s = 0.0
        self.call_gen = -1
        self.in_bcm = True

    def end_call(self) -> None:
        self.in_bcm = False

    def line(self) -> str:
        out = "gc " + " ".join(
            f"g{g} n={self.n[g]} sum={self.s[g] * 1e3:.1f}ms max={self.max_s[g] * 1e3:.1f}ms"
            for g in range(3)
        ) + (
            f" | in_build_meta g0={self.bcm_n[0]} g1={self.bcm_n[1]} "
            f"g2={self.bcm_n[2]} sum={self.bcm_s * 1e3:.1f}ms | frozen="
            f"{gc.get_freeze_count()}"
        )
        self.n = [0, 0, 0]
        self.s = [0.0, 0.0, 0.0]
        self.max_s = [0.0, 0.0, 0.0]
        self.bcm_n = [0, 0, 0]
        self.bcm_s = 0.0
        return out


@dataclass
class _TierCounters:
    """Per-interval host-tier counters, kept only when
    TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S > 0 and logged as one INFO line per
    interval. Log-only: nothing here changes what is stored, loaded or
    scheduled.

    Store jobs count from creation (eager per-request stores and lazy scan
    stores alike): a created job is launched once every rank has fenced, or
    cancelled before that, or drained when its blocks are reused in flight;
    completed / failed count its finished poll. Host evictions are the store's
    LRU sweeps (`RaidenOffloadingManager._on_eviction`): `keys` counts blocks
    that stopped being whole, `sub_blocks` every sub-hash dropped. A lookup is
    one `get_num_new_matched_tokens` call; the first per request also adds its
    HBM-computed and tier-matched tokens and its delay since arrival.

    DMA bytes are derived, not timed: blocks launched (stores, once every rank
    fenced) and submitted (loads) times the host bytes per block, summed over
    the ranks (`all`) and for the rank with the largest share (`max_rank`;
    pipeline stages hold different layers). vLLM's own offload byte metrics
    stay 0 here: the Raiden workers are passive DMA endpoints, handed no
    load or store jobs, so its worker-side transfer stats never run.

    Engine-thread cost: `probes` counts the manager's directory lookups
    (KVCacheStore.lookup calls and the sub-hashes they asked about), in all and
    inside the lazy scan; `drains` the synchronous drains of launched stores
    and their wait; `host` the time in build_connector_meta (all of it, and its
    vLLM base part) and in the scheduler-side completion poll at the start of
    schedule().
    """

    interval_s: float
    start: float
    counts: Counter = field(default_factory=Counter)
    first_delay_s: float = 0.0
    scan_s: float = 0.0
    scan_max_s: float = 0.0
    seen: dict = field(default_factory=dict)
    evicted_keys_base: int = 0
    evicted_sub_base: int = 0
    lazy_scanned_base: int = 0
    lazy_refreshed_base: int = 0
    lookups_base: int = 0
    lookup_keys_base: int = 0
    drain_s: float = 0.0
    drain_max_s: float = 0.0
    bcm_s: float = 0.0
    bcm_max_s: float = 0.0
    bcm_base_s: float = 0.0
    poll_s: float = 0.0
    poll_max_s: float = 0.0
    gc_probe: _GcProbe | None = None
    # Host cost of the emits so far (perf_counter seconds), for the tests.
    emit_s: float = 0.0
    emits: int = 0

    @classmethod
    def from_env(cls) -> _TierCounters | None:
        interval_s = tpu_envs.TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S
        if interval_s <= 0:
            return None
        return cls(
            interval_s=interval_s, start=time.perf_counter(), gc_probe=_GcProbe()
        )

    def note_lookup(self, request: Any, num_computed_tokens: int, matched: Any) -> None:
        counts = self.counts
        counts["lookup_calls"] += 1
        if matched is None:
            counts["lookup_deferred"] += 1
            return
        req_id = request.request_id
        if req_id in self.seen:
            return
        self.seen[req_id] = None
        if len(self.seen) > _TIER_COUNTERS_MAX_SEEN:
            self.seen.pop(next(iter(self.seen)))
        counts["lookup_first"] += 1
        counts["hbm_hit_tokens"] += int(num_computed_tokens)
        counts["tier_hit_tokens"] += int(matched)
        arrival = getattr(request, "arrival_time", None)
        if arrival is not None:
            self.first_delay_s += max(0.0, time.time() - arrival)

    def note_scan(self, seconds: float) -> None:
        self.counts["scan_steps"] += 1
        self.scan_s += seconds
        self.scan_max_s = max(self.scan_max_s, seconds)

    def note_drain(self, seconds: float) -> None:
        self.counts["drains"] += 1
        self.drain_s += seconds
        self.drain_max_s = max(self.drain_max_s, seconds)

    def note_build_meta(
        self, seconds: float, base_seconds: float, scan_seconds: float = 0.0
    ) -> None:
        probe = self.gc_probe
        if probe is not None:
            probe.end_call()
            if seconds >= _GC_PROBE_SPIKE_S:
                logger.info(
                    "TPURaidenOffloadingConnector: build_meta spike | total=%.1fms "
                    "base=%.1fms scan=%.1fms gc=%.1fms gc_max_gen=%d",
                    seconds * 1e3,
                    base_seconds * 1e3,
                    scan_seconds * 1e3,
                    probe.call_s * 1e3,
                    probe.call_gen,
                )
        self.counts["bcm_calls"] += 1
        self.bcm_s += seconds
        self.bcm_max_s = max(self.bcm_max_s, seconds)
        self.bcm_base_s += base_seconds

    def note_poll(self, seconds: float) -> None:
        self.counts["poll_calls"] += 1
        self.poll_s += seconds
        self.poll_max_s = max(self.poll_max_s, seconds)

    def note_finished(self, finished_jobs: Iterable[FinishedJob]) -> None:
        counts = self.counts
        for job in finished_jobs:
            op = "store" if job.op == AdmissionOp.STORE else "load"
            counts[f"{op}_{'completed' if job.success else 'failed'}"] += 1

    def maybe_emit(
        self, manager: RaidenOffloadingManager, lazy: _LazyOffload | None
    ) -> None:
        now = time.perf_counter()
        if now - self.start >= self.interval_s:
            self.emit(now, manager, lazy)

    def emit(
        self,
        now: float,
        manager: RaidenOffloadingManager,
        lazy: _LazyOffload | None,
    ) -> None:
        t0 = time.perf_counter()
        counts = self.counts
        evicted_keys = getattr(manager, "host_evicted_keys", 0)
        evicted_sub = getattr(manager, "host_evicted_sub_hashes", 0)
        scanned = lazy.scanned if lazy is not None else 0
        refreshed = lazy.stats["refreshed"] if lazy is not None else 0
        lookups = getattr(manager, "store_lookups", 0)
        lookup_keys = getattr(manager, "store_lookup_keys", 0)
        all_bpb = all_ranks_kv_bytes_per_block() or 0
        max_bpb = max(per_rank_kv_bytes_per_block(), default=0)
        store_dma = counts["store_launched_blocks"]
        load_dma = counts["load_blocks"]
        logger.info(
            "TPURaidenOffloadingConnector: tier counters | wall=%.3fs | "
            "store jobs=%d blocks=%d launched=%d completed=%d failed=%d "
            "cancelled=%d drained=%d | load jobs=%d blocks=%d completed=%d "
            "failed=%d | host_evict keys=%d sub_blocks=%d | lookup calls=%d "
            "deferred=%d first=%d hbm_hit_tokens=%d tier_hit_tokens=%d "
            "first_delay_sum=%.1fms | scan steps=%d blocks=%d sum=%.3fms "
            "max=%.3fms refreshed=%d | probes lookups=%d keys=%d "
            "scan_lookups=%d scan_keys=%d | drains n=%d wait_sum=%.3fms "
            "wait_max=%.3fms | host build_meta calls=%d sum=%.3fms max=%.3fms "
            "base_sum=%.3fms poll calls=%d sum=%.3fms max=%.3fms | dma "
            "store_blocks=%d store_all=%.1fMB store_max_rank=%.1fMB "
            "load_blocks=%d load_all=%.1fMB load_max_rank=%.1fMB",
            now - self.start,
            counts["store_jobs"],
            counts["store_blocks"],
            counts["store_launched"],
            counts["store_completed"],
            counts["store_failed"],
            counts["store_cancelled"],
            counts["store_drained"],
            counts["load_jobs"],
            counts["load_blocks"],
            counts["load_completed"],
            counts["load_failed"],
            evicted_keys - self.evicted_keys_base,
            evicted_sub - self.evicted_sub_base,
            counts["lookup_calls"],
            counts["lookup_deferred"],
            counts["lookup_first"],
            counts["hbm_hit_tokens"],
            counts["tier_hit_tokens"],
            self.first_delay_s * 1e3,
            counts["scan_steps"],
            scanned - self.lazy_scanned_base,
            self.scan_s * 1e3,
            self.scan_max_s * 1e3,
            refreshed - self.lazy_refreshed_base,
            lookups - self.lookups_base,
            lookup_keys - self.lookup_keys_base,
            counts["scan_lookups"],
            counts["scan_lookup_keys"],
            counts["drains"],
            self.drain_s * 1e3,
            self.drain_max_s * 1e3,
            counts["bcm_calls"],
            self.bcm_s * 1e3,
            self.bcm_max_s * 1e3,
            self.bcm_base_s * 1e3,
            counts["poll_calls"],
            self.poll_s * 1e3,
            self.poll_max_s * 1e3,
            store_dma,
            store_dma * all_bpb / 1e6,
            store_dma * max_bpb / 1e6,
            load_dma,
            load_dma * all_bpb / 1e6,
            load_dma * max_bpb / 1e6,
        )
        if self.gc_probe is not None:
            logger.info(
                "TPURaidenOffloadingConnector: tier gc probe | %s", self.gc_probe.line()
            )
        counts.clear()
        self.first_delay_s = self.scan_s = self.scan_max_s = 0.0
        self.drain_s = self.drain_max_s = 0.0
        self.bcm_s = self.bcm_max_s = self.bcm_base_s = 0.0
        self.poll_s = self.poll_max_s = 0.0
        self.evicted_keys_base, self.evicted_sub_base = evicted_keys, evicted_sub
        self.lazy_scanned_base, self.lazy_refreshed_base = scanned, refreshed
        self.lookups_base, self.lookup_keys_base = lookups, lookup_keys
        self.start = now
        self.emit_s += time.perf_counter() - t0
        self.emits += 1


# TODO(vllm-project/vllm#52735): Remove TPU_OFFLOAD_KEEP_EAGLE_TAIL and
# keep_unannotated_eagle_tail once the pinned vLLM includes
# vllm-project/vllm#52771.
def keep_unannotated_eagle_tail(
    config: SchedulerOffloadConfig,
    kv_cache_groups: Sequence[KVCacheGroupSpec],
) -> tuple[SchedulerOffloadConfig, tuple[int, ...]]:
    """Clears the drafter flag vLLM sets on unannotated offload groups.

    Returns ``(config, cleared_group_ids)``. The pinned vLLM
    (``SchedulerOffloadConfig.from_spec``) flags every KV cache group as an
    EAGLE/MTP drafter group when speculative decoding is on and no group is
    annotated as one. A tier lookup then pops the last chunk of each flagged
    group's hit as a "volatile draft tail", and drops a one-chunk hit
    entirely. GLM-5.2's MTP layer shares the target's single group, so every
    tier hit recomputes one whole chunk (4096 tokens under DCP16). vLLM main
    treats an unannotated group as a regular group (vllm-project/vllm#52771):
    drafter KV served one chunk stale can only lower speculative acceptance,
    because the target verifies every draft. On a P/D prefill leg the chunk is
    not even stale: lazy offload stores only whole blocks written by prefills,
    and a prefilled chunk's last draft input is the next prompt token.

    Annotated drafter groups keep their flag.
    """
    groups = config.kv_group_configs
    annotated = {
        idx for idx, group in enumerate(kv_cache_groups) if group.is_eagle_group
    }
    cleared = tuple(
        group.group_idx
        for group in groups
        if group.is_eagle_group and group.group_idx not in annotated
    )
    if not cleared:
        return config, ()
    new_groups = tuple(
        group._replace(is_eagle_group=False) if group.group_idx in cleared else group
        for group in groups
    )
    return config._replace(kv_group_configs=new_groups), cleared


class TPURaidenOffloadingScheduler(OffloadingConnectorScheduler):
    """Scheduler for the store-backed offload path.

    Strips per-rank transfer jobs and orchestrates the store engine directly
    via RaidenOffloadingManager.
    """

    # None unless kv_connector_extra_config sets lazy_offload.
    _lazy: _LazyOffload | None = None
    # The vLLM scheduler, once poll_and_complete_transfers has attached it:
    # from then on finished jobs complete on it instead of through the worker
    # echo. None keeps the echo.
    _scheduler: Any = None
    # Flush counters; None unless TPU_ENGINE_STEP_TIMING_LOG_INTERVAL > 0.
    _flush_timing: _FlushTiming | None = None
    # Host-tier counters; None unless TPU_OFFLOAD_TIER_COUNTERS_INTERVAL_S > 0.
    _tier_counters: _TierCounters | None = None

    def __init__(
        self,
        spec: TPURaidenStoreOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(spec, vllm_config, kv_cache_config)
        if tpu_envs.TPU_OFFLOAD_KEEP_EAGLE_TAIL:
            # Before any request: each RequestOffloadState copies self.config.
            self.config, cleared = keep_unannotated_eagle_tail(
                self.config, kv_cache_config.kv_cache_groups
            )
            logger.info(
                "TPU_OFFLOAD_KEEP_EAGLE_TAIL: offload tier hits keep their last "
                "chunk for KV cache groups %s; drafter groups left flagged: %s",
                list(cleared),
                [
                    group.group_idx
                    for group in self.config.kv_group_configs
                    if group.is_eagle_group
                ],
            )
        assert isinstance(self.manager, RaidenOffloadingManager)
        self._raiden_manager: RaidenOffloadingManager = self.manager
        self._fence_pending: dict[int, _ParkedStore] = {}
        # Failed loads polled for direct completion, left for the worker echo
        # of the next connector metadata.
        self._pending_failed_jobs: list[FinishedJob] = []
        if _as_bool(spec.extra_config.get("lazy_offload", False)):
            self._lazy = self._init_lazy_offload(spec, vllm_config, kv_cache_config)
        if tpu_envs.VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS:
            self._enable_partial_blocks()
        if tpu_envs.TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE:
            self._enable_refresh_resident()
        if tpu_envs.TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN:
            self._enable_incremental_scan()
        self._flush_timing = _FlushTiming.from_env()
        self._tier_counters = _TierCounters.from_env()
        if self._tier_counters is not None:
            logger.info(
                "TPURaidenOffloadingConnector: tier counters every %.1f s; host "
                "bytes per offloaded block by rank %s (all ranks %s)",
                self._tier_counters.interval_s,
                list(per_rank_kv_bytes_per_block()),
                all_ranks_kv_bytes_per_block(),
            )

    def _enable_refresh_resident(self) -> None:
        """Refresh the tier's copy of a block HBM is about to evict.

        The lazy scan skips a block the tier already holds, and a lookup
        refreshes only the chunks past the HBM hit, so the tier's copy of a
        prefix HBM keeps serving ages from its first store. When HBM finally
        drops the block, that stale copy is among the tier's next victims; for
        a conversation's head that strands the whole chain. With the refresh,
        the tier's LRU order follows HBM's eviction order for every block it
        holds, not only for the blocks it stores anew.
        """
        if self._lazy is None:
            logger.warning(
                "TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE has no effect without "
                "lazy_offload: only the lazy scan sees blocks leave HBM"
            )
            return
        self._lazy.refresh_resident = True
        logger.info(
            "TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE: blocks nearing HBM eviction "
            "that the tier already holds are moved to the tier's Most Recently "
            "Used end."
        )

    def _enable_incremental_scan(self) -> None:
        """Probe the tier directory only for window keys it has not answered
        for (see `_IncrementalScan`). Needs lazy offload, and a store whose
        eviction callback reports the keys the host pool loses; without one
        the full scan runs."""
        if self._lazy is None:
            logger.warning(
                "TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN has no effect without lazy_offload"
            )
            return
        if not self._raiden_manager.track_lost_keys():
            logger.warning(
                "TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN: the Raiden store has no "
                "eviction callback, so a lost key would go unseen; the lazy "
                "scan keeps probing every window block"
            )
            return
        self._lazy.incremental = _IncrementalScan()
        logger.info(
            "TPU_OFFLOAD_LAZY_INCREMENTAL_SCAN: the lazy scan probes only window "
            "blocks the tier has not answered for; held keys are re-probed at "
            "least every period = runway / 4 steps (at most %d) and on eviction",
            _INCREMENTAL_MAX_PERIOD,
        )

    def _enable_partial_blocks(self) -> None:
        """Turn on vLLM's partial-tail lookup and load for lazily stored
        partial blocks.

        vLLM enables partial tails only for hybrid recurrent models, whose
        copy-on-write hand-off supplies the partial entries. Here the lazy
        scan supplies them from whole cached HBM blocks, so the lookup and the
        load need only uniform full-attention groups, one block per chunk
        (both checked by lazy offload), and no group dropping its last hit.
        Context parallelism needs no hand-off either: a lazy entry copies the
        whole scheduler block, every rank's interleaved share of it, so a load
        restores the block as HBM held it, and the request writes its
        remaining tokens into it as into any partly filled block.
        """
        if self._lazy is None:
            raise ValueError(
                "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS needs lazy_offload: only "
                "the lazy scan stores partial blocks"
            )
        groups = self.config.kv_group_configs
        if any(group.is_eagle_group for group in groups):
            raise ValueError(
                "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS needs "
                "TPU_OFFLOAD_KEEP_EAGLE_TAIL and no annotated drafter group: a "
                "lookup that drops its last hit chunk drops the partial entry too"
            )
        block_tokens = {group.tokens_per_block for group in groups}
        if len(block_tokens) != 1:
            raise ValueError(
                "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS needs one block size "
                f"across KV cache groups, got {sorted(block_tokens)}"
            )
        self.config = self.config._replace(supports_partial_tail=True)
        self._partial_tail_block_size = block_tokens.pop()
        self._lazy.partial_blocks = True
        if self.config.tokens_per_hash % self._partial_tail_block_size == 0:
            logger.warning(
                "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS: no partial block can be "
                "stored: every %d-token hash boundary is a %d-token block end.",
                self.config.tokens_per_hash,
                self._partial_tail_block_size,
            )
            return
        logger.info(
            "VLLM_TPU_OFFLOAD_STORE_PARTIAL_BLOCKS: the tier stores partly "
            "filled HBM blocks and loads them as partial tails (%d-token hash "
            "boundaries in %d-token blocks).",
            self.config.tokens_per_hash,
            self._partial_tail_block_size,
        )

    def _init_lazy_offload(
        self,
        spec: TPURaidenStoreOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ) -> _LazyOffload:
        # A lazy store copies one HBM block under the key its cached hash
        # names, so every group must offload whole blocks, one chunk each.
        parallel_config = vllm_config.parallel_config
        cp_size = int(parallel_config.decode_context_parallel_size or 1) * int(
            parallel_config.prefill_context_parallel_size or 1
        )
        unsupported = [
            group.group_idx
            for group in self.config.kv_group_configs
            if group.sliding_window_size_in_chunks is not None
            or group.requires_cow_source
            or group.tokens_per_chunk
            != kv_cache_config.kv_cache_groups[group.group_idx].kv_cache_spec.block_size
            * cp_size
        ]
        if self.config.blocks_per_chunk != 1 or unsupported:
            raise ValueError(
                "TPURaidenOffloadingConnector: lazy_offload stores whole HBM "
                "blocks, so it needs full-attention KV cache groups offloaded "
                "one scheduler block per chunk; got blocks_per_chunk="
                f"{self.config.blocks_per_chunk} and unsupported groups "
                f"{unsupported}"
            )
        window_blocks = int(
            spec.extra_config.get("lazy_window_blocks", _DEFAULT_LAZY_WINDOW_BLOCKS)
        )
        if window_blocks <= 0:
            raise ValueError(
                "TPURaidenOffloadingConnector: lazy_window_blocks must be "
                f"positive, got {window_blocks}"
            )
        self._raiden_manager.disable_request_stores()
        chunk_tokens = {
            group.group_idx: group.tokens_per_chunk
            for group in self.config.kv_group_configs
        }
        logger.info(
            "TPURaidenOffloadingConnector: lazy offload: storing HBM blocks only "
            "as they near eviction (window %d blocks, %s tokens per block)",
            window_blocks,
            sorted(set(chunk_tokens.values())),
        )
        return _LazyOffload(window_blocks=window_blocks, chunk_tokens=chunk_tokens)

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        if self._lazy is not None:
            self._lazy.gpu_block_pool = gpu_block_pool
        # TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR > 1: the pool hands out fresh
        # blocks as runs of consecutive ids (`contiguous_alloc`), so a load into
        # them coalesces (TPU_OFFLOAD_HOST_ORDER_DMA). Under lazy offload the
        # scan looks no deeper than the lazy window, so a block is never handed
        # out before the lazy scan has seen it.
        contiguous_alloc.install(
            gpu_block_pool,
            scan_factor=tpu_envs.TPU_OFFLOAD_CONTIGUOUS_ALLOC_SCAN_FACTOR,
            max_scan=(
                self._lazy.window_blocks
                if self._lazy is not None
                else contiguous_alloc.DEFAULT_MAX_SCAN
            ),
        )

    def _touch(self, req_status: RequestOffloadState) -> None:
        """Under lazy offload, refresh only the chunks past the HBM hit.

        A lookup touches every key of the request, the prefix HBM serves
        included. A lazy tier holds what HBM dropped, so refreshing its copies
        of blocks HBM still serves would keep them at the Most Recently Used
        end, and the tier would evict the blocks HBM actually dropped first.
        A partial entry the lookup hit lies past the HBM hit, so it is
        refreshed too.
        """
        if self._lazy is None:
            super()._touch(req_status)
            return
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            served = (
                req_status.num_locally_computed_tokens // group_config.tokens_per_chunk
            )
            self.manager.touch(
                group_state.offload_keys[served:], req_status.req_context
            )
        boundary = req_status.partial_tail_boundary
        if boundary is not None:
            self.manager.touch(
                tuple(
                    self._make_boundary_key(req_status.req, group.group_idx, boundary)
                    for group in self.config.kv_group_configs
                ),
                req_status.req_context,
            )

    def _schedule_lazy_stores(self) -> set[int]:
        """Park store jobs for the cached HBM blocks the allocator takes next.

        Scans the first `window_blocks` blocks of the free queue in eviction
        order and parks one store job per whole cached block the tier does
        not hold yet, and per partly filled one when partial blocks are on.
        The block is left in place: a store job is watched through
        `_block_id_to_pending_jobs`, so when the allocator takes the block,
        `build_connector_meta` cancels the job if it has not launched and
        drains it if it has, before the block is written.
        """
        lazy = self._lazy
        assert lazy is not None
        pool = lazy.gpu_block_pool
        if pool is None:
            return set()
        keys: list[OffloadKey] = []
        block_ids: list[int] = []
        seen: set[OffloadKey] = set()
        partial_keys: set[OffloadKey] = set()
        partial_blocks = lazy.partial_blocks
        tokens_per_hash = self.config.tokens_per_hash
        chunk_tokens_by_group = lazy.chunk_tokens
        pending_by_block = self._block_id_to_pending_jobs
        failed_keys = lazy.failed_keys
        key_cache = lazy.key_cache
        if len(key_cache) > 8192:
            key_cache.clear()
        for block in islice(
            pool.free_block_queue.iter_blocks_after(None), lazy.window_blocks
        ):
            block_hash = block.block_hash
            if (
                block_hash is None
                or block.is_null
                or block.block_id in pending_by_block
            ):
                continue
            num_tokens = block.block_hash_num_tokens
            if not num_tokens:
                continue
            group_id = None
            cached = key_cache.get(block_hash)
            if cached is None:
                group_id = get_group_id(block_hash)
                chunk_tokens = chunk_tokens_by_group.get(group_id)
                key = None
                if chunk_tokens is None:
                    key_cache[block_hash] = (None, None)
                    continue
            else:
                chunk_tokens, key = cached
                if chunk_tokens is None or key is None:
                    continue
            # A partly filled block is stored only with partial blocks on and
            # when its valid tokens end at a hash boundary (the key vLLM's
            # partial-tail lookup probes); otherwise neither the lookup nor a
            # load can use it.
            is_partial = bool(num_tokens % chunk_tokens)
            if is_partial and not (
                partial_blocks and num_tokens % tokens_per_hash == 0
            ):
                continue
            if key is None:
                # Only the uncached branch leaves key None, and it sets group_id.
                assert group_id is not None
                key = make_offload_key(get_block_hash(block_hash), group_id)
                key_cache[block_hash] = (chunk_tokens, key)
            if key in failed_keys or key in seen:
                continue
            seen.add(key)
            keys.append(key)
            block_ids.append(block.block_id)
            if is_partial:
                partial_keys.add(key)
        lazy.scanned += len(keys)
        incremental = lazy.incremental
        if incremental is not None:
            incremental.forget(self._raiden_manager.take_lost_keys())
        if not keys:
            lazy.refreshed = {}
            if incremental is not None:
                incremental.probed_at.clear()
            return set()
        if incremental is None:
            store_output = self._raiden_manager.prepare_evicting_store(keys)
        else:
            incremental.set_period(
                min(lazy.window_blocks, pool.free_block_queue.num_free_blocks)
            )
            probe_keys = incremental.select(keys)
            host_resident: set[OffloadKey] = set()
            store_output = self._raiden_manager.prepare_evicting_store(
                probe_keys, host_resident
            )
            incremental.update(probe_keys, host_resident)
        if lazy.refresh_resident:
            self._refresh_resident_keys(keys, block_ids, store_output)
        if store_output is None or not store_output.keys_to_store:
            return set()
        accepted = set(store_output.keys_to_store)
        job_ids: set[int] = set()
        for key, block_id in zip(keys, block_ids):
            if key not in accepted:
                continue
            if key in partial_keys:
                lazy.stats["partial"] += 1
            job_id = self._generate_job_id()
            self._jobs[job_id] = TransferJobStatus(
                req_id=_LAZY_JOB_OWNER,
                pending_count=self.config.num_workers,
                keys={key},
                is_store=True,
                fenced_block_ids=[block_id],
            )
            self._block_id_to_pending_jobs.setdefault(block_id, set()).add(job_id)
            self._fence_pending[job_id] = _ParkedStore(
                keys=[key], device_block_ids=[block_id]
            )
            lazy.jobs.add(job_id)
            job_ids.add(job_id)
        lazy.stats["stored"] += len(job_ids)
        return job_ids

    def _refresh_resident_keys(
        self,
        keys: list[OffloadKey],
        block_ids: list[int],
        store_output: PrepareStoreOutput | None,
    ) -> None:
        """Move the tier's copies of scanned blocks it already holds to its
        Most Recently Used end (TPU_OFFLOAD_REFRESH_RESIDENT_ON_STORE).

        `prepare_evicting_store` skips a key the tier holds or is saving; the
        keys it skips are refreshed here, in scan order, which is eviction
        order, so the block HBM drops last ends up most recent in the tier. A
        block that sat in the window at the previous scan under the same key
        was refreshed then; it is not refreshed again on every step.
        """
        lazy = self._lazy
        assert lazy is not None
        accepted = set(store_output.keys_to_store) if store_output else set()
        previous = lazy.refreshed
        lazy.refreshed = dict(zip(block_ids, keys))
        candidates = [
            key
            for key, block_id in zip(keys, block_ids)
            if key not in accepted and previous.get(block_id) != key
        ]
        if candidates:
            lazy.stats["refreshed"] += self._raiden_manager.refresh_resident(candidates)

    def _complete_lazy_jobs(
        self, connector_output: KVConnectorOutput, meta: OffloadingWorkerMetadata
    ) -> KVConnectorOutput:
        """Retire echoed lazy store jobs, and hand the rest to the base class,
        which looks every job's request up and would find none for these."""
        lazy = self._lazy
        assert lazy is not None
        others: dict[int, int] = {}
        for job_id, count in meta.completed_jobs.items():
            if job_id not in lazy.jobs:
                others[job_id] = count
                continue
            job = self._jobs.get(job_id)
            if job is None:
                lazy.jobs.discard(job_id)
                continue
            job.pending_count -= count
            assert job.pending_count >= 0, (job_id, job.pending_count)
            if job.pending_count:
                continue
            self._remove_pending_job(job_id, job.fenced_block_ids)
            del self._jobs[job_id]
            lazy.jobs.discard(job_id)
        if len(others) == len(meta.completed_jobs):
            return connector_output
        return replace(
            connector_output,
            kv_connector_worker_meta=replace(meta, completed_jobs=others),
        )

    def _maybe_log_lazy_stats(self) -> None:
        lazy = self._lazy
        assert lazy is not None
        now = time.monotonic()
        incremental = lazy.incremental
        changed = lazy.stats != lazy.logged_stats
        if (
            not (changed or (incremental is not None and incremental.steps))
            or now - lazy.last_log < _LAZY_STATS_INTERVAL_S
        ):
            return
        lazy.last_log = now
        if changed:
            lazy.logged_stats = Counter(lazy.stats)
            logger.info(
                "TPURaidenOffloadingConnector: lazy offload totals: stored=%d "
                "partial=%d cancelled=%d drained=%d failed=%d in_flight=%d "
                "refreshed=%d",
                lazy.stats["stored"],
                lazy.stats["partial"],
                lazy.stats["cancelled"],
                lazy.stats["drained"],
                lazy.stats["failed"],
                len(lazy.jobs),
                lazy.stats["refreshed"],
            )
        if incremental is not None and incremental.steps:
            logger.info(
                "TPURaidenOffloadingConnector: lazy incremental scan: period=%d "
                "steps = floor(runway %.1f / 4), runway = window %d / blocks "
                "allocated per step %.1f | steps=%d probes=%d skipped=%d "
                "reprobes=%d (%.1f per step, max %d) lost=%d cached=%d",
                incremental.period,
                incremental.runway,
                incremental.window_len,
                incremental.alloc_per_step or 0.0,
                incremental.steps,
                incremental.probes,
                incremental.skipped,
                incremental.reprobes,
                incremental.reprobes / incremental.steps,
                incremental.reprobe_max,
                incremental.lost,
                len(incremental.probed_at),
            )
            incremental.steps = incremental.probes = incremental.skipped = 0
            incremental.reprobes = incremental.reprobe_max = incremental.lost = 0

    def _note_lazy_store_failure(self, finished_job: FinishedJob) -> None:
        """Count a failed lazy store and keep its keys out of the next scans.
        Called before the job completes, while its keys are still known."""
        lazy = self._lazy
        if (
            lazy is None
            or finished_job.op != AdmissionOp.STORE
            or finished_job.success
            or finished_job.job_id not in lazy.jobs
        ):
            return
        lazy.stats["failed"] += 1
        job = self._jobs.get(finished_job.job_id)
        if job is not None:
            if len(lazy.failed_keys) > 4096:
                lazy.failed_keys.clear()
            lazy.failed_keys.update(job.keys)

    def _complete_jobs_directly(
        self,
        scheduler: Any,
        finished_jobs: Iterable[FinishedJob],
        extra_store_job_ids: Iterable[int] = (),
    ) -> int:
        """Complete finished Raiden jobs on the scheduler, without the worker
        echo: each job as if every worker had reported it, and each request
        whose loads have all finished as done receiving. A failed load is kept
        for the next connector metadata, whose echo reports its destination
        blocks as load errors. Returns the number of requests released."""
        completed_jobs: dict[int, int] = {}
        load_req_ids: list[str] = []
        num_workers = self.config.num_workers
        for job_id in extra_store_job_ids:
            if job_id in self._jobs:
                completed_jobs[job_id] = num_workers
        for finished_job in finished_jobs:
            if finished_job.op == AdmissionOp.LOAD and not finished_job.success:
                self._pending_failed_jobs.append(finished_job)
                continue
            self._note_lazy_store_failure(finished_job)
            if finished_job.job_id in self._jobs:
                completed_jobs[finished_job.job_id] = num_workers
            if finished_job.op == AdmissionOp.LOAD and finished_job.req_id is not None:
                load_req_ids.append(finished_job.req_id)

        finished_recving: set[str] = set()
        for req_id in load_req_ids:
            if req_id not in scheduler.requests:
                continue
            req_status = self._req_status.get(req_id)
            has_other_loads = req_status is not None and any(
                job_id not in completed_jobs
                and job_id in self._jobs
                and not self._jobs[job_id].is_store
                for job_id in req_status.transfer_jobs
            )
            if not has_other_loads:
                finished_recving.add(req_id)

        if completed_jobs or finished_recving:
            self.update_connector_output(
                KVConnectorOutput(
                    finished_recving=finished_recving,
                    kv_connector_worker_meta=RaidenOffloadingWorkerMetadata(
                        # pyrefly: ignore[unexpected-keyword]
                        completed_jobs=completed_jobs,
                        fenced_jobs={},
                    ),
                )
            )
            if finished_recving:
                scheduler._update_from_kv_xfer_finished(
                    KVConnectorOutput(finished_recving=finished_recving)
                )
        return len(finished_recving)

    def poll_and_complete_transfers(self, scheduler: Any) -> int:
        """Poll Raiden for finished jobs at the start of ``schedule()`` and
        complete them on ``scheduler``, so a request whose load has landed is
        scheduled in this step instead of after the worker echo. Attaches
        ``scheduler``: build_connector_meta then completes the jobs it polls
        the same way. Returns the number of requests released."""
        tier = self._tier_counters
        if tier is None:
            return self._poll_and_complete(scheduler)
        t0 = time.perf_counter()
        try:
            return self._poll_and_complete(scheduler)
        finally:
            tier.note_poll(time.perf_counter() - t0)

    def _poll_and_complete(self, scheduler: Any) -> int:
        self._scheduler = scheduler
        finished_jobs = self._raiden_manager.poll_finished_jobs()
        if not finished_jobs:
            return 0
        if self._tier_counters is not None:
            self._tier_counters.note_finished(finished_jobs)
        return self._complete_jobs_directly(scheduler, finished_jobs)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        result = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if self._tier_counters is not None:
            self._tier_counters.note_lookup(request, num_computed_tokens, result[0])
        return result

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
        (`TPU_OFFLOAD_HOST_ORDER_DMA`; a no-op without host blocks).

        A load moves fastest into device blocks that ascend with the host
        blocks it reads (`raiden_store._dma_order`). The blocks the scheduler
        just allocated for the load hold nothing yet, so which key lands in
        which of them is free: sort them, and hand the lowest one to the key
        with the lowest host block. The request's block list is permuted in
        place, so its block table and later prefix caching follow: `blocks`
        must wrap the KV cache manager's own lists, as the scheduler's
        `get_blocks()` does on the load path. Only a layout with one offloaded
        KV cache group is aligned; with more the blocks keep allocation order.
        """
        req_status = self._req_status.get(request.request_id)
        if req_status is None or len(req_status.transfer_jobs) != 1:
            return
        job = self._current_batch_load_jobs.get(next(iter(req_status.transfer_jobs)))
        if job is None:
            return
        src_spec, dst_spec = job.src_spec, job.dst_spec
        if not isinstance(src_spec, RaidenLoadStoreSpec):
            return
        host_ids = src_spec.host_block_ids
        if not src_spec.pinned or not host_ids:
            return
        if len(self.config.kv_group_configs) != 1:
            logger.info_once(
                "TPURaidenOffloadingConnector: TPU_OFFLOAD_HOST_ORDER_DMA keeps "
                "load blocks in allocation order with %d offloaded KV cache "
                "groups (it aligns them only with one group)",
                len(self.config.kv_group_configs),
            )
            return
        # pyrefly: ignore[missing-attribute]
        num_blocks = len(dst_spec.block_ids)
        if num_blocks < 2 or len(src_spec.keys) != num_blocks:
            return
        if len(host_ids) % num_blocks or min(host_ids) < 0:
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

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        tier = self._tier_counters
        t_call = time.perf_counter() if tier is not None else 0.0
        if tier is not None and tier.gc_probe is not None:
            tier.gc_probe.begin_call()
        scan_s = 0.0
        if self._lazy is not None and self._lazy.incremental is not None:
            # vLLM clears this set inside build_connector_meta.
            self._lazy.incremental.note_allocations(
                len(self._current_batch_allocated_block_ids)
            )
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        base_s = time.perf_counter() - t_call if tier is not None else 0.0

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
            if tier is not None:
                tier.counts["store_jobs"] += 1
                tier.counts["store_blocks"] += len(device_block_ids)

        # Handle jobs_to_flush (source blocks are about to be recycled):
        # - Cancel fence-pending stores before they start.
        # - Synchronously drain launched stores so DMA finishes before blocks
        #   are overwritten.
        finished_store_ids: list[int] = []
        finished_loads: dict[int, str] = {}
        failed_load_block_ids: list[int] = []
        flush_ids = meta.jobs_to_flush or set()
        launched_flush_ids: set[int] = set()
        lazy = self._lazy
        for job_id in flush_ids:
            parked = self._fence_pending.pop(job_id, None)
            if parked is not None:
                manager.on_store_job_cancelled(parked.keys)
                finished_store_ids.append(job_id)
                # Avoid useless TPU sync if created and cancelled in the same step.
                new_fence_ids.discard(job_id)
                if lazy is not None and job_id in lazy.jobs:
                    lazy.stats["cancelled"] += 1
                if tier is not None:
                    tier.counts["store_cancelled"] += 1
                logger.debug(
                    "TPURaidenOffloadingConnector: cancelled fence-pending "
                    "store job %d (source blocks reused)",
                    job_id,
                )
            elif manager.is_job_launched(job_id):
                launched_flush_ids.add(job_id)
                if lazy is not None and job_id in lazy.jobs:
                    lazy.stats["drained"] += 1
        if tier is not None:
            tier.counts["store_drained"] += len(launched_flush_ids)
        timing = self._flush_timing
        drain_wait_s: float | None = None
        if launched_flush_ids and (timing is not None or tier is not None):
            t0 = time.perf_counter()
            drained = manager.drain_jobs(launched_flush_ids)
            drain_wait_s = time.perf_counter() - t0
            if tier is not None:
                tier.note_drain(drain_wait_s)
        else:
            drained = (
                manager.drain_jobs(launched_flush_ids) if launched_flush_ids else []
            )
        # Submit load jobs only after the flush above: a destination block may be
        # one of the reused source blocks, and its store's device-to-host copy
        # must finish (or be cancelled) before a load writes into it, or the
        # store could commit a mix of old and loaded bytes under its key.
        for job_id, job in meta.load_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, RaidenLoadStoreSpec)
            assert isinstance(dst_spec, GPULoadStoreSpec)
            device_block_ids = dst_spec.block_ids.tolist()
            assert len(device_block_ids) == len(src_spec.keys), (
                len(device_block_ids),
                len(src_spec.keys),
            )
            manager.submit_load_job(
                job_id,
                src_spec.keys,
                device_block_ids,
                job.req_id,
                pinned=src_spec.pinned,
                host_block_ids=src_spec.host_block_ids,
            )
            if tier is not None:
                tier.counts["load_jobs"] += 1
                tier.counts["load_blocks"] += len(device_block_ids)
        if timing is not None:
            # finished_store_ids holds only the stores cancelled above so far.
            timing.note(
                flushed=bool(finished_store_ids or launched_flush_ids),
                drain_wait_s=drain_wait_s,
                loaded=bool(meta.load_jobs),
            )

        finished_jobs = list(drained) + manager.poll_finished_jobs()
        if tier is not None:
            tier.note_finished(finished_jobs)

        if self._scheduler is not None:
            # Complete on the scheduler; only failed loads ride the echo.
            self._complete_jobs_directly(
                self._scheduler, finished_jobs, extra_store_job_ids=finished_store_ids
            )
            finished_store_ids = []
            for failed_job in self._pending_failed_jobs:
                assert failed_job.req_id is not None
                finished_loads[failed_job.job_id] = failed_job.req_id
                failed_load_block_ids.extend(failed_job.failed_device_block_ids)
            self._pending_failed_jobs.clear()
        else:
            # Collect completed/drained jobs for the worker echo channel.
            for finished_job in finished_jobs:
                if finished_job.op == AdmissionOp.STORE:
                    finished_store_ids.append(finished_job.job_id)
                    self._note_lazy_store_failure(finished_job)
                else:
                    assert finished_job.req_id is not None
                    finished_loads[finished_job.job_id] = finished_job.req_id
                    failed_load_block_ids.extend(finished_job.failed_device_block_ids)

        if lazy is not None:
            # After the flush above: every block this step allocated has left
            # the free queue, so the scan sees only blocks still free.
            if tier is not None:
                lookups0 = manager.store_lookups
                lookup_keys0 = manager.store_lookup_keys
                t_scan = time.perf_counter()
                lazy_ids = self._schedule_lazy_stores()
                scan_s = time.perf_counter() - t_scan
                tier.note_scan(scan_s)
                tier.counts["scan_lookups"] += manager.store_lookups - lookups0
                tier.counts["scan_lookup_keys"] += (
                    manager.store_lookup_keys - lookup_keys0
                )
                tier.counts["store_jobs"] += len(lazy_ids)
                tier.counts["store_blocks"] += len(lazy_ids)
            else:
                lazy_ids = self._schedule_lazy_stores()
            new_fence_ids.update(lazy_ids)
            self._maybe_log_lazy_stats()
        if tier is not None:
            tier.note_build_meta(time.perf_counter() - t_call, base_s, scan_s)
            tier.maybe_emit(manager, lazy)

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
        )

    def update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, RaidenOffloadingWorkerMetadata) and meta.fenced_jobs:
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
                    if self._tier_counters is not None:
                        self._tier_counters.counts["store_launched"] += 1
                        self._tier_counters.counts["store_launched_blocks"] += len(
                            parked.device_block_ids
                        )
        if (
            self._lazy is not None
            and isinstance(meta, OffloadingWorkerMetadata)
            and meta.completed_jobs
        ):
            connector_output = self._complete_lazy_jobs(connector_output, meta)
        super().update_connector_output(connector_output)


class TPURaidenOffloadingConnector(OffloadingConnector):
    """Top-level facade connector for the store-backed (V2) raiden KV offload path."""

    # Workers need a step without tokens only for what its metadata carries:
    # loads and stores run on Raiden's threads and their completions reach
    # the workers in the metadata, and every step a worker runs polls its
    # pending store fences. A pipeline engine may drop such a step when all
    # its metadata fields are empty (core/pp_early_load_completion.py).
    pp_empty_steps_droppable = True

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        """No layout preference, unlike the `OffloadingConnector` this extends.

        Upstream hardcodes "HND" for NIXL on CUDA. On TPU "HND" names
        SEQ_ALONG_LANE, so inheriting it would select a layout nobody asked
        for; these pages are opaque bytes to this connector.
        """
        return None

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
            # Registered KV pool byte views whose deferred writes are dispatched before
            # recording fence events.
            self._pool_sync_tensors: list[torch.Tensor] = []
            # In-flight fence events awaiting device retirement before acknowledging
            # store jobs, recorded as pairs of (fence_job_ids, event).
            self._pending_fences: list[tuple[set[int], torch.Event]] = []

    # -- scheduler-side hooks ----------------------------------------------
    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        # Lazy offload scans the pool's free queue for blocks near eviction.
        if self.connector_scheduler is not None:
            self.connector_scheduler.bind_gpu_block_pool(gpu_block_pool)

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

    def poll_and_complete_transfers(self, scheduler: Any) -> int:
        """See TPURaidenOffloadingScheduler.poll_and_complete_transfers."""
        if self.connector_scheduler is None:
            return 0
        return self.connector_scheduler.poll_and_complete_transfers(scheduler)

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
        for layer_kv_cache in kv_caches.values():
            state_tensors = (
                [layer_kv_cache]
                if isinstance(layer_kv_cache, torch.Tensor)
                else layer_kv_cache
            )
            for tensor in state_tensors:
                storage = tensor.untyped_storage()
                pool_storages.setdefault(storage.data_ptr(), (storage, tensor.device))

        pool_tensors: list[CanonicalKVCacheTensor] = []
        for storage, device in pool_storages.values():
            storage_bytes = storage.nbytes()
            assert storage_bytes % num_blocks == 0, (
                "KV pool storage must hold whole scheduler blocks: "
                f"storage_bytes={storage_bytes}, num_blocks={num_blocks}"
            )
            page_size_bytes = storage_bytes // num_blocks
            int8_view = (
                torch.empty(0, dtype=torch.int8, device=device)
                .set_(storage)
                .view(num_blocks, page_size_bytes)
            )
            pool_tensors.append(
                CanonicalKVCacheTensor(
                    tensor=int8_view, page_size_bytes=page_size_bytes
                )
            )

        # Retain pool tensor references to dispatch their writes during save fences.
        self._pool_sync_tensors = [pool_tensor.tensor for pool_tensor in pool_tensors]

        group_data_refs = [
            [
                CanonicalKVCacheRef(
                    tensor_idx=idx, page_size_bytes=pool_tensor.page_size_bytes
                )
                for idx, pool_tensor in enumerate(pool_tensors)
            ]
            for _ in self.connector_worker.kv_cache_config.kv_cache_groups
        ]

        self.connector_worker._init_worker(
            CanonicalKVCaches(tensors=pool_tensors, group_data_refs=group_data_refs)
        )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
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

        finished_recving: set[str] = set()
        for job_id in meta.finished_store_job_ids:
            self._completed_jobs[job_id] = 1
        for job_id, req_id in meta.finished_load_jobs.items():
            self._completed_jobs[job_id] = 1
            finished_recving.add(req_id)
        self._load_error_block_ids.update(meta.failed_load_device_block_ids)

        return set(), finished_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        block_ids = self._load_error_block_ids
        self._load_error_block_ids = set()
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
        if not (self._fenced_jobs or self._completed_jobs):
            return None
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            fenced_jobs=self._fenced_jobs,
        )
        self._completed_jobs = {}
        self._fenced_jobs = {}
        return meta
