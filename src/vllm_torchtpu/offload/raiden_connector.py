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

import dataclasses
import os
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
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
    make_offload_key,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import contiguous_alloc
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
    padded_row_bytes,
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


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)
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
            unpacked_jobs=merged_unpacked,
        )


@dataclass
class _ParkedStore:
    """A store job parked until every worker rank acknowledges the device fence."""

    keys: list[OffloadKey]
    device_block_ids: list[int]
    acks: int = 0


@dataclass(frozen=True)
class WriteBackPolicy:
    """``kv_connector_extra_config["store_policy"]`` in write-back mode.

    The default policy writes every computed chunk through to the host, so
    the host tier mostly mirrors HBM. Write-back stores a finished request's
    chunks only when they near eviction: once one of their blocks is within
    ``window_blocks`` of the head of the free queue (the next blocks to be
    reused), at most ``max_requests_per_step`` requests per step.

    ``granularity="block"`` stores per chunk instead of per request: each
    step stores only the held chunks whose blocks are within
    ``window_blocks`` of the head (all of them; ``max_requests_per_step`` is
    unused), and a held block that leaves the free queue (prefix hit or
    reallocation) stops being tracked for its old holder without dropping
    the holder's other chunks. A whole-request flush writes the request's
    entire chain, mostly still resident in HBM, and pushes useful chains out
    of the host LRU; per-chunk stores keep the host close to a victim cache
    of HBM. Pair with ``lru_refresh: 1`` (refresh a resident key
    when it is offered again, not every chain on request finish).
    """

    window_blocks: int = 1024
    max_requests_per_step: int = 8
    granularity: str = "request"
    # Per-block only: a held chunk whose block is reallocated before the
    # window stored it is stored in that same step, without the device fence
    # (its contents were written steps ago), and drained before the step's
    # forward can overwrite it. Turns the host into a victim cache of HBM.
    late_store: bool = False
    # Per-block only: hold every keyed chunk a finished request references,
    # not just those from `next_stored_chunk_idx`. vLLM's CHUNK_LEVEL policy
    # moves that index past all cached chunks whenever the request loaded
    # anything from the host, so the chunks it hit in HBM (whose previous
    # holder let go of them at the hit) had no holder left and were never
    # stored before HBM evicted them. Resident chunks are only refreshed when
    # offered (prepare_store dedup), which is the victim-cache behaviour.
    hold_all_chunks: bool = False

    @classmethod
    def from_extra_config(cls, extra_config: Mapping) -> WriteBackPolicy | None:
        """``None`` for the default write-through policy."""
        policy = extra_config.get("store_policy")
        if policy is None or policy == "write_through":
            return None
        if policy == "write_back":
            policy = {"mode": "write_back"}
        if not isinstance(policy, Mapping) or policy.get("mode") != "write_back":
            raise ValueError(
                f"store_policy must be 'write_through', 'write_back' or "
                f"{{'mode': 'write_back', ...}}, got {policy!r}"
            )
        options = {k: v for k, v in policy.items() if k != "mode"}
        unknown = set(options) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown store_policy options: {sorted(unknown)}")
        written = cls(**options)
        if written.window_blocks <= 0 or written.max_requests_per_step <= 0:
            raise ValueError(f"store_policy options must be positive: {policy!r}")
        if written.granularity not in ("request", "block"):
            raise ValueError(
                f"store_policy granularity must be 'request' or 'block': {policy!r}"
            )
        if written.hold_all_chunks and written.granularity != "block":
            raise ValueError(
                f"store_policy hold_all_chunks needs granularity 'block': {policy!r}"
            )
        if written.late_store and written.granularity != "block":
            raise ValueError(
                f"store_policy late_store needs granularity 'block': {policy!r}"
            )
        return written

    @property
    def per_block(self) -> bool:
        return self.granularity == "block"


def _allocated_block_ids(scheduler_output: SchedulerOutput) -> set[int]:
    """Blocks this step allocates, by the rule of `_update_req_states`
    (which computes the same set inside the base build_connector_meta)."""
    allocated: set[int] = set()
    for _, new_block_id_groups, _ in yield_req_data(scheduler_output):
        for group in new_block_id_groups or ():
            allocated.update(bid for bid in group if bid != 0)
    for copy in scheduler_output.kv_cache_block_copies or ():
        allocated.add(copy.dst_block_id)
    return allocated


class TPURaidenOffloadingScheduler(OffloadingConnectorScheduler):
    """Scheduler for the store-backed offload path.

    Strips per-rank transfer jobs and orchestrates the store engine directly
    via RaidenOffloadingManager.
    """

    # Unstaged unless the connector config asks for staging, write-through
    # unless it asks for write-back (class defaults also cover instances built
    # without __init__).
    _staged: StagedTransferScheduler | None = None
    _write_back: WriteBackPolicy | None = None
    _host_store: HostStoreTuning = HostStoreTuning()
    # `HostStoreTuning.lru_refresh` == 2: refresh a finished request's chain.
    _lru_refresh_on_finish = False
    # `HostStoreTuning.staged_rescue` with staging rows: per-part flushes.
    _staged_rescue = False
    _block_pool = None
    # late_store only: blocks the pool hands out between two connector metas.
    _fresh_block_ids: set[int] | None = None
    # Per-block write-back, from `_write_back_output_blocks` to
    # `_wb_build_partial` / `build_connector_meta` of the same step.
    _wb_allowed: Mapping[str, set] = MappingProxyType({})
    _wb_urgent: frozenset[str] | set[str] = frozenset()
    _wb_to_release: frozenset[str] | set[str] = frozenset()
    _wb_last_log: float | None = None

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
        assert isinstance(self.manager, RaidenOffloadingManager)
        self._raiden_manager: RaidenOffloadingManager = self.manager
        self._fence_pending: dict[int, _ParkedStore] = {}
        self._write_back = WriteBackPolicy.from_extra_config(spec.extra_config or {})
        self._host_store = HostStoreTuning.from_extra_config(spec.extra_config or {})
        self._lru_refresh_on_finish = self._host_store.lru_refresh >= 2
        if self._host_store.lru_refresh:
            logger.info(
                "TPURaidenOffloadingConnector: lru_refresh=%d (refresh resident "
                "keys on store: %s, on request finish: %s)",
                self._host_store.lru_refresh,
                self._host_store.lru_refresh >= 1,
                self._lru_refresh_on_finish,
            )
        # Write-back state: finished requests whose chunks are not stored yet
        # (their finish is deferred), the blocks each one would store, and
        # each such block's owners (shared prefix blocks have several).
        self._wb_blocks: OrderedDict[str, set[int]] = OrderedDict()
        self._wb_owners: dict[int, set[str]] = {}
        self.wb_counters: Counter[str] = Counter()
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

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        """The scheduler's block pool (vLLM binds it on every connector):
        its free queue tells write-back which finished requests near
        eviction. With ``late_store`` the pool's fresh blocks are watched, so
        a held chunk reallocated before the window reached it is stored in
        that step (``flush_real_reuse`` and ``staged_rescue`` watch them
        too). With
        ``contiguous_alloc_scan_factor`` > 1 its fresh blocks come out as
        consecutive runs (`contiguous_alloc`)."""
        self._block_pool = gpu_block_pool
        # No deeper than the write-back window looks for requests to flush, so
        # a held request's blocks are reused no earlier than write-back can see
        # them coming (one it has not flushed yet is dropped, as before).
        contiguous_alloc.install(
            gpu_block_pool,
            scan_factor=self._host_store.contiguous_alloc_scan_factor,
            max_scan=(
                self._write_back.window_blocks
                if self._write_back
                else WriteBackPolicy.window_blocks
            ),
        )
        late_store = self._write_back is not None and self._write_back.late_store
        if not (late_store or self._host_store.flush_real_reuse or self._staged_rescue):
            return
        fresh: set[int] = set()
        pool_get_new_blocks = gpu_block_pool.get_new_blocks

        def get_new_blocks(num_blocks: int) -> list:
            blocks = pool_get_new_blocks(num_blocks)
            fresh.update(b.block_id for b in blocks)
            return blocks

        gpu_block_pool.get_new_blocks = get_new_blocks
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

    def _wb_unregister(self, req_id: str) -> None:
        for bid in self._wb_blocks.pop(req_id, ()):
            owners = self._wb_owners.get(bid)
            if owners is not None:
                owners.discard(req_id)
                if not owners:
                    del self._wb_owners[bid]

    def _wb_drop(self, req_id: str) -> None:
        """Finish a held request without storing it (a block was reused)."""
        self._wb_unregister(req_id)
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        self.wb_counters["dropped_requests"] += 1
        req_status.finished_signaled = True
        self.manager.on_request_finished(req_status.req_context)
        if not req_status.transfer_jobs:
            del self._req_status[req_id]

    def _wb_register(self, req_id: str) -> bool:
        """Hold a finished request for write-back; False if it has nothing
        left to store."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return False
        blocks_per_chunk = self.config.blocks_per_chunk
        policy = self._write_back
        hold_all = policy is not None and policy.per_block and policy.hold_all_chunks
        blocks: set[int] = set()
        for group_state in req_status.group_states:
            # Only blocks of keyed (full) chunks can be stored; the partial
            # tail block has no hash, so the pool reuses it first.
            start = (
                0 if hold_all else group_state.next_stored_chunk_idx * blocks_per_chunk
            )
            end = len(group_state.offload_keys) * blocks_per_chunk
            blocks.update(b for b in group_state.block_ids[start:end] if b != 0)
        if not blocks:
            return False
        self._wb_blocks[req_id] = blocks
        for bid in blocks:
            self._wb_owners.setdefault(bid, set()).add(req_id)
        return True

    def _wb_near_eviction(self) -> list[str]:
        """Held requests with a block among the next ``window_blocks`` the
        free queue hands out, oldest first, at most ``max_requests_per_step``.
        Without a block pool, every held request (store at finish)."""
        policy = self._write_back
        assert policy is not None
        if self._block_pool is None:
            return list(self._wb_blocks)
        queue = self._block_pool.free_block_queue
        picked: dict[str, None] = {}
        block = queue.fake_free_list_head.next_free_block
        for _ in range(policy.window_blocks):
            if block is None or block is queue.fake_free_list_tail:
                break
            for req_id in self._wb_owners.get(block.block_id, ()):
                picked.setdefault(req_id)
            if len(picked) >= policy.max_requests_per_step:
                break
            block = block.next_free_block
        return list(picked)[: policy.max_requests_per_step]

    def _maybe_log_write_back(self, interval_s: float = 30.0) -> None:
        """One log line per interval. Not on the KV Transfer stats line: the
        Prometheus logger asserts every stats key is registered, and with
        no ``spec_name`` in the connector config its spec lookup resolves to
        the CPU spec, so names added by this spec would not be registered.
        ``allocated_blocks / steps`` (blocks handed out per step, i.e. the
        eviction rate at steady state) is what ``window_blocks`` should
        cover for a few steps."""
        now = time.monotonic()
        last = self._wb_last_log
        if last is None:
            self._wb_last_log = now
            return
        if now - last < interval_s:
            return
        c = self.wb_counters
        logger.info(
            "KV write-back: %d steps, %.1f blocks allocated/step, %d requests "
            "stored, %d dropped (blocks reused before the flush), %d held "
            "(%d blocks; free and still cached: holding defers only the "
            "connector's finish, never the blocks)",
            c["steps"],
            c["allocated_blocks"] / max(c["steps"], 1),
            c["flushed_requests"],
            c["dropped_requests"],
            c["held_requests"],
            len(self._wb_owners),
        )
        if self._write_back is not None and self._write_back.per_block:
            logger.info(
                "KV write-back per block: %d chunks stored, %d held blocks left "
                "the free queue (hit or reuse), %d holders released, %d late "
                "stores",
                c["stored_chunks"],
                c["blocks_left_queue"],
                c["released_requests"],
                c["late_store_requests"],
            )
        held = c["held_requests"]
        c.clear()
        c["held_requests"] = held
        self._wb_last_log = now

    def _write_back_output(self, scheduler_output: SchedulerOutput) -> SchedulerOutput:
        """The scheduler output the base sees in write-back mode: no running
        request stores (no write-through), newly finished requests are held
        (their finish deferred), and held requests near eviction finish now,
        so the base stores them through its normal finish path."""
        allocated = _allocated_block_ids(scheduler_output)
        self.wb_counters["steps"] += 1
        self.wb_counters["allocated_blocks"] += len(allocated)
        finished = set(scheduler_output.finished_req_ids or ())
        passed = {r for r in finished if not self._wb_register(r)}
        # After registering: a request that finished last step may already
        # have a block reused by this step's allocation.
        reused = allocated & self._wb_owners.keys()
        for req_id in {r for bid in reused for r in self._wb_owners.get(bid, ())}:
            self._wb_drop(req_id)
        flush = self._wb_near_eviction()
        for req_id in flush:
            self._wb_unregister(req_id)
            self._touch_on_flush(req_id)
        self.wb_counters["flushed_requests"] += len(flush)
        self.wb_counters["held_requests"] = len(self._wb_blocks)
        self._maybe_log_write_back()
        return dataclasses.replace(
            scheduler_output,
            finished_req_ids=passed | set(flush),
            num_scheduled_tokens={},
        )

    def _wb_release(self, req_id: str) -> None:
        """Per-block write-back: finish a held request with nothing left to
        store, without the base finish path (which would store every chunk
        past ``next_stored_chunk_idx``, reallocated blocks included)."""
        self._wb_unregister(req_id)
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        self.wb_counters["released_requests"] += 1
        req_status.finished_signaled = True
        self.manager.on_request_finished(req_status.req_context)
        if not req_status.transfer_jobs:
            del self._req_status[req_id]

    def _wb_forget_blocks(self, bids) -> set[str]:
        """Stop tracking `bids` for their holders; the holders left empty."""
        emptied: set[str] = set()
        for bid in bids:
            for req_id in self._wb_owners.pop(bid, ()):
                blocks = self._wb_blocks.get(req_id)
                if blocks is None:
                    continue
                blocks.discard(bid)
                if not blocks:
                    emptied.add(req_id)
        return emptied

    def _wb_window_blocks(self) -> dict[str, set[int]]:
        """Held blocks among the next ``window_blocks`` the free queue hands
        out, by holder."""
        policy = self._write_back
        assert policy is not None and self._block_pool is not None
        queue = self._block_pool.free_block_queue
        picked: dict[str, set[int]] = {}
        block = queue.fake_free_list_head.next_free_block
        for _ in range(policy.window_blocks):
            if block is None or block is queue.fake_free_list_tail:
                break
            for req_id in self._wb_owners.get(block.block_id, ()):
                picked.setdefault(req_id, set()).add(block.block_id)
            block = block.next_free_block
        return picked

    def _write_back_output_blocks(
        self, scheduler_output: SchedulerOutput
    ) -> SchedulerOutput:
        """Per-block write-back (``granularity="block"``): the scheduler
        output the base sees stores, for each holder with blocks near the
        free-queue head, only the chunks of those blocks (`build_connector_meta`
        limits `prepare_store` to them), and keeps the holder for the rest."""
        allocated = _allocated_block_ids(scheduler_output)
        c = self.wb_counters
        c["steps"] += 1
        c["allocated_blocks"] += len(allocated)
        finished = set(scheduler_output.finished_req_ids or ())
        passed = {r for r in finished if not self._wb_register(r)}
        # A held block handed out again lost its contents (reallocation) or is
        # now held by a running request that registers it at its own finish
        # (prefix hit): either way its old holder no longer stores it.
        reused = allocated & self._wb_owners.keys()
        c["blocks_left_queue"] += len(reused)
        bpc = self.config.blocks_per_chunk
        picked = self._wb_window_blocks() if self._block_pool is not None else {}
        urgent: set[str] = set()
        fresh = self._fresh_block_ids
        policy = self._write_back
        if policy is not None and policy.late_store and fresh:
            # Reallocated this step before the window reached them: store now.
            # Holders registered this step are skipped (their last forward may
            # not have been fenced yet).
            new_holders = finished - passed
            for bid in reused & fresh:
                for req_id in self._wb_owners.get(bid, ()):
                    if req_id in new_holders:
                        continue
                    picked.setdefault(req_id, set()).add(bid)
                    urgent.add(req_id)
            c["late_store_requests"] += len(urgent)
        release = self._wb_forget_blocks(reused - set().union(*picked.values()))
        allowed: dict[str, set] = {}
        for req_id, bids in picked.items():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            keys: set = set()
            chunk_bids: set[int] = set()
            for group_state in req_status.group_states:
                block_ids = group_state.block_ids
                chunks = {i // bpc for i, b in enumerate(block_ids) if b in bids}
                for ci in chunks:
                    if ci < len(group_state.offload_keys):
                        keys.add(group_state.offload_keys[ci])
                    chunk_bids.update(
                        b for b in block_ids[ci * bpc : (ci + 1) * bpc] if b != 0
                    )
            if keys:
                allowed[req_id] = keys
                c["stored_chunks"] += len(keys)
                self._touch_on_flush(req_id)
            release |= self._wb_forget_blocks(chunk_bids | bids)
        self._wb_allowed = allowed
        self._wb_urgent = urgent & allowed.keys()
        self._wb_to_release = release - passed
        c["held_requests"] = len(self._wb_blocks)
        self._maybe_log_write_back()
        return dataclasses.replace(
            scheduler_output,
            finished_req_ids=passed,
            num_scheduled_tokens=dict.fromkeys(allowed, 0),
        )

    def _wb_build_partial(self, scheduler_output: SchedulerOutput):
        """`super().build_connector_meta` with `prepare_store` limited to the
        allowed chunks of the per-block holders, whose stored-chunk index is
        restored afterwards (later chunks of the same holder still store)."""
        allowed = self._wb_allowed
        policy = self._write_back
        hold_all = policy is not None and policy.per_block and policy.hold_all_chunks
        by_ctx: dict[int, set] = {}
        saved: list[tuple[Any, int]] = []
        for req_id, keys in allowed.items():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            by_ctx[id(req_status.req_context)] = keys
            saved.extend(
                (gs, gs.next_stored_chunk_idx) for gs in req_status.group_states
            )
            if hold_all:
                # The base offers chunks from next_stored_chunk_idx only; the
                # allowed set alone decides what this holder stores.
                for gs in req_status.group_states:
                    gs.next_stored_chunk_idx = 0
        manager = self.manager
        prepare_store = manager.prepare_store

        def limited(keys, req_context):
            only = by_ctx.get(id(req_context))
            if only is not None:
                keys = [k for k in keys if k in only]
            return prepare_store(keys, req_context)

        manager.prepare_store = limited
        try:
            meta = super().build_connector_meta(scheduler_output)
        finally:
            manager.prepare_store = prepare_store
            for gs, idx in saved:
                gs.next_stored_chunk_idx = idx
            self._wb_allowed = {}
        for req_id in self._wb_to_release:
            if req_id not in self._wb_blocks or not self._wb_blocks[req_id]:
                self._wb_release(req_id)
        self._wb_to_release = set()
        return meta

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
        if self._write_back is not None and self._write_back.per_block:
            scheduler_output = self._write_back_output_blocks(scheduler_output)
            meta = self._wb_build_partial(scheduler_output)
        else:
            if self._write_back is not None:
                scheduler_output = self._write_back_output(scheduler_output)
            meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        urgent_reqs = self._wb_urgent
        self._wb_urgent = frozenset()
        if self._staged is not None:
            return self._build_staged_meta(
                meta, self._staged, urgent_reqs, reallocated=reallocated
            )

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
            if job.req_id in urgent_reqs:
                # late_store: the source blocks are reallocated this step;
                # submit now (no fence needed for old contents) so the flush
                # below drains the save before the forward overwrites them.
                manager.submit_store_job(job_id, dst_spec.keys, device_block_ids)
                self.wb_counters["late_store_jobs"] += 1
                continue
            self._fence_pending[job_id] = _ParkedStore(
                keys=dst_spec.keys, device_block_ids=device_block_ids
            )
            new_fence_ids.add(job_id)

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
            manager.submit_load_job(
                job_id,
                src_spec.keys,
                device_block_ids,
                job.req_id,
                pinned=src_spec.pinned,
                host_block_ids=src_spec.host_block_ids,
            )

        # Handle jobs_to_flush (source blocks are about to be recycled):
        # - Cancel fence-pending stores before they start.
        # - Synchronously drain launched stores so DMA finishes before blocks
        #   are overwritten.
        finished_store_ids: list[int] = []
        finished_loads: dict[int, str] = {}
        failed_load_req_ids: set[str] = set()
        flush_ids = meta.jobs_to_flush or set()
        launched_flush_ids: set[int] = set()
        for job_id in flush_ids:
            parked = self._fence_pending.pop(job_id, None)
            if parked is not None:
                manager.on_store_job_cancelled(parked.keys)
                finished_store_ids.append(job_id)
                # Avoid useless TPU sync if created and cancelled in the same step.
                new_fence_ids.discard(job_id)
                logger.debug(
                    "TPURaidenOffloadingConnector: cancelled fence-pending "
                    "store job %d (source blocks reused)",
                    job_id,
                )
            elif manager.is_job_launched(job_id):
                launched_flush_ids.add(job_id)
        drained = manager.drain_jobs(launched_flush_ids) if launched_flush_ids else []

        # Collect completed/drained jobs for the worker echo channel.
        for finished_job in list(drained) + manager.poll_finished_jobs():
            if finished_job.op == AdmissionOp.STORE:
                finished_store_ids.append(finished_job.job_id)
            else:
                assert finished_job.req_id is not None
                finished_loads[finished_job.job_id] = finished_job.req_id
                if not finished_job.success:
                    failed_load_req_ids.add(finished_job.req_id)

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
        )

    def request_finished(self, request: Request, *args, **kwargs):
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
        (`RaidenOffloadingManager.refresh_resident`), eagle groups skipped."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            if group_config.is_eagle_group or not group_state.offload_keys:
                continue
            self._raiden_manager.refresh_resident(group_state.offload_keys)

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
        """
        req_status = self._req_status.get(request.request_id)
        if req_status is None or len(req_status.transfer_jobs) != 1:
            return
        job = self._current_batch_load_jobs.get(next(iter(req_status.transfer_jobs)))
        if job is None or len(self.config.kv_group_configs) != 1:
            return
        src_spec, dst_spec = job.src_spec, job.dst_spec
        assert isinstance(src_spec, RaidenLoadStoreSpec)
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
        start = dst_spec.block_indices[0]
        group_blocks = blocks.blocks[self.config.kv_group_configs[0].group_idx]
        fresh = group_blocks[start : start + num_blocks]
        if [b.block_id for b in fresh] != dst_spec.block_ids.tolist() or any(
            b.block_hash is not None or b.ref_cnt != 1 for b in fresh
        ):
            return
        by_host = sorted(range(num_blocks), key=key_host_ids.__getitem__)
        block_at = dict(zip(by_host, sorted(fresh, key=lambda b: b.block_id)))
        aligned = [block_at[pos] for pos in range(num_blocks)]
        group_blocks[start : start + num_blocks] = aligned
        dst_spec.block_ids = np.array(
            [b.block_id for b in aligned], dtype=dst_spec.block_ids.dtype
        )

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """Prompt tokens past `num_local_tokens` resident in the host store.

        Side-effect free (see `ExternalPrefixProbe`). Prefix groups only: if a
        sliding-window group is offloaded the estimate is 0, since its hit is
        a suffix window that this probe does not model.
        """
        # vLLM >= 0.34 bounds cache reads per request (prefix_cache_hit_limit:
        # 0 for skip_reading_prefix_cache, the first scored row for prompt
        # scoring); a bounded request reads no external KV, as upstream
        # connectors check.
        if request.skip_reading_external_kv:
            return 0
        block_hashes = request.block_hashes
        limit = max(request.num_tokens - 1, 0)
        hit_end: int | None = None
        for group_config in self.config.kv_group_configs:
            if group_config.is_eagle_group:
                continue
            if group_config.sliding_window_size_in_chunks is not None:
                return 0
            tokens_per_chunk = group_config.tokens_per_chunk
            hashes_per_chunk = group_config.hashes_per_chunk
            start_chunk = num_local_tokens // tokens_per_chunk
            keys = [
                make_offload_key(block_hashes[idx], group_config.group_idx)
                for idx in range(
                    (start_chunk + 1) * hashes_per_chunk - 1,
                    len(block_hashes),
                    hashes_per_chunk,
                )
            ]
            num_chunks = self._raiden_manager.count_resident_prefix(keys)
            group_end = (start_chunk + num_chunks) * tokens_per_chunk
            hit_end = group_end if hit_end is None else min(hit_end, group_end)
        if hit_end is None:
            return 0
        return max(0, min(hit_end, limit) - num_local_tokens)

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
                self.wb_counters["late_store_jobs"] += 1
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

    def update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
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


class TPURaidenOffloadingConnector(OffloadingConnector):
    """Top-level facade connector for the store-backed (V2) raiden KV offload path."""

    # kv_connector_extra_config skip_draft_kv (class default also covers
    # instances built without __init__).
    _skip_draft_kv: bool = False
    # kv_connector_extra_config staging_blocks, and the worker's retired-unpack
    # acks / unpack events (empty unless staged; set per worker in __init__).
    _staging_blocks: int = 0
    _unpacked_jobs: Mapping[int, int] = MappingProxyType({})
    _pending_unpacks: Sequence[tuple[set[int], torch.Event]] = ()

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
        """Complete a deeper full-attention local hit, behind the Stage-3 flag.

        Upstream offload lookup treats a Mamba group as a one-chunk window, so
        a hit from this store ends where it holds the recurrent state for its
        last chunk: a load restores the state the local hit lacks, and a miss
        lets the scheduler reconcile to the common boundary. Decode composes
        this connector with TPURaidenConnector in TPUMultiConnector, which
        needs every child to agree before Stage-3 suffix loads can run. Gated
        on the prefix-aware flag so standalone offload keeps today's lookup.
        """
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
        self._skip_draft_kv = spec.skip_draft_kv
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

    # -- scheduler-side hooks ----------------------------------------------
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

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """`ExternalPrefixProbe`: host-resident prompt tokens past the local hit."""
        if self.connector_scheduler is None:
            return 0
        return self.connector_scheduler.peek_external_prefix_tokens(
            request, num_local_tokens
        )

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
        check_kv_leaves_registered(self._vllm_config, kv_cache_config, layer_page_bytes)
        # skip_draft_kv: the drafter's arrays stay out of the host store (the
        # spec already sized the host pool without them).
        skipped_layers = (
            draft_kv_layer_names(kv_cache_config) if self._skip_draft_kv else set()
        )

        pool_storages: dict[int, tuple[torch.UntypedStorage, torch.device]] = {}
        # The first tensor seen on each storage, in its native shape and dtype
        # (what the staging programs take).
        pool_natives: dict[int, torch.Tensor] = {}
        skipped_storages: set[int] = set()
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
                pool_natives.setdefault(storage.data_ptr(), tensor)
        shared = skipped_storages & pool_storages.keys()
        assert not shared, (
            "TPURaidenOffloadingConnector: skip_draft_kv needs the drafter's K/V "
            "in arrays of their own; it shares storage with offloaded layers"
        )
        assert not skipped_layers or skipped_storages, (
            "TPURaidenOffloadingConnector: skip_draft_kv found drafter layers "
            f"{sorted(skipped_layers)} in the KV config but none in kv_caches"
        )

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
            ]
            for _ in offloading_config_module.get_offloading_group_ids(kv_cache_config)
        ]

        self.connector_worker._init_worker(
            CanonicalKVCaches(tensors=pool_tensors, group_data_refs=group_data_refs)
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

        with torch.no_grad():
            staging.precompile()
        synchronize_tensors([staging.tensor, *pools])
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
        self._pending_unpacks.append((set(meta.staging_unpacks), _record_fence_event()))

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
            self._pending_fences.append(
                (set(meta.fence_job_ids), _record_fence_event())
            )

        if self._pending_unpacks:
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
        if not (self._fenced_jobs or self._completed_jobs or unpacked_jobs):
            return None
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            fenced_jobs=self._fenced_jobs,
            unpacked_jobs=unpacked_jobs,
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
