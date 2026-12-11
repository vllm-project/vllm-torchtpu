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
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.kernels.raiden_staging import padded_row_bytes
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
    copy_destinations,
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
    # flush_real_reuse / staged_rescue: the scheduler's block pool, and the
    # pool `block_hash` of each block of a finished request when it finished.
    _block_pool: Any = None
    _finished_block_hashes: dict[int, Any] | None = None
    # `HostStoreTuning.staged_rescue` with staging rows: per-part flushes.
    _staged_rescue = False
    # staged_rescue: this step's really reused blocks (`_really_reused`),
    # set by `_update_req_states` for the staged flush.
    _staged_reallocated: set[int] | None = None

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
                self._finished_storable_chunks,
                on_flush=self._touch_on_flush,
            )
        self._host_store = HostStoreTuning.from_extra_config(spec.extra_config or {})
        if self._host_store != HostStoreTuning():
            logger.info(
                "TPURaidenOffloadingConnector: host-store tuning on: %s",
                self._host_store.non_default(),
            )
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
        if self._host_store.staged_rescue and not staging_blocks:
            raise ValueError(
                "TPURaidenOffloadingConnector: kv_connector_extra_config."
                "staged_rescue needs staging_blocks"
            )
        self._staged_rescue = self._host_store.staged_rescue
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
                host_order=self._host_store.host_order_dma,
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

    def _finished_storable_chunks(self, req_status: Any) -> list[int]:
        """Per KV group, the chunks the base `_build_store_jobs` stores for
        this finished request, with its token clamp (an aborted request
        computed `num_computed_tokens`; otherwise the final sampled token's
        slot is never committed)."""
        req = req_status.req
        if req.status is RequestStatus.FINISHED_ABORTED:
            num_tokens = req.num_computed_tokens
        else:
            num_tokens = min(
                req.num_computed_tokens,
                max(req.num_prompt_tokens, req.num_tokens - 1),
            )
        num_offloadable = self._calc_num_offloadable_tokens(req_status, num_tokens)
        apply_eagle_drop = not self.use_lookahead_block_hashes
        return [
            req_status.storable_chunks(
                group_config, group_state, num_offloadable, apply_eagle_drop
            )
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            )
        ]

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        """The scheduler's block pool (vLLM binds it on every connector):
        its free queue tells write-back which finished requests near
        eviction, and with ``late_store`` its block hashes tell a reallocated
        held block from a prefix hit; ``flush_real_reuse`` and
        ``staged_rescue`` tell them apart the same way (`_really_reused`).
        With ``contiguous_alloc_scan_factor`` > 1 its fresh blocks come out as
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
        if self._host_store.flush_real_reuse or self._staged_rescue:
            self._block_pool = gpu_block_pool
            self._finished_block_hashes = {}

    def _update_req_states(self, scheduler_output: SchedulerOutput) -> None:
        """`flush_real_reuse`: the blocks whose pending stores must be flushed
        this step are the blocks the pool handed out again (their contents
        are about to be overwritten), not every block a scheduled request
        lists: a new request's prefix-hit blocks keep their contents, and
        flushing on them cancels a parked store of the very chain that is
        being reused, or drains a launched one synchronously.

        `staged_rescue`: the same blocks are the step's reallocated set that
        the staged flush rescues parts against (`_staged_reallocated`)."""
        super()._update_req_states(scheduler_output)
        if self._finished_block_hashes is None:
            return
        reused = self._really_reused(self._current_batch_allocated_block_ids)
        if self._host_store.flush_real_reuse:
            self._current_batch_allocated_block_ids = reused
        if self._staged_rescue:
            self._staged_reallocated = reused

    def _record_finished_block_hashes(self, req_id: str) -> None:
        """`flush_real_reuse`: record the pool `block_hash` of each block of
        a finishing request, before the scheduler frees them. vLLM keeps a
        pending store of a finished request's blocks
        (`_block_id_to_pending_jobs`) until it completes."""
        hashes = self._finished_block_hashes
        req_status = self._req_status.get(req_id)
        if hashes is None or req_status is None:
            return
        pool_blocks = self._block_pool.blocks
        for group_state in req_status.group_states:
            for bid in group_state.block_ids:
                if bid != 0:
                    hashes[bid] = pool_blocks[bid].block_hash

    def _really_reused(self, block_ids: Set[int]) -> set[int]:
        """The blocks among `block_ids` (listed as allocated this step) that
        are not prefix hits on a finished request's blocks.

        The rule of write-back's `late_store` (`WriteBackScheduler.
        _reallocated`): vLLM's `BlockPool.get_new_blocks` resets a block's
        `block_hash`, and `touch` (prefix hit) keeps it, so a block whose
        hash still equals the one recorded at its request's finish is a
        prefix hit. A new hash set by `cache_blocks` in the same step differs
        (hashes chain over the prefix, so a block with the old hash would
        have been a hit). A block recorded without a hash cannot be a prefix
        hit, and a block not recorded holds no finished request's pending
        store, so both stay. A block handed out again forgets its record."""
        hashes = self._finished_block_hashes
        assert hashes is not None
        pool_blocks = self._block_pool.blocks
        reused: set[int] = set()
        for bid in block_ids:
            recorded = hashes.get(bid)
            if recorded is not None and pool_blocks[bid].block_hash == recorded:
                continue
            hashes.pop(bid, None)
            reused.add(bid)
        return reused

    def _preempted_job_ids(self, scheduler_output: SchedulerOutput) -> set[int]:
        """Transfer jobs of the requests this step preempts; vLLM flushes
        them and drops the requests' transfer state."""
        return {
            job_id
            for req_id in scheduler_output.preempted_req_ids or ()
            if (req_status := self._req_status.get(req_id)) is not None
            for job_id in req_status.transfer_jobs
        }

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
        # Jobs of requests preempted this step: the staged flush cancels
        # their queued parts (`StagedTransferScheduler.flush`).
        preempted = (
            self._preempted_job_ids(scheduler_output)
            if self._staged_rescue
            else frozenset()
        )
        # Blocks this step's KV block copies overwrite before an urgent pack
        # could read them; the staged flush never rescues them.
        copied = (
            copy_destinations(scheduler_output) if self._staged_rescue else frozenset()
        )
        write_back = self._write_back
        urgent_reqs: Set[str] = frozenset()
        if write_back is None:
            meta = super().build_connector_meta(scheduler_output)
        else:
            scheduler_output = write_back.scheduler_output(
                scheduler_output, self._current_batch_allocated_block_ids
            )
            meta = write_back.build(scheduler_output, super().build_connector_meta)
            urgent_reqs = write_back.take_urgent()
        assert isinstance(meta, OffloadingConnectorMetadata)
        # This step's really reused blocks (`staged_rescue`), set by the
        # base build's `_update_req_states`.
        reallocated = self._staged_reallocated
        self._staged_reallocated = None
        if self._staged is not None:
            return self._build_staged_meta(
                meta,
                self._staged,
                urgent_reqs,
                reallocated=reallocated,
                preempted=preempted,
                copied=copied,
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
            elif job_id not in late_launched and manager.is_job_launched(job_id):
                launched_flush_ids.add(job_id)
        drained = manager.drain_jobs(launched_flush_ids) if launched_flush_ids else []

        # Collect completed/drained jobs for the worker echo channel.
        for finished_job in [*late_drained, *drained, *manager.poll_finished_jobs()]:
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
        self._record_finished_block_hashes(request.request_id)
        # The base adds the keys of the blocks the last step completed
        # (`update_offload_keys`); refresh after it, so the chain has them.
        finished = super().request_finished(request, *args, **kwargs)
        if self._lru_refresh_on_finish:
            self._refresh_chain(request.request_id)
        elif self._host_store.touch_on_finish and self._write_back is None:
            # Write-back refreshes at the flush instead (`_touch_on_flush`):
            # a held chain is device-resident, and refreshing it now would put
            # host duplicates of live chains ahead of idle conversations'.
            self._refresh_chain(request.request_id)
        return finished

    def _touch_on_flush(self, req_id: str) -> None:
        """`touch_on_finish` in write-back mode: refresh a held request's
        resident chain as its store is flushed, so its head is not left older
        on the host than the tail chunks this flush stores. (With
        `lru_refresh: 2` the finish already refreshed it.)"""
        if self._host_store.touch_on_finish and not self._lru_refresh_on_finish:
            self._refresh_chain(req_id)

    def _refresh_chain(self, req_id: str) -> None:
        """Refresh the request's host-resident leading chain, head last
        (`RaidenOffloadingManager.refresh_chain`), eagle groups skipped."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            if group_config.is_eagle_group or not group_state.offload_keys:
                continue
            self._raiden_manager.refresh_chain(group_state.offload_keys)

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        # With staging rows the copy lands in rows (`add_load_job` orders
        # those), and the unpack writes the blocks, whatever their order.
        if num_external_tokens and self._staged is None:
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
        if not self._host_store.host_order_dma:
            return  # host blocks may come for `max_inflight_load_runs` only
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
        preempted: Set[int] = frozenset(),
        copied: Set[int] = frozenset(),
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

        `reallocated` (`staged_rescue`): this step's really reused blocks
        (`_really_reused`: listed as allocated, not a prefix hit); the flush
        then cancels only parts that lose data (`StagedTransferScheduler.flush`),
        so a late store that does not fit the free rows as a whole still packs
        the parts that do. `preempted`: jobs of requests preempted this step,
        whose queued parts the flush cancels. `copied`: this step's
        `kv_cache_block_copies` destinations, which the flush never rescues.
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
                host_block_ids=src_spec.host_block_ids,
            )
        staged.flush(
            set(meta.jobs_to_flush or ()),
            out,
            reallocated=reallocated,
            preempted=preempted,
            copied=copied,
        )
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
        """Also True while staged parts hold staging rows.

        A load's rows wait for every rank's unpack ack after vLLM's job has
        finished, and a cancelled store's rows for every rank's pack ack. The
        acks arrive only in later steps, so the engine keeps stepping until
        they do, also when no request is left.
        """
        if self._staged is not None and self._staged.has_pending_work():
            return True
        return super().has_pending_push_work()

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
            # pyrefly: ignore[bad-argument-type]  # a dict once staging is on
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
