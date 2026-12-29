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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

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
from vllm.v1.kv_cache_interface import KVCacheConfig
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

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.core.kv_cache_compat import is_mamba_entry
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload.metrics import (
    RaidenOffloadingConnectorStats,
    TPURaidenOffloadingPromMetrics,
    compute_load_tokens_by_source,
    split_external_hit,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    check_kv_leaves_registered,
    draft_kv_layer_names,
)
from vllm_torchtpu.utils import record_fence_event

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
        assert isinstance(self.manager, RaidenOffloadingManager)
        self._raiden_manager: RaidenOffloadingManager = self.manager
        self._fence_pending: dict[int, _ParkedStore] = {}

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
                if is_mamba_entry(group.kv_cache_spec)
            },
        )
        return split_external_hit(tokens_by_source, num_external_tokens)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)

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

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """Prompt tokens past `num_local_tokens` resident in the host store.

        Side-effect free (see `ExternalPrefixProbe`). Prefix groups only: if
        any offloaded group has a window (a sliding-window group, or a Mamba
        group, whose window is one chunk) the estimate is 0, since its hit is a
        suffix window that this probe does not model. That check runs before
        the first store probe.
        """
        # vLLM >= 0.34 bounds cache reads per request (prefix_cache_hit_limit:
        # 0 for skip_reading_prefix_cache, the first scored row for prompt
        # scoring); a bounded request reads no external KV, as upstream
        # connectors check.
        if request.skip_reading_external_kv:
            return 0
        block_hashes = request.block_hashes
        limit = max(request.num_tokens - 1, 0)
        group_configs = [
            group_config
            for group_config in self.config.kv_group_configs
            if not group_config.is_eagle_group
        ]
        if any(g.sliding_window_size_in_chunks is not None for g in group_configs):
            return 0
        hit_end: int | None = None
        for group_config in group_configs:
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
        super().update_connector_output(connector_output)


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
            # Optional side-tensor companion pools (e.g. QSA index pools) bound
            # before register_kv_caches so they register and fence atomically
            # with the parent KV pool.
            self._companion_kv_caches: list[torch.Tensor] = []
            self._companion_owner_names: tuple[str, ...] | None = None
            # In-flight fence events awaiting device retirement before acknowledging
            # store jobs, recorded as pairs of (fence_job_ids, event).
            self._pending_fences: list[tuple[set[int], torch.Event]] = []

    def set_companion_kv_caches(
        self,
        companion_tensors: Iterable[torch.Tensor],
        *,
        owner_names: Iterable[str] | None = None,
    ) -> None:
        """Bind side-tensor companion pools before `register_kv_caches`."""
        self._companion_kv_caches = list(companion_tensors)
        self._companion_owner_names = (
            None if owner_names is None else tuple(owner_names)
        )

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

        companion_specs = getattr(spec, "companion_pool_specs", ())
        expected_companions = [
            (comp.name, owner_name, comp.per_kernel_page_shape, comp.dtype)
            for comp in companion_specs
            for owner_name in comp.owner_names
        ]
        companions = list(getattr(self, "_companion_kv_caches", ()))
        if len(companions) != len(expected_companions):
            raise ValueError(
                "TPURaidenOffloadingConnector: expected "
                f"{len(expected_companions)} companion side-tensor pools, got "
                f"{len(companions)}"
            )
        provided_owner_names = getattr(self, "_companion_owner_names", None)
        if provided_owner_names is not None:
            expected_owner_names = tuple(
                owner_name for _, owner_name, _, _ in expected_companions
            )
            if provided_owner_names != expected_owner_names:
                raise ValueError(
                    "TPURaidenOffloadingConnector: companion side-tensor owner "
                    f"order mismatch: expected {expected_owner_names}, got "
                    f"{provided_owner_names}"
                )
        if expected_companions:
            factor = getattr(spec, "device_block_size_factor", 1)
            seen_companion_ptrs: set[int] = set()
            for idx, (
                comp_tensor,
                (comp_name, owner_name, comp_shape, comp_dtype),
            ) in enumerate(zip(companions, expected_companions, strict=True)):
                if comp_tensor.dtype != comp_dtype:
                    raise ValueError(
                        f"TPURaidenOffloadingConnector: companion {comp_name!r}[{idx}] "
                        f"({owner_name!r}) expected dtype {comp_dtype}, got "
                        f"{comp_tensor.dtype}"
                    )
                if tuple(comp_tensor.shape[1:]) != comp_shape:
                    raise ValueError(
                        f"TPURaidenOffloadingConnector: companion {comp_name!r}[{idx}] "
                        f"({owner_name!r}) expected per-page shape {comp_shape}, got "
                        f"{tuple(comp_tensor.shape[1:])}"
                    )
                expected_pages = num_blocks * factor
                if comp_tensor.shape[0] != expected_pages:
                    raise ValueError(
                        f"TPURaidenOffloadingConnector: companion {comp_name!r}[{idx}] "
                        f"({owner_name!r}) expected {expected_pages} pages "
                        f"(num_blocks={num_blocks} * factor={factor}), got "
                        f"{comp_tensor.shape[0]}"
                    )
                storage = comp_tensor.untyped_storage()
                ptr = storage.data_ptr()
                if (
                    ptr in pool_storages
                    or ptr in skipped_storages
                    or ptr in seen_companion_ptrs
                ):
                    raise ValueError(
                        f"TPURaidenOffloadingConnector: companion {comp_name!r}[{idx}] "
                        f"({owner_name!r}) must own a distinct backing storage"
                    )
                seen_companion_ptrs.add(ptr)
                storage_bytes = storage.nbytes()
                assert storage_bytes % num_blocks == 0, (
                    f"companion {comp_name!r} storage must hold whole scheduler "
                    f"blocks: storage_bytes={storage_bytes}, num_blocks={num_blocks}"
                )
                page_size_bytes = storage_bytes // num_blocks
                int8_view = (
                    torch.empty(0, dtype=torch.int8, device=comp_tensor.device)
                    .set_(storage)
                    .view(num_blocks, page_size_bytes)
                )
                pool_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=int8_view, page_size_bytes=page_size_bytes
                    )
                )

        # Retain pool tensor references (including companions) to dispatch
        # their writes during save fences.
        self._pool_sync_tensors = [pool_tensor.tensor for pool_tensor in pool_tensors]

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
            self._pending_fences.append((set(meta.fence_job_ids), record_fence_event()))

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
