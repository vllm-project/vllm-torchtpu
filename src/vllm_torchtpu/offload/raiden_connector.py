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

`cpu_bytes_to_use` is the host pool in bytes, or "auto": the host memory left
after warm-up minus `host_pool_headroom_gib` (default 20), at most
`host_pool_max_bytes` (single-host engines; see `host_pool_size`).
`host_pool_fit_check` ("off" / "warn" / "error") checks a fixed size against
the same figures; unset keeps the cgroup-v2-only check.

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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    OffloadKey,
    make_offload_key,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import contiguous_alloc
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
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    draft_kv_layer_names,
)
from vllm_torchtpu.utils import (
    event_is_retired as _event_is_retired,
)
from vllm_torchtpu.utils import (
    record_fence_event as _record_fence_event,
)

if TYPE_CHECKING:
    from vllm.distributed.kv_events import KVCacheEvent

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
    of HBM. Pair with ``TPU_RAIDEN_LRU_REFRESH=1`` (refresh a resident key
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
    # Per-block only: also store, without refreshing anything, the held chunks
    # not yet on the host among the next `(store_ahead_factor - 1) *
    # window_blocks` free blocks behind the window, so a step that allocates
    # past the window does not reallocate them unstored. Resident chunks there
    # stay held for the window, which keeps the host LRU's refresh order.
    store_ahead_factor: int = 2
    # Per-block only: hold a host load back to a later step once the loads
    # this step already took `window_blocks` fresh blocks (`_wb_defer_load`).
    defer_loads: bool = True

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
        if (
            written.window_blocks <= 0
            or written.max_requests_per_step <= 0
            or written.store_ahead_factor <= 0
        ):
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


def _prefix_hit_block_ids(scheduler_output: SchedulerOutput, config) -> set[int]:
    """Blocks new requests this step reuse as prefix-cache hits (stats only):
    the leading blocks covering each new request's computed tokens."""
    hits: set[int] = set()
    tokens_per_block = {
        g.group_idx: g.tokens_per_block for g in config.kv_group_configs
    }
    for req in scheduler_output.scheduled_new_reqs:
        for group_idx, group in enumerate(req.block_ids or ()):
            n = req.num_computed_tokens // tokens_per_block.get(group_idx, 1 << 62)
            hits.update(bid for bid in group[:n] if bid != 0)
    return hits


STORE_CHUNK_INDEX_RANGE_KEY = "store_chunk_index_range"


def parse_store_chunk_index_range(
    extra_config: Mapping[str, Any],
) -> tuple[int, int | None]:
    """``kv_connector_extra_config["store_chunk_index_range"]``: ``[min, max)``.

    Restricts which 0-based prompt/sequence chunk indices this replica stores
    into its host DRAM pool (for non-overlapping P/D peer DRAM partitioning).
    Unset / None returns ``(0, None)`` (all chunks stored).
    """
    raw = extra_config.get(STORE_CHUNK_INDEX_RANGE_KEY)
    if raw is None or raw == "":
        return 0, None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(
            f"{STORE_CHUNK_INDEX_RANGE_KEY} must be a 2-element [min, max] "
            f"sequence, got {raw!r}"
        )
    raw_min, raw_max = raw
    if raw_min is None:
        min_idx = 0
    elif isinstance(raw_min, bool) or not isinstance(raw_min, int) or raw_min < 0:
        raise ValueError(
            f"{STORE_CHUNK_INDEX_RANGE_KEY} min must be a non-negative integer "
            f"or null, got {raw_min!r}"
        )
    else:
        min_idx = raw_min
    if raw_max is None:
        max_idx: int | None = None
    elif (
        isinstance(raw_max, bool)
        or not isinstance(raw_max, int)
        or raw_max <= min_idx
    ):
        raise ValueError(
            f"{STORE_CHUNK_INDEX_RANGE_KEY} max must be an integer > min "
            f"({min_idx}) or null, got {raw_max!r}"
        )
    else:
        max_idx = raw_max
    return min_idx, max_idx


class TPURaidenOffloadingScheduler(OffloadingConnectorScheduler):
    """Scheduler for the store-backed offload path.

    Strips per-rank transfer jobs and orchestrates the store engine directly
    via RaidenOffloadingManager.
    """

    # Write-through unless the connector config asks for write-back
    # (class defaults also cover instances built without __init__).
    _write_back: WriteBackPolicy | None = None
    _block_pool = None
    _contiguous_alloc_scan_factor = 3
    # TPU_RAIDEN_LRU_REFRESH == 2: refresh a finished request's resident chain.
    _lru_refresh_on_finish = False
    _offload_stats = False
    # TPU_RAIDEN_FLUSH_REAL_REUSE / TPU_RAIDEN_LOSS_TRACE; `_fresh_block_ids`
    # collects the blocks the pool hands out between two connector metas.
    _flush_real_reuse = False
    _wb_drop_covered = False
    _loss_trace = False
    _staged_rescue = False
    _fresh_block_ids: set[int] | None = None
    # Per-block write-back: rescan the window (`_watch_free_queue`).
    _wb_window_stale = True
    # Per-block write-back: blocks host loads took this step (`_wb_defer_load`).
    _wb_step_load_blocks = 0
    # Optional [min, max) chunk-index partition for P/D peer DRAM deduplication.
    _store_chunk_min: int = 0
    _store_chunk_max: int | None = None
    # Unstaged unless the connector config asks for staging
    # (class default also covers instances built without __init__).
    _staged: StagedTransferScheduler | None = None

    def __init__(
        self,
        spec: TPURaidenStoreOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(spec, vllm_config, kv_cache_config)
        assert isinstance(self.manager, RaidenOffloadingManager)
        self._raiden_manager: RaidenOffloadingManager = self.manager
        self._fence_pending: dict[int, _ParkedStore] = {}
        extra_config = getattr(spec, "extra_config", None) or {}
        self._write_back = WriteBackPolicy.from_extra_config(extra_config)
        self._store_chunk_min, self._store_chunk_max = parse_store_chunk_index_range(
            extra_config
        )
        if self._has_store_chunk_range():
            logger.info(
                "TPURaidenOffloadingConnector: store_chunk_index_range=[%d, %s)",
                self._store_chunk_min,
                "inf" if self._store_chunk_max is None else str(self._store_chunk_max),
            )
        # How deep into the oldest free blocks an allocation of n blocks may
        # look for consecutive ids (`contiguous_alloc`); <= 1 turns it off.
        self._contiguous_alloc_scan_factor = int(
            extra_config.get("contiguous_alloc_scan_factor", 3)
        )
        # Write-back state: finished requests whose chunks are not stored yet
        # (their finish is deferred), the blocks each one would store, and
        # each such block's owners (shared prefix blocks have several).
        self._block_pool = None
        self._wb_blocks: OrderedDict[str, set[int]] = OrderedDict()
        self._wb_owners: dict[int, set[str]] = {}
        # Held blocks behind the window whose chunks were found on the host.
        self._wb_ahead_resident: set[int] = set()
        self.wb_counters: Counter[str] = Counter()
        lru_refresh = tpu_envs.TPU_RAIDEN_LRU_REFRESH
        self._lru_refresh_on_finish = lru_refresh >= 2
        self._offload_stats = bool(tpu_envs.TPU_RAIDEN_OFFLOAD_STATS)
        self._stats_last_log: float | None = None
        if lru_refresh or self._offload_stats:
            logger.info(
                "TPURaidenOffloadingConnector: TPU_RAIDEN_LRU_REFRESH=%d "
                "(refresh resident keys on store: %s, on request finish: %s), "
                "TPU_RAIDEN_OFFLOAD_STATS=%s",
                lru_refresh,
                lru_refresh >= 1,
                lru_refresh >= 2,
                self._offload_stats,
            )
        self._flush_real_reuse = bool(tpu_envs.TPU_RAIDEN_FLUSH_REAL_REUSE)
        self._loss_trace = bool(tpu_envs.TPU_RAIDEN_LOSS_TRACE)
        self._wb_drop_covered = bool(tpu_envs.TPU_RAIDEN_WB_DROP_COVERED)
        # Per-part flushes of staged stores; needs the pool's fresh blocks.
        self._staged_rescue = bool(tpu_envs.TPU_RAIDEN_STAGED_RESCUE) and bool(
            getattr(spec, "staging_blocks", 0)
        )
        self._traced_req_ids: set[str] = set()
        if self._loss_trace:
            self._raiden_manager.enable_loss_trace()
        if self._flush_real_reuse or self._loss_trace or self._wb_drop_covered:
            logger.info(
                "TPURaidenOffloadingConnector: TPU_RAIDEN_FLUSH_REAL_REUSE=%s "
                "(flush stores only for blocks the pool hands out fresh, not "
                "prefix hits), TPU_RAIDEN_WB_DROP_COVERED=%s (write-back drops "
                "a held request only on reallocation or full prefix-hit "
                "cover), TPU_RAIDEN_LOSS_TRACE=%s",
                self._flush_real_reuse,
                self._wb_drop_covered,
                self._loss_trace,
            )
        # Staged multi-shape offload: the scheduler owns the staging rows.
        staging_blocks = getattr(spec, "staging_blocks", 0)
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
                store_reserve=tpu_envs.TPU_RAIDEN_STAGING_STORE_RESERVE,
                rescue_split=self._staged_rescue
                and bool(tpu_envs.TPU_RAIDEN_STAGED_RESCUE_SPLIT),
                load_stats_interval_s=spec.load_stats_interval_s,
                load_rows=spec.load_rows,
                eager_load_refill=spec.eager_load_refill,
            )
            if isinstance(self._raiden_manager, RaidenOffloadingManager):
                self._raiden_manager.set_queued_remote_probe(
                    self._staged.is_remote_sub_hash_queued
                )
            logger.info(
                "TPURaidenOffloadingConnector: staged offload on (scheduler): "
                "%d staging rows of ~%d bytes per rank, parts of <= %d blocks; "
                "transfer stats every 60 s; %d rows reserved for stores, "
                "%d rows reserved for loads, eager load refill %s, "
                "staged rescue %s (split %s)",
                staging_blocks,
                row_bytes,
                self._staged.max_part_rows,
                self._staged.store_reserve,
                self._staged.load_rows,
                self._staged.eager_load_refill,
                self._staged_rescue,
                self._staged.rescue_split,
            )

    def attach_block_pool(self, block_pool) -> None:
        """`EvictionAwareConnector`: the scheduler's block pool, whose free
        queue tells write-back which finished requests near eviction. Its
        fresh blocks come out as consecutive runs (`contiguous_alloc`)."""
        self._block_pool = block_pool
        # No deeper than the write-back window looks for requests to flush, so
        # a held request's blocks are reused no earlier than write-back can see
        # them coming (one it has not flushed yet is dropped, as before).
        contiguous_alloc.install(
            block_pool,
            scan_factor=self._contiguous_alloc_scan_factor,
            max_scan=(
                self._write_back.window_blocks
                if self._write_back
                else WriteBackPolicy.window_blocks
            ),
        )
        late_store = self._write_back is not None and self._write_back.late_store
        if (
            self._flush_real_reuse
            or self._wb_drop_covered
            or late_store
            or self._staged_rescue
        ) and not getattr(block_pool, "_tpu_raiden_fresh_watch", False):
            fresh: set[int] = set()
            pool_get_new_blocks = block_pool.get_new_blocks

            def get_new_blocks(num_blocks: int) -> list:
                blocks = pool_get_new_blocks(num_blocks)
                fresh.update(b.block_id for b in blocks)
                return blocks

            block_pool.get_new_blocks = get_new_blocks
            block_pool._tpu_raiden_fresh_watch = True
            self._fresh_block_ids = fresh
        if (
            self._write_back is not None
            and self._write_back.per_block
            and not getattr(block_pool, "_tpu_raiden_queue_watch", False)
        ):
            self._watch_free_queue(block_pool)
            block_pool._tpu_raiden_queue_watch = True

    def _watch_free_queue(self, block_pool) -> None:
        """Mark the write-back window stale when it may hold a held block
        the last scan did not take: a block left the free queue (an
        allocation or a prefix hit moves the blocks behind it closer to the
        head), or a held block re-entered it (a free, which may place it
        anywhere). New holders mark it in `_wb_register`."""
        pool_get_new_blocks = block_pool.get_new_blocks
        pool_touch = block_pool.touch
        pool_free_blocks = block_pool.free_blocks

        def get_new_blocks(num_blocks: int) -> list:
            self._wb_window_stale = True
            return pool_get_new_blocks(num_blocks)

        def touch(blocks) -> None:
            if not self._wb_window_stale and any(
                b.ref_cnt == 0 and not b.is_null for b in blocks
            ):
                self._wb_window_stale = True
            pool_touch(blocks)

        def frees_held(blocks: list) -> None:
            if not self._wb_window_stale and any(
                b.block_id in self._wb_owners for b in blocks
            ):
                self._wb_window_stale = True

        def free_blocks(ordered_blocks) -> None:
            ordered_blocks = list(ordered_blocks)
            frees_held(ordered_blocks)
            pool_free_blocks(ordered_blocks)

        block_pool.get_new_blocks = get_new_blocks
        block_pool.touch = touch
        block_pool.free_blocks = free_blocks
        pool_unpin_blocks = getattr(block_pool, "unpin_blocks", None)
        if pool_unpin_blocks is not None:

            def unpin_blocks(blocks, on_reuse) -> None:
                blocks = list(blocks)
                frees_held(blocks)
                pool_unpin_blocks(blocks, on_reuse)

            block_pool.unpin_blocks = unpin_blocks

    def _update_req_states(self, scheduler_output: SchedulerOutput) -> None:
        """TPU_RAIDEN_FLUSH_REAL_REUSE: the blocks whose pending stores must be
        flushed this step are the blocks the pool handed out fresh (their
        contents are about to be overwritten), not every block a scheduled
        request lists: a new request's prefix-hit blocks keep their contents,
        and flushing on them cancels a parked store of the very chain that is
        being reused, or drains a launched one synchronously."""
        super()._update_req_states(scheduler_output)
        fresh = self._fresh_block_ids
        if fresh is None:
            return
        if not self._flush_real_reuse:
            fresh.clear()
            return
        allocated = self._current_batch_allocated_block_ids
        if self._offload_stats and self._block_id_to_pending_jobs:
            pending = self._block_id_to_pending_jobs
            real = {j for b in fresh if b in pending for j in pending[b]}
            hit_only = {
                j for b in allocated - fresh if b in pending for j in pending[b]
            } - real
            for job_id in hit_only:
                parked = self._fence_pending.get(job_id)
                if parked is not None:
                    self.wb_counters["hitflush_skipped_parked"] += 1
                    self.wb_counters["hitflush_skipped_parked_keys"] += len(
                        parked.keys
                    )
                elif self._raiden_manager.is_job_launched(job_id):
                    self.wb_counters["hitflush_skipped_launched"] += 1
        # Every fresh block, including any the scheduler output does not list.
        self._current_batch_allocated_block_ids = set(fresh)
        fresh.clear()

    def _wb_unregister(self, req_id: str) -> None:
        for bid in self._wb_blocks.pop(req_id, ()):
            self._wb_ahead_resident.discard(bid)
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

    def _has_store_chunk_range(self) -> bool:
        return self._store_chunk_min > 0 or self._store_chunk_max is not None

    def _chunk_in_store_range(self, chunk_idx: int) -> bool:
        return chunk_idx >= self._store_chunk_min and (
            self._store_chunk_max is None or chunk_idx < self._store_chunk_max
        )

    def _in_range_keys_for_req(self, req_id: str) -> set | None:
        """Keys of `req_id` inside `[store_chunk_min, store_chunk_max)` (read
        lazily after `_update_req_states` refreshes `offload_keys`)."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return None
        keys: set = set()
        for gs in req_status.group_states:
            end = (
                len(gs.offload_keys)
                if self._store_chunk_max is None
                else min(len(gs.offload_keys), self._store_chunk_max)
            )
            if self._store_chunk_min < end:
                keys.update(gs.offload_keys[self._store_chunk_min : end])
        return keys

    def _wb_register(self, req_id: str) -> bool:
        """Hold a finished request for write-back; False if it has nothing
        left to store."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return False
        blocks_per_chunk = self.config.blocks_per_chunk
        # VLLM_TPU_EVICT_DECODE_FIRST puts decode-output blocks at the head of
        # the free queue, so they are reused within a step or two: holding the
        # request on them would drop it before its prompt chunks are stored.
        # With offload_prompt_only they are never stored anyway.
        prompt_only = bool(tpu_envs.VLLM_TPU_EVICT_DECODE_FIRST) and getattr(
            self.config, "offload_prompt_only", False
        )
        policy = self._write_back
        hold_all = policy is not None and policy.per_block and policy.hold_all_chunks
        blocks: set[int] = set()
        range_skipped = 0
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            # Only blocks of keyed (full) chunks can be stored; the partial
            # tail block has no hash, so the pool reuses it first.
            start_chunk = 0 if hold_all else group_state.next_stored_chunk_idx
            num_chunks = len(group_state.offload_keys)
            if prompt_only:
                num_chunks = min(
                    num_chunks,
                    req_status.req.num_prompt_tokens // group_config.tokens_per_chunk,
                )
            orig_chunks = max(0, num_chunks - start_chunk)
            if self._store_chunk_min > 0:
                start_chunk = max(start_chunk, self._store_chunk_min)
            if self._store_chunk_max is not None:
                num_chunks = min(num_chunks, self._store_chunk_max)
            kept_chunks = max(0, num_chunks - start_chunk)
            range_skipped += orig_chunks - kept_chunks
            if start_chunk >= num_chunks:
                continue
            start = start_chunk * blocks_per_chunk
            end = num_chunks * blocks_per_chunk
            blocks.update(b for b in group_state.block_ids[start:end] if b != 0)
        if not blocks:
            return False
        if (
            range_skipped
            and self._has_store_chunk_range()
            and isinstance(self._raiden_manager, RaidenOffloadingManager)
        ):
            self._raiden_manager.record_store_range_skipped(range_skipped)
        self._wb_window_stale = True
        self._wb_blocks[req_id] = blocks
        # Thousands of blocks per finished request: no throwaway set per block.
        owners = self._wb_owners
        for bid in blocks:
            holders = owners.get(bid)
            if holders is None:
                owners[bid] = {req_id}
            else:
                holders.add(req_id)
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
        last = getattr(self, "_wb_last_log", None)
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
                "the free queue (hit or reuse), %d holders released, window "
                "scanned in %d steps, %d host loads deferred, %d blocks stored "
                "ahead of the window",
                c["stored_chunks"],
                c["blocks_left_queue"],
                c["released_requests"],
                c["window_scans"],
                c["deferred_loads"],
                c["stored_ahead_blocks"],
            )
        if self._offload_stats:
            mgr_stats = getattr(self._raiden_manager, "_stats", None) or {}
            logger.info(
                "Raiden offload stats: drop blocks hit=%d fresh=%d | lookups "
                "partial=%d stale_head=%d (%d tokens behind a missing head) | "
                "store keys offered=%d resident=%d new=%d | jobs ok=%d failed=%d "
                "cancelled=%d (%d keys) | refreshed entries=%d",
                c["drop_blocks_hit"],
                c["drop_blocks_fresh"],
                c["lookup_partial"],
                c["lookup_stale_head"],
                c["lookup_stale_head_tokens"],
                mgr_stats.get("store_keys_offered", 0),
                mgr_stats.get("store_keys_resident", 0),
                mgr_stats.get("store_keys_new", 0),
                mgr_stats.get("store_jobs_ok", 0),
                mgr_stats.get("store_jobs_failed", 0),
                mgr_stats.get("store_jobs_cancelled", 0),
                mgr_stats.get("store_keys_cancelled", 0),
                mgr_stats.get("refreshed_entries", 0),
            )
            logger.info(
                "Raiden offload flush stats: drains %d calls %d jobs %.1f ms | "
                "hit-only flushes skipped: parked %d (%d keys) launched %d | "
                "write-back covered drops %d, partial hits kept %d | "
                "lookups missing >=8k tokens: %s",
                c["drain_calls"],
                c["drain_jobs"],
                c["drain_us"] / 1e3,
                c["hitflush_skipped_parked"],
                c["hitflush_skipped_parked_keys"],
                c["hitflush_skipped_launched"],
                c["drop_covered"],
                c["kept_partial_hit"],
                " ".join(
                    f"{k[len('miss8k_'):]}={c[k]}/{c['miss8k_tok_' + k[len('miss8k_'):]]}"
                    for k in sorted(c)
                    if k.startswith("miss8k_") and not k.startswith("miss8k_tok_")
                )
                or "-",
            )
            if mgr_stats:
                mgr_stats.clear()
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
        if reused and self._offload_stats:
            hits = _prefix_hit_block_ids(scheduler_output, self.config)
            self.wb_counters["drop_blocks_hit"] += len(reused & hits)
            self.wb_counters["drop_blocks_fresh"] += len(reused - hits)
        fresh = self._fresh_block_ids if self._wb_drop_covered else None
        if fresh is None:
            for req_id in {r for bid in reused for r in self._wb_owners.get(bid, ())}:
                self._wb_drop(req_id)
        else:
            # Reallocated blocks lose their contents: drop their holders. A
            # prefix hit keeps the contents: drop a holder only when this
            # step's hits cover all of its blocks (its successor now holds the
            # whole chain); a partial hit (a sibling sharing the prefix) keeps
            # it held. Hit blocks stay registered, so their later reallocation
            # still drops the holder before its store could read them.
            realloc = reused & fresh
            hit = reused - fresh
            owners_of = lambda bids: {  # noqa: E731
                r for bid in bids for r in self._wb_owners.get(bid, ())
            }
            for req_id in owners_of(realloc):
                self._wb_drop(req_id)
            for req_id in owners_of(hit):
                blocks = self._wb_blocks.get(req_id)
                if blocks is None:
                    continue
                if blocks <= allocated:
                    self.wb_counters["drop_covered"] += 1
                    self._wb_drop(req_id)
                else:
                    self.wb_counters["kept_partial_hit"] += 1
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
        self._wb_ahead_resident.difference_update(bids)
        for bid in bids:
            for req_id in self._wb_owners.pop(bid, ()):
                blocks = self._wb_blocks.get(req_id)
                if blocks is None:
                    continue
                blocks.discard(bid)
                if not blocks:
                    emptied.add(req_id)
        return emptied

    def _wb_window_blocks(self) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
        """Held blocks by holder: among the next ``window_blocks`` the free
        queue hands out, and among the ``store_ahead_factor - 1`` windows
        behind them those not already found resident (`_wb_ahead_resident`)."""
        policy = self._write_back
        assert policy is not None and self._block_pool is not None
        picked: dict[str, set[int]] = {}
        ahead: dict[str, set[int]] = {}
        # Exact only because the caller forgets every block a scan picks and
        # keeps the ahead blocks it does not store in `_wb_ahead_resident`.
        if not self._wb_window_stale:
            return picked, ahead
        self._wb_window_stale = False
        self.wb_counters["window_scans"] += 1
        if not self._wb_owners:
            return picked, ahead
        # Walks the whole window (and the ahead windows): keep it to locals.
        holders_of = self._wb_owners.get
        queue = self._block_pool.free_block_queue
        tail = queue.fake_free_list_tail
        block = queue.fake_free_list_head.next_free_block
        skip = self._wb_ahead_resident
        window = policy.window_blocks
        for i in range(window * policy.store_ahead_factor):
            if block is None or block is tail:
                break
            bid = block.block_id
            holders = holders_of(bid)
            if holders:
                out = picked if i < window else ahead
                if out is picked or bid not in skip:
                    for req_id in holders:
                        out.setdefault(req_id, set()).add(bid)
            block = block.next_free_block
        return picked, ahead

    def _wb_store_ahead(self, ahead: dict[str, set[int]]) -> dict[str, set[int]]:
        """The ahead blocks whose chunks are not on the host yet, by holder;
        the others are remembered so later scans do not probe them again (a
        snapshot: a chunk the host evicts later is offered by the window)."""
        bpc = self.config.blocks_per_chunk
        out: dict[str, set[int]] = {}
        for req_id, bids in ahead.items():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            for group_state in req_status.group_states:
                block_ids = group_state.block_ids
                chunk_of = {
                    group_state.offload_keys[i // bpc]: i // bpc
                    for i, b in enumerate(block_ids)
                    if b in bids
                    and i // bpc < len(group_state.offload_keys)
                    and self._chunk_in_store_range(i // bpc)
                }
                to_store = self._raiden_manager.keys_to_store(list(chunk_of))
                for key, ci in chunk_of.items():
                    chunk = {
                        b for b in block_ids[ci * bpc : (ci + 1) * bpc] if b != 0
                    } & bids
                    if key in to_store:
                        out.setdefault(req_id, set()).update(chunk)
                    else:
                        self._wb_ahead_resident.update(chunk)
        return out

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
        picked, ahead = (
            self._wb_window_blocks() if self._block_pool is not None else ({}, {})
        )
        near = set(picked)
        for req_id, bids in self._wb_store_ahead(ahead).items():
            picked.setdefault(req_id, set()).update(bids)
            c["stored_ahead_blocks"] += len(bids)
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
                chunks = {
                    i // bpc
                    for i, b in enumerate(block_ids)
                    if b in bids and self._chunk_in_store_range(i // bpc)
                }
                for ci in chunks:
                    if ci < len(group_state.offload_keys):
                        keys.add(group_state.offload_keys[ci])
                    chunk_bids.update(
                        b for b in block_ids[ci * bpc : (ci + 1) * bpc] if b != 0
                    )
            if keys:
                allowed[req_id] = keys
                c["stored_chunks"] += len(keys)
                # Ahead-only stores refresh nothing: their tails can end up newer
                # on the host than the chain's head (the window still refreshes).
                if req_id in near or req_id in urgent:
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
        allowed = getattr(self, "_wb_allowed", None) or {}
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
        has_range = self._has_store_chunk_range()
        manager = self.manager
        prepare_store = manager.prepare_store

        def limited(keys, req_context):
            only = by_ctx.get(id(req_context))
            if only is not None:
                keys = [k for k in keys if k in only]
            elif has_range:
                in_range = self._in_range_keys_for_req(req_context.req_id)
                if in_range is not None:
                    filtered = [k for k in keys if k in in_range]
                    skipped = len(keys) - len(filtered)
                    if skipped and isinstance(
                        self._raiden_manager, RaidenOffloadingManager
                    ):
                        self._raiden_manager.record_store_range_skipped(skipped)
                    keys = filtered
            return prepare_store(keys, req_context)

        manager.prepare_store = limited
        try:
            meta = super().build_connector_meta(scheduler_output)
        finally:
            manager.prepare_store = prepare_store
            for gs, idx in saved:
                gs.next_stored_chunk_idx = idx
            self._wb_allowed = {}
        for req_id in getattr(self, "_wb_to_release", ()) or ():
            if req_id not in self._wb_blocks or not self._wb_blocks[req_id]:
                self._wb_release(req_id)
        self._wb_to_release = set()
        return meta

    def _build_meta_with_chunk_range(self, scheduler_output: SchedulerOutput):
        """`super().build_connector_meta` with `prepare_store` filtered to
        `[store_chunk_min, store_chunk_max)` (write-through / request write-back)."""
        manager = self.manager
        prepare_store = manager.prepare_store

        def limited(keys, req_context):
            in_range = self._in_range_keys_for_req(req_context.req_id)
            if in_range is not None:
                filtered = [k for k in keys if k in in_range]
                skipped = len(keys) - len(filtered)
                if skipped and isinstance(
                    self._raiden_manager, RaidenOffloadingManager
                ):
                    self._raiden_manager.record_store_range_skipped(skipped)
                keys = filtered
            return prepare_store(keys, req_context)

        manager.prepare_store = limited
        try:
            return super().build_connector_meta(scheduler_output)
        finally:
            manager.prepare_store = prepare_store

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # This step's fresh blocks, before the base's _update_req_states
        # clears the watch (TPU_RAIDEN_STAGED_RESCUE).
        reallocated = (
            set(self._fresh_block_ids)
            if self._staged_rescue and self._fresh_block_ids is not None
            else None
        )
        self._wb_step_load_blocks = 0
        if self._write_back is not None and self._write_back.per_block:
            dedup_cached = (
                isinstance(self._raiden_manager, RaidenOffloadingManager)
                and self._raiden_manager.dedup_remote_stores_enabled
            )
            if dedup_cached:
                self._raiden_manager.begin_store_dedup_cache()
            try:
                scheduler_output = self._write_back_output_blocks(scheduler_output)
                meta = self._wb_build_partial(scheduler_output)
            finally:
                if dedup_cached:
                    self._raiden_manager.end_store_dedup_cache()
        else:
            if self._write_back is not None:
                scheduler_output = self._write_back_output(scheduler_output)
            if self._has_store_chunk_range():
                meta = self._build_meta_with_chunk_range(scheduler_output)
            else:
                meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        urgent_reqs = getattr(self, "_wb_urgent", None) or set()
        self._wb_urgent = set()
        if self._staged is not None:
            return self._build_staged_meta(
                meta, self._staged, urgent_reqs, reallocated=reallocated
            )

        manager = self._raiden_manager

        # Submit load jobs before store jobs: destination HBM blocks are freshly
        # allocated and safe to write into, and registering remote loads in
        # `_hash_to_admission` first prevents an urgent late-store in the same
        # step from colliding with a just-prepared remote load after
        # `on_schedule_end` cleared `_step_prepared_remote`.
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
                remote_slices=src_spec.remote_slices,
            )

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
        drained: list = []
        if launched_flush_ids:
            drain_start = time.perf_counter()
            drained = manager.drain_jobs(launched_flush_ids)
            if self._offload_stats:
                self.wb_counters["drain_calls"] += 1
                self.wb_counters["drain_jobs"] += len(launched_flush_ids)
                self.wb_counters["drain_us"] += int(
                    (time.perf_counter() - drain_start) * 1e6
                )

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

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens:
            self._align_load_blocks_to_host_order(request, blocks)

    def _align_load_blocks_to_host_order(
        self, request: Request, blocks: KVCacheBlocks
    ) -> None:
        """Give the load's fresh blocks to its keys in host-block order.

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

    def _prefix_offload_keys(self, request: Request, start_token: int):
        """(tokens_per_chunk, keys) of the first prefix group's chunks from the
        chunk holding `start_token` on; None without a prefix group."""
        block_hashes = request.block_hashes
        for group_config in self.config.kv_group_configs:
            if group_config.is_eagle_group:
                continue
            if group_config.sliding_window_size_in_chunks is not None:
                return None
            hashes_per_chunk = group_config.hashes_per_chunk
            start_chunk = start_token // group_config.tokens_per_chunk
            keys = [
                make_offload_key(block_hashes[idx], group_config.group_idx)
                for idx in range(
                    (start_chunk + 1) * hashes_per_chunk - 1,
                    len(block_hashes),
                    hashes_per_chunk,
                )
            ]
            return group_config.tokens_per_chunk, keys
        return None

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int, *args, **kwargs
    ):
        prefetched = False
        if (
            isinstance(self._raiden_manager, RaidenOffloadingManager)
            and self._raiden_manager.remote_reads_enabled
            and not request.skip_reading_prefix_cache
            and request.block_hashes
        ):
            arg_max = args[0] if args else kwargs.get("max_num_new_tokens")
            req_status = self._req_status.get(request.request_id)
            params = request.kv_transfer_params
            raw_req_max = (
                params.get("max_load_tokens") if isinstance(params, Mapping) else None
            )
            req_max = (
                raw_req_max
                if type(raw_req_max) is int and raw_req_max >= 0
                else None
            )
            max_caps = [c for c in (arg_max, req_max) if c is not None]
            cap = min(max_caps) if max_caps else None
            if (req_status is None or not req_status.transfer_jobs) and (
                cap is None or cap > 0
            ):
                found = self._prefix_offload_keys(request, num_computed_tokens)
                if found is not None and found[1]:
                    tokens_per_chunk, keys = found
                    if cap is not None:
                        keys = keys[: cap // tokens_per_chunk]
                    if keys:
                        self._raiden_manager.prefetch_lookup_prefix(keys)
                        prefetched = True
        try:
            result = super().get_num_new_matched_tokens(
                request, num_computed_tokens, *args, **kwargs
            )
        finally:
            if prefetched:
                self._raiden_manager.clear_lookup_cache()
        if result[0] and self._wb_defer_load(result[0]):
            return None, False
        if self._offload_stats and result[0] is not None:
            self._count_stale_head(request, num_computed_tokens, result[0])
        if self._loss_trace and result[0] is not None:
            self._trace_miss(request, num_computed_tokens, result[0])
        return result

    def _wb_defer_load(self, num_tokens: int) -> bool:
        """Per-block write-back: hold a host load back to a later step when
        the loads this step already took ``window_blocks`` fresh blocks. A
        step's allocations come from the head of the free queue, and only
        the first ``window_blocks`` of it were offered for storing after the
        previous step, so a burst of loads (many conversations resuming at
        once) would otherwise reallocate held blocks never stored. The first
        load of a step always goes ahead. Counts the loaded blocks of the
        first attention group only: an approximation of what the step
        allocates."""
        policy = self._write_back
        if (
            policy is None
            or not policy.per_block
            or not policy.defer_loads
            or self._block_pool is None
        ):
            return False
        tokens_per_block = next(
            g.tokens_per_block
            for g in self.config.kv_group_configs
            if not g.is_eagle_group
        )
        blocks = -(-num_tokens // tokens_per_block)
        taken = self._wb_step_load_blocks
        if taken and taken + blocks > policy.window_blocks:
            self.wb_counters["deferred_loads"] += 1
            return True
        self._wb_step_load_blocks = taken + blocks
        return False

    _LOSS_TRACE_MIN_TOKENS = 8192

    def _trace_miss(
        self, request: Request, num_computed_tokens: int, num_hit_tokens: int
    ) -> None:
        """TPU_RAIDEN_LOSS_TRACE: once per request whose local + host hit stops
        >= 8k tokens short of its prompt, log why the first missing key is
        not on the host (never offered, store cancelled, evicted, ...)."""
        req_id = request.request_id
        if req_id in self._traced_req_ids:
            return
        self._traced_req_ids.add(req_id)
        stop = num_computed_tokens + num_hit_tokens
        missing = request.num_prompt_tokens - stop
        if missing < self._LOSS_TRACE_MIN_TOKENS:
            return
        found = self._prefix_offload_keys(request, stop)
        if found is None or not found[1]:
            return
        event, age, refreshed, stored = self._raiden_manager.explain_missing(
            found[1][0]
        )
        c = self.wb_counters
        c["miss8k_" + event] += 1
        c["miss8k_tok_" + event] += missing
        logger.info(
            "Raiden loss trace: req %s prompt %d local %d host %d missing %d: "
            "first missing key %s %.0fs ago (refreshed %.0fs, stored %.0fs ago)",
            req_id,
            request.num_prompt_tokens,
            num_computed_tokens,
            num_hit_tokens,
            missing,
            event,
            age,
            refreshed,
            stored,
        )

    def _count_stale_head(
        self, request: Request, num_computed_tokens: int, num_hit_tokens: int
    ) -> None:
        """Stats only: a host lookup that stopped short of the chain while its
        last key is resident is a chain stranded behind a missing head."""
        found = self._prefix_offload_keys(
            request, num_computed_tokens + num_hit_tokens
        )
        if found is None:
            return
        tokens_per_chunk, keys = found
        # The prompt's last token is never a hit; ignore a trailing one-chunk gap.
        if len(keys) < 2:
            return
        self.wb_counters["lookup_partial"] += 1
        if self._raiden_manager.count_resident_prefix(keys[-1:]):
            self.wb_counters["lookup_stale_head"] += 1
            self.wb_counters["lookup_stale_head_tokens"] += (
                len(keys) * tokens_per_chunk
            )

    def request_finished(self, request: Request, *args, **kwargs):
        traced = getattr(self, "_traced_req_ids", None)
        if traced:
            traced.discard(request.request_id)
        if self._lru_refresh_on_finish:
            self._refresh_chain(request.request_id)
        elif tpu_envs.VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH and self._write_back is None:
            # Write-back refreshes at the flush instead (`_touch_on_flush`):
            # a held chain is device-resident, and refreshing it now would put
            # host duplicates of live chains ahead of idle conversations'.
            self._refresh_chain(request.request_id)
        return super().request_finished(request, *args, **kwargs)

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
            keys = (
                group_state.offload_keys[self._store_chunk_min : self._store_chunk_max]
                if self._has_store_chunk_range()
                else group_state.offload_keys
            )
            if keys:
                self._raiden_manager.refresh_resident(keys)

    def _touch_on_flush(self, req_id: str) -> None:
        """VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH in write-back mode: refresh a held
        request's resident chain as its store is flushed, so its head is not
        left older on the host than the tail chunks this flush stores. (With
        TPU_RAIDEN_LRU_REFRESH=2 the finish already refreshed it.)"""
        if tpu_envs.VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH and not self._lru_refresh_on_finish:
            self._refresh_chain(req_id)

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """Prompt tokens past `num_local_tokens` resident in the host store.

        Side-effect free (see `ExternalPrefixProbe`). Prefix groups only: if a
        sliding-window group is offloaded the estimate is 0, since its hit is
        a suffix window that this probe does not model.
        """
        if request.skip_reading_prefix_cache:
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
            keys = (
                make_offload_key(block_hashes[idx], group_config.group_idx)
                for idx in range(
                    (start_chunk + 1) * hashes_per_chunk - 1,
                    len(block_hashes),
                    hashes_per_chunk,
                )
            )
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
        urgent_reqs: set[str] | frozenset[str] = frozenset(),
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

        `reallocated` (TPU_RAIDEN_STAGED_RESCUE): this step's fresh blocks;
        the flush then cancels only parts that lose data
        (`StagedTransferScheduler.flush`), so a late store that does not fit
        the free rows as a whole still packs the parts that do.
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
                remote_slices=src_spec.remote_slices,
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
        if self._staged is not None:
            # eager_load_refill (else a no-op): rows the acks above gave back
            # go to queued loads now, not at the next build_connector_meta.
            self._staged.refill()
        super().update_connector_output(connector_output)


class TPURaidenOffloadingConnector(OffloadingConnector):
    """Top-level facade connector for the store-backed (V2) raiden KV offload path."""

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

    _early_unpack: bool = False
    _staging_ran_for: RaidenOffloadingConnectorMetadata | None = None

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
        self._skip_draft_kv = spec.skip_draft_kv
        self._staging_blocks = spec.staging_blocks
        # eager_load_refill: unpack landed loads in start_load_kv, before the
        # step's forward, instead of after it in get_transfer_results.
        self._early_unpack = bool(spec.eager_load_refill)
        self._staging_ran_for: RaidenOffloadingConnectorMetadata | None = None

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

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        """Forward vLLM's standard Scheduler block-pool binding to write-back.

        Stock Scheduler (and MultiConnector) bind the pool through
        ``bind_kv_cache_manager -> bind_gpu_block_pool`` without invoking the
        TPU-only ``EvictionAwareConnector.attach_block_pool`` hook; without
        this, per-block write-back sees ``_block_pool is None`` and stores
        zero chunks.
        """
        self.attach_block_pool(gpu_block_pool)

    def attach_block_pool(self, block_pool) -> None:
        """`EvictionAwareConnector`: hand the block pool to the scheduler side
        (write-back reads its free queue)."""
        if self.connector_scheduler is not None:
            self.connector_scheduler.attach_block_pool(block_pool)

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

        # skip_draft_kv: the drafter's arrays stay out of the host store (the
        # spec already sized the host pool without them).
        skipped_layers = (
            draft_kv_layer_names(kv_cache_config)
            if getattr(self, "_skip_draft_kv", False)
            else set()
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

        if getattr(self, "_staging_blocks", 0):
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
            for _ in offloading_config_module.get_offloading_group_ids(
                self.connector_worker.kv_cache_config
            )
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

        Enqueued after this step's forward (with eager_load_refill: before
        it, from start_load_kv) and before this step echoes the loads
        finished, so each request's first forward, in a later step, runs
        behind its unpack. The rows go back to the scheduler only once the
        unpack's event retires on every rank.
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
        if (
            self._early_unpack
            and isinstance(meta, RaidenOffloadingConnectorMetadata)
            and meta.staging_unpacks
        ):
            # eager_load_refill: unpack now, after the late-store packs (an
            # unpack may write blocks those packs read) and before this
            # step's forward. The forward never touches these blocks: their
            # request is still waiting for its load, and is echoed finished
            # only in this step. The unpack's event then usually retires by
            # this step's get_transfer_results (which runs after the previous
            # forward is proven done), so the rows return a step earlier.
            self._run_staging(meta)
            self._staging_ran_for = meta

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

        if self._staging_ran_for is not meta:
            self._run_staging(meta)
        self._staging_ran_for = None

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
        unpacked_jobs = getattr(self, "_unpacked_jobs", {})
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
