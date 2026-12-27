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
from collections.abc import Collection, Iterable, Mapping
from copy import copy as shallow_copy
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
from vllm_torchtpu.offload.partitioned_manager import (
    PartitionedRaidenManager,
    PartitionedStagedScheduler,
)
from vllm_torchtpu.offload.raiden_staging import (
    StagedStepOutput,
    StagedTransferScheduler,
    StagingBuffer,
    kv_cache_config_leaves,
    layout_from_tensors,
    padded_row_bytes,
    pipeline_offload_row_bytes,
    staging_hbm_reserve_bytes,
)
from vllm_torchtpu.offload.raiden_store import (
    AdmissionOp,
    RaidenLoadStoreSpec,
    RaidenOffloadingManager,
    TPURaidenStoreOffloadingSpec,
    draft_kv_layer_names,
)
from vllm_torchtpu.offload.staging_channel import (
    StagingSideChannel,
    UnpackRecord,
    channel_name,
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


def _flat_block_ids(block_ids: Any) -> list[int]:
    """A request's block ids as one list: vLLM ships one list per KV cache
    group (all from one block pool), or a flat list."""
    if not block_ids:
        return []
    if isinstance(block_ids[0], (list, tuple)):
        return [int(b) for group in block_ids for b in group]
    return [int(b) for b in block_ids]


def _draft_window_veto(blocks: Any) -> bool:
    """staging_gate_last_use: a part keeps its allocation gate when any of
    its blocks has a draft side slot (`core.draft_window`), whose map the
    workers apply per step."""
    from vllm_torchtpu.core import draft_window

    pool = draft_window.pool()
    return pool is not None and any(pool.is_valid(int(b)) for b in blocks)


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
    # staging_same_step_ack: this step runs a forward, so a worker that
    # unpacks `staging_unpacks` before it (start_load_kv) acks them in this
    # step's output instead of waiting for the unpack event to retire.
    staging_unpacks_step_ack: bool = False
    # staging_side_channel: the shared-memory segment the scheduler posts
    # landed loads' unpacks to (None: off), and this step's index, which a
    # worker compares with each record's gate (`staging_channel`).
    staging_channel: str | None = None
    staging_step: int = 0
    # Partitioned offload (`partitioned_manager`): part id -> the rank whose
    # staging rows and pool blocks it packs or unpacks; the other ranks only
    # ack it. Empty: every rank packs and unpacks every part.
    staging_partitions: dict[int, int] = field(default_factory=dict)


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
    # 1 (default) turns it off; the mixed-mode AgentX recipe measured 2.
    store_ahead_factor: int = 1
    # Per-block only: hold a host load back to a later step once the loads
    # this step already took `window_blocks` fresh blocks (`_wb_defer_load`).
    defer_loads: bool = False
    # Per-block only: victim store. The window never stores ahead; a held
    # chunk is stored only in the step HBM reallocates one of its blocks
    # (`late_store`), so the host holds what HBM no longer holds instead of
    # a copy of the blocks nearest the free-queue head. Implies
    # `late_store` and `hold_all_chunks`. Also set by the connector-level
    # key `victim_store: true` (one side of a PD pair only). Default off.
    victim: bool = False
    # Per-block late_store only: store every held block the pool hands out
    # fresh this step, not only those the scheduler output lists. A request
    # that loads from the host waits for its load outside the scheduler output
    # (WAITING_FOR_REMOTE_KVS), so the blocks HBM reallocates for the load's
    # destination are otherwise never stored: their chunks are lost whenever
    # the window did not store them first, which with `victim` is always.
    # Default off.
    late_store_all_fresh: bool = False
    # Per-block only: exclusive host tier. `victim` plus
    # `late_store_all_fresh`: the host gets a chunk exactly when HBM evicts it
    # (none is lost to a host load's reallocation) and never earlier, so it
    # holds no copy of a chunk HBM still holds, except chains it served
    # itself (a load leaves its copy resident unless the connector key
    # `exclusive_restore` evicts it, with a Raiden build that has `evict`).
    # Implies `late_store` and `hold_all_chunks`. Also set by the
    # connector-level key `exclusive_host_tier: true` (one side of a PD pair
    # only, as `victim_store`). Default off.
    exclusive: bool = False
    # Victim / exclusive only: also store, ahead of reallocation, the held
    # chunks not yet on the host among the first `victim_ahead_blocks` blocks
    # of the free queue (the next ones HBM reuses; with reuse-aware eviction's
    # DRAM-loaded-first order, the blocks a host load brought back). Their
    # stores then take the fenced path a step or more before the block is
    # handed out, instead of an urgent late store that is cancelled when no
    # staging row is free. Resident chunks are left alone (no refresh).
    # 0 (default) keeps the pure victim store.
    victim_ahead_blocks: int = 0

    @classmethod
    def from_extra_config(cls, extra_config: Mapping) -> WriteBackPolicy | None:
        """``None`` for the default write-through policy."""
        policy = extra_config.get("store_policy")
        if policy is None or policy == "write_through":
            for key in ("victim_store", "exclusive_host_tier"):
                if extra_config.get(key):
                    raise ValueError(f"{key} needs a write_back store_policy")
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
        if extra_config.get("exclusive_host_tier"):
            written = dataclasses.replace(written, exclusive=True)
        if written.exclusive or written.victim or extra_config.get("victim_store"):
            if written.granularity != "block":
                raise ValueError(
                    f"store_policy victim / exclusive needs granularity 'block': "
                    f"{policy!r}"
                )
            written = dataclasses.replace(
                written,
                victim=True,
                late_store=True,
                hold_all_chunks=True,
                late_store_all_fresh=written.late_store_all_fresh or written.exclusive,
            )
        if written.victim_ahead_blocks < 0 or (
            written.victim_ahead_blocks and not written.victim
        ):
            raise ValueError(
                f"store_policy victim_ahead_blocks needs victim / exclusive and "
                f"must be >= 0: {policy!r}"
            )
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
        if written.late_store_all_fresh and not written.late_store:
            raise ValueError(
                f"store_policy late_store_all_fresh needs late_store: {policy!r}"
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


def _draft_block_hash(blocks: Any, block_id: int) -> Any:
    """The vLLM block hash of a pool block (`Request.block_hashes` entry),
    None when unknown."""
    if blocks is None or not 0 <= block_id < len(blocks):
        return None
    key = blocks[block_id].block_hash
    if key is None:
        return None
    from vllm.v1.core.kv_cache_utils import get_block_hash

    return get_block_hash(key)


def _free_queues(block_pool) -> list:
    """The pool's free queues: one per partition for a request-owned pool
    (`partitioned_block_pool._PartitionedQueue.queues`), else the one."""
    queue = block_pool.free_block_queue
    return list(getattr(queue, "queues", None) or (queue,))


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
    # Unstaged unless the connector config asks for staging
    # (class default also covers instances built without __init__).
    _staged: StagedTransferScheduler | None = None
    # staging_same_step_ack (class default for instances built without
    # __init__): unpacks shipped in a step with a forward are acked with it.
    _same_step_ack = False
    # staging_side_channel (class default for instances built without
    # __init__): the unpack ring and the index of the last built step.
    _channel: StagingSideChannel | None = None
    _channel_step = 0
    # staging_sched_finish (class default for instances built without
    # __init__): the scheduler reports finished host loads itself.
    _sched_finish = False
    # staging_gate_last_use (class default for instances built without
    # __init__): request id -> its block ids, kept from the scheduler outputs
    # (None: off).
    _gl_req_blocks: dict[str, list[int]] | None = None

    def __init__(
        self,
        spec: TPURaidenStoreOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(spec, vllm_config, kv_cache_config)
        assert isinstance(
            self.manager, (RaidenOffloadingManager, PartitionedRaidenManager)
        )
        # Partitioned (one store per kv_rank_partitions owner): the manager
        # routes by owner and translates engine block ids to owner-local ones.
        self._raiden_manager: Any = self.manager
        self._skip_draft_kv = bool(getattr(spec, "skip_draft_kv", False))
        if isinstance(self.manager, PartitionedRaidenManager):
            from vllm_torchtpu.offload.partitioned_manager import tier_assign_enabled

            self._tier_assign = tier_assign_enabled(vllm_config)
            logger.info(
                "TPURaidenOffloadingConnector: partitioned offload: %d stores "
                "(one per kv_rank_partitions owner) of %d owner-local blocks; "
                "%s; tier-aware owner assign %s",
                self.manager.partitions,
                self.manager.blocks_per_partition,
                (
                    "own store, then other partitions' stores (cross-partition "
                    "REMOTE), then P"
                    if getattr(spec, "cross_partition", False)
                    else "owner-only hits"
                ),
                "on" if self._tier_assign else "off",
            )
        self._fence_pending: dict[int, _ParkedStore] = {}
        extra_config = getattr(spec, "extra_config", None) or {}
        self._write_back = WriteBackPolicy.from_extra_config(extra_config)
        if self._write_back is not None and (
            self._write_back.victim or self._write_back.late_store_all_fresh
        ):
            logger.info(
                "KV write-back: victim store %s, late store of every fresh held "
                "block %s, exclusive %s (%s)",
                "on" if self._write_back.victim else "off",
                "on" if self._write_back.late_store_all_fresh else "off",
                "on" if self._write_back.exclusive else "off",
                self._write_back,
            )
        # How deep into the oldest free blocks an allocation of n blocks may
        # look for consecutive ids (`contiguous_alloc`); <= 1 turns it off.
        self._contiguous_alloc_scan_factor = int(
            extra_config.get("contiguous_alloc_scan_factor", 3)
        )
        # Seconds a request may wait on a pending lookup (a key whose host
        # store is in flight or queued) before a pending key counts as a miss:
        # the request then loads the ready prefix and recomputes the rest
        # instead of being skipped every step. 0 (default) = always wait.
        _lp_wait_raw = extra_config.get("lookup_pending_max_wait_s", None)
        if _lp_wait_raw is None:
            _lp_env = os.environ.get(
                "VLLM_TPU_LOOKUP_PENDING_MAX_WAIT_S", ""
            ).strip()
            _lp_wait_raw = float(_lp_env) if _lp_env else 0.0
        self._lookup_pending_max_wait_s = max(0.0, float(_lp_wait_raw))
        if self._lookup_pending_max_wait_s > 0:
            self._wrap_lookup_pending_expiry()
        # Write-back state: finished requests whose chunks are not stored yet
        # (their finish is deferred), the blocks each one would store, and
        # each such block's owners (shared prefix blocks have several).
        self._block_pool = None
        self._wb_blocks: OrderedDict[str, set[int]] = OrderedDict()
        self._wb_owners: dict[int, set[str]] = {}
        # Held blocks behind the window whose chunks were found on the host.
        self._wb_ahead_resident: set[int] = set()
        self.wb_counters: Counter[str] = Counter()
        self._lookup_pending_since: dict[str, float] = {}
        self._lookup_pending_waits: list[float] = []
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
            def make_staged(manager):
                return StagedTransferScheduler(
                    manager,
                    staging_blocks,
                    self.config.num_workers,
                    row_bytes=row_bytes,
                    store_reserve=tpu_envs.TPU_RAIDEN_STAGING_STORE_RESERVE,
                    rescue_split=self._staged_rescue
                    and bool(tpu_envs.TPU_RAIDEN_STAGED_RESCUE_SPLIT),
                    load_stats_interval_s=getattr(spec, "load_stats_interval_s", 0.0),
                    load_rows=getattr(spec, "load_rows", 0),
                    eager_load_refill=getattr(spec, "eager_load_refill", False),
                    store_reserve_rows=getattr(spec, "store_reserve_rows", 0),
                    urgent_partial_head_first=bool(
                        tpu_envs.VLLM_TPU_STAGED_URGENT_PARTIAL_HEAD_FIRST
                    ),
                    urgent_borrow_load_rows=getattr(
                        spec, "urgent_borrow_load_rows", 0
                    ),
                )

            if isinstance(self._raiden_manager, PartitionedRaidenManager):
                # One set of rows per rank, each driven by its partition's
                # store.
                self._staged = PartitionedStagedScheduler(
                    self._raiden_manager, make_staged
                )
            else:
                self._staged = make_staged(self._raiden_manager)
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
            self._same_step_ack = bool(getattr(spec, "same_step_ack", False))
            if self._same_step_ack:
                logger.info(
                    "TPURaidenOffloadingConnector: staging_same_step_ack on: "
                    "a landed load's unpack is acked in the output of the step "
                    "whose forward it precedes"
                )
            if getattr(spec, "side_channel", False):
                if isinstance(self._raiden_manager, PartitionedRaidenManager):
                    # The channel's records carry owner-local blocks without
                    # their partition; the workers could not pick their own.
                    raise ValueError(
                        "TPURaidenOffloadingConnector: staging_side_channel "
                        "is not supported with kv_offload_partitioned"
                    )
                self._channel = StagingSideChannel.create(
                    channel_name(
                        str(getattr(spec, "raiden_job_name", "vllm-offload")),
                        int(getattr(spec, "dp_rank", 0) or 0),
                    ),
                    self.config.num_workers,
                    cap=self._staged.max_part_rows,
                )
                self._staged.attach_channel(self._channel)
                logger.info(
                    "TPURaidenOffloadingConnector: staging_side_channel on: "
                    "unpacks of landed loads go to the workers, and their acks "
                    "come back, through shared memory %s (%d workers, %d "
                    "slots of <= %d rows); a load is echoed finished once "
                    "every worker's unpack retired",
                    self._channel.name,
                    self._channel.num_workers,
                    self._channel.slots,
                    self._channel.cap,
                )
            if getattr(spec, "gate_last_use", False):
                self._gl_enable()
            if getattr(spec, "sched_finish", False):
                self._sf_enable()
        self._excl_restore = bool(extra_config.get("exclusive_restore", False))
        if self._excl_restore:
            # Evict on load: a landed load's host copy goes once its base job
            # finished (every rank's unpack retired), so the host tier holds
            # only HBM victims. Staging orders the unpack after every earlier
            # device use of the destination blocks (staging_channel), which an
            # unstaged load would need a fence for.
            if self._write_back is None or not self._write_back.exclusive:
                raise ValueError(
                    "exclusive_restore needs exclusive_host_tier (a write_back "
                    "store_policy with granularity 'block')"
                )
            if not staging_blocks or isinstance(
                self._raiden_manager, PartitionedRaidenManager
            ):
                raise ValueError(
                    "exclusive_restore needs staged offload (staging_blocks > 0) "
                    "without kv_offload_partitioned"
                )
            self._raiden_manager.set_exclusive_restore(True)
            logger.info(
                "KV write-back: exclusive restore on (a landed load's host "
                "entries are evicted when its job finishes)"
            )

    def shutdown(self) -> None:
        channel = self._channel
        if channel is not None:
            self._channel = None
            channel.close(unlink=True)
        super().shutdown()

    def attach_block_pool(self, block_pool) -> None:
        """`EvictionAwareConnector`: the scheduler's block pool, whose free
        queue tells write-back which finished requests near eviction. Its
        fresh blocks come out as consecutive runs (`contiguous_alloc`)."""
        self._block_pool = block_pool
        if isinstance(self._raiden_manager, PartitionedRaidenManager):
            self._bind_partitioned_pool(block_pool)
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

    _tier_assign = False

    def _bind_partitioned_pool(self, block_pool) -> None:
        """Partitioned offload: owners come from the request-owned block pool
        (vLLM's own bind hands over the stock pool first; the prefix-aware
        scheduler then attaches the partitioned one). With
        `kv_offload_tier_assign` the pool's owner choice also counts each
        store's resident prefix (A2)."""
        from vllm_torchtpu.core.partitioned_block_pool import PartitionedBlockPool

        if not isinstance(block_pool, PartitionedBlockPool):
            return
        manager = self._raiden_manager
        manager.bind_pool(block_pool)
        if self._tier_assign:
            block_pool.host_prefix_hit = (
                lambda p, request, local: self._store_prefix_tokens(p, request, local)
            )
            block_pool.host_prefix_hits_batch = (
                lambda parts_locals, request: self._store_prefix_tokens_batch(
                    parts_locals, request
                )
            )
        if self._tier_assign or getattr(self, "_cross_partition", False):
            # Rotate tied partitions round-robin (normalizing p0's null block)
            # so cold Turn-1 writes fill all P host DRAM stores uniformly
            # instead of hammering 1-2 lowest-index partitions.
            block_pool.round_robin_tiebreak = True

    def _store_prefix_tokens(self, partition: int, request: Request, local: int) -> int:
        """Prompt tokens past ``local`` resident in ``partition``'s store
        (`peek_external_prefix_tokens` for a given store)."""
        if getattr(request, "skip_reading_prefix_cache", False):
            return 0
        found = self._prefix_offload_keys(request, local)
        if found is None:
            return 0
        tokens_per_chunk, keys = found
        start = local // tokens_per_chunk * tokens_per_chunk
        end = start + self._raiden_manager.resident_prefix_tokens(
            partition, keys, tokens_per_chunk
        )
        return max(0, min(end, max(request.num_tokens - 1, 0)) - local)

    def _store_prefix_tokens_batch(
        self, parts_locals: list[tuple[int, int]], request: Request
    ) -> dict[int, int]:
        """Batched `_store_prefix_tokens` across candidate partitions: caches
        `_prefix_offload_keys` by chunk offset (all partitions with `local == 0`
        share one key list) and probes all out-of-process partition stores in
        one parallel round trip."""
        if not parts_locals or getattr(request, "skip_reading_prefix_cache", False):
            return {}
        mgr = self._raiden_manager
        if not hasattr(mgr, "resident_prefix_tokens_batch"):
            return {
                p: self._store_prefix_tokens(p, request, local)
                for p, local in parts_locals
            }
        # Resolve chunk size from first valid prefix group.
        key_cache: dict[int, tuple[int, list] | None] = {}
        part_keys: dict[int, list] = {}
        part_meta: dict[int, tuple[int, int]] = {}
        tokens_per_chunk = 0
        for p, local in parts_locals:
            if local not in key_cache:
                key_cache[local] = self._prefix_offload_keys(request, local)
            found = key_cache[local]
            if found is None:
                continue
            tpc, keys = found
            tokens_per_chunk = tpc
            part_keys[p] = keys
            part_meta[p] = (local, (local // tpc) * tpc)
        if not part_keys or tokens_per_chunk <= 0:
            return {}
        raw = mgr.resident_prefix_tokens_batch(part_keys, tokens_per_chunk)
        cap = max(request.num_tokens - 1, 0)
        return {
            p: max(0, min(start + raw.get(p, 0), cap) - local)
            for p, (local, start) in part_meta.items()
        }

    def _mgr(self, req_id: str):
        """The Raiden manager serving ``req_id``: the one store, or under
        partitioned offload its owner's (None before it has an owner)."""
        manager = self._raiden_manager
        if isinstance(manager, PartitionedRaidenManager):
            return manager.for_request(req_id)
        return manager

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
                    self.wb_counters["hitflush_skipped_parked_keys"] += len(parked.keys)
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
        local_prefix = self.__dict__.get("_req_local_prefix_tokens")
        if local_prefix is not None:
            local_prefix.pop(req_id, None)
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
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            # Only blocks of keyed (full) chunks can be stored; the partial
            # tail block has no hash, so the pool reuses it first.
            start = (
                0 if hold_all else group_state.next_stored_chunk_idx * blocks_per_chunk
            )
            num_chunks = len(group_state.offload_keys)
            if prompt_only:
                num_chunks = min(
                    num_chunks,
                    req_status.req.num_prompt_tokens // group_config.tokens_per_chunk,
                )
            end = num_chunks * blocks_per_chunk
            blocks.update(b for b in group_state.block_ids[start:end] if b != 0)
        if not blocks:
            return False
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
        # One window per free queue: a request-owned pool evicts each
        # partition from its own queue.
        out: dict[str, None] = {}
        for queue in _free_queues(self._block_pool):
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
            out.update(dict.fromkeys(list(picked)[: policy.max_requests_per_step]))
        return list(out)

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
        self._log_lookup_pending()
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
            if self._write_back.late_store_all_fresh:
                logger.info(
                    "KV write-back late stores: %d holders, %d jobs; %d held "
                    "blocks reallocated outside the scheduler output (host-load "
                    "destinations) stored before reuse",
                    c["late_store_requests"],
                    c["late_store_jobs"],
                    c["late_store_unlisted_blocks"],
                )
            if getattr(self, "_excl_restore", False):
                x = self._raiden_manager.excl_stats()
                kept_dlf_fn = getattr(self._raiden_manager, "excl_kept_dlf", None)
                kept_dlf = kept_dlf_fn() if kept_dlf_fn is not None else 0
                logger.info(
                    "KV write-back exclusive restore (cumulative): %d evict calls, "
                    "%d host entries asked, %d evicted (pinned skipped: asked - "
                    "evicted), %d kept for failed loads, %d kept for DLF loads, "
                    "%d loads pending | adaptive DLF: marked=%d promoted=%d "
                    "staging_defer=%d",
                    x["calls"],
                    x["asked"],
                    x["evicted"],
                    x["abandoned"],
                    kept_dlf,
                    x["pending"],
                    c["dlf_marked_reqs"],
                    c["dlf_promoted_reqs"],
                    c["deferred_loads_staging"],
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
                    f"{k[len('miss8k_') :]}={c[k]}/{c['miss8k_tok_' + k[len('miss8k_') :]]}"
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
        local_prefix = self.__dict__.get("_req_local_prefix_tokens")
        if local_prefix is not None:
            local_prefix.pop(req_id, None)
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
        if policy.victim and not policy.victim_ahead_blocks:
            # Victim store: nothing is stored before HBM reallocates it.
            return picked, ahead
        self.wb_counters["window_scans"] += 1
        if not self._wb_owners:
            return picked, ahead
        # Walks the whole window (and the ahead windows): keep it to locals.
        holders_of = self._wb_owners.get
        skip = self._wb_ahead_resident
        if policy.victim:
            # Victim ahead: no window, only the not-yet-stored chunks of the
            # next `victim_ahead_blocks` blocks (`_wb_store_ahead` filters).
            for queue in _free_queues(self._block_pool):
                tail = queue.fake_free_list_tail
                block = queue.fake_free_list_head.next_free_block
                for _ in range(policy.victim_ahead_blocks):
                    if block is None or block is tail:
                        break
                    bid = block.block_id
                    if bid not in skip:
                        for req_id in holders_of(bid) or ():
                            ahead.setdefault(req_id, set()).add(bid)
                    block = block.next_free_block
            return picked, ahead
        window = policy.window_blocks
        # One window per free queue (a request-owned pool has one per
        # partition).
        for queue in _free_queues(self._block_pool):
            tail = queue.fake_free_list_tail
            block = queue.fake_free_list_head.next_free_block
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
        if not ahead:
            return {}
        bpc = self.config.blocks_per_chunk
        out: dict[str, set[int]] = {}
        rmgr = self._raiden_manager
        if isinstance(rmgr, PartitionedRaidenManager) and hasattr(
            rmgr, "keys_to_store_batch"
        ):
            entries: list[tuple[str, int, Any, set[int], dict[Any, int]]] = []
            keys_by_part: dict[int, set] = {}
            for req_id, bids in ahead.items():
                req_status = self._req_status.get(req_id)
                if req_status is None:
                    continue
                owner = rmgr.owner(req_id)
                if owner is None:
                    continue
                for group_state in req_status.group_states:
                    block_ids = group_state.block_ids
                    chunk_of = {
                        group_state.offload_keys[i // bpc]: i // bpc
                        for i, b in enumerate(block_ids)
                        if b in bids and i // bpc < len(group_state.offload_keys)
                    }
                    if not chunk_of:
                        continue
                    entries.append((req_id, owner, group_state, bids, chunk_of))
                    keys_by_part.setdefault(owner, set()).update(chunk_of)
            if not entries:
                return out
            to_store_by_part = rmgr.keys_to_store_batch(
                {p: list(ks) for p, ks in keys_by_part.items()}
            )
            for req_id, owner, group_state, bids, chunk_of in entries:
                block_ids = group_state.block_ids
                to_store = to_store_by_part.get(owner, ())
                for key, ci in chunk_of.items():
                    chunk = {
                        b for b in block_ids[ci * bpc : (ci + 1) * bpc] if b != 0
                    } & bids
                    if key in to_store:
                        out.setdefault(req_id, set()).update(chunk)
                    else:
                        self._wb_ahead_resident.update(chunk)
            return out
        for req_id, bids in ahead.items():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            for group_state in req_status.group_states:
                block_ids = group_state.block_ids
                chunk_of = {
                    group_state.offload_keys[i // bpc]: i // bpc
                    for i, b in enumerate(block_ids)
                    if b in bids and i // bpc < len(group_state.offload_keys)
                }
                manager = self._mgr(req_id)
                to_store = (
                    manager.keys_to_store(list(chunk_of))
                    if manager is not None
                    else set()
                )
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
        gone = reused
        if policy is not None and policy.late_store and fresh:
            # Reallocated this step before the window reached them: store now.
            # Holders registered this step are skipped (their last forward may
            # not have been fenced yet).
            new_holders = finished - passed
            realloc = reused & fresh
            if policy.late_store_all_fresh:
                # Also the held blocks the scheduler output does not list: a
                # host load's destination blocks (its request waits outside
                # the output) lose their old contents just the same.
                unlisted = (fresh & self._wb_owners.keys()) - reused
                if unlisted:
                    c["late_store_unlisted_blocks"] += len(unlisted)
                    realloc |= unlisted
                    gone = reused | unlisted
            for bid in realloc:
                for req_id in self._wb_owners.get(bid, ()):
                    if req_id in new_holders:
                        continue
                    picked.setdefault(req_id, set()).add(bid)
                    urgent.add(req_id)
            c["late_store_requests"] += len(urgent)
        release = self._wb_forget_blocks(gone - set().union(*picked.values()))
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
        for req_id in getattr(self, "_wb_to_release", ()) or ():
            if req_id not in self._wb_blocks or not self._wb_blocks[req_id]:
                self._wb_release(req_id)
        self._wb_to_release = set()
        return meta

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
        sched_output = scheduler_output
        self._wb_step_load_blocks = 0
        if self._write_back is not None and self._write_back.per_block:
            scheduler_output = self._write_back_output_blocks(scheduler_output)
            meta = self._wb_build_partial(scheduler_output)
        else:
            if self._write_back is not None:
                scheduler_output = self._write_back_output(scheduler_output)
            meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        self._draft_window_note_stores(meta)
        urgent_reqs = getattr(self, "_wb_urgent", None) or set()
        self._wb_urgent = set()
        if self._staged is not None:
            return self._build_staged_meta(
                meta,
                self._staged,
                urgent_reqs,
                reallocated=reallocated,
                forward=(
                    self._same_step_ack
                    and scheduler_output.total_num_scheduled_tokens > 0
                ),
                scheduler_output=sched_output,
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
                # submit now (no fence needed for old contents) so the flush
                # below drains the save before the forward overwrites them.
                manager.submit_store_job(job_id, dst_spec.keys, device_block_ids)
                self.wb_counters["late_store_jobs"] += 1
                late_ids.add(job_id)
                continue
            self._fence_pending[job_id] = _ParkedStore(
                keys=dst_spec.keys, device_block_ids=device_block_ids
            )
            new_fence_ids.add(job_id)

        # late_store_all_fresh: a late store may read a host load's
        # destination blocks, and the load below writes them as soon as it is
        # submitted: drain the late stores first.
        drained_early: list = []
        policy = self._write_back
        if (
            late_ids
            and meta.load_jobs
            and policy is not None
            and policy.late_store_all_fresh
        ):
            drained_early = manager.drain_jobs(late_ids)
        else:
            late_ids = set()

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
            elif job_id not in late_ids and manager.is_job_launched(job_id):
                launched_flush_ids.add(job_id)
        drained: list = list(drained_early)
        if launched_flush_ids:
            drain_start = time.perf_counter()
            drained += manager.drain_jobs(launched_flush_ids)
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
            self._count_partition_load(request, num_external_tokens)
            self._align_load_blocks_to_host_order(request, blocks)
            self._mark_dram_loaded_blocks(request)

    _DLF_HIST_MAX_ENTRIES = 65536

    def _should_promote_dlf_request(self, head_key: Any) -> bool:
        """Adaptive HBM promotion: return True when this chain's leading
        DRAM-loaded key has been loaded repeatedly within
        ``VLLM_TPU_EVICT_DLF_PROMOTE_WINDOW_S`` at least
        ``VLLM_TPU_EVICT_DLF_PROMOTE_HITS`` consecutive times."""
        window_s = float(tpu_envs.VLLM_TPU_EVICT_DLF_PROMOTE_WINDOW_S)
        if window_s <= 0.0 or head_key is None:
            return False
        min_hits = int(tpu_envs.VLLM_TPU_EVICT_DLF_PROMOTE_HITS)
        hist: OrderedDict[Any, tuple[float, int]] = self.__dict__.setdefault(
            "_dlf_load_hist", OrderedDict()
        )
        now = time.monotonic()
        prev = hist.get(head_key)
        if prev is not None and (now - prev[0]) <= window_s:
            streak = prev[1] + 1
        else:
            streak = 0
        hist[head_key] = (now, streak)
        hist.move_to_end(head_key)
        if len(hist) > self._DLF_HIST_MAX_ENTRIES:
            hist.popitem(last=False)
        return streak >= min_hits

    def _mark_dram_loaded_blocks(self, request: Request) -> None:
        """Mark HBM blocks just allocated for a host-DRAM offload load so
        reuse-aware eviction (VLLM_TPU_EVICT_DRAM_LOADED_FIRST /
        VLLM_TPU_EVICT_DRAM_LOADED_COHERENT) evicts them before HBM-native
        prefixes unless reused by a subsequent HBM hit or adaptively promoted.

        With ``VLLM_TPU_EVICT_DRAM_LOADED_COHERENT=1``, registers the request's
        starting DRAM block index so ``free()`` evicts its newly-computed cold
        suffix BEFORE its DRAM-loaded prefix (zero prefix-suffix stranding).
        With ``VLLM_TPU_SELECTIVE_EXCLUSIVE_RESTORE=1``, DLF-marked loads keep
        their host copy in DRAM instead of evicting and immediately re-storing."""
        coherent = bool(tpu_envs.VLLM_TPU_EVICT_DRAM_LOADED_COHERENT)
        if not (tpu_envs.VLLM_TPU_EVICT_DRAM_LOADED_FIRST or coherent):
            return
        req_status = self._req_status.get(request.request_id)
        if req_status is None:
            return
        jobs = [
            self._current_batch_load_jobs[job_id]
            for job_id in req_status.transfer_jobs
            if job_id in self._current_batch_load_jobs
        ]
        if not jobs:
            return
        head_key = None
        for job in jobs:
            src_spec = getattr(job, "src_spec", None)
            keys = getattr(src_spec, "keys", None) if src_spec is not None else None
            if keys:
                head_key = keys[0]
                break
        counters = getattr(self, "wb_counters", None)
        if (
            float(tpu_envs.VLLM_TPU_EVICT_DLF_PROMOTE_WINDOW_S) > 0.0
            and TPURaidenOffloadingScheduler._should_promote_dlf_request(
                self, head_key
            )
        ):
            if counters is not None:
                counters["dlf_promoted_reqs"] += 1
            return

        from vllm_torchtpu.core import reuse_aware_eviction

        if counters is not None:
            counters["dlf_marked_reqs"] += 1
        min_start_idx: int | None = None
        for job in jobs:
            reuse_aware_eviction.mark_dram_loaded(
                self._block_pool, job.dst_spec.block_ids
            )
            if coherent:
                indices = getattr(job.dst_spec, "block_indices", None)
                if indices is not None and len(indices) > 0:
                    start_i = int(indices[0])
                    min_start_idx = (
                        start_i
                        if min_start_idx is None
                        else min(min_start_idx, start_i)
                    )
        if coherent:
            reuse_aware_eviction.mark_dram_loaded_request(
                self._block_pool,
                request.request_id,
                0 if min_start_idx is None else min_start_idx,
            )
        if tpu_envs.VLLM_TPU_SELECTIVE_EXCLUSIVE_RESTORE:
            skip_set: set[str] = self.__dict__.setdefault(
                "_dlf_skip_excl_reqs", set()
            )
            skip_set.add(request.request_id)

    def _count_partition_load(self, request: Request, num_tokens: int) -> None:
        """Partitioned offload: count the load's tokens on the owner's
        partition line, split by source (own store, or another partition's
        store through read_remote), in proportion to the keys of each."""
        pool = self._block_pool
        count = getattr(pool, "count_external", None)
        if count is None or not isinstance(self._raiden_manager, PartitionedRaidenManager):
            return
        req_status = self._req_status.get(request.request_id)
        if req_status is None:
            return
        keys = remote = 0
        for job_id in req_status.transfer_jobs:
            job = self._current_batch_load_jobs.get(job_id)
            if job is None or not isinstance(job.src_spec, RaidenLoadStoreSpec):
                continue
            keys += len(job.src_spec.keys)
            remote += job.src_spec.remote_keys
        if not keys:
            return
        remote_tokens = num_tokens * remote // keys
        count(request.request_id, "remote", remote_tokens)
        count(request.request_id, "own", num_tokens - remote_tokens)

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

    def _prefetch_lookups(self, request: Request, num_computed_tokens: int) -> None:
        """Out-of-process partition stores (offload/store_server.py): run the
        owner store's prefix walk in one round trip, so the base class's
        per-key lookups below do not each cost one."""
        manager = self._raiden_manager
        if not isinstance(manager, PartitionedRaidenManager) or not any(
            getattr(m, "remote", False) for m in manager.managers
        ):
            return
        if getattr(request, "skip_reading_prefix_cache", False):
            return
        found = self._prefix_offload_keys(request, num_computed_tokens)
        if found is not None and found[1]:
            manager.prefetch_lookups(request.request_id, found[1])

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int, *args, **kwargs
    ):
        self._prefetch_lookups(request, num_computed_tokens)
        args, kwargs = self._draft_window_host_cap(
            request, num_computed_tokens, args, kwargs
        )
        result = super().get_num_new_matched_tokens(
            request, num_computed_tokens, *args, **kwargs
        )
        req_id = getattr(request, "request_id", None)
        if req_id is not None:
            local_prefix = self.__dict__.setdefault("_req_local_prefix_tokens", {})
            local_prefix[req_id] = int(num_computed_tokens)
            if len(local_prefix) > 2 * len(self._req_status) + 256:
                for stale in [r for r in local_prefix if r not in self._req_status and r != req_id]:
                    del local_prefix[stale]
            self._note_lookup_pending(req_id, result[0])
        if result[0] and self._wb_defer_load(result[0]):
            return None, False
        if self._offload_stats and result[0] is not None:
            self._count_stale_head(request, num_computed_tokens, result[0])
        if self._loss_trace and result[0] is not None:
            self._trace_miss(request, num_computed_tokens, result[0])
        return result

    def _note_lookup_pending(self, req_id: str, num_hit_tokens: int | None) -> None:
        """Pending-lookup probe: how long a request waits on a lookup that
        answers "not ready" (HIT_PENDING on a host store in flight or queued,
        or an in-flight transfer). Starts at the first None, ends at the first
        answer. Logged with the write-back line."""
        pend = self.__dict__.setdefault("_lookup_pending_since", {})
        if num_hit_tokens is None:
            if req_id not in pend:
                pend[req_id] = time.monotonic()
            self.wb_counters["lookup_pending_calls"] += 1
        elif req_id in pend:
            self.__dict__.setdefault("_lookup_pending_waits", []).append(
                time.monotonic() - pend.pop(req_id)
            )

    def _wrap_lookup_pending_expiry(self) -> None:
        """Answer MISS instead of HIT_PENDING for a request that has waited
        ``lookup_pending_max_wait_s`` since its first pending lookup. The
        upstream lookup stops at the first miss, so the hit becomes the ready
        prefix in front of the pending key."""
        from vllm.v1.kv_offload.base import LookupResult

        manager = self.manager
        inner = manager.lookup
        max_wait = self._lookup_pending_max_wait_s

        def lookup(key, req_context):
            result = inner(key, req_context)
            if result is LookupResult.HIT_PENDING:
                since = self.__dict__.get("_lookup_pending_since", {}).get(
                    req_context.req_id
                )
                if since is not None and time.monotonic() - since >= max_wait:
                    self.wb_counters["lookup_pending_expired"] += 1
                    return LookupResult.MISS
            return result

        manager.lookup = lookup
        logger.info(
            "Raiden lookup: a pending key counts as a miss after %.2f s "
            "(lookup_pending_max_wait_s)",
            max_wait,
        )

    def _log_lookup_pending(self) -> None:
        waits = sorted(getattr(self, "_lookup_pending_waits", ()))
        self._lookup_pending_waits = []
        now = time.monotonic()
        open_waits = sorted(
            now - t for t in getattr(self, "_lookup_pending_since", {}).values()
        )
        q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))] if v else 0.0
        logger.info(
            "Raiden lookup pending: %d calls, %d resolved wait s p50 %.2f p90 "
            "%.2f p99 %.2f max %.2f sum %.1f | %d still pending, oldest %.2f s "
            "| %d pending keys expired to miss",
            self.wb_counters["lookup_pending_calls"],
            len(waits),
            q(waits, 0.5),
            q(waits, 0.9),
            q(waits, 0.99),
            waits[-1] if waits else 0.0,
            sum(waits),
            len(open_waits),
            open_waits[-1] if open_waits else 0.0,
            self.wb_counters["lookup_pending_expired"],
        )

    def _draft_window_host_cap(
        self, request: Request, num_computed_tokens: int, args: tuple, kwargs: dict
    ) -> tuple[tuple, dict]:
        """pp_draft_kv_window: a host load may extend the hit only up to the
        first window block whose host copy lacks its real draft
        (`DraftWindowPool.cap_host`), passed as `max_num_new_tokens`."""
        from vllm_torchtpu.core import draft_window

        window = draft_window.pool()
        if window is None:
            return args, kwargs
        cap = window.cap_host(
            request.num_prompt_tokens, num_computed_tokens, request.block_hashes
        )
        if cap is None:
            return args, kwargs
        if args:
            given = args[0]
            args = (cap if given is None else min(int(given), cap), *args[1:])
        else:
            given = kwargs.get("max_num_new_tokens")
            kwargs = {
                **kwargs,
                "max_num_new_tokens": cap if given is None else min(int(given), cap),
            }
        return args, kwargs

    def _draft_window_note_stores(self, meta: OffloadingConnectorMetadata) -> None:
        """pp_draft_kv_window: record whether each stored block's host copy
        gets its real draft (`DraftWindowPool.note_store`), keyed by the
        block's hash (what a later host hit looks up). Without the block pool
        nothing is recorded, so host hits into a window are capped."""
        from vllm_torchtpu.core import draft_window

        window = draft_window.pool()
        if window is None or not meta.store_jobs or getattr(self, "_skip_draft_kv", False):
            return
        blocks = getattr(self._block_pool, "blocks", None)
        for job_id, job in meta.store_jobs.items():
            ids = job.src_spec.block_ids.tolist()
            window.note_store(
                job_id, [(bid, _draft_block_hash(blocks, bid)) for bid in ids]
            )

    def _draft_window_stores_done(self) -> None:
        """Release the slot holds of stores vLLM no longer tracks (finished,
        failed or cancelled)."""
        from vllm_torchtpu.core import draft_window

        window = draft_window.pool()
        if window is None:
            return
        for job_id in window.store_jobs():
            if job_id not in self._jobs:
                window.store_done(job_id)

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
        # Staging-aware non-blocking load backpressure: when staged stores are
        # actively draining (`_store_held > 0`), defer host loads when free
        # store staging rows fall below `min_store_rows` (or when this step's
        # cumulative loads exceed free store rows), preventing urgent store
        # cancellations without ever deadlocking an idle store pool.
        min_store_rows = int(tpu_envs.VLLM_TPU_WB_STAGING_MIN_STORE_ROWS)
        if min_store_rows > 0 and self._staged is not None:
            staged = self._staged
            store_held = getattr(staged, "_store_held", 0)
            store_room_fn = getattr(staged, "_store_room", None)
            if store_held > 0 and store_room_fn is not None:
                avail = store_room_fn()
                if avail < min_store_rows or (
                    taken > 0 and taken + blocks > avail
                ):
                    self.wb_counters["deferred_loads"] += 1
                    self.wb_counters["deferred_loads_staging"] += 1
                    return True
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
        manager = self._mgr(req_id)
        if manager is None:
            return
        event, age, refreshed, stored = manager.explain_missing(found[1][0])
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
        found = self._prefix_offload_keys(request, num_computed_tokens + num_hit_tokens)
        if found is None:
            return
        tokens_per_chunk, keys = found
        # The prompt's last token is never a hit; ignore a trailing one-chunk gap.
        if len(keys) < 2:
            return
        self.wb_counters["lookup_partial"] += 1
        manager = self._raiden_manager
        if isinstance(manager, PartitionedRaidenManager):
            manager = manager.for_request(request.request_id)
        if manager is not None and manager.count_resident_prefix(keys[-1:]):
            self.wb_counters["lookup_stale_head"] += 1
            self.wb_counters["lookup_stale_head_tokens"] += len(keys) * tokens_per_chunk

    def request_finished(self, request: Request, *args, **kwargs):
        pend = getattr(self, "_lookup_pending_since", None)
        if pend:
            pend.pop(request.request_id, None)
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
        if getattr(self, "_write_back", None) is None:
            local_prefix = self.__dict__.get("_req_local_prefix_tokens")
            if local_prefix is not None:
                local_prefix.pop(request.request_id, None)
        return super().request_finished(request, *args, **kwargs)

    def _refresh_chain(self, req_id: str) -> None:
        """Refresh the request's host-resident leading chain, head last
        (`RaidenOffloadingManager.refresh_resident`), eagle groups skipped."""
        req_status = self._req_status.get(req_id)
        if req_status is None:
            return
        manager = self._mgr(req_id)
        if manager is None:
            return
        wb = getattr(self, "_write_back", None)
        exclusive = bool(wb is not None and wb.exclusive)
        local_tokens = (
            self.__dict__.get("_req_local_prefix_tokens", {}).get(req_id, 0)
            if exclusive
            else 0
        )
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            if group_config.is_eagle_group or not group_state.offload_keys:
                continue
            if exclusive:
                tpc = int(getattr(group_config, "tokens_per_chunk", 0) or 0)
                host_start_idx = local_tokens // tpc if tpc > 0 else 0
                manager.refresh_resident(
                    group_state.offload_keys,
                    skip_leading_absent=True,
                    host_start_idx=host_start_idx,
                )
            else:
                manager.refresh_resident(group_state.offload_keys)

    def _touch_on_flush(self, req_id: str) -> None:
        """VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH in write-back mode: refresh a held
        request's resident chain as its store is flushed, so its head is not
        left older on the host than the tail chunks this flush stores. (With
        TPU_RAIDEN_LRU_REFRESH=2 the finish already refreshed it.)"""
        if (
            tpu_envs.VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH
            and not self._lru_refresh_on_finish
        ):
            self._refresh_chain(req_id)
        local_prefix = self.__dict__.get("_req_local_prefix_tokens")
        if local_prefix is not None:
            local_prefix.pop(req_id, None)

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
        manager = self._raiden_manager
        if isinstance(manager, PartitionedRaidenManager):
            # Owner-only hits: the store of the owner the request has or
            # would get now.
            owner = manager.peek_owner(request)
            if owner is None:
                return 0
            manager = manager.managers[owner]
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
            num_chunks = manager.count_resident_prefix(keys)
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
        forward: bool = False,
        scheduler_output: SchedulerOutput | None = None,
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

        `forward`: this step schedules tokens, so every stage runs its
        forward; with staging_same_step_ack the workers then ack this step's
        unpacks in its output (`TPURaidenOffloadingConnector._run_staging`).
        """
        out = StagedStepOutput()
        channel = self._channel
        if channel is not None:
            # Loads added in this build are gated on this step's index.
            self._channel_step += 1
            staged.begin_step(self._channel_step)
            if self._gl_req_blocks is not None and scheduler_output is not None:
                self._gl_note_scheduled(scheduler_output, staged)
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
        skip_excl: set[str] | None = self.__dict__.get("_dlf_skip_excl_reqs")
        for job_id, job in meta.load_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, RaidenLoadStoreSpec)
            assert isinstance(dst_spec, GPULoadStoreSpec)
            keep_in_dram = bool(
                skip_excl is not None and job.req_id in skip_excl
            )
            if keep_in_dram and skip_excl is not None:
                skip_excl.discard(job.req_id)
            staged.add_load_job(
                job_id,
                src_spec.keys,
                dst_spec.block_ids.tolist(),
                job.req_id,
                pinned=src_spec.pinned,
                skip_excl_restore=keep_in_dram,
            )
        staged.flush(set(meta.jobs_to_flush or ()), out, reallocated=reallocated)
        staged.step(out)
        if self._sched_finish:
            self._sf_note_shipped(out.finished_load_jobs, out.failed_load_req_ids)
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
            staging_unpacks_step_ack=(
                self._same_step_ack and forward and bool(out.unpacks)
            ),
            staging_channel=channel.name if channel is not None else None,
            staging_step=self._channel_step if channel is not None else 0,
            staging_partitions=out.partitions,
        )

    def update_connector_output(self, connector_output: KVConnectorOutput):
        # staging_sched_finish: the base sees the worker meta without the
        # echoes of loads already reported, plus the completions of the loads
        # reported now; vLLM reads finished_recving from connector_output.
        base_output = connector_output
        if self._sched_finish:
            base_output = self._sf_drop_echoes(connector_output)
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
        if self._sched_finish:
            base_output = self._sf_report(connector_output, base_output)
        super().update_connector_output(base_output)
        self._draft_window_stores_done()

    # -- staging_gate_last_use ------------------------------------------------

    def _gl_enable(self) -> None:
        """staging_gate_last_use: stamp every step's use of each block, so a
        landed part's record carries the latest step that used its blocks."""
        assert self._staged is not None and self._channel is not None
        self._gl_req_blocks = {}
        self._staged.enable_gate_last_use(veto=_draft_window_veto)
        logger.info(
            "TPURaidenOffloadingConnector: staging_gate_last_use on: a landed "
            "load's unpack may run on a rank from the latest step that used "
            "its blocks, not from the step that allocated them"
        )

    def _gl_note_scheduled(
        self, scheduler_output: SchedulerOutput, staged: StagedTransferScheduler
    ) -> None:
        """Stamps, with the step being built, every block of every request
        this step schedules (its forward reads or writes them on every rank)
        and of every request that finished since the last step (later device
        work of a finished request, e.g. its Stage-3 packs, follows its last
        step). A scheduled request whose earlier blocks were never seen
        raises the gate floor to this step instead."""
        reqs = self._gl_req_blocks
        assert reqs is not None
        for new_req in scheduler_output.scheduled_new_reqs:
            reqs[new_req.req_id] = _flat_block_ids(new_req.block_ids)
        cached = scheduler_output.scheduled_cached_reqs
        resumed = set(getattr(cached, "resumed_req_ids", None) or ())
        flags = getattr(cached, "resumed_from_preemption", None)
        if flags:
            resumed |= {r for r, f in zip(cached.req_ids, flags) if f}
        unknown = False
        for req_id, new_ids in zip(cached.req_ids, cached.new_block_ids):
            known = reqs.get(req_id)
            if req_id in resumed:
                # A resumed request ships its whole (new) block list.
                reqs[req_id] = _flat_block_ids(new_ids) if new_ids else []
            elif known is None:
                unknown = True
                reqs[req_id] = _flat_block_ids(new_ids) if new_ids else []
            elif new_ids:
                known.extend(_flat_block_ids(new_ids))
        for req_id in scheduler_output.num_scheduled_tokens:
            blocks = reqs.get(req_id)
            if blocks is None:
                unknown = True
            elif blocks:
                staged.note_block_use(blocks)
        for req_id in scheduler_output.finished_req_ids:
            blocks = reqs.pop(req_id, None)
            if blocks:
                staged.note_block_use(blocks)
        for req_id in getattr(scheduler_output, "preempted_req_ids", None) or ():
            blocks = reqs.pop(req_id, None)
            if blocks:
                staged.note_block_use(blocks)
        if unknown:
            staged.raise_gate_floor()

    # -- staging_sched_finish --------------------------------------------------
    #
    # Off, a finished host load reaches vLLM only through the workers: the
    # step whose metadata ships the load's last unpack (`finished_load_jobs`)
    # is echoed back as `finished_recving` with that step's output, which
    # under pipeline parallelism arrives one full traversal (~1.4 s on PP8)
    # after the step was built. On, the scheduler reports it itself, at the
    # first step output it handles after that build, and drops the echo.
    #
    # Why that is safe (the same in-order argument `_run_staging` relies on
    # for the echo):
    # - Without the side channel a load job finishes when its last part
    #   lands; that part's unpack is in the same `StagedStepOutput` as the
    #   finish (both in `out`, or both in the carry, which ships whole), and
    #   every earlier part's unpack shipped in an earlier step. So once step M
    #   with the finish is built, every unpack of the job is in metadata <= M.
    #   The report happens in update_connector_output after M was built, so
    #   vLLM schedules the request (or any prefix hit on its blocks) in a step
    #   built later, M' > M. Every rank runs the steps' execute_model calls in
    #   order, and runs a step's unpacks inside that call (start_load_kv
    #   before the forward with eager_load_refill, else get_transfer_results
    #   after it; zero-token steps too, via kv_connector_no_forward). Each
    #   rank's device queue is in order, so on every rank, and on every PP
    #   stage for its own layers, the unpack of step M is enqueued before the
    #   forward of M' that first reads the blocks. The echo adds nothing to
    #   this: the request's first forward was in a later step either way.
    # - With staging_side_channel a job finishes only once every rank acked
    #   every part's unpack (its event retired, or, for a fallback part, the
    #   ack came through the metadata path), so the blocks are already written
    #   on every rank; the report may then happen in the very
    #   update_connector_output that saw the last ack (`_sf_report`).
    # - Row lifetime is unchanged: rows still come back only through
    #   on_unpacked / the channel acks of every rank.
    # - A failed load keeps the echo: vLLM reads failed_recving before it
    #   calls update_connector_output, so only the echo can report a failure.
    # - Abort mid-load: vLLM keeps an aborted WAITING_FOR_REMOTE_KVS request
    #   (and its blocks) until finished_recving; the report frees them, and
    #   any reuse of the blocks is in a step built after M, behind the unpack.
    #   The late echo would then name a request vLLM no longer has (or one
    #   already running, preempted, or loading again), so it must be dropped:
    #   `_sf_drop_echoes` removes it by load job id.

    _SF_LOG_INTERVAL_S = 10.0

    def _sf_enable(self) -> None:
        """staging_sched_finish on (`__init__`, staged offload only)."""
        self._sched_finish = True
        self._sf_clock = time.monotonic
        # Load job id -> (req id, when its finish shipped); reported at the
        # next update_connector_output.
        self._sf_pending: dict[int, tuple[str, float]] = {}
        # Load job id -> [req id, when reported, echo acks still due, echo
        # request seen]: reported, the workers' echo not yet dropped.
        self._sf_awaiting: dict[int, list] = {}
        self._sf_counts: Counter[str] = Counter()
        self._sf_saved_s = 0.0
        self._sf_last_log = self._sf_clock()
        logger.info(
            "TPURaidenOffloadingConnector: staging_sched_finish on: the "
            "scheduler reports a finished host load at the first step output "
            "after the step that shipped its last unpack%s, and drops the "
            "workers' echo; failed loads keep the echo",
            " (side channel: once every worker acked)"
            if self._channel is not None
            else "",
        )

    def _sf_note_shipped(
        self, finished_load_jobs: Mapping[int, str], failed_req_ids: Collection[str]
    ) -> None:
        """This build ships these finished load jobs: report the good ones at
        the next update_connector_output."""
        now = self._sf_clock()
        for job_id, req_id in finished_load_jobs.items():
            if req_id in failed_req_ids:
                self._sf_counts["failed_on_echo"] += 1
                continue
            if job_id in self._sf_awaiting:
                # Side channel: reported from the carry already.
                continue
            self._sf_pending[job_id] = (req_id, now)

    @staticmethod
    def _sf_with_completed(output: Any, completed: dict[int, int]) -> Any:
        """A copy of `output` whose worker meta's completed_jobs is
        `completed` (a new worker meta if it had none)."""
        meta = output.kv_connector_worker_meta
        if meta is None:
            # pyrefly: ignore[unexpected-keyword]
            new_meta = RaidenOffloadingWorkerMetadata(completed_jobs=completed)
        elif dataclasses.is_dataclass(meta):
            new_meta = dataclasses.replace(meta, completed_jobs=completed)
        else:
            new_meta = shallow_copy(meta)
            new_meta.completed_jobs = completed
        new_output = shallow_copy(output)
        new_output.kv_connector_worker_meta = new_meta
        return new_output

    def _sf_drop_echoes(self, connector_output: KVConnectorOutput) -> Any:
        """Drop the workers' echo of loads the scheduler already reported:
        their request from `connector_output.finished_recving` (in place;
        vLLM reads it after this hook) and their completed_jobs from the copy
        returned for the base, which completed them at the report."""
        awaiting = self._sf_awaiting
        meta = connector_output.kv_connector_worker_meta
        completed = getattr(meta, "completed_jobs", None) or {}
        echoed = [j for j in completed if j in awaiting]
        if not echoed:
            return connector_output
        finished = set(connector_output.finished_recving or ())
        # A request that another (unreported) load job of this output also
        # finishes keeps its entry. With one load per request at a time this
        # only matters for a late echo meeting a newer failed load's echo.
        keep: set[str] = set()
        for job_id in completed:
            status = getattr(self, "_jobs", {}).get(job_id)
            if job_id not in awaiting and status is not None and not status.is_store:
                keep.add(status.req_id)
        now = self._sf_clock()
        for job_id in echoed:
            entry = awaiting[job_id]
            req_id, reported_at, due, seen = entry
            due -= completed[job_id]
            assert due >= 0, (job_id, completed[job_id])
            if not seen and req_id in finished:
                seen = True
                if req_id not in keep:
                    finished.discard(req_id)
                self._sf_counts["echoes_dropped"] += 1
                self._sf_saved_s += now - reported_at
            if due:
                entry[2], entry[3] = due, seen
            else:
                del awaiting[job_id]
        connector_output.finished_recving = finished
        return self._sf_with_completed(
            connector_output,
            {j: n for j, n in completed.items() if j not in echoed},
        )

    def _sf_report(
        self, connector_output: KVConnectorOutput, base_output: Any
    ) -> Any:
        """Report the loads whose finish shipped in a build before this
        output (and, with the side channel, those every rank acked in this
        update): add their request to `connector_output.finished_recving` and
        complete their job in the base (returns the base's output)."""
        now = self._sf_clock()
        ready = self._sf_pending
        self._sf_pending = {}
        staged = self._staged
        if self._channel is not None and isinstance(staged, StagedTransferScheduler):
            # Every rank's unpack of every part already retired: nothing to
            # order behind, so no need to wait for the build that ships it.
            carry = staged._carry
            for job_id, req_id in carry.finished_load_jobs.items():
                if (
                    req_id in carry.failed_load_req_ids
                    or job_id in self._sf_awaiting
                    or job_id in ready
                ):
                    continue
                ready[job_id] = (req_id, now)
                self._sf_counts["from_channel"] += 1
        if ready:
            meta = base_output.kv_connector_worker_meta
            completed = dict(getattr(meta, "completed_jobs", None) or {})
            finished = set(connector_output.finished_recving or ())
            num_workers = self.config.num_workers
            reported = False
            for job_id, (req_id, _shipped_at) in ready.items():
                if job_id in completed:
                    # The echo came with the first output after the build
                    # (no pipeline lag): let it through as is.
                    self._sf_counts["echo_first"] += 1
                    continue
                finished.add(req_id)
                completed[job_id] = num_workers
                self._sf_awaiting[job_id] = [req_id, now, num_workers, False]
                self._sf_counts["sched_finished"] += 1
                reported = True
            if reported:
                connector_output.finished_recving = finished
                base_output = self._sf_with_completed(base_output, completed)
        self._sf_maybe_log(now)
        return base_output

    def _sf_maybe_log(self, now: float) -> None:
        if now - self._sf_last_log < self._SF_LOG_INTERVAL_S:
            return
        c = self._sf_counts
        elapsed = now - self._sf_last_log
        self._sf_last_log = now
        if c:
            dropped = c["echoes_dropped"]
            logger.info(
                "Raiden staged sched finish (%.0f s): %d loads finished by the "
                "scheduler (%d from the side channel), %d worker echoes "
                "dropped, mean saved %.0f ms (scheduler finish to echo), %d "
                "echoes came first, %d failed loads left on the echo; %d "
                "awaiting their echo",
                elapsed,
                c["sched_finished"],
                c["from_channel"],
                dropped,
                1e3 * self._sf_saved_s / dropped if dropped else 0.0,
                c["echo_first"],
                c["failed_on_echo"],
                len(self._sf_awaiting),
            )
        c.clear()
        self._sf_saved_s = 0.0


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
        self._staging_blocks = getattr(spec, "staging_blocks", 0)
        # Partitioned offload: N stores, this rank registers with its own
        # (R ranks per partition: its node in its partition's store).
        self._offload_partitions = getattr(spec, "partitions", 0)
        self._ranks_per_partition = int(getattr(spec, "ranks_per_partition", 1))
        # ... and with a drafter, its store's rows also hold the full draft
        # page of its blocks, gathered from every rank (`gathered_draft`).
        self._offload_gathered_draft = bool(getattr(spec, "gathered_draft", False))
        # eager_load_refill: unpack landed loads in start_load_kv, before the
        # step's forward, instead of after it in get_transfer_results.
        self._early_unpack = bool(getattr(spec, "eager_load_refill", False))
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
            # staging_side_channel: the opened ring, records copied out but
            # not unpacked yet (their gate step not reached), and
            # (last seq, event) of enqueued unpacks not yet acked.
            self._chan: StagingSideChannel | None = None
            self._chan_rank: int | None = None
            self._chan_records: list[UnpackRecord] = []
            self._chan_events: list[tuple[int, torch.Event]] = []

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
        if getattr(self, "_offload_partitions", 0) > 1:
            self._register_partitioned(kv_caches, self._offload_partitions)
            return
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

        from vllm_torchtpu.core import draft_window

        # pp_draft_kv_window: the draft layers' side caches hold slots, not
        # blocks; only the staging rows (which take each block's slot) store
        # and load them.
        window = draft_window.worker()
        window_natives: list[torch.Tensor] = []
        pool_tensors: list[CanonicalKVCacheTensor] = []
        for ptr, (storage, device) in pool_storages.items():
            if window is not None and window.is_draft_tensor(pool_natives[ptr]):
                if not getattr(self, "_staging_blocks", 0):
                    raise ValueError(
                        "TPURaidenOffloadingConnector: pp_draft_kv_window needs "
                        "staged offload (staging_blocks > 0)"
                    )
                window_natives.append(pool_natives[ptr])
                continue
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
        self._pool_sync_tensors = [
            pool_tensor.tensor for pool_tensor in pool_tensors
        ] + window_natives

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

    # This worker's rank in the engine (cached), and the ranks per partition.
    _partition_index: int | None = None
    _ranks_per_partition = 1

    def _engine_rank(self) -> int:
        """This worker's rank in the engine (its TP rank)."""
        if self._partition_index is None:
            from vllm_torchtpu.offload.raiden_store import worker_storage_rank_coords

            self._partition_index = worker_storage_rank_coords().engine_rank
        return self._partition_index

    def _partition_rank(self) -> int:
        """This worker's partition (block ``b`` lives on partition ``b //
        bpr``): its engine rank, or with R ranks per partition engine rank
        // R (every rank of a partition holds its own head share of the same
        owner-local blocks)."""
        return self._engine_rank() // self._ranks_per_partition

    def _register_partitioned(
        self, kv_caches: Mapping[str, torch.Tensor | list[torch.Tensor]], parts: int
    ) -> None:
        """Partitioned offload: register this rank's pages with its own
        partition's store at owner-local ids ``0..bpr-1``.

        A target array holds ``bpr = num_blocks // parts`` pages (the rank's
        share); the store gets only these. A request-owned DSpark draft pool
        keeps every engine block (``parts * bpr`` pages, this rank's head /
        token share of each), stored owner-minor: the runner allocates a base
        ``[bpr, parts, *page]`` (``runner.kv_rank_draft_slabs``, handed over by
        `register_kv_rank_draft_slabs`) and the model reads it as
        ``[parts * bpr, *page]``, so owner ``p``'s local block ``j`` is
        ``base[j, p]``. With a drafter the store's rows are two arrays at the
        same row id: the target staging rows and the gathered draft rows
        (`gathered_draft`: every rank's share of the block, moved by a TP
        all-to-all in the pack and unpack), so this rank still registers
        exactly one store, and a key holds the owner's target page and its
        full draft page. The gathered rows need staging (unstaged, native
        registration wraps only full views of a storage, which ``base[:, p]``
        is not). Every array the store sees has ``bpr`` (or staging) rows, and
        one owner-local id addresses the same request block in all of them."""
        from vllm_torchtpu.offload.partitioned_manager import (
            classify_partition_storages,
        )

        assert self.connector_worker is not None
        kv_cache_config = self.connector_worker.kv_cache_config
        num_blocks = kv_cache_config.num_blocks
        bpr = num_blocks // parts
        assert bpr > 0, (num_blocks, parts)
        rank = self._partition_rank()
        assert 0 <= rank < parts, (rank, parts)
        rpp = getattr(self, "_ranks_per_partition", 1)
        skipped_layers = (
            draft_kv_layer_names(kv_cache_config)
            if getattr(self, "_skip_draft_kv", False)
            else set()
        )
        first: dict[int, tuple[str, torch.Tensor]] = {}
        for layer_name, layer_kv_cache in kv_caches.items():
            if layer_name in skipped_layers:
                continue
            state_tensors = (
                [layer_kv_cache]
                if isinstance(layer_kv_cache, torch.Tensor)
                else layer_kv_cache
            )
            for tensor in state_tensors:
                first.setdefault(tensor.untyped_storage().data_ptr(), (layer_name, tensor))
        named = list(first.values())
        kinds = classify_partition_storages(named, num_blocks, parts)
        gathered = bool(getattr(self, "_offload_gathered_draft", False))
        if gathered != ("full" in kinds):
            # The engine core and the workers decide this from the same
            # config; a mismatch would leave the other ranks' draft shares
            # stale after a load.
            raise ValueError(
                "TPURaidenOffloadingConnector: partitioned offload "
                + (
                    "expects request-owned draft pools (a drafter is "
                    "configured) but this rank has none"
                    if gathered
                    else "found request-owned draft pools but no drafter is "
                    "configured: their rows would go stale after a host load"
                )
            )
        if gathered and not getattr(self, "_staging_blocks", 0):
            raise ValueError(
                "TPURaidenOffloadingConnector: partitioned offload with a "
                "drafter needs staging (kv_connector_extra_config "
                "staging_blocks > 0): owner p's draft rows are base[:, p] of "
                "each owner-minor draft base (runner.kv_rank_draft_slabs), "
                f"strided by {parts} pages, gathered from every rank into the "
                "store's rows"
            )
        pool_tensors: list[CanonicalKVCacheTensor] = []
        sync_tensors: list[torch.Tensor] = []
        pool_blocks: list[tuple[int, int]] = []
        target_pools: list[torch.Tensor] = []
        draft_pools: list[torch.Tensor] = []
        for (name, tensor), kind in zip(named, kinds):
            storage = tensor.untyped_storage()
            nbytes = storage.nbytes()
            whole = torch.empty(0, dtype=torch.int8, device=tensor.device).set_(storage)
            sync_tensors.append(whole)
            if kind == "target":
                page = nbytes // bpr
                view = whole.view(bpr, page)
                pool_blocks.append((0, 0))
                target_pools.append(tensor)
                pool_tensors.append(
                    CanonicalKVCacheTensor(tensor=view, page_size_bytes=page)
                )
                continue
            self._check_owner_minor_draft(name, tensor, bpr, parts)
            draft_pools.append(tensor)
        self._pool_sync_tensors = sync_tensors
        logger.info(
            "TPURaidenOffloadingConnector: partitioned offload: rank %d registers "
            "%d target arrays of %d owner-local blocks with store %d (node %d)%s",
            self._engine_rank(),
            len(pool_tensors),
            bpr,
            rank,
            self._engine_rank() % rpp,
            (
                f", plus every rank's share of its blocks' draft pages "
                f"({len(draft_pools)} draft arrays, gathered rows)"
                if gathered
                else ""
            ),
        )
        if getattr(self, "_staging_blocks", 0):
            extra: dict[str, Any] = {}
            if gathered:
                self._gathered = self._init_gathered_draft(
                    draft_pools, bpr, parts, self._engine_rank()
                )
                extra = dict(
                    extra_allocated=self._gathered.layout.nbytes,
                    full_layers=self._draft_layer_names(kv_caches, draft_pools),
                )
            pool_tensors = [
                self._init_staging(target_pools, bpr, pool_blocks=pool_blocks, **extra)
            ]
            if gathered:
                lay = self._gathered.layout
                pool_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=self._gathered.ops.tensor.view(lay.rows, lay.row_bytes),
                        page_size_bytes=lay.row_bytes,
                    )
                )
                self._pool_sync_tensors.append(self._gathered.ops.tensor)
        group_ids = offloading_config_module.get_offloading_group_ids(kv_cache_config)
        refs = [
            CanonicalKVCacheRef(tensor_idx=idx, page_size_bytes=t.page_size_bytes)
            for idx, t in enumerate(pool_tensors)
        ]
        self.connector_worker._init_worker(
            CanonicalKVCaches(
                tensors=pool_tensors, group_data_refs=[list(refs) for _ in group_ids]
            )
        )

    _kv_rank_draft_slabs: Mapping[str, torch.Tensor] | None = None

    def register_kv_rank_draft_slabs(
        self, slabs: Mapping[str, torch.Tensor] | None
    ) -> None:
        """The runner's request-owned DSpark draft bases
        (``runner.kv_rank_draft_slabs``: layer name -> ``[bpr, parts, *page]``),
        handed over before `register_kv_caches`: they say where each owner's
        draft rows live in the model's ``[parts * bpr, *page]`` view."""
        self._kv_rank_draft_slabs = dict(slabs or {})

    def _owner_minor_base(self, tensor: torch.Tensor) -> torch.Tensor:
        """The ``runner.kv_rank_draft_slabs`` base sharing ``tensor``'s
        storage (checked by `_check_owner_minor_draft`)."""
        ptr = tensor.untyped_storage().data_ptr()
        for base in (self._kv_rank_draft_slabs or {}).values():
            if base.untyped_storage().data_ptr() == ptr:
                return base
        raise ValueError(
            "TPURaidenOffloadingConnector: draft pool "
            f"{tuple(tensor.shape)} has no owner-minor base"
        )

    def _check_owner_minor_draft(
        self, name: str, tensor: torch.Tensor, bpr: int, parts: int
    ) -> None:
        """Refuses a request-owned draft pool unless it is the model's view of
        an owner-minor base ``[bpr, parts, *page]`` from
        ``runner.kv_rank_draft_slabs``: any other layout would save and
        restore another owner's rows."""
        ptr = tensor.untyped_storage().data_ptr()
        bases = [
            (layer, base)
            for layer, base in (self._kv_rank_draft_slabs or {}).items()
            if base.untyped_storage().data_ptr() == ptr
        ]
        if not bases:
            raise ValueError(
                f"TPURaidenOffloadingConnector: request-owned draft pool of {name!r} "
                f"({tuple(tensor.shape)}) has no owner-minor base in "
                "runner.kv_rank_draft_slabs; its owners' rows are unknown"
            )
        layer, base = bases[0]
        page = tuple(int(d) for d in tensor.shape[1:])
        storage_bytes = tensor.untyped_storage().nbytes()
        if (
            tuple(int(d) for d in base.shape[:2]) != (bpr, parts)
            or tuple(int(d) for d in base.shape[2:]) != page
            or int(tensor.shape[0]) != parts * bpr
            or base.dtype != tensor.dtype
            or not base.is_contiguous()
            or not tensor.is_contiguous()
            or base.storage_offset() != 0
            or tensor.storage_offset() != 0
            or base.numel() * base.element_size() != storage_bytes
        ):
            raise ValueError(
                f"TPURaidenOffloadingConnector: draft pool of {name!r} "
                f"{tuple(tensor.shape)} {tensor.dtype} is not the [{parts * bpr}, "
                f"*page] view of its base {layer!r} {tuple(base.shape)} "
                f"{base.dtype} = [{bpr}, {parts}, *page] over the whole storage"
            )

    @staticmethod
    def _draft_layer_names(
        kv_caches: Mapping[str, Any], draft_pools: list[torch.Tensor]
    ) -> set[str]:
        """Layers whose KV lives in one of `draft_pools`' storages."""
        ptrs = {t.untyped_storage().data_ptr() for t in draft_pools}
        names: set[str] = set()
        for name, kv in kv_caches.items():
            tensors = [kv] if isinstance(kv, torch.Tensor) else kv
            if any(t.untyped_storage().data_ptr() in ptrs for t in tensors):
                names.add(name)
        return names

    _gathered: Any = None

    def _init_gathered_draft(
        self, pools: list[torch.Tensor], bpr: int, parts: int, rank: int
    ):
        """The gathered draft rows (`gathered_draft.GatheredDraft`) over this
        rank's draft arrays, their compiled programs, and the TP all-to-all.
        ``rank``: this worker's engine (TP) rank; with R ranks per partition
        the rows hold its half of the owner's R * N slots."""
        from vllm_torchtpu import envs
        from vllm_torchtpu.offload.gathered_draft import (
            GatheredDraft,
            GatherLayout,
            TorchGatherOps,
            check_tp_group,
            tp_exchange,
        )
        from vllm_torchtpu.offload.raiden_staging import PoolGeometry, _torch_dtype_name

        for pool in pools:
            assert (
                pool.is_contiguous()
                and pool.storage_offset() == 0
                and pool.numel() * pool.element_size() == pool.untyped_storage().nbytes()
            ), (
                "TPURaidenOffloadingConnector: gathered draft rows need each "
                f"draft array to own its storage; got shape {tuple(pool.shape)}"
            )
        rpp = getattr(self, "_ranks_per_partition", 1)
        check_tp_group(parts, rank, rpp)
        layout = GatherLayout(
            parts=parts,
            bpr=bpr,
            rows=self._staging_blocks,
            ranks_per_part=rpp,
            pools=tuple(
                PoolGeometry(
                    shape=tuple(int(d) for d in p.shape),
                    dtype=_torch_dtype_name(p.dtype),
                    itemsize=p.element_size(),
                )
                for p in pools
            ),
        )
        # When kv_rank_draft_landing is off, Stage-3 wraps the owner-minor
        # bases [bpr, parts, *page] directly, so gathered_draft must read/write
        # those bases (writing through the [parts*bpr, *page] view would rebuild
        # the storage buffer in the view's shape and Stage-3 would refuse it).
        # When kv_rank_draft_landing is on, Stage-3 wraps the separate landing
        # buffers instead while both DFlash and _stage3_copy_landing operate on
        # the [parts*bpr, *page] views; using the same views here eliminates
        # 4.57 GiB (5x936 MiB) ping-pong view<->base layout copies at runtime.
        from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
            _kv_rank_draft_landing,
        )

        vllm_config = getattr(self, "_vllm_config", None)
        use_bases = not (
            vllm_config is not None and _kv_rank_draft_landing(vllm_config)
        )
        target_pools = (
            [self._owner_minor_base(pool) for pool in pools]
            if use_bases
            else list(pools)
        )
        ops = TorchGatherOps(
            layout,
            target_pools,
            pools[0].device,
            bases=use_bases,
            half=layout.half(rank),
        )
        with torch.no_grad():
            ops.precompile()
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors([ops.tensor, *target_pools])
        logger.info(
            "TPURaidenOffloadingConnector: gathered draft rows: %d rows x %d "
            "bytes (%d ranks x %d-byte slots of %d, half %d of %d per owner, "
            "%d draft arrays, share %d bytes), %.1f MiB HBM; up to %d blocks "
            "per owner per all-to-all; bases=%s; layout %s",
            layout.rows,
            layout.row_bytes,
            parts,
            layout.slot_bytes,
            layout.world,
            layout.half(rank),
            rpp,
            len(pools),
            layout.share_bytes,
            layout.nbytes / (1 << 20),
            layout.chunk,
            use_bases,
            layout.signature(),
        )
        return GatheredDraft(
            layout,
            rank,
            ops,
            tp_exchange,
            check_plans=bool(envs.TPU_RAIDEN_GATHERED_DRAFT_CHECK),
        )

    def _gather_plan(
        self,
        meta: RaidenOffloadingConnectorMetadata,
        parts: Mapping[int, tuple[list[int], list[int]]],
        *,
        pack: bool,
    ):
        """The gathered draft plan of these staged parts (every part, by its
        owner in ``staging_partitions``), or None without gathered rows.
        Validated here, before any device work, from the replicated metadata
        only: a bad plan raises on every rank, so none waits in a collective."""
        if self._gathered is None or not parts:
            return None
        owners = meta.staging_partitions
        by_owner: dict[int, tuple[list[int], list[int]]] = {}
        for part_id, (first, second) in parts.items():
            if part_id not in owners:
                raise ValueError(
                    f"TPURaidenOffloadingConnector: staged part {part_id} has no "
                    "owner in staging_partitions"
                )
            blocks, rows = by_owner.setdefault(owners[part_id], ([], []))
            # Packs are (blocks, rows), unpacks (rows, blocks).
            blocks.extend(first if pack else second)
            rows.extend(second if pack else first)
        return self._gathered.plan(by_owner, pack=pack)

    def _pack_parts(
        self,
        meta: RaidenOffloadingConnectorMetadata,
        parts: Mapping[int, tuple[list[int], list[int]]],
        mark: str = "ofp",
    ) -> None:
        """Pack the staged store parts this rank owns into its rows (target
        pages), and with gathered draft rows every rank's draft shares of
        every part into its owner's rows (every rank takes part). `mark`: the
        pp_timing tag pair."""
        assert self._staging is not None
        plan = self._gather_plan(meta, parts, pack=True)
        blocks: list[int] = []
        rows: list[int] = []
        for part_blocks, part_rows in self._mine(meta, parts).values():
            blocks.extend(part_blocks)
            rows.extend(part_rows)
        if blocks:
            from vllm_torchtpu.distributed import pp_timing

            pp_timing.mark(mark + "0")
            self._staging.pack(blocks, rows)
            _enqueue_pool_writes([self._staging.tensor])
            pp_timing.mark(mark + "1")
        if plan is not None and self._gathered.save(plan):
            _enqueue_pool_writes([self._gathered.ops.tensor])

    def _mine(
        self, meta: RaidenOffloadingConnectorMetadata, parts: Mapping[int, Any]
    ) -> dict[int, Any]:
        """The staged parts this rank packs or unpacks: all of them, or under
        partitioned offload those of its own partition."""
        owners = getattr(meta, "staging_partitions", None)
        if not owners:
            return dict(parts)
        rank = self._partition_rank()
        return {pid: v for pid, v in parts.items() if owners.get(pid) == rank}

    def _init_staging(
        self,
        pools: list[torch.Tensor],
        num_blocks: int,
        pool_blocks: list[tuple[int, int]] | None = None,
        extra_allocated: int = 0,
        full_layers: Collection[str] = (),
    ) -> CanonicalKVCacheTensor:
        """Allocates the staging rows, compiles their programs, and returns
        them as the one canonical tensor Raiden registers. `extra_allocated`:
        other staging rows of this rank (draft stores), checked against the
        same reserve; `full_layers`: the draft layers those rows hold."""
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
        from vllm_torchtpu.core import draft_window

        window = draft_window.worker()
        slot_pools = tuple(
            i
            for i, p in enumerate(pools)
            if window is not None and window.is_draft_tensor(p)
        )
        layout = layout_from_tensors(
            pools,
            num_blocks,
            self._staging_blocks,
            slot_pools=slot_pools,
            num_slot_pages=window.geom.num_pages if slot_pools else 0,
            pool_blocks=pool_blocks,
        )
        min_row_bytes = pipeline_offload_row_bytes(self._vllm_config, layout.row_bytes)
        if min_row_bytes > layout.row_bytes:
            layout = dataclasses.replace(layout, min_row_bytes=min_row_bytes)
        assert self.connector_worker is not None
        leaves = kv_cache_config_leaves(self.connector_worker.kv_cache_config)
        reserved = staging_hbm_reserve_bytes(self._vllm_config, leaves, full_layers)
        allocated = layout.rows * layout.row_bytes + extra_allocated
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
            min_row_bytes=layout.min_row_bytes,
            draft_window=window if slot_pools else None,
            slot_pools=slot_pools,
            pool_blocks=pool_blocks,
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

    def _run_staging(
        self, meta: RaidenOffloadingConnectorMetadata, before_forward: bool = False
    ) -> None:
        """Unpacks the staging rows of landed loads into their blocks.

        Enqueued after this step's forward (with eager_load_refill: before
        it, from start_load_kv) and before this step echoes the loads
        finished, so each request's first forward, in a later step, runs
        behind its unpack. The rows go back to the scheduler only once the
        unpack's event retires on every rank. staging_sched_finish relies on
        the same order without the echo: the scheduler reports the load
        after building this step, so the request runs in a later step,
        whose forward every rank enqueues after this unpack
        (`TPURaidenOffloadingScheduler._sf_report`).

        staging_same_step_ack (`meta.staging_unpacks_step_ack`, set only for
        a step that runs a forward, and only honoured here when the unpack is
        enqueued before this rank's forward): the parts are acked in this
        step's output at once, without an event. Safe because the scheduler
        frees the rows only when it holds this step's output, aggregated from
        every rank, and by then every rank's unpack has executed:
        - each rank's device queue is in order, so its unpack finishes before
          its forward of this step starts (the same order that already makes
          the request's first forward see the unpacked blocks);
        - under pipeline parallelism the stages run this step at different
          times, but stage s+1's forward of the step consumes stage s's
          output of it, so the last stage finishing its forward implies every
          earlier stage finished its forward, hence its unpack;
        - the step's output carries the last stage's sampled tokens, which
          (synchronous scheduling, enforced by the spec) exist on the host
          only after that forward finished.
        Any later reuse of the rows (a Raiden load into them, or a store pack)
        is issued after the scheduler freed them, i.e. after all of the above.
        """
        if not meta.staging_unpacks:
            return
        assert self._staging is not None
        plan = self._gather_plan(meta, meta.staging_unpacks, pack=False)
        mine = self._mine(meta, meta.staging_unpacks)
        if not mine and plan is None:
            # Partitioned offload: another rank's loads; ack them at once.
            for part_id in meta.staging_unpacks:
                self._unpacked_jobs[part_id] = 1
            return
        from vllm_torchtpu.distributed import pp_timing

        pp_timing.mark("ofl0")
        if mine:
            rows: list[int] = []
            blocks: list[int] = []
            for part_rows, part_blocks in mine.values():
                rows.extend(part_rows)
                blocks.extend(part_blocks)
            self._staging.unpack(rows, blocks)
            _enqueue_pool_writes(self._staging.pools)
        if plan is not None and self._gathered.load(plan):
            # Every rank's share of every loaded block, from its owner's rows.
            _enqueue_pool_writes(self._gathered.ops.pools)
        pp_timing.mark("ofl1")
        if before_forward and getattr(meta, "staging_unpacks_step_ack", False):
            for part_id in meta.staging_unpacks:
                self._unpacked_jobs[part_id] = 1
            return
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
            self._pack_parts(meta, meta.staging_urgent_packs, "ofu")
        if (
            getattr(self, "_early_unpack", False)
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
            self._run_staging(meta, before_forward=True)
            self._staging_ran_for = meta
        if isinstance(meta, RaidenOffloadingConnectorMetadata) and meta.staging_channel:
            # staging_side_channel: after the late-store packs (as the eager
            # unpack above), before this step's forward. Acks first: unpacks
            # enqueued in earlier steps have often retired by now.
            self._ack_side_channel()
            self._drain_side_channel(meta)

    def _side_channel(self, name: str) -> StagingSideChannel:
        chan = getattr(self, "_chan", None)
        if chan is None or chan.name != name:
            if chan is not None:
                chan.close()
            chan = StagingSideChannel.open(name)
            self._chan = chan
            self._chan_records = []
            self._chan_events = []
        if getattr(self, "_chan_rank", None) is None:
            from vllm_torchtpu.offload.raiden_store import worker_storage_rank_coords

            self._chan_rank = worker_storage_rank_coords().engine_rank
        assert self._chan_rank is not None and 0 <= self._chan_rank < chan.num_workers
        return chan

    def _drain_side_channel(self, meta: RaidenOffloadingConnectorMetadata) -> None:
        """staging_side_channel: copy out new unpack records and enqueue, on
        this (main) thread, the unpack of those whose gate step this step
        has reached, in seq order.

        A record's gate is the step that allocated its destination blocks
        (`staging_channel` module doc). Called at the top of the step's
        device work (start_load_kv, after late-store packs) and again in
        get_transfer_results, so for a step >= gate every earlier device use
        of the blocks is already enqueued on this rank, ahead of the unpack.
        The scheduler lets the request run only after every rank acked the
        unpack (its event retired), and reuses the rows only after that too.
        """
        assert meta.staging_channel is not None
        chan = self._side_channel(meta.staging_channel)
        assert self._chan_rank is not None
        records = self._chan_records
        records.extend(chan.consume(self._chan_rank))
        if not records:
            return
        n = 0
        while n < len(records) and self._record_gate(records[n]) <= meta.staging_step:
            n += 1
        if not n:
            return
        ready, self._chan_records = records[:n], records[n:]
        assert self._staging is not None
        rows: list[int] = []
        blocks: list[int] = []
        for rec in ready:
            rows.extend(rec.rows)
            blocks.extend(rec.blocks)
        from vllm_torchtpu.distributed import pp_timing

        pp_timing.mark("ofc0")
        self._staging.unpack(rows, blocks)
        _enqueue_pool_writes(self._staging.pools)
        pp_timing.mark("ofc1")
        self._chan_events.append((ready[-1].seq, _record_fence_event()))

    def _record_gate(self, rec: Any) -> int:
        """The step from which this rank may unpack `rec`: its `early_gate`
        (staging_gate_last_use), unless this rank holds draft side caches and
        maps any of the record's blocks to a slot, whose map may still change
        before the record's allocation gate; else its gate."""
        early = getattr(rec, "early_gate", None)
        if early is None or early >= rec.gate:
            return rec.gate
        window = getattr(self._staging, "draft_window", None)
        host_map = getattr(window, "host_map", None)
        if host_map is not None and rec.blocks:
            import numpy as np

            ids = np.asarray(rec.blocks, dtype=np.int64)
            ids = ids[ids < len(host_map)]
            if ids.size and bool((host_map[ids] >= 0).any()):
                return rec.gate
        return early

    def _ack_side_channel(self) -> None:
        """staging_side_channel: publish, in order, the seqs whose unpack
        event retired on this rank."""
        events = self._chan_events
        if not events or self._chan is None or self._chan_rank is None:
            return
        done = 0
        while done < len(events) and _event_is_retired(events[done][1]):
            done += 1
        if done:
            self._chan.ack(self._chan_rank, events[done - 1][0])
            del events[:done]

    def shutdown(self) -> None:
        chan = getattr(self, "_chan", None)
        if chan is not None:
            self._chan = None
            chan.close()
        super().shutdown()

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

        if getattr(self, "_staging_ran_for", None) is not meta:
            self._run_staging(meta)
        self._staging_ran_for = None
        if meta.staging_channel:
            # Records posted since start_load_kv; then ack what retired.
            self._drain_side_channel(meta)
            self._ack_side_channel()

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
                self._pack_parts(meta, meta.staging_packs, "ofp")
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
