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
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed import utils as dist_utils
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import contiguous_alloc, prompt_tail, victim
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
        if tpu_envs.VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED:
            self._enable_supersede()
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
        tail = self.__dict__.get("_tail")
        if tail is not None:
            line += " " + tail.telemetry()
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
                    self.__dict__.get("_superseded_tracker") is not None,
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
                try:
                    from vllm_torchtpu.core import producer_draft_cache as pdc
                except ImportError:
                    pdc = None
                if pdc is not None:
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
        tail = self.__dict__.get("_tail")
        if tail is not None:
            tail.pool = gpu_block_pool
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
                if self._q38_is_failed_load(finished_job):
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
        out = super().request_finished(request, *args, **kwargs)
        sup = self.__dict__.get("_supersede")
        if sup is not None:
            # Before the scheduler frees the request's blocks, so HBM still
            # holds the chain's checkpoints.
            _, demoted = sup.on_finished(request.block_hashes)
            tel = self.telemetry
            tel["ck_sup_finished"] = tel.get("ck_sup_finished", 0) + 1
            tel["ck_demote_superseded"] = tel.get("ck_demote_superseded", 0) + demoted
        tail = self.__dict__.get("_tail")
        if tail is not None:
            tail.on_finished(self, request)
        return out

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

        # One ref list per offloaded group, as vLLM's own registration builds:
        # groups that are not prefix-cacheable are not offloaded.
        group_data_refs = [
            [
                CanonicalKVCacheRef(
                    tensor_idx=idx, page_size_bytes=pool_tensor.page_size_bytes
                )
                for idx, pool_tensor in enumerate(pool_tensors)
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
