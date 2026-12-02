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
from vllm_torchtpu.offload import lookup_log, victim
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
    # Requests whose load failed, a subset of finished_load_jobs' values,
    # reported as failed_recving; the scheduler recomputes or fails them per
    # kv_load_failure_policy.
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


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)
    # Tier check mode: per class, counts in tier_check.CHECK_FIELDS order.
    tier_check: dict[str, list[int]] = field(default_factory=dict)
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
        merged_check = {name: list(v) for name, v in self.tier_check.items()}
        for name, v in other.tier_check.items():
            mine = merged_check.setdefault(name, [0] * len(v))
            merged_check[name] = [a + b for a, b in zip(mine, v)]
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
            tier_check=merged_check,
            fp4_done=merged_fp4,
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
      container that sees the host
      hierarchy, as CP3's serving container appears to, has no ``memory.*`` files at the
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
    kv_cache_config, kv_caches, pool_storages, group_regions, num_blocks, kind="main"
):
    """VLLM_TPU_OFFLOAD_FP4: this worker's regions of the groups the plan calls
    ``kind`` (``main``; ``gdn`` with VLLM_TPU_OFFLOAD_FP4_GDN) as the model's typed
    region tensors, with one staging buffer each; registered for
    raiden_store._tier_worker."""
    from vllm_torchtpu.offload import fp4
    from vllm_torchtpu.offload.model_hooks import get_default_offload_hooks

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
    for tier_class in plan.classes:
        own = sorted({r for g in tier_class.groups for r in group_regions[g]})
        missing = [r for r in own if r not in raw]
        if missing:
            raise ValueError(
                "VLLM_TPU_OFFLOAD_TIER_CHECK: no tensor spans pool regions "
                f"{missing} whole, so the {tier_class.name} rows cannot be read"
            )
        regions[tier_class.name] = [raw[r] for r in own]
        live[tier_class.name] = tier_class.row_bytes
    rank = parallel_state.get_world_group().rank_in_group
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
        tap.advance()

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
        line = (
            f"offload-tier telemetry: {counters} "
            f"fence_pending={len(self._fence_pending)} "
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
        unhashed = self.__dict__.get("_tier_check_unhashed", {})
        for name, counts in sorted(self.__dict__.get("_tier_check_totals", {}).items()):
            fields = " ".join(f"{k}={v}" for k, v in zip(CHECK_FIELDS, counts))
            line += f" tier_check[{name}] {fields} unhashed={unhashed.get(name, 0)}"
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
        if lookup_log.enabled():
            try:
                lookup_log.log_lookup(self, request, num_computed_tokens, out[0])
            except Exception:  # a diagnostic must never fail a schedule pass
                logger.exception(
                    "prefix-lookup: line failed for %s", request.request_id
                )
        return out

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
        return super().request_finished(request, *args, **kwargs)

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
        meta = super().build_connector_meta(scheduler_output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        fp4 = self.__dict__.get("_fp4", False)
        if fp4:
            self._fp4_step_quant = []
            self._fp4_step_victims = []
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
        for finished_job in list(drained) + manager.poll_finished_jobs():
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
                self.telemetry["stores_done"] += 1
            else:
                assert finished_job.req_id is not None
                finished_loads[finished_job.job_id] = finished_job.req_id
                if not finished_job.success:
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
            failed_load_req_ids=failed_load_req_ids,
            tier_check_stores=check_stores,
            tier_check_loads=check_loads,
            fp4_quant=fp4_quant,
            fp4_dequant=fp4_dequant,
            fp4_token=fp4_token,
        )

    def _fp4_slots_fit(self, keys) -> bool:
        """Whether a load's FP4 keys find staging slots now, in every FP4 kind's pool
        (main, gdn). A load needing more slots of a kind than its pool holds is let
        through (it fails, as before) rather than waiting forever."""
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
        for kind, n in need.items():
            total = getattr(pools.get(kind), "total", None)
            if n > free.get(kind, 0) and not (total is not None and n > total):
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
                    self.telemetry["stores"] += 1
                    self.telemetry["store_keys"] += len(parked.keys)
        super().update_connector_output(connector_output)

    def shutdown(self) -> None:
        tap = self.__dict__.get("_victim_tap")
        if tap is not None:
            victim.deactivate(tap)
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
                "Qwen4Exp offload registers every pool region: found "
                f"{len(pool_storages)} distinct storages, the KV cache config "
                f"plans {expected}"
            )

        # QWEN4_EXP_MERGE_COMPRESSED_K: each carrier also holds the key region after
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
                if tpu_envs.QWEN4_EXP_DEBUG_OFFLOAD_SCHED_ROWS:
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

    def start_load_kv(self, forward_context, **kwargs) -> None:
        super().start_load_kv(forward_context, **kwargs)
        self._run_fp4()
        self._run_tier_check()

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
        check = self.__dict__.get("_tier_check")
        check_counts = check.take_counts() if check is not None else {}
        fp4_done = self.__dict__.get("_fp4_done") or {}
        if not (self._fenced_jobs or self._completed_jobs or check_counts or fp4_done):
            return None
        self.__dict__["_fp4_done"] = {}
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            fenced_jobs=self._fenced_jobs,
            tier_check=check_counts,
            fp4_done=fp4_done,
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
