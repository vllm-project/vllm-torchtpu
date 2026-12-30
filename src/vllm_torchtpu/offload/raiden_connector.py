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
import math
import os
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable, Mapping, Sequence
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
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu import is_offload_lookup_aligned
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.offload import contiguous_alloc
from vllm_torchtpu.offload.draft_swa import (
    DraftSwaPrefixGuard,
    DraftSwaSidecarDirectory,
    DraftSwaWorkerSidecar,
    attach_draft_swa_prefix_guard,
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
    # Lossless draft SWA sidecar (`draft_kv_swa_cap`): host sidecar capacity
    # (for lazy init under cpu_bytes_to_use="auto"), urgent/normal draft store
    # batches (batch_id -> [(block_id, slot_idx)]), and draft loads to unpack
    # ([(slot_idx, dst_block_id)]) alongside landed target loads.
    draft_sidecar_capacity: int = 0
    draft_urgent_stores: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    draft_stores: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    draft_loads: list[tuple[int, int]] = field(default_factory=list)
    # Compact HBM draft KV (TPU_RAIDEN_DRAFT_KV_HBM_SLOTS > 0): per-step
    # (target_block_id, draft_slot_id) LUT updates applied on workers in
    # bind_connector_metadata before any connector runs start_load_kv.
    draft_hbm_slot_updates: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class RaidenOffloadingWorkerMetadata(OffloadingWorkerMetadata):
    """Worker -> scheduler metadata: contains completed-job echoes and
    per-rank fence acks."""

    fenced_jobs: dict[int, int] = field(default_factory=dict)
    # Staged offload: per-rank acks of retired unpacks, by part id.
    unpacked_jobs: dict[int, int] = field(default_factory=dict)
    # Draft SWA sidecar: per-rank acks of completed draft store batches.
    draft_saved_batches: dict[int, int] = field(default_factory=dict)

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
        merged_draft_saved = dict(self.draft_saved_batches)
        for batch_id, v in other.draft_saved_batches.items():
            merged_draft_saved[batch_id] = merged_draft_saved.get(batch_id, 0) + v
        # completed_jobs and transfer_stats are inherited from vLLM base dataclass.
        return RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=merged_completed,
            # pyrefly: ignore[unexpected-keyword]
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
            fenced_jobs=merged_fenced,
            unpacked_jobs=merged_unpacked,
            draft_saved_batches=merged_draft_saved,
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
    # Per-block only: victim store. Skips window and store-ahead scans so a
    # held chunk is stored only when HBM reallocates one of its blocks
    # (`late_store`). Implies `late_store` and `hold_all_chunks`. Also set by
    # connector-level `victim_store: true` or `window_blocks: 0` with
    # `late_store: true`.
    victim: bool = False
    # Per-block late_store only: rescue every held block the pool pops fresh
    # this step, including unlisted async-load destination blocks
    # (WAITING_FOR_REMOTE_KVS requests are absent from scheduler_output).
    late_store_all_fresh: bool = False
    # Per-block only: load-side exclusive restore ("off", "auto", "demote",
    # "evict", "lazy_evict"). Deferred until the loading request is scheduled
    # and its blocks are cached in HBM. Implies `late_store`,
    # `late_store_all_fresh`, and `hold_all_chunks`.
    exclusive_restore: str = "off"
    # Optional minimum residence time (seconds) before a lazy_evict entry is
    # eligible for JIT eviction under DRAM pressure (0 disables the grace).
    lazy_evict_grace_s: float = 0.0
    # Shorthand bundle in `store_policy`: False/"off", "victim", True/"auto",
    # "demote", "evict", "lazy_evict", "load_demote", "load_evict", or
    # "load_lazy_evict". Also set via connector-level `exclusive_host_tier` or
    # `TPU_RAIDEN_WB_EXCLUSIVE`.
    exclusive: bool | str = False

    @staticmethod
    def _normalize_exclusive_mode(value: bool | str) -> str:
        if isinstance(value, bool):
            return "auto" if value else "off"
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in (
                "",
                "off",
                "victim",
                "auto",
                "demote",
                "evict",
                "lazy_evict",
                "load_demote",
                "load_evict",
                "load_lazy_evict",
            ):
                return norm or "off"
        raise ValueError(
            "exclusive mode must be bool or one of 'off', 'victim', 'auto', "
            "'demote', 'evict', 'lazy_evict', 'load_demote', 'load_evict', "
            f"'load_lazy_evict', got {value!r}"
        )

    @classmethod
    def from_extra_config(cls, extra_config: Mapping) -> WriteBackPolicy | None:
        """``None`` for the default write-through policy."""
        env_excl = (tpu_envs.TPU_RAIDEN_WB_EXCLUSIVE or "").strip().lower()
        policy = extra_config.get("store_policy")
        if (
            "exclusive_restore" in extra_config
            and extra_config["exclusive_restore"] is not None
        ):
            raw_er = extra_config["exclusive_restore"]
            if not isinstance(raw_er, str):
                raise ValueError(
                    "exclusive_restore must be a string ('off', 'auto', "
                    f"'demote', 'evict', or 'lazy_evict'), got {raw_er!r}"
                )
            norm_er = raw_er.strip().lower()
            if norm_er not in ("", "off", "auto", "demote", "evict", "lazy_evict"):
                raise ValueError(
                    "exclusive_restore must be 'off', 'auto', 'demote', "
                    f"'evict', or 'lazy_evict', got {raw_er!r}"
                )
            if norm_er not in ("", "off"):
                if policy is None or policy == "write_through":
                    raise ValueError(
                        f"exclusive_restore={raw_er!r} needs a write_back "
                        "store_policy with granularity 'block'"
                    )
                raise ValueError(
                    f"top-level exclusive_restore={raw_er!r} is not supported; "
                    "configure store_policy.exclusive_restore or "
                    "exclusive_host_tier instead"
                )
        if policy is None or policy == "write_through":
            if extra_config.get("victim_store"):
                raise ValueError("victim_store needs a write_back store_policy")
            if (
                "exclusive_host_tier" in extra_config
                and extra_config["exclusive_host_tier"] is not None
                and cls._normalize_exclusive_mode(extra_config["exclusive_host_tier"])
                != "off"
            ):
                raise ValueError("exclusive_host_tier needs a write_back store_policy")
            if env_excl and env_excl != "off":
                raise ValueError(
                    f"TPU_RAIDEN_WB_EXCLUSIVE={env_excl!r} needs a write_back "
                    "store_policy with granularity 'block'"
                )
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
        if written.granularity not in ("request", "block"):
            raise ValueError(
                f"store_policy granularity must be 'request' or 'block': {policy!r}"
            )
        if written.exclusive_restore not in (
            "off",
            "auto",
            "demote",
            "evict",
            "lazy_evict",
        ):
            raise ValueError(
                "store_policy exclusive_restore must be 'off', 'auto', "
                f"'demote', 'evict', or 'lazy_evict': {policy!r}"
            )
        grace_s = float(written.lazy_evict_grace_s)
        if not math.isfinite(grace_s) or grace_s < 0.0:
            raise ValueError(
                f"store_policy lazy_evict_grace_s must be finite >= 0: {policy!r}"
            )

        excl_mode = cls._normalize_exclusive_mode(written.exclusive)
        override_excl: str | None = None
        if (
            "exclusive_host_tier" in extra_config
            and extra_config["exclusive_host_tier"] is not None
        ):
            override_excl = cls._normalize_exclusive_mode(
                extra_config["exclusive_host_tier"]
            )
            excl_mode = override_excl
        if env_excl:
            override_excl = cls._normalize_exclusive_mode(env_excl)
            excl_mode = override_excl

        victim = bool(written.victim or extra_config.get("victim_store"))
        late_store = bool(written.late_store)
        late_store_all_fresh = bool(written.late_store_all_fresh)
        hold_all_chunks = bool(written.hold_all_chunks)
        exclusive_restore = written.exclusive_restore

        if written.window_blocks == 0 and written.granularity == "block" and late_store:
            victim = True
            late_store_all_fresh = True
            hold_all_chunks = True

        # Authoritative override (`exclusive_host_tier` or
        # `TPU_RAIDEN_WB_EXCLUSIVE`): reset conflicting victim / restore fields
        # so e.g. `"off"` disables `store_policy.exclusive`, `"victim"` clears
        # `exclusive_restore`, and `"load_demote"` clears `victim`.
        if override_excl is not None:
            if override_excl == "off":
                victim = False
                exclusive_restore = "off"
            elif override_excl == "victim":
                victim = True
                exclusive_restore = "off"
            elif override_excl in ("auto", "demote", "evict", "lazy_evict"):
                victim = True
                exclusive_restore = override_excl
            elif override_excl == "load_demote":
                victim = False
                exclusive_restore = "demote"
            elif override_excl == "load_evict":
                victim = False
                exclusive_restore = "evict"
            elif override_excl == "load_lazy_evict":
                victim = False
                exclusive_restore = "lazy_evict"

        if excl_mode != "off":
            if written.granularity != "block":
                raise ValueError(
                    f"store_policy exclusive ({excl_mode!r}) needs granularity "
                    f"'block': {policy!r}"
                )
            late_store = True
            late_store_all_fresh = True
            hold_all_chunks = True
            if override_excl is None:
                if excl_mode == "victim":
                    victim = True
                elif excl_mode in ("auto", "demote", "evict", "lazy_evict"):
                    victim = True
                    exclusive_restore = excl_mode
                elif excl_mode == "load_demote":
                    exclusive_restore = "demote"
                elif excl_mode == "load_evict":
                    exclusive_restore = "evict"
                elif excl_mode == "load_lazy_evict":
                    exclusive_restore = "lazy_evict"

        if victim:
            if written.granularity != "block":
                raise ValueError(
                    f"store_policy victim needs granularity 'block': {policy!r}"
                )
            late_store = True
            late_store_all_fresh = True
            hold_all_chunks = True

        if exclusive_restore != "off":
            if written.granularity != "block":
                raise ValueError(
                    f"store_policy exclusive_restore needs granularity 'block': "
                    f"{policy!r}"
                )
            late_store = True
            late_store_all_fresh = True
            hold_all_chunks = True

        if late_store_all_fresh and not late_store:
            raise ValueError(
                f"store_policy late_store_all_fresh needs late_store: {policy!r}"
            )
        if hold_all_chunks and written.granularity != "block":
            raise ValueError(
                f"store_policy hold_all_chunks needs granularity 'block': {policy!r}"
            )
        if late_store and written.granularity != "block":
            raise ValueError(
                f"store_policy late_store needs granularity 'block': {policy!r}"
            )

        written = dataclasses.replace(
            written,
            victim=victim,
            late_store=late_store,
            late_store_all_fresh=late_store_all_fresh,
            hold_all_chunks=hold_all_chunks,
            exclusive_restore=exclusive_restore,
            exclusive=excl_mode if excl_mode != "off" else False,
        )
        zero_window_ok = written.victim and written.window_blocks == 0
        if (
            written.window_blocks < 0
            or (written.window_blocks == 0 and not zero_window_ok)
            or written.max_requests_per_step <= 0
            or written.store_ahead_factor < 0
            or (written.store_ahead_factor == 0 and not written.victim)
        ):
            raise ValueError(f"store_policy options must be positive: {policy!r}")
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
        isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max <= min_idx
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
    _step_fresh_block_ids: set[int] | None = None
    _step_out_of_range_draft_reqs: set[str] | None = None
    _step_draft_candidates: (
        list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]] | None
    ) = None
    # Per-block write-back: rescan the window (`_watch_free_queue`).
    _wb_window_stale = True
    # Per-block write-back: blocks host loads took this step (`_wb_defer_load`).
    _wb_step_load_blocks = 0
    _wb_urgent: set[str] | None = None
    # Optional [min, max) chunk-index partition for P/D peer DRAM deduplication.
    _store_chunk_min: int = 0
    _store_chunk_max: int | None = None
    _queued_mru_local: bool = True
    # True when RaidenOffloadingManager accepted demote/evict exclusive restore.
    _exclusive_restore_active = False
    _RECENT_ERASE_S = 2.0
    _erase_miss_req_ids: set[str] | None = None
    # Unstaged unless the connector config asks for staging
    # (class default also covers instances built without __init__).
    _staged: StagedTransferScheduler | None = None
    _draft_sidecar_dir: DraftSwaSidecarDirectory | None = None
    _draft_prefix_guard: DraftSwaPrefixGuard | None = None
    _draft_sliding_window: int | None = None
    _draft_logical_block_tokens: int = 0
    _draft_store_acks: dict[int, int] | None = None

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
        self._step_fresh_block_ids: set[int] = set()
        self._step_out_of_range_draft_reqs: set[str] = set()
        self._step_draft_candidates: (
            list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]] | None
        ) = None
        extra_config = getattr(spec, "extra_config", None) or {}
        self._write_back = WriteBackPolicy.from_extra_config(extra_config)
        self._store_chunk_min, self._store_chunk_max = parse_store_chunk_index_range(
            extra_config
        )
        self._queued_mru_local = tpu_envs.VLLM_TPU_QUEUED_MRU_LOCAL
        if self._has_store_chunk_range():
            logger.info(
                "TPURaidenOffloadingConnector: store_chunk_index_range=[%d, %s)",
                self._store_chunk_min,
                "inf" if self._store_chunk_max is None else str(self._store_chunk_max),
            )
        # How deep into the oldest free blocks an allocation of n blocks may
        # look for consecutive ids (`contiguous_alloc`); <= 1 turns it off.
        scan_factor_env = tpu_envs.TPU_RAIDEN_CONTIGUOUS_ALLOC_SCAN_FACTOR
        self._contiguous_alloc_scan_factor = (
            scan_factor_env
            if scan_factor_env >= 0
            else int(extra_config.get("contiguous_alloc_scan_factor", 3))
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
        self._exclusive_restore_active = False
        if self._write_back is not None and self._write_back.exclusive_restore != "off":
            active_mode = self._raiden_manager.enable_exclusive_restore(
                self._write_back.exclusive_restore,
                lazy_evict_grace_s=self._write_back.lazy_evict_grace_s,
            )
            self._exclusive_restore_active = active_mode != "off"
        suppress_resident_refresh = self._exclusive_restore_active or (
            self._write_back is not None and self._write_back.victim
        )
        if suppress_resident_refresh:
            # Never re-promote HBM-resident chains to MRU in host DRAM on
            # request finish or partial flush so duplicates naturally evict
            # first; still promote an evicted block on prepare_store if its
            # host copy is still resident (0-DMA rescue).
            self._raiden_manager._lru_refresh_on_store = True
            if self._lru_refresh_on_finish or (
                tpu_envs.VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH
            ):
                logger.info(
                    "TPURaidenOffloadingConnector: suppressing finish/flush "
                    "whole-chain LRU refresh under exclusive/victim write-back "
                    "(victim=%s, exclusive_restore=%s; HBM-evicted resident "
                    "entries are still promoted on prepare_store)",
                    self._write_back.victim if self._write_back else False,
                    self._raiden_manager.exclusive_mode,
                )
            self._lru_refresh_on_finish = False
        if self._write_back is not None and (
            self._write_back.victim or self._write_back.late_store_all_fresh
        ):
            logger.info(
                "TPURaidenOffloadingConnector: write-back exclusive config: "
                "victim=%s, late_store_all_fresh=%s, window_blocks=%d, "
                "exclusive_restore=%s (active=%s)",
                self._write_back.victim,
                self._write_back.late_store_all_fresh,
                self._write_back.window_blocks,
                self._write_back.exclusive_restore,
                self._raiden_manager.exclusive_mode,
            )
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

        # Lossless draft SWA sidecar (draft_kv_swa_cap): main store holds target
        # KV only; this directory manages the bounded tail+root host draft pool.
        self._draft_store_acks: dict[int, int] = {}
        if isinstance(spec, TPURaidenStoreOffloadingSpec) and spec.draft_kv_swa_cap:
            sidecar_cap = spec.draft_sidecar_capacity_blocks
            draft_window = spec.draft_sliding_window
            assert sidecar_cap is not None and draft_window is not None
            self._draft_sliding_window = draft_window
            self._draft_logical_block_tokens = spec.logical_block_tokens
            self._draft_sidecar_dir = DraftSwaSidecarDirectory(
                capacity=sidecar_cap,
                sliding_window=draft_window,
                logical_block_tokens=spec.logical_block_tokens,
                root_blocks=spec.draft_kv_swa_root_blocks,
            )
            logger.info(
                "TPURaidenOffloadingConnector: draft_kv_swa_cap on (scheduler): "
                "sliding_window=%d, logical_block_tokens=%d, sidecar_blocks=%d, "
                "root_blocks=%d",
                draft_window,
                spec.logical_block_tokens,
                sidecar_cap,
                spec.draft_kv_swa_root_blocks,
            )

    def attach_kv_cache_manager(self, kv_cache_manager) -> None:
        """Attach the draft SWA prefix guard to the scheduler's KVCacheManager."""
        if (
            self._draft_sidecar_dir is not None
            and self._draft_sliding_window is not None
        ):
            self._draft_prefix_guard = attach_draft_swa_prefix_guard(
                kv_cache_manager,
                sliding_window=self._draft_sliding_window,
                logical_block_tokens=self._draft_logical_block_tokens,
            )
            if self._draft_prefix_guard.hbm_slot_dir is not None:
                self._draft_prefix_guard.hbm_slot_dir.offload_transport_active = True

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
                if self._write_back and self._write_back.window_blocks > 0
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

    def mark_free_queue_reordered(self) -> None:
        """Mark the per-block write-back window stale after external LRU rotation."""
        self._wb_window_stale = True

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
            if self._step_fresh_block_ids:
                self._step_fresh_block_ids.clear()
        else:
            self._step_fresh_block_ids = set(fresh)
            if not self._flush_real_reuse:
                fresh.clear()
            else:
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
        if (
            self._step_out_of_range_draft_reqs
            and self._step_draft_candidates is not None
        ):
            self._collect_out_of_range_draft_candidates(
                self._step_out_of_range_draft_reqs,
                self._step_draft_candidates,
            )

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
                "ahead of the window, %d unlisted fresh blocks late-stored",
                c["stored_chunks"],
                c["blocks_left_queue"],
                c["released_requests"],
                c["window_scans"],
                c["deferred_loads"],
                c["stored_ahead_blocks"],
                c["late_store_unlisted_blocks"],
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
            miss8k_parts = [
                f"{tag}={c[k]}/{c['miss8k_tok_' + tag]}"
                for k in sorted(c)
                if k.startswith("miss8k_") and not k.startswith("miss8k_tok_")
                for tag in (k.removeprefix("miss8k_"),)
            ]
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
                " ".join(miss8k_parts) or "-",
            )
            if self._exclusive_restore_active:
                logger.info(
                    "Raiden exclusive restore stats (mode=%s): deferred=%d "
                    "dropped=%d | demote calls=%d entries=%d | evict calls=%d "
                    "entries=%d discarded=%d | lazy marked=%d rescued=%d | "
                    "misses <%.0fs after erase=%d (%d tokens)",
                    self._raiden_manager.exclusive_mode,
                    mgr_stats.get("exclusive_restore_deferred", 0),
                    mgr_stats.get("exclusive_restore_dropped", 0),
                    mgr_stats.get("exclusive_demote_calls", 0),
                    mgr_stats.get("exclusive_demoted_entries", 0),
                    mgr_stats.get("exclusive_evict_calls", 0),
                    mgr_stats.get("exclusive_evicted_entries", 0),
                    mgr_stats.get("exclusive_discarded_entries", 0),
                    mgr_stats.get("exclusive_lazy_marked", 0),
                    mgr_stats.get("exclusive_lazy_rescued", 0),
                    self._RECENT_ERASE_S,
                    c["miss_erased_2s"],
                    c["miss_erased_2s_tokens"],
                )
            if mgr_stats:
                mgr_stats.clear()
        if self._draft_sidecar_dir is not None:
            d = self._draft_sidecar_dir
            g = self._draft_prefix_guard
            hbm_dir = g.hbm_slot_dir if g is not None else None
            hbm_suffix = (
                f" | compact_hbm {hbm_dir.active_slots}/{hbm_dir.capacity} "
                f"pinned={hbm_dir.pinned_blocks} allocs={hbm_dir.allocations} "
                f"evicts={hbm_dir.evictions} reallocs={hbm_dir.reallocations}"
                if hbm_dir is not None
                else ""
            )
            logger.info(
                "Raiden draft SWA stats: sidecar %d/%d ready, branch_caps=%d "
                "(%d chunks), store_skipped missing=%d full=%d | "
                "prefix_guard truncations=%d (%d blocks), missing_hbm=%d%s",
                len(d._ready_slots),
                d.capacity,
                d.branch_caps,
                d.branch_capped_chunks,
                d.store_skipped_missing_draft,
                d.store_skipped_full,
                g.truncations if g is not None else 0,
                g.truncated_blocks if g is not None else 0,
                len(g.missing_block_ids) if g is not None else 0,
                hbm_suffix,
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
        if policy.victim or policy.window_blocks <= 0:
            # Victim store: never store ahead of HBM reallocation.
            return picked, ahead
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
        # Any held block popped fresh (including unlisted async-load
        # destinations while WAITING_FOR_REMOTE_KVS) lost its old contents, so
        # it must always leave `_wb_owners` even when `late_store_all_fresh` is
        # off (otherwise a failed/aborted load leaves overwritten bytes tracked
        # under the old holder's key).
        unlisted = (fresh & self._wb_owners.keys()) - reused if fresh else set()
        gone = reused | unlisted
        if policy is not None and policy.late_store and fresh:
            # Reallocated this step before the window reached them: store now.
            # Holders registered this step are skipped (their last forward may
            # not have been fenced yet).
            new_holders = finished - passed
            realloc = reused & fresh
            if policy.late_store_all_fresh and unlisted:
                c["late_store_unlisted_blocks"] += len(unlisted)
                realloc |= unlisted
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

    def _collect_draft_store_candidate(
        self,
        req_id: str,
        keys: Sequence[OffloadKey],
        out: list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]],
    ) -> None:
        """Snapshot offered store chunks for the draft sidecar before target
        `prepare_store` skips locally resident (0-DMA demote rescue) or
        remotely deduped keys and before finished/released requests drop out
        of `_req_status`."""
        if self._draft_sidecar_dir is None or not keys:
            return
        req_status = self._req_status.get(req_id)
        if (
            req_status is None
            or not req_status.group_states
            or self.config.blocks_per_chunk != 1
        ):
            return
        gs = req_status.group_states[0]
        req_keys = gs.offload_keys
        block_ids = gs.block_ids
        if not req_keys or not block_ids:
            return
        urgent_reqs = self._wb_urgent or ()
        is_urgent = req_id in urgent_reqs
        skip_bids: set[int] = set()
        if not is_urgent and req_status.req.is_finished():
            # Non-urgent finished requests pack draft_stores in
            # get_transfer_results (after forward), so never read blocks
            # reallocated this step (matching upstream's jobs_to_flush check).
            skip_bids.update(self._current_batch_allocated_block_ids)
            if self._step_fresh_block_ids:
                skip_bids.update(self._step_fresh_block_ids)
        key_to_block = {
            key: bid
            for key, bid in zip(req_keys, block_ids)
            if bid != 0 and bid not in skip_bids
        }
        cand_keys: list[OffloadKey] = []
        cand_blocks: list[int] = []
        for key in keys:
            bid = key_to_block.get(key)
            if bid is None:
                continue
            cand_keys.append(key)
            cand_blocks.append(bid)
        if cand_keys:
            out.append(
                (
                    req_id,
                    list(req_keys),
                    req_status.req.num_tokens,
                    cand_keys,
                    cand_blocks,
                )
            )

    def _draft_sidecar_stores_enabled(self) -> bool:
        """Whether the local draft SWA sidecar has non-zero capacity to store
        blocks (False in cap-only mode with ``draft_kv_swa_sidecar_blocks=0``)."""
        return (
            self._draft_sidecar_dir is not None and self._draft_sidecar_dir.capacity > 0
        )

    def _allow_out_of_range_draft_stores(self) -> bool:
        """Whether chunks outside `store_chunk_index_range` should still populate
        the local draft SWA sidecar (only when remote reads can later reload
        those target chunks from peers, e.g., Prefill reading `< split` from
        Decode DRAM)."""
        return (
            self._draft_sidecar_stores_enabled()
            and self._has_store_chunk_range()
            and isinstance(self._raiden_manager, RaidenOffloadingManager)
            and self._raiden_manager.remote_reads_enabled
        )

    def _filter_store_keys_by_range(
        self, req_id: str, keys: list[OffloadKey]
    ) -> list[OffloadKey]:
        in_range = self._in_range_keys_for_req(req_id)
        if in_range is None:
            return keys
        filtered = [k for k in keys if k in in_range]
        skipped = len(keys) - len(filtered)
        if skipped and isinstance(self._raiden_manager, RaidenOffloadingManager):
            self._raiden_manager.record_store_range_skipped(skipped)
        return filtered

    def _collect_out_of_range_draft_candidates(
        self,
        req_ids: Iterable[str],
        out: list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]],
    ) -> None:
        """Offer finished requests' computed out-of-range chunks to the local
        draft sidecar without holding them in target write-back or storing
        target KV outside `store_chunk_index_range`."""
        if (
            not self._draft_sidecar_stores_enabled()
            or self.config.blocks_per_chunk != 1
        ):
            return
        group_config = self.config.kv_group_configs[0]
        for req_id in req_ids:
            req_status = self._req_status.get(req_id)
            if req_status is None or not req_status.group_states:
                continue
            req = req_status.req
            if req.status is RequestStatus.FINISHED_ABORTED:
                num_tokens_after_batch = req.num_computed_tokens
            else:
                num_tokens_after_batch = max(req.num_prompt_tokens, req.num_tokens - 1)
            num_offloadable_tokens = self._calc_num_offloadable_tokens(
                req_status, num_tokens_after_batch
            )
            gs = req_status.group_states[0]
            num_chunks = req_status.storable_chunks(
                group_config, gs, num_offloadable_tokens
            )
            if num_chunks <= 0:
                continue
            out_of_range_keys = [
                gs.offload_keys[ci]
                for ci in range(num_chunks)
                if not self._chunk_in_store_range(ci)
            ]
            if out_of_range_keys:
                self._collect_draft_store_candidate(req_id, out_of_range_keys, out)

    def _use_filtered_draft_keys(self, req_id: str, allow_oor_draft: bool) -> bool:
        """Whether `limited()` should narrow draft candidates to in-range keys.

        True when out-of-range draft stores are disabled, or when the request
        is already finished (finished requests receive one-shot out-of-range
        capture at finish time in `_collect_out_of_range_draft_candidates`;
        re-offering out-of-range keys later during request-granularity
        write-back flush could read blocks reallocated in an earlier step).
        """
        if not allow_oor_draft:
            return True
        if (
            self._step_out_of_range_draft_reqs
            and req_id in self._step_out_of_range_draft_reqs
        ):
            return True
        req_status = self._req_status.get(req_id)
        return req_status is not None and req_status.req.is_finished()

    def _wb_build_partial(
        self,
        scheduler_output: SchedulerOutput,
        *,
        draft_candidates: (
            list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]] | None
        ) = None,
    ):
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
        allow_oor_draft = self._allow_out_of_range_draft_stores()
        manager = self.manager
        prepare_store = manager.prepare_store

        def limited(keys, req_context):
            only = by_ctx.get(id(req_context))
            if only is not None:
                keys = [k for k in keys if k in only]
            draft_keys = keys
            if only is None and has_range:
                keys = self._filter_store_keys_by_range(req_context.req_id, keys)
                if self._use_filtered_draft_keys(req_context.req_id, allow_oor_draft):
                    draft_keys = keys
            if draft_candidates is not None and draft_keys:
                self._collect_draft_store_candidate(
                    req_context.req_id, draft_keys, draft_candidates
                )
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

    def _build_meta_with_chunk_range(
        self,
        scheduler_output: SchedulerOutput,
        *,
        draft_candidates: (
            list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]] | None
        ) = None,
    ):
        """`super().build_connector_meta` with `prepare_store` filtered to
        `[store_chunk_min, store_chunk_max)` (write-through / request write-back)
        and optional draft sidecar candidate capture."""
        has_range = self._has_store_chunk_range()
        allow_oor_draft = self._allow_out_of_range_draft_stores()
        manager = self.manager
        prepare_store = manager.prepare_store

        def limited(keys, req_context):
            draft_keys = keys
            if has_range:
                keys = self._filter_store_keys_by_range(req_context.req_id, keys)
                if self._use_filtered_draft_keys(req_context.req_id, allow_oor_draft):
                    draft_keys = keys
            if draft_candidates is not None and draft_keys:
                self._collect_draft_store_candidate(
                    req_context.req_id, draft_keys, draft_candidates
                )
            return prepare_store(keys, req_context)

        manager.prepare_store = limited
        try:
            return super().build_connector_meta(scheduler_output)
        finally:
            manager.prepare_store = prepare_store

    def _release_scheduled_exclusive(self, scheduler_output: SchedulerOutput) -> None:
        """Apply deferred demote/evict for requests scheduled this step, whose
        loaded blocks are now cached in HBM; drop preempted requests so their
        host copies stay intact."""
        manager = self._raiden_manager
        preempted = set(scheduler_output.preempted_req_ids or ())
        for req_id in preempted:
            manager.drop_pending_exclusive(req_id)
        scheduled = [req.req_id for req in scheduler_output.scheduled_new_reqs]
        cached = scheduler_output.scheduled_cached_reqs
        if cached is not None and cached.resumed_req_ids:
            scheduled.extend(cached.resumed_req_ids)
        if scheduled:
            manager.release_pending_exclusive(
                req_id for req_id in scheduled if req_id not in preempted
            )

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        try:
            return self._build_connector_meta_impl(scheduler_output)
        finally:
            if self._step_fresh_block_ids:
                self._step_fresh_block_ids.clear()
            if self._step_out_of_range_draft_reqs:
                self._step_out_of_range_draft_reqs.clear()
            self._step_draft_candidates = None
            if self._draft_prefix_guard is not None:
                self._draft_prefix_guard.reallocated_missing.clear()

    def _build_connector_meta_impl(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        if self._exclusive_restore_active:
            self._release_scheduled_exclusive(scheduler_output)
        # This step's fresh blocks, before the base's _update_req_states
        # clears the watch (TPU_RAIDEN_STAGED_RESCUE).
        reallocated = (
            set(self._fresh_block_ids)
            if self._staged_rescue and self._fresh_block_ids is not None
            else None
        )
        self._wb_step_load_blocks = 0
        draft_stores_enabled = self._draft_sidecar_stores_enabled()
        draft_store_candidates: (
            list[tuple[str, list[OffloadKey], int, list[OffloadKey], list[int]]] | None
        ) = [] if draft_stores_enabled else None
        if (
            draft_store_candidates is not None
            and self._allow_out_of_range_draft_stores()
        ):
            orig_finished = set(scheduler_output.finished_req_ids or ())
            if orig_finished:
                self._step_out_of_range_draft_reqs = orig_finished
                self._step_draft_candidates = draft_store_candidates
        dedup_cached = (
            isinstance(self._raiden_manager, RaidenOffloadingManager)
            and self._raiden_manager.dedup_remote_stores_enabled
        )
        if dedup_cached:
            self._raiden_manager.begin_store_dedup_cache()
        try:
            if self._write_back is not None and self._write_back.per_block:
                scheduler_output = self._write_back_output_blocks(scheduler_output)
                meta = self._wb_build_partial(
                    scheduler_output, draft_candidates=draft_store_candidates
                )
            else:
                if self._write_back is not None:
                    scheduler_output = self._write_back_output(scheduler_output)
                wrap_store = self._has_store_chunk_range() or (
                    draft_store_candidates is not None
                    and self.__dict__.get("manager") is not None
                )
                if wrap_store:
                    meta = self._build_meta_with_chunk_range(
                        scheduler_output, draft_candidates=draft_store_candidates
                    )
                else:
                    meta = super().build_connector_meta(scheduler_output)
        finally:
            if dedup_cached:
                self._raiden_manager.end_store_dedup_cache()
        assert isinstance(meta, OffloadingConnectorMetadata)
        urgent_reqs = getattr(self, "_wb_urgent", None) or set()
        self._wb_urgent = set()
        draft_urgent_stores: dict[int, list[tuple[int, int]]] = {}
        draft_stores: dict[int, list[tuple[int, int]]] = {}
        if draft_stores_enabled:
            assert self._draft_sidecar_dir is not None
            if self._draft_store_acks is None:
                self._draft_store_acks = {}
            flush_ids = meta.jobs_to_flush or set()
            missing_blocks = (
                self._draft_prefix_guard.missing_block_ids
                if self._draft_prefix_guard is not None
                else frozenset()
            )
            urgent_missing_blocks = (
                missing_blocks | self._draft_prefix_guard.reallocated_missing
                if self._draft_prefix_guard is not None
                and self._draft_prefix_guard.reallocated_missing
                else missing_blocks
            )
            per_req_draft: dict[
                str, tuple[list[OffloadKey], int, list[OffloadKey], list[int]]
            ] = {}
            flushed_non_urgent_reqs: set[str] = set()
            for job_id, job in meta.store_jobs.items():
                if job_id in flush_ids and job.req_id not in urgent_reqs:
                    flushed_non_urgent_reqs.add(job.req_id)
                    continue
                req_status = self._req_status.get(job.req_id)
                if req_status is None or not req_status.group_states:
                    continue
                src_spec, dst_spec = job.src_spec, job.dst_spec
                assert isinstance(src_spec, GPULoadStoreSpec)
                assert isinstance(dst_spec, RaidenLoadStoreSpec)
                entry = per_req_draft.get(job.req_id)
                if entry is None:
                    per_req_draft[job.req_id] = (
                        list(req_status.group_states[0].offload_keys),
                        req_status.req.num_tokens,
                        list(dst_spec.keys),
                        src_spec.block_ids.tolist(),
                    )
                else:
                    entry[2].extend(dst_spec.keys)
                    entry[3].extend(src_spec.block_ids.tolist())
            for (
                req_id,
                req_keys,
                req_num_tokens,
                cand_keys,
                cand_blocks,
            ) in draft_store_candidates or ():
                if req_id in flushed_non_urgent_reqs:
                    continue
                entry = per_req_draft.get(req_id)
                if entry is None:
                    per_req_draft[req_id] = (
                        req_keys,
                        req_num_tokens,
                        list(cand_keys),
                        list(cand_blocks),
                    )
                else:
                    entry[2].extend(cand_keys)
                    entry[3].extend(cand_blocks)
            urgent_entries: list[tuple[OffloadKey, int]] = []
            normal_entries: list[tuple[OffloadKey, int]] = []
            seen_urgent: set[OffloadKey] = set()
            seen_normal: set[OffloadKey] = set()
            hbm_slot_dir = (
                self._draft_prefix_guard.hbm_slot_dir
                if self._draft_prefix_guard is not None
                else None
            )
            for req_id, (
                req_keys,
                req_num_tokens,
                store_keys,
                store_blocks,
            ) in per_req_draft.items():
                is_urgent = req_id in urgent_reqs
                entries = self._draft_sidecar_dir.select_store_entries(
                    req_keys=req_keys,
                    req_num_tokens=req_num_tokens,
                    store_keys=store_keys,
                    store_blocks=store_blocks,
                    missing_block_ids=(
                        urgent_missing_blocks if is_urgent else missing_blocks
                    ),
                )
                target = urgent_entries if is_urgent else normal_entries
                seen = seen_urgent if is_urgent else seen_normal
                for key, bid in entries:
                    if key in seen:
                        continue
                    src_id = bid
                    if hbm_slot_dir is not None:
                        src_id = (
                            hbm_slot_dir.get_reallocated_old_slot(bid)
                            if is_urgent
                            else hbm_slot_dir.get_slot(bid)
                        )
                        if src_id <= 0:
                            self._draft_sidecar_dir.store_skipped_missing_draft += 1
                            continue
                    seen.add(key)
                    target.append((key, src_id))
            if urgent_entries:
                reserved = self._draft_sidecar_dir.reserve_store_batch(urgent_entries)
                if reserved is not None:
                    batch_id, block_slot_pairs = reserved
                    self._draft_store_acks[batch_id] = 0
                    draft_urgent_stores[batch_id] = block_slot_pairs
            if normal_entries:
                reserved = self._draft_sidecar_dir.reserve_store_batch(normal_entries)
                if reserved is not None:
                    batch_id, block_slot_pairs = reserved
                    self._draft_store_acks[batch_id] = 0
                    draft_stores[batch_id] = block_slot_pairs

        if self._staged is not None:
            result_meta = self._build_staged_meta(
                meta, self._staged, urgent_reqs, reallocated=reallocated
            )
            self._attach_draft_meta(
                result_meta,
                draft_urgent_stores=draft_urgent_stores,
                draft_stores=draft_stores,
            )
            return result_meta

        manager = self._raiden_manager
        marked_remote_hashes: list[bytes] = []
        if isinstance(manager, RaidenOffloadingManager):
            for job in meta.load_jobs.values():
                src_spec = job.src_spec
                if (
                    isinstance(src_spec, RaidenLoadStoreSpec)
                    and src_spec.pinned
                    and src_spec.remote_slices
                ):
                    marked_remote_hashes.extend(
                        manager.mark_step_remote_loads(src_spec.remote_slices)
                    )

        try:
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

            # Handle jobs_to_flush and urgent late stores BEFORE submitting new
            # load jobs: a host load may write into a freshly reallocated block
            # that a late store or previously launched window store is still
            # reading.
            # - Cancel fence-pending stores before they start.
            # - Synchronously drain launched stores so DMA finishes before blocks
            #   are overwritten by either loads or this step's forward.
            finished_store_ids: list[int] = []
            finished_loads: dict[int, str] = {}
            failed_load_req_ids: set[str] = set()
            flush_ids = (meta.jobs_to_flush or set()) | late_ids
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

            # Submit load jobs after drains complete: destination HBM blocks are
            # safe to write into.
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
        finally:
            if marked_remote_hashes and isinstance(manager, RaidenOffloadingManager):
                manager.clear_step_remote_loads(marked_remote_hashes)

        # Collect completed/drained jobs for the worker echo channel.
        for finished_job in list(drained) + manager.poll_finished_jobs():
            if finished_job.op == AdmissionOp.STORE:
                finished_store_ids.append(finished_job.job_id)
            else:
                assert finished_job.req_id is not None
                finished_loads[finished_job.job_id] = finished_job.req_id
                if not finished_job.success:
                    failed_load_req_ids.add(finished_job.req_id)
        if self._exclusive_restore_active and failed_load_req_ids:
            for req_id in failed_load_req_ids:
                manager.drop_pending_exclusive(req_id)

        # Return empty load_jobs/store_jobs: workers act as passive DMA endpoints.
        result_meta = RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            # pyrefly: ignore[unexpected-keyword]
            jobs_to_flush=meta.jobs_to_flush,
            fence_job_ids=new_fence_ids,
            finished_store_job_ids=finished_store_ids,
            finished_load_jobs=finished_loads,
            failed_load_req_ids=failed_load_req_ids,
        )
        self._attach_draft_meta(
            result_meta,
            draft_urgent_stores=draft_urgent_stores,
            draft_stores=draft_stores,
        )
        return result_meta

    def _attach_draft_meta(
        self,
        result_meta: RaidenOffloadingConnectorMetadata,
        *,
        draft_urgent_stores: dict[int, list[tuple[int, int]]],
        draft_stores: dict[int, list[tuple[int, int]]],
    ) -> None:
        if self._draft_sidecar_dir is None:
            return
        hbm_slot_dir = (
            self._draft_prefix_guard.hbm_slot_dir
            if self._draft_prefix_guard is not None
            else None
        )
        draft_loads: list[tuple[int, int]] = []
        for job_id, req_id in result_meta.finished_load_jobs.items():
            pairs = self._draft_sidecar_dir.take_load_pairs(job_id)
            if pairs and req_id not in result_meta.failed_load_req_ids:
                if hbm_slot_dir is not None:
                    draft_loads.extend(
                        (
                            sidecar_slot,
                            hbm_slot_dir.require_slot(
                                dst_block,
                                context=f"offload_draft_load req_id={req_id}",
                            ),
                        )
                        for sidecar_slot, dst_block in pairs
                    )
                else:
                    draft_loads.extend(pairs)
        result_meta.draft_sidecar_capacity = self._draft_sidecar_dir.capacity
        result_meta.draft_urgent_stores = draft_urgent_stores
        result_meta.draft_stores = draft_stores
        result_meta.draft_loads = draft_loads
        if hbm_slot_dir is not None:
            result_meta.draft_hbm_slot_updates = hbm_slot_dir.take_slot_updates()

    def _draft_swa_effective_tokens(self, request: Request) -> int:
        if self._draft_prefix_guard is not None:
            return self._draft_prefix_guard.effective_request_tokens(request)
        return int(request.num_tokens)

    def _lookup(self, req_status, max_num_new_tokens: int | None = None) -> int | None:
        raw_hit = super()._lookup(req_status, max_num_new_tokens)
        if self._draft_sidecar_dir is None or not raw_hit:
            return raw_hit
        group_config = self.config.kv_group_configs[0]
        tokens_per_chunk = group_config.tokens_per_chunk
        local_chunks = req_status.num_locally_computed_tokens // tokens_per_chunk
        host_chunks = raw_hit // tokens_per_chunk
        keys = req_status.group_states[0].offload_keys[
            local_chunks : local_chunks + host_chunks
        ]
        safe_host_chunks = self._draft_sidecar_dir.cap_host_hit_chunks(
            prompt_tokens=self._draft_swa_effective_tokens(req_status.req),
            local_chunks=local_chunks,
            candidate_host_chunks=host_chunks,
            keys=keys,
        )
        return safe_host_chunks * tokens_per_chunk

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens:
            self._align_load_blocks_to_host_order(request, blocks)
            guard = self._draft_prefix_guard
            if guard is not None and guard.hbm_slot_dir is not None and blocks.blocks:
                from vllm_torchtpu.offload.draft_swa import draft_swa_first_block

                eff_tokens = guard.effective_request_tokens(request)
                first_swa = draft_swa_first_block(
                    max(1, eff_tokens),
                    guard.sliding_window,
                    guard.logical_block_tokens,
                )
                req_status = self._req_status.get(request.request_id)
                local_full_blocks = (
                    req_status.num_locally_computed_tokens // guard.logical_block_tokens
                    if req_status is not None
                    else 0
                )
                guard.hbm_slot_dir.pin_request_window(
                    request.request_id,
                    blocks.blocks[0],
                    window_start=first_swa,
                    alloc_start=local_full_blocks,
                    release_fresh_outside_window=True,
                )
            self._prepare_draft_sidecar_load(request)
            self._seed_loaded_hbm_eviction_hits(request)

    def _prepare_draft_sidecar_load(self, request: Request) -> None:
        if self._draft_sidecar_dir is None:
            return
        req_status = self._req_status.get(request.request_id)
        if req_status is None or len(req_status.transfer_jobs) != 1:
            return
        job_id = next(iter(req_status.transfer_jobs))
        job = self._current_batch_load_jobs.get(job_id)
        if job is None or len(self.config.kv_group_configs) != 1:
            return
        src_spec, dst_spec = job.src_spec, job.dst_spec
        assert isinstance(src_spec, RaidenLoadStoreSpec)
        assert isinstance(dst_spec, GPULoadStoreSpec)
        if not src_spec.pinned:
            return
        tokens_per_chunk = self.config.kv_group_configs[0].tokens_per_chunk
        local_chunks = req_status.num_locally_computed_tokens // tokens_per_chunk
        prepared = self._draft_sidecar_dir.prepare_load(
            load_id=job_id,
            keys=src_spec.keys,
            device_block_ids=dst_spec.block_ids.tolist(),
            prompt_tokens=self._draft_swa_effective_tokens(request),
            local_chunks=local_chunks,
        )
        if prepared is None:
            # A required draft slot was evicted between lookup and alloc;
            # abandon target pins and remote reservations, then fail the load
            # cleanly so vLLM recomputes without livelock.
            if src_spec.remote_slices is not None:
                self._raiden_manager.abandon_load(
                    src_spec.keys, remote_slices=src_spec.remote_slices
                )
                src_spec.remote_slices = None
            else:
                self._raiden_manager.abandon_load(src_spec.keys)
            src_spec.pinned = False
            return
        _, target_only_blocks = prepared
        if self._draft_prefix_guard is not None and target_only_blocks:
            self._draft_prefix_guard.mark_draft_missing(target_only_blocks)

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

    def _seed_loaded_hbm_eviction_hits(self, request: Request) -> None:
        """Seed HBM SLRU hit counts on blocks restored from external tiers.

        Local DRAM loads receive ``+1`` hit toward HBM's ``protect_hits``
        threshold; remote peer RDMA loads receive ``max(protect_hits, 2)``
        so high-cost remote prefixes enter HBM's protected segment on free.
        """
        if not tpu_envs.VLLM_TPU_EVICT_SEED_LOADED_HITS or self._block_pool is None:
            return
        from vllm_torchtpu.core.reuse_aware_eviction import (
            SegmentedFreeBlockQueue,
            seed_loaded_block_hits,
        )

        free_queue = self._block_pool.free_block_queue
        if (
            not isinstance(free_queue, SegmentedFreeBlockQueue)
            or free_queue.protect_hits <= 0
        ):
            return
        req_status = self._req_status.get(request.request_id)
        if req_status is None or len(req_status.transfer_jobs) != 1:
            return
        job = self._current_batch_load_jobs.get(next(iter(req_status.transfer_jobs)))
        if job is None:
            return
        src_spec, dst_spec = job.src_spec, job.dst_spec
        if not isinstance(src_spec, RaidenLoadStoreSpec) or not src_spec.pinned:
            return
        block_ids = dst_spec.block_ids.tolist()
        if len(block_ids) != len(src_spec.keys):
            return
        remote_slices = src_spec.remote_slices or {}
        local_bids: list[int] = []
        remote_bids: list[int] = []
        for key, bid in zip(src_spec.keys, block_ids, strict=True):
            if key in remote_slices:
                remote_bids.append(int(bid))
            else:
                local_bids.append(int(bid))
        if local_bids:
            seed_loaded_block_hits(free_queue, local_bids, 1)
        if remote_bids:
            seed_loaded_block_hits(
                free_queue, remote_bids, max(free_queue.protect_hits, 2)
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
        if self._exclusive_restore_active:
            # A request restarting lookup (e.g. after a composed MultiConnector
            # load failed on a sibling connector) did not retain its prior
            # loaded blocks in HBM; keep their host copies intact.
            self._raiden_manager.drop_pending_exclusive(request.request_id)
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
                raw_req_max if type(raw_req_max) is int and raw_req_max >= 0 else None
            )
            max_caps = [c for c in (arg_max, req_max) if c is not None]
            cap = min(max_caps) if max_caps else None
            if (
                (req_status is None or not req_status.transfer_jobs)
                and (cap is None or cap > 0)
                and self._is_offload_lookup_aligned(num_computed_tokens)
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
        if (
            self._offload_stats
            and result[0] is not None
            and self._exclusive_restore_active
        ):
            self._count_recent_erase_miss(request, num_computed_tokens, result[0])
        return result

    def _count_recent_erase_miss(
        self, request: Request, num_computed_tokens: int, num_hit_tokens: int
    ) -> None:
        """Stats only: once per request, count a miss whose first missing key
        was erased by exclusive evict less than ``_RECENT_ERASE_S`` ago."""
        if self._raiden_manager.exclusive_mode not in ("evict", "lazy_evict"):
            return
        seen = self._erase_miss_req_ids
        if seen is None:
            seen = self._erase_miss_req_ids = set()
        req_id = request.request_id
        if req_id in seen:
            return
        stop = num_computed_tokens + num_hit_tokens
        missing = request.num_prompt_tokens - stop
        if missing <= 0:
            return
        found = self._prefix_offload_keys(request, stop)
        if found is None or not found[1]:
            return
        age = self._raiden_manager.erased_age(found[1][0])
        if not 0.0 <= age < self._RECENT_ERASE_S:
            return
        seen.add(req_id)
        self.wb_counters["miss_erased_2s"] += 1
        self.wb_counters["miss_erased_2s_tokens"] += missing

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
            or policy.window_blocks <= 0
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
        if event == "erased" and 0.0 <= age < self._RECENT_ERASE_S:
            c["miss8k_erased_lt2s"] += 1
            c["miss8k_tok_erased_lt2s"] += missing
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
        if self._raiden_manager.count_resident_prefix(keys[-1:]):
            self.wb_counters["lookup_stale_head"] += 1
            self.wb_counters["lookup_stale_head_tokens"] += len(keys) * tokens_per_chunk

    def request_finished(self, request: Request, *args, **kwargs):
        traced = getattr(self, "_traced_req_ids", None)
        if traced:
            traced.discard(request.request_id)
        if self._exclusive_restore_active:
            self._raiden_manager.drop_pending_exclusive(request.request_id)
            if self._erase_miss_req_ids:
                self._erase_miss_req_ids.discard(request.request_id)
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
        TPU_RAIDEN_LRU_REFRESH=2 the finish already refreshed it; suppressed
        under victim / exclusive restore so HBM-resident heads are not promoted
        back to MRU in host DRAM.)"""
        if self._exclusive_restore_active or (
            self._write_back is not None and self._write_back.victim
        ):
            return
        if (
            tpu_envs.VLLM_TPU_OFFLOAD_TOUCH_ON_FINISH
            and not self._lru_refresh_on_finish
        ):
            self._refresh_chain(req_id)

    def _is_offload_lookup_aligned(self, num_local_tokens: int) -> bool:
        """Whether ``num_local_tokens`` lands on chunk boundaries for every
        fine-hashed group (matching `_patch_vllm_offload_fine_prefix_alignment`)."""
        return is_offload_lookup_aligned(self.config.kv_group_configs, num_local_tokens)

    def touch_local_on_arrival(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """Zero-RPC arrival-time refresh of local host DRAM and draft SWA
        sidecar entries past ``num_local_tokens``."""
        if request.skip_reading_prefix_cache or not request.block_hashes:
            return 0, 0
        found = self._prefix_offload_keys(request, num_local_tokens)
        if found is None or not found[1]:
            return 0, 0
        tokens_per_chunk, keys = found
        dram_touched = (
            self._raiden_manager.touch_local_resident(keys)
            if isinstance(self._raiden_manager, RaidenOffloadingManager)
            else 0
        )
        sidecar_touched = 0
        sidecar = self._draft_sidecar_dir
        if sidecar is not None and sidecar.capacity > 0:
            from vllm_torchtpu.offload.draft_swa import draft_swa_first_block

            eff_tokens = self._draft_swa_effective_tokens(request)
            first_swa = draft_swa_first_block(
                max(1, eff_tokens),
                sidecar.sliding_window,
                sidecar.logical_block_tokens,
            )
            start_chunk = num_local_tokens // tokens_per_chunk
            tail_keys = [
                key
                for idx, key in enumerate(keys)
                if (start_chunk + idx) >= first_swa
                or (start_chunk + idx) < sidecar.root_blocks
            ]
            if tail_keys:
                sidecar_touched = sidecar.touch_existing_keys(tail_keys)
        return dram_touched, sidecar_touched

    def touch_queued_prefix(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """Non-blocking periodic pure-MRU refresh for a queued request.

        Refreshes local-owned DRAM chunks past ``num_local_tokens`` (0 RPCs)
        and dispatches non-blocking UDP touch hints for peer-owned prefix
        chunks outside ``[store_chunk_min, store_chunk_max)``.
        """
        if request.skip_reading_prefix_cache or not request.block_hashes:
            return 0, 0
        if not isinstance(self._raiden_manager, RaidenOffloadingManager):
            return 0, 0
        do_remote = (
            self._has_store_chunk_range() and self._raiden_manager.remote_touch_enabled
        )
        if not self._queued_mru_local and not do_remote:
            return 0, 0
        found = self._prefix_offload_keys(request, 0)
        if found is None or not found[1]:
            return 0, 0
        tokens_per_chunk, all_keys = found
        local_touched = 0
        if self._queued_mru_local:
            local_start = max(
                num_local_tokens // tokens_per_chunk, self._store_chunk_min
            )
            local_keys = all_keys[local_start : self._store_chunk_max]
            if local_keys:
                local_touched = self._raiden_manager.touch_local_resident(local_keys)
        remote_sent = 0
        if do_remote:
            remote_keys = list(all_keys[: self._store_chunk_min])
            if self._store_chunk_max is not None:
                remote_keys.extend(all_keys[self._store_chunk_max :])
            if remote_keys:
                remote_sent = self._raiden_manager.send_remote_touch(remote_keys[:256])
        return local_touched, remote_sent

    def has_probeable_external_prefix(
        self, request: Request, num_local_tokens: int
    ) -> bool:
        """O(1) zero-RPC check: True iff at least one full external chunk
        remains past ``num_local_tokens`` for every offloaded prefix group."""
        if request.skip_reading_prefix_cache or not self._is_offload_lookup_aligned(
            num_local_tokens
        ):
            return False
        limit = max(request.num_tokens - 1, 0)
        if num_local_tokens >= limit:
            return False
        num_hashes = len(request.block_hashes)
        has_group = False
        for group_config in self.config.kv_group_configs:
            if group_config.is_eagle_group:
                continue
            if group_config.sliding_window_size_in_chunks is not None:
                return False
            has_group = True
            start_chunk = num_local_tokens // group_config.tokens_per_chunk
            first_idx = (start_chunk + 1) * group_config.hashes_per_chunk - 1
            if first_idx >= num_hashes:
                return False
        return has_group

    def peek_external_prefix_tokens_by_tier(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """Return ``(local_host_tokens, remote_peer_tokens)`` past
        ``num_local_tokens`` resident in the offload store.

        Side-effect free (see `TieredExternalPrefixProbe`). Prefix groups only:
        if a sliding-window group is offloaded the estimate is ``(0, 0)``.
        """
        if not self.has_probeable_external_prefix(request, num_local_tokens):
            return 0, 0
        block_hashes = request.block_hashes
        limit = max(request.num_tokens - 1, 0)
        hit_end: int | None = None
        mgr = self._raiden_manager
        raiden_mgr = mgr if isinstance(mgr, RaidenOffloadingManager) else None
        remote_mgr = (
            raiden_mgr
            if raiden_mgr is not None and raiden_mgr.remote_reads_enabled
            else None
        )
        group_tiers: list[tuple[int, int, list[bool]]] = []
        for group_config in self.config.kv_group_configs:
            if group_config.is_eagle_group:
                continue
            if group_config.sliding_window_size_in_chunks is not None:
                return 0, 0
            tokens_per_chunk = group_config.tokens_per_chunk
            hashes_per_chunk = group_config.hashes_per_chunk
            start_chunk = num_local_tokens // tokens_per_chunk
            key_indices = range(
                (start_chunk + 1) * hashes_per_chunk - 1,
                len(block_hashes),
                hashes_per_chunk,
            )
            group_idx = group_config.group_idx
            if remote_mgr is not None:
                keys = [
                    make_offload_key(block_hashes[idx], group_idx)
                    for idx in key_indices
                ]
                is_remote = remote_mgr.count_resident_prefix_tiers(keys)
                num_chunks = len(is_remote)
                if self._draft_sidecar_dir is not None and num_chunks > 0:
                    num_chunks = self._draft_sidecar_dir.cap_host_hit_chunks(
                        prompt_tokens=self._draft_swa_effective_tokens(request),
                        local_chunks=start_chunk,
                        candidate_host_chunks=num_chunks,
                        keys=keys[:num_chunks],
                    )
                    is_remote = is_remote[:num_chunks]
                if num_chunks == 0:
                    return 0, 0
                group_tiers.append((start_chunk, tokens_per_chunk, is_remote))
            elif raiden_mgr is not None:
                # Local-only Raiden manager: pass a lazy generator so a
                # block-0 miss stops after the first probe batch instead of
                # materializing offload keys for the entire prompt.
                keys_gen = (
                    make_offload_key(block_hashes[idx], group_idx)
                    for idx in key_indices
                )
                num_chunks = raiden_mgr.count_resident_prefix(keys_gen)
                if num_chunks == 0:
                    return 0, 0
                if self._draft_sidecar_dir is not None:
                    hit_keys = [
                        make_offload_key(block_hashes[idx], group_idx)
                        for idx in key_indices[:num_chunks]
                    ]
                    num_chunks = self._draft_sidecar_dir.cap_host_hit_chunks(
                        prompt_tokens=self._draft_swa_effective_tokens(request),
                        local_chunks=start_chunk,
                        candidate_host_chunks=num_chunks,
                        keys=hit_keys,
                    )
                    if num_chunks == 0:
                        return 0, 0
            else:
                keys = [
                    make_offload_key(block_hashes[idx], group_idx)
                    for idx in key_indices
                ]
                num_chunks = mgr.count_resident_prefix(keys)
                if num_chunks == 0:
                    return 0, 0
                if self._draft_sidecar_dir is not None:
                    num_chunks = self._draft_sidecar_dir.cap_host_hit_chunks(
                        prompt_tokens=self._draft_swa_effective_tokens(request),
                        local_chunks=start_chunk,
                        candidate_host_chunks=num_chunks,
                        keys=keys[:num_chunks],
                    )
                    if num_chunks == 0:
                        return 0, 0
            group_end = (start_chunk + num_chunks) * tokens_per_chunk
            hit_end = group_end if hit_end is None else min(hit_end, group_end)
        if hit_end is None:
            return 0, 0
        total_end = min(hit_end, limit)
        total_ext = max(0, total_end - num_local_tokens)
        if total_ext == 0:
            return 0, 0
        if remote_mgr is None:
            return total_ext, 0
        if len(group_tiers) == 1:
            start_chunk, tokens_per_chunk, is_remote = group_tiers[0]
            remote_tokens = 0
            for idx, chunk_remote in enumerate(is_remote):
                if not chunk_remote:
                    continue
                lo = max((start_chunk + idx) * tokens_per_chunk, num_local_tokens)
                hi = min((start_chunk + idx + 1) * tokens_per_chunk, total_end)
                if hi > lo:
                    remote_tokens += hi - lo
            return total_ext - remote_tokens, remote_tokens
        intervals: list[tuple[int, int]] = []
        for start_chunk, tokens_per_chunk, is_remote in group_tiers:
            for idx, chunk_remote in enumerate(is_remote):
                if not chunk_remote:
                    continue
                lo = max((start_chunk + idx) * tokens_per_chunk, num_local_tokens)
                hi = min((start_chunk + idx + 1) * tokens_per_chunk, total_end)
                if hi > lo:
                    intervals.append((lo, hi))
        if not intervals:
            return total_ext, 0
        intervals.sort()
        remote_tokens = 0
        cur_lo, cur_hi = intervals[0]
        for lo, hi in intervals[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                remote_tokens += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        remote_tokens += cur_hi - cur_lo
        return total_ext - remote_tokens, remote_tokens

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """Prompt tokens past `num_local_tokens` resident in the host store.

        Side-effect free (see `ExternalPrefixProbe`). Prefix groups only: if a
        sliding-window group is offloaded the estimate is 0, since its hit is
        a suffix window that this probe does not model.
        """
        local_ext, remote_ext = self.peek_external_prefix_tokens_by_tier(
            request, num_local_tokens
        )
        return local_ext + remote_ext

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
        failed_urgent_ids: set[int] = set()
        for job_id, job in meta.store_jobs.items():
            src_spec, dst_spec = job.src_spec, job.dst_spec
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert isinstance(dst_spec, RaidenLoadStoreSpec)
            blocks = src_spec.block_ids.tolist()
            if job.req_id in urgent_reqs:
                if staged.add_urgent_store_job(job_id, dst_spec.keys, blocks, out):
                    self.wb_counters["late_store_jobs"] += 1
                    continue
                failed_urgent_ids.add(job_id)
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
        staged.flush(
            set(meta.jobs_to_flush or ()) | failed_urgent_ids,
            out,
            reallocated=reallocated,
        )
        staged.step(out)
        if self._exclusive_restore_active and out.failed_load_req_ids:
            for req_id in out.failed_load_req_ids:
                self._raiden_manager.drop_pending_exclusive(req_id)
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
        if self._exclusive_restore_active and connector_output.failed_recving:
            # Under TPUMultiConnector, a sibling P/D connector may fail a
            # composed load whose host-offload prefix succeeded; drop any
            # queued demote/evict because vLLM frees all of that request's
            # blocks without caching them in HBM.
            for req_id in connector_output.failed_recving:
                self._raiden_manager.drop_pending_exclusive(req_id)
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
        if (
            self._draft_sidecar_dir is not None
            and self._draft_store_acks
            and isinstance(meta, RaidenOffloadingWorkerMetadata)
            and meta.draft_saved_batches
        ):
            for batch_id, count in meta.draft_saved_batches.items():
                acks = self._draft_store_acks.get(batch_id)
                if acks is None:
                    continue
                acks += count
                if acks >= self.config.num_workers:
                    del self._draft_store_acks[batch_id]
                    self._draft_sidecar_dir.commit_store_batch(batch_id)
                else:
                    self._draft_store_acks[batch_id] = acks
        if self._staged is not None:
            # eager_load_refill (else a no-op): rows the acks above gave back
            # go to queued loads now, not at the next build_connector_meta.
            self._staged.refill()
        super().update_connector_output(connector_output)

    def has_pending_push_work(self) -> bool:
        if self._draft_store_acks:
            return True
        return super().has_pending_push_work()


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
    _draft_kv_swa_cap: bool = False
    _draft_sidecar_capacity: int | None = None
    _draft_sidecar: DraftSwaWorkerSidecar | None = None
    _draft_loads_ran_for: RaidenOffloadingConnectorMetadata | None = None
    _draft_saved_batches: dict[int, int] | None = None
    _runner: Any = None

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
        self._draft_kv_swa_cap = spec.draft_kv_swa_cap
        self._draft_sidecar_capacity = spec.draft_sidecar_capacity_blocks
        self._staging_blocks = spec.staging_blocks
        # eager_load_refill: unpack landed loads in start_load_kv, before the
        # step's forward, instead of after it in get_transfer_results.
        self._early_unpack = bool(spec.eager_load_refill)
        self._staging_ran_for = None
        self._draft_loads_ran_for = None
        self._draft_sidecar = None
        self._draft_saved_batches = {}
        self._runner = None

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

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        super().bind_kv_cache_manager(kv_cache_manager)
        if self.connector_scheduler is not None:
            self.connector_scheduler.attach_kv_cache_manager(kv_cache_manager)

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

    def mark_free_queue_reordered(self) -> None:
        """Notify the scheduler-side write-back tracker of external LRU rotation."""
        if self.connector_scheduler is not None:
            self.connector_scheduler.mark_free_queue_reordered()

    def touch_local_on_arrival(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """`ArrivalLocalToucher`: zero-RPC local DRAM and draft sidecar refresh."""
        if self.connector_scheduler is None:
            return 0, 0
        return self.connector_scheduler.touch_local_on_arrival(
            request, num_local_tokens
        )

    def touch_queued_prefix(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """`QueuedPrefixToucher`: non-blocking local + peer DRAM MRU refresh."""
        if self.connector_scheduler is None:
            return 0, 0
        return self.connector_scheduler.touch_queued_prefix(request, num_local_tokens)

    @property
    def external_loads_are_async(self) -> bool:
        """Whether external prefix loads transition requests to
        ``WAITING_FOR_REMOTE_KVS`` asynchronously (0 compute tokens on the
        load-launching step)."""
        sched = self.connector_scheduler
        if sched is None:
            return False
        try:
            return sched.config.sync_load_budget_bytes <= 0
        except AttributeError:
            # Older vLLM SchedulerOffloadConfig predates sync_load_budget_bytes
            # and always loads offloaded prefixes asynchronously.
            return True

    def has_probeable_external_prefix(
        self, request: Request, num_local_tokens: int
    ) -> bool:
        """`ExternalPrefixEligibility`: True if a full external chunk remains."""
        if self.connector_scheduler is None:
            return False
        return self.connector_scheduler.has_probeable_external_prefix(
            request, num_local_tokens
        )

    def peek_external_prefix_tokens_by_tier(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """`TieredExternalPrefixProbe`: ``(local_host, remote_peer)`` tokens."""
        if self.connector_scheduler is None:
            return 0, 0
        return self.connector_scheduler.peek_external_prefix_tokens_by_tier(
            request, num_local_tokens
        )

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """`ExternalPrefixProbe`: host-resident prompt tokens past the local hit."""
        if self.connector_scheduler is None:
            return 0
        return self.connector_scheduler.peek_external_prefix_tokens(
            request, num_local_tokens
        )

    def take_erased_block_hashes(self) -> set[bytes] | None:
        """`ExternalErasureTracker`: block hashes erased by exclusive evict
        since the previous call (empty when none; ``None`` on overflow)."""
        if self.connector_scheduler is None:
            return set()
        return self.connector_scheduler._raiden_manager.take_erased_block_hashes()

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

        # skip_draft_kv / draft_kv_swa_cap: the drafter's arrays stay out of the
        # main host store (the spec already sized the main pool without them).
        # test_offload_connector_register invokes this unbound on a SimpleNamespace.
        if isinstance(self, TPURaidenOffloadingConnector):
            draft_swa_cap = self._draft_kv_swa_cap
            skip_draft = self._skip_draft_kv
        else:
            draft_swa_cap = False
            skip_draft = False
        omit_draft = skip_draft or draft_swa_cap
        skipped_layers = draft_kv_layer_names(kv_cache_config) if omit_draft else set()

        pool_storages: dict[int, tuple[torch.UntypedStorage, torch.device]] = {}
        # The first tensor seen on each storage, in its native shape and dtype
        # (what the staging programs take).
        pool_natives: dict[int, torch.Tensor] = {}
        draft_natives: dict[int, torch.Tensor] = {}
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
                    draft_natives.setdefault(storage.data_ptr(), tensor)
                    continue
                pool_storages.setdefault(storage.data_ptr(), (storage, tensor.device))
                pool_natives.setdefault(storage.data_ptr(), tensor)
        flag_name = "draft_kv_swa_cap" if draft_swa_cap else "skip_draft_kv"
        shared = skipped_storages & pool_storages.keys()
        assert not shared, (
            f"TPURaidenOffloadingConnector: {flag_name} needs the drafter's K/V "
            "in arrays of their own; it shares storage with offloaded layers"
        )
        assert not skipped_layers or skipped_storages, (
            f"TPURaidenOffloadingConnector: {flag_name} found drafter layers "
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

        target_staging_hbm = 0
        if getattr(self, "_staging_blocks", 0):
            # Raiden sees only the staging rows: one array, one DMA per block.
            pool_tensors = [self._init_staging(list(pool_natives.values()), num_blocks)]
            assert self._staging is not None
            target_staging_hbm = self._staging.layout.rows * self._staging.row_bytes

        if draft_swa_cap and self._draft_sidecar_capacity != 0:
            draft_pool_list = list(draft_natives.values())
            draft_block_counts = {int(p.shape[0]) for p in draft_pool_list}
            if len(draft_block_counts) > 1:
                raise ValueError(
                    "TPURaidenOffloadingConnector: draft KV pools disagree on "
                    f"dim 0 block count: {sorted(draft_block_counts)}"
                )
            draft_num_blocks = (
                next(iter(draft_block_counts)) if draft_block_counts else num_blocks
            )
            self._init_draft_sidecar(
                draft_pool_list,
                num_blocks=draft_num_blocks,
                target_staging_hbm=target_staging_hbm,
            )
        elif draft_swa_cap:
            logger.info(
                "TPURaidenOffloadingConnector: draft_kv_swa_cap cap-only mode "
                "(sidecar_capacity=0): skipping worker draft sidecar allocation"
            )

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

    def _init_draft_sidecar(
        self,
        draft_pools: list[torch.Tensor],
        *,
        num_blocks: int,
        target_staging_hbm: int,
    ) -> None:
        for pool in draft_pools:
            storage_bytes = pool.untyped_storage().nbytes()
            assert (
                pool.is_contiguous()
                and pool.storage_offset() == 0
                and pool.numel() * pool.element_size() == storage_bytes
            ), (
                "TPURaidenOffloadingConnector: draft staging needs each KV array "
                f"to own its storage; got shape {tuple(pool.shape)} over "
                f"{storage_bytes} bytes"
            )
        assert self.connector_worker is not None
        leaves = kv_cache_config_leaves(self.connector_worker.kv_cache_config)
        reserved = staging_hbm_reserve_bytes(self._vllm_config, leaves)
        sidecar = DraftSwaWorkerSidecar(
            draft_pools,
            num_blocks=num_blocks,
            capacity=self._draft_sidecar_capacity,
        )
        total_allocated = target_staging_hbm + sidecar.hbm_bytes
        if total_allocated > reserved:
            raise RuntimeError(
                "TPURaidenOffloadingConnector: target + draft staging rows take "
                f"{total_allocated} bytes of HBM but the KV cache budget reserved "
                f"{reserved}; the rows would be uncounted"
            )
        sidecar.precompile()
        self._draft_sidecar = sidecar
        logger.info(
            "TPURaidenOffloadingConnector: draft_kv_swa_cap worker sidecar on: "
            "%d draft arrays, row_bytes=%d, staging=%dx%d rows (partial_slice=%s), "
            "sidecar_capacity=%s, draft_staging_hbm=%.1f MiB "
            "(total %.1f/%.1f MiB reserved)",
            len(draft_pools),
            sidecar.row_bytes,
            sidecar.staging_buffers,
            sidecar.staging_rows,
            sidecar._partial_slice_supported,
            sidecar.capacity if sidecar.capacity is not None else "auto",
            sidecar.hbm_bytes / (1 << 20),
            total_allocated / (1 << 20),
            reserved / (1 << 20),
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

    def has_urgent_packs(self) -> bool:
        """Whether this step enqueued staged or draft sidecar urgent packs in
        start_load_kv."""
        meta = self._connector_metadata
        return isinstance(meta, RaidenOffloadingConnectorMetadata) and bool(
            meta.staging_urgent_packs or meta.draft_urgent_stores
        )

    def sync_urgent_packs(self) -> None:
        """Block until staged target and draft sidecar urgent packs retire on
        TPU before a sibling connector starts out-of-band direct-to-HBM RDMA
        writes."""
        meta = self._connector_metadata
        has_target = isinstance(meta, RaidenOffloadingConnectorMetadata) and bool(
            meta.staging_urgent_packs
        )
        has_draft = isinstance(meta, RaidenOffloadingConnectorMetadata) and bool(
            meta.draft_urgent_stores
        )
        tensors: list[torch.Tensor] = []
        if self._staging is not None and (has_target or not has_draft):
            tensors.append(self._staging.tensor)
        if self._draft_sidecar is not None and has_draft:
            tensors.extend(self._draft_sidecar.consume_urgent_pack_tensors())
        if not tensors:
            return
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors(tensors)

    def register_runner(self, runner: Any) -> None:
        """Bind the worker's TPUModelRunner for compact HBM draft LUT updates."""
        self._runner = runner

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        if (
            isinstance(connector_metadata, RaidenOffloadingConnectorMetadata)
            and connector_metadata.draft_hbm_slot_updates
        ):
            if self._runner is None:
                raise RuntimeError(
                    "TPURaidenOffloadingConnector: register_runner() must run "
                    "before applying compact draft HBM slot updates"
                )
            self._runner.apply_draft_hbm_slot_updates(
                connector_metadata.draft_hbm_slot_updates
            )

    def start_load_kv(self, forward_context, **kwargs) -> None:
        super().start_load_kv(forward_context, **kwargs)
        meta = self._connector_metadata
        if not isinstance(meta, RaidenOffloadingConnectorMetadata):
            return
        if meta.staging_urgent_packs:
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
        if self._draft_sidecar is not None:
            if meta.draft_sidecar_capacity:
                self._draft_sidecar.ensure_host_pool(meta.draft_sidecar_capacity)
            self._draft_sidecar.clear_urgent_pack_tensors()
            if meta.draft_urgent_stores:
                if self._draft_saved_batches is None:
                    self._draft_saved_batches = {}
                for batch_id, pairs in meta.draft_urgent_stores.items():
                    for done_id in self._draft_sidecar.store_batch(
                        batch_id, pairs, urgent=True
                    ):
                        self._draft_saved_batches[done_id] = 1
        elif self._draft_kv_swa_cap:
            assert not meta.draft_urgent_stores and not meta.draft_loads, (
                "TPURaidenOffloadingConnector: cap-only worker received draft "
                "sidecar metadata"
            )
        if self._early_unpack and meta.staging_unpacks:
            # eager_load_refill: unpack now, after the late-store packs (an
            # unpack may write blocks those packs read) and before this
            # step's forward. The forward never touches these blocks: their
            # request is still waiting for its load, and is echoed finished
            # only in this step. The unpack's event then usually retires by
            # this step's get_transfer_results (which runs after the previous
            # forward is proven done), so the rows return a step earlier.
            self._run_staging(meta)
            self._staging_ran_for = meta
        if self._draft_sidecar is not None and self._early_unpack and meta.draft_loads:
            self._draft_sidecar.load_and_unpack(meta.draft_loads)
            self._draft_loads_ran_for = meta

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

        if self._draft_sidecar is not None:
            if self._draft_saved_batches is None:
                self._draft_saved_batches = {}
            if meta.draft_sidecar_capacity:
                self._draft_sidecar.ensure_host_pool(meta.draft_sidecar_capacity)
            self._draft_sidecar.clear_urgent_pack_tensors()
            if self._draft_loads_ran_for is not meta and meta.draft_loads:
                self._draft_sidecar.load_and_unpack(meta.draft_loads)
            self._draft_loads_ran_for = None
            for done_id in self._draft_sidecar.poll_store_batches():
                self._draft_saved_batches[done_id] = 1
            if meta.draft_stores:
                _enqueue_pool_writes(self._draft_sidecar.store_staging.pools)
                for batch_id, pairs in meta.draft_stores.items():
                    for done_id in self._draft_sidecar.store_batch(batch_id, pairs):
                        self._draft_saved_batches[done_id] = 1
        elif self._draft_kv_swa_cap:
            assert not meta.draft_loads and not meta.draft_stores, (
                "TPURaidenOffloadingConnector: cap-only worker received draft "
                "sidecar metadata"
            )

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
        draft_saved_batches = self._draft_saved_batches or {}
        if not (
            self._fenced_jobs
            or self._completed_jobs
            or unpacked_jobs
            or draft_saved_batches
        ):
            return None
        # completed_jobs is inherited from vLLM base dataclass.
        meta = RaidenOffloadingWorkerMetadata(
            # pyrefly: ignore[unexpected-keyword]
            completed_jobs=self._completed_jobs,
            # pyrefly: ignore[unexpected-keyword]
            fenced_jobs=self._fenced_jobs,
            unpacked_jobs=unpacked_jobs,
            draft_saved_batches=draft_saved_batches,
        )
        self._completed_jobs = {}
        self._fenced_jobs = {}
        self._unpacked_jobs = {}
        self._draft_saved_batches = {}
        return meta
